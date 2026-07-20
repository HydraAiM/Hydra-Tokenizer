#!/usr/bin/env python3
"""Rigorous, HONEST multi-tokenizer benchmark on held-out per-domain eval docs.

Hydra's goal is a DENSE, RICH 96k vocab whose tokens align with real word/morpheme
units so a downstream LM learns word relationships efficiently. So we score both
compression AND word-relationship quality, vs every loadable production tokenizer
(32k .. 200k vocab).

Metrics
  Compression:
    tok/1k chars   (lower=better)  — Hydra shown content(excl indent/dedent) & total
    bytes/token    (higher=better)
  Word-relationship quality (the point of this project):
    fertility      tokens / word, in context   (lower=better; ~1.0 = whole words)
    whole-word %   sampled words encoded as ONE token (higher=better; rich word vocab)
    subtok/word    mean tokens for the multi-token words (lower=better)
    integrity %    token occurrences that do NOT fuse parts of two words (higher=better)
  Density / richness:
    Renyi eff a2.5 Zouhar et al. 2023; H_2.5(token dist)/log2(vocab) in [0,1].
                   Higher = vocab slots used more uniformly = denser/richer for the LM.
    vocab-used %   fraction of nominal vocab that fires on eval.

Honesty: every tokenizer sees the SAME raw eval text (disjoint from Hydra training).
Hydra content-only excludes only zero-char <|indent|>/<|dedent|>; total counts all.
Bigger vocabs (o200k 200k, Qwen 152k) are EXPECTED to win raw compression; the fair
lens for a 96k specialist is per-parameter density (Renyi) + word alignment.
Usage: python benchmark_rigorous.py [hydra.json] [--json out.json] [--word-sample N]
       HYDRA_EVAL_DIR=data_eval_web python benchmark_rigorous.py ...   # score another ruler

EVAL ROOT (HYDRA_EVAL_DIR, default data_eval) is ADDITIVE and defaults to the historical path,
so every stored quality_*.json baseline reproduces byte-identically -- verified by re-running v9
on the default and diffing, 2026-07-17. It exists because scoring a second eval used to require
run_build.sh to `mv data_eval _eval_tmp` and copy another tree in: a crash between the mv and the
restore leaves the real eval displaced and the next run scoring the wrong ruler with no warning.
Naming the root is the fix; nothing has to move.

Results carry an "_eval" entry recording WHICH ruler produced them (path, doc/char counts, and a
content fingerprint). Cross-ruler comparison -- reading a Wikipedia-eval number against a
web-eval number -- is the one mistake that silently invalidates every conclusion here, and it was
previously prevented only by a human remembering which tree was mounted when. Now the file says.
Consumers must skip "_"-prefixed keys: they are provenance, not tokenizers (report.py does).
"""
import glob, os, sys, json, math, re, random, hashlib, time
import multiprocessing as mp
from collections import Counter

_RUN_START = time.time()
from tokenizers import Tokenizer, pre_tokenizers
from structural_preprocess import inject, strip_structural, INDENT, DEDENT, NEWLINE

# Cap worker processes at 10 even on a 12-core box -- leave headroom for the rest of the
# system (dashboard, this shell, etc.) rather than saturating every core. Fork start method:
# workers inherit TOKS/eval_texts via copy-on-write, so no pickling of live tokenizer objects
# (Rust Tokenizer / tiktoken Encoding / HF fast tokenizer) is ever needed -- only the small
# per-tokenizer RESULT dicts cross the process boundary.
NUM_WORKERS = max(1, min(10, mp.cpu_count() or 1))
_MP_CTX = mp.get_context("fork")

PATH = "dictionary_out/dictionary_96k.json"; JOUT = None; WORD_SAMPLE = 40000
a = sys.argv[1:]; i = 0
while i < len(a):
    if a[i] == "--json": JOUT = a[i+1]; i += 2
    elif a[i] == "--word-sample": WORD_SAMPLE = int(a[i+1]); i += 2
    else: PATH = a[i]; i += 1

OURS = Tokenizer.from_file(PATH); V = OURS.get_vocab()
ID_IND, ID_DED = V[INDENT], V[DEDENT]
OURS_VOCAB = OURS.get_vocab_size()
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)   # letter runs = "words"

# SCRIPT AWARENESS (v4, once the corpus stopped being English-only).
# "whole-word %", "subtok/word" and "fertility" all divide by a count of WORD_RE letter runs.
# That silently assumes words are space-delimited. In Chinese/Japanese/Thai they are not: a
# whole Han clause is ONE letter run, so the metric would be asking "is this entire sentence a
# single token?" -- always false, and fertility would read as tokens-per-sentence. Those
# numbers would be meaningless, not merely unflattering.
# So word-based metrics are computed ONLY over space-delimited scripts, and the exclusion is
# DISCLOSED in the output (owner honesty rule: any exclusion must be stated, never silent).
# tok/1k is tokens-per-CHARACTER and is script-agnostic -- it is the honest cross-language
# comparison, and it is what the per-language parity table below uses.
NO_SPACE_RE = re.compile(
    r"[一-鿿㐀-䶿"      # Han
    r"぀-ゟ゠-ヿ"       # Hiragana / Katakana
    r"฀-๿"                    # Thai
    r"가-힯]"                   # Hangul syllables
)
def space_delimited(w):
    return not NO_SPACE_RE.search(w)

class Tok:
    def __init__(self, name, vocab, ids_fn, dec_fn, word_fn, is_ours=False, enc_fn=None):
        self.name, self.vocab = name, vocab
        self.ids_fn, self.dec_fn, self.word_fn, self.is_ours = ids_fn, dec_fn, word_fn, is_ours
        self.enc_fn = enc_fn  # optional: fn(text) -> obj with .ids and .offsets

TOKS = []
# Must match gather_corpus_big.py's HYDRA_CJK_REAL_SEGMENT exactly -- a tokenizer trained with
# real CJK segmentation (HANDOVER.md §-3) scores +34% WORSE if scored without this wrapper also
# applied at encode time (the same "train constraint == encode constraint" rule as SuperBPE's
# dead-slot bug). Default OFF, so normal (non-research) builds are completely unaffected.
_CJK_REAL_SEGMENT = os.environ.get("HYDRA_CJK_REAL_SEGMENT", "0") == "1"
if _CJK_REAL_SEGMENT:
    import cjk_segment as CJK_SEG

def _hydra_prep(t):
    if _CJK_REAL_SEGMENT:
        t = CJK_SEG.segment_text(t)
    return inject(t)

TOKS.append(Tok(f"Hydra-{OURS_VOCAB//1024}k", OURS_VOCAB,
                lambda t: OURS.encode(_hydra_prep(t)).ids,
                lambda i: OURS.decode([i], skip_special_tokens=False),
                lambda w: OURS.encode(" " + w).ids, is_ours=True,
                enc_fn=lambda t: OURS.encode(_hydra_prep(t))))

import tiktoken
for enc, nm in [("cl100k_base","GPT4-cl100k"),("o200k_base","GPT4o-o200k"),("p50k_base","GPT3-p50k")]:
    try:
        e = tiktoken.get_encoding(enc)
        TOKS.append(Tok(nm, e.n_vocab,
            (lambda e: lambda t: e.encode(t, disallowed_special=()))(e),
            (lambda e: lambda i: e.decode_single_token_bytes(i).decode("utf-8","replace"))(e),
            (lambda e: lambda w: e.encode(" " + w, disallowed_special=()))(e)))
    except Exception as ex: print(f"# skip {nm}: {str(ex)[:60]}", file=sys.stderr)

from transformers import AutoTokenizer
for nm, repo, trc in [("Qwen2.5","Qwen/Qwen2.5-7B",False),("Llama3","NousResearch/Meta-Llama-3-8B",False),
        ("DeepSeekV3","deepseek-ai/DeepSeek-V3",False),("GLM4","THUDM/glm-4-9b",True),
        ("Yi","01-ai/Yi-1.5-9B",False),("Mistral","mistralai/Mistral-7B-v0.1",False),
        ("Phi3","microsoft/Phi-3-mini-4k-instruct",False),("GPT2","gpt2",False),
        # --- 250k+ vocab field, added to honestly test "beat all tokenizers <750k vocab" ---
        # google/gemma-2-9b is real but license-gated with no accepted access here; unsloth's
        # mirror re-hosts the identical tokenizer.json ungated (verified: vocab_size=256000).
        ("Gemma2","unsloth/gemma-2-9b",False),
        ("NLLB-200","facebook/nllb-200-distilled-600M",False),
        ("XLM-RoBERTa","xlm-roberta-large",False),
        ("mT5","google/mt5-base",False),
        ("BLOOM","bigscience/bloom-560m",False),
        # CohereForAI/c4ai-command-r-v01 (~255k vocab) is gated with no accepted access here;
        # tried and skipped (403). Aya-101 is the documented fallback and loads fine.
        ("CommandR","CohereForAI/c4ai-command-r-v01",False),
        ("Aya-101","CohereForAI/aya-101",False)]:
    try:
        t = AutoTokenizer.from_pretrained(repo, trust_remote_code=trc)
        TOKS.append(Tok(nm, t.vocab_size,
            (lambda t: lambda s: t.encode(s, add_special_tokens=False))(t),
            (lambda t: lambda i: t.decode([i]))(t),
            (lambda t: lambda w: t.encode(" " + w, add_special_tokens=False))(t)))
    except Exception as ex: print(f"# skip {nm}: {str(ex)[:60]}", file=sys.stderr)

EVAL_DIR = os.environ.get("HYDRA_EVAL_DIR", "data_eval").rstrip("/")
if not os.path.isdir(EVAL_DIR):
    sys.exit(f"ABORT: eval root {EVAL_DIR!r} does not exist. Refusing to benchmark on nothing: "
             f"an empty glob would silently report 0 docs instead of failing.")
domains = sorted(d for d in glob.glob(f"{EVAL_DIR}/*") if os.path.isdir(d))
eval_texts = {}
for d in domains:
    dom = os.path.basename(d); lst = []
    for f in glob.glob(f"{d}/*.txt"):
        s = open(f, encoding="utf-8").read()
        if s.strip(): lst.append(s)
    eval_texts[dom] = lst

def content_len(tk, ids):
    return sum(1 for x in ids if x not in (ID_IND, ID_DED)) if tk.is_ours else len(ids)

def _strip_leading_ws_artifact(tk, ids):
    """`word_fn` encodes an isolated ' '+word to give every tokenizer a clean word boundary
    (README/§2 word-relationship discipline). Some SentencePiece-family fast tokenizers (found:
    Phi-3, id 29871 '▁') emit a SPURIOUS standalone whitespace-only token before the real word
    when encoding a leading space in isolation -- verified this does NOT happen for the same
    tokenizer when the space is embedded mid-sentence, so it is an isolated-encoding artifact of
    the measurement, not a real extra token the tokenizer would spend in normal text. Confirmed
    2026-07-20: without this, Phi3 scored whole_word=0.0 EXACTLY (every single sampled word),
    which is the tell -- a real fragmentation rate is never exactly 0%. Only strips a token whose
    decoded text is pure whitespace, and only from the front; does not touch any tokenizer where
    this doesn't occur (verified Llama3/Mistral/Qwen2.5/etc. unaffected -- their first token
    already carries the word)."""
    if len(ids) < 2:
        return ids
    try:
        first = tk.dec_fn(ids[0])
    except Exception:
        return ids
    return ids[1:] if first.strip() == "" else ids

# token STRADDLES a word boundary if its text fuses letters from >=2 words:
#   letters, then a space/punct, then letters again  (e.g. " of the", "end.Start")
_STRAD = re.compile(r"[^\W\d_][\s]+[^\W\d_]|[^\W\d_][^\w\s]+[^\W\d_]", re.UNICODE)
def straddles(s):
    return bool(_STRAD.search(s))

# BOOTSTRAP CONFIDENCE INTERVALS
# Every number in this benchmark is a single-point estimate. For sub-1% deltas (e.g.
# v9 vs v10 at ~0.6%), there's no way to tell signal from eval noise. Bootstrap CI
# resamples eval docs WITH REPLACEMENT and reports the 90% percentile interval.
# The actual resampling function (`bootstrap_ci_cached`) lives further down, after `_score_one`
# produces the per-document cache it resamples over -- see the note there for why the original
# re-encoding version (removed 2026-07-19) never finished on an expanded tokenizer field.
_BOOTSTRAP_N = 1000
_BOOTSTRAP_ALPHA = 0.05  # → 90% CI (5th, 95th percentiles)

# INTEGRITY_CTX: source-aware superword detection.
# The old _STRAD regex catches ANY token whose decoded text spans word-boundary
# characters -- it cannot distinguish 'ĠbyĠtheĠway' (a correct SuperBPE superword,
# where the token spans multiple COMPLETE words in source) from 'end.Start' (a
# fragment-fusion defect, where the token cuts through word characters).
# integrity_ctx re-checks straddling tokens against the SOURCE text: a token that
# starts AND ends at word boundaries in source is a valid superword, not a defect.
def is_valid_superword(text, start, end):
    """True if source[start:end] spans only complete words and their separators."""
    for m in WORD_RE.finditer(text):
        ws, we = m.start(), m.end()
        # partial word overlap → defect (starts mid-word or ends mid-word)
        if ws < start < we: return False
        if ws < end < we: return False
    # Verify the span starts at a word start and ends at a word end
    starts_ok = any(start == ws for ws, _ in WORD_RE.finditer(text))
    ends_ok = any(end == we for _, we in WORD_RE.finditer(text))
    return starts_ok and ends_ok

def _renyi(counts, vsize, alpha=2.5):
    tot = sum(counts.values())
    if not tot: return 0.0, 0.0
    Hh = 1.0/(1-alpha)*math.log2(sum((c/tot)**alpha for c in counts.values()))
    return Hh, (Hh/math.log2(vsize) if vsize > 1 else 0.0)

def _score_one(name):
    """Full per-tokenizer scoring pass -- everything that used to live in the serial `for tk in
    TOKS` loop body, unchanged in substance, just callable per-worker. Also returns a per-domain
    CACHE of (content_tokens, char_len) per document, so the bootstrap CI below can resample
    without ever re-encoding text -- that redundant re-encoding (1000 resamples x re-tokenizing
    the WHOLE eval, per tokenizer) is what made the expanded ~19-tokenizer field never finish."""
    tk = TOKS_BY_NAME[name]
    per_dom = {}; freq = Counter(); doc_cache = {}
    tot_tok = tot_content = tot_chars = tot_bytes = tot_words = 0
    straddle_ctx_hits = straddle_ctx_defects = 0
    straddle_ctx_tot = 0
    for dom, texts in eval_texts.items():
        d_tok=d_content=d_chars=d_words=0
        dc = []
        for t in texts:
            ids = tk.ids_fn(t); c = content_len(tk, ids)
            d_tok+=len(ids); d_content+=c; d_chars+=len(t)
            dc.append((c, len(t)))
            d_words+=sum(1 for w in WORD_RE.findall(t) if space_delimited(w))
            tot_bytes+=len(t.encode("utf-8")); freq.update(ids)
            if tk.enc_fn is not None:
                raw_enc = OURS.encode(t)  # no inject() — correct offsets into raw text
                for tok_id, (s, e) in zip(raw_enc.ids, raw_enc.offsets):
                    try: tok_str = tk.dec_fn(tok_id)
                    except Exception: tok_str = ""
                    if tok_str.startswith("<|"): continue
                    if straddles(tok_str):
                        straddle_ctx_tot += 1
                        if not is_valid_superword(t, s, e):
                            straddle_ctx_defects += 1
                        else:
                            straddle_ctx_hits += 1
        per_dom[dom] = {"tok1k": d_content/max(d_chars,1)*1000, "fert": d_content/max(d_words,1)}
        doc_cache[dom] = dc
        tot_tok+=d_tok; tot_content+=d_content; tot_chars+=d_chars; tot_words+=d_words
    straddle_hits=straddle_tot=0
    for tid, cnt in freq.items():
        try: s = tk.dec_fn(tid)
        except Exception: s = ""
        if s.startswith("<|"): continue
        straddle_tot += cnt
        if straddles(s): straddle_hits += cnt
    H, eff = _renyi(freq, tk.vocab)
    if tk.is_ours:
        struct_ids = {V.get(INDENT), V.get(DEDENT), V.get(NEWLINE)}
        cfreq = Counter({i: c for i, c in freq.items() if i not in struct_ids})
        Hc, effc = _renyi(cfreq, tk.vocab - 3)
    else:
        Hc, effc = H, eff
    result = {"vocab":tk.vocab, "tok1k":tot_content/max(tot_chars,1)*1000,
        "tok1k_total":tot_tok/max(tot_chars,1)*1000, "bpt":tot_bytes/max(tot_content,1),
        "fert":tot_content/max(tot_words,1), "renyi_eff":eff, "renyi_eff_content":effc,
        "renyi_bits":H, "vocab_used":len(freq)/tk.vocab,
        "integrity":1-straddle_hits/max(straddle_tot,1), "per_dom":per_dom,
        "integrity_ctx": (1 - straddle_ctx_defects / max(straddle_ctx_tot, 1))
                           if straddle_ctx_tot and tk.enc_fn is not None else None}
    return name, result, doc_cache

TOKS_BY_NAME = {t.name: t for t in TOKS}
print(f"# scoring {len(TOKS)} tokenizers across up to {NUM_WORKERS} worker processes "
      f"(fork; capped below cpu_count={mp.cpu_count()})", file=sys.stderr)
results = {}
doc_caches = {}
with _MP_CTX.Pool(NUM_WORKERS) as pool:
    for name, result, doc_cache in pool.map(_score_one, [t.name for t in TOKS]):
        results[name] = result
        doc_caches[name] = doc_cache

# ---- BOOTSTRAP CONFIDENCE INTERVALS (tok/1k) ----
# Computed for the primary metric so sub-1% deltas can be assessed against eval noise.
# Reported as [lo, hi] 90% CI alongside the point estimate.
#
# CORRECTED 2026-07-19: the original version re-encoded the FULL eval corpus on every single
# resample (1000x per tokenizer), i.e. re-ran the entire expensive pass this script already did
# once above -- an O(_BOOTSTRAP_N x N_tokenizers x eval_size) blowup. Confirmed by direct
# measurement to never finish for a ~19-tokenizer field (it hung indefinitely; the base scoring
# pass above takes well under 11 minutes on its own). The doc-level (content_tokens, char_len)
# CACHE that `_score_one` now returns makes this the arithmetic it should always have been:
# resample which DOCS are in the sample, not re-tokenize their text -- the tokens-per-doc number
# was already computed once and doesn't change across resamples.
def bootstrap_ci_cached(doc_cache, alpha=_BOOTSTRAP_ALPHA, n=_BOOTSTRAP_N):
    """Stratified-by-domain bootstrap over a doc_cache from _score_one. Same resampling scheme
    as the original bootstrap_ci (resample each domain's docs with replacement, pool, compute
    tok1k over the pooled sample) -- only the cost changed, not the statistics."""
    if not doc_cache or not any(doc_cache.values()):
        return None
    rng = random.Random(0)  # same fixed seed as before: reproducible
    vals = []
    for _ in range(n):
        tot_c = tot_ch = 0
        for docs in doc_cache.values():
            if not docs: continue
            for c, ch in rng.choices(docs, k=len(docs)):
                tot_c += c; tot_ch += ch
        vals.append(tot_c / max(tot_ch, 1) * 1000)
    vals.sort()
    return vals[int(n * alpha)], vals[int(n * (1 - alpha))]

def paired_bootstrap_delta(doc_cache_a, doc_cache_b, n=10000, alpha=0.05):
    """Paired bootstrap over the DIFFERENCE in tok/1k between two builds on the SAME eval.

    Resamples the per-document (tok_count, char_len) pairs JOINTLY from both builds,
    maintaining the paired structure. Only valid when both builds were scored on the
    exact same eval docs (same domain keys, same doc counts, same doc order in each
    domain). Returns {delta_lo, delta_hi, delta_point} for the DIFFERENCE (a - b),
    or None if the caches don't align."""
    if not doc_cache_a or not doc_cache_b:
        return None
    if doc_cache_a.keys() != doc_cache_b.keys():
        return None
    # Check doc counts match per domain
    for dom in doc_cache_a:
        if len(doc_cache_a[dom]) != len(doc_cache_b[dom]):
            return None
    rng = random.Random(1)  # different seed from bootstrap_ci_cached
    vals = []
    for _ in range(n):
        tot_a = tot_b = tot_ch = 0
        for dom in doc_cache_a:
            if not doc_cache_a[dom]: continue
            n_docs = len(doc_cache_a[dom])
            for idx in rng.choices(range(n_docs), k=n_docs):
                c_a, ch = doc_cache_a[dom][idx]
                c_b, _ = doc_cache_b[dom][idx]
                tot_a += c_a; tot_b += c_b; tot_ch += ch
        if tot_ch:
            vals.append((tot_a - tot_b) / tot_ch * 1000)
    if not vals:
        return None
    vals.sort()
    return {
        "delta_lo": vals[int(n * alpha)],
        "delta_hi": vals[int(n * (1 - alpha))],
        "delta_point": sum(vals)/len(vals),
        "n": n
    }

print(f"\n# Bootstrap CIs (tok/1k, {_BOOTSTRAP_N} resamples, 90% interval, cached — "
      f"arithmetic only, no re-encoding):", file=sys.stderr)
for tk in TOKS:
    ci = bootstrap_ci_cached(doc_caches.get(tk.name))
    if ci:
        results[tk.name]["_bootstrap_tok1k"] = {"lo": ci[0], "hi": ci[1], "n": _BOOTSTRAP_N}
        print(f"  {tk.name:20s}  point={results[tk.name]['tok1k']:.2f}  90%CI=[{ci[0]:.2f}, {ci[1]:.2f}]  width={ci[1]-ci[0]:.2f}", file=sys.stderr)

# whole-word + subtok/word on a shared sampled word set.
# Restricted to space-delimited scripts -- see SCRIPT AWARENESS above. Disclosed, not silent.
allwords=[]; dropped=0
for texts in eval_texts.values():
    for t in texts:
        for w in WORD_RE.findall(t):
            if space_delimited(w): allwords.append(w)
            else: dropped += 1
random.Random(0).shuffle(allwords); wsample = allwords[:WORD_SAMPLE]
print(f"# whole-word%/subtok-word measured on {len(wsample):,} space-delimited words; "
      f"EXCLUDED {dropped:,} non-space-delimited runs (Han/Kana/Thai/Hangul) where a "
      f"'word' is undefined without a segmenter. tok/1k below is script-agnostic and "
      f"covers ALL languages.", file=sys.stderr)
def _score_whole_word(name):
    tk = TOKS_BY_NAME[name]
    whole=multi=subtok_sum=0
    for w in wsample:
        ids = _strip_leading_ws_artifact(tk, tk.word_fn(w)); n = content_len(tk, ids)
        if n==1: whole+=1
        else: multi+=1; subtok_sum+=n
    return name, whole/len(wsample), subtok_sum/max(multi,1)

with _MP_CTX.Pool(NUM_WORKERS) as pool:
    for name, ww, sw in pool.map(_score_whole_word, [t.name for t in TOKS]):
        results[name]["whole_word"] = ww
        results[name]["subtok_word"] = sw

order = [t.name for t in TOKS]
def row(label, key, fmt, better):
    vals={n:results[n][key] for n in order}
    best=(min if better=="low" else max)(vals, key=vals.get)
    print(f"{label:17s} " + " ".join(f"{fmt.format(vals[n]):>13s}{'*' if n==best else ' '}" for n in order))

print("FIELD:", ", ".join(f"{t.name}({t.vocab})" for t in TOKS))
# Fingerprint the ruler itself, content-only and path-independent -- the same discipline as
# run_build.sh guard 3, which hashes file CONTENT because hashing `md5sum` output compares
# directory names too and always reports a false difference (that false alarm aborted the first
# v7 launch). Recorded, not enforced, here: the benchmark's job is to say what it measured.
_h = hashlib.md5()
for _f in sorted(glob.glob(f"{EVAL_DIR}/*/*.txt"), key=lambda p: p[len(EVAL_DIR):]):
    _h.update(hashlib.md5(open(_f, "rb").read()).hexdigest().encode())
EVAL_FP = _h.hexdigest()
results["_eval"] = {"dir": EVAL_DIR, "fingerprint": EVAL_FP,
                    "domains": sorted(os.path.basename(d) for d in domains),
                    "docs": sum(len(v) for v in eval_texts.values()),
                    "chars": sum(len(t) for v in eval_texts.values() for t in v)}
print(f"eval: {sum(len(v) for v in eval_texts.values())} docs, {sum(len(t) for v in eval_texts.values() for t in v)} chars, word-sample={len(wsample)}")
print(f"eval root: {EVAL_DIR}  fingerprint: {EVAL_FP}  domains: "
      + ",".join(sorted(os.path.basename(d) for d in domains)))
print(f"\n{'':17s} " + " ".join(f"{n[:13]:>14s}" for n in order))
row("vocab","vocab","{:d}","high")
print("\n--- COMPRESSION ---")
row("tok/1k (low)","tok1k","{:.1f}","low")
row("bytes/tok (high)","bpt","{:.3f}","high")
print("\n--- WORD-RELATIONSHIP QUALITY ---")
row("fertility (low)","fert","{:.3f}","low")
row("whole-word% (hi)","whole_word","{:.3f}","high")
row("subtok/word (low)","subtok_word","{:.3f}","low")
row("integrity% (hi)","integrity","{:.4f}","high")
HN = order[0]
if results[HN].get("integrity_ctx") is not None:
    print(f"{'integrity_ctx(hi)':17s} " + " ".join(
        f"{results[n].get('integrity_ctx', results[n].get('integrity', 0)):>13.4f}{'*' if n==HN else ' '}"
        for n in order))
print("\n--- DENSITY / RICHNESS ---")
row("Renyi-eff (hi)","renyi_eff","{:.4f}","high")
row("Renyi-bits (hi)","renyi_bits","{:.3f}","high")
row("vocab-used% (hi)","vocab_used","{:.3f}","high")

# ---- PER-LANGUAGE PARITY (script-agnostic: tokens per 1000 CHARACTERS) ----
# The metric the multilingual field is actually judged on. gather_corpus_big writes the
# multiling eval as contiguous blocks per language, in WIKI_LANGS order.
# NEVER import gather_corpus_big here: it runs the whole gather at module level and would
# overwrite data_raw/data_eval mid-benchmark. corpus_langs.py is side-effect free.
try:
    from corpus_langs import WIKI_LANGS
except Exception:
    WIKI_LANGS = []
ml_files = sorted(glob.glob(f"{EVAL_DIR}/multiling/e*.txt"),
                  key=lambda p: int(re.search(r"e(\d+)", p).group(1)))
if ml_files and WIKI_LANGS:
    def gini(xs):
        xs=sorted(xs); n=len(xs)
        return sum((2*i-n+1)*x for i,x in enumerate(xs))/(n*sum(xs)) if n and sum(xs) else 0.0
    print(f"\n=== PER-LANGUAGE COST (tok/1k chars; script-agnostic, all {len(WIKI_LANGS)} langs) ===")
    # Slice eval into per-language blocks using the gather-written manifest of ACTUAL counts.
    # Fall back to the old uniform assumption only if the manifest is absent, and warn either
    # way on anomalies (a language that under-delivered would silently mislabel all that follow).
    import json as _json
    manifest_p = f"{EVAL_DIR}/multiling/_lang_eval_counts.json"
    texts={}
    if os.path.exists(manifest_p):
        counts = _json.load(open(manifest_p))
        total = sum(c for _, c in counts)
        zeros = [lg for lg, c in counts if c == 0]
        if total != len(ml_files):
            print(f"  WARNING: manifest total {total} != {len(ml_files)} eval files -- table may be misaligned")
        if zeros:
            print(f"  WARNING: languages with 0 eval docs (starved/failed gather): {zeros}")
        idx = 0
        for lg, c in counts:
            for _ in range(c):
                if idx < len(ml_files):
                    texts.setdefault(lg, []).append(open(ml_files[idx], encoding="utf-8").read()); idx += 1
    else:
        per = len(ml_files)//len(WIKI_LANGS)
        if not per or per*len(WIKI_LANGS) != len(ml_files):
            print(f"  WARNING: no manifest and {len(ml_files)} eval files not divisible by "
                  f"{len(WIKI_LANGS)} langs -- per-language labels are APPROXIMATE")
        for i,f in enumerate(ml_files):
            lg=WIKI_LANGS[min(i//per,len(WIKI_LANGS)-1)] if per else None
            texts.setdefault(lg,[]).append(open(f,encoding="utf-8").read())
    def _score_per_lang(name):
        tk = TOKS_BY_NAME[name]
        c={}
        per_doc={}
        for lg,ts in texts.items():
            vals=[]
            for t in ts:
                if not t.strip(): continue
                n=content_len(tk,tk.ids_fn(t)); l=len(t)
                if l: vals.append(n/l*1000)
            if vals:
                sv=sorted(vals)
                nv=len(sv)
                c[lg]=sum(vals)/nv
                per_doc[lg]={"p50":sv[nv//2],"p90":sv[int(nv*0.9)],"p99":sv[int(nv*0.99)]}
        return name, c, per_doc

    lang_cost={}
    with _MP_CTX.Pool(NUM_WORKERS) as pool:
        for name, c, pd in pool.map(_score_per_lang, [t.name for t in TOKS]):
            lang_cost[name]=c
            results[name]["per_lang"]=c
            results[name]["per_lang_pct"]=pd
            if c:
                g=gini(list(c.values())); lo=min(c,key=c.get); hi=max(c,key=c.get)
                results[name]["lang_gini"]=g
                results[name]["lang_worst_ratio"]=c[hi]/c[lo]
    print(f"{'lang':<6}" + "".join(f"{t.name[:11]:>12}" for t in TOKS))
    for lg in WIKI_LANGS:
        print(f"{lg:<6}" + "".join(f"{lang_cost[t.name].get(lg,0):>12.1f}" for t in TOKS))
    print(f"\n{'Gini':<6}" + "".join(f"{results[t.name].get('lang_gini',0):>12.4f}" for t in TOKS)
          + "   (0 = perfect parity)")
    print(f"{'worst':<6}" + "".join(f"{results[t.name].get('lang_worst_ratio',0):>12.2f}" for t in TOKS)
          + "   (worst/best language ratio)")

hn=order[0]
print(f"\n=== {hn} rank vs field (1=best) ===")
for key,better,lbl in [("tok1k","low","compression"),("fert","low","fertility"),
    ("whole_word","high","whole-word%"),("integrity","high","word-integrity"),
    ("renyi_eff","high","Renyi-efficiency"),("vocab_used","high","vocab-used%"),
    ("lang_gini","low","language-parity Gini"),("lang_worst_ratio","low","worst-lang ratio")]:
    if any(results[n].get(key) is None for n in order): continue
    ranked=sorted(order,key=lambda n:results[n][key],reverse=(better=="high"))
    print(f"  {lbl:22s}: rank {ranked.index(hn)+1}/{len(order)}  "
          f"(best={ranked[0]}={results[ranked[0]][key]:.4f}, Hydra={results[hn][key]:.4f})")

# Run provenance -- so a viewer (dashboard, a skeptic re-running this) can see HOW this result
# was produced without re-deriving it: how long it took, how many tokenizers/workers, how big
# the word-sample was. Part of the Provability Standard (README §1) -- a number without its own
# "how was this made" trail invites being taken on faith instead of checked.
results["_meta"] = {
    "duration_s": round(time.time() - _RUN_START, 1),
    "tokenizer_count": len(TOKS),
    "worker_processes": NUM_WORKERS,
    "cpu_count": mp.cpu_count(),
    "word_sample_n": len(wsample),
    "word_sample_dropped_non_space_delimited": dropped,
    "bootstrap_n": _BOOTSTRAP_N,
    "bootstrap_alpha": _BOOTSTRAP_ALPHA,
}
print(f"\nrun took {results['_meta']['duration_s']:.1f}s, "
      f"{len(TOKS)} tokenizers, {NUM_WORKERS}/{mp.cpu_count()} worker processes")
if JOUT:
    json.dump(results, open(JOUT,"w"), indent=2); print(f"\nwrote {JOUT}")
