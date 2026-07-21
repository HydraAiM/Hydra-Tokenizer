#!/usr/bin/env python3
"""Larger, code-weighted corpus gather for a stronger dictionary.
Differences from gather_corpus.py:
  * Training docs are BATCHED into ~SHARD_MB files (not one-doc-per-file) -> ~1000x
    fewer inodes and much faster train-time IO at multi-GB scale.
  * Budgets are balanced across domains (code is multi-language via 12 langs of
    the-stack-dedup; diversity over code-weighting — richer general vocab).
Held-out eval stays one-doc-per-file under data_eval/<domain>/ (benchmark contract).
Env knobs: HYDRA_BUDGET_SCALE (x all train budgets), HYDRA_EVAL_SCALE (x eval docs),
           HYDRA_SHARD_MB (shard size, default 20)."""
import os, sys, glob, json, re, unicodedata
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from structural_preprocess import inject
from datasets import load_dataset


# MULTI-LANGUAGE code (owner directive: not just Python). the-stack-dedup is laid out as
# data/<lang>/. The code domain streams from all these langs round-robin, splitting its
# byte budget and eval docs evenly so the vocab learns cross-language code structure.
# Language lists live in corpus_langs.py (side-effect free) so that other modules -- e.g.
# benchmark_rigorous.py's per-language parity table -- can import them WITHOUT importing this
# script, which executes its entire gather at module level. Importing this file re-runs the
# gather and overwrites data_raw/data_eval; on 2026-07-16 that clobbered 69 shards mid-build.
from corpus_langs import (CODE_LANGS, WIKI_LANGS, WIKI_LANG_WEIGHTS, DOMAIN_BUDGET_MB,
                          MULTILING_BUDGET_MB, FINEWEB2_CFG)
import corpus_filters as FILT

# Register mix for multiling (2026-07-16). Each language draws HALF its budget from Wikipedia
# (encyclopedic) and half from FineWeb-2 (web), mirroring what English already gets. Both map to
# the SAME sub-source label -- the LANGUAGE -- because language is the axis corpus_sample balances
# and WIKI_LANG_WEIGHTS weights. The two registers then mix inside the language's byte target.
MULTILING_MIX = float(os.environ.get("HYDRA_FW2_FRAC", "0.5"))   # share of a lang's budget from FW2


def _multiling_sources():
    """(repo, kwargs, sub_label) per language per register. sub_label is the LANGUAGE, not the
    repo, so a language's identity survives having two sources."""
    out = []
    for l in WIKI_LANGS:
        out.append(("wikimedia/wikipedia", {"name": f"20231101.{l}"}, l))
        out.append(("HuggingFaceFW/fineweb-2", {"name": FINEWEB2_CFG[l]}, l))
    return out

# CHANGED 2026-07-20 (maintainer directive): default flipped from multilingual to English-only.
# The target model's current data mixture is English/code/math/tool-focused with no multilingual
# component, so multilingual vocab capacity was competing for slots against domains the model
# doesn't currently train on. Multilingual is now OPT-IN (HYDRA_MULTILING=1), additive on top of
# DOMAIN_BUDGET_MB via MULTILING_BUDGET_MB (see corpus_langs.py) rather than a reallocation away
# from it, so re-enabling it later for a scaled-up/multilingual target doesn't require relearning
# what the English-only budgets should be.
# Historical note (kept for provenance, no longer the rationale): budgets used to REALLOCATE
# rather than grow -- established 2026-07-16, at a fixed 96k vocab more data is not a lever (v3
# carried 8x v2's data and measured flat-to-slightly-worse on every metric) -- so v4 spent the
# same total budget on language diversity instead of redundant English volume. That lesson (data
# volume isn't a lever at fixed vocab) still holds; it's the MIX composition that changed.
MULTILING = os.environ.get("HYDRA_MULTILING", "0") != "0"

# (domain, sub_sources, text_fields, train_budget_MB, eval_docs, min_len)
# sub_sources = list of (repo, kwargs); budget/eval split evenly across the list.
if MULTILING:
    # Budgets come from corpus_langs.DOMAIN_BUDGET_MB so the gather and the sampler cannot drift
    # apart: the same numbers that decide how much of each domain is COLLECTED now also decide how
    # much of each domain the trainer actually EATS (corpus_langs.DOMAIN_WEIGHTS). Before v7 those
    # were unrelated -- SPECS declared the mix here, and the sampler re-mixed it by accident.
    _B = DOMAIN_BUDGET_MB
    SPECS = [
        ("code",           [("bigcode/the-stack-dedup", {"data_dir": f"data/{l}"}, l) for l in CODE_LANGS],
                           ["content"], _B["code"], 240, 200),
        ("code_reasoning", [("nvidia/OpenCodeReasoning", {"name": "split_0"}, "code_reasoning")], ["input", "output"], _B["code_reasoning"], 150, 200),
        ("web",            [("HuggingFaceFW/fineweb-edu", {"name": "sample-100BT"}, "web")], ["text"], _B["web"], 200, 400),
        ("wiki",           [("wikimedia/wikipedia", {"name": "20231101.en"}, "wiki")], ["text"], _B["wiki"], 120, 300),
        ("multiling",      _multiling_sources(), ["text"], MULTILING_BUDGET_MB, 480, 300),
        ("textbooks",      [("HuggingFaceTB/cosmopedia", {"name": "web_samples_v2"}, "textbooks")], ["text"], _B["textbooks"], 200, 300),
        ("math_reasoning", [("open-r1/OpenR1-Math-220k", {}, "math_reasoning")], ["problem", "solution"], _B["math_reasoning"], 200, 100),
        ("tool",           [("glaiveai/glaive-function-calling-v2", {}, "tool")], ["system", "chat"], _B["tool"], 100, 100),
        ("law",            [("common-pile/caselaw_access_project", {}, "law")], ["text"], _B["law"], 200, 300),
    ]
else:
    # CHANGED 2026-07-20: this branch used to hardcode its own budget numbers instead of reading
    # corpus_langs.DOMAIN_BUDGET_MB -- exactly the "two sources of truth that can silently drift"
    # shape every serious bug in this project has had (BUG 0's shard-domain mismatch, the GHOST_
    # RESERVE bug). The MULTILING branch above already learned this lesson in v7; this branch
    # never got the same fix, presumably because it was the less-used path. Now single-sourced
    # from the same _B = DOMAIN_BUDGET_MB the sampler's DOMAIN_WEIGHTS is built from, so the
    # gather and the trainer's mix can no longer disagree about what "English-only" means.
    _B = DOMAIN_BUDGET_MB
    # BUG FOUND + FIXED 2026-07-20 (surfaced live: crashed on first run with the new default --
    # "ValueError: not enough values to unpack (expected 3, got 2)"). This branch's sub_sources
    # tuples were missing their 3rd element (the sub-source label main()'s loop unpacks as `sub`,
    # used for shard_domains/label_of() -- see main()'s comment on why domain alone isn't enough).
    # The MULTILING branch above has always carried this element correctly; this branch never
    # needed it to work before today because HYDRA_MULTILING defaulted to 1, so this branch was
    # dead code -- same "the less-used path never learned the lesson" shape as the DOMAIN_BUDGET_MB
    # fix just above. Labels mirror the multiling branch: sub = language for the multi-repo `code`
    # entry, sub = domain name for every single-source entry.
    SPECS = [
        ("code",           [("bigcode/the-stack-dedup", {"data_dir": f"data/{l}"}, l) for l in CODE_LANGS],
                           ["content"], _B["code"], 240, 200),
        ("code_reasoning", [("nvidia/OpenCodeReasoning", {"name": "split_0"}, "code_reasoning")], ["input", "output"], _B["code_reasoning"], 150, 200),
        ("web",            [("HuggingFaceFW/fineweb-edu", {"name": "sample-100BT"}, "web")], ["text"], _B["web"], 200, 400),
        ("wiki",           [("wikimedia/wikipedia", {"name": "20231101.en"}, "wiki")], ["text"], _B["wiki"], 200, 300),
        ("textbooks",      [("HuggingFaceTB/cosmopedia", {"name": "web_samples_v2"}, "textbooks")], ["text"], _B["textbooks"], 200, 300),
        ("math_reasoning", [("open-r1/OpenR1-Math-220k", {}, "math_reasoning")], ["problem", "solution"], _B["math_reasoning"], 200, 100),
        ("tool",           [("glaiveai/glaive-function-calling-v2", {}, "tool")], ["system", "chat"], _B["tool"], 100, 100),
        # NEW 2026-07-20 (owner directive: 40% general / 25% math+reasoning / 25% code+reasoning /
        # 5% tool+reasoning / 5% law). common-pile/caselaw_access_project verified loadable this
        # session (modern parquet format, US federal case law) -- several other legal-corpus
        # candidates (pile-of-law/pile-of-law, joelniklaus/eurlex_resources) are script-based and
        # no longer loadable under this datasets library version; free-law/Caselaw_Access_Project
        # is gated.
        ("law",            [("common-pile/caselaw_access_project", {}, "law")], ["text"], _B["law"], 200, 300),
    ]

BUDGET_SCALE = float(os.environ.get("HYDRA_BUDGET_SCALE", "1.0"))
EVAL_SCALE = float(os.environ.get("HYDRA_EVAL_SCALE", "1.0"))
# Shard size is measured in UTF-8 BYTES as of v7 (it counted CHARACTERS before). Two reasons:
#  * the training budget in corpus_sample is bytes, so char-sized shards made the budget
#    unpredictable -- a 20MB CJK shard lands as ~60MB on disk (~3 B/char);
#  * selection granularity. At a 1.75GB budget multiling's whole allocation is ~485MB; with
#    ~60MB shards that is 8 shards to cover 10 languages, so some language MUST get zero no
#    matter how correct the allocator is. 8MB byte-shards give every language 4-8 shards.
# Smaller shards cost only inode count and a little IO; they buy the balance BUG B is about.
SHARD_BYTES = int(float(os.environ.get("HYDRA_SHARD_MB", "8")) * 1024 * 1024)

# --- CJK pre-token bounding (BUG C Stage 1 attempt, 2026-07-18) ---
# The Rust ByteLevel pre-tokenizer's GPT-2 regex (\p{L}+) never splits CJK because there are no
# spaces, making entire clauses into single pre-tokens (up to 321 bytes for Chinese). The trainer
# holds ~32B per byte of every UNIQUE word, so CJK costs ~12x English per corpus byte.
# Inserting U+200B (ZERO WIDTH SPACE) every N CJK characters acts as an artificial word boundary
# — U+200B is category Cf (format), not L, so \p{L}+ stops there. The text remains visually
# identical; decode() sees the same U+200B byte in the stream.
#
# HONEST FINDING 2026-07-18: this reduces MAX pretoken length (321→138 bytes, eliminating the
# pathological worst case) but does NOT materially reduce symbol table memory (cost_ratio 22.3→22.2,
# ~0.5% reduction on zh). Reason: splitting a 300-byte CJK pretoken into 10×30-byte chunks creates
# 10 near-unique entries instead of 1 — sum(len(uniq_words)), the actual memory driver, stays
# approximately constant. The OOM fix is the 30G cap + memory preflight + linear budget scaling.
# This bounding is still useful as cheap insurance (<1% overhead) and eliminates the single worst
# pathological pre-token entries, but it is NOT the BUG C structural fix it was hypothesized to be.
_CJK_BOUND_RE = re.compile(
    r"[一-鿿㐀-䶿"       # Han (CJK Unified + Extension A)
    r"぀-ゟ゠-ヿ"       # Hiragana / Katakana
    r"가-힯"                    # Hangul syllables
    r"]"
)
_CJK_BOUND_CHARS = int(os.environ.get("HYDRA_CJK_BOUND_CHARS", "32"))  # match bpe_core._CJK_MAX_CHARS

# Real CJK word segmentation (2026-07-19, HANDOVER.md §-3) -- default OFF, opt-in per research
# run only. Imported lazily / conditionally so a normal default-config gather never needs
# jieba/fugashi installed at all.
_CJK_REAL_SEGMENT = os.environ.get("HYDRA_CJK_REAL_SEGMENT", "0") == "1"
if _CJK_REAL_SEGMENT:
    import cjk_segment as CJK_SEG


def _bound_cjk_runs(text: str, max_chars: int = _CJK_BOUND_CHARS) -> str:
    """Insert U+200B every `max_chars` CJK characters within CJK-only runs.

    A CJK-only run is a maximal contiguous span of text where every character is Han, Kana,
    or Hangul. Non-CJK characters (ASCII letters, digits, punctuation, whitespace) act as
    natural boundaries and are left untouched. This ensures the GPT-2 ByteLevel regex splits
    at U+200B, bounding each pre-token to ~max_chars CJK characters and preventing the Rust
    trainer's symbol table from exploding.

    Only IMPLICIT CJK boundaries (no whitespace exists to split on) are created — a CJK run
    of ≤max_chars is never split, and non-CJK text is never touched. The structural markers
    <|indent|>/<|dedent|>/<|newline|> are not CJK characters, so they also act as natural
    boundaries.

    Tested: '你好世界这是一个测试' (10 CJK chars, max_chars=4) → '你好世界​这是一个​测试'
    Non-CJK: 'hello world' → 'hello world' (unchanged)
    Mixed: 'hello你好world' → 'hello你好world' (unchanged — CJK run ≤4, Latin word boundaries)
    """
    if not text or max_chars <= 0:
        return text
    out = []
    i = 0
    while i < len(text):
        # Find the start of a CJK run
        if _CJK_BOUND_RE.match(text[i]):
            j = i
            while j < len(text) and _CJK_BOUND_RE.match(text[j]):
                j += 1
            run_len = j - i
            if run_len > max_chars:
                # Split this run every max_chars characters with U+200B
                for k in range(i, j, max_chars):
                    out.append(text[k:k + max_chars])
                    if k + max_chars < j:
                        out.append("​")  # ZERO WIDTH SPACE
            else:
                out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def main():
    """Run the gather. Guarded so that importing this module does NOT
    execute it -- see corpus_langs.py for why that matters."""
    os.makedirs("data_raw", exist_ok=True)
    os.makedirs("data_eval", exist_ok=True)
    global fid, buf, buf_bytes, grand_bytes
    fid = 0
    grand_bytes = 0
    buf, buf_bytes = [], 0
    # Shard filenames carry no domain, so record fid -> [domain, sub_source] as we write. WITHOUT
    # this, corpus_sample.label_of() cannot recover a domain, and its byte-budgeted selection
    # silently degrades to lexicographic truncation that drops whole domains from training
    # (2026-07-16: cost the v4+v5 builds every multilingual shard). corpus_sample now refuses
    # to sample rather than guess, so this manifest is REQUIRED, not a nicety.
    #
    # v7 records the SUB-SOURCE too (the wiki language, the programming language). Domain alone
    # was not enough: `multiling` is one domain holding 204 single-language shards, so balancing
    # domains still let the sampler draw a random 10 of them -- zero Hindi, zero Arabic, zero
    # Russian at a 1.75GB budget, which is exactly the set of languages that regressed in v6
    # (BUG B). You cannot balance, or weight, what you cannot name.
    shard_domains = {}
    def flush(domain, sub):
        global fid, buf, buf_bytes
        if not buf:
            return
        name = f"f{fid}.txt"
        with open(f"data_raw/{name}", "w", encoding="utf-8") as w:
            w.write("\n".join(buf))
        shard_domains[name] = [domain, sub]
        fid += 1; buf = []; buf_bytes = 0

    for domain, sub_sources, fields, budget_mb, eval_docs, min_len in SPECS:
        budget = int(budget_mb * 1024 * 1024 * BUDGET_SCALE)
        eval_docs = max(1, int(eval_docs * EVAL_SCALE))
        ev_dir = f"data_eval/{domain}"
        os.makedirs(ev_dir, exist_ok=True)
        n_sub = len(sub_sources)
        # TRAIN budget split: weighted per language for multiling (density weighting), even
        # elsewhere. EVAL split stays even so every language is estimated on a comparable sample.
        if domain == "multiling":
            # Weight per (language, register): the language's weight split across its two
            # registers. Wikipedia is capped by what exists (hi's is exhausted at 60% of budget),
            # so any shortfall simply leaves that language's FineWeb-2 half to carry more --
            # which is the entire point of adding it.
            weights = [WIKI_LANG_WEIGHTS.get(sub, 1.0)
                       * ((1.0 - MULTILING_MIX) if repo.startswith("wikimedia") else MULTILING_MIX)
                       for repo, _, sub in sub_sources]
        else:
            weights = [1.0] * n_sub
        wsum = sum(weights) or 1.0
        # EVAL STAYS WIKIPEDIA-ONLY AND BYTE-IDENTICAL, on purpose. data_eval is the ruler every
        # stored v4/v6/v7/v8 quality_*.json was measured against; move it and every published
        # comparison silently becomes cross-ruler nonsense (run_build.sh guard 3 exists to catch
        # exactly that). The register mix is a TRAINING change, so only training docs may see it.
        # Naively splitting eval across all 20 sub-sources would have put FineWeb-2 into HALF the
        # multilingual eval -- 24 docs per source instead of 48 per language -- and invalidated
        # every baseline on disk. So: only the wikipedia sources contribute eval, at the same
        # 480/10 = 48 per language as before, and the quality filter below is applied to TRAIN
        # docs ONLY (an eval doc that the filter would reject must still be in the eval, or the
        # ruler moved).
        if domain == "multiling":
            eval_subs = {si for si, (repo, _, _) in enumerate(sub_sources)
                         if repo.startswith("wikimedia")}
        else:
            eval_subs = set(range(n_sub))
        sub_eval = max(1, eval_docs // max(len(eval_subs), 1))
        got_bytes, got_train, got_eval = 0, 0, 0
        sub_eval_counts = []                        # actual eval docs delivered per EVAL sub-source
        for si, (repo, kw, sub) in enumerate(sub_sources):
            sub_budget = int(budget * weights[si] / wsum)   # weighted per-language byte budget
            s_bytes, s_eval, s_rej = 0, 0, Counter()
            try:
                split = "split_0" if repo.endswith("OpenCodeReasoning") else "train"
                ds = load_dataset(repo, split=split, streaming=True, **kw)
                for ex in ds:
                    text = "\n\n".join(str(ex.get(f) or "") for f in fields).strip()
                    # NFC unicode normalization (train+eval): collapses composed/decomposed
                    # variants of the same character so BPE never spends a merge on a
                    # normalization artifact. Applied to DATA, not as a tokenizer normalizer,
                    # so the byte-level round-trip stays lossless. No-op on ASCII/structural
                    # markers. (Measured on this corpus: ~0.009% of docs change -- cheap
                    # insurance, negligible effect here, real only on non-NFC sources.)
                    text = unicodedata.normalize("NFC", text)
                    if len(text) < min_len:        # unchanged gate -> eval stays byte-identical
                        continue
                    want_eval = sub_eval if si in eval_subs else 0
                    if s_eval < want_eval:         # held-out eval first (disjoint, one-per-file)
                        with open(f"{ev_dir}/e{got_eval}.txt", "w", encoding="utf-8") as w:
                            w.write(text)
                        s_eval += 1; got_eval += 1
                        continue
                    if s_bytes >= sub_budget:
                        break
                    # QUALITY FILTER — TRAINING DOCS ONLY (multiling, 2026-07-16). FineWeb-2 is raw
                    # web text and needs a garbage gate Wikipedia never did. The gate is
                    # SCRIPT-aware but the quality bar is IDENTICAL for every language: a filter
                    # stricter on one language biases per-language parity, which is the metric this
                    # project competes on — BUG B's failure mode re-sourced from the corpus.
                    # Measured keep rate on raw FineWeb-2: 95-99% across all ten languages.
                    # It runs AFTER the eval branch on purpose: filtering eval would move the ruler.
                    # English domains are NOT filtered — fineweb-edu is classifier-filtered
                    # upstream, and changing them would confound this rebuild.
                    if domain == "multiling":
                        why = FILT.reject_multiling(text, sub, min_len)
                        if why:
                            s_rej[why] += 1
                            continue
                    # CJK real word segmentation (2026-07-19, HYDRA_CJK_REAL_SEGMENT=1, default
                    # OFF) — the BUG C structural fix attempt. Real jieba/fugashi word boundaries
                    # for zh/ja, MEASURED to cut the unique-pretoken-byte RAM driver -93.5%/-91.2%
                    # (vs the char-chop below, confirmed ~0%) but at a REAL, scale-worsening
                    # compression cost (+23-31% tok/1k, see cjk_segment.py / HANDOVER.md §-3).
                    # NOT the default: this is for a deliberate research run, not silently applied.
                    # REQUIRES the same segmentation at encode time (benchmark_rigorous.py must
                    # route through cjk_segment too) or the shipped tokenizer scores +34% WORSE —
                    # never enable this without also using the matching encode-side wrapper.
                    if domain == "multiling" and _CJK_REAL_SEGMENT and sub in ("zh", "ja"):
                        text = CJK_SEG.segment_cjk(text, sub)
                    # CJK pre-token bounding (2026-07-18): insert U+200B every 32
                    # CJK characters within CJK-only runs. The GPT-2 regex splits at U+200B (Cf, not L),
                    # bounding each pre-token length. MEASURED (~0.5% symbol table reduction on zh):
                    # eliminates pathological 321-byte pretokens at ~0.7% character overhead. NOT a
                    # BUG C structural fix (unique count barely changes) — keeps the preflight guard.
                    # Only applied to multiling training docs. Skipped for zh/ja when real
                    # segmentation already ran above (redundant — segmentation already bounds them).
                    elif domain == "multiling":
                        text = _bound_cjk_runs(text)
                    inj = inject(text)             # training corpus is structurally injected
                    # buf_bytes counts UTF-8 BYTES (v7; it counted chars before) so shards land at
                    # a predictable size on disk whatever the script -- see SHARD_BYTES.
                    buf.append(inj); buf_bytes += len(inj.encode("utf-8"))
                    s_bytes += len(text); got_bytes += len(text); got_train += 1
                    if buf_bytes >= SHARD_BYTES:
                        flush(domain, sub)
            except Exception as e:
                tag = kw.get("data_dir") or kw.get("name") or repo
                print(f"[{domain}:{tag}] FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
            if s_rej:
                # Print what the filter threw away, per source. A filter that silently eats a
                # language is the single easiest way to recreate BUG B from the corpus side, so
                # its rejections are logged, not assumed.
                tag = kw.get("data_dir") or kw.get("name") or repo
                tot_r = sum(s_rej.values())
                print(f"   [{domain}:{tag}] filtered {tot_r} docs: "
                      + ", ".join(f"{k}={v}" for k, v in s_rej.most_common(4)), flush=True)
            # Flush after every SUB-SOURCE, not just every domain. Before v7 the buffer carried
            # across sub-sources, so the shard at each language boundary held two languages and no
            # single label could be honest about it. Now every shard is single-language, which is
            # what lets the manifest above mean what it says. Costs one short remainder shard per
            # sub-source (~28 shards of ~2000).
            flush(domain, sub)
            if si in eval_subs:                     # only eval-contributing sources are recorded,
                sub_eval_counts.append(s_eval)      # so the manifest stays 1:1 with WIKI_LANGS
        # Manifest of actual per-language eval counts, so benchmark_rigorous slices the
        # per-language table by REAL boundaries instead of assuming uniform counts (a language
        # that under-delivers would otherwise silently shift every subsequent language's label).
        if domain == "multiling":
            with open(f"{ev_dir}/_lang_eval_counts.json", "w") as w:
                json.dump([[l, c] for l, c in zip(WIKI_LANGS, sub_eval_counts)], w)
        grand_bytes += got_bytes
        print(f"[{domain}] train={got_train} docs / {got_bytes/1e6:.1f}MB | eval={got_eval} "
              f"({n_sub} sub-source(s))", flush=True)

    with open("data_raw/_shard_domains.json", "w") as w:
        json.dump(shard_domains, w, indent=0, sort_keys=True)

    tot = sum(os.path.getsize(f) for f in glob.glob("data_raw/*.txt"))
    print(f"TOTAL train corpus: {len(glob.glob('data_raw/*.txt'))} shard files / {tot/1e6:.1f}MB "
          f"(raw content {grand_bytes/1e6:.1f}MB)", flush=True)
    # Per-domain BYTES, because the budget in corpus_sample is byte-based while everything above
    # counts chars -- CJK runs ~3 B/char, so multiling's char share badly understates its weight
    # in the training budget (3560MB of chars = 7.4GB on disk).
    dom_bytes, dom_shards = {}, {}
    for name, (dom, sub) in shard_domains.items():
        dom_bytes[dom] = dom_bytes.get(dom, 0) + os.path.getsize(f"data_raw/{name}")
        dom_shards[dom] = dom_shards.get(dom, 0) + 1
    print("shard manifest: " + ", ".join(f"{d}={dom_shards[d]}sh/{b/1e9:.2f}GB"
                                         for d, b in dom_bytes.items()), flush=True)
    # Per-LANGUAGE supply for multiling. This is the number BUG B was invisible in: the sampler
    # can only balance languages that actually reached disk with enough shards to draw from.
    ml = {}
    for name, (dom, sub) in shard_domains.items():
        if dom == "multiling":
            b, n = ml.get(sub, (0, 0))
            ml[sub] = (b + os.path.getsize(f"data_raw/{name}"), n + 1)
    if ml:
        print("multiling supply: " + ", ".join(f"{s}={n}sh/{b/1e6:.0f}MB"
                                               for s, (b, n) in sorted(ml.items())), flush=True)
        missing = [l for l in WIKI_LANGS if l not in ml]
        if missing:
            print(f"WARNING: {len(missing)} language(s) delivered NO shards: {missing} "
                  f"-- the sampler cannot balance what was never gathered", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()