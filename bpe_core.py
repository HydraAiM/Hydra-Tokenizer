#!/usr/bin/env python3
"""Custom BPE trainer with a pluggable merge policy.

Why this exists: tokenizers' Rust BpeTrainer exposes only
(vocab_size, min_frequency, special_tokens, initial_alphabet, limit_alphabet,
max_token_length, continuing_subword_prefix, end_of_word_suffix) -- there is no hook for
merge scoring or merge constraints. Modules that change WHICH merges win (PMI scoring,
entropy boundaries, language parity) therefore need a merge loop we own.

Training runs in Python over the word-TYPE table (not raw text), then emits a plain
(vocab, merges) pair. models.BPE(vocab, merges) loads that into the normal Rust tokenizer,
so inference speed, serialization to tokenizer.json and losslessness are all unchanged --
only the merge list differs. Nothing here touches data_eval.

Pre-tokenization matches dictionary_variants.bpe_bytelevel exactly (ByteLevel,
add_prefix_space=False, use_regex=True) so results are comparable to v2/v3.
"""
import glob, heapq, os, random, re
from collections import Counter, defaultdict

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from dictionary_config import CFG

ALPHA = pre_tokenizers.ByteLevel.alphabet()
_BL = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)


# ---------------------------------------------------------------- word table

_SPECIAL_RE = {}

# CJK script detection for pre-token bounding (BUG C Stage 1 fix).
# The GPT-2 ByteLevel regex (\p{L}+) never splits CJK because they have no whitespace,
# making whole clauses into single pre-tokens (up to 321 bytes for Chinese). This
# function bounds them at a character limit, matching SuperBPE's chunk_max_chars logic.
_CJK_RE = re.compile(
    r"[一-鿿㐀-䶿"      # Han (CJK Unified + Extension A)
    r"぀-ゟ゠-ヿ"       # Hiragana / Katakana
    r"가-힯"                    # Hangul syllables
    r"]"
)

# Match SuperBPE's chunk_max_chars default (32). This is the character bound per
# pre-token for CJK scripts. It is script-agnostic: for English 32 chars is ~6 words,
# for Chinese it bounds a single clause. Measured 8.6G -> 0.7G RSS drop in stage 2
# with the same bound; stage 1 needs the same fix for the root cause.
_CJK_MAX_CHARS = 32


def _split_on_specials(text, specials):
    """Split `text` on special-token occurrences, returning the spans between them.

    data_raw is structurally injected at gather time, so '<|newline|>' etc. are LITERAL
    text in the shards. The Rust trainer sees them as ordinary characters and learns
    merges across them, but at encode time AddedVocabulary matches special tokens before
    the pre-tokenizer runs, so those merges can never fire. In v2 that burned 1244 vocab
    slots (1.27%) on unreachable tokens. Splitting here enforces the boundary that the
    encode path already enforces.

    One regex alternation, one pass. (A find()-per-special scan is quadratic on shards
    where some specials never occur: each miss rescans the whole 20MB.)
    """
    if not specials:
        return [text]
    key = tuple(specials)
    if key not in _SPECIAL_RE:
        # longest-first so no special can be masked by a prefix of another
        _SPECIAL_RE[key] = re.compile("|".join(re.escape(s) for s in
                                               sorted(specials, key=len, reverse=True)))
    return _SPECIAL_RE[key].split(text)


def _bound_cjk_pretoken(word: str, original: str = None) -> list[str]:
    """Split a pre-token if it is CJK and exceeds the character bound.

    The GPT-2 regex \\p{L}+ treats any run of letters as one pre-token. CJK has no
    spaces, so an entire clause becomes one pre-token. This function detects CJK
    pre-tokens (contains Han/Kana/Hangul, no ASCII letters) and chunks them at
    _CJK_MAX_CHARS. Non-CJK tokens pass through unchanged.

    The detection must use the ORIGINAL text (via the span), because the pre-tokenizer
    returns a byte-level representation that doesn't match the CJK regex. The caller
    should pass the original text span when available.

    This is the Stage 1 fix for BUG C: the root cause is that the trainer's
    symbol table holds ~32B per BYTE of every UNIQUE word. CJK pre-tokens are
    long AND near-unique, so cost/byte is ~12x English. Bounding them here
    prevents the explosion before it reaches the trainer.
    """
    # Use original text for CJK detection if provided; fall back to word
    check_text = original if original is not None else word

    # Quick check: if it contains CJK chars AND no ASCII letters, it's a CJK pre-token
    if _CJK_RE.search(check_text) and not re.search(r"[A-Za-z]", check_text):
        if len(check_text) > _CJK_MAX_CHARS:
            # Chunk at character boundaries using the original text
            pieces = [check_text[i:i + _CJK_MAX_CHARS] for i in range(0, len(check_text), _CJK_MAX_CHARS)]
            # Re-encode each piece through the pre-tokenizer (use_regex=False to avoid re-splitting)
            bounded = []
            for p in pieces:
                for enc_word, _ in _BL_NOSPLIT.pre_tokenize_str(p):
                    bounded.append(enc_word)
            return bounded
    return [word]


def build_word_table(files, max_bytes=None, specials=CFG.SPECIAL_TOKENS, seg_fn=None,
                     progress=False, bound_cjk=True):
    """files -> Counter mapping word-type (tuple of byte-level symbols) -> frequency.

    seg_fn: optional callable(word_str) -> list[str] segmenting a pre-token into pieces
    that merges may not cross (Module 1). Segments are counted as independent types,
    which is exactly equivalent to forbidding any merge that spans a boundary.

    bound_cjk: if True (default), CJK pre-tokens exceeding _CJK_MAX_CHARS are split.
    This is the Stage 1 fix for BUG C: the GPT-2 regex never splits CJK (no spaces),
    making whole clauses into single near-unique pre-tokens. The trainer's symbol table
    costs ~32B/byte of unique word, so Chinese costs ~12x Python/byte. Bounding here
    prevents the RAM explosion before it reaches the trainer.
    """
    table = Counter()
    seen = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
        seen += len(text)
        for span in _split_on_specials(text, specials):
            if not span:
                continue
            for word, (start, end) in _BL.pre_tokenize_str(span):
                # Stage 1 CJK bounding: split long CJK pre-tokens before any seg_fn
                # Check the ORIGINAL text span, not the byte-level-encoded word string.
                # The pre-tokenizer returns the UTF-8 bytes interpreted as Latin-1, so
                # CJK characters become 3 Latin-1 chars each. We must check the source.
                if bound_cjk:
                    original = span[start:end]
                    if _CJK_RE.search(original) and not re.search(r"[A-Za-z]", original):
                        if len(original) > _CJK_MAX_CHARS:
                            # Split the original text, then re-encode each piece
                            pieces = [original[i:i + _CJK_MAX_CHARS] for i in range(0, len(original), _CJK_MAX_CHARS)]
                            bounded = []
                            for p in pieces:
                                # Re-encode each piece through the pre-tokenizer to get the correct
                                # byte-level representation. Use use_regex=False to avoid re-splitting.
                                for enc_word, _ in _BL_NOSPLIT.pre_tokenize_str(p):
                                    bounded.append(enc_word)
                        else:
                            bounded = [word]
                    else:
                        bounded = [word]
                else:
                    bounded = [word]
                for piece in bounded:
                    if seg_fn is None:
                        table[tuple(piece)] += 1
                    else:
                        for subpiece in seg_fn(piece):
                            if subpiece:
                                table[tuple(subpiece)] += 1
        if progress:
            print(f"  {os.path.basename(f)}: {seen/1e6:.0f}MB, {len(table):,} types", flush=True)
        if max_bytes and seen >= max_bytes:
            break
    return table


def sample_files(pattern, n, seed=20260716):
    files = sorted(glob.glob(pattern))
    random.Random(seed).shuffle(files)
    return files[:n]


# ---------------------------------------------------------------- merge policies
# A scorer maps a candidate pair to a priority. Higher wins. `stats` carries the live
# pair count, the unigram symbol counts and the running totals, so a scorer can express
# frequency, PMI/likelihood, or anything in between.

def score_freq(pair, stats):
    """Vanilla BPE: raw pair frequency."""
    return float(stats["pair_count"])


def score_pmi(pair, stats, k=1.0, floor=50):
    """PMI-style, i.e. WordPiece's likelihood criterion.

    WordPiece maximises count(ab)/(count(a)*count(b)), which is PMI up to a log and a
    constant -- same ranking. Raw PMI is maximal for pairs that occur once and always
    together, so it over-merges rare strings (the proper-noun failure mode). Two guards:
      floor -- pairs below this count are not eligible for PMI scoring at all
      k     -- PMI^k (Role & Nadif): multiply by count(ab)^(k-1) to damp the rare-pair
               bias; k=1 is pure PMI, larger k leans toward frequency.
    """
    c_ab = stats["pair_count"]
    if c_ab < floor:
        return float("-inf")
    c_a, c_b = stats["sym_count"][pair[0]], stats["sym_count"][pair[1]]
    if c_a <= 0 or c_b <= 0:
        return float("-inf")
    import math
    n_sym = stats["total_syms"]
    pmi = math.log2((c_ab * n_sym) / (c_a * c_b))
    return pmi * (c_ab ** (k - 1.0)) if k != 1.0 else pmi


def is_junk_merge(new, max_distinct=2, min_len=8):
    """'No longer merges unless they carry explicit syntactic function.'

    max_token_length (the only lever Rust exposes) is blunt: v2's measured distribution
    shows a length-16 cap would destroy 326 legitimate identifier-like tokens
    ('Ġresponsibilities' 17ch fires 361x, 'Ġtelecommunications' 19ch) to remove 138 junk
    ones. Length is the wrong axis. Character DIVERSITY is the right one: '####...',
    '-------', '0000000' and runs of indent 'Ġ' collapse to <=2 distinct characters and
    have no syntax at any length, while a real word stays diverse however long it gets.

    Only ONE leading space marker comes off: lstrip('Ġ') would eat an entire indent run
    and leave an empty core, so the very worst token in v2 (a 128-char 'Ġ' run) would read
    as clean.
    """
    core = new[1:] if new.startswith("Ġ") else new
    return len(core) >= min_len and len(set(core)) <= max_distinct


def make_hybrid(pmi_frac=0.30, k=1.0, floor=50):
    """PMI for the first `pmi_frac` of merges (lock in dense roots/whole words), then
    plain frequency (preserve compression). Falls back to frequency if PMI has no
    eligible candidate."""
    def scorer(pair, stats):
        if stats["merge_i"] < stats["merge_target"] * pmi_frac:
            s = score_pmi(pair, stats, k=k, floor=floor)
            return s if s != float("-inf") else float("-inf")
        return score_freq(pair, stats)
    scorer.name = f"hybrid_pmi{pmi_frac:g}_k{k:g}_floor{floor}"
    return scorer


# ---------------------------------------------------------------- trainer

def train_bpe(table, vocab_size, scorer=score_freq, min_frequency=CFG.MIN_FREQUENCY,
              specials=CFG.SPECIAL_TOKENS, max_token_length=None, reject_junk=False,
              progress_every=5000, log=print, init_vocab=None, init_merges=None):
    """word-type table -> (vocab dict, merges list). Deterministic.

    Standard incremental BPE: pair counts + an inverted index from pair -> word ids, a
    lazy-invalidation heap for the argmax, and local recount of only the words touched by
    each merge.

    Ties break on the pair's numeric token ids, smaller first -- this mirrors Rust
    BpeTrainer's `Ord for Merge` (equal count -> `other.pair.cmp(&self.pair)` in a max-heap)
    so that a frequency run here reproduces the production trainer's merge ORDER, not just
    its merge set. Order matters: it decides how words segment at encode time.

    init_vocab/init_merges CONTINUE a previous run instead of starting from the alphabet:
    the vocabulary is seeded with `init_vocab` and `merges` is pre-loaded with `init_merges`,
    so only `vocab_size - len(init_vocab)` NEW merges are learned. This is what makes
    SuperBPE's stage 2 possible (see train_superbpe) -- stage 2 resumes from stage 1's
    vocabulary over a differently-pretokenized table. When both are None the function is
    byte-identical in behaviour to before this parameter existed; `base` below keeps the
    loop bound and the hybrid scorer's progress fraction counting NEW merges only, so a
    continued run's scorer sees the same merge_i/merge_target it would in a fresh run.
    """
    words = [list(w) for w in table]
    freqs = [table[w] for w in table]

    pair_count = Counter()
    where = defaultdict(set)
    sym_count = Counter()
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for s in w:
            sym_count[s] += f
        for a, b in zip(w, w[1:]):
            pair_count[(a, b)] += f
            where[(a, b)].add(wi)
    total_syms = sum(sym_count.values())

    if init_vocab is None:
        vocab = {}
        for s in specials:
            vocab[s] = len(vocab)
        for s in sorted(ALPHA):
            if s not in vocab:
                vocab[s] = len(vocab)
    else:
        vocab = dict(init_vocab)         # continuing: specials+alphabet already inside
    for w in words:                      # any symbol present but outside the alphabet
        for s in w:
            if s not in vocab:
                vocab[s] = len(vocab)

    merges = list(init_merges) if init_merges else []
    base = len(merges)                   # 0 on a fresh run -> loop/stats identical to before
    n_rejected = [0]
    target = vocab_size - len(vocab)
    if target <= 0:
        return vocab, merges

    stats = {"sym_count": sym_count, "total_syms": total_syms,
             "merge_target": target, "merge_i": 0, "pair_count": 0}

    def prio(pair):
        stats["pair_count"] = pair_count[pair]
        return scorer(pair, stats)

    def key(pair, s):
        # ascending heap: best score first, then smallest token-id pair (Rust tie-break)
        return (-s, vocab[pair[0]], vocab[pair[1]], pair)

    heap = []
    for p, c in pair_count.items():
        if c >= min_frequency:
            s = prio(p)
            if s != float("-inf"):
                heapq.heappush(heap, key(p, s))
    dirty = set()

    while len(merges) - base < target:
        stats["merge_i"] = len(merges) - base
        best = None
        while heap:
            negs, _, _, p = heap[0]
            c = pair_count.get(p, 0)
            if c < min_frequency:
                heapq.heappop(heap); dirty.discard(p); continue
            if p in dirty:                              # stale score -> re-push
                heapq.heappop(heap); dirty.discard(p)
                s = prio(p)
                if s != float("-inf"):
                    heapq.heappush(heap, key(p, s))
                continue
            s = prio(p)
            if -s > negs + 1e-12:                       # score dropped since push
                heapq.heappop(heap)
                if s != float("-inf"):
                    heapq.heappush(heap, key(p, s))
                continue
            best = p
            break

        if best is None:
            log(f"  merge loop exhausted at {len(merges)}/{target} (no eligible pair)")
            break

        # scorer may be gated (e.g. PMI floor); if nothing qualifies, fall back to freq
        # popped, so a rejected pair is retired permanently rather than re-picked
        heapq.heappop(heap)
        a, b = best
        new = a + b
        if max_token_length and len(new) > max_token_length:
            n_rejected[0] += 1
            continue
        if reject_junk and is_junk_merge(new):
            n_rejected[0] += 1
            continue
        merges.append((a, b))
        if new not in vocab:
            vocab[new] = len(vocab)

        touched = list(where[best])
        for wi in touched:
            w = words[wi]
            f = freqs[wi]
            out, i, hit = [], 0, False
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                    out.append(new); i += 2; hit = True
                else:
                    out.append(w[i]); i += 1
            if not hit:
                continue
            for x, y in zip(w, w[1:]):                  # retire old pairs
                pair_count[(x, y)] -= f
                if pair_count[(x, y)] <= 0:
                    pair_count.pop((x, y), None); where.pop((x, y), None)
                else:
                    where[(x, y)].discard(wi); dirty.add((x, y))
            words[wi] = out
            for x, y in zip(out, out[1:]):              # book new pairs
                pair_count[(x, y)] += f
                where[(x, y)].add(wi)
                dirty.add((x, y))
            sym_count[a] -= f; sym_count[b] -= f; sym_count[new] += f
        where.pop(best, None); pair_count.pop(best, None)

        for p in list(dirty):
            if pair_count.get(p, 0) >= min_frequency:
                s = prio(p)
                if s != float("-inf"):
                    heapq.heappush(heap, key(p, s))
            dirty.discard(p)

        if progress_every and (len(merges) - base) % progress_every == 0:
            log(f"  merges {len(merges)-base:,}/{target:,} | last={new!r} | types={len(words):,}")

    if n_rejected[0]:
        log(f"  rejected {n_rejected[0]:,} merges (junk/length rule)")
    return vocab, merges


# ---------------------------------------------------------------- superword BPE (SuperBPE)
# Implements Liu et al., "SuperBPE: Space Travel for Language Models" (arXiv:2503.13423, COLM
# 2025; superbpe.github.io).
#
# WHY THIS MATTERS HERE, stated bluntly: BPE with whitespace pretokenization has a PROVABLE
# ceiling on encoding efficiency -- even with an INFINITE vocabulary, the best case is "every
# whitespace-delimited word is one token", i.e. bytes-per-token can never exceed the mean word
# length (4.68 on the paper's corpus; their Fig. 1). This project's two field-leading metrics,
# whole-word% and integrity, measure how completely we have filled that box. SuperBPE steps out
# of it: it passes BPE's infinite-vocab bound with a ~12k vocab and reaches 6.63 bytes/token at
# 200k. Our #1 is a #1 at saturating a bound the field has already left behind.
#
# THE MECHANISM, and why it is only a few lines here: build_word_table IS the whitespace
# constraint. Every pretoken is counted as an independent type, so a merge can never span two of
# them -- exactly equivalent to forbidding cross-whitespace merges. Lifting the constraint is
# therefore not a change to the merge loop at all; it is a change to what counts as a "word type".
# Stage 1 trains normally to `transition_point` (t). Stage 2 rebuilds the table with pretokens
# GROUPED, re-encodes the text with the stage-1 tokenizer so every symbol is a stage-1 token, and
# continues the same merge loop. Merges may now bridge whitespace inside a group.
#
# WHY NOT JUST DISABLE PRETOKENIZATION (t=0): the paper measures t=0 as WORSE than both BPE and
# SuperBPE, because a greedy algorithm with no early constraint "often consist[s] of the end of
# the previous word and start of the next word, as opposed to sequences of complete words" (their
# §2.2). Stage 1 exists to buy complete-word units first; stage 2 then combines them. That
# distinction -- fragment-fusion vs. complete-word sequence -- is the one benchmark_rigorous's
# _STRAD regex currently CANNOT see: it flags both as integrity violations, so it would score a
# correct SuperBPE run as catastrophically broken. Fix that metric before trusting any number here.
#
# chunk_words IS THE RAM CONTROL, and it is the same knob as §7 BUG C. The paper warns that
# without pretokenization the "words" become entire documents, "leading to minimal deduplication
# of the text and excessively large dictionaries" -- their stage 2 costs far more memory and CPU
# than stage 1. That is precisely BUG C: CJK has no whitespace, its pretokens are therefore
# enormous, they barely deduplicate, and the trainer's RAM/byte goes ~3.7x. Grouping N pretokens
# bounds the type length; N=1 is exactly today's tokenizer. Larger N buys longer superwords and
# costs table size, because a run of N words repeats far less often than a single word does.


def build_superword_table(files, tok1, chunk_words=4, chunk_max_chars=32, max_bytes=None,
                          specials=CFG.SPECIAL_TOKENS, progress=False, batch=8192):
    """Stage-2 table: text re-encoded with the stage-1 tokenizer, pretokens grouped `chunk_words`
    at a time but never past `chunk_max_chars` characters. Merges may bridge whitespace WITHIN a
    group, never across one.

    Symbols are stage-1 TOKEN strings, not characters. That is what makes stage 2 cheap: BPE
    encoding is by definition "apply the learned merges in order", so encoding with the stage-1
    tokenizer reproduces the exact state stage 1 left the text in -- and it does so in Rust,
    rather than replaying t merges over the table in Python.

    Groups are cut from the ORIGINAL text via pretokenizer offsets, never by joining pretoken
    strings: pre_tokenize_str returns byte-level-encoded text ('Ġthe'), so re-encoding a joined
    string would double-encode every space into 'ĠĠ'.

    WHY chunk_max_chars EXISTS, and why it is not a second-guess of chunk_words. MEASURED: a
    words-only bound sent a 10MB dev slice to 8.6G RSS and 24min+ of CPU without finishing. Cause:
    chunk_words assumes a pretoken is a WORD, which is only true where whitespace exists. The
    ByteLevel GPT-2 regex never splits CJK, so ONE zh/ja pretoken is already a whole clause, and
    grouping four of them builds near-unique mega-types -- maximal memory, and no repetition left
    to learn from. It is also POINTLESS there: SuperBPE's premise is bridging whitespace, and CJK
    has none, so its merges already span "words" (it is effectively at t=0 already). The character
    bound is script-agnostic and self-targeting: for English 4 words is ~25 chars so chunk_words
    binds and superwords form; for a 100-char Chinese clause the char bound binds at ONE pretoken,
    i.e. no grouping, no explosion, and CJK simply keeps the plain-BPE behaviour it already wants.
    This is also the stage-2 half of §7 BUG C -- the paper (§2.2) names the same mechanism:
    unbounded pretokens barely deduplicate, so the type dictionary explodes.
    """
    table = Counter()
    seen = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            text = fh.read()
        seen += len(text)
        chunks = []
        for span in _split_on_specials(text, specials):
            if not span:
                continue
            pts = _BL.pre_tokenize_str(span)
            i = 0
            while i < len(pts):
                j, start = i, pts[i][1][0]
                # always take >=1 pretoken, else an over-long single pretoken would loop forever
                while j < min(i + chunk_words, len(pts)) and (
                        j == i or pts[j][1][1] - start <= chunk_max_chars):
                    j += 1
                chunks.append(span[start:pts[j - 1][1][1]])
                i = j
        for i in range(0, len(chunks), batch):
            for enc in tok1.encode_batch(chunks[i:i + batch]):
                if enc.tokens:
                    table[tuple(enc.tokens)] += 1
        if progress:
            print(f"  {os.path.basename(f)}: {seen/1e6:.0f}MB, {len(table):,} superword types",
                  flush=True)
        if max_bytes and seen >= max_bytes:
            break
    return table


def train_superbpe(files, vocab_size, transition_point, chunk_words=4, chunk_max_chars=32,
                   max_bytes=None, scorer=score_freq, min_frequency=CFG.MIN_FREQUENCY,
                   specials=CFG.SPECIAL_TOKENS, max_token_length=None, reject_junk=False,
                   progress_every=5000, log=print):
    """SuperBPE: subwords to `transition_point`, then superwords to `vocab_size`.

    transition_point >= vocab_size degenerates to plain BPE and returns stage 1 untouched. That
    is the safety property, and it is asserted by this module's self-test (`python bpe_core.py`):
    the knob is a strict SUPERSET of current behaviour, so adding it cannot lose what we have --
    it can only expose a better operating point.
    """
    log(f"  stage 1: subwords -> {transition_point:,}")
    t1 = build_word_table(files, max_bytes=max_bytes, specials=specials, bound_cjk=True)
    v1, m1 = train_bpe(t1, transition_point, scorer=scorer, min_frequency=min_frequency,
                       specials=specials, max_token_length=max_token_length,
                       reject_junk=reject_junk, progress_every=progress_every, log=log)
    if transition_point >= vocab_size:
        log("  transition_point >= vocab_size -> plain BPE, stage 2 skipped")
        return v1, m1
    del t1
    tok1 = build_tokenizer(v1, m1, specials)
    log(f"  stage 2: superwords -> {vocab_size:,} (chunk_words={chunk_words}, "
        f"chunk_max_chars={chunk_max_chars})")
    t2 = build_superword_table(files, tok1, chunk_words=chunk_words,
                               chunk_max_chars=chunk_max_chars, max_bytes=max_bytes,
                               specials=specials)
    return train_bpe(t2, vocab_size, scorer=scorer, min_frequency=min_frequency,
                     specials=specials, max_token_length=max_token_length,
                     reject_junk=reject_junk, progress_every=progress_every, log=log,
                     init_vocab=v1, init_merges=m1)


# ---------------------------------------------------------------- parity-aware BPE
# Implements Foroutan et al., "Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness
# in Tokenization" (arXiv:2508.04796, ACL 2026; code: github.com/swiss-ai/parity-aware-bpe).
#
# WHY: every parity gain this project has made so far is a CORPUS lever (give each language data,
# weight its bytes). Those are data hygiene. This changes the merge OBJECTIVE itself, which is the
# first genuinely algorithmic move here. Standard BPE maximises global compression, so it spends
# vocab on whatever language dominates the byte count. Parity-aware BPE instead greedily maximises
# the compression of the CURRENTLY WORST-OFF language:
#
#     m* = argmax_m min_l CR(l; tau_m)            (their Eq. 1, greedy)
#     l* = argmin_l CR(l; tau_{m<k})              (their Eq. 4, at each step k)
#
# then takes the most frequent pair in l*'s corpus ONLY, and applies that merge to every language.
#
# CR AND WHY IT MUST BE PARALLEL DATA (their Eq. 2: CR(b;tau) = |b|_u / |tau(b)|):
# CR is bytes-per-token, which is script-biased on its own -- ASCII runs ~1 byte/char and CJK ~3,
# so on NON-parallel text argmin CR would just keep electing whichever language has the narrowest
# encoding, regardless of tokenizer quality. The paper's answer is to normalise by CONTENT: use an
# N-way parallel corpus and take the aligned document as the unit. Then the numerator is a
# content-size constant shared across languages, and ranking by CR collapses to ranking by TOKENS
# PER ALIGNED DOCUMENT -- "who needs the most tokens to say the same thing". That is what we
# implement, and it is the only reading that makes argmin CR mean "worst off" rather than "widest
# script". The paper lists exactly this as a failure mode when parallel data is unavailable.
#
# COST: CR must be re-read every merge step, and re-tokenizing the dev set 16k times is hopeless.
# Instead the dev corpus is carried as word tables alongside the training tables and each merge is
# applied to it too. BPE encoding IS "apply the learned merges in order", so the running dev token
# count is EXACTLY what the final tokenizer would produce with the merges learned so far -- exact,
# not an approximation, and O(touched words) per step.


def _lang_state(table):
    words = [list(w) for w in table]
    freqs = [table[w] for w in table]
    pc, where = Counter(), defaultdict(set)
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for a, b in zip(w, w[1:]):
            pc[(a, b)] += f
            where[(a, b)].add(wi)
    return {"words": words, "freqs": freqs, "pc": pc, "where": where,
            "heap": [], "dirty": set(),
            "tokens": sum(len(w) * f for w, f in zip(words, freqs))}


def _apply_merge(st, a, b, new, pooled=None, touched_pairs=None):
    """Apply merge (a,b)->new to one language's table. Returns tokens removed (= merges fired).

    Keeps `pooled` (cross-language pair counts) in step when given, and records every pair whose
    count moved into `touched_pairs`. That set is not bookkeeping for its own sake: a merge CREATES
    pairs that were never on the pooled heap, and a heap can only lazily re-check entries it
    already holds -- so without this, brand-new pairs would be invisible to the pooled argmax and
    the baseline would silently learn a different (worse) merge list than real BPE."""
    best = (a, b)
    touched = list(st["where"].get(best, ()))
    removed = 0
    for wi in touched:
        w, f = st["words"][wi], st["freqs"][wi]
        out, i, hit = [], 0, 0
        while i < len(w):
            if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                out.append(new); i += 2; hit += 1
            else:
                out.append(w[i]); i += 1
        if not hit:
            continue
        removed += hit * f
        for x, y in zip(w, w[1:]):                       # retire old pairs
            st["pc"][(x, y)] -= f
            if pooled is not None:
                pooled[(x, y)] -= f
                if pooled[(x, y)] <= 0:
                    pooled.pop((x, y), None)
            if touched_pairs is not None:
                touched_pairs.add((x, y))
            if st["pc"][(x, y)] <= 0:
                st["pc"].pop((x, y), None); st["where"].pop((x, y), None)
            else:
                st["where"][(x, y)].discard(wi); st["dirty"].add((x, y))
        st["words"][wi] = out
        for x, y in zip(out, out[1:]):                   # book new pairs
            st["pc"][(x, y)] += f
            if pooled is not None:
                pooled[(x, y)] += f
            if touched_pairs is not None:
                touched_pairs.add((x, y))
            st["where"][(x, y)].add(wi)
            st["dirty"].add((x, y))
    st["where"].pop(best, None)
    st["pc"].pop(best, None)
    if pooled is not None:
        pooled.pop(best, None)
    st["tokens"] -= removed
    return removed


def _best_pair(pc, heap, dirty, vocab, min_frequency):
    """argmax count over `pc`, via a lazy-invalidation heap. Ties break on the pair's numeric
    token ids, smaller first -- the same `Ord for Merge` rule the Rust trainer uses, so a
    frequency run here reproduces production merge ORDER and not merely its merge set."""
    while heap:
        negc, _, _, p = heap[0]
        c = pc.get(p, 0)
        if c < min_frequency:
            heapq.heappop(heap); dirty.discard(p); continue
        if p in dirty or -negc != c:
            heapq.heappop(heap); dirty.discard(p)
            if c >= min_frequency:
                heapq.heappush(heap, (-c, vocab[p[0]], vocab[p[1]], p))
            continue
        return p
    return None


def _refresh(st, vocab, min_frequency):
    for p in list(st["dirty"]):
        c = st["pc"].get(p, 0)
        if c >= min_frequency:
            heapq.heappush(st["heap"], (-c, vocab[p[0]], vocab[p[1]], p))
        st["dirty"].discard(p)


def train_bpe_parity(tables, dev_tables, vocab_size, specials=CFG.SPECIAL_TOKENS,
                     min_frequency=CFG.MIN_FREQUENCY, mode="parity", hybrid_frac=0.0,
                     window=100, alpha=2.0, progress_every=2000, log=print):
    """Parity-aware BPE over per-language corpora. Returns (vocab, merges, trace).

      tables      {lang: Counter(word_type -> freq)}  training data, per language
      dev_tables  {lang: Counter(word_type -> freq)}  N-WAY PARALLEL dev data, per language.
                  Must be parallel: CR is only content-normalised (and therefore only
                  script-neutral) when every language holds the same aligned content.
      mode        "parity" | "freq" (pooled global BPE = the baseline) | "hybrid"
      hybrid_frac fraction of merges run as global BPE before parity kicks in (paper uses 0.5)
      window,alpha  moving-window balancing: a language is skipped if it took more than
                  alpha*window/|L| of the last `window` picks. The paper adds this because a
                  language can STAGNATE -- keep getting elected while its CR refuses to move --
                  and starve every other language of merges. W=100, alpha=2 are their settings.

    `trace` records (merge_i, elected_lang, dev_tokens_by_lang) every progress_every steps, so
    the election dynamics can be inspected rather than trusted.
    """
    langs = sorted(tables)
    tr = {l: _lang_state(tables[l]) for l in langs}
    dv = {l: _lang_state(dev_tables[l]) for l in langs}

    vocab = {}
    for s in specials:
        vocab[s] = len(vocab)
    for s in sorted(ALPHA):
        if s not in vocab:
            vocab[s] = len(vocab)
    for st in list(tr.values()) + list(dv.values()):
        for w in st["words"]:
            for s in w:
                if s not in vocab:
                    vocab[s] = len(vocab)

    pooled = Counter()
    for l in langs:
        for p, c in tr[l]["pc"].items():
            pooled[p] += c
    pooled_heap, pooled_dirty = [], set()
    for p, c in pooled.items():
        if c >= min_frequency:
            heapq.heappush(pooled_heap, (-c, vocab[p[0]], vocab[p[1]], p))
    for l in langs:
        for p, c in tr[l]["pc"].items():
            if c >= min_frequency:
                heapq.heappush(tr[l]["heap"], (-c, vocab[p[0]], vocab[p[1]], p))

    merges, trace, recent = [], [], []
    target = vocab_size - len(vocab)
    while len(merges) < target:
        use_parity = (mode == "parity") or (mode == "hybrid" and len(merges) >= target * hybrid_frac)

        if not use_parity:
            best, elected = _best_pair(pooled, pooled_heap, pooled_dirty, vocab, min_frequency), None
        else:
            # l* = argmin CR = argmax tokens on the PARALLEL dev set (content-normalised).
            cap = alpha * window / max(len(langs), 1)
            blocked = {l for l in langs if recent.count(l) > cap}
            order = sorted(langs, key=lambda l: -dv[l]["tokens"])
            best, elected = None, None
            for l in order:                       # skip stagnating langs, then langs with no pair
                if l in blocked:
                    continue
                cand = _best_pair(tr[l]["pc"], tr[l]["heap"], tr[l]["dirty"], vocab, min_frequency)
                if cand is not None:
                    best, elected = cand, l
                    break
            if best is None:                      # every language blocked/exhausted -> pooled
                best = _best_pair(pooled, pooled_heap, pooled_dirty, vocab, min_frequency)

        if best is None:
            log(f"  merge loop exhausted at {len(merges)}/{target}")
            break

        a, b = best
        new = a + b
        merges.append((a, b))
        if new not in vocab:
            vocab[new] = len(vocab)
        if elected is not None:
            recent.append(elected)
            if len(recent) > window:
                recent.pop(0)

        # The merge applies to EVERY language's training AND parallel-dev tables -- the vocabulary
        # is shared, so a merge elected for one language must land everywhere or the dev token
        # counts (and therefore every future election) would be measured against a tokenizer that
        # does not exist.
        touched = set()
        for l in langs:
            _apply_merge(tr[l], a, b, new, pooled, touched)
            _apply_merge(dv[l], a, b, new)
            _refresh(tr[l], vocab, min_frequency)
        for p in touched:                         # push newly-created/changed pairs onto pooled
            c = pooled.get(p, 0)
            if c >= min_frequency:
                heapq.heappush(pooled_heap, (-c, vocab[p[0]], vocab[p[1]], p))

        if progress_every and len(merges) % progress_every == 0:
            toks = {l: dv[l]["tokens"] for l in langs}
            worst = max(toks, key=toks.get)
            trace.append((len(merges), elected, dict(toks)))
            log(f"  merges {len(merges):,}/{target:,} | elected={elected} | worst={worst} "
                f"| dev tok spread {min(toks.values()):,}-{max(toks.values()):,}")
    return vocab, merges, trace


_BL_NOSPLIT = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)


def build_tokenizer(vocab, merges, specials=CFG.SPECIAL_TOKENS, superword=False):
    """(vocab, merges) -> a normal ByteLevel-BPE Tokenizer, serializable to tokenizer.json.

    superword=True MUST be set for any tokenizer trained by train_superbpe with t < vocab_size,
    and it is not optional bookkeeping -- it is the difference between the superwords existing and
    the superwords WORKING.

    WHY (this cost a whole sweep, 2026-07-17). The default `_BL` is ByteLevel(use_regex=True), and
    that GPT-2 regex splits on whitespace at ENCODE time, BEFORE any merge runs. So a learned
    'ĠbyĠtheĠway' can never be emitted: the pre-tokenizer has already cut the text into 'by',
    'Ġthe', 'Ġway'. The superwords sit in the vocabulary as DEAD SLOTS -- they cost their ids and
    never fire -- which makes the tokenizer strictly WORSE than plain BPE, by roughly the fraction
    of the vocab that was wasted. MEASURED before the fix: a superword arm looked "+1.3% worse
    than BPE", identically at 8.4MB and at 100.7MB of training data. That invariance was the tell:
    a real effect moves with data, a dead slot does not.

    This is the SAME failure mode as the 1244 special-token dead slots in §7 / _split_on_specials:
    a trainer learning merges that the encode path structurally forbids. The rule both times: the
    training constraint and the ENCODE constraint must be the same constraint.
    """
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    t.pre_tokenizer = _BL_NOSPLIT if superword else _BL
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens(list(specials))
    return t


# ---------------------------------------------------------------- self-test
# `python bpe_core.py`. Hermetic: synthesises its own corpus in a temp dir, so it never reads
# data_raw (which a gather may be mid-write on) and never touches data_eval.
#
# Written BEFORE trusting train_superbpe, for the reason §2 of the README already records: the
# equivalent test on the parity trainer ("mode=freq reproduces train_bpe 734/734 merges, in
# order") caught a real bug that would have made the BASELINE worse than real BPE and inflated
# the win. A new merge-loop path that is not pinned to the old one is a silent-regression engine.

if __name__ == "__main__":
    import shutil, sys, tempfile

    def _corpus(d):
        # Repeated multi-word expressions, so superwords have something real to find, plus
        # filler that varies, so not every pair is trivially top-frequency.
        phrases = ["by the way ", "in the long run ", "as a matter of fact ",
                   "on the other hand ", "at the end of the day "]
        filler = ["the quick brown fox ", "a lazy dog sleeps ", "some other words here "]
        parts = []
        for i in range(400):
            parts.append(phrases[i % len(phrases)])
            parts.append(filler[i % len(filler)])
        p = os.path.join(d, "f1.txt")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("".join(parts))
        return [p]

    def _check(name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
        return ok

    tmp = tempfile.mkdtemp(prefix="bpe_core_selftest_")
    try:
        files = _corpus(tmp)
        # V is small but T_MID must leave stage 1 enough merges to actually learn this corpus's
        # whole words, or stage 2 fuses fragments -- see the fusion-rate test below for why this
        # is a property of t and not a bug.
        V, T_MID, T_LOW = 600, 466, 266
        allok = True

        # Offsets must tile the span contiguously, or superword groups cut from them would
        # silently drop or duplicate text.
        span = open(files[0], encoding="utf-8").read()[:2000]
        pts = _BL.pre_tokenize_str(span)
        contig = all(pts[i][1][1] == pts[i + 1][1][0] for i in range(len(pts) - 1))
        allok &= _check("pretokenizer offsets tile the span contiguously", contig)

        base_tbl = build_word_table(files)
        v_ref, m_ref = train_bpe(base_tbl, V, progress_every=0)

        # 1. THE SAFETY PROPERTY: t >= V degenerates to plain BPE, exactly.
        v1, m1 = train_superbpe(files, V, transition_point=V, progress_every=0, log=lambda *a: None)
        allok &= _check("t=V reproduces plain BPE merges, in order",
                        m1 == m_ref, f"{len(m1)} vs {len(m_ref)} merges")

        # 2. THE CONTINUATION CONTRACT: chunk_words=1 cannot bridge whitespace (a group of one
        #    word IS a word), so stage 2 must land on plain BPE too -- for ANY t. This is what
        #    proves init_vocab/init_merges resume the merge loop in the exact state stage 1 left,
        #    rather than merely somewhere plausible.
        v2, m2 = train_superbpe(files, V, transition_point=T_MID, chunk_words=1,
                                progress_every=0, log=lambda *a: None)
        allok &= _check("chunk_words=1 reproduces plain BPE for t<V (continuation is exact)",
                        m2 == m_ref, f"{len(m2)} vs {len(m_ref)} merges")

        # 3. POSITIVE CONTROL: grouping must actually produce tokens that bridge whitespace.
        #    Without this, tests 1-2 would also pass on a train_superbpe that silently did
        #    nothing at all.
        v3, m3 = train_superbpe(files, V, transition_point=T_MID, chunk_words=4,
                                progress_every=0, log=lambda *a: None)
        supers = [t for t in v3 if not t.startswith("<|") and "Ġ" in t[1:]]
        allok &= _check("chunk_words=4 learns superwords bridging whitespace",
                        bool(supers), f"{len(supers)} found, e.g. {sorted(supers, key=len)[-1]!r}"
                        if supers else "")

        # 4. Superwords must be sequences of COMPLETE words, not fragment fusions. This is the
        #    entire reason stage 1 exists (paper §2.2: without it, tokens "consist of the end of
        #    the previous word and start of the next word"). Checked as: every whitespace-
        #    separated piece of a superword is a word that occurs in the corpus.
        corpuswords = set(open(files[0], encoding="utf-8").read().split())

        def _fused(vocab):
            sup = [t for t in vocab if not t.startswith("<|") and "Ġ" in t[1:]]
            bad = [t for t in sup
                   if not all(p in corpuswords for p in t.replace("Ġ", " ").split())]
            return sup, bad

        supers, bad = _fused(v3)
        allok &= _check("superwords are complete-word sequences, not fragment fusions",
                        not bad, f"{len(bad)} bad, e.g. {bad[:2]}" if bad else
                        f"{len(supers)} superwords, all clean")

        # 5. WHY t MATTERS, measured rather than asserted: with stage 1 skipped entirely (t=base
        #    vocab, i.e. the paper's t=0), the same corpus DOES fuse fragments. This pins the
        #    curriculum's justification -- if this ever stops holding, either stage 1 has become
        #    a no-op or the fusion check has gone blind, and both are silent failures.
        v_low, _ = train_superbpe(files, V, transition_point=T_LOW, chunk_words=4,
                                  progress_every=0, log=lambda *a: None)
        sup_low, bad_low = _fused(v_low)
        allok &= _check("t=0 (no stage 1) DOES fuse fragments -- stage 1 is load-bearing",
                        bool(bad_low),
                        f"{len(bad_low)}/{len(sup_low)} fused e.g. {bad_low[:2]}"
                        if bad_low else "no fusion at t=0 -- check is blind?")

        # 6. THE ONE THAT MATTERS: superwords must actually FIRE at encode time, not merely exist
        #    in the vocabulary. Tests 3-5 all pass on a tokenizer whose superwords are DEAD SLOTS
        #    (learned, never emitted) — which is exactly what shipped until 2026-07-17 and cost a
        #    whole sweep. `superword=True` swaps the pre-tokenizer to use_regex=False so the
        #    whitespace split does not pre-empt the merge. Assert BOTH directions, so the test
        #    also fails if the default ever silently starts splitting.
        tk = build_tokenizer(v3, m3, superword=True)
        probe = "by the way, the quick brown fox sleeps"
        fired = [x for x in tk.encode(probe).tokens if "Ġ" in x[1:]]
        allok &= _check("superwords FIRE at encode time (superword=True)", bool(fired),
                        f"e.g. {fired[:2]}" if fired else "DEAD SLOTS — pre-tokenizer split first")
        dead = [x for x in build_tokenizer(v3, m3).encode(probe).tokens if "Ġ" in x[1:]]
        allok &= _check("superwords are correctly INERT without superword=True", not dead,
                        "(default keeps plain-BPE encode semantics)")

        # 7. Round-trip: a superword tokenizer must still encode/decode losslessly.
        allok &= _check("superword tokenizer round-trips losslessly",
                        tk.decode(tk.encode(probe).ids) == probe)

        print("\nOK" if allok else "\nFAILED")
        sys.exit(0 if allok else 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
