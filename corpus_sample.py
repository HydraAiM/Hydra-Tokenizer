#!/usr/bin/env python3
"""Representative, byte-budgeted shard selection for tokenizer training.

The HuggingFace `tokenizers` BpeTrainer loads every file it is given and builds
in-memory word-count / pair-count tables whose size grows with the corpus. On
the full ~17GB corpus at 120k vocab this peaks well above the owner's 15GB cap
and OOM-kills the job (see BUG C in HYDRA_WORDQUALITY_STATUS.md).

BPE vocab learning saturates: a 120k vocab is essentially fully determined by a
few GB of *representative* text (v2->v3 measured 8x the data as flat at fixed
vocab). So instead of feeding all shards, we select a deterministic, balanced
subset capped to a byte budget: near-identical vocabulary, bounded RAM.

WHAT "BALANCED" MEANS HERE (rewritten 2026-07-16 for v7 -- read this)
--------------------------------------------------------------------
Two levels, both allocated against explicit BYTE TARGETS:

  1. across DOMAINS, in proportion to `corpus_langs.DOMAIN_WEIGHTS` (the gather's
     own declared budget mix);
  2. across SUB-SOURCES within a domain -- the 10 wiki languages of `multiling`,
     the 12 programming languages of `code` -- in proportion to
     `corpus_langs.WIKI_LANG_WEIGHTS` for multiling, evenly elsewhere.

A domain (or language) holding less than its target contributes everything it has
and the remainder is re-waterfilled over the rest, so the budget is never wasted.

This replaced a TURN-BASED round-robin (one shard per domain per turn) that had
two defects, both of the same family as BUG 0 -- a stated intent that never
reached the trainer:

  * BUG B: `multiling` was ONE queue holding 204 single-language shards, so the
    round-robin drew a seeded RANDOM subset of it. Measured at a 1.75GB budget:
    10 of 204 multiling shards, covering zh(1)/ja(1)/ko(4)/Latin(4) -- ZERO Hindi,
    ZERO Arabic, ZERO Russian. Those three are exactly the languages that got
    WORSE in v6 (ar +45.0%, ru +43.7%, hi +25.9%) while the covered ones improved
    hugely (ko -61.6%). `WIKI_LANG_WEIGHTS` was inert for the same reason: you
    cannot weight a language that contributes no shards.
  * Shard size silently set the mix. One turn = one shard = however many bytes
    that shard happened to hold, and CJK runs ~3 B/char, so multiling drew 19.4%
    of the v6 budget purely because its char-budgeted shards were ~3x fatter.
    Nobody chose 19.4%, and it would have moved again the moment HYDRA_SHARD_MB
    changed. Byte targets are shard-size-independent.

DOMAIN RECOVERY -- read this before changing shard naming (BUG 0, 2026-07-16)
----------------------------------------------------------------------------
This module originally recovered a domain ONLY by stripping `_NNNN.txt` off the
basename. `gather_corpus_big.py` writes shards as `f{fid}.txt`, which that regex
never matches, so `domain_of` returned the whole filename and every shard became
its own domain (677 files -> 677 "domains"). The round-robin then degenerated into
"take shards in lexicographic filename order until the budget is hit", silently
dropping 4 of 8 domains -- including all 7.4GB of multilingual text -- from the
6GB training budget. dictionary_v5_120k came out byte-identical to v4_120k and
every "multilingual" result up to then was measured on a tokenizer that had never
seen a non-English shard. It survived three builds because every metric stayed
plausible.

So: prefer the explicit `_shard_domains.json` manifest written by the gather, fall
back to the `_NNNN.txt` convention, and REFUSE to run (rather than quietly
mis-sample) if neither resolves -- see the guard in `select_shards`.

MANIFEST FORMAT: {"f0.txt": ["code", "python"], ...} -- [domain, sub_source].
A bare string value is the pre-v7 format (coarse domain only); it is read as
sub == domain, which yields one sub-queue per domain, i.e. exactly the pre-v7
behaviour for a corpus gathered before the gather recorded sub-sources.
"""
import glob
import json
import os
import random
import re

from corpus_langs import DOMAIN_WEIGHTS, WIKI_LANG_WEIGHTS

_SHARD_RE = re.compile(r"_\d+\.txt$")
MANIFEST_NAME = "_shard_domains.json"
_manifest_cache = {}


def _manifest_for(path: str) -> dict:
    """Load (and cache) the shard->domain manifest sitting next to `path`, if any.
    Keyed by directory so a backup corpus resolves against its own manifest."""
    d = os.path.dirname(os.path.abspath(path))
    if d not in _manifest_cache:
        p = os.path.join(d, MANIFEST_NAME)
        try:
            with open(p) as fh:
                _manifest_cache[d] = json.load(fh)
        except (OSError, ValueError):
            _manifest_cache[d] = {}
    return _manifest_cache[d]


def label_of(path: str):
    """'f123.txt' -> ('multiling', 'zh') via the manifest; 'code_0007.txt' -> ('code', 'code')
    via the legacy name convention. Returns (basename, basename) when the domain cannot be
    recovered at all -- callers MUST treat that as a failure, not as a domain (see
    `select_shards`)."""
    base = os.path.basename(path)
    entry = _manifest_for(path).get(base)
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return entry[0], entry[1]
    if isinstance(entry, str) and entry:
        return entry, entry              # pre-v7 manifest: coarse domain only
    dom = _SHARD_RE.sub("", base)
    return dom, dom


def domain_of(path: str) -> str:
    """Coarse domain only. Kept because run scripts and reports import it."""
    return label_of(path)[0]


def _target_shares(shards: dict) -> dict:
    """Target fraction of the training budget for every (domain, sub_source) present, as
    DOMAIN_WEIGHTS[domain] x the sub-source's share within its domain, renormalized over what the
    corpus actually holds. multiling splits by WIKI_LANG_WEIGHTS; every other domain splits evenly
    across its sub-sources.

    Renormalizing over what is PRESENT is deliberate: if a domain or language delivered nothing,
    its share is redistributed rather than silently reserved for a queue that can never be drawn
    from. A missing language is a gather problem and the gather warns about it -- the sampler must
    not also quietly waste its budget."""
    targets = {}
    for dom, subs in shards.items():
        dw = DOMAIN_WEIGHTS.get(dom, 1.0)
        subw = ({s: WIKI_LANG_WEIGHTS.get(s, 1.0) for s in subs}
                if dom == "multiling" else {s: 1.0 for s in subs})
        wsum = sum(subw.values()) or 1.0
        for sub in subs:
            targets[(dom, sub)] = dw * subw[sub] / wsum
    tsum = sum(targets.values()) or 1.0
    return {k: v / tsum for k, v in targets.items()}


def select_shards(files, max_gb: float, seed: int = 0, detail: bool = False):
    """Pick a deterministic, domain- and language-balanced subset of `files` whose total size
    is <= max_gb gigabytes (10^9 bytes). max_gb <= 0 means "use everything".
    Returns (selected_files, selected_bytes), or (files, bytes, breakdown) if detail=True,
    where breakdown maps (domain, sub) -> bytes selected."""
    files = list(files)
    if max_gb is not None and max_gb <= 0:
        tot = sum(os.path.getsize(f) for f in files)
        if not detail:
            return files, tot
        bd = {}
        for f in files:
            bd[label_of(f)] = bd.get(label_of(f), 0) + os.path.getsize(f)
        return files, tot, bd

    budget = int(max_gb * 1e9)

    # Guard BUG 0: if domain recovery resolves NOTHING (every shard keeps its own basename as its
    # "domain") the allocation below silently becomes lexicographic truncation and whole domains
    # vanish from training. That is far worse than crashing, and it is invisible in every
    # downstream metric, so fail loudly instead.
    unresolved = [f for f in files if domain_of(f) == os.path.basename(f)]
    if unresolved and len(files) > 1:
        raise RuntimeError(
            f"select_shards: cannot recover a domain for {len(unresolved)}/{len(files)} shards "
            f"(e.g. {os.path.basename(unresolved[0])}). Balanced sampling would silently "
            f"degrade to lexicographic truncation and drop whole domains. Expected a "
            f"'{MANIFEST_NAME}' manifest in {os.path.dirname(os.path.abspath(files[0])) or '.'} "
            f"or '<domain>_NNNN.txt' shard names. Run reconstruct_shard_manifest.py to rebuild "
            f"the manifest for a corpus gathered before the gather emitted one.")

    # shards[domain][sub] = [files]; supply[domain][sub] = total bytes available
    shards, supply = {}, {}
    for f in files:
        dom, sub = label_of(f)
        shards.setdefault(dom, {}).setdefault(sub, []).append(f)
        supply.setdefault(dom, {})
        supply[dom][sub] = supply[dom].get(sub, 0) + os.path.getsize(f)

    rng = random.Random(seed)
    queues = {}
    for dom in sorted(shards):
        for sub in sorted(shards[dom]):
            q = sorted(shards[dom][sub])             # stable input before shuffling
            rng.shuffle(q)
            queues[(dom, sub)] = q

    targets = _target_shares(shards)

    # DEFICIT ROUND-ROBIN over (domain, sub_source), by bytes.
    #
    # Repeatedly hand the next shard to whichever queue is furthest BELOW its target share
    # (taken/target), skipping queues that are empty or whose next shard would breach the budget.
    # Three properties matter, and all three are load-bearing here:
    #   * REPRESENTATION -- a queue with taken=0 has ratio 0, the minimum, so it is served first.
    #     No language can be skipped while it still has shards and the budget still has room.
    #     That is BUG B, closed structurally rather than by hoping the sampler picks kindly.
    #   * SHARES -- the ratio ordering drives every queue toward its declared target, so
    #     DOMAIN_WEIGHTS and WIKI_LANG_WEIGHTS genuinely control the trainer's diet.
    #   * TIGHT FILL -- it only stops when NO remaining shard fits, so it spends the budget.
    #     Byte budget is not free real estate: the 15G RAM cap (BUG C) already caps this run at
    #     ~1.75GB, and an allocator that quietly left 7.5% unspent (the waterfill-then-take draft
    #     this replaced) is throwing away training data we cannot afford.
    # A queue that runs dry simply stops being a candidate, so a short domain (math_reasoning
    # holds 0.14GB, below its 9.2% share) contributes everything it has and the rest re-spreads.
    size = {f: os.path.getsize(f) for f in files}
    selected, taken, total = [], {k: 0 for k in queues}, 0
    while True:
        best, best_ratio = None, None
        for k in sorted(queues):
            q = queues[k]
            if not q or total + size[q[-1]] > budget:
                continue
            ratio = taken[k] / targets[k] if targets[k] > 0 else float("inf")
            if best_ratio is None or ratio < best_ratio:
                best, best_ratio = k, ratio
        if best is None:                             # nothing left that fits: budget is spent
            break
        f = queues[best].pop()
        selected.append(f)
        taken[best] += size[f]
        total += size[f]

    selected.sort()                                  # stable input order for the trainer
    return (selected, total, dict(taken)) if detail else (selected, total)


def resolve_budget(cli_value):
    """Byte budget precedence: explicit CLI value > HYDRA_MAX_GB env > default 8.0."""
    if cli_value is not None:
        return cli_value
    env = os.environ.get("HYDRA_MAX_GB")
    if env:
        return float(env)
    return 8.0


# --- Trainer memory prediction (BUG C) -------------------------------------------------------
# WHY THIS EXISTS: a mis-sized budget used to be discovered by waiting 6 minutes for the kernel to
# OOM-kill the trainer, which tells you THAT it died and nothing about why. v8 at 6GB peaked 30G
# and died; v6 at 6GB died at 15G. Both were predictable from the corpus composition before a
# single merge was learned. Predict it, refuse early, and say which languages are responsible.
#
# THE MECHANISM, measured 2026-07-16 (not theorised -- see the numbers in README §7 BUG C):
# the Rust ByteLevel pre-tokenizer uses the GPT-2 regex, whose `\p{L}+` never splits CJK because
# CJK has no spaces. A whole clause between punctuation therefore becomes ONE pre-token -- up to
# 321 bytes for Chinese vs 30 for English wiki. The Rust BpeTrainer's counting phase then holds,
# per UNIQUE word, a Vec<Symbol> over that word's bytes; Symbol is {c:u32, prev:isize, next:isize,
# len:usize} ~= 32B. Long AND near-unique means the cost is never amortized. Measured symbol-table
# cost per corpus MB: zh 22.3, ja 21.2, ko 10.4, ru 9.3, es 5.4, en-wiki 4.3, python 1.8 -- so
# Chinese costs ~12x Python PER CORPUS BYTE. That is the whole of BUG C.
SYMBOL_BYTES = 32          # Rust tokenizers Symbol; the counting phase's dominant allocation
_symcost_cache = {}


def symbol_cost_ratio(path: str, sample_bytes: int = 2_000_000) -> float:
    """Measured symbol-table bytes per corpus byte for one shard (samples its head).

    This is the quantity that actually drives BUG C, measured directly rather than assumed from
    a script guess -- a Latin shard and a Han shard differ ~5x and no heuristic on the domain
    name would know that."""
    key = (path, sample_bytes)
    if key in _symcost_cache:
        return _symcost_cache[key]
    from tokenizers import pre_tokenizers          # lazy: keep module import cheap for tests
    bl = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read(sample_bytes)
    nbytes = len(text.encode("utf-8")) or 1
    uniq = {w for w, _ in bl.pre_tokenize_str(text)}
    ratio = sum(len(w) for w in uniq) * SYMBOL_BYTES / nbytes
    _symcost_cache[key] = ratio
    return ratio


def estimate_trainer_peak_gb(selected_files):
    """Predict the Rust trainer's peak RSS for `selected_files`, BEFORE training.

    Samples one shard per (domain, sub_source) -- language, not domain, is what varies -- and
    scales its measured symbol cost by that sub-source's selected bytes.

    Returns (est_peak_gb, symbol_gb, worst_offenders) where worst_offenders is a list of
    (label, symbol_gb) sorted worst-first, so the failure message can name the languages
    responsible instead of just saying "out of memory".

    CALIBRATION -- fitted to MEASURED peaks (`journalctl --user | grep "memory peak"`, which is
    authoritative because it counts swap; /usr/bin/time reports nothing when the kernel kills the
    job, and a sampled RSS misses the late spike -- v8@4GB sat at 3.6G six minutes in and peaked
    29.3G at eight):
      v7   @1.75GB  symbol 8.6G  -> peak 13.3G  (succeeded)
      v8   @4.00GB  symbol 20.3G -> peak 29.3G  (succeeded, 0.7G under the 30G cap)
      ram  @4.50GB  symbol 23.5G -> peak ~34G  (succeeded 2026-07-19, 2G under the 36G cap)
      v8   @6.00GB  symbol 30.7G -> OOM-killed at the 30G cap (lower bound only; model says 43.5G)
    peak ~= PEAK_PER_SYMBOL_GB * symbol_gb + PEAK_BASE_GB. The multiplier exceeds 1 because the
    trainer also holds pair counts and a where-to-update index that scales with the same quantity.

    MEASURED, AND IT CONTRADICTS THE OLD README CLAIM: peak is ~LINEAR in corpus bytes across
    1.74 -> 4.0GB (2.3x bytes -> 2.2x memory), NOT the N^0.5 Heaps curve previously assumed. A
    diverse 10-language corpus keeps minting new unique words, so the vocabulary never saturates
    in this range. Practical consequence: halving the budget really does halve the memory, so the
    `--max-gb` suggestion in train_dictionary's refusal message is trustworthy.

    An earlier draft of these constants (1.55/1.7) predicted 33.1G for v8@4GB and would have
    REFUSED a run that then succeeded at 29.3G. If a future run's measured peak falls outside
    this fit, UPDATE THESE CONSTANTS from the measurement -- do not widen the margin until the
    check stops firing, and do not let it block work it cannot justify blocking.
    """
    PEAK_PER_SYMBOL_GB = 1.368
    PEAK_BASE_GB = 1.54

    by_sub, size = {}, {}
    for f in selected_files:
        lbl = label_of(f)
        sz = os.path.getsize(f)
        by_sub.setdefault(lbl, []).append(f)
        size[lbl] = size.get(lbl, 0) + sz

    symbol_gb, offenders = 0.0, []
    for lbl, files_ in sorted(by_sub.items()):
        ratio = symbol_cost_ratio(sorted(files_)[0])
        gb = ratio * size[lbl] / 1e9
        symbol_gb += gb
        offenders.append((f"{lbl[0]}/{lbl[1]}", gb))
    offenders.sort(key=lambda kv: -kv[1])
    return PEAK_PER_SYMBOL_GB * symbol_gb + PEAK_BASE_GB, symbol_gb, offenders


if __name__ == "__main__":
    import sys
    gb = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    files = sorted(glob.glob("data_raw/*.txt"))
    sel, total, bd = select_shards(files, gb, detail=True)
    print(f"budget={gb}GB -> {len(sel)}/{len(files)} shards, {total/1e9:.2f}GB actual")
    dom_b = {}
    for (d, s), b in bd.items():
        dom_b[d] = dom_b.get(d, 0) + b
    for d in sorted(dom_b, key=lambda k: -dom_b[k]):
        subs = {s: b for (dd, s), b in bd.items() if dd == d}
        print(f"  {d:16s} {dom_b[d]/1e9:6.3f}GB ({100*dom_b[d]/total:4.1f}%)")
        if len(subs) > 1:                            # sub-sources only matter where there are some
            for s, b in sorted(subs.items(), key=lambda kv: -kv[1]):
                print(f"      {s:14s} {b/1e6:8.1f}MB")
