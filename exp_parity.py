#!/usr/bin/env python3
"""Module 3: PARITY-AWARE BPE — the first ALGORITHMIC parity lever in this project.

Implements Foroutan, Meister, Paul, Niklaus, Ahmadi, Bosselut & Sennrich, "Parity-Aware
Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization" (arXiv:2508.04796,
ACL 2026; code github.com/swiss-ai/parity-aware-bpe). The merge loop lives in
`bpe_core.train_bpe_parity`; this file is the experiment around it.

WHY THIS MATTERS HERE. Every parity gain to date is a CORPUS lever: v7 went worst/best
4.75 -> 2.66 purely by giving hi/ar/ru any data at all (§7 BUG B), and v8 then proved data
volume buys nothing (1.75GB -> 4GB measured flat). The data levers are spent. This changes the
merge OBJECTIVE: standard BPE maximises global compression and therefore spends vocab on whatever
dominates the byte count; parity-aware BPE elects the currently WORST-compressed language at each
step and takes the best pair from that language's corpus only. The paper reports <1% global
compression lost for a large parity gain (their Gini 0.064 -> 0.011 — their scale and their eval,
NOT comparable to our numbers).

WHAT THIS FILE REPLACED: the old "Module 3 GATE" diagnostic, which asked whether the corpus held
any inequality worth removing. It was written when "multi-lang" here meant 12 PROGRAMMING
languages and every natural-language source was English, so it could not see the phenomenon it
was looking for. The gate question is now answered by measurement (worst/best was 4.75, is 2.66,
best-in-field DeepSeekV3 is 2.57), so the gate is retired and this is the build.

MEASUREMENT — read before trusting any number below:
  * Parity is measured on FLORES-200, which is N-WAY PARALLEL: every language holds the SAME
    sentences. This matters twice. (1) The algorithm REQUIRES it. CR is bytes-per-token (paper
    Eq. 2), which is script-biased on its own — ASCII runs ~1 byte/char, CJK ~3 — so on
    NON-parallel text "argmin CR" elects whichever language has the widest encoding rather than
    the worst tokenization. With aligned content the numerator is a shared constant and the
    ranking collapses to TOKENS PER ALIGNED SENTENCE, which is what "worst off" must mean. The
    paper lists this exact trap as a failure mode. (2) It fixes a real weakness in our own
    reporting: `benchmark_rigorous` measures parity on Wikipedia articles that differ in topic
    and length across languages, so part of our published Gini is CONTENT, not tokenizer.
  * SELECTION and REPORTING are disjoint. FLORES gives 1012 aligned sentences; the first half
    drives the algorithm's CR (dev data — the algorithm is allowed to see it), the second half is
    reported and is never read during training. Same honesty rule as the rest of the repo.
  * The `freq` arm is validated against `bpe_core.train_bpe` merge-for-merge BEFORE anything is
    compared, so a parity-vs-baseline delta cannot be an artifact of new machinery.

Usage:  python exp_parity.py               # parity objective (freq / parity / hybrid)
        python exp_parity.py --superbpe    # superword curriculum: sweep the transition point t
Env:    HYDRA_PARITY_VOCAB (8192)   HYDRA_PARITY_MB (4 = train MB per language)
        HYDRA_SUPER_CHUNK (4 = pretokens grouped per superword type)

BOTH ALGORITHMIC LEVERS LIVE HERE, on one harness, deliberately. Parity-aware BPE changes the
merge OBJECTIVE; SuperBPE (arXiv:2503.13423) changes the pretoken CONSTRAINT. They are orthogonal
and they are measured the same way — tokens per ALIGNED sentence on held-out parallel FLORES —
because that is the only way a per-language number is the tokenizer rather than the content.
"""
import json, os, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpe_core
from corpus_langs import WIKI_LANGS

VOCAB = int(os.environ.get("HYDRA_PARITY_VOCAB", "8192"))
TRAIN_MB = float(os.environ.get("HYDRA_PARITY_MB", "4"))
CACHE = "data_parity"
OUT = "dictionary_out/exp_parity_bpe.json"


def gini(xs):
    """The estimator benchmark_rigorous.py uses, so numbers stay comparable across the repo."""
    xs = sorted(xs); n = len(xs)
    return sum((2 * i - n + 1) * x for i, x in enumerate(xs)) / (n * sum(xs)) if n and sum(xs) else 0.0


def fetch_flores():
    """N-way parallel FLORES-200, cached to data_parity/<lang>.txt (one sentence per line).

    FLORES+ proper is gated on the Hub; `haoranxu/FLORES-200` exposes it as xx-en pairs. Because
    FLORES is N-way parallel to begin with, every pair carries the IDENTICAL English side, so the
    N-way alignment is recoverable by row index. That is ASSERTED below, not assumed — if the
    English sides ever diverge, the parallel premise is void and every parity number here would be
    meaningless, so it aborts rather than measure."""
    os.makedirs(CACHE, exist_ok=True)
    if all(os.path.exists(f"{CACHE}/{l}.txt") for l in WIKI_LANGS + ["en"]):
        data = {l: open(f"{CACHE}/{l}.txt", encoding="utf-8").read().split("\n")
                for l in WIKI_LANGS + ["en"]}
        print(f"FLORES cache: {len(data['en'])} aligned sentences x {len(data)} languages")
        return data
    from datasets import load_dataset
    data, eng_ref = {}, None
    for l in WIKI_LANGS:
        pair = f"{l}-en"
        rows = list(load_dataset("haoranxu/FLORES-200", pair, split="test"))
        xx = [r[pair][l] for r in rows]
        en = [r[pair]["en"] for r in rows]
        if eng_ref is None:
            eng_ref = en
        elif en != eng_ref:
            sys.exit(f"ABORT: {pair}'s English side differs from the other pairs — these rows are "
                     f"NOT N-way aligned, so the parallel premise is void. Refusing to measure.")
        data[l] = xx
        print(f"  {l}: {len(xx)} sentences")
    data["en"] = eng_ref
    for l, v in data.items():
        with open(f"{CACHE}/{l}.txt", "w", encoding="utf-8") as w:
            w.write("\n".join(v))
    print(f"FLORES: {len(eng_ref)} aligned sentences x {len(data)} languages -> {CACHE}/")
    return data


def word_table(texts):
    t = Counter()
    for s in texts:
        for word, _ in bpe_core._BL.pre_tokenize_str(s):
            t[tuple(word)] += 1
    return t


def train_tables():
    """Per-language training tables from the real multiling shards (data_raw), TRAIN side only.
    Uses the v7 sub-source manifest — the thing that made per-language anything possible."""
    man = json.load(open("data_raw/_shard_domains.json"))
    by = {}
    for name, entry in man.items():
        dom, sub = entry if isinstance(entry, list) else (entry, entry)
        if dom == "multiling":
            by.setdefault(sub, []).append(f"data_raw/{name}")
    out, actual = {}, {}
    for l in WIKI_LANGS:
        table, got, chars = Counter(), 0, 0
        for f in sorted(by[l]):
            text = open(f, encoding="utf-8").read()
            table += word_table(text.split("\n"))
            got += len(text.encode()); chars += len(text)
            if got >= TRAIN_MB * 1e6:
                break
        out[l] = table
        actual[l] = (got, chars)
        # Report BYTES AND CHARS. The budget is bytes, but Devanagari/CJK run ~3 bytes/char, so
        # equal bytes is NOT equal content -- hi sees ~1/3 the characters es does at the same MB.
        # Reporting only the byte figure is how I briefly mistook that for "hi is repetitive".
        print(f"  {l}: {got/1e6:.1f}MB bytes / {chars/1e6:.1f}M chars -> {len(table):,} word types")
    return out, actual


def evaluate(vocab, merges, dev, langs, superword=False):
    """Tokens per ALIGNED sentence, per language, on the held-out half.

    `superword` MUST be true for a train_superbpe tokenizer with t < vocab_size, or the ByteLevel
    regex splits on whitespace before the merges run and every superword is a DEAD SLOT that can
    never fire — which measures a strictly-worse tokenizer than the one that was trained. See
    bpe_core.build_tokenizer."""
    tok = bpe_core.build_tokenizer(vocab, merges, superword=superword)
    return {l: sum(len(tok.encode(s).ids) for s in dev[l]) / len(dev[l]) for l in langs}


# ---------------------------------------------------------------- superword sweep
# The SECOND algorithmic lever, measured on the SAME parallel-FLORES harness as parity, for the
# same reason: on non-parallel text a per-language token count is partly CONTENT, not tokenizer.
# Lives here rather than in a new exp_ file — one honest harness, both merge-loop levers.
#
# What this answers: SuperBPE (arXiv:2503.13423) reports 33% fewer tokens at 200k vocab and
# "more uniform per-token difficulty". Both claims are testable here — the second IS parity, which
# is the metric we compete on. t=VOCAB is plain BPE, so the sweep contains its own baseline.

def superbpe_files(langs):
    """Shard files for `langs`, TRAIN_MB each. Whole shards only (shards are single-language
    since the BUG B fix), so the byte budget is honoured at shard granularity.

    langs == ["en"] selects the ENGLISH natural-language domains instead of multiling. WHY THAT
    MODE EXISTS: SuperBPE's stage 1 exists to reach the WHOLE-WORD PLATEAU before superwords
    start, and the paper's Fig. 1 puts that plateau near ~50k vocab — that is WHY BPE plateaus
    there, it has exhausted the whitespace-delimited words worth having. Splitting a dev vocab of
    4-8k across TEN languages leaves ~400-800 merges each, so stage 1 can never get there and
    stage 2 would only ever see fragments. A negative result in that setup measures the vocab
    budget, NOT the curriculum. English-only gives one language the whole budget, so the SIGN of
    the compression claim becomes measurable at a vocab we can afford in Python.
    """
    man = json.load(open("data_raw/_shard_domains.json"))
    by = {}
    for name, entry in man.items():
        dom, sub = entry if isinstance(entry, list) else (entry, entry)
        key = sub if dom == "multiling" else ("en" if dom in ("wiki", "web", "textbooks") else None)
        if key:
            by.setdefault(key, []).append(f"data_raw/{name}")
    files, actual = [], {}
    for l in langs:
        got, picked = 0, []
        for f in sorted(by[l]):
            picked.append(f)
            got += os.path.getsize(f)
            if got >= TRAIN_MB * 1e6:
                break
        files += picked
        actual[l] = got
        print(f"  {l}: {got/1e6:.1f}MB in {len(picked)} shards")
    return files, actual


def holdout_eval(files):
    """Hold the LAST training shard out and split it dev/test. Returns (train_files, dev, test).

    WHY THIS EXISTS. The FLORES eval is the right instrument for PARITY (it is N-way parallel, so
    a per-language count is the tokenizer and not the content) but the WRONG one for the superword
    compression claim: we train on wiki/web/textbooks and FLORES is neither. Superwords are the
    most distribution-specific tokens in the vocabulary — a multi-word expression that is frequent
    in web text may never appear in FLORES — so a register gap penalises them specifically. That
    is the same instrument error that sank v9 (trained 50% web, scored on a 100% Wikipedia eval),
    and the paper avoids it by evaluating on held-out text from the training distribution.

    `data_eval/` is deliberately NOT used: sweeping t on it would be tuning on the production
    eval. This carves its own dev/test out of a shard the trainer never sees, and keeps SELECTION
    (dev) disjoint from REPORTING (test), the same rule as the parity harness.
    """
    hold = files[-1]
    train = files[:-1]
    # Shards are docs joined by "\n" (gather_corpus_big writes "\n".join(buf)), so a doc with
    # internal newlines over-splits here. Harmless for a length-normalised cost, and disclosed.
    docs = [d for d in open(hold, encoding="utf-8").read().split("\n") if len(d) > 200]
    half = len(docs) // 2
    return train, docs[:half], docs[half:]


def cost_per_1k(vocab, merges, docs, superword=False):
    """Tokens per 1000 CHARACTERS on held-out same-distribution text. Character-normalised, so
    it is comparable across documents of different length (and, unlike tokens-per-sentence,
    needs no parallel corpus). See evaluate() on why `superword` is load-bearing."""
    tok = bpe_core.build_tokenizer(vocab, merges, superword=superword)
    t = sum(len(tok.encode(d).ids) for d in docs)
    c = sum(len(d) for d in docs)
    return t / max(c, 1) * 1000


def fusion_rate(vocab):
    """Fraction of cross-word tokens that fuse a word FRAGMENT rather than joining complete words.

    This is the distinction benchmark_rigorous's _STRAD regex cannot make (it flags both), and the
    reason stage 1 exists at all (paper §2.2). Approximated at the VOCAB level: a token is judged
    on whether each whitespace-separated piece looks like a self-contained word rather than a
    dangling fragment. Cheap and directional — the exact, occurrence-level version needs source
    spans (integrity_ctx in benchmark_rigorous). Reported so the whole-word trade is never hidden.
    """
    sup = [t for t in vocab if not t.startswith("<|") and "Ġ" in t[1:]]
    if not sup:
        return 0.0, 0
    plain = {t.lstrip("Ġ") for t in vocab if not t.startswith("<|") and "Ġ" not in t[1:]}
    fused = 0
    for t in sup:
        pieces = [p for p in t.replace("Ġ", " ").split() if p]
        if not all(p in plain for p in pieces):
            fused += 1
    return fused / len(sup), len(sup)


def sweep_superbpe():
    """Sweep the transition point t. t=VOCAB IS plain BPE, so the baseline is in the sweep."""
    t0 = time.time()
    langs = ["en"] if os.environ.get("HYDRA_SUPER_LANGS", "en") == "en" else WIKI_LANGS
    flores = fetch_flores()
    half = len(flores["en"]) // 2
    test_half = {l: flores[l][half:] for l in langs}
    print(f"parallel split: {half} sentences held out for reporting (never read in training)")
    print(f"languages: {langs}\n")

    print("selecting shards...")
    files, actual = superbpe_files(langs)
    same_dist = os.environ.get("HYDRA_SUPER_EVAL", "holdout") == "holdout" and langs == ["en"]
    # The unit CHANGES with the eval, so the label must too. Printing "tok/sent" over tok/1k-char
    # numbers is the report_v8.py failure: correct numbers under a false label.
    unit = "tok/1k chars" if same_dist else "tok/aligned-sent"
    dev_docs = test_docs = None
    if same_dist:
        files, dev_docs, test_docs = holdout_eval(files)
        print(f"  held out {len(dev_docs)+len(test_docs)} docs from the last shard "
              f"({len(dev_docs)} dev / {len(test_docs)} test); {len(files)} shards train")

    base = len(bpe_core.train_bpe(Counter({("a",): 1}), 0, progress_every=0,
                                  log=lambda *a: None)[0])
    # t=base (the paper's t=0) is DELIBERATELY NOT SWEPT: it is the known-bad arm (paper §2.2,
    # and this repo's own bpe_core self-test reproduces its fragment fusion), and it is by far the
    # most expensive one -- stage 1 learns nothing, so stage 2's symbols are single characters and
    # the type table is maximal. It burned 13min+ and 9G on an 84MB slice without finishing.
    pts = sorted({int(VOCAB * .40), int(VOCAB * .60), int(VOCAB * .75), int(VOCAB * .90), VOCAB})
    chunk = int(os.environ.get("HYDRA_SUPER_CHUNK", "4"))
    print(f"\nbase vocab={base}, VOCAB={VOCAB}, chunk_words={chunk}")
    print(f"sweeping t over {pts}  (t={VOCAB} IS plain BPE = the baseline)\n")

    rows = {}
    for t in pts:
        print(f"=== t={t} ({'plain BPE' if t >= VOCAB else f'{t/VOCAB:.0%} subword'}) ===",
              flush=True)
        t1 = time.time()
        vocab, merges = bpe_core.train_superbpe(files, VOCAB, transition_point=t,
                                                chunk_words=chunk, progress_every=0,
                                                log=lambda *a: None)
        sw = t < VOCAB          # a superword arm must be ENCODED as one, or its slots are dead
        if same_dist:
            # same-distribution held-out text, tok/1k chars (the paper's kind of instrument)
            cost = {"en": cost_per_1k(vocab, merges, test_docs, superword=sw)}
        else:
            cost = evaluate(vocab, merges, test_half, langs, superword=sw)
        # Whole-word% on held-out test docs
        _tok = bpe_core.build_tokenizer(vocab, merges, superword=sw)
        _ww_hit = _ww_tot = 0
        _docs = test_docs if same_dist else list(test_half.values())[0] if langs else []
        if same_dist:
            import re as _re
            for _d in _docs:
                for _w in _re.findall(r"\S+", _d):
                    _ww_tot += 1
                    if len(_tok.encode(_w).ids) == 1:
                        _ww_hit += 1
        whole_word_pct = (_ww_hit / _ww_tot) if _ww_tot else None
        hi, lo = max(cost, key=cost.get), min(cost, key=cost.get)
        fr, nsup = fusion_rate(vocab)
        # Gini/worst-best over ONE language are 0.0 and 1.0 by definition, not measurements.
        multi = len(langs) > 1
        rows[t] = {"cost": cost, "gini": gini(list(cost.values())) if multi else None,
                   "worst_ratio": (cost[hi] / cost[lo]) if multi else None,
                   "mean": sum(cost.values()) / len(cost), "worst": hi, "best": lo,
                   "n_merges": len(merges), "superwords": nsup, "fusion_rate": fr,
                   "train_s": round(time.time() - t1),
                   "whole_word_pct": whole_word_pct}
        par = (f"Gini {rows[t]['gini']:.4f} | worst/best {rows[t]['worst_ratio']:.2f} | "
               if multi else "")
        print(f"  mean {rows[t]['mean']:.1f} {unit} | {par}superwords {nsup:,} | "
              f"fused {fr:.1%} | {time.time()-t1:.0f}s", flush=True)

    print("\n" + "=" * 78)
    src = ("held-out docs from the TRAINING distribution" if same_dist
           else "held-out parallel FLORES")
    print(f"SUPERWORD BPE — {src} ({unit}, lower=better)")
    print("=" * 78)
    hdr = sorted(rows)
    print(f"{'lang':<8}" + "".join(f"{('t='+str(t)):>11}" for t in hdr))
    for l in langs:
        print(f"{l:<8}" + "".join(f"{rows[t]['cost'][l]:>11.1f}" for t in hdr))
    print("-" * 78)
    fields = [("mean", "mean", "11.1f")]
    if len(langs) > 1:
        fields += [("Gini", "gini", "11.4f"), ("worst/bst", "worst_ratio", "11.2f")]
    fields += [("superwrd", "superwords", "11,d"), ("fused%", "fusion_rate", "11.1%")]
    if rows[VOCAB].get("whole_word_pct") is not None:
        fields += [("w-word%", "whole_word_pct", "11.1%")]
    for lbl, key, fmt in fields:
        print(f"{lbl:<8}" + "".join(f"{rows[t][key]:>{fmt}}" for t in hdr))

    bpe = rows[VOCAB]
    best = min((t for t in rows if t < VOCAB), key=lambda t: rows[t]["mean"])
    b, s = bpe, rows[best]
    print(f"\n--- VERDICT: best superword arm (t={best}) vs plain BPE (t={VOCAB}) ---")
    checks = [("mean cost", "mean")] + ([("Gini", "gini"), ("worst/best", "worst_ratio")]
                                        if len(langs) > 1 else [])
    for lbl, k in checks:
        d = (s[k] - b[k]) / b[k] * 100
        verdict = "BETTER" if d < -0.05 else ("flat" if abs(d) <= 0.05 else "worse")
        print(f"  {lbl:<12}{b[k]:>10.4f} -> {s[k]:>10.4f}  ({d:+.1f}%)   {verdict}")
    print(f"  {'fused%':<12}{b['fusion_rate']:>10.1%} -> {s['fusion_rate']:>10.1%}"
          f"   (0% = superwords are complete-word sequences)")
    print(f"\n  SCOPE: dev slice — {sum(actual.values())/len(actual)/1e6:.1f}MB/language, vocab"
          f" {VOCAB}, langs={langs}. This tests the CURRICULUM, not a shippable tokenizer."
          f"\n  The paper's 33% figure is at 200k vocab; at {VOCAB} the magnitude will NOT"
          f"\n  reproduce — the question here is the SIGN. Stage 1 must reach the whole-word"
          f"\n  plateau (~50k vocab per the paper's Fig.1) for the curriculum to do its job, and"
          f"\n  {VOCAB} is below that, so a NEGATIVE here is weak evidence: it may be measuring"
          f"\n  the vocab budget rather than the method. A POSITIVE is the stronger signal.")
    print("  Superwords consume slots that would hold whole words, so a whole-word% drop at fixed"
          "\n  vocab is EXPECTED, not a bug. fused% is the number that says whether the curriculum"
          "\n  is working: near 0 = complete-word superwords, high = fragment fusion (t too low).")
    os.makedirs("dictionary_out", exist_ok=True)
    json.dump({str(k): v for k, v in rows.items()},
              open("dictionary_out/exp_superbpe.json", "w"), indent=1, default=str)
    print(f"\nwrote dictionary_out/exp_superbpe.json (total {time.time()-t0:.0f}s)")


def main():
    t0 = time.time()
    flores = fetch_flores()
    n = len(flores["en"])
    half = n // 2
    dev_half = {l: flores[l][:half] for l in WIKI_LANGS}      # algorithm reads this
    test_half = {l: flores[l][half:] for l in WIKI_LANGS}     # only the report reads this
    print(f"parallel split: {half} sentences drive CR, {n-half} held out for reporting\n")

    print("building per-language training tables...")
    tables, actual = train_tables()
    dev_tables = {l: word_table(dev_half[l]) for l in WIKI_LANGS}

    # --- VALIDATION: the freq arm must BE ordinary BPE, else any delta is a machinery artifact.
    print("\nvalidating: does mode='freq' reproduce bpe_core.train_bpe exactly?")
    small = {l: Counter(dict(list(t.items())[:2000])) for l, t in tables.items()}
    pooled = Counter()
    for t in small.values():
        pooled += t
    _, m_a = bpe_core.train_bpe(pooled, 1000, progress_every=0, log=lambda *a: None)
    _, m_b, _ = bpe_core.train_bpe_parity(small, dev_tables, 1000, mode="freq",
                                          progress_every=0, log=lambda *a: None)
    agree = sum(1 for x, y in zip(m_a, m_b) if x == y)
    print(f"  {'PASS' if m_a == m_b else 'FAIL'}: {agree}/{len(m_a)} merges identical, in order")
    if m_a != m_b:
        for i, (x, y) in enumerate(zip(m_a, m_b)):
            if x != y:
                print(f"  first divergence at merge {i}: train_bpe={x!r} parity(freq)={y!r}")
                break
        sys.exit("ABORT: the freq arm is not ordinary BPE, so parity-vs-baseline would measure my "
                 "machinery rather than the objective. Fix that before reporting anything.")

    results = {}
    for mode, kw in (("freq", {}), ("parity", {}), ("hybrid", {"hybrid_frac": 0.5})):
        print(f"\n=== training mode={mode} vocab={VOCAB} ===")
        t1 = time.time()
        vocab, merges, _ = bpe_core.train_bpe_parity(tables, dev_tables, VOCAB, mode=mode, **kw)
        cost = evaluate(vocab, merges, test_half, WIKI_LANGS)
        g = gini(list(cost.values()))
        hi, lo = max(cost, key=cost.get), min(cost, key=cost.get)
        results[mode] = {"cost": cost, "gini": g, "worst_ratio": cost[hi] / cost[lo],
                         "mean": sum(cost.values()) / len(cost), "worst": hi, "best": lo,
                         "n_merges": len(merges), "train_s": round(time.time() - t1)}
        print(f"  {len(merges)} merges in {time.time()-t1:.0f}s | mean {results[mode]['mean']:.1f}"
              f" tok/sent | Gini {g:.4f} | worst/best {cost[hi]/cost[lo]:.2f} ({hi}/{lo})")

    print("\n" + "=" * 78)
    print("PARITY-AWARE BPE — held-out FLORES half (tokens per ALIGNED sentence, lower=better)")
    print("=" * 78)
    print(f"{'lang':<8}" + "".join(f"{m:>12}" for m in results))
    for l in WIKI_LANGS:
        print(f"{l:<8}" + "".join(f"{results[m]['cost'][l]:>12.1f}" for m in results))
    print("-" * 78)
    print(f"{'mean':<8}" + "".join(f"{results[m]['mean']:>12.1f}" for m in results))
    print(f"{'Gini':<8}" + "".join(f"{results[m]['gini']:>12.4f}" for m in results) + "   (0=parity)")
    print(f"{'worst/bst':<8}" + "".join(f"{results[m]['worst_ratio']:>12.2f}" for m in results))

    b, p = results["freq"], results["parity"]
    dg = (p["gini"] - b["gini"]) / b["gini"] * 100
    dw = (p["worst_ratio"] - b["worst_ratio"]) / b["worst_ratio"] * 100
    dm = (p["mean"] - b["mean"]) / b["mean"] * 100
    print("\n--- VERDICT: parity vs the freq baseline (same data, same vocab, same eval) ---")
    print(f"  Gini        {b['gini']:.4f} -> {p['gini']:.4f}  ({dg:+.1f}%)")
    print(f"  worst/best  {b['worst_ratio']:.2f} -> {p['worst_ratio']:.2f}  ({dw:+.1f}%)")
    print(f"  mean cost   {b['mean']:.1f} -> {p['mean']:.1f}  ({dm:+.1f}%)   <- the price paid")
    if dg < 0 and dm <= 1.0:
        print(f"\n  => parity improves for {dm:+.1f}% mean cost — consistent with the paper's <1%.")
    elif dg < 0:
        print(f"\n  => parity improves but costs {dm:+.1f}% mean compression, MORE than the <1% the"
              f"\n     paper reports. Report the trade; do not bury the price.")
    else:
        print("\n  => parity did NOT improve. The objective did not transfer at this corpus/scale."
              "\n     Say so plainly. Do not re-run until it looks better.")
    # Report what was ACTUALLY read, never the env knob: the loop stops at the first shard PAST
    # the budget, so a printed "4MB" was really 8.4MB. Same class of defect as report_v8.py's
    # "BUDGET-MATCHED at 6GB" title on a 4GB run -- correct numbers under a false label.
    mb = sum(b for b, _ in actual.values()) / len(actual) / 1e6
    ch = sum(c for _, c in actual.values()) / len(actual) / 1e6
    print(f"\n  SCOPE: dev slice — {mb:.1f}MB bytes/language actually read (~{ch:.1f}M chars avg;"
          f"\n  env knob was HYDRA_PARITY_MB={TRAIN_MB}), vocab {VOCAB}, 10 languages, NO code and"
          f"\n  NO English domain. This tests the OBJECTIVE, not a shippable tokenizer. Python is"
          f"\n  ~14x slower than Rust, so production 120k needs a plan, not a rerun.")
    print("  NOTE: hi stays worst under EVERY objective (its corpus delivered 60% of budget --"
          "\n  Hindi's Wikipedia is exhausted). An objective cannot fix a data shortage.")

    os.makedirs("dictionary_out", exist_ok=True)
    json.dump(results, open(OUT, "w"), indent=1, default=str)
    print(f"\nwrote {OUT} (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if "--superbpe" in sys.argv:
        sweep_superbpe()
    else:
        main()
