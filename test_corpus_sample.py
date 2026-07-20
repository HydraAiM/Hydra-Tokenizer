#!/usr/bin/env python3
"""Tests for corpus_sample.select_shards -- the module that has silently lied THREE times.

Why this file exists at all (no other module here has tests): every defect in this selector has
been INVISIBLE downstream. BUG 0 dropped 100% of multilingual text from three consecutive builds
and every metric stayed plausible; dictionary_v5_120k came out byte-identical to v4_120k and the
report cheerfully printed "flat" for every number. BUG B then dropped Hindi, Arabic and Russian
specifically, and the only reason anyone noticed was that those three languages -- and only those
three -- got worse in v6. A selector that fails silently cannot be checked by looking at results,
so it has to be checked directly.

Run: .venv/bin/python test_corpus_sample.py
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus_sample
from corpus_langs import DOMAIN_WEIGHTS, WIKI_LANGS, WIKI_LANG_WEIGHTS

FAILS = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def build_corpus(root, shard_mb=8):
    """A synthetic corpus with the real one's SHAPE: 8 domains, multiling split into 10
    single-language shard sets, code into 12. CJK/Devanagari/Arabic/Cyrillic shards are made
    3x fatter per shard than Latin ones, because that byte/char asymmetry is exactly what let
    shard size silently decide the mix before v7."""
    os.makedirs(root, exist_ok=True)
    dense = {"zh", "ja", "ko", "hi", "ar", "ru"}          # ~3 bytes/char scripts
    supply_mb = {                                          # total MB available per domain
        "code": 3580, "code_reasoning": 1610, "web": 1760, "wiki": 1180,
        "multiling": 7400, "textbooks": 1320, "math_reasoning": 140, "tool": 320,
    }
    manifest, fid = {}, 0
    for dom, total_mb in supply_mb.items():
        if dom == "multiling":
            subs = WIKI_LANGS
            # Mirror the gather: per-language CHAR budget is weighted, and dense scripts then
            # inflate ~3x on disk. So supply per language is NOT uniform.
            raw = {l: WIKI_LANG_WEIGHTS[l] * (3 if l in dense else 1) for l in subs}
            tot = sum(raw.values())
            sub_mb = {l: total_mb * raw[l] / tot for l in subs}
        elif dom == "code":
            from corpus_langs import CODE_LANGS
            subs = CODE_LANGS
            sub_mb = {s: total_mb / len(subs) for s in subs}
        else:
            subs = [dom]
            sub_mb = {dom: total_mb}
        for s in subs:
            per = shard_mb * (3 if s in dense else 1)
            n = max(1, int(sub_mb[s] / per))
            for _ in range(n):
                name = f"f{fid}.txt"
                with open(os.path.join(root, name), "wb") as w:
                    w.truncate(int(per * 1024 * 1024))     # sparse: no real disk cost
                manifest[name] = [dom, s]
                fid += 1
    with open(os.path.join(root, corpus_sample.MANIFEST_NAME), "w") as w:
        json.dump(manifest, w)
    return sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith(".txt"))


def main():
    tmp = tempfile.mkdtemp(prefix="hydra_sample_test_")
    try:
        root = os.path.join(tmp, "data_raw")
        files = build_corpus(root)
        print(f"synthetic corpus: {len(files)} shards, "
              f"{sum(os.path.getsize(f) for f in files)/1e9:.1f}GB\n")

        BUDGET = 1.75                                      # the budget v6/v7 actually train at
        sel, total, bd = corpus_sample.select_shards(files, BUDGET, detail=True)

        # --- 1. THE BUG B TEST: every language must actually be there. ---
        langs = {s for (d, s), b in bd.items() if d == "multiling" and b > 0}
        missing = sorted(set(WIKI_LANGS) - langs)
        check("every wiki language contributes shards", not missing,
              f"missing={missing}" if missing else f"all {len(langs)}/10 present")

        # v6's actual failure, asserted directly so a regression names itself.
        for l in ("hi", "ar", "ru"):
            got = bd.get(("multiling", l), 0)
            check(f"  {l} (got ZERO in v6) has data", got > 0, f"{got/1e6:.0f}MB")

        # --- 2. Budget is respected. An over-budget selection OOMs the box at the 15G cap. ---
        check("budget respected", total <= BUDGET * 1e9,
              f"{total/1e9:.3f}GB <= {BUDGET}GB")
        check("budget substantially used", total >= 0.95 * BUDGET * 1e9,
              f"{total/1e9:.3f}GB = {100*total/(BUDGET*1e9):.1f}% of budget")

        # --- 3. Domain shares follow the DECLARED mix, not shard sizes. ---
        dom_b = {}
        for (d, s), b in bd.items():
            dom_b[d] = dom_b.get(d, 0) + b
        print()
        for d in sorted(dom_b, key=lambda k: -dom_b[k]):
            want = 100 * DOMAIN_WEIGHTS[d]
            print(f"    {d:16s} {dom_b[d]/1e9:6.3f}GB  got {100*dom_b[d]/total:4.1f}%  "
                  f"declared {want:4.1f}%")
        # math_reasoning holds only 0.14GB, less than its 9.2% share, so it caps out and its
        # shortfall is re-waterfilled over the others -- everyone else lands slightly HIGH.
        # Check the un-capped domains against their declared share with that in mind.
        capped = {d for d in dom_b if dom_b[d] >= 0.99 * sum(
            os.path.getsize(f) for f in files if corpus_sample.domain_of(f) == d)}
        off = {d: abs(100 * dom_b[d] / total - 100 * DOMAIN_WEIGHTS[d])
               for d in dom_b if d not in capped}
        check("uncapped domain shares track the declared mix (<=4pp)",
              all(v <= 4.0 for v in off.values()),
              "max drift " + max(f"{d} {v:.1f}pp" for d, v in off.items()))
        check("small domain caps out rather than starving others",
              "math_reasoning" in capped, f"capped={sorted(capped)}")

        # --- 4. WIKI_LANG_WEIGHTS actually reach the trainer (they never have before). ---
        ml_tot = dom_b["multiling"]
        print()
        wsum = sum(WIKI_LANG_WEIGHTS.values())
        drift = {}
        for l in WIKI_LANGS:
            got = 100 * bd.get(("multiling", l), 0) / ml_tot
            want = 100 * WIKI_LANG_WEIGHTS[l] / wsum
            drift[l] = abs(got - want)
            print(f"    multiling/{l:3s} {bd.get(('multiling', l), 0)/1e6:7.1f}MB  "
                  f"got {got:4.1f}%  declared {want:4.1f}%")
        # Tolerance is shard granularity, not sloppiness: a language's target is ~35-65MB and
        # shards are 8-24MB, so it cannot land closer than roughly one shard.
        check("per-language shares track WIKI_LANG_WEIGHTS (<=5pp)",
              all(v <= 5.0 for v in drift.values()),
              "max drift " + max(f"{l} {v:.1f}pp" for l, v in drift.items()))

        # --- 5. Determinism: pre-registered comparisons are worthless if selection wanders. ---
        sel2, total2 = corpus_sample.select_shards(files, BUDGET)
        check("deterministic across calls", sel == sel2 and total == total2)
        corpus_sample._manifest_cache.clear()
        sel3, _ = corpus_sample.select_shards(files, BUDGET)
        check("deterministic across a cold manifest cache", sel == sel3)

        # --- 6. The BUG 0 guard: refuse to sample rather than mis-sample. ---
        root2 = os.path.join(tmp, "unlabelled")
        os.makedirs(root2)
        for i in range(5):
            open(os.path.join(root2, f"f{i}.txt"), "wb").close()
        raised = False
        try:
            corpus_sample.select_shards(
                sorted(os.path.join(root2, f) for f in os.listdir(root2)), 1.0)
        except RuntimeError:
            raised = True
        check("raises on a corpus with no recoverable domains (BUG 0 guard)", raised)

        # --- 7. Backward compatibility: a pre-v7 flat manifest must still resolve. ---
        root3 = os.path.join(tmp, "legacy")
        os.makedirs(root3)
        legacy = {}
        for i in range(20):
            name = f"f{i}.txt"
            with open(os.path.join(root3, name), "wb") as w:
                w.truncate(8 * 1024 * 1024)
            legacy[name] = "code" if i < 10 else "wiki"    # bare string = old format
        with open(os.path.join(root3, corpus_sample.MANIFEST_NAME), "w") as w:
            json.dump(legacy, w)
        lf = sorted(os.path.join(root3, f) for f in os.listdir(root3) if f.endswith(".txt"))
        lsel, ltot, lbd = corpus_sample.select_shards(lf, 0.1, detail=True)
        check("pre-v7 flat manifest still resolves (sub == domain)",
              set(lbd.keys()) == {("code", "code"), ("wiki", "wiki")}, str(sorted(lbd.keys())))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
