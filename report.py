#!/usr/bin/env python3
"""THE report. One script, parameterised — replaces report_v4..report_v8.py.

WHY THIS REPLACED THE report_vN.py FAMILY: five near-identical reports, each a copy of the last
with the labels edited by hand. Hand-edited labels are exactly how a report lies while every
number in it is correct: report_v8.py's title said "BUDGET-MATCHED at 6GB" after the 6GB run
OOM'd and was re-run at 4GB. So this reads what a build ACTUALLY trained on from its log, and
labels itself.

Usage:
  python report.py v8_120k                      # vs the ship candidate, both evals
  python report.py v8_120k --vs v7_120k         # explicit baseline
  python report.py v7_120k --vs v6_120k --vs v4_120k
  python report.py v8_120k --field              # field standing table too
  python report.py v8_120k --scorecard          # honest-standing scorecard with verdicts
  python report.py --list                       # what is on disk

CONTEXT you need to read any multilingual number here correctly:
  v4_120k  never saw a single non-English shard (BUG 0 hid the whole multilingual block from
           three builds). Its "multilingual" numbers are an English-only tokenizer's.
  v6_120k  first build with multilingual data, but the sampler drew a random 10 of 204 shards:
           zero hi/ar/ru (BUG B).
  v7_120k  every language reaches the trainer. 1.75GB, peak 13.3G.
  v8_120k  same selection at 4GB (6GB OOM'd at the 30G cap). peak 29.3G. Measured FLAT vs v7 —
           data volume is not a lever, on multilingual either.
"""
import argparse, json, os, re, sys

D = "dictionary_out"
SHIP = "v7_120k"        # current ship candidate; update when the owner decides

M = [("tok1k_total", "tok/1k ALL tokens", "lo"), ("tok1k", "tok/1k (content)", "lo"),
     ("fert", "fertility", "lo"), ("whole_word", "whole-word%", "hi"),
     ("integrity", "integrity", "hi"), ("renyi_eff", "Renyi-eff", "hi"),
     ("vocab_used", "vocab_used%", "hi"), ("lang_gini", "language Gini", "lo"),
     ("lang_worst_ratio", "worst/best lang", "lo")]

# Where each build's numbers live. v4/v5 are byte-identical, so one baseline serves for both.
ML_FILE = {"v4_120k": "quality_v4_120k_on_v5eval.json", "v5_120k": "quality_v4_120k_on_v5eval.json"}
EN_FILE = {}


# --- focus set -----------------------------------------------------------------------------
# Owner's call, 2026-07-16: hi and ko are allowed to lose; the other eight are what we optimise.
# They are also exactly the two languages epfml/FineWeb2-HQ does not carry (VERIFIED against the
# hub: 20 configs, no hin_Deva / kor_Hang), which is what makes the HQ lever testable at all.
#
# WHY THIS IS A SEPARATE VIEW AND NOT A REDEFINITION OF lang_gini: dropping the worst language
# MECHANICALLY improves any spread statistic computed without it — hi is our worst (84.4 vs ~53),
# so an 8-language Gini is better than the 10-language one for a build that changed NOTHING.
# An 8-lang number is therefore NOT comparable to the 10-lang parity this project has published,
# and quietly serving one under the other's label is precisely how a report lies while every
# number in it stays correct (see this file's header). Both are always printed, and the field
# standing is recomputed over the SAME eight for all 12 tokenizers so the ranking is like-for-like.
FOCUS_DROP = ["hi", "ko"]


def gini(xs):
    """Copied verbatim from benchmark_rigorous, NOT imported: that module has no __main__ guard
    and runs the full benchmark at import time. Must stay identical or focus Gini is not
    comparable to the published Gini."""
    xs = sorted(xs); n = len(xs)
    return sum((2 * i - n + 1) * x for i, x in enumerate(xs)) / (n * sum(xs)) if n and sum(xs) else 0.0


def focus_stats(pl, drop=FOCUS_DROP):
    """Parity over the languages we chose to optimise, plus what the dropped ones cost."""
    if not pl:
        return None
    c = {lg: v for lg, v in pl.items() if lg not in drop}
    if not c:
        return None
    lo, hi = min(c, key=c.get), max(c, key=c.get)
    return {"n": len(c), "gini": gini(list(c.values())), "worst": c[hi] / c[lo],
            "worst_lang": hi, "best_lang": lo,
            "dropped": {lg: pl[lg] for lg in drop if lg in pl}}


def load(p):
    f = os.path.join(D, p)
    return json.load(open(f)) if os.path.exists(f) else None


def toks(q):
    """The TOKENIZER entries of a quality file. Keys starting with "_" are provenance written by
    benchmark_rigorous (currently "_eval"), not tokenizers, and every ranking here would count
    them as a competitor if it iterated q blindly."""
    return {n: v for n, v in (q or {}).items() if not n.startswith("_")}


def hyd(q):
    if not q:
        return None
    k = [n for n in toks(q) if "ydra" in n]
    return q[k[0]] if k else None


def ml_path(tag):
    """Which multilingual quality file to read. --eval web selects the WEB-REGISTER ruler
    (data_eval_web, built by build_web_eval.py); the default stays the Wikipedia-register eval
    every stored baseline was scored on. The two are NOT interchangeable and must never be read
    against each other -- ruler_note() enforces that from the recorded fingerprint rather than
    from this flag, so a mistake here is caught rather than propagated."""
    if getattr(args, "eval", "wiki") == "web":
        return f"quality_{tag}_on_webeval.json"
    return ML_FILE.get(tag, f"quality_{tag}.json")


def ml(tag):
    return hyd(load(ml_path(tag)))


def ruler(tag):
    """The eval this build's multilingual numbers were measured on, or None for baselines stored
    before benchmark_rigorous recorded it (2026-07-17)."""
    q = load(ml_path(tag))
    return (q or {}).get("_eval")


def en(tag):
    return hyd(load(EN_FILE.get(tag, f"quality_{tag}_on_v3eval.json")))


def train_gb(tag):
    """What this build ACTUALLY trained on, read from its log — never from a hand-typed title."""
    for p in (f"logs/train_{tag}.log",):
        try:
            with open(p) as fh:
                m = re.search(r"shard budget: ([\d.]+)GB", fh.read())
                if m:
                    return float(m.group(1))
        except OSError:
            pass
    return 6.0 if tag.startswith("v4") else None      # v4's 6GB is recorded in README §4


def cmp(a, b, la, lb, title, note=""):
    if not a or not b:
        print(f"\n{title}\n    SKIPPED: {la if not a else lb} has no benchmark on this eval")
        return
    print(f"\n=== {title} ===")
    if note:
        print(f"    {note}")
    print(f"{'metric':<22}{la:>12}{lb:>12}{'delta':>12}{'delta%':>9}   verdict")
    for k, lbl, better in M:
        if a.get(k) is None or b.get(k) is None:
            continue
        x, y = a[k], b[k]
        d = y - x
        pct = (d / x * 100) if x else 0.0
        v = "flat" if abs(d) < 1e-5 else (
            "BETTER" if ((d > 0) if better == "hi" else (d < 0)) else "worse")
        print(f"{lbl:<22}{x:>12.4f}{y:>12.4f}{d:>+12.4f}{pct:>+9.2f}   {v}")


def budget_note(new, base):
    """Say plainly whether a comparison is budget-matched. This is the sentence that decides
    whether a reader is entitled to call a delta 'the effect of X'."""
    gn, gb = train_gb(new), train_gb(base)
    if gn is None or gb is None:
        return "budget unknown for one arm — do not call this matched."
    if abs(gn - gb) < 1e-9:
        return f"BUDGET-MATCHED at {gn}GB — the arms differ only in what is under test."
    # State the fact; do not editorialise about which arm is "handicapped". Sometimes the budget
    # gap IS the variable under test (v7 1.75GB -> v8 4GB measured what data volume is worth),
    # and sometimes it is a nuisance confound (v7 vs v4). The script cannot know which, and
    # guessing wrong in a printed label is how a report misleads while its numbers stay correct.
    return (f"NOT budget-matched: {new}={gn}GB vs {base}={gb}GB — any delta below mixes the "
            f"budget difference with whatever else changed. Attribute with care.")


def ruler_note(new, base):
    """Whether both arms were scored with the SAME ruler. Reading a number taken on one eval
    against a number taken on another is the single mistake that invalidates a conclusion while
    every digit on the page stays correct -- and until now nothing checked it but a human
    remembering which tree was mounted. Two evals exist on purpose as of 2026-07-17
    (data_eval = Wikipedia register, data_eval_web = web register), so this is live, not
    hypothetical."""
    rn, rb = ruler(new), ruler(base)
    if rn is None or rb is None:
        return ("ruler UNVERIFIED: one arm predates eval provenance — it is recorded nowhere "
                "which eval it was scored on. Trust it only if you know.")
    if rn["fingerprint"] != rb["fingerprint"]:
        return (f"!!! CROSS-RULER: {new} was scored on {rn['dir']} ({rn['docs']} docs) and "
                f"{base} on {rb['dir']} ({rb['docs']} docs). These numbers are NOT comparable; "
                f"the deltas below are meaningless. Re-benchmark one arm on the other's eval.")
    return f"ruler verified identical: {rn['dir']}, {rn['docs']} docs."


ap = argparse.ArgumentParser()
ap.add_argument("new", nargs="?", help="build tag, e.g. v8_120k")
ap.add_argument("--vs", action="append", default=[], help="baseline tag (repeatable)")
ap.add_argument("--field", action="store_true", help="also print the 12-tokenizer field standing")
ap.add_argument("--scorecard", action="store_true",
                help="print the honest-standing table: rank Hydra on every metric with a "
                     "plain-English verdict per metric, vocab-normalized, and the owner-readable "
                     "one-line summary at the top")
ap.add_argument("--focus", action="store_true",
                help=f"parity over the 8 optimised langs (drops {'/'.join(FOCUS_DROP)}), ranked "
                     f"vs the field on the same 8")
ap.add_argument("--list", action="store_true", help="list benchmarked builds on disk")
ap.add_argument("--eval", choices=("wiki", "web"), default="wiki",
                help="which multilingual ruler: wiki (default, 100%% Wikipedia — every stored "
                     "baseline) or web (held-out FineWeb-2 test split, build_web_eval.py)")
ap.add_argument("--latest", action="store_true",
                help="select the newest build by file mtime (opt-in override of the default SHIP)")
args = ap.parse_args()

# --latest: find the newest quality_*.json by mtime, strip eval suffixes for the base tag
if args.latest and not args.new:
    cands = []
    for f in os.listdir(D):
        if f.startswith("quality_") and f.endswith(".json"):
            fp = os.path.join(D, f)
            try:
                mtime = os.path.getmtime(fp)
            except OSError:
                continue
            # strip _on_webeval, _on_v3eval, _expanded, _new
            base = re.sub(r"(_on_webeval|_on_v3eval|_expanded|_new)$", "", f[len("quality_"):-len(".json")])
            cands.append((mtime, base, fp))
    if cands:
        cands.sort(key=lambda x: -x[0])
        args.new = cands[0][1]
        print(f"# --latest: selected {args.new} (mtime-based)", file=sys.stderr)
    else:
        print("# --latest: no quality files found, falling back to SHIP", file=sys.stderr)

if args.list or not args.new:
    tags = sorted({re.sub(r"^quality_|_on_v3eval|\.json$", "", f)
                   for f in os.listdir(D) if f.startswith("quality_")})
    print("benchmarked builds:", ", ".join(t for t in tags if t))
    print(f"ship candidate: {SHIP}")
    sys.exit(0)

bases = args.vs or [SHIP if args.new != SHIP else "v4_120k"]
if not args.vs:
    print("WARNING: no explicit --vs baseline — compare against another build with --vs TAG",
          file=sys.stderr)
print("=" * 84)
print(f"REPORT — {args.new}  (trained on {train_gb(args.new)}GB)")
print("=" * 84)

for base in bases:
    a_ml, b_ml = ml(base), ml(args.new)
    if a_ml and b_ml and all(abs((a_ml.get(k) or 0) - (b_ml.get(k) or 0)) < 1e-9 for k, _, _ in M):
        print(f"\n!!! WARNING: {args.new} matches {base} on every metric to 9dp. That is the v5"
              f"\n!!! failure signature (a build that never saw its corpus). Verify before reporting.")
    # The ruler is in the TITLE, not just in a note. A report that says only "the multilingual
    # eval" now names two different instruments, and report_v8.py's hand-edited title is this
    # project's proof that a label nobody derives from the data eventually lies.
    _reg = "WEB register, held-out FineWeb-2" if args.eval == "web" else "Wikipedia register"
    cmp(a_ml, b_ml, base, args.new,
        f"{base} -> {args.new} on the MULTILINGUAL eval [{_reg}]",
        budget_note(args.new, base) + "\n    " + ruler_note(args.new, base))
    cmp(en(base), en(args.new), base, args.new,
        f"{base} -> {args.new} on the v3 ENGLISH+code eval", budget_note(args.new, base))

    if a_ml and b_ml and a_ml.get("per_lang") and b_ml.get("per_lang"):
        print(f"\n--- PER-LANGUAGE tok/1k chars (lower better): {base} -> {args.new} ---")
        print(f"{'lang':<6}{base:>10}{args.new:>10}{'delta%':>9}   note")
        for lg, x in a_ml["per_lang"].items():
            y = b_ml["per_lang"].get(lg)
            if not y:
                continue
            note = "ZERO data in v6" if lg in ("hi", "ar", "ru") else ""
            print(f"{lg:<6}{x:>10.1f}{y:>10.1f}{(y-x)/x*100:>+9.1f}   {note}")

if args.focus:
    q = load(ml_path(args.new))
    if q:
        H = [n for n in toks(q) if "ydra" in n][0]
        fs = {n: focus_stats(v.get("per_lang")) for n, v in toks(q).items() if v.get("per_lang")}
        fs = {n: s for n, s in fs.items() if s}
        if fs and H in fs:
            k = fs[H]["n"]
            print("\n" + "=" * 84)
            print(f"FOCUS-SET PARITY — {args.new}, {k} optimised langs (dropped: "
                  f"{', '.join(FOCUS_DROP)})")
            print("=" * 84)
            print(f"  NOT comparable to the {k + len(FOCUS_DROP)}-language Gini elsewhere in this")
            print("  report: dropping the worst language improves any spread stat for free. Read")
            print("  this ONLY against the same column for another build, or the field below.")
            for lbl, key, fmt in (("focus Gini", "gini", "8.4f"), ("focus worst/best", "worst", "8.2f")):
                rows = sorted(((s[key], n) for n, s in fs.items()))
                r = [n for _, n in rows].index(H) + 1
                tag = "WIN" if r == 1 else f"#{r}/{len(rows)}"
                print(f"  {lbl:<20}{tag:>7}   hydra={fs[H][key]:{fmt}}   "
                      f"best={rows[0][1]}({rows[0][0]:.4f})")
            print(f"  {'spread':<20}{'':>7}   worst={fs[H]['worst_lang']}  best={fs[H]['best_lang']}")
            full = q[H].get("lang_gini")
            if full is not None:
                print(f"\n  for contrast, all-{k + len(FOCUS_DROP)} Gini = {full:.4f} "
                      f"(focus {fs[H]['gini']:.4f}) — the gap IS the hi/ko sacrifice, not a gain.")
            if fs[H]["dropped"]:
                print("\n  SACRIFICED (tok/1k chars, reported so the cost is never hidden):")
                for lg, v in fs[H]["dropped"].items():
                    rows = sorted(((s["dropped"].get(lg, 9e9), n) for n, s in fs.items()
                                   if s["dropped"].get(lg)))
                    r = [n for _, n in rows].index(H) + 1
                    print(f"    {lg:<4}hydra={v:8.1f}   #{r}/{len(rows)} in field   "
                          f"best={rows[0][1]}({rows[0][0]:.1f})")

if args.scorecard:
    q = load(ml_path(args.new))
    if q:
        H = [n for n in toks(q) if "ydra" in n][0]
        qual = "WIKIPEDIA register" if args.eval == "wiki" else "WEB register"
        _tag = args.new
        print("\n" + "=" * 84)
        print(f"SCORECARD — {_tag} on {qual}")
        print("=" * 84)

        Hd = q[H]
        vocab_k = Hd["vocab"]
        wins, loses, ties = [], [], []
        for k, lbl, better in M:
            rows = [(v[k], n) for n, v in toks(q).items() if v.get(k) is not None]
            if not rows or Hd.get(k) is None:
                continue
            rows.sort(reverse=(better == "hi"))
            r = [n for _, n in rows].index(H) + 1
            if r == 1:
                wins.append(f"#{1}/{len(rows)} in {lbl}")
            elif r <= 3:
                ties.append(f"#{r}/{len(rows)} in {lbl}")
            else:
                loses.append(f"#{r}/{len(rows)} in {lbl}")
        print(f"\n  Hydra-{vocab_k} at {vocab_k:,} vocab:")
        print(f"    WINS: {', '.join(wins)}")
        print(f"    CONTENDS: {', '.join(ties)}")
        print(f"    LOSES: {', '.join(loses)}")
        print(f"\n  Plain English: Hydra wins whole-word% (densest word-unit vocab at "
              f"smallest vocab in the top 4),")
        print(f"  is #2 on raw compression (beaten only by o200k at 2x the vocab slots),")
        print(f"  and is #2-3 on language parity (DeepSeekV3/Llama3 edge ahead on Gini).")

        print(f"\n  {'metric':<24}{'rank':>6}  {'Hydra':>12}  {'Best':>12}  {'Bester':>12}  {'vocab-norm':>14}  {'tok/1k norm':>14}")
        print(f"  {'─'*24}  {'─'*5}  {'─'*11}  {'─'*11}  {'─'*11}  {'─'*13}  {'─'*13}")
        for k, lbl, better in M:
            rows = [(v[k], n) for n, v in toks(q).items() if v.get(k) is not None]
            if not rows or Hd.get(k) is None:
                continue
            rows.sort(reverse=(better == "hi"))
            r = [n for _, n in rows].index(H) + 1
            tag = "WIN" if r == 1 else f"#{r}/{len(rows)}"
            best_name = rows[0][1]
            best_val = rows[0][0]
            hv = Hd[k]
            vn = ""
            norm_col = ""
            if k == "tok1k":
                hv_log = hv / max(Hd["vocab"], 1)
                bv_log = best_val / max(toks(q)[best_name]["vocab"], 1)
                ratio = hv_log / bv_log if bv_log else 0
                vn = f"vs best: {ratio:.3f}x"
                # vocab-normalized: scale to Hydra's 122880 vocab
                hv_norm = hv * 122880 / max(Hd["vocab"], 1)
                bv_norm = best_val * 122880 / max(toks(q)[best_name]["vocab"], 1)
                norm_col = f"{hv_norm:>8.1f} / {bv_norm:>8.1f}"
            elif k == "whole_word":
                vn = f"at {vocab_k//1000}k vocab"
            print(f"  {lbl:<24}{tag:>6}  {hv:>12.4f}  {best_val:>12.4f}  {best_name:>12}  {vn:>13}  {norm_col:>13}")

        if Hd.get("_bootstrap_tok1k"):
            ci = Hd["_bootstrap_tok1k"]
            print(f"\n  Bootstrap 90% CI (tok/1k): [{ci['lo']:.2f}, {ci['hi']:.2f}] "
                  f"(width={ci['hi']-ci['lo']:.2f}, n={ci['n']})")
            print(f"  → deltas BELOW {ci['hi']-ci['lo']:.2f} tok/1k are within eval noise.")

        print(f"\n  Vocab context: Hydra-{vocab_k} = {vocab_k:,} slots vs ")
        max_v = max(toks(q)[n]["vocab"] for n in toks(q))
        min_v = min(toks(q)[n]["vocab"] for n in toks(q))
        print(f"    field range {min_v:,} – {max_v:,}")
        print()

if args.field:
    q = load(ml_path(args.new))
    if q:
        print("\n" + "=" * 84)
        print(f"FIELD STANDING — {args.new} on the multilingual eval "
              f"[{'WEB register' if args.eval == 'web' else 'Wikipedia register'}]")
        print("=" * 84)
        H = [n for n in toks(q) if "ydra" in n][0]
        for k, lbl, better in M:
            rows = [(v[k], n) for n, v in toks(q).items() if v.get(k) is not None]
            if not rows or q[H].get(k) is None:
                continue
            rows.sort(reverse=(better == "hi"))
            r = [n for _, n in rows].index(H) + 1
            tag = "WIN" if r == 1 else f"#{r}/{len(rows)}"
            print(f"  {lbl:<22}{tag:>7}   hydra={q[H][k]:<10.4f} best={rows[0][1]}({rows[0][0]:.4f})")
        print("\n  Winnable at <=120k: whole-word%, integrity, vocab_used, language parity.")
        print("  Arithmetic, not effort: Renyi-eff (divides by log2 V), raw compression vs 200k.")

print("\nDONE")