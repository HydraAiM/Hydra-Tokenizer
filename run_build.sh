#!/usr/bin/env bash
# THE build pipeline. One script, parameterised — replaces run_v7.sh / run_v8.sh (and supersedes
# run_v2..v6.sh, kept only as historical records of what those runs did).
#
# WHY THIS REPLACED THE run_vN.sh FAMILY: there were 12 near-identical run_*/report_* scripts,
# ~1200 lines, each a copy-paste of the last with one number changed. That is not harmless
# duplication — it is the same failure mode as the bugs this project keeps hitting. A fix or a
# guard added to run_v7.sh did not exist in run_v6.sh, and `reconstruct_shard_manifest.py` went
# on asserting "a short shard ends a domain" for a whole release after the gather stopped
# guaranteeing it. Mechanics belong in ONE hardened place; what a run PREDICTS belongs in
# README §4, not re-pasted into a bash header nobody diffs.
#
# Usage:
#   ./run_build.sh --tag v12 --train-gb 4         # train + bench + validate, default 92160 vocab
#   ./run_build.sh --tag sweep --train-gb 4 --vocab 61440   # tag = dictionary_sweep_60k
#   ./run_build.sh --tag v12 --dry-run            # run every guard, skip the train
#
# Guards, in order, all of them fail LOUDLY and say WHY (each one exists because its absence
# already cost this project a build):
#   1. no concurrent memory-heavy job  -- two at once OOM the box
#   2. gather completed                -- a half-gathered corpus trains fine and lies
#   3. eval identical to the baseline  -- v5 was a no-op nobody caught for three builds
#   4. every language in the selection -- BUG B starved hi/ar/ru to zero
#   5. predicted trainer memory        -- BUG C; refuses instead of OOMing 8 minutes later
#   6. build differs from its parents  -- v5 came out byte-identical to v4
set -uo pipefail
cd "$(dirname "$0")"
source ~/.bashrc >/dev/null 2>&1 || true
PY=./.venv/bin/python
mkdir -p logs   # 2026-07-20: logs/ was found deleted entirely (HANDOVER.md `-6`); every stage
                # below writes here unconditionally and none of them created it themselves.

# VOCAB default updated 2026-07-20: 90k (92160) won the 50k-90k sweep under the new
# English/code/math mix (see dictionary_config.py's VOCAB_SIZE comment) -- was 122880, the old
# multiling-mix ceiling, which is no longer this script's default target.
TAG=""; TRAIN_GB=""; VOCAB=92160; DRY=0
# RE-BASELINED A THIRD TIME 2026-07-20 (same day): owner reallocated the mix again (40% general
# / 25% math+reasoning / 25% code+reasoning / 5% tool+reasoning / 5% law -- the new `law` domain,
# common-pile/caselaw_access_project) -- an 8th domain again, but a DIFFERENT 8th domain than
# v11's `multiling`, so `_eval_baseline_english_v1` (7 domains, no law) no longer matches either.
# `_eval_baseline_law_v1` is a snapshot of data_eval taken right after this mix's first gather --
# fresh source of truth for THIS mix, kept separate from BOTH prior baselines
# (_eval_baseline_english_v1 for the 50k-90k sweep's 7-domain mix, _eval_baseline_v11 for the old
# multilingual mix). Never diff quality_*.json across any of the three -- same discipline as the
# existing Wikipedia-eval vs web-eval ruler split, now with a third ruler in the family.
BASE_EVAL="_eval_baseline_law_v1"
EN_EVAL="_backup_v3corpus/data_eval"       # v3's English+code eval = the cost side
WEB_EVAL="data_eval_web"                   # held-out WEB register (build_web_eval.py), v9+
while [ $# -gt 0 ]; do
  case "$1" in
    --tag)      TAG="$2"; shift 2 ;;
    --train-gb) TRAIN_GB="$2"; shift 2 ;;
    --vocab)    VOCAB="$2"; shift 2 ;;
    --dry-run)  DRY=1; shift ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done
[ -n "$TAG" ] || { echo "ABORT: --tag required (e.g. --tag v9)"; exit 2; }
[ -n "$TRAIN_GB" ] || { echo "ABORT: --train-gb required"; exit 2; }

# CHANGED 2026-07-20: NAME used to hardcode "_120k" regardless of $VOCAB -- a 50k-90k sweep run
# through this would have every build silently mislabeled dictionary_<tag>_120k.json no matter
# what vocab it actually trained, making the sweep's own output indistinguishable from itself.
# Derived from the vocab actually passed in, same "single source of truth" fix as Guard 4 above.
NAME="${TAG}_$(( VOCAB / 1024 ))k"
OUT="dictionary_out/dictionary_${NAME}.json"
LOG="logs/run_${TAG}_orchestrator.log"
exec >>"$LOG" 2>&1
echo "=== run_build $TAG start $(date -Is) train_gb=$TRAIN_GB vocab=$VOCAB ==="

# OWNER CAP: 30G (raised from 15G, 2026-07-16), ONE memory-heavy job at a time — 30G of a 45G box
# leaves ~15G headroom, so two concurrent trains still take the machine down. The scope makes a
# miscalibration kill the JOB, never the box. MemorySwapMax=0 so an over-budget run dies in
# seconds instead of thrashing swap for six minutes (v6 did exactly that).
MEM_CAP="${HYDRA_MEM_CAP_GB:-30}"
CAP="systemd-run --user --scope -p MemoryMax=${MEM_CAP}G -p MemorySwapMax=0 -q"
TIME=$([ -x /usr/bin/time ] && echo "/usr/bin/time -v" || echo "")

# --- GUARD 1: no concurrent memory-heavy job (two at once OOM the box). ---
# Match on the PROCESS, not on the command line. `pgrep -f python.*train_dictionary` also matches
# any SHELL whose command line merely mentions the script -- including the one launching this --
# so the naive version aborted every build started from a shell that named the file. Same trap the
# README records for `pkill -f`, one level deeper: the bracket trick stops a pattern matching
# ITSELF, but not a different process that happens to quote it. Checking /proc/<pid>/comm asks
# what the process actually IS.
heavy_running() {
  local pid comm
  for pid in $(pgrep -f "gather_corpus_big.py|train_dictionary.py|benchmark_rigorous.py" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    comm=$(cat "/proc/$pid/comm" 2>/dev/null) || continue
    case "$comm" in python*) echo "$pid"; return 0 ;; esac
  done
  return 1
}
if BUSY=$(heavy_running); then
  echo "ABORT: memory-heavy job already running (pid $BUSY: $(tr '\0' ' ' < /proc/$BUSY/cmdline 2>/dev/null | cut -c1-90))"
  echo "       Never run two — they OOM the box (owner rule; 30G cap of a 45G machine)."
  exit 1
fi
# --- GUARD 2 ---
# CORRECTED 2026-07-20: this used to hardcode `logs/gather_v7.log` regardless of $TAG -- a
# leftover from the pre-run_build.sh era. logs/ doesn't exist at all right now (found during the
# publication audit, see HANDOVER.md `-6`) and no current launch path (launch_gather.sh) writes
# that file anyway, so this guard always failed for any build. `_shard_domains.json` is written by
# gather_corpus_big.py right before it prints its own "DONE" (line ~332/361) and reflects the
# CURRENT corpus regardless of tag, which is what this guard actually needs to check.
[ -s data_raw/_shard_domains.json ] || { echo "ABORT: data_raw/_shard_domains.json missing/empty -- gather not done (or data_raw was wiped)."; exit 1; }

# --- GUARD 3: the eval must be the one the stored baselines were scored on. ---
# Hash CONTENT ONLY: `md5sum` prints "<hash>  <path>", so hashing its raw output compares
# directory names too and always reports a false difference. That false alarm aborted the first
# v7 launch — the guard was right to stop, the implementation was wrong.
evfp() {
  find "$1" -name '*.txt' | sed "s|^$1/||" | sort | while read -r f; do
    md5sum "$1/$f" | cut -d' ' -f1
  done | md5sum | cut -d' ' -f1
}
EV_NEW=$(evfp data_eval); EV_OLD=$(evfp "$BASE_EVAL")
echo "eval fingerprint: now=$EV_NEW baseline=$EV_OLD"
if [ "$EV_NEW" != "$EV_OLD" ]; then
  echo "ABORT: the eval moved. Every stored quality_*.json baseline is measured on a DIFFERENT"
  echo "       ruler, so any delta would be meaningless. Re-benchmark the baselines first."
  exit 1
fi

# --- GUARD 4+5: selection and predicted memory, at the budget we will ACTUALLY train on. ---
HYDRA_TRAIN_GB="$TRAIN_GB" HYDRA_MEM_CAP="$MEM_CAP" $PY - <<'EOF' || { echo "PREFLIGHT FAILED; abort"; exit 1; }
import glob, os, sys
from corpus_sample import select_shards, estimate_trainer_peak_gb
from corpus_langs import WIKI_LANGS, DOMAIN_BUDGET_MB
gb = float(os.environ["HYDRA_TRAIN_GB"]); cap = float(os.environ["HYDRA_MEM_CAP"])
sel, tot, bd = select_shards(sorted(glob.glob("data_raw/*.txt")), gb, detail=True)
dom = {}
for (d, s), b in bd.items():
    dom[d] = dom.get(d, 0) + b
print("selection @ %.2fGB: %d shards / %.2fGB" % (gb, len(sel), tot/1e9))
for k, v in sorted(dom.items(), key=lambda kv: -kv[1]):
    print("   %-16s %5.2fGB (%4.1f%%)" % (k, v/1e9, 100*v/tot))
ml = {s: b for (d, s), b in bd.items() if d == "multiling"}
if ml:
    print("   multiling: " + ", ".join("%s=%.0fMB" % (s, b/1e6)
                                       for s, b in sorted(ml.items(), key=lambda kv: -kv[1])))
# CHANGED 2026-07-20: domain-set check used to hardcode `!= 8`, a relic of the
# always-multilingual mix. Multiling is now opt-in (HYDRA_MULTILING), so the expected set is
# derived from corpus_langs.DOMAIN_BUDGET_MB (the single source of truth for the default mix)
# plus "multiling" only when it actually shows up in the gathered corpus -- never a bare count.
expected = set(DOMAIN_BUDGET_MB) | ({"multiling"} if "multiling" in dom else set())
if set(dom) != expected:
    sys.exit("ABORT: expected domains %s, got %s" % (sorted(expected), sorted(dom)))
if "multiling" in dom:
    zero = [l for l in WIKI_LANGS if ml.get(l, 0) <= 0]
    if zero:
        sys.exit("ABORT: %s got ZERO bytes -- BUG B has regressed" % zero)
est, sym, off = estimate_trainer_peak_gb(sel)
print("   predicted trainer peak ~%.1fG (symbol %.1fG) vs %.0fG cap" % (est, sym, cap))
print("   drivers: " + ", ".join("%s=%.2f" % (n, g) for n, g in off[:4]))
if est > cap:
    sys.exit("ABORT: predicted peak %.1fG > %.0fG cap. Lower --train-gb to ~%.2f. "
             "(train_dictionary.py will explain why in full.)" % (est, cap, gb * cap / est))
EOF
[ "$DRY" = "1" ] && { echo "=== dry run: all guards passed, train skipped ==="; exit 0; }

echo "=== STAGE train $NAME $(date -Is) ==="
T0=$(date -Is)
$CAP $TIME $PY train_dictionary.py --vocab "$VOCAB" --max-gb "$TRAIN_GB" \
  --mem-cap-gb "$MEM_CAP" --out "$OUT" > "logs/train_${NAME}.log" 2>&1
rc=$?
tail -4 "logs/train_${NAME}.log"
# The scope's own accounting is the AUTHORITY on peak memory: /usr/bin/time reports nothing when
# the kernel kills the job, and a sampled RSS misses the late spike -- v8@4GB sat at 3.6G six
# minutes in and peaked 29.3G at eight.
journalctl --user --since "$T0" --no-pager 2>/dev/null \
  | grep -iE "memory peak|oom" | tail -2 | sed 's/^/   scope: /'
if [ $rc -ne 0 ] || [ ! -s "$OUT" ]; then
  echo "TRAIN FAILED rc=$rc at train_gb=$TRAIN_GB (nothing kept; no partial build to mislead)"
  echo "  rc 137/143 + an oom-kill line above => over the ${MEM_CAP}G cap. Record the measured"
  echo "  peak and RECALIBRATE corpus_sample.estimate_trainer_peak_gb -- a preflight that missed"
  echo "  a real OOM is a bug in the preflight, not an excuse to widen its margin."
  exit 1
fi

echo "=== STAGE bench MULTILINGUAL eval $(date -Is) ==="
$PY benchmark_rigorous.py "$OUT" --json "dictionary_out/quality_${NAME}.json" \
  > "logs/bench_${NAME}.log" 2>&1 || echo "BENCH FAILED"

echo "=== STAGE bench v3 ENGLISH eval (the cost) $(date -Is) ==="
# Points the benchmark at the other eval TREE (HYDRA_EVAL_DIR) instead of swapping trees under a
# fixed path. The old form was `mv data_eval _eval_tmp && cp -r "$EN_EVAL" data_eval` ... `rm -rf
# data_eval && mv _eval_tmp data_eval`, which had two failure modes worth naming: a crash between
# the mv and the restore left the REAL eval parked in _eval_tmp with v3's English eval mounted as
# `data_eval` (the next run's guard 3 would abort, correctly but cryptically); and if the mv ever
# failed, the unconditional `rm -rf data_eval` deleted the live eval. Nothing moves now, so there
# is nothing to restore and no window in which the wrong ruler is mounted.
if [ ! -d "$EN_EVAL" ]; then
  echo "SKIP v3eval: $EN_EVAL does not exist (see HANDOVER.md \`-6\` -- this ruler's" \
       "backup corpus was lost to disk cleanup, not this build). No" \
       "quality_${NAME}_on_v3eval.json will be written; multiling + web-eval stages are" \
       "unaffected and still run below."
else
  HYDRA_EVAL_DIR="$EN_EVAL" $PY benchmark_rigorous.py "$OUT" \
    --json "dictionary_out/quality_${NAME}_on_v3eval.json" \
    > "logs/bench_${NAME}_on_v3eval.log" 2>&1 || echo "BENCH on-v3eval FAILED"
fi

# WEB-REGISTER multilingual eval (2026-07-17). v9 put 50% web text in the multilingual TRAIN
# corpus and was scored only against a 100% Wikipedia eval -- an instrument that can only reward
# matching Wikipedia, so it could not answer the question v9 asked. This scores the same build on
# a held-out web ruler (FineWeb-2's upstream `test` split; the gather reads only `train`).
# Skipped, not failed, when the tree is absent: it is built by build_web_eval.py, not the gather.
if [ -d "$WEB_EVAL" ]; then
  echo "=== STAGE bench WEB-REGISTER multiling eval $(date -Is) ==="
  HYDRA_EVAL_DIR="$WEB_EVAL" $PY benchmark_rigorous.py "$OUT" \
    --json "dictionary_out/quality_${NAME}_on_webeval.json" \
    > "logs/bench_${NAME}_on_webeval.log" 2>&1 || echo "BENCH on-webeval FAILED"
else
  echo "=== SKIP web-register eval: $WEB_EVAL absent (build_web_eval.py) ==="
fi

echo "=== STAGE validate $(date -Is) ==="
$PY validate_dictionary.py "$OUT" > "logs/validate_${NAME}.log" 2>&1
echo "validate $NAME rc=$? -> $(grep -c '^\[PASS\]' logs/validate_${NAME}.log) PASS, $(grep -c '^\[FAIL\]' logs/validate_${NAME}.log) FAIL"

# --- GUARD 6: a build identical to an earlier one means the corpus never reached the trainer.
# This is not paranoia: dictionary_v5_120k came out byte-identical to v4_120k and the report
# printed "flat" on every metric for three builds before anyone noticed.
# CHANGED 2026-07-20: glob used to be hardcoded `dictionary_v*_120k.json`, which silently
# excluded every non-"v"-tagged / non-120k build (e.g. a vocab-sweep tag) from this check --
# exactly the class of build most likely to accidentally repeat a prior run's params.
for prev in dictionary_out/dictionary_*.json; do
  [ "$prev" = "$OUT" ] && continue
  if cmp -s "$OUT" "$prev"; then
    echo "!!! $NAME is BYTE-IDENTICAL to $(basename "$prev") -- the corpus did not reach the"
    echo "!!! trainer. Do NOT trust any number from this run."
  fi
done
echo "=== ALL DONE $(date -Is) ==="
# CHANGED 2026-07-20: used to hardcode "--vs v7_120k" -- a build scored under a different mix's
# eval (Guard 3 would have already aborted a mismatched one, but the hint itself was stale for
# any tag family that isn't the old multilingual v-series). Print the field/scorecard views
# instead, which don't assume a specific prior tag exists.
echo "Verdict: python report.py $NAME --field   (or --scorecard, or --vs <other-tag-from-this-mix>)"
