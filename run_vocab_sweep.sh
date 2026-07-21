#!/usr/bin/env bash
# Vocab-budget sweep for the new English/code/math default mix (2026-07-20).
# Runs sequentially (run_build.sh's own Guard 1 would refuse overlap anyway).
set -uo pipefail
cd "$(dirname "$0")"
TRAIN_GB=3.3
for VOCAB in 51200 61440 71680 81920 92160; do
  KB=$(( VOCAB / 1024 ))
  echo "=== SWEEP: vocab=$VOCAB (${KB}k) starting $(date -Is) ==="
  ./run_build.sh --tag sweep --train-gb "$TRAIN_GB" --vocab "$VOCAB"
  rc=$?
  echo "=== SWEEP: vocab=$VOCAB (${KB}k) done rc=$rc $(date -Is) ==="
  if [ $rc -ne 0 ]; then
    echo "=== SWEEP ABORTED: sweep_${KB}k failed, see logs/run_sweep_orchestrator.log ==="
    exit 1
  fi
done
echo "=== SWEEP COMPLETE: all 5 vocab points built $(date -Is) ==="
