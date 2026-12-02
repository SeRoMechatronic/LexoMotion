#!/usr/bin/env bash
# The baselines of the paper on the test split (no GPU needed; PPO needs
# runs/ppo/final.zip, from the release or from scripts/train_ppo.py).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh
N="${N:-100}"
run() {  # name, remaining arguments of run_eval.py
  local name="$1"; shift
  if [ -f "results/eval/$name/metrics.jsonl" ] && [ -z "${FORCE:-}" ]; then log "$name already done"; return; fi
  log "evaluating $name"
  $PY scripts/run_eval.py --split test --n "$N" --traj --tag "$name" --out "results/eval/$name" "$@"
}
run nav2_nosafety --method nav2 --no-safety
run nav2_safety --method nav2
run ppo --method ppo --no-safety
run ppo_safety --method ppo
run route_only --method route
