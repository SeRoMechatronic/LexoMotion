#!/usr/bin/env bash
# The test evaluations of the paper (test split: maps never seen in training),
# switching the served model as needed. Usage:
#
#   scripts/eval_suite.sh FINAL_ROUND     # e.g. 2: qwen-r2 + runs/loop/r2/cls is the final system
#
# Writes results/eval/<name>/ for every LexoMotion configuration; a configuration
# that already has metrics.jsonl is skipped. The baselines run with
# scripts/eval_baselines.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh
R="$1"
export LEXOMOTION_AUX_DEVICE=cpu     # BERT and MiniLM on the CPU: more KV cache for vLLM
L=runs/loop

ev() {  # name, episodes per scenario, remaining arguments of run_eval.py
  local name="$1" n="$2"; shift 2
  if [ -f "results/eval/$name/metrics.jsonl" ]; then log "$name already done"; return; fi
  log "evaluating $name"
  $PY scripts/run_eval.py --split test --n "$n" --workers 8 --conc 16 --record --traj --tag "$name" --out "results/eval/$name" "$@" 2>&1 \
    | grep --line-buffered -E "episodes in|SR " | tee "logs/eval_$name.log"
}

# 1) final system and ablations A and B with the final model
stop_llm; start_llm "models/merged_r$R" "qwen-r$R"
ev lexomotion_final 100 --method lexomotion --variant full --model "qwen-r$R" --cls "$L/r$R/cls"
ev lexomotion_norag 100 --method lexomotion --variant norag --model "qwen-r$R" --cls "$L/r$R/cls"
ev lexomotion_nollm 100 --method lexomotion --variant nollm --cls "$L/r$R/cls_nollm"
# 2) intermediate stages of the loop
for r in $(seq 1 $((R - 1))); do
  stop_llm; start_llm "models/merged_r$r" "qwen-r$r"
  ev "stage_r${r}_full" 50 --method lexomotion --variant full --model "qwen-r$r" --cls "$L/r$r/cls"
done
# 3) base model: zero-shot (D), path 1 only, the R_t > 0 rule, and the direct VLA controller (B3 = C)
stop_llm; start_llm "models/Qwen3.5-4B" "qwen35-4b"
ev lexomotion_zeroshot 100 --method lexomotion --variant full --model qwen35-4b --cls runs/cls_seed
ev stage_clsonly 50 --method lexomotion --variant full --model qwen35-4b --cls "$L/r$R/cls"
ev stage_rule_reward 50 --method lexomotion --variant full --model qwen35-4b --cls "$L/r1/cls_rule_reward"
ev stage_rule_adv 50 --method lexomotion --variant full --model qwen35-4b --cls "$L/r1/cls"
ev lexomotion_vla 100 --method lexomotion --variant vla --model qwen35-4b
stop_llm
log "evaluation suite finished"
