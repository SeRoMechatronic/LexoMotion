#!/usr/bin/env bash
# One round of the dual-reward loop, after the data collection of that round
# (runs/loop/rR/collect). Usage:
#
#   scripts/run_round.sh R CURRENT_MODEL_NAME CURRENT_CLASSIFIER [PREVIOUS_ADAPTER]
#
# Produces runs/loop/rR/cls (path 1) and runs/loop/rR/lora_{star,grpo} merged into
# models/merged_rR (path 2: STaR + GRPO), which is left served as "qwen-rR".
# FROM=<step> resumes from a step: adv | cf | cls | star | sft | grpo_sample | grpo_train.
# CLS_NOLLM=<path> sets the starting point of the classifier without LLM (ablation B).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh
R="$1"; MODEL="$2"; CLS="$3"; PREV="${4:-}"
D=runs/loop/r$R
FROM="${FROM:-adv}"
started=0
step() { [ "$1" = "$FROM" ] && started=1; [ "$started" = 1 ]; }

if step adv; then log "round $R: advantages"; $PY scripts/loop.py adv --round "$R" | tee "$D/adv.log"; fi
if step cf; then log "round $R: counterfactuals"; $PY scripts/loop.py cf --round "$R" | tee "$D/cf.log"; fi
if step cls; then
  log "round $R: path 1, classifier"
  $PY scripts/loop.py cls --round "$R" --init "$CLS" --out "$D/cls" 2>&1 | grep --line-buffered -v Warning | tail -5 | tee "$D/cls.log"
  log "round $R: path 1 (ablation), R_t > 0 rule"
  $PY scripts/loop.py cls --round "$R" --init "$CLS" --rule reward --out "$D/cls_rule_reward" 2>&1 | tail -2
  log "round $R: path 1 (ablation B), classifier without LLM"
  $PY scripts/loop.py cls --round "$R" --init "${CLS_NOLLM:-$CLS}" --nollm --out "$D/cls_nollm" 2>&1 | tail -2
fi
if step star; then log "round $R: path 2a, STaR data"; $PY scripts/loop.py star --round "$R" --model "$MODEL" --cls "$D/cls" | tee "$D/star.log"; fi
if step sft; then
  stop_llm
  log "round $R: path 2a, LoRA fine-tuning (STaR)"
  $PY scripts/llm_train.py --mode sft --data "$D/star.jsonl" ${PREV:+--init "$PREV"} --out "$D/lora_star" --epochs 2 --lr 1e-4 2>&1 \
    | grep --line-buffered -v Warning | tee "$D/sft.log" | tail -4
  $PY scripts/llm_train.py merge "$D/lora_star" "models/merged_r${R}_star" 2>&1 | tail -1
fi
if step grpo_sample; then
  stop_llm; start_llm "models/merged_r${R}_star" "qwen-r${R}-star" 0.60
  log "round $R: path 2b, GRPO groups"; $PY scripts/loop.py grpo --round "$R" --model "qwen-r${R}-star" --cls "$D/cls" | tee "$D/grpo.log"
fi
if step grpo_train; then
  stop_llm
  log "round $R: path 2b, LoRA fine-tuning (GRPO)"
  $PY scripts/llm_train.py --mode grpo --data "$D/grpo.jsonl" --init "$D/lora_star" --out "$D/lora_grpo" --epochs 1 --lr 2e-5 --accum 4 2>&1 \
    | grep --line-buffered -v Warning | tee "$D/grpo_train.log" | tail -4
  $PY scripts/llm_train.py merge "$D/lora_grpo" "models/merged_r${R}" 2>&1 | tail -1
  start_llm "models/merged_r${R}" "qwen-r${R}" 0.60
fi
log "round $R done: model qwen-r${R}, classifier $D/cls"
