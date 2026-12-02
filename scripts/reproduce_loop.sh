#!/usr/bin/env bash
# Full reproduction of the learning loop of the paper, from the base models to the
# final system and its evaluation, on one GPU with 24 GB (RTX 4090 in the paper).
#
#   scripts/reproduce_loop.sh
#
# 1. seed classifier (paraphrases written by the base LLM);
# 2. round 1: data collection with exploration + training of both paths;
# 3. round 2: the same, starting from round 1;
# 4. test evaluations (scripts/eval_suite.sh 2).
#
# The loop of the article ran with an earlier pedestrian model (see the README,
# "Notes on reproducibility"), so this script gives an equivalent loop, not an
# identical one. The released runs/loop/ holds the data that produced the models.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh

stop_llm; start_llm models/Qwen3.5-4B qwen35-4b 0.60
log "seed classifier"
$PY scripts/seed_classifier.py --out runs/cls_seed

log "round 1: data collection (base LLM + seed classifier)"
$PY scripts/run_eval.py --method lexomotion --cls runs/cls_seed --split train --n 40 --sample --eps 0.1 --temp 0.9 \
  --record --snap 0.12 --tag round1 --out runs/loop/r1/collect 2>&1 | grep --line-buffered -E "episodes in|SR "
scripts/run_round.sh 1 qwen35-4b runs/cls_seed

log "round 2: data collection (qwen-r1 + round-1 classifier)"
$PY scripts/run_eval.py --method lexomotion --cls runs/loop/r1/cls --model qwen-r1 --split train --n 40 --offset 40 \
  --workers 8 --conc 12 --sample --eps 0.1 --temp 0.9 --record --snap 0.12 --tag round2 \
  --out runs/loop/r2/collect 2>&1 | grep --line-buffered -E "episodes in|SR "
CLS_NOLLM=runs/loop/r1/cls_nollm scripts/run_round.sh 2 qwen-r1 runs/loop/r1/cls runs/loop/r1/lora_grpo

log "test evaluations"
scripts/eval_suite.sh 2
log "reproduction finished"
