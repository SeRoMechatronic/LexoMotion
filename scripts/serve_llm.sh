#!/usr/bin/env bash
# Serve the reasoner with vLLM on http://127.0.0.1:8011/v1 (OpenAI-compatible API).
#
#   scripts/serve_llm.sh                                              # base model, served as "qwen35-4b"
#   LEXOMOTION_MODEL_PATH=models/merged_r2 LEXOMOTION_MODEL_NAME=qwen-r2 scripts/serve_llm.sh
#   scripts/serve_llm.sh --lora qwen-r2=runs/loop/r2/lora_grpo        # base model + LoRA adapter
#
# Environment: LEXOMOTION_MODEL_PATH, LEXOMOTION_MODEL_NAME, GPU_UTIL (fraction of
# GPU memory, default 0.55), LEXOMOTION_MAX_SEQS (default 128).
# Stop it with scripts/stop_llm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
LORAS=()
while [ $# -gt 0 ]; do case "$1" in --lora) LORAS+=("$2"); shift 2;; *) echo "unknown argument $1" >&2; exit 2;; esac; done
EXTRA=()
if [ ${#LORAS[@]} -gt 0 ]; then EXTRA=(--enable-lora --max-lora-rank 32 --max-loras 4 --lora-modules "${LORAS[@]}"); fi

# The PyTorch sampler was used for the paper (flashinfer's sampler needs a JIT build).
export VLLM_USE_FLASHINFER_SAMPLER=0
# If the CUDA 13 toolkit from pip is installed in the environment, use its nvcc for
# vLLM's JIT kernels (an older system CUDA may fail to compile them).
CU="$(${PYTHON:-python} -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13"))' 2>/dev/null || true)"
if [ -n "$CU" ] && [ -x "$CU/bin/nvcc" ]; then export CUDA_HOME="$CU" PATH="$CU/bin:$PATH"; fi

echo $$ > runs/vllm.pid
exec vllm serve "${LEXOMOTION_MODEL_PATH:-models/Qwen3.5-4B}" \
  --served-model-name "${LEXOMOTION_MODEL_NAME:-qwen35-4b}" --host 127.0.0.1 --port 8011 \
  --gpu-memory-utilization "${GPU_UTIL:-0.55}" --max-model-len 4096 \
  --max-num-seqs "${LEXOMOTION_MAX_SEQS:-128}" --enable-prefix-caching --seed 0 \
  --limit-mm-per-prompt '{"image":0,"video":0}' "${EXTRA[@]}"
