# Shared helpers of the shell pipelines (sourced, not executed).
# PYTHON selects the interpreter (default: the active environment's python).
PY="${PYTHON:-python} -u"
mkdir -p logs runs

log() { echo "[$(date +%T)] $*"; }

stop_llm() { scripts/stop_llm.sh; }

# start_llm MODEL_PATH SERVED_NAME [GPU_MEMORY_FRACTION]
start_llm() {
  LEXOMOTION_MODEL_PATH="$1" LEXOMOTION_MODEL_NAME="$2" GPU_UTIL="${3:-0.85}" \
    nohup scripts/serve_llm.sh > logs/vllm.log 2>&1 &
  for _ in $(seq 120); do
    curl -s localhost:8011/v1/models | grep -q "\"$2\"" && { log "LLM $2 ready"; return 0; }
    sleep 5
  done
  log "the LLM did not start (see logs/vllm.log)"; return 1
}
