#!/usr/bin/env bash
# Stop the vLLM server started by scripts/serve_llm.sh (by its PID file).
cd "$(dirname "$0")/.."
PIDF=runs/vllm.pid
[ -f "$PIDF" ] || exit 0
PID="$(cat "$PIDF")"
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 2; done
  sleep 5                                   # let the GPU memory be released
fi
rm -f "$PIDF"
