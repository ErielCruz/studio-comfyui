#!/usr/bin/env bash
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export STUDIO_HOME=${STUDIO_HOME:-/workspace/image-studio}
export HF_HOME="$STUDIO_HOME/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$STUDIO_HOME/cache/torch" MPLCONFIGDIR="$STUDIO_HOME/cache/matplotlib"
export PYTHONUNBUFFERED=1
PORT=${STUDIO_PORT:-8188}
mkdir -p "$STUDIO_HOME/logs"
if curl -fsS "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then
 if [ -f "$STUDIO_HOME/comfyui.pid" ]; then
  existing=$(cat "$STUDIO_HOME/comfyui.pid")
  if [ -r "/proc/$existing/cmdline" ] && tr '\0' ' ' < "/proc/$existing/cmdline" | grep -Fq "$STUDIO_HOME/venv/bin/python main.py"; then echo "This studio is already running on port $PORT."; exit 0; fi
 fi
 echo "Port $PORT belongs to another server. Use a different STUDIO_PORT or stop that server first." >&2; exit 1
fi
cd "$STUDIO_HOME/ComfyUI"
ARGS=(main.py --listen 127.0.0.1 --port "$PORT" --extra-model-paths-config "$STUDIO_HOME/model-paths.yaml" --reserve-vram 2 --cache-ram 2 4 --disable-pinned-memory --disable-async-offload)
if [ "${1:-}" = --foreground ]; then exec "$STUDIO_HOME/venv/bin/python" "${ARGS[@]}"; fi
nohup "$STUDIO_HOME/venv/bin/python" "${ARGS[@]}" > "$STUDIO_HOME/logs/comfyui.log" 2>&1 < /dev/null &
echo "$!" > "$STUDIO_HOME/comfyui.pid"
for attempt in $(seq 1 120); do
 if curl -fsS "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then echo "Ready: http://127.0.0.1:$PORT/"; exit 0; fi
 kill -0 "$(cat "$STUDIO_HOME/comfyui.pid")" 2>/dev/null || { tail -40 "$STUDIO_HOME/logs/comfyui.log"; exit 1; }
 sleep 2
done
echo "Still starting; inspect $STUDIO_HOME/logs/comfyui.log" >&2; exit 1
