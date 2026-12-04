#!/usr/bin/env bash
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export STUDIO_HOME=${STUDIO_HOME:-/workspace/image-studio}
DOWNLOAD=1; START=1; CLEAN=(); REPLACE=(); SELECT=(); BACKGROUND=0; PORTRAIT=0; LOOKS=0
for arg in "$@"; do
 case "$arg" in
  --no-download) DOWNLOAD=0;;
  --no-start) START=0;;
  --clean-workflows) CLEAN=(--clean-workflows);;
  --replace-workflows) REPLACE=(--replace-workflows);;
  --workflow=background) SELECT+=(--workflow background); BACKGROUND=1;;
  --workflow=portrait-fast) SELECT+=(--workflow portrait-fast); PORTRAIT=1;;
  --workflow=portrait-quality) SELECT+=(--workflow portrait-quality); PORTRAIT=1;;
  --workflow=photo-preset-looks) SELECT+=(--workflow photo-preset-looks); LOOKS=1;;
  *) echo "Unknown option: $arg" >&2; exit 2;;
 esac
done
if [ ${#SELECT[@]} -eq 0 ]; then BACKGROUND=1; PORTRAIT=1; LOOKS=1; fi
mkdir -p "$STUDIO_HOME/logs" "$STUDIO_HOME/cache/pip"
export PIP_CACHE_DIR="$STUDIO_HOME/cache/pip" HF_HOME="$STUDIO_HOME/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
if ! command -v python3.12 >/dev/null || ! command -v git >/dev/null || ! command -v curl >/dev/null || ! python3.12 -c 'import ensurepip' >/dev/null 2>&1 || [ ! -f /usr/lib/x86_64-linux-gnu/libEGL.so.1 ] || [ ! -f /usr/lib/x86_64-linux-gnu/libGL.so.1 ] || [ ! -f /usr/lib/x86_64-linux-gnu/libGLESv2.so.2 ] || [ ! -f /usr/lib/x86_64-linux-gnu/libglib-2.0.so.0 ]; then
 [ "$(id -u)" = 0 ] || { echo 'Install python3.12, python3.12-venv, git, curl, procps, libegl1, libgles2, libgl1 and libglib2.0-0 first.' >&2; exit 1; }
 export DEBIAN_FRONTEND=noninteractive
 apt-get update -qq
 apt-get install -y python3.12 python3.12-venv git curl procps libegl1 libgles2 libgl1 libglib2.0-0
fi
python3.12 "$REPO_DIR/scripts/checkout.py" --home "$STUDIO_HOME"
if [ ! -x "$STUDIO_HOME/venv/bin/python" ]; then python3.12 -m venv "$STUDIO_HOME/venv"; fi
PY="$STUDIO_HOME/venv/bin/python"
CONSTRAINTS="$REPO_DIR/config/environment.freeze.txt"
if ! "$PY" -c 'import importlib.metadata as m;assert m.version("torch")=="2.14.1+cu130";assert m.version("torchvision")=="0.29.1+cu130";assert m.version("torchaudio")=="2.11.0+cu130"' 2>/dev/null; then
 "$PY" -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
fi
REQS=(-r "$STUDIO_HOME/ComfyUI/requirements.txt" -r "$REPO_DIR/custom_nodes/studio_preserve4k/requirements.txt")
if [ "$BACKGROUND" = 1 ]; then REQS+=(-r "$REPO_DIR/custom_nodes/studio_white/requirements.txt"); fi
if [ "$PORTRAIT" = 1 ] || [ "$LOOKS" = 1 ]; then REQS+=(-r "$REPO_DIR/custom_nodes/studio_portrait/requirements.txt"); fi
"$PY" -m pip install "${REQS[@]}" huggingface_hub==2.4.0 -c "$CONSTRAINTS"
"$PY" -m pip check
"$PY" "$REPO_DIR/scripts/configure.py" --home "$STUDIO_HOME" "${CLEAN[@]}" "${REPLACE[@]}" "${SELECT[@]}"
"$PY" "$REPO_DIR/scripts/validate_repo.py"
"$PY" "$REPO_DIR/tests/test_preserve.py"
if [ "$PORTRAIT" = 1 ]; then "$PY" "$REPO_DIR/tests/test_portrait.py"; fi
if [ "$BACKGROUND" = 1 ]; then "$PY" "$REPO_DIR/tests/test_white_cleanup.py"; "$PY" "$REPO_DIR/tests/test_coverage.py"; fi
"$PY" -c 'import torch;assert torch.cuda.is_available(),"CUDA unavailable: check the driver and GPU container";print(torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory//2**20,"MiB");print("GPU test:",(torch.ones(1,device="cuda")*2).item())'
printf 'export STUDIO_HOME=%q\nexport REPO_DIR=%q\n' "$STUDIO_HOME" "$REPO_DIR" > "$STUDIO_HOME/runtime.env"
if [ "$DOWNLOAD" = 1 ]; then "$PY" "$REPO_DIR/scripts/download_models.py" --home "$STUDIO_HOME" "${SELECT[@]}" --verify; fi
if [ "$START" = 1 ]; then bash "$REPO_DIR/scripts/start.sh"; fi
if [ "$START" = 1 ]; then echo 'Installed: open http://127.0.0.1:8188/ through your SSH tunnel. Choose an installed workflow.'; else echo 'Installed without starting ComfyUI.'; fi
