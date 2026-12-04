#!/usr/bin/env bash
set -euo pipefail
STUDIO_HOME=${STUDIO_HOME:-/workspace/image-studio}
PIDFILE="$STUDIO_HOME/comfyui.pid"
[ -f "$PIDFILE" ] || { echo 'No managed process ID found.'; exit 0; }
pid=$(cat "$PIDFILE")
if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq "$STUDIO_HOME/venv/bin/python main.py"; then
 kill -TERM "$pid"; echo 'Stop requested for this installation.'
else echo 'Recorded process is absent or belongs to another program; left untouched.'; fi
