#!/usr/bin/env bash
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export STUDIO_HOME=${STUDIO_HOME:-/workspace/image-studio}
DEST=${1:?Usage: backup.sh /workspace/image-studio-backup.tar [--models] [--runtime] [--photos]}
shift
"$STUDIO_HOME/venv/bin/python" "$REPO_DIR/scripts/snapshot.py" "$DEST" "$@"
