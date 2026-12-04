#!/usr/bin/env bash
set -euo pipefail

# The CPU Face Landmarker still links these libraries in MediaPipe's Linux wheel.
missing=()
for entry in libEGL.so.1:libegl1 libGLESv2.so.2:libgles2; do
    if ! ldconfig -p | awk -v name="${entry%:*}" '$1 == name { found = 1 } END { exit !found }'; then
        missing+=("${entry#*:}")
    fi
done
if (( ${#missing[@]} )); then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "${missing[@]}"
fi
