#!/usr/bin/env bash
# Delete server-side artefacts older than N hours (the API also exposes DELETE /v1/videos).
set -euo pipefail
OUT="${TELA_OUT:-/mmh3/out/tela}"
find "$OUT" -mindepth 1 -maxdepth 1 -type d -mmin +"${MAX_AGE_MIN:-180}" -exec rm -rf {} +
