#!/usr/bin/env bash
# Job-based HTTP front end; POST /v1/videos, poll /v1/videos/{id}, then GET the mp4.
set -euo pipefail
export TELA_MODELS="${TELA_MODELS:-/mmh3/models}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"
export TELA_OUT="${TELA_OUT:-/mmh3/out/tela}"

exec tela-rocm serve --host 0.0.0.0 --port "${PORT:-8032}"
