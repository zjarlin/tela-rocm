#!/usr/bin/env bash
# One text-to-video render with the shipped FL2VA turbo LoRA.
set -euo pipefail
export TELA_MODELS="${TELA_MODELS:-/mmh3/models}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-1}"

tela-rocm render \
  --prompt "A steam locomotive pulls into a snowy alpine station at dawn, thick white steam \
billowing across the platform, warm amber station lamps, cinematic wide shot, slow push-in." \
  --width 512 --height 768 --frames 124 --seed 7 --steps 6 \
  -o out/locomotive.mp4
