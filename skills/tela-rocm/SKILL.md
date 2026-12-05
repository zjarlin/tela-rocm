---
name: tela-rocm
description: Run MiniMax-H3 FL2VA text-to-video+speech on AMD ROCm / Hygon DCU with the tela-rocm port (ConvRot INT8 DiT, NVFP4-AWQ Qwen3-VL-32B text tower, ViT3D video VAE, BigVGAN audio VAE, 6-step res_multistep). Use when rendering H3 clips on a non-NVIDIA board, checking tela-rocm readiness, driving its HTTP job API, or debugging golden mismatches in the port.
---

# tela-rocm — MiniMax-H3 on ROCm

Plain-PyTorch port of the [sfumato-ai/tela](https://github.com/sfumato-ai/tela) model math so it runs
on AMD ROCm / Hygon DCU, where inline `mma.sync` PTX cannot be compiled at all.

## Quick start

```bash
pip install -e .
export TELA_MODELS=/mmh3/models            # must contain the 5 files listed in README
export HIP_VISIBLE_DEVICES=1               # on this board device 0 is nearly full

tela-rocm render --prompt "A steam locomotive pulls into a snowy alpine station at dawn, \
cinematic wide shot, slow push-in." --width 512 --height 768 --frames 124 --seed 7 -o out.mp4
```

Output: H.264 yuv420p CRF 16 mp4 (+ a 32 kHz stereo wav unless `--audio off`). Frames snap to the
model's `17k+5` grid; `--steps 6` with the shipped turbo LoRA is the intended path.

## HTTP

```bash
tela-rocm serve --port 8032
curl -s localhost:8032/v1/videos -H 'content-type: application/json' \
     -d '{"prompt":"...","frames":124,"seed":7}'      # -> {"id", "status"}
curl -s localhost:8032/v1/videos/i2v \
     -F image=@keyframe.png -F prompt='...' -F frames=141   # first-frame conditioning
curl -s localhost:8032/v1/videos/<id>                  # progress / files / error
curl -sO localhost:8032/v1/videos/<id>/video.mp4
curl -s -X DELETE localhost:8032/v1/videos/<id>        # drop server-side artefacts
curl -s -X POST localhost:8032/v1/unload               # free the GPU now (409 while busy)
```

The first request loads the DiT (~2 min cold); later jobs reuse it. One worker owns the GPU, so
requests queue. Artefacts are **not** auto-deleted — call DELETE (or run `examples/cleanup.sh`).
`/health` reports `loaded` and `idle_seconds`; the server self-unloads after `TELA_IDLE_SECONDS`
(default 900).

## Measured numbers (1× K100_AI, 42 GB free)

| workload | total | DiT | video VAE | audio VAE | peak VRAM |
|---|---:|---:|---:|---:|---:|
| 512×768 × 39 f, 6 steps | 44 s | 30 s | 9 s | 1.2 s | 21 GB |
| 512×768 × 124 f, 6 steps | **190 s** | 140 s | 29 s | 1.3 s | 27 GB |
| 512×768 × 141 f, i2v, HTTP | **375 s** | — | — | — | 27 GB |

The i2v number includes the 128 s cold DiT load and the keyframe encode (~2 s).

Text encode adds ~8 s per prompt (36–99 tokens). Cold model load ≈ 128 s (DiT) + 5 s (TE).

## Prompting

H3 is not chat-templated. For FL2VA a single dense paragraph works; `<d>…</d>` wraps spoken lines
and the ids are fixed by the released tokenizer. Keep prompts under ~200 tokens — cost grows
linearly in the text-encoder pass.

## Debugging golden mismatches

| symptom | likely cause |
|---|---|
| noise instead of a picture | sign of the velocity: sampler needs `x0 = x - sigma * model_output` |
| plausible but wrong colours/blocks | NVFP4 `hi_first` or blocked block-scale layout in the text encoder |
| all-black / washed frames | VAE latents not de-normalized, or ImageNet pixel stats swapped for latent stats |
| shape errors in the int8 GEMM | weight not transposed to `[K, N]`, or `M % 8 != 0` |
| OOM at >39 frames | video VAE attention must run bf16 (flash), not fp32 math |

Reference bars: DiT 0.09/0.13, video VAE 0.0078, text encoder 0.006–0.017, audio VAE 1.1e-5.

## Licence

Inherited **Sfumato Source-Available Community License 1.0** (see `LICENSE`), with the $1M
revenue/funding commercial threshold. `MODIFICATIONS.md` records every deviation from upstream.
