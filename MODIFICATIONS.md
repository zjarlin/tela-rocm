# Modifications relative to `sfumato-ai/tela`

Upstream: `sfumato-ai/tela` v0.4.10 (C++20 + CUDA engine, commit `a6e34eb`).
This repository is a **re-implementation of the same model math in PyTorch for ROCm**, not a fork
of the native tree. Per §4 of the licence, this file records what was changed.

## What was reused (unchanged semantics)

* **Checkpoint formats.** ConvRot INT8 (`comfy_quant`: `int8_tensorwise`, `convrot`,
  `convrot_groupsize=256`), NVFP4-AWQ for the text encoder (`hi_first=True` nibble order and the
  cuBLAS *blocked* scale layout), and the LoRA layout (rank-128, `qkv` as block-diagonal
  `lora_B` + concatenated `lora_A`, alpha 384 for qkv / 128 elsewhere).
* **Model topology.** DiT hidden 5376 / 56 heads / 128 head-dim / ffn 14336 / 50 blocks + 2 refiner
  blocks; Qwen3-VL-32B truncated to 50 layers, hidden 5120, 64 q-heads / 8 kv-heads, MRoPE
  (24, 20, 20), θ 5e6, no final norm; ViT3D video decoder (2048-dim, 36 blocks, patch 16×2×2,
  temporal chunking 17/3) and BigVGAN audio decoder (32 kHz stereo).
* **Sampling.** `ModelSamplingDiscreteFlow` with `shift=12`, `audio_shift=3` (audio scale 4.0),
  `simple` sigma grid, `res_multistep` with `eta=0`, negative-velocity convention
  (`model_output = -raw_head`, `x0 = x - sigma·model_output`).
* **Prompt format.** Raw text, no chat template; `<d>…</d>` speech markers keep their released ids.

## What was rewritten

| area | upstream | here |
|---|---|---|
| language | C++20, CUDA/PTX kernels | Python, stock `torch` ops |
| INT8 GEMM | custom `mma`/`cublasLt` W8A8 kernels | `torch._int_mm` on `[K, N]` codes, per-row activation quantization, `M` padded to 8 |
| activation rotation | fused ConvRot (256-wide Hadamard) kernel | `x @ H` in fp32 per 256-wide group, plus a fp32 fallback for `M < 16` |
| attention | FlashAttention-2 / SageAttention / Spark | `F.scaled_dot_product_attention` (flash adapter in bf16) |
| NVFP4 | fused W4A16/W4A8 kernels | dequantize one projection at a time; codes stay on CPU |
| video VAE decode | fused conv/attention kernels, spatial tiling | plain `conv3d`/`SDPA`, temporal chunking identical, spatial tiling ported after the grid artefact was found (see below) |
| first-frame conditioning | reference image path is not part of the text-only engine | `VaeEncoder` re-implemented (causal 3D conv, `quant_conv`, single-frame temporal-tap truncation) so `POST /v1/videos/i2v` can encode a still keyframe; measured rel 0.0010 on a 17-frame clip, 0.116 on a single frame (fp16 accumulation) |
| audio VAE | CUDA BigVGAN | plain `conv1d`/`conv_transpose1d` |
| scheduler | CLI flags + presets | `render` / `serve` subcommands, one JSON body per request |
| job API | upstream ships a CLI (`render`), no server | `serve` adds a small FastAPI job API: `POST /v1/videos` / `/v1/videos/i2v`, `GET/DELETE /v1/videos/{id}`, `POST /v1/unload` |
| job identity | n/a | ids are content hashes, so both POSTs are idempotent (`cached`/`attached`); an id that ended in `error` is re-queued (`retried`) instead of attached to, because the id is a pure function of the request and attaching would pin every retry to the old failure until the process restarts; `meta.json` is the completion marker and a restart rebuilds finished jobs from disk; `render_tag`/`TELA_RECIPE` feed the hash |
| unload / failure | n/a | `unload()` flushes the allocator even when no renderer is loaded; a failed job drops the renderer and flushes, so one OOM no longer poisons the board |
| health | n/a | `GET /health` reports `busy` (`queued>0 or running>0`) and `running` beside the existing counters, so an outer supervisor can stop the container only when there is genuinely no work instead of inferring idleness from request recency |
| extras | Spark, TeaCache, pi-H3 DWD, 16 MP image path, multi-window long video, runtime LoRA, W4A8/NVFP4 DiT | **not ported** |

## Known deviations

* **Video VAE attention runs in bf16.** The fp32 math-attention backend materializes a
  `S×S` score matrix and OOMs at 512×768×39; the bf16 SDPA path uses the flash adapter. Effect on
  the 17-frame golden: rel 0.0071 → 0.0078.
* **Text encoder rel 0.006–0.017** instead of bit-exact: the NVFP4 dequant runs in fp32 and the LM
  GEMMs run in bf16, while the reference capture is fp32/bf16 mixed.
* **No context-window splitting**, so one request is capped by VRAM (~124 frames at 512×768 on a
  64 GB board; longer clips need the windowed path that is not ported).
* **Single-frame keyframe encoding is approximate** (rel 0.116 vs the reference, fp16 accumulation in
  the encoder's first convolution). Multi-frame clips encode at rel 0.0010; the drift shows up as a
  slightly softer first frame, not as a structural error.
* **The text-only CLI path never loads the encoder.** `VaeWeights` keeps `encoder.*` / `quant_conv.*`
  tensors only when the file is opened by `VaeEncoder`; a plain `render` stays at decoder size.
* **Spatial tiling is mandatory, not an optimisation.** Decoding the full 512×768 frame in one
  pass leaves a 16 px checkerboard/grid pattern in the output — exactly one VAE patch. Measured on
  the same latents: full-frame grid energy 2.25/3.01 vs 1.21/1.17 with 256 px windows, and 0.55
  vs 0.25 luminance std across a flat wall. Upstream hides this by decoding 256 px windows
  (16×16 latent) with 64 px cross-faded overlaps; `VaeDecoder.decode_latent_tiled` reproduces that
  and matches ComfyUI's production decode at **PSNR 61.19 dB** (mean |Δ| 0.0006). Lesson: a
  golden-tensor check on a single 5-token clip also has the grid, so it cannot catch this; only
  the tiled path differs.
* **`unload()` always flushes the allocator cache, and never reads a deleted local.** A job that
  raises while the DiT is still loading (OOM, malformed request) never reaches the
  `del renderer` branch, so the half-loaded blocks stayed in the caching allocator and every
  subsequent render failed with `HIP out of memory` until the service was restarted. The idle
  janitor and `POST /v1/unload` now call `torch.cuda.empty_cache()` even when `renderer is None`.
  A first attempt at that fix captured `r`, `del`-ed it, then tested `r is None`, which raised
  `UnboundLocalError` (HTTP 500) on exactly the path it was meant to repair; the flag is now
  captured before the delete (`tests/test_server_unload.py` pins both branches).
* **A failed job drops the renderer and flushes the allocator.** Recording `job.status = error`
  and moving on is not enough on this board. Measured clean-board peaks at 512×768 with the
  6-step turbo LoRA and ≤40 tokens of prompt: 124 f → 27.0 GiB allocated / 32.2 reserved;
  260 f → 34.2 / 41.2; 311 f → 36.8 / 42.1 against ~41 GiB free on device 0. A transient failure
  (or a second consumer on the board) therefore leaves the *next* job to OOM at whatever
  allocation it reaches first, and that cascades: the run that produced this entry stranded
  10.29 GiB in `kfd`, and `POST /v1/unload` reported `unloaded: true` while the process still
  held it — `empty_cache()` does not give that allocation back on ROCm 6.3/gfx928. The worker's
  exception path now calls `unload()`, so the next request reloads the DiT (~2 min) instead of
  inheriting the poisoned allocator; when a job dies hard, a `systemctl restart tela-rocm` is
  still the only way to recover the 10.29 GiB (see the troubleshooting note in the README).
* **The int8 output rescale reuses one fp32 buffer.** `acc.float() * scale * w_scale` materialised a
  fresh `[M, N]` fp32 temporary per multiply, i.e. three live copies at peak. At 311 frames
  (M ≈ 23k, N = 10752) that was ~3 GB and was what pushed a 512×768 long shot into
  `HIP out of memory` with only 2.91 GiB free. The in-place form
  (`y = acc.float(); y *= scale; y *= w_scale`) was verified bit-identical on the DCU for both
  fp32 and the final bf16 cast. Numerics are unchanged; only the peak allocation is.
* **`post_quant_conv` / `quant_conv` run as matmul, not `conv3d`.** Both are 1×1×1 convolutions, i.e. a
  per-voxel channel mix. On this ROCm build `F.conv3d` with a 1×1×1 kernel silently falls back to a CPU
  slow path (measurable stall per decode); the matmul form is numerically identical and stays on the DCU.

## Files

```text
tela_rocm/convrot.py        256-wide Hadamard and rotation helpers
tela_rocm/weights.py        checkpoint readers (DiT int8, TE int8+NVFP4, VAEs), int8 GEMM, LoRA fold
tela_rocm/dit.py            packed layout, 50-block forward, final layer, audio carry
tela_rocm/text_encoder.py   Qwen3-VL-32B text path
tela_rocm/vae.py            ViT3D video decoder + temporal chunking
tela_rocm/audio_vae.py      BigVGAN audio decoder
tela_rocm/sampler.py        simple sigma grid + res_multistep
tela_rocm/render.py         end-to-end pipeline and mp4/wav writers
tela_rocm/server.py         job-based FastAPI front end
tela_rocm/cli.py            `tela-rocm render|serve`
```
