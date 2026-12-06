# Benchmarks — 1× Hygon K100_AI (gfx928, 64 GB, 42 GB free)

All numbers are wall-clock, single process, `HIP_VISIBLE_DEVICES=1`, PyTorch 2.9 / ROCm 6.3.
"DiT step" is one 50-block forward at 512×768×124 (packed sequence 14718 rows).

## End to end

| workload | steps | DiT | text encode | video VAE | audio VAE | total |
|---|---:|---:|---:|---:|---:|---:|
| 512×768, 39 frames | 6 | 30 s | 9 s | 13 s (tiled) | 1.2 s | **48 s** |
| 512×768, 124 frames | 6 | 140 s | 9 s | 29.3 s | 1.3 s | **190.7 s** |
| 512×768, 141 frames, **i2v** via the HTTP job API | 6 | — | — | — | — | **374.9 s** (incl. 128 s cold DiT load) |
| 512×768, 124 frames, **i2v** through the novel-video gateway after `POST /v1/unload` | 6 | — | — | — | — | **359.1 s** (full reload; 0 repeated frame hashes, mean frame delta 3.31) |

Peak allocated VRAM at 124 frames: 27.1 GB.

The i2v row is the same pipeline plus `VaeEncoder.encode_clip` on the keyframe (≈2 s) and the
extra keyframe tokens in the packed sequence. Numbers come from `POST /v1/videos/i2v` over the
gateway tunnel, not from a bare `render` call, so they include HTTP overhead and PNG decode. Load: DiT weights 17.94 GiB int8, 128 s cold
(safetensors → transpose → LoRA fold).
TE: 5 s to first layer, ~8 s/prompt for 36–99 tokens.

## Raw kernels

| op | shape | throughput |
|---|---|---|
| `torch._int_mm` bf16→int8 | M=16176, K=5376, N=21504 | 120–168 TOPS |
| weight pre-transpose to `[K,N]` | any DiT linear | 3.6 ms per matrix, once |
| SDPA S=7042 / 10752 / 24700 | bf16, 56×128 | 13 / 32 / 166 ms |
| bf16 GEMM (reference) | — | 60–90 TFLOPS |

## What was tried and does not work

* `dcc` cannot compile *any* inline `mma.sync` PTX on this board: arch 900–936 all segfault,
  `m16n8k8/k32/k64` and `e4m3` variants included. 105/123 native C++ targets build, all 18
  failures are MMA.
* `hipcc` rejects `-mwavefrontsize32`.
* comfy_kitchen's Triton backend crashes on ROCm (`libdevice has no attribute rint`);
  `ck.registry.set_priority(["cuda","eager"])` works, but `ck.int8_linear(convrot=True)` only
  reaches 54 TOPS vs 120–168 for `_int_mm`.
* comfy_kitchen's HIP backend does not load here: `libamdhip64.so.7` missing.

## Video VAE decode parity

| comparison | result |
|---|---|
| tela `decode_latent_tiled` vs ComfyUI `MiniMaxH3VideoVAE.decode`, same 39-frame latents | **PSNR 61.19 dB**, mean abs diff 0.00057, max 0.065 |
| same, real 124-frame episode latents | **PSNR 60.39 dB**, mean abs diff 0.00060, max 0.065 |
| full-frame decode (no spatial tiling) vs tiled, 39 frames | 16 px grid energy 2.25/3.01 → 1.21/1.17 |
| decode wall clock, 39 frames 512×768 | 13.0 s tiled (vs 9 s untiled) |
| decode wall clock, 124 frames 512×768 | **32.8 s** tiled (ComfyUI same latents: 75.8 s) |
| 124-frame residual grid metric (16 px phase, smooth-trend removed) | tela 2.53/7.42 vs ComfyUI 2.50/7.40 — identical, i.e. scene texture not an artefact |

The tiled path costs ~4 s per clip at this size and is what removes the grid.

## Why an episode can look "frozen" (2026-12-06 investigation)

Two separate causes, both now fixed or ruled out with measurements:

1. **A job that dies while loading leaks VRAM.** `POST /v1/unload` used to `return False` before
   `torch.cuda.empty_cache()` when no renderer was loaded, so a request that OOMed halfway through
   `DitWeights` left ~20 GiB stuck in the allocator cache and every later render died with
   `HIP out of memory` at 10.29 GiB resident. `unload()` now always flushes the cache (and calls
   `ipc_collect`), so `unload` on an idle server returns free VRAM to 42.7 GiB on this board.
2. **The 16 px grid is gone, and the grid was what made motion read as "stuck".** Decoded through
   the spatial-tiled path the per-frame delta is continuous; the old untiled decode produced the
   blocky frame that the eye reads as a frozen still.

Measured on the same keyframe + gateway prompt (`subtle natural motion, ...`), 124 frames, seed 4242:

| steps | exact duplicate frames | near duplicates (<1.5/255) | mean |frame delta| |
|---:|---:|---:|---:|
| 4 | 0 | 0 | 4.83 |
| 6 | 0 | 0 | 5.26 |

So step count is **not** the cause. For reference, an episode produced before the tiling fix
(`/tmp/ep880.mp4`, 238 frames) measures: 0 pixel-identical consecutive pairs, 75 pairs below the
1.5/255 near-duplicate threshold (31%), 54 repeated frame hashes anywhere in the file, 22% of
intervals stalling under half the median delta, and a 0.65 autocorrelation at lag 17 — that is the
old decode, not the current code. A 124-frame i2v with the current code (same prompt family, seed
4242) has 0 repeated hashes, 5% stalled intervals, and a 0.83 lag-17 autocorrelation, i.e. the
motion is continuous but the model's own output is periodic at 17 frames (one VAE temporal chunk).
