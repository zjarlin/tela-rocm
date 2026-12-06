# tela-rocm

MiniMax-H3 FL2VA (text → video + speech) inference on **AMD ROCm / Hygon DCU**, written in plain
PyTorch. It is a backend port of the math in [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)
(the C++20/CUDA engine): the same checkpoint formats, the same sampler, the same prompts — but every
kernel is a stock `torch` op, so it runs on any ROCm device that has `torch._int_mm` and SDPA.

First target: 2× Hygon K100_AI 64 GB (gfx928, warpSize 64), ROCm 6.3 / PyTorch 2.9.

```text
prompt ──▶ Qwen3-VL-32B (50 layers, int8 embed + NVFP4-AWQ projections)
       ──▶ token refiner ──▶ 50-block DiT (int8 ConvRot GEMMs via torch._int_mm)
       ──▶ res_multistep, 6 steps, simple sigma grid, FL2VA turbo LoRA folded into int8
       ──▶ video VAE (ViT3D, int8 decoder) + audio VAE (BigVGAN) ──▶ mp4 + wav
```

## Status (measured on 1× K100_AI, 42 GB free)

| piece | state | number |
|---|---|---|
| DiT vs ComfyUI 0.47 reference | aligned | block-level rel 0.8 %, final video 9.3 % / audio 13.2 % |
| video VAE decoder | aligned | 17 frames 64×64 rel **0.0071** |
| text encoder | aligned | rel 0.006–0.017 per prompt |
| audio VAE | aligned | rel **1.1e-5** |
| 39 frames 512×768, 6 steps | end-to-end | **44 s** (DiT ≈30 s, VAE 9 s, audio 1.2 s) |
| 124 frames 512×768, 6 steps | end-to-end | see `docs/BENCHMARKS.md` |

## Why so few hand-written kernels

* **ConvRot INT8 linears** → `torch._int_mm` on pre-transposed `[K, N]` codes (120–168 TOPS here).
  The board's compiler cannot emit `mma.sync` inline PTX at all (`dcc` segfaults on every arch), so
  a C++/HIP kernel path is not available; `_int_mm` is the only tensor-core route.
* **NVFP4-AWQ text encoder** → dequantize one projection at a time, keep codes on CPU
  (16 GB fp32 dequantized per layer, streamed).
* **Everything else** → stock SDPA / conv / norm. On ROCm, SDPA takes bf16 and maps to the
  flash-attention adapter, which is what keeps 14 k-token sequences inside 26 GB.

## Install

```bash
pip install -e .            # torch, safetensors, transformers, av, fastapi, uvicorn
export TELA_MODELS=/path/to/ComfyUI/models      # default /mmh3/models
```

Weights are the stock Comfy-Org / Sfumato files, no conversion step:

```text
diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
vae/minimax_h3_video_vae_int8_convrot.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors
loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors
```

## CLI

```bash
tela-rocm render --prompt "A steam locomotive pulls into a snowy alpine station at dawn, \
cinematic wide shot, slow push-in." --width 512 --height 768 --frames 124 --seed 7 -o out.mp4
```

Frames snap to the model's 17k+5 grid (5, 22, 39, …, 124, 141, …). `--audio off` skips the wav.
Logs go to stderr; the mp4 is H.264 yuv420p CRF 16 via PyAV.

## HTTP

```bash
tela-rocm serve --port 8032
# text -> video
curl -s localhost:8032/v1/videos -d '{"prompt":"...","frames":124,"seed":7}' -H 'content-type: application/json'
# -> {"id":"...","status":"queued"}
# first frame -> video (multipart)
curl -s localhost:8032/v1/videos/i2v -F image=@keyframe.png -F prompt='...' -F frames=141 -F seed=7
curl -s localhost:8032/v1/videos/<id>               # progress / files / error
curl -sO localhost:8032/v1/videos/<id>/video.mp4
curl -s -X DELETE localhost:8032/v1/videos/<id>     # drop server-side artefacts
curl -s -X POST localhost:8032/v1/unload            # free the GPU now (409 if busy)
```

One worker thread owns the GPU, so requests queue; `DELETE /v1/videos` wipes everything. Artefacts
live under `$TELA_OUT` (default `/mmh3/out/tela`) and are **not** deleted automatically — call the
DELETE route (or run the cleanup cron in `examples/`) if you hand the bytes to a client.

**Both POSTs are idempotent and content-addressed.** The job id is a hash of the request (plus the
conditioning PNG for i2v, plus `render_tag`/`TELA_RECIPE`), so:

* re-posting a request whose artefacts are on disk answers `{"status":"done","cached":true}`
  immediately — no GPU time;
* re-posting a request that is still queued or running answers `{"attached":true}` and attaches to
  the existing job instead of queueing a duplicate;
* a `GET /v1/videos/<id>` after a server restart rebuilds the job from `meta.json` (written last,
  so a half-written `video.mp4` is never mistaken for a finished render).

At 311 frames (~35 min) this is the difference between a typo in a client and a lost batch. Pass
`render_tag` (form field for i2v) whenever the decode path changes, so old clips cannot be reused.

`TELA_IDLE_SECONDS` (default 900) unloads the models after that long without work, so the board goes
back to ~0 GB between batches; the next request pays the ~2 min reload.

`GET /health` also reports `busy` (`queued>0 or running>0`) and `running`. An outer supervisor that
stops the container when it looks idle **must** consult `busy`, not request recency: a render emits
no responses for minutes at a time, so silence is not idleness. (`mmh3d` on this host does exactly
that, and stopped the container mid-shot before this field existed.)

**If a job dies hard, restart the service.** After an OOM (or any failure that unwinds mid-forward)
on this ROCm build the process can keep ~10.3 GiB in `kfd` even though `torch.cuda.memory_allocated()`
reads 0 and `POST /v1/unload` answers `unloaded: true`: `empty_cache()` does not return that block.
Every later render then OOMs at the first allocation it reaches. `systemctl restart tela-rocm` is the
only reliable recovery; verify with `free` before the next batch:

```bash
docker exec -i mmh3 env HIP_VISIBLE_DEVICES=0 python -c \
  'import torch; f,t=torch.cuda.mem_get_info(); print(f/2**30, t/2**30)'
# ~41 GiB free of 64 GiB on this board, with vLLM + ComfyUI + TTS sharing the device
```

A failing job already drops the renderer and flushes (see `MODIFICATIONS.md`), so the next request
usually recovers on its own; the restart is for the case where the 10.3 GiB is already stuck.

### Running it as a service

`examples/systemd/` has two units that were used in production:

* `tela-rocm.service` — on the GPU host, runs uvicorn *inside* the container
  (`docker exec -i mmh3 …`), restarts on failure.
* `tela-tunnel.service` — on the gateway host, keeps `ssh -N -L 8032:…` alive so the gateway can
  reach a container port that is not published.

Because the container publishes only 8031, the tunnel target is the container's bridge address
(`10.0.2.2:8032`) or a host-side publish — do not expect `127.0.0.1:8032` on the GPU host to be
tela; on this box that port belongs to the ComfyUI auth proxy.

## Differences from `tela`

* No Spark sparse attention, no TeaCache, no pi-H3 DWD, no image (16 MP) path, no multi-window
  long video, no LoRA at runtime other than the one folded at load.
* Text-only prompts (no reference images/audio): the packed layout still supports keyframes, but the
  CLI does not expose them.
* bf16 SDPA inside the video VAE (fp32 math attention OOMs at 512×768×39).

`MODIFICATIONS.md` lists what was rewritten relative to `tela` v0.4.10. The licence is the
inherited **Sfumato Source-Available Community License 1.0** — see `LICENSE`.
