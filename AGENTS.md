# AGENTS.md — tela-rocm

MiniMax-H3 FL2VA (text → video + speech) inference on **AMD ROCm / Hygon DCU**, in plain PyTorch.

## Hard rules

- **The licence is inherited.** `LICENSE` is the Sfumato Source-Available Community License 1.0.
  Do not relicense to MIT/Apache, do not strip the copyright header, and keep `MODIFICATIONS.md`
  current whenever behaviour diverges from `sfumato-ai/tela`.
- **`MODIFICATIONS.md` is the change log for the port**, not a changelog of our own features:
  whenever a file deviates from the upstream math (precision, missing tiling, bf16 attention…)
  it must be listed there in the same commit.
- **Do not add CUDA-only or NVIDIA-only code paths** to `tela_rocm/`. This port exists because the
  board cannot compile inline `mma.sync` PTX at all; anything that needs it is out of scope.
- **`torch._int_mm` requires `M % 8 == 0` and a `[K, N]` contiguous weight.** `weights.int8_linear`
  pads `M` and `weights.Int8ConvRotLinear.prepare_gemm()` does the transpose. Never pass `[N, K]`.
- **NVFP4 nibble order is `hi_first=True`** (high nibble = even K) and the per-16 block scales are in
  cuBLAS's *blocked* layout; `weights.dequant_nvfp4` handles both. Getting either wrong yields
  plausible-looking noise, not a crash.
- **The DiT head returns negated velocity** (ComfyUI's `model_output` convention). The sampler must
  convert with `x0 = x - sigma * model_output`; multiplying by `-1` again produces noise.
- **The video VAE must de-normalize latents with `latents_std/mean` before `post_quant_conv`**, and
  the pixel head is normalized with **ImageNet** stats, not the latent stats.
- **Weights never auto-download.** `$TELA_MODELS` (default `/mmh3/models`) must already hold the five
  files listed in the README.

## Layout

```text
tela_rocm/convrot.py        256-wide Hadamard (ConvRot basis)
tela_rocm/weights.py        safetensors readers, int8 GEMM, NVFP4 dequant, LoRA fold
tela_rocm/dit.py            packed layout + 50-block forward + final layer + audio carry
tela_rocm/text_encoder.py   Qwen3-VL-32B text path (50 layers, no final norm)
tela_rocm/vae.py            ViT3D video decoder + temporal chunking
tela_rocm/audio_vae.py      BigVGAN audio decoder
tela_rocm/sampler.py        simple sigma grid + res_multistep
tela_rocm/render.py         end-to-end pipeline, mp4/wav/mux writers
tela_rocm/server.py         job-based FastAPI front end
tela_rocm/cli.py            `tela-rocm render|serve`
```

## Verification before claiming a change works

1. Unit goldens (they live outside the repo on the DCU box): `test_equiv.py` (DiT), `test_vae.py`,
   `test_te.py`, `test_avae.py`. Reference rel-L2 bars: DiT 0.09/0.13, VAE 0.0078, TE 0.017,
   audio VAE 1.1e-5.
2. One end-to-end render at 39 frames and one at 124 frames; report wall-clock and peak VRAM.
3. If the change touches `sampler.py`, diff the sigma grid against
   `comfy.samplers.simple_scheduler` (must be bit-identical) before touching anything else.

## Environment notes (this host)

- The GPU box is reached as `ssh root@<gateway> 'ssh tianjin-ai "docker exec -i mmh3 …"'`; the
  container's `/app` (ComfyUI 0.47, read-only) contains the reference implementation and tokenizer,
  `/mmh3/user` is writable.
- Use `HIP_VISIBLE_DEVICES=1` — device 0 only has ~25 GB free.
- Because of the double SSH hop, never rely on heredocs; write the file locally and pipe it in.
