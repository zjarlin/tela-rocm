"""End-to-end MiniMax-H3 text-to-video(+speech) render on torch/ROCm.

Pipeline: prompt -> Qwen3-VL-32B (50 layers, INT8 embed + NVFP4 AWQ projections) -> token refiner
-> 6-step res_multistep on the simple sigma grid with the FL2VA turbo LoRA folded into the INT8
weights -> video VAE decode -> mp4 (PyAV, libx264) and a 32 kHz stereo wav from the audio VAE.

Everything is the same math as ComfyUI 0.47's MiniMaxH3 path; only the kernels differ.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

try:
    from .weights import (DitWeights, TeWeights, VaeWeights, AUDIO_CHANNELS, AUDIO_STREAMS,
                          LATENT_CHANNELS)
except ImportError:
    from weights import (DitWeights, TeWeights, VaeWeights, AUDIO_CHANNELS, AUDIO_STREAMS,
                         LATENT_CHANNELS)
try:
    from .dit import Dit, PackedLayout
except ImportError:
    from dit import Dit, PackedLayout
try:
    from .sampler import simple_sigmas, res_multistep
except ImportError:
    from sampler import simple_sigmas, res_multistep
try:
    from .text_encoder import QwenTokenize, TextEncoder
except ImportError:
    from text_encoder import QwenTokenize, TextEncoder
try:
    from .vae import VaeDecoder
except ImportError:
    from vae import VaeDecoder

MODELS = os.environ.get("TELA_MODELS", "/mmh3/models")
DIT = os.environ.get("TELA_DIT", f"{MODELS}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
TE = os.environ.get("TELA_TE", f"{MODELS}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
VAE = os.environ.get("TELA_VAE", f"{MODELS}/vae/minimax_h3_video_vae_int8_convrot.safetensors")
AVAE = os.environ.get("TELA_AVAE", f"{MODELS}/vae/minimax_h3_audio_vae_fp32.safetensors")
LORA = os.environ.get("TELA_LORA", f"{MODELS}/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
TOKENIZER = os.environ.get("TELA_TOKENIZER", "/app/comfy/text_encoders/qwen25_tokenizer")

FPS = 24
AUDIO_LATENT_FPS = 40


def align_frames(n: int) -> int:
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frames: int) -> int:
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def flatten_text(text: str) -> str:
    """One H3 prompt block: the tokenizer is plain text, never chat-templated."""
    return text.strip()


def save_mp4(frames: torch.Tensor, path: str, fps: int = FPS):
    """frames [T,3,H,W] float32 in [0,1] -> H.264 yuv420p mp4."""
    import av
    t, _, h, w = frames.shape
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.pix_fmt = "yuv420p"
    stream.width = w
    stream.height = h
    stream.options = {"crf": "16", "preset": "veryfast"}
    u8 = (frames.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    for i in range(t):
        frame = av.VideoFrame.from_ndarray(u8[i], format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def save_mp4_with_audio(frames: torch.Tensor, wave: torch.Tensor, path: str, fps: int = FPS,
                        sample_rate: int = 32000):
    """frames [T,3,H,W] in [0,1] + wave [2,L] in [-1,1] -> one H.264 + AAC mp4."""
    import av
    import numpy as np
    t, _, h, w = frames.shape
    container = av.open(path, mode="w")
    vstream = container.add_stream("libx264", rate=fps)
    vstream.pix_fmt = "yuv420p"
    vstream.width = w
    vstream.height = h
    vstream.options = {"crf": "16", "preset": "veryfast"}
    astream = container.add_stream("aac", rate=sample_rate)
    astream.layout = "stereo"
    astream.bit_rate = 192000
    u8 = (frames.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    pcm = wave.clamp(-1, 1).to(torch.float32).cpu().numpy()
    chunk = 1024
    pos = 0
    for i in range(t):
        frame = av.VideoFrame.from_ndarray(u8[i], format="rgb24")
        for packet in vstream.encode(frame):
            container.mux(packet)
        if pos < pcm.shape[1]:
            n = min(chunk, pcm.shape[1] - pos)
            block = np.zeros((2, n), dtype=np.float32)
            block[:, :n] = pcm[:, pos:pos + n]
            pos += n
            aframe = av.AudioFrame.from_ndarray(block, format="fltp", layout="stereo")
            aframe.sample_rate = sample_rate
            aframe.pts = None
            for packet in astream.encode(aframe):
                container.mux(packet)
    for packet in vstream.encode():
        container.mux(packet)
    for packet in astream.encode():
        container.mux(packet)
    container.close()


def save_wav(wave: torch.Tensor, path: str, sample_rate: int = 32000):
    """wave [2, L] float32 in [-1,1] -> 16-bit PCM wav."""
    import wave as wav
    data = (wave.clamp(-1, 1) * 32767.0).to(torch.int16).cpu().numpy()
    with wav.open(path, "wb") as f:
        f.setnchannels(data.shape[0])
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(data.T.tobytes())


class Renderer:
    def __init__(self, device="cuda", verbose=True):
        self.device = device
        self.verbose = verbose
        t0 = time.time()
        self.w = DitWeights(DIT, device=device, lora=LORA if os.path.exists(LORA) else None,
                            lora_strength=1.0)
        self.dit = Dit(self.w, device=device)
        self._log(f"DiT ready ({time.time()-t0:.1f}s) {self.w.describe()}")
        self._te = None
        self._tok = None

    def _log(self, msg):
        if self.verbose:
            print(f"[tela] {msg}", file=sys.stderr, flush=True)

    def text(self, prompt: str):
        if self._te is None:
            t0 = time.time()
            self._te = TextEncoder(TeWeights(TE, device=self.device), device=self.device)
            self._tok = QwenTokenize(TOKENIZER)
            self._log(f"text encoder ready ({time.time()-t0:.1f}s)")
        ids = self._tok.encode(flatten_text(prompt))
        ids = torch.tensor([ids], device=self.device, dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            h = self._te.forward(ids)
        self._log(f"text encode {ids.shape[1]} tokens ({time.time()-t0:.1f}s)")
        return h

    def encode_first_frame(self, image: torch.Tensor, width: int, height: int, frames: int):
        """RGB [1,3,H,W] float in [0,1] -> normalized 5-latent conditioning clip for the DiT keyframe."""
        try:
            from .vae import VaeEncoder
        except ImportError:
            from vae import VaeEncoder
        t0 = time.time()
        vw = VaeWeights(VAE, device=self.device)
        enc = VaeEncoder(vw, device=self.device)
        # a still keyframe is one latent frame: the reference encodes the 1-frame clip and keeps
        # the last latent token (comfy MiniMaxH3VideoVAE.encode, x.shape[2] == 1 branch)
        px = image.to(self.device, torch.float32)
        if px.shape[-2:] != (height, width):
            px = torch.nn.functional.interpolate(px, size=(height, width), mode="bilinear",
                                                 align_corners=False)
        clip = px.unsqueeze(2)
        with torch.no_grad():
            z = enc.encode_clip(clip)[:, :, -1:, :, :]
        del enc, vw
        torch.cuda.empty_cache()
        self._log(f"keyframe encode {tuple(z.shape)} ({time.time()-t0:.1f}s)")
        return z

    def render(self, prompt: str, width=512, height=768, frames=124, seed=0, steps=6,
               audio=True, progress=None, text_states=None, image=None, latent_out=None):
        frames = align_frames(frames)
        lt = video_latent_t(frames)
        at = round(frames / FPS * AUDIO_LATENT_FPS)
        self._log(f"render {width}x{height} frames={frames} video_latent={lt} audio_t={at} steps={steps}")
        ctx = text_states if text_states is not None else self.text(prompt)
        with torch.no_grad():
            txt = self.dit.preprocess_text(ctx)
            gen = torch.Generator("cpu").manual_seed(int(seed))
            x_v = torch.randn(1, LATENT_CHANNELS, lt, height // 16, width // 16,
                              generator=gen, dtype=torch.float32).to(self.device)
            x_a = torch.randn(1, AUDIO_CHANNELS, AUDIO_STREAMS, at,
                              generator=gen, dtype=torch.float32).to(self.device)
            payload = {"audio_scale": 4.0, "seed": int(seed)}
            keyframes = None
            if image is not None:
                z0 = self.encode_first_frame(image, width, height, frames)
                keyframes = [{"resolved_frame_index": 0, "latent": z0}]
                payload["keyframes"] = keyframes
                payload["cond_video_latents"] = [z0]
            layout = PackedLayout(txt.shape[1], lt, height // 16, width // 16, at,
                                  keyframes=keyframes)
            sigmas = simple_sigmas(steps, 12.0)

            def step(xv, xa, sigma):
                # dit.forward returns ComfyUI's model_output (already negated velocity); the x0
                # estimate the sampler consumes is x - sigma * model_output.
                out = self.dit.forward(xv, xa, txt, sigma, payload=payload, layout=layout)
                x0v = xv - sigma * out[0].float()
                x0a = xa - sigma * out[1].float() if out[1] is not None else None
                return x0v, x0a

            def cb(i, n, sigma):
                self._log(f"step {i}/{n} sigma={sigma:.4f}")
                if progress:
                    progress(i, n, sigma)

            x_v, x_a = res_multistep(step, x_v, x_a, sigmas, progress=cb)

        if latent_out:
            torch.save({"x_v": x_v.detach().float().cpu(), "x_a": x_a.detach().float().cpu(),
                        "width": width, "height": height, "frames": frames, "seed": seed,
                        "steps": steps, "prompt": prompt}, latent_out)
            self._log(f"latent saved to {latent_out}")

        t0 = time.time()
        vw = VaeWeights(VAE, device=self.device)
        for b in vw.blocks:
            for k in ("qkv", "out", "w1", "w2"):
                b[k].prepare_gemm()
        dec = VaeDecoder(vw, device=self.device)
        with torch.no_grad():
            px = dec.decode(x_v, out_device="cpu")
        self._log(f"video decode {tuple(px.shape)} ({time.time()-t0:.1f}s)")
        px = px[0].permute(1, 2, 3, 0).clamp(0, 1)          # [T,H,W,3]
        px = px[:frames]
        del dec, vw
        torch.cuda.empty_cache()

        wave = None
        if audio:
            wave = self.decode_audio(x_a)
        return px, wave

    def decode_audio(self, z):
        from audio_vae import AudioVae
        t0 = time.time()
        av = AudioVae(AVAE, device=self.device)
        with torch.no_grad():
            wave = av.decode(z.float())
        self._log(f"audio decode {tuple(wave.shape)} ({time.time()-t0:.1f}s)")
        return wave[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--audio", default="on", choices=["on", "off"])
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or f"tela_{args.seed}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    r = Renderer()
    t0 = time.time()
    px, wave = r.render(args.prompt, args.width, args.height, args.frames, args.seed,
                        args.steps, audio=(args.audio == "on"))
    save_mp4(px.permute(0, 3, 1, 2).cpu(), str(out))
    print(f"wrote {out} ({time.time()-t0:.1f}s)")
    if wave is not None:
        wpath = out.with_suffix(".wav")
        save_wav(wave, str(wpath))
        print(f"wrote {wpath}")


if __name__ == "__main__":
    main()
