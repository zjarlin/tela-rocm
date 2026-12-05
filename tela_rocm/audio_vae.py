"""MiniMax-H3 audio VAE decoder (BigVGAN) on plain torch, weights read straight from the file.

Same math as comfy/ldm/minimax/audio_vae.py: DAC-lineage encoder / BigVGAN vocoder at 32 kHz,
stereo (2 channels processed independently), latents normalized with latents_mean/std.
Only the decoder side is needed for text-to-video.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

try:
    from .weights import _TensorFile
except ImportError:
    from weights import _TensorFile


def _snake(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    t = torch.sin(alpha * x)
    return t.mul(t).mul((beta + 1e-9).reciprocal()).add(x)


def _kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    a = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a > 50.0:
        beta = 0.1102 * (a - 8.7)
    elif a >= 21.0:
        beta = 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = torch.arange(-half_size, half_size) + 0.5 if even else torch.arange(kernel_size) - half_size
    f = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    f = f / f.sum()
    return f.view(1, 1, kernel_size)


class _Act1d:
    """upsample x2 -> SnakeBeta -> downsample x2, both alias-free (Kaiser sinc)."""

    def __init__(self, alpha, beta, up_f, up_pad, up_left, up_right, down_f, down_pl, down_pr):
        self.alpha, self.beta = alpha, beta
        self.up_f, self.up_pad = up_f, up_pad
        self.up_left, self.up_right = up_left, up_right
        self.down_f, self.down_pl, self.down_pr = down_f, down_pl, down_pr

    def __call__(self, x):
        _, c, _ = x.shape
        x = F.pad(x, (self.up_pad, self.up_pad), mode="replicate")
        x = F.conv_transpose1d(x, self.up_f.expand(c, -1, -1).to(x.dtype), stride=2, groups=c) * 2.0
        x = x[..., self.up_left:-self.up_right]
        x = _snake(x, self.alpha.view(1, -1, 1), self.beta.view(1, -1, 1))
        x = F.pad(x, (self.down_pl, self.down_pr), mode="replicate")
        return F.conv1d(x, self.down_f.expand(c, -1, -1).to(x.dtype), stride=2, groups=c)


class AudioVae:
    def __init__(self, path, device="cuda", dtype=torch.float32):
        f = _TensorFile(path)
        meta = json.loads(f.metadata.get("minimax_h3_audio_vae", "{}"))
        self.latents_mean = torch.tensor(meta["latents_mean"], dtype=dtype, device=device)
        self.latents_std = torch.tensor(meta["latents_std"], dtype=dtype, device=device)
        self.sample_rate = int(meta.get("sample_rate", 32000))
        d = device
        self.dtype = dtype
        self.w = {}
        for k in f.keys:
            if k.startswith("decoder.") or k.startswith("dec_in_proj."):
                self.w[k] = f.get(k).to(d, dtype)
        self._act_cache = {}

    # -- helpers

    def _conv(self, x, key, stride=1, dilation=1):
        w = self.w[key + ".weight"]
        b = self.w.get(key + ".bias")
        pad = (w.shape[-1] - 1) * dilation // 2
        return F.conv1d(x, w, b, stride=stride, padding=pad, dilation=dilation)

    def _deconv(self, x, key):
        w = self.w[key + ".weight"]
        b = self.w.get(key + ".bias")
        k, stride = w.shape[-1], w.shape[-1] // w.shape[1] if False else None
        return w, b

    def _act(self, prefix, channels):
        alpha = torch.exp(self.w[prefix + ".act.alpha"])
        beta = torch.exp(self.w[prefix + ".act.beta"])
        up_f = self.w[prefix + ".upsample.filter"]
        down_f = self.w[prefix + ".downsample.lowpass.filter"]
        ks = up_f.shape[-1]
        pad = ks // 2 - 1
        up_left = pad * 2 + (ks - 2) // 2
        up_right = pad * 2 + (ks - 2 + 1) // 2
        dpl = ks // 2 - int(ks % 2 == 0)
        dpr = ks // 2
        return _Act1d(alpha, beta, up_f, pad, up_left, up_right, down_f, dpl, dpr)

    def _amp_block(self, x, i):
        ch = x.shape[1]
        for j in range(3):
            p = f"decoder.resblocks.{i}.convs1.{j}"
            xt = self._act(f"decoder.resblocks.{i}.activations.{2*j}", ch)(x)
            xt = self._conv(xt, p, dilation=(1, 3, 5)[j])
            xt = self._act(f"decoder.resblocks.{i}.activations.{2*j+1}", ch)(xt)
            xt = self._conv(xt, f"decoder.resblocks.{i}.convs2.{j}")
            x = xt + x
        return x

    # -- forward

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B,32,2,T] normalized latents -> [B,2,L] waveform in [-1,1]."""
        nb, c, s, t = z.shape
        z = z.permute(0, 2, 1, 3).reshape(nb * s, c, t)
        z = z * self.latents_std.view(1, -1, 1) + self.latents_mean.view(1, -1, 1)
        x = F.conv1d(z, self.w["dec_in_proj.weight"], self.w["dec_in_proj.bias"])
        x = F.conv1d(x, self.w["decoder.conv_pre.weight"], self.w["decoder.conv_pre.bias"], padding=3)

        rates = (5, 5, 2, 2, 2, 2, 2)
        for i, r in enumerate(rates):
            key = f"decoder.ups.{i}.0"
            w = self.w[key + ".weight"]
            b = self.w[key + ".bias"]
            k = w.shape[-1]
            x = F.conv_transpose1d(x, w, b, stride=r, padding=(k - r) // 2)
            xs = None
            for j in range(3):
                blk = self._amp_block(x, i * 3 + j)
                xs = blk if xs is None else xs + blk
            x = xs / 3.0

        ch = x.shape[1]
        x = self._act("decoder.activation_post", ch)(x)
        x = F.conv1d(x, self.w["decoder.conv_post.weight"], padding=3).clamp_(-1.0, 1.0)
        return x.reshape(nb, s, -1)
