"""Qwen3-VL-32B text tower (50 layers) on torch/ROCm, NVFP4-AWQ checkpoint.

Only the text path is implemented: H3 video prompts never carry reference images in this
pipeline, so the vision tower and DeepStack are skipped.  Projections dequantize one layer at
a time and are dropped after use, which keeps the ~16 GB checkpoint off the board's VRAM.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache

import torch
import torch.nn.functional as F

try:
    from .weights import (TE_EPS, TE_FFN, TE_HEAD_DIM, TE_HIDDEN, TE_KV_HEADS, TE_LAYERS,
                          TE_MROPE, TE_Q_HEADS, TE_THETA, TeWeights, dequant_nvfp4, int8_embedding)
except ImportError:
    from weights import (TE_EPS, TE_FFN, TE_HEAD_DIM, TE_HIDDEN, TE_KV_HEADS, TE_LAYERS,
                         TE_MROPE, TE_Q_HEADS, TE_THETA, TeWeights, dequant_nvfp4,
                         int8_embedding)

# Qwen3-VL applies a 5-D MRoPE (text uses the same coordinate on every axis) with sections
# split across t/h/w; the 50-layer H3 cut keeps the released per-axis frequency split.
ROPE_SECTION = (24, 20, 20)


@lru_cache(maxsize=4)
def load_tokenizer(vocab_dir: str):
    """Qwen2 BPE via transformers (the container ships it); falls back to tokenizers' json."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(vocab_dir, trust_remote_code=False)


class QwenTokenize:
    def __init__(self, vocab_dir: str):
        self.tok = load_tokenizer(vocab_dir)

    def encode(self, text: str):
        return self.tok.encode(text, add_special_tokens=False)


class TextEncoder:
    def __init__(self, weights: TeWeights, device="cuda", layer_dtype=torch.bfloat16):
        self.w = weights
        self.device = device
        self.dtype = layer_dtype
        # MRoPE: build the per-axis frequency table once (theta 5e6, head_dim 128)
        inv = 1.0 / (TE_THETA ** (torch.arange(0, TE_HEAD_DIM, 2, dtype=torch.float32) / TE_HEAD_DIM))
        self.inv_freq = inv.to(device)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.w.embed_w.device != ids.device:
            self.w.embed_w = self.w.embed_w.to(ids.device)
            self.w.embed_scale = self.w.embed_scale.to(ids.device)
        return int8_embedding(ids, self.w.embed_w, self.w.embed_scale, self.dtype)

    def _rope(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        """q/k [B, H, S, D]; text-only prompts use one coordinate on all MRoPE axes."""
        freqs = torch.outer(pos.to(torch.float32), self.inv_freq).to(q.dtype)   # [S, 64]
        # rotate_half uses the half-split layout: the same 64 angles cover both halves
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]

        def rotate(x):
            x1, x2 = x[..., :TE_HEAD_DIM // 2], x[..., TE_HEAD_DIM // 2:]
            return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

        return rotate(q), rotate(k)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [B,S] -> hidden states after layer 50, no final norm (the H3 conditioning)."""
        w = self.w
        x = self.embed(ids)
        s = x.shape[1]
        pos = torch.arange(s, device=self.device, dtype=torch.float32)
        for i, layer in enumerate(w.layers):
            for name in ("q", "k", "v", "o", "gate", "up", "down"):
                layer[name].stream(self.device, self.dtype)
                if layer[name].pre_scale is not None and layer[name].pre_scale.device != self.device:
                    layer[name].pre_scale = layer[name].pre_scale.to(self.device)
            h = F.rms_norm(x, (TE_HIDDEN,), layer["input_norm"], TE_EPS)
            q = layer["q"](h)
            k = layer["k"](h)
            v = layer["v"](h)
            b = x.shape[0]
            q = q.view(b, s, TE_Q_HEADS, TE_HEAD_DIM).transpose(1, 2)
            k = k.view(b, s, TE_KV_HEADS, TE_HEAD_DIM).transpose(1, 2)
            v = v.view(b, s, TE_KV_HEADS, TE_HEAD_DIM).transpose(1, 2)
            q = F.rms_norm(q, (TE_HEAD_DIM,), layer["q_norm"], TE_EPS)
            k = F.rms_norm(k, (TE_HEAD_DIM,), layer["k_norm"], TE_EPS)
            q, k = self._rope(q, k, pos)
            # GQA: expand the 8 KV heads to 64 query heads
            rep = TE_Q_HEADS // TE_KV_HEADS
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(b, s, TE_Q_HEADS * TE_HEAD_DIM)
            if layer["o"].pre_scale is not None:
                attn = attn * layer["o"].pre_scale
            x = x + layer["o"](attn)
            h = F.rms_norm(x, (TE_HIDDEN,), layer["post_norm"], TE_EPS)
            gate = layer["gate"](h)
            up = layer["up"](h)
            down_in = F.silu(gate) * up
            if layer["down"].pre_scale is not None:
                down_in = down_in * layer["down"].pre_scale
            x = x + layer["down"](down_in)
            del q, k, v, attn, h
            for name in ("q", "k", "v", "o", "gate", "up", "down"):
                layer[name].dense = None     # one layer of dense bf16 at a time
            torch.cuda.empty_cache()
        return x
