"""MiniMax-H3 checkpoint reader for the Sfumato ConvRot INT8 / NVFP4-AWQ formats, torch/ROCm.

Every DiT linear in the shipped FL2VA checkpoint is stored as int8 codes + one f32 scale per
output row, in a 256-wide rotated basis (ConvRot).  Keeping the codes and pre-transposing them to
[K, N] lets torch._int_mm run the GEMM at the board's INT8 rate; the activations are rotated by
the same 256-wide Hadamard and quantized per row, so (x·H)(W·H)^T == x·W^T.

The text encoder stores embeddings as int8 and every projection as NVFP4 (e2m1 codes, one
e4m3 block scale per 16 values, one f32 tensor scale) which we dequantize on the fly.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

GROUP = 256

DIT_HIDDEN = 5376
DIT_HEADS = 56
DIT_HEAD_DIM = 128
DIT_FFN = 14336
DIT_BLOCKS = 50
DIT_REFINER_BLOCKS = 2
TEXT_DIM = 5120
LATENT_CHANNELS = 24
AUDIO_CHANNELS = 32
AUDIO_STREAMS = 2
PATCH_T, PATCH_H, PATCH_W = 1, 2, 2
VIDEO_PATCH_DIM = LATENT_CHANNELS * PATCH_T * PATCH_H * PATCH_W
CURVE_GRID = 1025
CURVE_DIM = 8

TE_HIDDEN = 5120
TE_LAYERS = 50
TE_Q_HEADS = 64
TE_KV_HEADS = 8
TE_HEAD_DIM = 128
TE_FFN = 25600
TE_EPS = 1e-6
TE_THETA = 5_000_000.0
TE_MROPE = (24, 20, 20)

VAE_DIM = 2048
VAE_HEADS = 32
VAE_HEAD_DIM = 64
VAE_LAYERS = 36
VAE_PATCH = 16
VAE_PATCH_T = 4
VAE_CHANNELS_IN = 24
VAE_CHANNELS_OUT = 3
VAE_EPS = 1e-5
VAE_ROPE_THETA = 100.0
VAE_ROPE_RATIO = 0.75
VAE_REGISTER_TOKENS = 4

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def hadamard(matrix_device="cpu", dtype=torch.float64) -> torch.Tensor:
    """ConvRot's 256-wide rotation: 4th Kronecker power of H4/2 (symmetric, orthogonal)."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(matrix_device)


_HADAMARD: dict = {}


def hadamard_cached(device, dtype=torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    if key not in _HADAMARD:
        _HADAMARD[key] = hadamard(device, dtype)
    return _HADAMARD[key]


# ------------------------------------------------------------------ int8 convrot


class Int8ConvRotLinear:
    """[N] x [K] int8 ConvRot weight, pre-transposed to [K, N] for torch._int_mm."""

    __slots__ = ("codes", "scale", "bias", "kn", "_n", "_k")

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        self.codes = codes            # [N, K] int8, rotated basis (kept for CPU fallback/dequant)
        self.scale = scale            # [N] f32
        self.bias = bias              # [N] f32 or None
        self.kn = None                # [K, N] int8 contiguous
        self._n, self._k = int(codes.shape[0]), int(codes.shape[1])

    @property
    def in_features(self) -> int:
        return self._k

    @property
    def out_features(self) -> int:
        return self._n

    def to_device(self, device) -> "Int8ConvRotLinear":
        if str(self.codes.device) == str(device):
            return self
        return Int8ConvRotLinear(self.codes.to(device), self.scale.to(device),
                                 None if self.bias is None else self.bias.to(device))

    def prepare_gemm(self) -> None:
        """Transpose the codes to [K, N] once (same bytes, no copy of the original)."""
        if self.kn is None:
            self.kn = self.codes.T.contiguous()
            self.codes = None

    def dequant(self, dtype=torch.bfloat16, rotate_back=True) -> torch.Tensor:
        """[N, K] float weight; rotate_back undoes the ConvRot basis."""
        codes = self.codes if self.codes is not None else self.kn.T.contiguous()
        n, k = codes.shape
        w = codes.float() * self.scale.view(n, 1)
        if rotate_back and k % GROUP == 0:
            h = hadamard_cached(codes.device, torch.float32)
            w = (w.view(n, k // GROUP, GROUP).double() @ h.double()).view(n, k).float()
        return w.to(dtype)


def rotate_activations(x: torch.Tensor) -> torch.Tensor:
    """x·H per 256-wide group of the K axis (the inverse-side rotation of the same basis)."""
    m, k = x.shape
    if k % GROUP:
        return x
    h = hadamard_cached(x.device, torch.float32)
    return (x.view(m, k // GROUP, GROUP).float() @ h).view(m, k)


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8 quantization, round-half-even (matches ck.quantize_int8_rowwise)."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 127.0
    q = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def int8_linear(x: torch.Tensor, lin: Int8ConvRotLinear, out_dtype=torch.bfloat16,
                pre_rotated: bool = False) -> torch.Tensor:
    """y = x @ W^T (+ bias) with dynamic per-row INT8 activation quantization."""
    shape = x.shape
    m = shape[0] if x.ndim == 2 else int(torch.tensor(shape[:-1]).prod())
    x2 = x.reshape(m, shape[-1])
    k = x2.shape[1]
    if not pre_rotated:
        x2 = rotate_activations(x2)
    if m < 16 or k % GROUP:
        w = lin.dequant(out_dtype, rotate_back=False)
        y = x2.to(out_dtype) @ w.T
    else:
        q, scale = quantize_rows(x2)
        pad = (-m) % 8
        if pad:
            q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        acc = torch._int_mm(q, lin.kn)                      # [M, N] int32
        if pad:
            acc = acc[:m]
        # Rescale in one fp32 buffer instead of letting the expression allocate a fresh
        # [M, N] temporary per multiply. At 311 frames (M ~ 23k, N 10752) the original
        # held three of them at once (~3 GB) and OOMed on a 64 GB board; the in-place
        # form is bit-identical (verified on the DCU: fp32 and bf16 both exact).
        y = acc.float()
        y *= scale                                           # [M, 1] broadcast
        y *= lin.scale.view(1, -1)                           # [1, N] broadcast
        y = y.to(out_dtype)
    if lin.bias is not None:
        y = y + lin.bias.to(out_dtype)
    return y.reshape(*shape[:-1], lin.out_features)


# ------------------------------------------------------------------ nvfp4 (text encoder)


def _fp4_e2m1_table(device) -> torch.Tensor:
    """16 e2m1 code values in index order ((sign<<3)|(exp<<1)|mantissa)."""
    vals = []
    for code in range(16):
        sign = -1.0 if code & 8 else 1.0
        exp = (code >> 1) & 3
        mant = code & 1
        value = (1.0 + mant / 2.0) * (2.0 ** (exp - 1)) if exp else mant * 0.5
        vals.append(sign * value)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def _from_blocked(blocked: torch.Tensor, num_rows: int, num_cols: int) -> torch.Tensor:
    """Reverse cuBLAS's tiled block-scale layout (comfy_kitchen.float_utils.from_blocked)."""
    n_row_blocks = -(-num_rows // 128)
    n_col_blocks = -(-num_cols // 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    step1 = blocked.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(1, 2)
    step3 = step2.reshape(n_row_blocks, n_col_blocks, 4, 32, 4)
    step4 = step3.reshape(n_row_blocks, n_col_blocks, 128, 4)
    step5 = step4.permute(0, 2, 1, 3)
    return step5.reshape(padded_rows, padded_cols)[:num_rows, :num_cols]


def dequant_nvfp4(codes: torch.Tensor, block_scale: torch.Tensor, tensor_scale) -> torch.Tensor:
    """[N, K/2] uint8 packed e2m1 + swizzled [N, K/16] e4m3 block scales + scalar -> [N, K] f32.

    Matches comfy_kitchen.dequantize_nvfp4(hi_first=True): the high nibble holds the even-K
    value, and the per-16 block scales are stored in cuBLAS's blocked (tiled) order.
    """
    n, k2 = codes.shape
    k = k2 * 2
    table = _fp4_e2m1_table(codes.device)
    packed = codes.view(torch.uint8)
    lo = (packed & 0x0F).to(torch.long)
    hi = (packed >> 4).to(torch.long)
    out = torch.empty(n, k, dtype=torch.float32, device=codes.device)
    out[:, 0::2] = table[hi]
    out[:, 1::2] = table[lo]
    bs = _from_blocked(block_scale.to(torch.float32), n, k // 16)
    ts = float(tensor_scale) if not torch.is_tensor(tensor_scale) else float(tensor_scale.to(torch.float32))
    return (out.view(n, k // 16, 16) * bs.unsqueeze(-1) * ts).view(n, k)


def dequant_int8_rows(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return codes.float() * scale.float().view(-1, 1)


# ------------------------------------------------------------------ checkpoint readers


class _TensorFile:
    def __init__(self, path, device="cpu"):
        self.path = str(path)
        self.f = safe_open(self.path, "pt", device=device)
        self.keys = set(self.f.keys())
        meta = self.f.metadata() or {}
        self.metadata = meta

    def has(self, key: str) -> bool:
        return key in self.keys

    def get(self, key: str) -> torch.Tensor:
        return self.f.get_tensor(key)

    def optional(self, key: str, default=None):
        return self.get(key) if key in self.keys else default

    def config(self) -> dict:
        raw = self.metadata.get("config")
        return json.loads(raw) if raw else {}


class DitWeights:
    """All DiT tensors, ready for the torch forward (int8 codes transposed to [K, N])."""

    def __init__(self, path, device="cuda", dtype=torch.bfloat16, lora=None, lora_strength=1.0):
        self.path = path
        self.device = device
        self.dtype = dtype
        f = _TensorFile(path)
        self.raw = f
        d = device
        self.adaln_t_table = f.get("adaln_t_table").to(d, torch.float32)             # [1025, 8]
        self.inv_freq = f.get("rope.inv_freq").to(d, torch.float32)                  # [16]
        self.video_patch_w = f.get("video_patch_proj.weight").to(d, torch.float32)
        self.video_patch_b = f.get("video_patch_proj.bias").to(d, torch.float32)
        self.audio_patch_w = f.get("audio_patch_proj.weight").to(d, torch.float32)
        self.audio_patch_b = f.get("audio_patch_proj.bias").to(d, torch.float32)
        self.cond_w = f.get("condition_proj.weight").to(d, dtype)
        self.cond_b = f.get("condition_proj.bias").to(d, dtype)

        self.refiner = []
        for i in range(DIT_REFINER_BLOCKS):
            p = f"token_refiner.blocks.{i}."
            self.refiner.append({
                "norm1": f.get(p + "norm1.weight").to(d, dtype),
                "norm2": f.get(p + "norm2.weight").to(d, dtype),
                "q_norm": f.get(p + "attn.q_norm.weight").to(d, dtype),
                "k_norm": f.get(p + "attn.k_norm.weight").to(d, dtype),
                "qkv": f.get(p + "attn.qkv_proj.weight").to(d, dtype),
                "out": f.get(p + "attn.out_proj.weight").to(d, dtype),
                "fc1": f.get(p + "mlp.fc1.weight").to(d, dtype),
                "fc2": f.get(p + "mlp.fc2.weight").to(d, dtype),
            })
        self.refiner_final_norm = f.get("token_refiner.final_norm.weight").to(d, dtype)

        self.blocks = []
        for i in range(DIT_BLOCKS):
            p = f"blocks.{i}."
            blk = {
                "norm1": f.get(p + "norm1.weight").to(d, dtype),
                "norm2": f.get(p + "norm2.weight").to(d, dtype),
                "q_norm": f.get(p + "attn.q_norm.weight").to(d, dtype),
                "k_norm": f.get(p + "attn.k_norm.weight").to(d, dtype),
                "adaln_w": f.get(p + "adaln_proj.linear.weight").to(d, torch.float16).float(),
                "adaln_b": f.get(p + "adaln_proj.linear.bias").to(torch.bfloat16).to(d, torch.float32),
                "qkv": _quant_linear(f, p + "attn.qkv_proj", d),
                "out": _quant_linear(f, p + "attn.out_proj", d),
                "fc1": _quant_linear(f, p + "mlp.fc1", d),
                "fc2": _quant_linear(f, p + "mlp.fc2", d),
            }
            self.blocks.append(blk)
        self.final_norm = f.get("final_layer.norm.weight").to(d, dtype)
        self.final_adaln_w = f.get("final_layer.adaln_proj.linear.weight").to(d, torch.float16).float()
        self.final_adaln_b = f.get("final_layer.adaln_proj.linear.bias").to(torch.bfloat16).to(d, torch.float32)
        self.video_out_w = f.get("final_layer.video_out.weight").to(d, torch.float32)
        self.video_out_b = f.get("final_layer.video_out.bias").to(d, torch.float32)
        self.audio_out_w = f.get("final_layer.audio_out.weight").to(d, torch.float32)
        self.audio_out_b = f.get("final_layer.audio_out.bias").to(d, torch.float32)

        if lora is not None:
            self._fold_lora(lora, float(lora_strength))
        # free the int8 row layouts; the GEMM only reads [K, N]
        for blk in self.blocks:
            for name in ("qkv", "out", "fc1", "fc2"):
                blk[name].prepare_gemm()

    def _fold_lora(self, lora_path, strength):
        lf = _TensorFile(lora_path)
        folded = 0
        for i in range(DIT_BLOCKS):
            for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                short = {"attn.qkv_proj": "qkv", "attn.out_proj": "out",
                         "mlp.fc1": "fc1", "mlp.fc2": "fc2"}[name]
                lin = self.blocks[i][short]
                prefix = f"diffusion_model.blocks.{i}.{name}."
                ka, kb = prefix + "lora_A.weight", prefix + "lora_B.weight"
                if not (lf.has(ka) and lf.has(kb)):
                    continue
                a = lf.get(ka).to(self.device, torch.float32)
                b = lf.get(kb).to(self.device, torch.float32)
                alpha = lf.optional(prefix + "alpha")
                alpha = float(alpha) if alpha is not None else float(a.shape[0])
                ratio = strength * alpha / float(a.shape[0])
                # LoRA targets the unrotated weight: dequantize, add, requantize in the same basis
                w = lin.dequant(torch.float32, rotate_back=True)       # [N, K]
                w = w + ratio * (b @ a)
                h = hadamard_cached(self.device, torch.float32)
                n, k = w.shape
                wd = (w.view(n, k // GROUP, GROUP).double() @ h.double()).view(n, k).float()
                scale = wd.abs().amax(dim=1) / 127.0
                scale = scale.clamp_min(1e-30)
                codes = (wd / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
                lin.codes = codes
                lin.scale = scale
                lin.kn = None
                folded += 1
        print(f"[DitWeights] folded {folded} LoRA projections (strength {strength})")

    def describe(self) -> str:
        total = 0
        for blk in self.blocks:
            for name in ("qkv", "out", "fc1", "fc2"):
                lin = blk[name]
                total += (lin.kn.numel() if lin.kn is not None else lin.codes.numel())
        return f"DiT: {DIT_BLOCKS} blocks, {total/2**30:.2f} GiB int8 weights on {self.device}"


def _quant_linear(f: _TensorFile, prefix: str, device) -> Int8ConvRotLinear:
    wkey = prefix + ".weight"
    codes = f.get(wkey).to(device)
    bias = f.optional(prefix + ".bias")
    bias = bias.to(device, torch.float32) if bias is not None else None
    if codes.dtype == torch.int8:
        scale = f.get(prefix + ".weight_scale").to(device, torch.float32).reshape(-1)
        return Int8ConvRotLinear(codes, scale, bias)
    return Int8ConvRotLinear(_fake_codes(codes), torch.ones(codes.shape[0], device=device), bias)


def _fake_codes(dense: torch.Tensor) -> torch.Tensor:
    """Bridge for unquantized checkpoints: keep dense weights in a [N,K] float container."""
    raise NotImplementedError("only INT8 ConvRot DiT checkpoints are supported")


# ------------------------------------------------------------------ text encoder


class TeWeights:
    """Qwen3-VL-32B (50 layers) with an int8 embedding table and NVFP4 projections."""

    def __init__(self, path, device="cuda", code_device="cpu"):
        self.path = path
        self.device = device
        self.code_device = code_device
        f = _TensorFile(path)
        self.raw = f
        d = device
        self.embed_w = f.get("model.embed_tokens.weight").to(d)                # int8 [151936, 5120]
        self.embed_scale = f.get("model.embed_tokens.weight_scale").to(d, torch.float32).reshape(-1)
        self.layers = []
        for i in range(TE_LAYERS):
            p = f"model.layers.{i}."
            self.layers.append({
                "input_norm": f.get(p + "input_layernorm.weight").to(d, torch.bfloat16),
                "post_norm": f.get(p + "post_attention_layernorm.weight").to(d, torch.bfloat16),
                "q_norm": f.get(p + "self_attn.q_norm.weight").to(d, torch.bfloat16),
                "k_norm": f.get(p + "self_attn.k_norm.weight").to(d, torch.bfloat16),
                "q": _nvfp4_linear(f, p + "self_attn.q_proj", d, code_device=code_device),
                "k": _nvfp4_linear(f, p + "self_attn.k_proj", d, code_device=code_device),
                "v": _nvfp4_linear(f, p + "self_attn.v_proj", d, code_device=code_device),
                "o": _nvfp4_linear(f, p + "self_attn.o_proj", d, has_pre=True, code_device=code_device),
                "gate": _nvfp4_linear(f, p + "mlp.gate_proj", d, code_device=code_device),
                "up": _nvfp4_linear(f, p + "mlp.up_proj", d, code_device=code_device),
                "down": _nvfp4_linear(f, p + "mlp.down_proj", d, has_pre=True, code_device=code_device),
            })

    def describe(self) -> str:
        return f"TE: {TE_LAYERS} layers of Qwen3-VL-32B on {self.device}"


class Nvfp4Linear:
    __slots__ = ("codes", "block_scale", "tensor_scale", "pre_scale", "dense", "_cache")

    def __init__(self, codes, block_scale, tensor_scale, pre_scale=None, dense=None):
        self.codes = codes
        self.block_scale = block_scale
        self.tensor_scale = tensor_scale
        self.pre_scale = pre_scale
        self.dense = dense
        self._cache = None

    def stream(self, device, dtype=torch.bfloat16):
        """Dequantize on `device` from CPU-resident codes, then keep the dense matrix only."""
        if self.dense is not None and self.dense.device == device and self.dense.dtype == dtype:
            return
        codes = self.codes.to(device) if self.codes.device != device else self.codes
        bs = self.block_scale.to(device) if self.block_scale.device != device else self.block_scale
        ts = self.tensor_scale.to(device) if self.tensor_scale.device != device else self.tensor_scale
        self.dense = dequant_nvfp4(codes, bs, ts).to(dtype)
        self._cache = None

    @property
    def in_features(self):
        return self.codes.shape[1] * 2 if self.codes is not None else self.dense.shape[1]

    @property
    def out_features(self):
        return self.codes.shape[0] if self.codes is not None else self.dense.shape[0]

    def weight(self, dtype=torch.bfloat16) -> torch.Tensor:
        if self.dense is not None:
            return self.dense
        if self._cache is None:
            self._cache = dequant_nvfp4(self.codes, self.block_scale, self.tensor_scale)
        return self._cache.to(dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight(x.dtype)
        return torch.nn.functional.linear(x, w)


def _nvfp4_linear(f: _TensorFile, prefix: str, device, has_pre=False, code_device="cpu") -> Nvfp4Linear:
    # codes stay on `code_device` (CPU by default): the 16 GB NVFP4 checkpoint does not fit on
    # the board beside the DiT, and one layer dequantized at a time is enough to run it.
    codes = f.get(prefix + ".weight").to(code_device)
    bs = f.get(prefix + ".weight_scale").to(code_device)
    ts = f.get(prefix + ".weight_scale_2").to(code_device, torch.float32)
    pre = (f.get(prefix + ".pre_quant_scale").to(device, torch.bfloat16)
           if has_pre and f.has(prefix + ".pre_quant_scale") else None)
    return Nvfp4Linear(codes, bs, ts, pre)


def int8_embedding(ids: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    rows = w.index_select(0, ids.reshape(-1).to(w.device))
    s = scale.index_select(0, ids.reshape(-1).to(w.device))
    out = rows.to(torch.float32) * s.view(-1, 1)
    return out.to(dtype).view(*ids.shape, w.shape[1])


# ------------------------------------------------------------------ video VAE


class VaeWeights:
    def __init__(self, path, device="cuda"):
        self.path = path
        self.device = device
        f = _TensorFile(path)
        self.raw = f
        meta = f.metadata.get("minimax_h3_video_vae")
        import json as _json
        cfg = _json.loads(meta) if meta else {}
        self.latents_mean = torch.tensor(cfg.get("latents_mean", []), dtype=torch.float32, device=device)
        self.latents_std = torch.tensor(cfg.get("latents_std", []), dtype=torch.float32, device=device)
        self.pixel_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device)
        self.pixel_std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device)
        self.clip_length = int(cfg.get("vae_clip_length", 17))
        self.token_drop = int(cfg.get("vae_token_drop", 3))
        src = cfg.get("source_config", {})
        self.vae_ratio = int(src.get("vae_ratio", 16))
        self.vae_ratio_t = int(src.get("vae_ratio_t", 4))
        self.patch_size = self.vae_ratio
        self.patch_size_t = self.vae_ratio_t
        # encoder tensors (only needed for first-frame conditioning); kept lazily
        self.w = {}
        for k in f.keys:
            if k.startswith("encoder.") or k.startswith("quant_conv."):
                self.w[k] = f.get(k).to(device)
        d = device
        self.x_embedder_w = f.get("decoder.x_embedder.weight").to(d, torch.float32)   # [2048, 24]
        self.x_embedder_b = f.get("decoder.x_embedder.bias").to(d, torch.float32)
        self.register_tokens = f.get("decoder.register_tokens").to(d, torch.float32)   # [1,4,2048]
        self.norm_out_w = f.get("decoder.norm_out.weight").to(d, torch.float32)
        self.norm_out_b = f.get("decoder.norm_out.bias").to(d, torch.float32)
        self.proj_out_w = f.get("decoder.proj_out.weight").to(d, torch.float32)       # [3072, 2048]
        self.proj_out_b = f.get("decoder.proj_out.bias").to(d, torch.float32)
        self.post_quant_w = f.get("post_quant_conv.weight").to(d, torch.float32).reshape(24, 24)
        self.post_quant_b = f.get("post_quant_conv.bias").to(d, torch.float32)
        self.blocks = []
        for i in range(VAE_LAYERS):
            p = f"decoder.transformer_blocks.{i}."
            self.blocks.append({
                "norm1": f.get(p + "norm1.weight").to(d, torch.float32),
                "norm2": f.get(p + "norm2.weight").to(d, torch.float32),
                "scale1": f.get(p + "scale1").to(d, torch.float32),
                "scale2": f.get(p + "scale2").to(d, torch.float32),
                "qkv": _quant_linear_f32(f, p + "attn.to_qkv", d),
                "out": _quant_linear_f32(f, p + "attn.to_out", d),
                "w1": _quant_linear_f32(f, p + "ff.w1", d),
                "w2": _quant_linear_f32(f, p + "ff.w2", d),
            })

    def describe(self) -> str:
        return f"VAE: {VAE_LAYERS} ViT3D decoder blocks on {self.device}"


def _quant_linear_f32(f: _TensorFile, prefix: str, device) -> Int8ConvRotLinear:
    return _quant_linear(f, prefix, device)
