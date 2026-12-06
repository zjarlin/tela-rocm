"""MiniMax-H3 video VAE decoder (ViT3D, 36 int8 ConvRot blocks) on torch/ROCm.

Decoder only: the pipeline never needs the encoder (text->video generation), and the shipped
checkpoint's encoder weights stay on disk. Temporal chunking follows the reference exactly
(clip_length 17 / token_drop 3 / 5-token chunks with 2-token overlap and 5-frame blending), so
memory stays bounded for long clips.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    from .weights import VAE_CHANNELS_IN, VAE_DIM, VAE_EPS, VAE_HEADS, VAE_HEAD_DIM, VAE_LAYERS, VAE_ROPE_RATIO, VAE_ROPE_THETA, int8_linear
except ImportError:
    from weights import VAE_CHANNELS_IN, VAE_DIM, VAE_EPS, VAE_HEADS, VAE_HEAD_DIM, VAE_LAYERS, VAE_ROPE_RATIO, VAE_ROPE_THETA, int8_linear

VAE_PATCH = 16
VAE_PATCH_T = 4
VAE_REG_TOKENS = 4


def rms_norm_plain(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def rotate_half_split_tab(x: torch.Tensor, table: torch.Tensor, rot: int) -> torch.Tensor:
    """Split-half rotation on the first `rot` dims using a [.., rot/2, 2, 2] table."""
    half = rot // 2
    a, b, rest = x[..., :half], x[..., half:rot], x[..., rot:]
    c = table[..., 0, 0]
    s = table[..., 1, 0]
    return torch.cat((a * c - b * s, a * s + b * c, rest), dim=-1)


def create_token_ids(dims, device, dtype):
    coords = []
    for d in dims:
        c = torch.arange(0.5, d, dtype=dtype, device=device)
        c = c / d
        coords.append(2.0 * c - 1.0)
    grid = torch.stack(torch.meshgrid(*coords, indexing="ij"), dim=-1)
    return grid.flatten(0, len(dims) - 1).unsqueeze(0)


def rope_table(ids: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """[B,S,3] -> [B,S,1,pairs,2,2] rotation table (angles scaled by 2*pi)."""
    angles = 2.0 * math.pi * ids[:, :, :, None].float() * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3)
    c, s = torch.cos(angles), torch.sin(angles)
    return torch.stack([c, -s, s, c], dim=-1).reshape(*angles.shape[:2], 1, angles.shape[-1], 2, 2).to(ids.dtype)


def unpatchify(out: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    # [B, t*h*w, C*pt*p*p] -> [B, 3, t*pt, h*p, w*p]
    b = out.shape[0]
    o = out.view(b, t, h, w, 3, VAE_PATCH_T, VAE_PATCH, VAE_PATCH)
    return o.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, 3, t * VAE_PATCH_T, h * VAE_PATCH, w * VAE_PATCH)


class VaeDecoder:
    def __init__(self, weights, device="cuda", dtype=torch.float32, clip_length=17, token_drop=3,
                 vae_ratio=16, vae_ratio_t=4):
        self.w = weights
        self.device = device
        self.dtype = dtype
        self.clip_length = clip_length
        self.token_drop = token_drop
        self.vae_ratio = vae_ratio
        self.vae_ratio_t = vae_ratio_t
        self.frame_pre_padding = (-clip_length) % vae_ratio_t
        self.tokens_chunk_size = math.ceil(clip_length / vae_ratio_t)
        self.token_overlap = (-token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(self.token_overlap * vae_ratio_t - self.frame_pre_padding, 0)
        # rope over the trailing 3 axes; the checkpoint stores 8 frequencies for dim_head*ratio=48
        inv = 1.0 / (VAE_ROPE_THETA ** torch.arange(0, 1, 2 * 3 / (VAE_HEAD_DIM * VAE_ROPE_RATIO),
                                                     dtype=torch.float32))
        self.inv_freq = inv.to(device)

    # -- post_quant_conv 1x1x1

    def post_quant(self, z: torch.Tensor) -> torch.Tensor:
        # 1x1x1 conv == channel mix; F.conv3d with a 1x1x1 kernel falls back to the CPU
        # slow path on this ROCm build, so do it as a matmul.
        w = self.w.post_quant_w.to(device=z.device, dtype=z.dtype).reshape(24, 24)
        b, c, t, h, wd = z.shape
        x = z.permute(0, 2, 3, 4, 1).reshape(-1, c)          # [B*T*H*W, 24]
        y = (x @ w.t()).reshape(b, t, h, wd, -1).permute(0, 4, 1, 2, 3)
        bias = self.w.post_quant_b.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
        return y.contiguous() + bias

    # -- one decoder pass over a latent clip

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        """z: raw sampler latents (already de-normalized by the caller)."""
        w = self.w
        b, c, t, h, wd = z.shape
        x = self.post_quant(z).to(self.dtype)
        x = x.flatten(2).transpose(1, 2)                       # [B, S, 24]
        hseq = F.linear(x, w.x_embedder_w, w.x_embedder_b)     # [B, S, 2048]
        s = hseq.shape[1]
        reg = w.register_tokens.expand(b, -1, -1).to(self.dtype)
        hseq = torch.cat([hseq, reg, torch.zeros_like(hseq[:, :1])], dim=1)
        n_suffix = 1 + VAE_REG_TOKENS
        ids = create_token_ids((t, h, wd), z.device, self.dtype).expand(b, -1, -1)
        ids = torch.cat([ids, torch.zeros(b, n_suffix, 3, device=z.device, dtype=ids.dtype)], dim=1)
        table = rope_table(ids, self.inv_freq)
        for blk in w.blocks:
            hseq = self._block(hseq, blk, table)
        out = F.layer_norm(hseq, (VAE_DIM,), w.norm_out_w, w.norm_out_b, VAE_EPS)
        out = F.linear(out, w.proj_out_w, w.proj_out_b)
        return unpatchify(out[:, :s], t, h, wd)

    def _block(self, x, blk, table):
        n = x.shape[0]
        h = F.rms_norm(x, (VAE_DIM,), blk["norm1"], VAE_EPS)
        qkv = int8_linear(h, blk["qkv"], out_dtype=self.dtype)
        q, k, v = qkv.view(n, -1, VAE_HEADS, 3 * VAE_HEAD_DIM).chunk(3, dim=-1)
        rot = int(VAE_HEAD_DIM * VAE_ROPE_RATIO)               # 48
        q = rotate_half_split_tab(rms_norm_plain(q, VAE_EPS), table, rot)
        k = rotate_half_split_tab(rms_norm_plain(k, VAE_EPS), table, rot)
        # flash attention only exists for bf16 on this board: run the SDPA in bf16 and come back
        qb, kb, vb = q.transpose(1, 2).to(torch.bfloat16), k.transpose(1, 2).to(torch.bfloat16), v.transpose(1, 2).to(torch.bfloat16)
        attn = F.scaled_dot_product_attention(qb, kb, vb).transpose(1, 2).reshape(n, -1, VAE_DIM)
        attn = torch.nan_to_num(attn).to(self.dtype)
        del qb, kb, vb
        out = int8_linear(attn, blk["out"], out_dtype=self.dtype)
        x = x + blk["scale1"].to(x.dtype) * out
        h = F.rms_norm(x, (VAE_DIM,), blk["norm2"], VAE_EPS)
        gu = int8_linear(h, blk["w1"], out_dtype=self.dtype)
        gate, up = gu.chunk(2, dim=-1)
        ff = int8_linear(F.silu(gate) * up, blk["w2"], out_dtype=self.dtype)
        x = x + blk["scale2"].to(x.dtype) * ff
        return x

    # -- spatial tiling (mirrors comfy MiniMaxH3VideoVAE.split_tiles / tiled_decode)

    def _split_tiles(self, input_len: int):
        """Pixel-space tile starts/lengths/overlaps; a lone tile means no tiling is needed."""
        tile_size, overlap_min = 256, 64
        if tile_size >= input_len:
            return [0], [input_len], []
        n = math.ceil(input_len / tile_size)
        while True:
            overlaps = [overlap_min] * (n - 1)
            remaining = tile_size * n - sum(overlaps) - input_len
            if remaining < 0:
                n += 1
            else:
                break
        for i in range(remaining // self.vae_ratio):
            overlaps[i % (n - 1)] += self.vae_ratio
        starts = [0]
        for i in range(n - 1):
            starts.append(starts[-1] + tile_size - overlaps[i])
        return starts, [tile_size] * n, overlaps

    def decode_latent_tiled(self, z: torch.Tensor) -> torch.Tensor:
        """Tile the decoder over 256px windows and blend seams, like the reference.

        The ViT decoder emits a per-16px-patch pattern when it sees the whole frame at once; the
        reference hides it by decoding 256px windows (16x16 latent) and cross-fading 64px
        overlaps. Output is raw (pixel-normalized), same contract as decode_latent.
        """
        h_px, w_px = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
        y_idx, y_len, y_overlap = self._split_tiles(h_px)
        x_idx, x_len, x_overlap = self._split_tiles(w_px)
        if len(y_idx) == 1 and len(x_idx) == 1:
            return self.decode_latent(z)

        canvas = None
        strip = None
        out_y = 0
        tile_height = 0
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            zi, zl = i_pos // self.vae_ratio, i_len // self.vae_ratio
            z_row = z[..., zi:zi + zl, :]
            new_strip = None
            left_tail = None
            out_x = 0
            for j, (j_pos, j_len) in enumerate(zip(x_idx, x_len)):
                zj, zjl = j_pos // self.vae_ratio, j_len // self.vae_ratio
                tile = self.decode_latent(z_row[..., zj:zj + zjl])
                if i > 0:
                    tile = self._blend(strip[..., :, x_idx[j]:x_idx[j] + x_len[j]], tile,
                                       y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j]:].clone() if j < len(x_idx) - 1 else None
                if j < len(x_idx) - 1:
                    tile = tile[..., :, :-x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], h_px, w_px,
                                         dtype=torch.float32, device=tile.device)
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty(*tile.shape[:-2], y_overlap[i], w_px,
                                                dtype=torch.float32, device=tile.device)
                    new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                    tile = tile[..., :-y_overlap[i], :]
                canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile
            strip = new_strip
            out_y += tile_height
        return canvas

    # -- temporal chunking (mirrors comfy MiniMaxH3VideoVAE.decode_temporal)

    def _chunk_plan(self, z_len: int):
        pseudo = z_len + self.token_drop
        pad_tokens = (-pseudo) % self.tokens_chunk_size
        pseudo += pad_tokens
        num_chunks = pseudo // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def output_frames(self, z_len: int) -> int:
        """Final frame count for an unpadded latent length (mirrors decode_output_shape)."""
        pad_tokens, num_chunks = self._chunk_plan(z_len)
        z_len = z_len + pad_tokens                     # the plan runs on the padded token count
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total = 0
        tail = 0
        for i in range(num_chunks):
            t_start = i * self.tokens_chunk_size
            t_end = t_start + self.tokens_chunk_size + self.token_overlap
            clip_tokens = max(0, min(t_end, z_len) - min(t_start, z_len))
            clip_frames = clip_tokens * self.vae_ratio_t
            for j in range(split_count):
                f_start = j * chunk_dec
                f_end = min(f_start + chunk_dec, clip_frames)
                chunk_frames = max(0, f_end - f_start - self.frame_pre_padding)
                if j == 0:
                    total += chunk_frames
                else:
                    tail = chunk_frames
        total += tail
        if pad_tokens > 0:
            intra_tail = self.clip_length % self.vae_ratio_t
            z_before = z_len - pad_tokens
            if intra_tail == 0:
                total -= pad_tokens * self.vae_ratio_t
            else:
                total -= sum(intra_tail if (z_before + k) % self.tokens_chunk_size == 0 else self.vae_ratio_t
                             for k in range(pad_tokens))
        return total

    @staticmethod
    def _blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        dim = dim if dim >= 0 else a.ndim + dim
        extent = min(a.shape[dim], b.shape[dim], extent)
        pos = torch.arange(extent, device=b.device, dtype=b.dtype)
        wa = (1 - pos / extent).view([-1 if k == dim else 1 for k in range(a.ndim)])
        wb = (pos / extent).view([-1 if k == dim else 1 for k in range(a.ndim)])
        sa = [slice(None)] * a.ndim
        sa[dim] = slice(-extent, None)
        sb = [slice(None)] * b.ndim
        sb[dim] = slice(0, extent)
        blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if extent < b.shape[dim]:
            rest = [slice(None)] * b.ndim
            rest[dim] = slice(extent, None)
            return torch.cat([blended, b[tuple(rest)]], dim=dim)
        return blended

    def _finalize(self, part: torch.Tensor) -> torch.Tensor:
        # decoder heads emit normalized pixels (imagenet mean/std); the H3 stats belong to latents
        mean = self.w.pixel_mean.to(part.device, torch.float32).view(1, 3, 1, 1, 1)
        std = self.w.pixel_std.to(part.device, torch.float32).view(1, 3, 1, 1, 1)
        return (part.float() * std + mean).clamp_(0.0, 1.0)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        mean = self.w.latents_mean.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
        std = self.w.latents_std.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
        return z * std + mean

    def decode(self, z: torch.Tensor, out_device="cpu", progress=None) -> torch.Tensor:
        """[B,24,T_lat,H,W] sampler latents -> [B,3,frames,H*16,W*16] float32 in [0,1] on `out_device`."""
        z = self.denormalize(z)
        frames = self.output_frames(z.shape[2])
        pad_tokens, num_chunks = self._chunk_plan(z.shape[2])
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        b, _, _, h, wd = z.shape
        out = torch.empty(b, 3, frames, h * self.vae_ratio, wd * self.vae_ratio,
                          dtype=torch.float32, device=out_device)
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        write_pos = 0
        dec_overlap = None

        def write_part(part):
            nonlocal write_pos
            if part.shape[2] <= 0:
                return
            part = self._finalize(part)
            n = min(part.shape[2], max(0, frames - write_pos))
            if n > 0:
                out[:, :, write_pos:write_pos + n] = part[:, :, :n].to(out_device)
                write_pos += n

        for i in range(num_chunks):
            t_start = i * self.tokens_chunk_size
            t_end = t_start + self.tokens_chunk_size + self.token_overlap
            clip = z[:, :, t_start:t_end]
            clip_dec = self.decode_latent_tiled(clip)
            for j in range(split_count):
                f_start = j * chunk_dec
                f_end = min(f_start + chunk_dec, clip_dec.shape[2])
                part = clip_dec[:, :, f_start:f_end]
                part = part[:, :, self.frame_pre_padding:]
                if j == 0:
                    if dec_overlap is not None:
                        part = self._blend(dec_overlap, part, self.frame_overlap, dim=-3)
                        dec_overlap = None
                    write_part(part)
                else:
                    dec_overlap = part.contiguous()
            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None
            del clip_dec, clip
            if progress:
                progress(i + 1, num_chunks)
        return out


# ------------------------------------------------------------------ encoder (first-frame conditioning)


class VaeEncoder:
    """Causal-conv VAE encoder: 3-channel pixels -> 24-channel normalized latents.

    Mirrors comfy/ldm/minimax/vae.py EncoderFCN3D with the shipped HP18 config:
    ch=128, ch_mult=(1,2,2,4,4,8), space_down=(2,2,2,2,1,1), time_down=(1,2,2,1,1,1),
    2 res blocks per level, GroupNorm(32) computed per frame (temporal-isolated),
    reflect spatial padding and zero (front-only) temporal padding.
    """

    def __init__(self, weights, device="cuda", dtype=torch.float16, clip_length=17, token_drop=3):
        self.w = weights
        self.device = device
        self.dtype = dtype
        self.clip_length = clip_length
        self.token_drop = token_drop
        self.ch_mult = (1, 2, 2, 4, 4, 8)
        self.space_down = (2, 2, 2, 2, 1, 1)
        self.time_down = (1, 2, 2, 1, 1, 1)
        self.blocks = 2

    # -- conventions

    @staticmethod
    def _norm(x, key, eps=1e-6):
        b, c, t, h, w = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        y = F.group_norm(y, 32, eps=eps)
        return y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)

    def _norm_affine(self, x, key):
        y = self._norm(x, key)
        w = self.w.w[key + ".weight"].to(y.dtype).view(1, -1, 1, 1, 1)
        b = self.w.w[key + ".bias"].to(y.dtype).view(1, -1, 1, 1, 1)
        return y * w + b

    def _conv(self, x, key, stride=(1, 1, 1), pad=(1, 1, 1), spatial_pad=None, residual=None):
        """Causal 3D conv: reflect spatial pad, zeros in front of the time axis."""
        pad_t, pad_h, pad_w = pad
        sp = spatial_pad if spatial_pad is not None else (pad_w, pad_w, pad_h, pad_h)
        if any(sp):
            x = F.pad(x, (*sp, 0, 0), mode="reflect")
        front = 0 if x.shape[2] == 1 else pad_t * 2
        if front:
            x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")
        w = self.w.w[key + ".weight"].to(x.dtype)
        if x.shape[2] == 1 and pad_t:
            # single frame: truncate the temporal taps instead of convolving zero frames
            # (comfy CausalConv3d autopad="causal_zero")
            w = w[:, :, -1:]
        b = self.w.w.get(key + ".bias")
        b = b.to(x.dtype) if b is not None else None
        y = F.conv3d(x, w, b, stride=stride)
        if residual is not None:
            y = y + residual
        return y

    def _resblock(self, x, prefix, out_ch, in_ch):
        h = F.silu(self._norm_affine(x, prefix + ".norm1"))
        h = self._conv(h, prefix + ".conv1")
        if in_ch != out_ch:
            x = self._conv(x, prefix + ".nin_shortcut", pad=(0, 0, 0), spatial_pad=(0, 0, 0, 0))
        h = F.silu(self._norm_affine(h, prefix + ".norm2"))
        return self._conv(h, prefix + ".conv2", residual=x)

    # -- forward

    def encode_clip(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels [B,3,T,H,W] in [0,1] -> latents [B,24,T',H/16,W/16] (normalized)."""
        # the encoder consumes [-1,1] pixels: map to [0,1] first, then the ImageNet statistics
        # (comfy MiniMaxH3VideoVAE._normalize_pixels: x.add(1).mul_(0.5).sub_(mean).div_(std))
        x = (pixels.to(self.dtype) + 1.0) * 0.5
        mean = self.w.pixel_mean.to(x.device, x.dtype).view(1, 3, 1, 1, 1)
        std = self.w.pixel_std.to(x.device, x.dtype).view(1, 3, 1, 1, 1)
        x = (x - mean) / std
        base = 128
        x = self._conv(x, "encoder.conv_in")
        for lvl in range(len(self.ch_mult)):
            out_ch = base * self.ch_mult[lvl]
            for i in range(self.blocks):
                prefix = f"encoder.down.{lvl}.block.{i}"
                in_ch = base * (self.ch_mult[lvl - 1] if lvl else 1) if i == 0 else out_ch
                x = self._resblock(x, prefix, out_ch, in_ch)
            if self.space_down[lvl] * self.time_down[lvl] > 1:
                x = self._conv(x, f"encoder.down.{lvl}.downsample.conv", pad=(1, 0, 0),
                               stride=(self.time_down[lvl], self.space_down[lvl], self.space_down[lvl]),
                               spatial_pad=(0, 1, 0, 1))
        x = F.silu(self._norm_affine(x, "encoder.norm_out"))
        x = self._conv(x, "encoder.conv_out")
        # the released encoder is double_z (48 channels) and quant_conv is applied to the moments
        # quant_conv is also 1x1x1: matmul, same reason as post_quant
        qw = self.w.w["quant_conv.weight"].to(device=x.device, dtype=x.dtype).reshape(48, -1)
        b, c, t, h, wd = x.shape
        flat = x.permute(0, 2, 3, 4, 1).reshape(-1, c)
        x = (flat @ qw.t()).reshape(b, t, h, wd, -1).permute(0, 4, 1, 2, 3).contiguous()
        qb = self.w.w.get("quant_conv.bias")
        if qb is not None:
            x = x + qb.to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        x, _ = x.chunk(2, dim=1)
        m = self.w.latents_mean.to(x.device, x.dtype).view(1, -1, 1, 1, 1)
        s = self.w.latents_std.to(x.device, x.dtype).view(1, -1, 1, 1, 1)
        return (x - m) / s

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels [B,3,T,H,W] -> latents on the model grid (clip chunks + token drop)."""
        b, _, t, _, _ = pixels.shape
        if t == 1:
            return self.encode_clip(pixels)[:, :, -1:, :, :]
        parts = []
        for i in range(math.ceil(t / self.clip_length)):
            chunk = pixels[:, :, i * self.clip_length:(i + 1) * self.clip_length]
            if chunk.shape[2] < self.clip_length:
                chunk = torch.cat([chunk, chunk[:, :, -1:].repeat(1, 1, self.clip_length - chunk.shape[2], 1, 1)], dim=2)
            parts.append(self.encode_clip(chunk))
        z = torch.cat(parts, dim=2)
        if self.token_drop:
            z = z[:, :, :-self.token_drop]
        return z
