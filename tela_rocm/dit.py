"""MiniMax-H3 audio-video DiT (50 blocks) on torch/ROCm.

Mirrors comfy/ldm/minimax/model.py (the reference implementation) with the ConvRot INT8 GEMMs
running through torch._int_mm.  Everything else is plain torch so the board's ROCm stack does the
work; no hand-written kernels are involved.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    from .weights import (AUDIO_CHANNELS, AUDIO_STREAMS, CURVE_DIM, DIT_BLOCKS, DIT_HEAD_DIM,
                          DIT_HEADS, DIT_HIDDEN, GROUP, Int8ConvRotLinear, int8_linear,
                          rotate_activations, quantize_rows)
except ImportError:
    from weights import (AUDIO_CHANNELS, AUDIO_STREAMS, CURVE_DIM, DIT_BLOCKS, DIT_HEAD_DIM,
                         DIT_HEADS, DIT_HIDDEN, GROUP, Int8ConvRotLinear, int8_linear,
                         rotate_activations, quantize_rows)

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
EPS = 1e-5


def time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def pdd_grid(n: int, flow_shift: float):
    return [time_shift_sigma(k / n, 1.0, flow_shift) for k in range(n, -1, -1)]


# ------------------------------------------------------------------ patch/audio packing


def patchify_video(latent: torch.Tensor, pt=1, ph=2, pw=2) -> torch.Tensor:
    b, c, t_full, h_full, w_full = latent.shape
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows: torch.Tensor, t: int, h: int, w: int, c: int = 24, pt=1, ph=2, pw=2):
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows: torch.Tensor, ch: int = 2) -> torch.Tensor:
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


# ------------------------------------------------------------------ position grid


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h: int, w: int):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n: int):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _audio_grid(cursor: float, t: int, w_low: float, w_high: float) -> torch.Tensor:
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt: int, frame: torch.Tensor, cursor: float) -> torch.Tensor:
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}


class PackedLayout:
    """Static packed sequence for one (text, video, audio, conditioning) signature."""

    def __init__(self, text_len: int, latent_t: int, latent_h: int, latent_w: int, audio_t: int,
                 keyframes=None, refs=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]
        segments = [("text", text_len)]
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]
        img_pos, img_update = [], []
        audio_pos = [torch.zeros(0, dtype=torch.long)]
        audio_update = [torch.zeros(0, dtype=torch.bool)]
        row = text_len
        target_w = (float(w_grid[0]), float(w_grid[-1]))
        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                vlat = kf.get("latent")
                if vlat is not None:
                    vt = vlat.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                alat = kf.get("audio_latent")
                if alat is not None:
                    rt = alat.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    gg = torch.empty(n, 3, dtype=torch.float64)
                    gg[:, 0] = cursor
                    gg[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(gg)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        if audio_t:
            segments.append(("audio", audio_t * 2))
            pos.append(_audio_grid(cursor, audio_t, *target_w))
            audio_pos.append(torch.arange(row, row + audio_t * 2))
            audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
            row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        seg_abs, off = [], 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs


def _ref_t_span(blk):
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def mask_row_values(mask: torch.Tensor, latent_t: int, lat_h: int, lat_w: int):
    m = F.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


# ------------------------------------------------------------------ model


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


def rope_angles(positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """[S,3] f64 -> [S,48] f32 angles (t,h,w stacked)."""
    pos = positions.to(device=inv_freq.device, dtype=torch.float32)
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    return torch.cat((t_f, h_f, w_f), dim=-1)


def rotate_half_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot: int) -> torch.Tensor:
    """Split-half rotation on the first `rot` dims of the last axis."""
    half = rot // 2
    a, b, rest = x[..., :half], x[..., half:rot], x[..., rot:]
    return torch.cat((a * cos - b * sin, a * sin + b * cos, rest), dim=-1)


class Dit:
    def __init__(self, weights, device="cuda", dtype=torch.bfloat16, shift_video=12.0, shift_audio=3.0):
        self.w = weights
        self.device = device
        self.dtype = dtype
        self.shift_video = shift_video
        self.shift_audio = shift_audio

    # -- text conditioning (run once per prompt)

    def preprocess_text(self, text_states: torch.Tensor) -> torch.Tensor:
        w = self.w
        if text_states.shape[-1] != DIT_HIDDEN:
            x = text_states[0].to(self.dtype)
            x = F.linear(x, w.cond_w, w.cond_b)
        else:
            return text_states
        for blk in w.refiner:
            h = rmsnorm(x, blk["norm1"])
            q, k, v = F.linear(h, blk["qkv"]).view(x.shape[0], 3, DIT_HEADS, DIT_HEAD_DIM).unbind(1)
            q = rmsnorm(q, blk["q_norm"])
            k = rmsnorm(k, blk["k_norm"])
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k, v).squeeze(0).transpose(0, 1).reshape(x.shape[0], -1)
            x = x + F.linear(out, blk["out"])
            h = rmsnorm(x, blk["norm2"])
            gate, up = F.linear(h, blk["fc1"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, blk["fc2"])
        x = rmsnorm(x, w.refiner_final_norm)
        return x.unsqueeze(0)

    # -- embeddings

    def _time_embedding(self, unique_t, dtype):
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=self.device)
        table = self.w.adaln_t_table
        pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))

    def _embed_and_pack(self, video_x, audio_x, text_states, layout, payload):
        w = self.w
        dtype = self.dtype
        img_update = layout.img_update.to(self.device)
        audio_update = layout.audio_update.to(self.device)
        video_rows = patchify_video(video_x.to(torch.float32))
        cond_video = self._cond_video_rows(payload)
        if cond_video is not None:
            all_v = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=self.device)
            all_v[~img_update] = cond_video
            all_v[img_update] = video_rows
        else:
            all_v = video_rows
        video_embed = F.linear(all_v, w.video_patch_w, w.video_patch_b).to(dtype)

        if audio_x is not None:
            audio_rows = pack_audio(audio_x.to(torch.float32))
            cond_audio = self._cond_audio_rows(payload)
            if cond_audio is not None:
                all_a = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=self.device)
                all_a[~audio_update] = cond_audio
                all_a[audio_update] = audio_rows
            else:
                all_a = audio_rows
            audio_embed = F.linear(all_a, w.audio_patch_w, w.audio_patch_b).to(dtype)
        else:
            audio_embed = None

        h = torch.empty(layout.seq_len, DIT_HIDDEN, dtype=dtype, device=self.device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states[0]
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def _cond_video_rows(self, payload):
        rows = []
        aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
        seed = int(payload.get("seed", 0))
        for z in payload.get("cond_video_latents", []):
            r = patchify_video(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(self.device))
        return torch.cat(rows, dim=0) if rows else None

    def _cond_audio_rows(self, payload):
        rows = []
        aug = payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)
        seed = int(payload.get("seed", 0)) + 1
        for z in payload.get("cond_audio_latents", []):
            r = pack_audio(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(self.device))
        return torch.cat(rows, dim=0) if rows else None

    # -- blocks

    def _attn(self, x, blk, cos, sin):
        q, k, v = int8_linear(x, blk["qkv"]).split(DIT_HEADS * DIT_HEAD_DIM, dim=-1)
        s = x.shape[0]
        q = q.view(s, DIT_HEADS, DIT_HEAD_DIM)
        k = k.view(s, DIT_HEADS, DIT_HEAD_DIM)
        v = v.view(s, DIT_HEADS, DIT_HEAD_DIM)
        q = rotate_half_split(rmsnorm(q, blk["q_norm"]).to(self.dtype), cos, sin, 96)
        k = rotate_half_split(rmsnorm(k, blk["k_norm"]).to(self.dtype), cos, sin, 96)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        ).squeeze(0).transpose(0, 1).reshape(s, -1)
        return int8_linear(out.contiguous(), blk["out"])

    def _run_blocks(self, h, t_emb, mod_segments, angles):
        cos = torch.cos(angles).to(self.dtype).unsqueeze(1)   # [S,1,48]
        sin = torch.sin(angles).to(self.dtype).unsqueeze(1)
        for i, blk in enumerate(self.w.blocks):
            ada = t_emb @ blk["adaln_w"].T + blk["adaln_b"]   # [M*3, 6H]
            ada = ada.view(t_emb.shape[0] * 3, 6 * DIT_HIDDEN)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada.chunk(6, dim=-1)
            h1 = self._mod_scale_shift(rmsnorm(h, blk["norm1"]), shift_msa, scale_msa, mod_segments)
            attn = self._attn(h1, blk, cos, sin)
            h = self._mod_gate(h, gate_msa, attn, mod_segments)
            h2 = self._mod_scale_shift(rmsnorm(h, blk["norm2"]), shift_mlp, scale_mlp, mod_segments)
            gate, up = int8_linear(h2, blk["fc1"]).chunk(2, dim=-1)
            mlp = int8_linear(F.silu(gate) * up, blk["fc2"])
            h = self._mod_gate(h, gate_mlp, mlp, mod_segments)
        return h

    @staticmethod
    def _mod_scale_shift(h, shift, scale, segments):
        for a, b, row in segments:
            if isinstance(row, torch.Tensor):
                s = scale[row].to(h.dtype)
                sh = shift[row].to(h.dtype)
            else:
                s = scale[row].to(h.dtype)
                sh = shift[row].to(h.dtype)
            h[a:b] = h[a:b] * (1.0 + s) + sh
        return h

    @staticmethod
    def _mod_gate(x, gate, other, segments):
        for a, b, row in segments:
            g = gate[row].to(x.dtype)
            x[a:b] = x[a:b] + other[a:b] * g
        return x

    # -- forward

    def forward(self, video_x, audio_x, text_states, sigma, payload=None, layout=None):
        payload = payload or {}
        dtype = self.dtype
        scale = float(payload.get("audio_scale", 1.0))
        audio_src = audio_x
        if scale != 1.0 and audio_x is not None:
            sigma_v = max(float(sigma), 1e-6)
            sigma_a = time_shift_sigma(sigma_v, self.shift_video, self.shift_audio)
            carry = sigma_a / sigma_v
            audio_x = audio_src * carry

        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        latent_t, lat_h, lat_w = orig_t, orig_h, orig_w
        audio_t = audio_x.shape[-1] if audio_x is not None else 0
        text_len = text_states.shape[1]
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"), refs=payload.get("refs"))

        sigma_v = max(float(sigma), 1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, self.shift_video, self.shift_audio))
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}

        video_rows_t = None
        denoise_mask = payload.get("denoise_mask")
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t

        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                          | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        def rows_to_mod_index(rows_t):
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_segments.append((a + run_start, a + i, row_base + int(tags[run_start])))
                        run_start = i
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(video_x, audio_x, text_states, layout, payload)
        t_emb = self._time_embedding(unique_t, dtype)
        angles = rope_angles(layout.position_ids, self.w.inv_freq).to(self.device)
        h = self._run_blocks(h, t_emb, mod_segments, angles)

        # final layer for the two target streams
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next((s for s in layout.segments if s[2] == "audio"), (0, 0, "audio"))
        fshift, fscale = self._final_mod(t_emb, t_row, seg_t, video_rows_t)
        hv = rmsnorm(h[va:vb], self.w.final_norm) * (1.0 + fscale) + fshift
        vel_v = hv.float() @ self.w.video_out_w.T + self.w.video_out_b
        video_out = unpatchify_video(vel_v, latent_t, lat_h // 2, lat_w // 2, 24)
        out_v = video_out[:, :, :orig_t, :orig_h, :orig_w].to(video_x.dtype)

        if audio_t:
            ashift, ascale = self._final_mod_audio(t_emb, t_row, seg_t)
            ha = rmsnorm(h[aa:ab], self.w.final_norm) * (1.0 + ascale) + ashift
            vel_a = ha.float() @ self.w.audio_out_w.T + self.w.audio_out_b
            out_a = unpack_audio(vel_a).to(audio_x.dtype)
        else:
            out_a = None

        v_out = -out_v
        if out_a is None:
            return [v_out]
        out_a = -out_a
        if scale != 1.0:
            out_a = ((1.0 - scale) * (audio_src * float(carry))
                     + (1.0 + (scale - 1.0) * float(sigma_a)) * out_a)
        return [v_out, out_a]

    def _final_mod(self, t_emb, t_row, seg_t, video_rows_t):
        # the final adaln has modalities=1, so its row index is the raw timestep row (no *3 / tag)
        ada = t_emb @ self.w.final_adaln_w.T + self.w.final_adaln_b
        if video_rows_t is not None:
            levels = video_rows_t.unique()
            base = torch.tensor([t_row[v] for v in levels.tolist()], dtype=torch.long,
                                device=video_rows_t.device)
            rows = base[torch.searchsorted(levels, video_rows_t)]
            sel = ada[rows]
            return sel[:, :DIT_HIDDEN], sel[:, DIT_HIDDEN:]
        row = t_row[seg_t["video"]]
        return ada[row, :DIT_HIDDEN], ada[row, DIT_HIDDEN:]

    def _final_mod_audio(self, t_emb, t_row, seg_t):
        ada = t_emb @ self.w.final_adaln_w.T + self.w.final_adaln_b
        row = t_row[seg_t["audio"]]
        return ada[row, :DIT_HIDDEN], ada[row, DIT_HIDDEN:]
