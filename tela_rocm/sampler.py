"""ComfyUI-exact `simple` sigma grid + `res_multistep` sampler for MiniMax-H3 flow matching.

The H3 heads predict a velocity whose sign is already folded in (see dit.Dit.forward): the DiT
returns `v_out = -raw_head`, and ComfyUI's CONST/FLOW `calculate_denoised` is
`x - v_out * sigma`, i.e. `denoised = x + sigma * raw_head`.  `eta=0` means the ancestral
branch never fires, so `sigma_up` is always 0 and no noise is re-injected.
"""
from __future__ import annotations

import math

import torch


def simple_sigmas(steps: int, shift: float = 12.0, multiplier: int = 1000) -> list[float]:
    """ModelSamplingDiscreteFlow.sigmas + comfy.samplers.simple_scheduler."""
    u = torch.arange(1, multiplier + 1, dtype=torch.float64) / multiplier
    sig = shift * u / (1.0 + (shift - 1.0) * u)
    ss = len(sig) / steps
    out = [float(sig[-(1 + int(x * ss))]) for x in range(steps)]
    out.append(0.0)
    return out


def _phi1(t: float) -> float:
    return math.expm1(t) / t


def _phi2(t: float) -> float:
    return (_phi1(t) - 1.0) / t


@torch.no_grad()
def res_multistep(step_fn, x_v: torch.Tensor, x_a: torch.Tensor, sigmas: list[float],
                  progress=None):
    """step_fn(x_v, x_a, sigma) -> (denoised_v, denoised_a), both x0 predictions."""
    old_denoised_v = old_denoised_a = None
    old_sigma_down = None
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]
        denoised_v, denoised_a = step_fn(x_v, x_a, sigma)
        if sigma_next == 0.0 or old_denoised_v is None:
            dt = sigma_next - sigma
            x_v = x_v + (x_v - denoised_v) / sigma * dt
            x_a = x_a + (x_a - denoised_a) / sigma * dt
        else:
            t = -math.log(sigma)
            t_old = -math.log(old_sigma_down)
            t_next = -math.log(sigma_next)
            t_prev = -math.log(sigmas[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1, phi2 = _phi1(-h), _phi2(-h)
            b1 = phi1 - phi2 / c2
            b2 = phi2 / c2
            decay = math.exp(-h)
            x_v = decay * x_v + h * (b1 * denoised_v + b2 * old_denoised_v)
            x_a = decay * x_a + h * (b1 * denoised_a + b2 * old_denoised_a)
        old_denoised_v, old_denoised_a = denoised_v, denoised_a
        old_sigma_down = sigma_next
        if progress:
            progress(i + 1, len(sigmas) - 1, sigma)
    return x_v, x_a
