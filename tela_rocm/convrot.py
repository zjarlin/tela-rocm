"""Tela ConvRot INT8 weight format helpers (torch/ROCm)."""
import torch

GROUP = 256

def hadamard256(device="cpu", dtype=torch.float64):
    """ConvRot's 256-wide orthogonal rotation: 4th Kronecker power of H4/2 (symmetric, orthogonal, H·H=I)."""
    h4 = torch.tensor([[1, 1, 1, -1],
                       [1, 1, -1, 1],
                       [1, -1, 1, 1],
                       [-1, 1, 1, 1]], dtype=dtype) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h.to(device)

def dequant_int8_convrot(codes: torch.Tensor, scale: torch.Tensor, rotate_back=True) -> torch.Tensor:
    """(N,K) int8 codes + (N,) f32 scale -> (N,K) float32 dense weight.

    The stored rows are W·H per 256-wide group of K (activations are rotated the same way at run time).
    Pass rotate_back=False to keep the rotated form (then rotate activations instead).
    """
    n, k = codes.shape
    w = codes.float() * scale.float().view(n, 1)
    if rotate_back and k % GROUP == 0:
        h = hadamard256(codes.device, torch.float64).to(torch.float32)
        w = (w.view(n, k // GROUP, GROUP).double() @ h.double()).view(n, k).float()
    return w

def rotate_activations(x: torch.Tensor) -> torch.Tensor:
    """Rotate the K axis of activations by the same 256-wide Hadamard: x·H, so (x·H)(W·H)^T == x W^T."""
    m, k = x.shape
    h = hadamard256(x.device, torch.float64).to(torch.float32)
    return (x.view(m, k // GROUP, GROUP).double() @ h.double()).view(m, k).float()

def quantize_int8_convrot(w: torch.Tensor, rotate=True):
    """(N,K) float -> ConvRot int8 codes + per-row scale (tensorwise, like the shipped checkpoints)."""
    n, k = w.shape
    wd = w.double()
    if rotate and k % GROUP == 0:
        h = hadamard256(w.device)
        wd = (wd.view(n, k // GROUP, GROUP) @ h).view(n, k)
    scale = wd.abs().amax(dim=1) / 127.0
    scale = scale.clamp_min(1e-30)
    codes = (wd / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale.float()
