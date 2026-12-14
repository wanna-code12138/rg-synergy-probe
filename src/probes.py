"""SNR noise injection and uniform multi-bit quantization probes for tensors and LLMs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .info_theory import standardize


def inject_snr_noise(
    X: np.ndarray,
    snr_db: float | None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Standardize X (T, D) and add explicit isotropic Gaussian noise at `snr_db`."""
    Z = standardize(X)
    if snr_db is None or not np.isfinite(snr_db):
        return Z
    if rng is None:
        rng = np.random.default_rng(0)
    sigma = 10.0 ** (-float(snr_db) / 20.0)
    return Z + rng.normal(0.0, sigma, size=Z.shape)


def uniform_quantize_array(
    arr: np.ndarray,
    num_bits: int,
    group_size: int = 64,
) -> np.ndarray:
    """Asymmetric per-group uniform fake quantization on a 2D numpy array along last dim."""
    x = np.asarray(arr, dtype=np.float64)
    if num_bits >= 16:
        return x.copy()
    orig_shape = x.shape
    last = orig_shape[-1]
    pad = (group_size - (last % group_size)) % group_size
    x2 = x.reshape(-1, last)
    if pad > 0:
        x2 = np.pad(x2, ((0, 0), (0, pad)), mode="constant", constant_values=0.0)
    n_rows, padded = x2.shape
    xg = x2.reshape(n_rows, padded // group_size, group_size)

    qmax = float((1 << num_bits) - 1)
    vmin = xg.min(axis=-1, keepdims=True)
    vmax = xg.max(axis=-1, keepdims=True)
    scale = np.maximum((vmax - vmin) / qmax, 1e-12)
    q = np.round((xg - vmin) / scale)
    q = np.clip(q, 0.0, qmax)
    deq = q * scale + vmin
    out = deq.reshape(n_rows, padded)[:, :last]
    return out.reshape(orig_shape)


def uniform_quantize_tensor(
    t: torch.Tensor,
    num_bits: int,
    group_size: int = 64,
) -> torch.Tensor:
    """Vectorized asymmetric per-group uniform RTN fake quantization on PyTorch tensor."""
    if num_bits >= 16:
        return t
    orig_dtype = t.dtype
    orig_shape = t.shape
    last = orig_shape[-1]
    pad = (group_size - (last % group_size)) % group_size
    x = t.float().reshape(-1, last)
    if pad > 0:
        x = torch.nn.functional.pad(x, (0, pad), value=0.0)
    n_rows, padded = x.shape
    xg = x.view(n_rows, padded // group_size, group_size)

    qmax = float((1 << num_bits) - 1)
    vmin = xg.amin(dim=-1, keepdim=True)
    vmax = xg.amax(dim=-1, keepdim=True)
    scale = torch.clamp((vmax - vmin) / qmax, min=1e-12)
    q = torch.clamp(torch.round((xg - vmin) / scale), 0.0, qmax)
    deq = (q * scale + vmin).view(n_rows, padded)[:, :last]
    return deq.reshape(orig_shape).to(orig_dtype)


def _is_quantizable_layer(module: nn.Module) -> bool:
    """Return True for nn.Linear or HuggingFace Conv1D (used in GPT-2)."""
    if isinstance(module, nn.Linear):
        return True
    return module.__class__.__name__ == "Conv1D" and hasattr(module, "weight")


def snapshot_linear_weights(
    model: nn.Module,
    skip_names: tuple[str, ...] = ("lm_head", "embed", "wte", "wpe", "visual", "vision"),
) -> dict[str, torch.Tensor]:
    """Store CPU clones of all qualifying linear/Conv1D weights before quantization sweeps."""
    saved: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if not _is_quantizable_layer(mod):
            continue
        lname = name.lower()
        if any(s in lname for s in skip_names):
            continue
        saved[name] = mod.weight.detach().cpu().clone()
    return saved


@torch.no_grad()
def apply_weight_quantization(
    model: nn.Module,
    orig_weights: dict[str, torch.Tensor],
    num_bits: int,
    group_size: int = 64,
) -> int:
    """Restore original weights then apply in-place uniform group quantization at `num_bits`."""
    count = 0
    for name, mod in model.named_modules():
        if name not in orig_weights:
            continue
        w_orig = orig_weights[name].to(device=mod.weight.device, dtype=mod.weight.dtype)
        if num_bits >= 16:
            mod.weight.copy_(w_orig)
        else:
            # For GPT-2 Conv1D, weight shape is (in_features, out_features); quantize along input dim (axis 0)
            if mod.__class__.__name__ == "Conv1D":
                q_t = uniform_quantize_tensor(w_orig.t().contiguous(), num_bits=num_bits, group_size=group_size).t()
                mod.weight.copy_(q_t)
            else:
                mod.weight.copy_(uniform_quantize_tensor(w_orig, num_bits=num_bits, group_size=group_size))
        count += 1
    return count
