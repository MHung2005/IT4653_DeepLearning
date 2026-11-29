"""Activation statistics, channel energy and frequency measures for captured feature maps."""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


def tensor_stats(t: torch.Tensor) -> Dict[str, float]:
    """Mean/Std/Min/Max plus exact-zero and negative fractions of a tensor."""
    t = t.detach().float()
    return {
        "mean": t.mean().item(),
        "std": t.std(unbiased=False).item(),
        "min": t.min().item(),
        "max": t.max().item(),
        "abs_mean": t.abs().mean().item(),
        "zero_frac": (t == 0).float().mean().item(),
        "neg_frac": (t < 0).float().mean().item(),
        "numel": float(t.numel()),
    }


class ActivationStatsAccumulator:
    """Streaming statistics over many forward calls plus a random value sample for histograms."""

    def __init__(self, sample_per_call: int = 4096, generator: Optional[torch.Generator] = None):
        self.sample_per_call = sample_per_call
        self.generator = generator
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.abs_sum = 0.0
        self.zeros = 0
        self.negatives = 0
        self.min = float("inf")
        self.max = float("-inf")
        self.shape: Optional[tuple] = None
        self._samples: List[torch.Tensor] = []

    def update(self, t: torch.Tensor) -> None:
        t = t.float()
        self.shape = tuple(t.shape)
        flat = t.reshape(-1)
        self.count += flat.numel()
        self.sum += flat.sum().item()
        self.sumsq += (flat * flat).sum().item()
        self.abs_sum += flat.abs().sum().item()
        self.zeros += int((flat == 0).sum().item())
        self.negatives += int((flat < 0).sum().item())
        self.min = min(self.min, flat.min().item())
        self.max = max(self.max, flat.max().item())
        k = min(self.sample_per_call, flat.numel())
        idx = torch.randint(0, flat.numel(), (k,), generator=self.generator)
        self._samples.append(flat.cpu()[idx])

    @property
    def samples(self) -> torch.Tensor:
        return torch.cat(self._samples) if self._samples else torch.empty(0)

    def summary(self) -> Dict[str, float]:
        mean = self.sum / self.count
        var = max(self.sumsq / self.count - mean * mean, 0.0)
        return {
            "mean": mean,
            "std": var ** 0.5,
            "min": self.min,
            "max": self.max,
            "abs_mean": self.abs_sum / self.count,
            "zero_frac": self.zeros / self.count,
            "neg_frac": self.negatives / self.count,
            "numel": float(self.count),
        }


def channel_rms(feat: torch.Tensor) -> torch.Tensor:
    """Per-channel energy of a (C, H, W) map: L2 norm / sqrt(H*W), comparable across resolutions."""
    assert feat.ndim == 3, f"Expected (C, H, W), got {tuple(feat.shape)}"
    return feat.float().pow(2).mean(dim=(1, 2)).sqrt()


def top_k_channels(feat: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k channels with highest RMS energy (descending)."""
    energy = channel_rms(feat)
    return torch.argsort(energy, descending=True)[: min(k, energy.numel())]


def spatial_summary(feat: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Channel-collapsed maps of |activation|: mean and max over C, each (H, W)."""
    a = feat.float().abs()
    return {"mean": a.mean(dim=0), "max": a.amax(dim=0)}


def resize_map(m: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinearly resize an (H, W) map to (size, size)."""
    if m.shape[-1] == size and m.shape[-2] == size:
        return m
    return F.interpolate(m[None, None].float(), size=(size, size), mode="bilinear", align_corners=False)[0, 0]


def high_frequency_ratio(feat: torch.Tensor, cutoff: float = 0.25) -> float:
    """Fraction of spectral energy above ``cutoff`` x Nyquist (radial), averaged over channels.

    Each channel's spatial mean is removed first so the DC term does not dominate.
    """
    x = feat.float()
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    power = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1)).abs().pow(2)
    h, w = x.shape[-2:]
    fy = torch.linspace(-1.0, 1.0, h).view(h, 1)
    fx = torch.linspace(-1.0, 1.0, w).view(1, w)
    radius = torch.sqrt(fy ** 2 + fx ** 2)
    total = power.sum(dim=(-2, -1)).clamp_min(1e-12)
    high = (power * (radius > cutoff)).sum(dim=(-2, -1))
    return (high / total).mean().item()


# --------------------------------------------------------------------------------------
# SwinIR window attention
# --------------------------------------------------------------------------------------

def query_attention_map(
    attn: torch.Tensor,
    query_yx: tuple,
    height: int,
    width: int,
    window_size: int,
    shift_size: int,
    batch_index: int = 0,
) -> torch.Tensor:
    """Attention of one query pixel over its window, placed back in image coordinates.

    ``attn`` is the captured softmax output (num_windows * B, heads, N, N). For shifted
    blocks the cyclic shift ``torch.roll(x, -shift)`` is undone so the map lines up with
    the input image. Returns (heads, height, width), zero outside the query's window.
    """
    ws = window_size
    n_wh, n_ww = height // ws, width // ws
    qy, qx = int(query_yx[0]), int(query_yx[1])
    # Position of the query inside the shifted frame: shifted[i] = x[i + s].
    sy, sx = (qy - shift_size) % height, (qx - shift_size) % width
    win = batch_index * n_wh * n_ww + (sy // ws) * n_ww + (sx // ws)
    token = (sy % ws) * ws + (sx % ws)
    weights = attn[win, :, token, :]  # (heads, N)

    heads = weights.shape[0]
    out = torch.zeros(heads, height, width, dtype=weights.dtype)
    m = torch.arange(ws * ws)
    ys = ((sy // ws) * ws + m // ws + shift_size) % height
    xs = ((sx // ws) * ws + m % ws + shift_size) % width
    out[:, ys, xs] = weights
    return out


def attention_entropy(attn: torch.Tensor) -> torch.Tensor:
    """Mean entropy (nats) of attention rows, per head. Max is log(N) for uniform attention."""
    p = attn.float().clamp_min(1e-12)
    return -(p * p.log()).sum(dim=-1).mean(dim=(0, 2))


def attention_mean_distance(attn: torch.Tensor, window_size: int) -> torch.Tensor:
    """Attention-weighted mean query-key distance in pixels (inside the window), per head."""
    ws = window_size
    idx = torch.arange(ws * ws)
    coords = torch.stack([idx // ws, idx % ws], dim=-1).float()
    dist = torch.cdist(coords, coords)  # (N, N)
    return (attn.float() * dist).sum(dim=-1).mean(dim=(0, 2))
