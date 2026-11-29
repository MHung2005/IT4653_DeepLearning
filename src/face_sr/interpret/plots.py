"""Matplotlib figures for layer inspection. Every figure can be saved at 300 dpi for the report."""

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from face_sr.interpret.stats import (
    channel_rms,
    high_frequency_ratio,
    query_attention_map,
    resize_map,
    spatial_summary,
    top_k_channels,
)

FEATURE_CMAP = "RdBu_r"  # signed features: blue < 0 < red
HEAT_CMAP = "inferno"


def save_figure(fig: plt.Figure, out_dir: Path, index: int, name: str, dpi: int = 300) -> Path:
    """Save as ``NN_name.png`` with dpi=300 and tight bounding box; returns the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{index:02d}_{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def to_display_image(t: torch.Tensor) -> np.ndarray:
    """(3, H, W) RGB tensor in model space ([0, 1], no mean/std) -> clamped HWC numpy."""
    return t.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()


def _signed_norm(values: torch.Tensor) -> TwoSlopeNorm:
    vmax = float(values.abs().max().clamp_min(1e-8))
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def plot_sr_overview(lr, bicubic, sr, hr, residual_pred, title: str) -> plt.Figure:
    """LR / bicubic / SR / HR and predicted residual vs. true residual (HR - bicubic)."""
    residual_true = hr - bicubic
    res_pred = residual_pred.mean(dim=0)
    res_true = residual_true.mean(dim=0)
    norm = _signed_norm(torch.stack([res_pred, res_true]))

    fig, axes = plt.subplots(1, 6, figsize=(21, 4))
    panels = [(lr, "LR 64x64 (Track A)"), (bicubic, "Bicubic 256"), (sr, "SR (clamped)"), (hr, "HR 256")]
    for ax, (img, name) in zip(axes[:4], panels):
        ax.imshow(to_display_image(img), interpolation="nearest")
        ax.set_title(name)
    im = axes[4].imshow(res_pred.numpy(), cmap=FEATURE_CMAP, norm=norm)
    axes[4].set_title("Predicted residual (tail)")
    axes[5].imshow(res_true.numpy(), cmap=FEATURE_CMAP, norm=norm)
    axes[5].set_title("True residual HR - bicubic")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[4:].tolist(), fraction=0.025, pad=0.02, label="mean over RGB")
    fig.suptitle(title)
    return fig


def plot_topk_channels(feat: torch.Tensor, k: int, title: str, ncols: int = 8) -> plt.Figure:
    """Grid of the top-k channels by RMS energy, one shared symmetric colorbar."""
    idx = top_k_channels(feat, k)
    energy = channel_rms(feat)
    chosen = feat[idx]
    norm = _signed_norm(chosen)
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.1 * ncols, 2.2 * nrows), squeeze=False)
    im = None
    for ax in axes.flat:
        ax.axis("off")
    for ax, c, fmap in zip(axes.flat, idx.tolist(), chosen):
        im = ax.imshow(fmap.numpy(), cmap=FEATURE_CMAP, norm=norm)
        ax.set_title(f"ch {c} | rms {energy[c]:.3f}", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, label="activation")
    fig.suptitle(f"{title} - top-{len(idx)} channels by RMS ({tuple(feat.shape)})")
    return fig


def plot_spatial_overlay(feat: torch.Tensor, image: torch.Tensor, title: str, alpha: float = 0.55) -> plt.Figure:
    """Mean and max of |activation| over channels, resized to the image and overlaid on it."""
    size = image.shape[-1]
    maps = spatial_summary(feat)
    base = to_display_image(image)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for col, key in enumerate(("mean", "max")):
        m = resize_map(maps[key], size).numpy()
        im = axes[2 * col].imshow(m, cmap=HEAT_CMAP)
        axes[2 * col].set_title(f"{key} |a| over C ({maps[key].shape[-1]}px)")
        fig.colorbar(im, ax=axes[2 * col], fraction=0.046, pad=0.02)
        axes[2 * col + 1].imshow(base)
        axes[2 * col + 1].imshow(m, cmap=HEAT_CMAP, alpha=alpha)
        axes[2 * col + 1].set_title(f"{key} |a| overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    return fig


def plot_stage_progression(features: Mapping[str, torch.Tensor], image: torch.Tensor, title: str, ncols: int = 4) -> plt.Figure:
    """Mean-|a| overlay per layer from shallow to deep, annotated with high-frequency ratio."""
    size = image.shape[-1]
    base = to_display_image(image)
    n = len(features)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.8 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, feat) in zip(axes.flat, features.items()):
        m = resize_map(spatial_summary(feat)["mean"], size)
        m = (m - m.min()) / (m.max() - m.min()).clamp_min(1e-8)
        ax.imshow(base)
        ax.imshow(m.numpy(), cmap=HEAT_CMAP, alpha=0.6)
        ax.set_title(f"{label}\n{tuple(feat.shape[-3:])} | HF {high_frequency_ratio(feat):.2f}", fontsize=9)
    fig.suptitle(f"{title} (mean |a|, min-max normalised per layer; HF = high-frequency energy ratio)")
    return fig


def plot_attention_masks(masks: Mapping[str, torch.Tensor], image: torch.Tensor, title: str) -> plt.Figure:
    """FaceAttnSR sigmoid masks (1, H, W) in [0, 1], raw and overlaid; shared colour scale."""
    size = image.shape[-1]
    base = to_display_image(image)
    n = len(masks)
    fig, axes = plt.subplots(2, n, figsize=(2.8 * n, 6), squeeze=False)
    im = None
    for col, (label, m) in enumerate(masks.items()):
        mm = m[0]
        im = axes[0, col].imshow(mm.numpy(), cmap="viridis", vmin=0, vmax=1)
        axes[0, col].set_title(f"{label}\nmean {mm.mean():.3f} std {mm.std():.3f}", fontsize=8)
        axes[1, col].imshow(base)
        axes[1, col].imshow(resize_map(mm, size).numpy(), cmap="viridis", vmin=0, vmax=1, alpha=0.55)
    for ax in axes.flat:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, label="attention A in [0, 1]")
    fig.suptitle(title)
    return fig


def plot_query_attention(
    attentions: Mapping[str, Dict],
    image: torch.Tensor,
    queries: Mapping[str, tuple],
    lr_size: int,
    title: str,
) -> plt.Figure:
    """Rows = query pixels, columns = blocks; head-averaged window attention overlaid on the LR grid.

    ``attentions`` maps a label to {"attn": tensor, "spec": SwinAttentionSpec}.
    """
    size = image.shape[-1]
    base = to_display_image(image)
    scale = size / lr_size
    cols = list(attentions.items())
    fig, axes = plt.subplots(len(queries), len(cols), figsize=(2.6 * len(cols), 2.8 * len(queries)), squeeze=False)
    for r, (qname, (qy, qx)) in enumerate(queries.items()):
        for c, (label, item) in enumerate(cols):
            spec = item["spec"]
            amap = query_attention_map(item["attn"], (qy, qx), lr_size, lr_size, spec.window_size, spec.shift_size)
            m = resize_map(amap.mean(dim=0), size).numpy()
            ax = axes[r, c]
            ax.imshow(base)
            ax.imshow(np.ma.masked_where(m <= 0, m), cmap=HEAT_CMAP, alpha=0.7)
            ax.plot((qx + 0.5) * scale, (qy + 0.5) * scale, marker="+", color="cyan", markersize=10, mew=2)
            ax.axis("off")
            if r == 0:
                ax.set_title(f"{label}\nshift={spec.shift_size}", fontsize=8)
        axes[r, 0].text(-0.08, 0.5, qname, transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right")
    fig.suptitle(title)
    return fig


def plot_attention_head_metrics(entropy: np.ndarray, distance: np.ndarray, labels: Sequence[str], max_entropy: float, title: str) -> plt.Figure:
    """Heatmaps (blocks x heads) of attention entropy and mean attention distance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, 0.28 * len(labels) + 1.5)))
    for ax, data, name, cmap in (
        (axes[0], entropy / max_entropy, "normalised entropy H / log N", "magma"),
        (axes[1], distance, "mean attention distance (px)", "viridis"),
    ):
        im = ax.imshow(data, aspect="auto", cmap=cmap)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xticks(range(data.shape[1]))
        ax.set_xticklabels([f"h{h}" for h in range(data.shape[1])])
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(title)
    return fig


def plot_activation_histograms(samples: Mapping[str, torch.Tensor], title: str, ncols: int = 4, bins: int = 120) -> plt.Figure:
    n = len(samples)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, values) in zip(axes.flat, samples.items()):
        ax.axis("on")
        ax.hist(values.numpy(), bins=bins, color="#3b6ea5", log=True)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_title(label, fontsize=8)
    fig.suptitle(title + " (sampled values, log-count)")
    fig.tight_layout()
    return fig


def plot_activation_boxplot(samples: Mapping[str, torch.Tensor], title: str) -> plt.Figure:
    labels = list(samples.keys())
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(labels)), 4.5))
    ax.boxplot([v.numpy() for v in samples.values()], showfliers=False, whis=(1, 99))
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=75, fontsize=7)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("activation (whiskers = 1st/99th pct)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_depth_trends(frames: Mapping[str, "object"], title: str) -> plt.Figure:
    """Line plots of mean, std, |max| and zero/negative fraction vs. layer depth.

    ``frames`` maps a model title to a DataFrame with columns label, mean, std, max, min, zero_frac, neg_frac.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for name, df in frames.items():
        x = np.linspace(0.0, 1.0, len(df))
        axes[0].plot(x, df["mean"], marker="o", ms=3, label=name)
        axes[1].plot(x, df["std"], marker="o", ms=3, label=name)
        axes[2].plot(x, np.maximum(df["max"].abs(), df["min"].abs()), marker="o", ms=3, label=name)
        axes[3].plot(x, 100 * np.maximum(df["zero_frac"], df["neg_frac"]), marker="o", ms=3, label=name)
    for ax, name in zip(axes, ("mean", "std", "max |a|", "zero (ReLU) / negative (others) %")):
        ax.set_title(name)
        ax.set_xlabel("relative depth (0 = first hooked layer, 1 = last)")
        ax.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
