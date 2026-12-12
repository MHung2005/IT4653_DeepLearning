"""Non-intrusive activation capture with PyTorch forward hooks.

Nothing here modifies model source code. Hooks are always removed in a
``finally`` block, so a failing forward pass cannot leak hooks.

Layer names are produced from the live model (``named_modules`` paths), so they
match the trained architecture stored in a checkpoint config exactly.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn

from face_sr.interpret.stats import ActivationStatsAccumulator
from face_sr.models.res_unet import FaceResUNet
from face_sr.models.residual_sr import ResidualSmall
from face_sr.models.swinir import FaceSwinIR

NONLINEARITIES = (nn.ReLU, nn.PReLU, nn.LeakyReLU, nn.GELU, nn.Sigmoid)


@dataclass(frozen=True)
class LayerSpec:
    """A module to inspect: its exact module path, a display label and a depth stage."""

    name: str
    label: str
    stage: str  # "shallow" | "mid" | "deep" | "reconstruction" | "output"


def model_family(model: nn.Module) -> str:
    if isinstance(model, ResidualSmall):
        return "face_attn_sr" if model.attention else "residual_small"
    if isinstance(model, FaceSwinIR):
        return "face_swinir"
    if isinstance(model, FaceResUNet):
        return "face_res_unet"
    raise TypeError(f"Unsupported model type for layer inspection: {type(model).__name__}")


def _depth_stage(index: int, total: int) -> str:
    third = index / max(total, 1)
    return "shallow" if third < 1 / 3 else ("mid" if third < 2 / 3 else "deep")


def feature_layer_specs(model: nn.Module) -> List[LayerSpec]:
    """Ordered (shallow -> output) feature layers for the given architecture."""
    family = model_family(model)
    specs: List[LayerSpec] = []

    if family in ("residual_small", "face_attn_sr"):
        specs.append(LayerSpec("head", "head (Conv3x3)", "shallow"))
        n = model.num_blocks
        for i in range(n):
            specs.append(LayerSpec(f"body.{i}", f"body.{i} (ResBlock)", _depth_stage(i + 1, n + 1)))
        specs.append(LayerSpec("body_conv", "body_conv", "deep"))
        specs.append(LayerSpec("upsample1", "upsample1 (x2)", "reconstruction"))
        specs.append(LayerSpec("upsample2", "upsample2 (x4)", "reconstruction"))
        specs.append(LayerSpec("tail", "tail (residual RGB)", "output"))

    elif family == "face_swinir":
        specs.append(LayerSpec("conv_first", "conv_first", "shallow"))
        n = len(model.layers)
        for i in range(n):
            specs.append(LayerSpec(f"layers.{i}", f"RSTB {i}", _depth_stage(i + 1, n + 1)))
        specs.append(LayerSpec("conv_after_body", "conv_after_body", "deep"))
        specs.append(LayerSpec("conv_before_upsample", "conv_before_upsample", "reconstruction"))
        shuffles = [i for i, m in enumerate(model.upsample) if isinstance(m, nn.PixelShuffle)]
        for k, idx in enumerate(shuffles):
            specs.append(LayerSpec(f"upsample.{idx}", f"upsample.{idx} (x{2 ** (k + 1)})", "reconstruction"))
        specs.append(LayerSpec("conv_last", "conv_last (residual RGB)", "output"))

    elif family == "face_res_unet":
        specs.append(LayerSpec("head", "head (256)", "shallow"))
        res = ["full res"] + [f"1/{2 ** i} res" for i in range(1, model.num_down + 1)]
        for i in range(model.num_down):
            specs.append(LayerSpec(f"encoders.{i}", f"encoders.{i} ({res[i]})", "shallow" if i == 0 else "mid"))
            specs.append(LayerSpec(f"downs.{i}", f"downs.{i} ({res[i + 1]})", "mid"))
        specs.append(LayerSpec("bottleneck", f"bottleneck ({res[-1]})", "deep"))
        for k in range(model.num_down):
            level = model.num_down - 1 - k
            specs.append(LayerSpec(f"decoders.{k}", f"decoders.{k} ({res[level]})", "reconstruction"))
        specs.append(LayerSpec("tail", "tail (residual RGB)", "output"))

    for spec in specs:
        model.get_submodule(spec.name)  # fail loudly if a name does not exist
    return specs


def representative_layers(specs: Sequence[LayerSpec]) -> List[LayerSpec]:
    """Up to four layers for detailed figures: first shallow, middle mid, last deep, last reconstruction."""
    by_stage: Dict[str, List[LayerSpec]] = {}
    for s in specs:
        by_stage.setdefault(s.stage, []).append(s)
    picks = []
    if by_stage.get("shallow"):
        picks.append(by_stage["shallow"][0])
    if by_stage.get("mid"):
        mids = by_stage["mid"]
        picks.append(mids[len(mids) // 2])
    if by_stage.get("deep"):
        picks.append(by_stage["deep"][-1])
    if by_stage.get("reconstruction"):
        picks.append(by_stage["reconstruction"][-1])
    return picks


def nonlinearity_layer_names(model: nn.Module) -> List[str]:
    """All activation-function modules (ReLU/PReLU/LeakyReLU/GELU/Sigmoid), in registration order."""
    return [name for name, m in model.named_modules() if isinstance(m, NONLINEARITIES)]


def attention_mask_layer_names(model: nn.Module) -> List[str]:
    """FaceAttnSR spatial attention masks: output of ``body.i.sigmoid`` with shape (B, 1, H, W)."""
    if model_family(model) != "face_attn_sr":
        return []
    return [f"body.{i}.sigmoid" for i in range(model.num_blocks)]


@dataclass(frozen=True)
class SwinAttentionSpec:
    name: str  # path of the nn.Softmax inside WindowAttention
    layer: int
    block: int
    shift_size: int
    window_size: int
    num_heads: int


def swin_attention_specs(model: nn.Module) -> List[SwinAttentionSpec]:
    if model_family(model) != "face_swinir":
        return []
    specs = []
    for i, rstb in enumerate(model.layers):
        for j, blk in enumerate(rstb.residual_group.blocks):
            specs.append(
                SwinAttentionSpec(
                    name=f"layers.{i}.residual_group.blocks.{j}.attn.softmax",
                    layer=i,
                    block=j,
                    shift_size=int(blk.shift_size),
                    window_size=int(blk.window_size),
                    num_heads=int(blk.num_heads),
                )
            )
    return specs


def count_forward_hooks(model: nn.Module) -> int:
    return sum(len(m._forward_hooks) for m in model.modules())


def tokens_to_map(tokens: torch.Tensor, x_size: Sequence[int]) -> torch.Tensor:
    """(B, L, C) tokens -> (B, C, H, W), identical to swinir.PatchUnEmbed."""
    b, length, c = tokens.shape
    h, w = int(x_size[0]), int(x_size[1])
    assert length == h * w, f"Token length {length} != {h}x{w}"
    return tokens.transpose(1, 2).reshape(b, c, h, w)


def _to_4d(module_inputs: tuple, output: torch.Tensor) -> torch.Tensor:
    """Bring a hooked output to (B, C, H, W) when possible (RSTB passes x_size as 2nd input)."""
    if output.ndim == 3 and len(module_inputs) > 1 and isinstance(module_inputs[1], (tuple, list)):
        return tokens_to_map(output, module_inputs[1])
    return output


@contextmanager
def _hooks(model: nn.Module, names: Sequence[str], fn) -> Iterator[None]:
    handles = []
    try:
        for name in names:
            module = model.get_submodule(name)
            handles.append(module.register_forward_hook(lambda m, i, o, _n=name: fn(_n, i, o)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_activations(model: nn.Module, names: Sequence[str], to_cpu: bool = True) -> Iterator[Dict[str, torch.Tensor]]:
    """Store detached copies of the outputs of ``names``. Dict order = forward execution order.

    Token outputs of SwinIR RSTB layers are reshaped to (B, C, H, W).
    """
    store: Dict[str, torch.Tensor] = {}

    def record(name: str, inputs: tuple, output: torch.Tensor) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        t = _to_4d(inputs, output).detach().float().clone()
        store[name] = t.cpu() if to_cpu else t

    with _hooks(model, names, record):
        yield store


@contextmanager
def capture_activation_stats(
    model: nn.Module,
    names: Sequence[str],
    sample_per_call: int = 4096,
    seed: int = 42,
) -> Iterator[Dict[str, ActivationStatsAccumulator]]:
    """Accumulate statistics on the fly (no full tensors kept), for multi-image runs."""
    accs: Dict[str, ActivationStatsAccumulator] = {}
    gen = torch.Generator().manual_seed(seed)

    def record(name: str, inputs: tuple, output: torch.Tensor) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        acc = accs.get(name)
        if acc is None:
            acc = accs[name] = ActivationStatsAccumulator(sample_per_call=sample_per_call, generator=gen)
        acc.update(output.detach())

    with _hooks(model, names, record):
        yield accs


@contextmanager
def capture_window_attention(model: nn.Module, specs: Optional[Sequence[SwinAttentionSpec]] = None) -> Iterator[Dict[str, torch.Tensor]]:
    """Capture SwinIR window-attention probabilities: (num_windows * B, heads, N, N), rows sum to 1."""
    specs = list(specs) if specs is not None else swin_attention_specs(model)
    with capture_activations(model, [s.name for s in specs]) as store:
        yield store
