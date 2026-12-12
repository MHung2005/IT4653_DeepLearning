"""Model interpretability helpers (forward hooks, statistics, plotting) for layer inspection.

``face_sr.interpret.plots`` needs matplotlib and is not imported here.
"""

from face_sr.interpret.hooks import (
    LayerSpec,
    SwinAttentionSpec,
    attention_mask_layer_names,
    capture_activation_stats,
    capture_activations,
    capture_window_attention,
    count_forward_hooks,
    feature_layer_specs,
    model_family,
    nonlinearity_layer_names,
    representative_layers,
    swin_attention_specs,
    tokens_to_map,
)

__all__ = [
    "LayerSpec",
    "SwinAttentionSpec",
    "attention_mask_layer_names",
    "capture_activation_stats",
    "capture_activations",
    "capture_window_attention",
    "count_forward_hooks",
    "feature_layer_specs",
    "model_family",
    "nonlinearity_layer_names",
    "representative_layers",
    "swin_attention_specs",
    "tokens_to_map",
]
