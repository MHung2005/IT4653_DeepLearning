"""Model factory and registry."""

from typing import Any, Dict
import torch.nn as nn
from face_sr.models.res_unet import FaceResUNet
from face_sr.models.residual_sr import ResidualSmall
from face_sr.models.swinir import FaceSwinIR


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Construct model according to configuration."""
    model_cfg = config.get("model", config)
    name = model_cfg.get("name", "residual_small")

    if name in ["residual_small", "face_attn_sr"]:
        channels = model_cfg.get("channels", 48)
        num_blocks = model_cfg.get("num_blocks", 6)
        residual_scale = model_cfg.get("residual_scale", 1.0)
        attention = model_cfg.get("attention", (name == "face_attn_sr"))
        return ResidualSmall(
            in_channels=3,
            out_channels=3,
            channels=channels,
            num_blocks=num_blocks,
            residual_scale=residual_scale,
            attention=attention,
        )
    elif name == "face_swinir":
        input_size = model_cfg.get("input_size", model_cfg.get("img_size", 64))
        upscale = model_cfg.get("upscale", model_cfg.get("scale", 4))
        in_channels = model_cfg.get("in_channels", model_cfg.get("in_chans", 3))
        out_channels = model_cfg.get("out_channels", None)
        embed_dim = model_cfg.get("embed_dim", 180)
        depths = model_cfg.get("depths", [6, 6, 6, 6, 6, 6])
        num_heads = model_cfg.get("num_heads", [6, 6, 6, 6, 6, 6])
        window_size = model_cfg.get("window_size", 8)
        mlp_ratio = model_cfg.get("mlp_ratio", 2.0)
        qkv_bias = model_cfg.get("qkv_bias", True)
        drop_rate = model_cfg.get("drop_rate", 0.0)
        attn_drop_rate = model_cfg.get("attn_drop_rate", 0.0)
        drop_path_rate = model_cfg.get("drop_path_rate", 0.1)
        patch_norm = model_cfg.get("patch_norm", True)
        resi_connection = model_cfg.get("resi_connection", "1conv")
        upsampler = model_cfg.get("upsampler", "pixelshuffle")
        global_bicubic_skip = model_cfg.get("global_bicubic_skip", True)
        num_feat = model_cfg.get("num_feat", 64)

        return FaceSwinIR(
            input_size=input_size,
            upscale=upscale,
            in_channels=in_channels,
            out_channels=out_channels,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            patch_norm=patch_norm,
            resi_connection=resi_connection,
            upsampler=upsampler,
            global_bicubic_skip=global_bicubic_skip,
            num_feat=num_feat,
        )
    elif name == "face_res_unet":
        return FaceResUNet(
            in_channels=model_cfg.get("in_channels", 3),
            out_channels=model_cfg.get("out_channels", 3),
            upscale=model_cfg.get("upscale", model_cfg.get("scale", 4)),
            base_channels=model_cfg.get("base_channels", 32),
            channel_mults=model_cfg.get("channel_mults", [1, 2, 4, 4]),
            num_blocks=model_cfg.get("num_blocks", 2),
            bottleneck_blocks=model_cfg.get("bottleneck_blocks", 2),
            residual_scale=model_cfg.get("residual_scale", 1.0),
            norm=model_cfg.get("norm", "none"),
            num_groups=model_cfg.get("num_groups", 8),
            skip_mode=model_cfg.get("skip_mode", "concat"),
            upsample=model_cfg.get("upsample", "pixelshuffle"),
            zero_init_tail=model_cfg.get("zero_init_tail", False),
        )
    else:
        raise ValueError(
            f"Unsupported model architecture '{name}'. Valid options: "
            "'residual_small', 'face_attn_sr', 'face_swinir', 'face_res_unet'."
        )

