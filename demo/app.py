"""Gradio Demo Application for Face Super-Resolution (Milestone C).

Displays LR, Bicubic, Baseline CNN, and Attention CNN side-by-side with PSNR metrics.
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image, ImageOps
import gradio as gr
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample, track_a_degrade
from face_sr.data.fixtures import get_all_fixture_images
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model


class DemoInferenceEngine:
    """Manages model loading and deterministic forward passes for demo."""

    def __init__(
        self,
        baseline_ckpt_path: str | Path,
        attention_ckpt_path: str | Path,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.baseline_path = Path(baseline_ckpt_path)
        self.attention_path = Path(attention_ckpt_path)

        if not self.baseline_path.is_file():
            raise FileNotFoundError(f"Baseline checkpoint not found at: {self.baseline_path}")
        if not self.attention_path.is_file():
            raise FileNotFoundError(f"Attention checkpoint not found at: {self.attention_path}")

        base_ckpt = torch.load(self.baseline_path, map_location="cpu", weights_only=False)
        attn_ckpt = torch.load(self.attention_path, map_location="cpu", weights_only=False)

        # 1. Validate baseline checkpoint has attention=false
        base_state = base_ckpt.get("model_state_dict", {})
        base_cfg = base_ckpt.get("config", {})
        if any("attn_conv" in k for k in base_state.keys()) or base_cfg.get("model", {}).get("attention") is True:
            raise ValueError(
                f"Baseline checkpoint at '{self.baseline_path}' has attention enabled or contains attention weights. "
                "Expected baseline architecture without attention (attention=False)."
            )

        # 2. Validate attention checkpoint has attention=true
        attn_state = attn_ckpt.get("model_state_dict", {})
        attn_cfg = attn_ckpt.get("config", {})
        if not any("attn_conv" in k for k in attn_state.keys()) and attn_cfg.get("model", {}).get("attention") is not True:
            raise ValueError(
                f"Attention checkpoint at '{self.attention_path}' does not have attention enabled or lacks attention weights. "
                "Expected attention architecture (attention=True)."
            )

        # 3. Validate manifest checksum match when present
        base_checksum = base_ckpt.get("manifest_checksum")
        attn_checksum = attn_ckpt.get("manifest_checksum")
        if base_checksum is not None and attn_checksum is not None and base_checksum != attn_checksum:
            raise ValueError(
                f"Manifest checksum mismatch between checkpoints: baseline={base_checksum} vs attention={attn_checksum}. "
                "Both models must be trained on the identical manifest."
            )

        self.baseline_model = self._instantiate_model(base_ckpt, default_attention=False)
        self.attention_model = self._instantiate_model(attn_ckpt, default_attention=True)

    def _instantiate_model(self, checkpoint: dict, default_attention: bool) -> torch.nn.Module:
        config = checkpoint.get("config") or {
            "model": {
                "name": "face_attn_sr" if default_attention else "residual_small",
                "channels": 48,
                "num_blocks": 6,
                "residual_scale": 1.0,
                "attention": default_attention,
            }
        }
        model = build_model(config).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    def process_image(
        self,
        input_image: Optional[Image.Image],
    ) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[Image.Image], Optional[Image.Image], Optional[Image.Image], str]:
        """Run SR inference on input image.

        Returns:
            (lr_disp_pil, bicubic_pil, baseline_pil, attention_pil, hr_pil, metrics_text)
        """
        if input_image is None:
            return None, None, None, None, None, "Vui lòng tải lên ảnh hoặc chọn ảnh mẫu."

        # Convert to RGB and tensor
        img = ImageOps.exif_transpose(input_image).convert("RGB")
        tensor = TF.to_tensor(img).float()
        h, w = tensor.shape[-2:]

        # Determine whether input is HR or LR
        has_hr = True
        if h == 64 and w == 64:
            # Already low resolution 64x64
            lr_tensor = tensor.clamp(0.0, 1.0)
            hr_tensor = None
            has_hr = False
        else:
            # Input is treated as HR (resizing to 256x256 if needed)
            if (h, w) != (256, 256):
                hr_tensor = TF.resize(
                    tensor,
                    [256, 256],
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ).clamp(0.0, 1.0)
            else:
                hr_tensor = tensor.clamp(0.0, 1.0)
            # Derive deterministic LR 64x64 using official Track A degradation
            lr_tensor = track_a_degrade(hr_tensor, lr_size=64)

        # LR visualization (256x256 via nearest-neighbor)
        lr_disp = TF.resize(
            lr_tensor,
            [256, 256],
            interpolation=InterpolationMode.NEAREST,
        ).clamp(0.0, 1.0)

        # Bicubic baseline (256x256)
        bicubic_sr = bicubic_upsample(lr_tensor.unsqueeze(0), hr_size=256).squeeze(0).clamp(0.0, 1.0)

        # Forward passes: models receive ONLY the LR tensor (HR is strictly excluded)
        lr_batch = lr_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            base_sr = self.baseline_model(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
            attn_sr = self.attention_model(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()

        # Compute metrics if HR is available
        metrics_lines = []
        if has_hr and hr_tensor is not None:
            bic_psnr, _ = calculate_psnr(bicubic_sr, hr_tensor, crop_border=4)
            base_psnr, _ = calculate_psnr(base_sr, hr_tensor, crop_border=4)
            attn_psnr, _ = calculate_psnr(attn_sr, hr_tensor, crop_border=4)

            metrics_lines.append("### 📊 Đánh giá Chất lượng Tái tạo (PSNR RGB, crop=4):")
            metrics_lines.append(f"- **Bicubic Baseline**: `{bic_psnr:.2f} dB`")
            metrics_lines.append(f"- **Baseline CNN (`residual_small`)**: `{base_psnr:.2f} dB` (Gain: `+{base_psnr - bic_psnr:+.2f} dB`)")
            metrics_lines.append(f"- **Attention CNN (`face_attn_sr`)**: `{attn_psnr:.2f} dB` (Gain: `+{attn_psnr - bic_psnr:+.2f} dB`)")
            delta = attn_psnr - base_psnr
            metrics_lines.append(f"- **Chênh lệch Attention vs Baseline**: `{delta:+.2f} dB`")
        else:
            metrics_lines.append("### ℹ️ Thông tin:")
            metrics_lines.append("- Ảnh đầu vào là ảnh độ phân giải thấp (LR 64×64). Không có Ground Truth HR để đo PSNR.")

        metrics_text = "\n".join(metrics_lines)

        lr_disp_pil = TF.to_pil_image(lr_disp)
        bicubic_pil = TF.to_pil_image(bicubic_sr)
        baseline_pil = TF.to_pil_image(base_sr)
        attention_pil = TF.to_pil_image(attn_sr)
        hr_pil = TF.to_pil_image(hr_tensor) if hr_tensor is not None else None

        return lr_disp_pil, bicubic_pil, baseline_pil, attention_pil, hr_pil, metrics_text


def build_app(
    engine: DemoInferenceEngine,
    example_paths: list[str],
) -> gr.Blocks:
    """Construct Gradio UI blocks."""
    with gr.Blocks(title="Face Super-Resolution (4x) Demo") as demo:
        gr.Markdown(
            """
            # 🧑‍🦰 Face Super-Resolution (4x) — Baseline vs Spatial Attention
            **MVP Demo (Milestone C)**: So sánh trực quan giữa nội suy **Bicubic**, **Baseline CNN** (ResidualSmall, 439k params), và **Attention CNN** (Spatial Attention, 441k params).
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="pil", label="Ảnh khuôn mặt đầu vào (HR 256×256 hoặc LR 64×64)")
                run_btn = gr.Button("🚀 Thực hiện Siêu phân giải (4x SR)", variant="primary")

                if example_paths:
                    gr.Examples(
                        examples=example_paths,
                        inputs=input_img,
                        label="Ảnh mẫu kiểm thử từ Validation Set",
                    )

            with gr.Column(scale=2):
                gr.Markdown("### 🖼️ Kết quả So sánh Song song (256×256)")
                with gr.Row():
                    out_lr = gr.Image(type="pil", label="1. LR Preview (64×64 Nearest)")
                    out_bicubic = gr.Image(type="pil", label="2. Bicubic Baseline (256×256)")
                    out_baseline = gr.Image(type="pil", label="3. Baseline CNN (256×256)")
                    out_attention = gr.Image(type="pil", label="4. Attention CNN (256×256)")
                    out_hr = gr.Image(type="pil", label="5. Ground Truth HR (256×256)")

                metrics_box = gr.Markdown("Vui lòng tải lên ảnh và bấm 'Thực hiện Siêu phân giải'.")

        gr.HTML(
            """
            <div class="disclaimer-box">
                ⚠️ <strong>Lưu ý quan trọng về tính chân thực (Hallucination Disclaimer):</strong><br>
                Mô hình Super-Resolution có thể tạo ra các chi tiết nhân tạo không có thật trên khuôn mặt gốc,
                đặc biệt với ảnh có độ mờ lớn, góc chụp nghiêng, điều kiện ánh sáng phức tạp hoặc ngoài phân phối huấn luyện (out-of-distribution).
                Kết quả chỉ mang tính minh họa kỹ thuật, không dùng cho mục đích định danh pháp lý.
            </div>
            """
        )

        run_btn.click(
            fn=engine.process_image,
            inputs=[input_img],
            outputs=[out_lr, out_bicubic, out_baseline, out_attention, out_hr, metrics_box],
        )

    return demo


def collect_default_examples() -> list[str]:
    """Find available validation face examples or fixtures."""
    candidate_paths = [
        "data/CelebAMask-HQ/CelebA-HQ-img/1000.jpg",
        "data/CelebAMask-HQ/CelebA-HQ-img/10017.jpg",
        "data/CelebAMask-HQ/CelebA-HQ-img/10037.jpg",
        "data/CelebAMask-HQ/CelebA-HQ-img/10045.jpg",
    ]
    existing = [p for p in candidate_paths if Path(p).is_file()]
    if existing:
        return existing

    # Fallback to saving fixture images to temp folder if real data is missing
    fixtures = get_all_fixture_images(size=256)
    out_dir = Path("runs/demo_fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_paths = []
    for name, tensor in fixtures[:3]:
        p = out_dir / f"{name}.png"
        if not p.is_file():
            TF.to_pil_image(tensor).save(p)
        fallback_paths.append(str(p))
    return fallback_paths


def main():
    parser = argparse.ArgumentParser(description="Launch Face SR Gradio Demo (Milestone C)")
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default="runs/milestone_b_baseline/best.pt",
        help="Path to baseline checkpoint",
    )
    parser.add_argument(
        "--attention-checkpoint",
        type=str,
        default="runs/milestone_b_attention/best.pt",
        help="Path to attention checkpoint",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Generate public Gradio share link")
    parser.add_argument("--headless-verify", action="store_true", help="Verify inference pipeline without starting UI")
    args = parser.parse_args()

    engine = DemoInferenceEngine(
        baseline_ckpt_path=args.baseline_checkpoint,
        attention_ckpt_path=args.attention_checkpoint,
        device=torch.device(args.device) if args.device else None,
    )

    examples = collect_default_examples()

    if args.headless_verify:
        print("[INFO] Running headless demo verification...")
        test_img = Image.new("RGB", (256, 256), color=(140, 120, 100))
        out_lr, out_bic, out_base, out_attn, out_hr, text = engine.process_image(test_img)
        assert out_lr is not None and out_lr.size == (256, 256)
        assert out_bic is not None and out_bic.size == (256, 256)
        assert out_base is not None and out_base.size == (256, 256)
        assert out_attn is not None and out_attn.size == (256, 256)
        assert out_hr is not None and out_hr.size == (256, 256)
        assert "PSNR RGB" in text

        # Verify LR 64x64 input without HR
        lr_img = Image.new("RGB", (64, 64), color=(80, 80, 80))
        out_lr2, out_bic2, out_base2, out_attn2, out_hr2, text2 = engine.process_image(lr_img)
        assert out_hr2 is None
        assert "Không có Ground Truth HR" in text2
        print("[INFO] Headless verification passed successfully!")
        return

    demo = build_app(engine, examples)
    print(f"Starting Face SR Demo on port {args.port}...")
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
