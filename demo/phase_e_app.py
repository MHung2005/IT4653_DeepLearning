"""Gradio demo for the validation-selected Phase E3 FaceSwinIR EMA checkpoint."""

import argparse
import hashlib
from pathlib import Path
import time
from typing import Optional

import gradio as gr
from PIL import Image, ImageOps
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.data.degrade import bicubic_upsample, track_a_degrade
from face_sr.data.manifest import load_manifest
from face_sr.inference import select_checkpoint_weights
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model


E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
VALIDATION_EXAMPLE_IDS = (23047, 6152, 7523, 12812, 18303, 29584)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PhaseE4DemoEngine:
    """Load the frozen comparison models and run inference from LR only."""

    def __init__(
        self,
        baseline_checkpoint: str | Path,
        swinir_checkpoint: str | Path,
        device: Optional[torch.device] = None,
        expected_swinir_sha256: Optional[str] = E3_SHA256,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        baseline_path = Path(baseline_checkpoint)
        swinir_path = Path(swinir_checkpoint)
        for label, path in (("Baseline", baseline_path), ("FaceSwinIR", swinir_path)):
            if not path.is_file():
                raise FileNotFoundError(f"{label} checkpoint không tồn tại: {path}")

        self.swinir_sha256 = sha256_file(swinir_path)
        if expected_swinir_sha256 and self.swinir_sha256 != expected_swinir_sha256:
            raise ValueError(
                "FaceSwinIR checkpoint SHA-256 không khớp checkpoint E3 đã chốt: "
                f"{self.swinir_sha256}"
            )

        baseline_data = torch.load(baseline_path, map_location="cpu", weights_only=False)
        swinir_data = torch.load(swinir_path, map_location="cpu", weights_only=False)
        baseline_config = baseline_data.get("config") or {}
        swinir_config = swinir_data.get("config") or {}
        if baseline_config.get("model", {}).get("name") != "residual_small":
            raise ValueError("Baseline checkpoint phải là residual_small.")
        if swinir_config.get("model", {}).get("name") != "face_swinir":
            raise ValueError("FaceSwinIR checkpoint phải là face_swinir.")
        self.swinir_step = swinir_data.get("step")
        if expected_swinir_sha256 and self.swinir_step != 30000:
            raise ValueError(f"FaceSwinIR checkpoint phải ở step 30000, thấy {self.swinir_step}.")
        baseline_checksum = baseline_data.get("manifest_checksum")
        swinir_checksum = swinir_data.get("manifest_checksum")
        if not baseline_checksum or baseline_checksum != swinir_checksum:
            raise ValueError("Hai checkpoint thiếu hoặc không khớp manifest checksum.")

        self.baseline = build_model(baseline_config).to(self.device)
        self.baseline.load_state_dict(baseline_data["model_state_dict"], strict=True)
        self.baseline.eval()
        self.swinir = build_model(swinir_config).to(self.device)
        ema_weights, selected = select_checkpoint_weights(swinir_data, weights_mode="ema")
        if selected != "ema":
            raise ValueError("FaceSwinIR demo bắt buộc dùng EMA weights.")
        self.swinir.load_state_dict(ema_weights, strict=True)
        self.swinir.eval()
        del baseline_data, swinir_data

    def process_image(self, image: Optional[Image.Image]):
        """Return LR preview, Bicubic, CNN, FaceSwinIR EMA, optional HR, and text."""
        if image is None:
            return None, None, None, None, None, "Hãy tải lên ảnh mặt đã crop."

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        size = rgb.size
        is_lr = size == (64, 64)
        if not is_lr and (size[0] != size[1] or size[0] < 256):
            raise ValueError(
                f"Ảnh có kích thước {size[0]}×{size[1]}. "
                "Hãy crop/căn chỉnh khuôn mặt thành LR 64×64 hoặc HR vuông từ 256×256 trở lên."
            )
        tensor = TF.to_tensor(rgb).float().clamp(0.0, 1.0)
        hr = None if is_lr else tensor
        resize_note = ""
        if hr is not None and size != (256, 256):
            hr = TF.resize(
                hr, [256, 256], interpolation=InterpolationMode.BICUBIC, antialias=True
            ).clamp(0.0, 1.0)
            resize_note = f"Ảnh HR {size[0]}×{size[1]} đã được resize về 256×256.  \n"
        lr = track_a_degrade(hr, lr_size=64) if hr is not None else tensor
        lr_preview = TF.resize(lr, [256, 256], interpolation=InterpolationMode.NEAREST)
        bicubic = bicubic_upsample(lr.unsqueeze(0), hr_size=256).squeeze(0)

        lr_batch = lr.unsqueeze(0).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            baseline = self.baseline(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
            swinir = self.swinir(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
        elapsed = time.perf_counter() - started

        if hr is None:
            description = "Ảnh đầu vào là LR 64×64; không có HR nên không thể tính PSNR."
        else:
            bic_psnr, _ = calculate_psnr(bicubic, hr, crop_border=4)
            base_psnr, _ = calculate_psnr(baseline, hr, crop_border=4)
            swin_psnr, _ = calculate_psnr(swinir, hr, crop_border=4)
            description = (
                "**PSNR RGB, crop 4:** "
                f"Bicubic {bic_psnr:.2f} dB · ResidualSmall {base_psnr:.2f} dB · "
                f"FaceSwinIR EMA {swin_psnr:.2f} dB."
            )
        description = resize_note + description
        description += f"  \nThời gian suy luận hai mô hình: {elapsed:.2f} giây ({self.device})."
        return (
            TF.to_pil_image(lr_preview),
            TF.to_pil_image(bicubic),
            TF.to_pil_image(baseline),
            TF.to_pil_image(swinir),
            TF.to_pil_image(hr) if hr is not None else None,
            description,
        )


def validation_examples(
    manifest_path: str | Path = "data/splits/manifest.csv",
    images_root: str | Path = "data/CelebAMask-HQ/CelebA-HQ-img",
) -> list[str]:
    """Expose only the six deterministic validation IDs when local data exists."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        return []
    root = Path(images_root)
    chosen = set(VALIDATION_EXAMPLE_IDS)
    examples = []
    for row in load_manifest(manifest):
        if row.split == "val" and int(row.image_id) in chosen:
            path = root / row.relative_hr_path
            if path.is_file():
                examples.append(str(path))
    return sorted(examples)


def build_app(engine: PhaseE4DemoEngine, examples: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Face-SR Phase E4a") as app:
        gr.Markdown(
            "# Face Super-Resolution ×4\n"
            "So sánh Bicubic, ResidualSmall và FaceSwinIR EMA (checkpoint E3, bước 30.000). "
            "Ảnh đầu vào phải là mặt đã crop/căn chỉnh: LR 64×64 hoặc HR vuông từ 256×256. "
            "HR lớn hơn 256×256 sẽ được resize về 256×256 trước khi tạo LR. "
            "Demo không tự phát hiện hay căn chỉnh khuôn mặt."
        )
        input_image = gr.Image(type="pil", label="Ảnh mặt đầu vào")
        if examples:
            gr.Examples(examples=examples, inputs=input_image, label="Ví dụ từ validation split")
        run_button = gr.Button("Tạo ảnh SR", variant="primary")
        with gr.Row():
            lr_output = gr.Image(type="pil", label="LR (phóng gần nhất)")
            bicubic_output = gr.Image(type="pil", label="Bicubic")
            baseline_output = gr.Image(type="pil", label="ResidualSmall")
            swinir_output = gr.Image(type="pil", label="FaceSwinIR EMA")
            hr_output = gr.Image(type="pil", label="HR gốc (nếu có)")
        metrics = gr.Markdown()
        gr.Markdown(
            "SR có thể tạo chi tiết khuôn mặt không có thật, đặc biệt với ảnh ngoài phân phối train. "
            "Kết quả chỉ dùng để minh họa kỹ thuật."
        )
        run_button.click(
            fn=engine.process_image,
            inputs=input_image,
            outputs=[lr_output, bicubic_output, baseline_output, swinir_output, hr_output, metrics],
        )
    return app


def main():
    parser = argparse.ArgumentParser(description="FaceSwinIR EMA Phase E4a Gradio demo")
    parser.add_argument("--baseline-checkpoint", default="runs/final_baseline/best.pt")
    parser.add_argument("--swinir-checkpoint", default="runs/phase_e3_30k/best.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--headless-verify", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else None
    if device is not None and device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if device is None and not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = PhaseE4DemoEngine(args.baseline_checkpoint, args.swinir_checkpoint, device)
    print(
        f"FaceSwinIR checkpoint: step={engine.swinir_step}, "
        f"SHA-256={engine.swinir_sha256}, weights=ema, device={engine.device}"
    )
    examples = validation_examples()
    if args.headless_verify:
        hr_image = Image.new("RGB", (256, 256), (140, 120, 100))
        lr_image = Image.new("RGB", (64, 64), (80, 80, 80))
        for label, image in (("HR", hr_image), ("LR", lr_image)):
            started = time.perf_counter()
            outputs = engine.process_image(image)
            assert all(out is not None and out.size == (256, 256) for out in outputs[:4])
            assert (outputs[4] is None) == (label == "LR")
            assert ("**PSNR" in outputs[5]) == (label == "HR")
            print(f"{label} headless PASS ({time.perf_counter() - started:.2f} s)")
        if examples:
            with Image.open(examples[0]) as sample:
                started = time.perf_counter()
                outputs = engine.process_image(sample)
                assert outputs[4] is not None and "PSNR" in outputs[5]
                print(f"Validation sample PASS ({time.perf_counter() - started:.2f} s): {examples[0]}")
        else:
            print("Không có ảnh validation local; đã kiểm tra bằng ảnh fixture HR/LR.")
        return
    build_app(engine, examples).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
