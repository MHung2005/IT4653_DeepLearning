"""Gradio comparison of E3 and 5k FaceSwinIR EMA checkpoints."""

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
FINETUNE_5K_SHA256 = "7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da"
VALIDATION_EXAMPLE_IDS = (23047, 6152, 7523, 12812, 18303, 29584)
PACKAGED_EXAMPLES = Path(__file__).resolve().parent / "examples"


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
        finetune_checkpoint: Optional[str | Path] = None,
        expected_finetune_sha256: Optional[str] = FINETUNE_5K_SHA256,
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
        self.finetune = None
        if finetune_checkpoint is not None:
            finetune_path = Path(finetune_checkpoint)
            if not finetune_path.is_file():
                raise FileNotFoundError(f"Fine-tune 5k checkpoint không tồn tại: {finetune_path}")
            self.finetune_sha256 = sha256_file(finetune_path)
            if expected_finetune_sha256 and self.finetune_sha256 != expected_finetune_sha256:
                raise ValueError(
                    "Fine-tune 5k checkpoint SHA-256 không khớp bản đã chốt: "
                    f"{self.finetune_sha256}"
                )
            finetune_data = torch.load(finetune_path, map_location="cpu", weights_only=False)
            finetune_config = finetune_data.get("config") or {}
            if finetune_config.get("model", {}).get("name") != "face_swinir":
                raise ValueError("Fine-tune 5k checkpoint phải là face_swinir.")
            self.finetune_step = finetune_data.get("step")
            if expected_finetune_sha256 and self.finetune_step != 5000:
                raise ValueError(f"Fine-tune checkpoint phải ở step 5000, thấy {self.finetune_step}.")
            if finetune_data.get("manifest_checksum") != baseline_checksum:
                raise ValueError("Fine-tune 5k checkpoint không khớp manifest checksum.")
            self.finetune = build_model(finetune_config).to(self.device)
            finetune_weights, selected = select_checkpoint_weights(finetune_data, weights_mode="ema")
            if selected != "ema":
                raise ValueError("Fine-tune 5k demo bắt buộc dùng EMA weights.")
            self.finetune.load_state_dict(finetune_weights, strict=True)
            self.finetune.eval()
            del finetune_data
        del baseline_data, swinir_data

    def process_image(self, image: Optional[Image.Image]):
        """Return LR, Bicubic, CNN, E3, 5k, optional HR, and description."""
        if image is None:
            return None, None, None, None, None, None, "Hãy tải lên ảnh mặt đã crop."

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        size = rgb.size
        is_lr = size in ((64, 64), (128, 128))
        if not is_lr and (size[0] != size[1] or size[0] < 256):
            raise ValueError(
                f"Ảnh có kích thước {size[0]}×{size[1]}. "
                "Hãy crop/căn chỉnh khuôn mặt thành LR 64×64, LR 128×128 "
                "hoặc HR vuông từ 256×256 trở lên."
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
        output_size = lr.shape[-1] * 4
        lr_preview = TF.resize(lr, [output_size, output_size], interpolation=InterpolationMode.NEAREST)
        bicubic = bicubic_upsample(lr.unsqueeze(0), hr_size=output_size).squeeze(0)

        lr_batch = lr.unsqueeze(0).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            baseline = self.baseline(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
            swinir = self.swinir(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
            finetune = (
                self.finetune(lr_batch).squeeze(0).clamp(0.0, 1.0).cpu()
                if self.finetune is not None else None
            )
        elapsed = time.perf_counter() - started

        if hr is None:
            description = f"Ảnh đầu vào là LR {size[0]}×{size[1]}; không có HR nên không thể tính PSNR."
        else:
            bic_psnr, _ = calculate_psnr(bicubic, hr, crop_border=4)
            base_psnr, _ = calculate_psnr(baseline, hr, crop_border=4)
            swin_psnr, _ = calculate_psnr(swinir, hr, crop_border=4)
            description = (
                "**PSNR RGB, crop 4:** "
                f"Bicubic {bic_psnr:.2f} dB · ResidualSmall {base_psnr:.2f} dB · "
                f"E3 EMA {swin_psnr:.2f} dB."
            )
            if finetune is not None:
                finetune_psnr, _ = calculate_psnr(finetune, hr, crop_border=4)
                description += f" Fine-tune 5k EMA {finetune_psnr:.2f} dB."
        description = resize_note + description
        description += f"  \nThời gian suy luận: {elapsed:.2f} giây ({self.device})."
        return (
            TF.to_pil_image(lr_preview),
            TF.to_pil_image(bicubic),
            TF.to_pil_image(baseline),
            TF.to_pil_image(swinir),
            TF.to_pil_image(finetune) if finetune is not None else None,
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


def real_lr_examples(
    crops_dir: str | Path = "runs/real_lr_e4c/native128_practical/crops",
) -> list[str]:
    """Use existing native LR crops; never invent HR for these examples."""
    roots = (Path(crops_dir), Path("runs/real_lr_e4c/native128_extra/crops"))
    return [str(path) for root in roots for path in sorted(root.glob("*.png")) if path.is_file()]


def packaged_examples() -> list[str]:
    """CC0 portrait with HR and a Track A LR; available without the dataset."""
    paths = [PACKAGED_EXAMPLES / "bodor_hr256.png", PACKAGED_EXAMPLES / "bodor_lr64_track_a.png"]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu ảnh mẫu kèm gói demo: {', '.join(missing)}")
    return [str(path) for path in paths]


def build_app(engine: PhaseE4DemoEngine, examples: list[str], lr_examples: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Face-SR: E3 vs fine-tune 5k") as app:
        gr.Markdown(
            "# Face Super-Resolution ×4\n"
            "So sánh Bicubic, ResidualSmall, E3 EMA và Fine-tune 5k EMA. "
            "Với ảnh LR thật, xem Fine-tune 5k là kết quả chính và dùng E3 để đối chiếu. "
            "Ảnh đầu vào phải là mặt đã crop/căn chỉnh: LR 64×64, LR 128×128 "
            "hoặc HR vuông từ 256×256. "
            "HR lớn hơn 256×256 sẽ được resize về 256×256 trước khi tạo LR. "
            "Demo không tự phát hiện hay căn chỉnh khuôn mặt."
        )
        input_image = gr.Image(type="pil", label="Ảnh mặt đầu vào")
        gr.Examples(
            examples=packaged_examples(), inputs=input_image,
            label="Ảnh CC0 kèm gói: HR 256×256 và LR 64×64 tổng hợp Track A",
        )
        gr.Markdown(
            "Ảnh HR mẫu tạo LR tổng hợp để minh họa PSNR. Ảnh LR mẫu là cùng ảnh đã thu nhỏ; "
            "khi chọn LR, demo không có HR đầu vào nên không hiển thị PSNR."
        )
        if lr_examples:
            gr.Examples(examples=lr_examples, inputs=input_image, label="Ví dụ LR thật 128×128 (không có HR)")
        if examples:
            gr.Examples(examples=examples, inputs=input_image, label="Ví dụ từ validation split")
        run_button = gr.Button("Tạo ảnh SR", variant="primary")
        with gr.Row():
            lr_output = gr.Image(type="pil", label="LR (phóng gần nhất)")
            bicubic_output = gr.Image(type="pil", label="Bicubic")
            baseline_output = gr.Image(type="pil", label="ResidualSmall")
        with gr.Row():
            finetune_output = gr.Image(type="pil", label="Fine-tune 5k EMA (ảnh LR thật)")
            swinir_output = gr.Image(type="pil", label="E3 EMA (30k)")
            hr_output = gr.Image(type="pil", label="HR gốc (nếu có)")
        metrics = gr.Markdown()
        gr.Markdown(
            "SR có thể tạo chi tiết khuôn mặt không có thật, đặc biệt với ảnh ngoài phân phối train. "
            "Kết quả chỉ dùng để minh họa kỹ thuật."
        )
        run_button.click(
            fn=engine.process_image,
            inputs=input_image,
            outputs=[lr_output, bicubic_output, baseline_output, swinir_output,
                     finetune_output, hr_output, metrics],
        )
    return app


def main():
    parser = argparse.ArgumentParser(description="FaceSwinIR EMA Phase E4a Gradio demo")
    parser.add_argument("--baseline-checkpoint", default="runs/final_baseline/best.pt")
    parser.add_argument("--swinir-checkpoint", default="runs/phase_e3_30k/best.pt")
    parser.add_argument("--finetune-checkpoint", default="runs/phase_e4_finetune_5k/checkpoint_step_5000.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--headless-verify", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else None
    if device is not None and device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if device is None and not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = PhaseE4DemoEngine(
        args.baseline_checkpoint, args.swinir_checkpoint, device,
        finetune_checkpoint=args.finetune_checkpoint,
    )
    print(
        f"E3: step={engine.swinir_step}, SHA-256={engine.swinir_sha256}; "
        f"fine-tune: step={engine.finetune_step}, SHA-256={engine.finetune_sha256}; "
        f"weights=ema, device={engine.device}"
    )
    examples = validation_examples()
    lr_examples = real_lr_examples()
    if args.headless_verify:
        for label, path in (("CC0 HR", packaged_examples()[0]), ("CC0 LR", packaged_examples()[1])):
            with Image.open(path) as sample:
                outputs = engine.process_image(sample)
            assert all(out is not None and out.size == (256, 256) for out in outputs[:5])
            assert (outputs[5] is not None) == (label == "CC0 HR")
            assert ("**PSNR" in outputs[6]) == (label == "CC0 HR")
            print(f"{label} headless PASS: {path}")
        hr_image = Image.new("RGB", (256, 256), (140, 120, 100))
        lr_image = Image.new("RGB", (64, 64), (80, 80, 80))
        lr128_image = Image.new("RGB", (128, 128), (80, 80, 80))
        for label, image in (("HR", hr_image), ("LR64", lr_image), ("LR128", lr128_image)):
            started = time.perf_counter()
            outputs = engine.process_image(image)
            expected_size = (512, 512) if label == "LR128" else (256, 256)
            assert all(out is not None and out.size == expected_size for out in outputs[:5])
            assert (outputs[5] is None) == (label != "HR")
            assert ("**PSNR" in outputs[6]) == (label == "HR")
            print(f"{label} headless PASS ({time.perf_counter() - started:.2f} s)")
        if lr_examples:
            with Image.open(lr_examples[0]) as sample:
                started = time.perf_counter()
                outputs = engine.process_image(sample)
                assert outputs[4].size == (512, 512) and outputs[5] is None
                print(f"Native LR sample PASS ({time.perf_counter() - started:.2f} s): {lr_examples[0]}")
        if examples:
            with Image.open(examples[0]) as sample:
                started = time.perf_counter()
                outputs = engine.process_image(sample)
                assert outputs[5] is not None and "PSNR" in outputs[6]
                print(f"Validation sample PASS ({time.perf_counter() - started:.2f} s): {examples[0]}")
        else:
            print("Không có ảnh validation local; đã kiểm tra bằng ảnh fixture HR/LR.")
        return
    build_app(engine, examples, lr_examples).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
