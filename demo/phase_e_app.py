"""Local portrait restoration app with an optional model comparison."""

import argparse
import logging
from pathlib import Path
import time
from typing import Optional

import gradio as gr
from gradio.processing_utils import save_pil_to_cache
from PIL import Image, ImageOps
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.checkpoints import select_checkpoint_weights, sha256_file
from face_sr.data.degrade import bicubic_upsample, track_a_degrade
from face_sr.data.manifest import load_manifest
from face_sr.metrics import calculate_psnr
from face_sr.models.registry import build_model


E3_SHA256 = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
FINETUNE_5K_SHA256 = "7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da"
VALIDATION_EXAMPLE_IDS = (23047, 6152, 7523, 12812, 18303, 29584)
PACKAGED_EXAMPLES = Path(__file__).resolve().parent / "examples"
STYLESHEET = Path(__file__).with_name("phase_e_app.css")
LOGGER = logging.getLogger(__name__)


def _is_low_resolution(size: tuple[int, int]) -> bool:
    if size in ((64, 64), (128, 128)):
        return True
    if min(size) < 256:
        raise ValueError(
            f"Ảnh có kích thước {size[0]}×{size[1]}. "
            "Hãy crop/căn chỉnh khuôn mặt thành ảnh vuông 64×64 hoặc 128×128, "
            "hoặc dùng ảnh rõ có cả hai cạnh từ 256 px trở lên."
        )
    return False


def _load_demo_checkpoint(
    path: str | Path,
    device: torch.device,
    *,
    label: str,
    architecture: str,
    weights_mode: str,
    expected_sha256: str | None = None,
    expected_step: int | None = None,
    expected_manifest: str | None = None,
) -> tuple[torch.nn.Module, int | None, str | None, str]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{label} checkpoint không tồn tại: {checkpoint_path}")
    checksum = sha256_file(checkpoint_path) if weights_mode == "ema" else None
    if expected_sha256 and checksum != expected_sha256:
        raise ValueError(f"{label} checkpoint SHA-256 không khớp: {checksum}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    if config.get("model", {}).get("name") != architecture:
        raise ValueError(f"{label} checkpoint phải là {architecture}.")
    step = checkpoint.get("step")
    if expected_sha256 and step != expected_step:
        raise ValueError(f"{label} checkpoint phải ở step {expected_step}, thấy {step}.")
    manifest = checkpoint.get("manifest_checksum")
    if not manifest or (expected_manifest is not None and manifest != expected_manifest):
        raise ValueError(f"{label} checkpoint thiếu hoặc không khớp manifest checksum.")

    weights, _ = select_checkpoint_weights(checkpoint, weights_mode=weights_mode)
    model = build_model(config)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), step, checksum, manifest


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
        self.baseline, _, _, manifest = _load_demo_checkpoint(
            baseline_checkpoint, self.device, label="Baseline",
            architecture="residual_small", weights_mode="raw",
        )
        self.swinir, self.swinir_step, self.swinir_sha256, _ = _load_demo_checkpoint(
            swinir_checkpoint, self.device, label="FaceSwinIR",
            architecture="face_swinir", weights_mode="ema",
            expected_sha256=expected_swinir_sha256, expected_step=30000, expected_manifest=manifest,
        )
        self.finetune = None
        if finetune_checkpoint is not None:
            self.finetune, self.finetune_step, self.finetune_sha256, _ = _load_demo_checkpoint(
                finetune_checkpoint, self.device, label="Fine-tune 5k",
                architecture="face_swinir", weights_mode="ema",
                expected_sha256=expected_finetune_sha256, expected_step=5000, expected_manifest=manifest,
            )

    def process_image(self, image: Optional[Image.Image]):
        """Return LR, Bicubic, CNN, E3, 5k, optional HR, and description."""
        if image is None:
            return None, None, None, None, None, None, "Hãy tải lên ảnh mặt đã crop."

        rgb = ImageOps.exif_transpose(image).convert("RGB")
        original_size = rgb.size
        size = original_size
        is_lr = _is_low_resolution(size)

        crop_note = ""
        if not is_lr and size[0] != size[1]:
            crop_size = min(size)
            left = (size[0] - crop_size) // 2
            top = (size[1] - crop_size) // 2
            rgb = rgb.crop((left, top, left + crop_size, top + crop_size))
            size = rgb.size
            crop_note = (
                f"Ảnh {original_size[0]}×{original_size[1]} từ webcam/tệp tải lên "
                f"đã được crop vuông ở giữa ({crop_size}×{crop_size}).  \n"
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
        description = crop_note + resize_note + description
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


def _app_appearance() -> dict:
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate").set(
        body_background_fill="#eef3ef",
        body_background_fill_dark="#14211e",
        background_fill_primary="#fbfdfb",
        background_fill_primary_dark="#1d2c28",
        background_fill_secondary="#eaf1ec",
        background_fill_secondary_dark="#263a34",
        body_text_color="#172c26",
        body_text_color_dark="#edf6ee",
        body_text_color_subdued="#456158",
        body_text_color_subdued_dark="#adcbc0",
        block_border_color="#cbd9d1",
        block_border_color_dark="#3c534a",
        button_primary_background_fill="#075e50",
        button_primary_background_fill_hover="#064c41",
        button_primary_background_fill_dark="#a5eccf",
        button_primary_background_fill_hover_dark="#c1f5e0",
        button_primary_text_color="#ffffff",
        button_primary_text_color_hover="#ffffff",
        button_primary_text_color_dark="#103429",
        button_primary_text_color_hover_dark="#103429",
        button_secondary_background_fill="#e0ece5",
        button_secondary_background_fill_hover="#d3e5db",
        button_secondary_background_fill_dark="#31493f",
        button_secondary_background_fill_hover_dark="#3a554a",
        block_background_fill="#fbfdfb",
        block_background_fill_dark="#1d2c28",
    )
    return {"theme": theme, "css": STYLESHEET.read_text(encoding="utf-8")}


def build_app(engine: PhaseE4DemoEngine) -> gr.Blocks:
    gradio_6 = int(gr.__version__.split(".", 1)[0]) >= 6
    appearance = {} if gradio_6 else _app_appearance()
    empty_copy = "Kết quả sẽ hiện ở đây sau khi bạn chọn và xử lý ảnh."
    default_hint = "Dùng ảnh mặt vuông 64×64 hoặc 128×128 px."
    toolbar = {"buttons": ["fullscreen"]} if gradio_6 else {
        "show_download_button": False, "show_share_button": False,
    }

    with gr.Blocks(title="Face-SR · Phục hồi ảnh chân dung", **appearance) as app:
        with gr.Column(elem_id="portrait-app"):
            gr.Markdown("**Face-SR**", elem_id="portrait-brand")
            gr.Markdown(
                "# Phục hồi ảnh chân dung\n"
                "Phóng ảnh mặt nhỏ lên 4 lần, xem kết quả cạnh ảnh trước khi xử lý và tải về dưới dạng PNG.",
                elem_id="portrait-intro",
            )

            with gr.Row(elem_id="portrait-workspace"):
                with gr.Column(elem_id="portrait-input", min_width=0, elem_classes="portrait-card"):
                    gr.Markdown("## Ảnh đầu vào\nChọn ảnh đã cắt quanh khuôn mặt.")
                    upload_text = {"placeholder": "Kéo thả hoặc chọn ảnh"} if gradio_6 else {}
                    input_image = gr.Image(
                        type="pil", label="Ảnh mặt đầu vào", show_label=False,
                        sources=["upload", "webcam", "clipboard"], min_width=0,
                        height=252, elem_id="portrait-upload", **upload_text,
                    )
                    mode_notice = gr.Markdown(default_hint, elem_id="portrait-mode")
                    run_button = gr.Button("Phục hồi ảnh", variant="primary", interactive=False)
                    with gr.Accordion("Ảnh nào dùng được?", open=False, elem_id="portrait-help"):
                        gr.Markdown(
                            "- **Ảnh mặt nhỏ.** 64×64 → 256×256, hoặc 128×128 → 512×512.\n"
                            "- **Ảnh rõ hoặc webcam.** Hai cạnh từ 256 px trở lên. Ứng dụng cắt vuông ở giữa, "
                            "đưa ảnh về 256×256 rồi thu nhỏ để thử phục hồi.\n\n"
                            "Hãy đặt mặt ở giữa. Ứng dụng chưa tự tìm hoặc căn chỉnh khuôn mặt."
                        )

                with gr.Column(elem_id="portrait-results", min_width=0, elem_classes="portrait-card"):
                    with gr.Row(elem_id="portrait-result-header"):
                        gr.Markdown("## Kết quả")
                        download = gr.DownloadButton("Tải ảnh PNG", visible=False, min_width=0)
                    with gr.Column(elem_id="portrait-empty", min_width=0):
                        gr.HTML('<div class="portrait-crop-mark" aria-hidden="true"></div>')
                        empty_status = gr.Markdown(empty_copy)
                    with gr.Column(elem_id="portrait-result-view", min_width=0):
                        with gr.Row(elem_id="portrait-pair"):
                            before = gr.Image(
                                label="Trước khi phục hồi", type="pil", format="png", min_width=0,
                                interactive=False, elem_classes="portrait-preview", **toolbar,
                            )
                            after = gr.Image(
                                label="Sau khi phục hồi", type="pil", format="png", min_width=0,
                                interactive=False, elem_classes="portrait-preview", **toolbar,
                            )
                        result_status = gr.Markdown(elem_id="portrait-result-status")

            with gr.Accordion(
                "So sánh mô hình và điểm chất lượng", open=False,
                elem_id="portrait-details", elem_classes="portrait-card",
            ):
                metrics = gr.Markdown()
                with gr.Row(elem_id="portrait-models"):
                    bicubic, baseline, swinir, finetune, hr = (
                        gr.Image(
                            label=label, type="pil", format="png", min_width=0,
                            interactive=False, elem_classes="portrait-preview", **toolbar,
                        )
                        for label in ("Bicubic", "ResidualSmall", "SwinIR E3 EMA", "Fine-tune 5k EMA", "Ảnh tham chiếu")
                    )

            gr.Markdown(
                "Ảnh phục hồi có thể chứa chi tiết do mô hình suy ra, nhất là khi ảnh đầu vào quá mờ.",
                elem_id="portrait-note",
            )

        def describe_input(image):
            if image is None:
                return default_hint, "Phục hồi ảnh", False
            size = ImageOps.exif_transpose(image).size
            try:
                is_lr = _is_low_resolution(size)
            except ValueError as error:
                return f"**Kích thước chưa hỗ trợ.** {error}", "Phục hồi ảnh", False
            if is_lr:
                side = size[0]
                return f"**Ảnh mặt nhỏ** · {side}×{side} → {side * 4}×{side * 4} px", "Phục hồi ảnh", True
            return (
                f"**Thử với ảnh rõ** · {size[0]}×{size[1]} px. Ảnh sẽ được thu nhỏ trước khi phục hồi.",
                "Chạy thử với ảnh rõ",
                True,
            )

        def reset_result(message=empty_copy):
            return {
                result_status: "",
                empty_status: message,
                download: gr.update(value=None, visible=False),
            }

        def on_image_change(image):
            hint, label, ready = describe_input(image)
            return {
                **reset_result(),
                mode_notice: hint,
                run_button: gr.update(value=label, interactive=ready),
            }

        def start():
            return {
                **reset_result("Đang xử lý ảnh…"),
                input_image: gr.update(interactive=False),
                run_button: gr.update(value="Đang xử lý…", interactive=False),
            }

        def finish(image):
            _, label, ready = describe_input(image)
            return gr.update(interactive=True), gr.update(value=label, interactive=ready)

        def restore(image):
            if image is None:
                return reset_result("Hãy chọn ảnh mặt trước khi xử lý.")
            try:
                outputs = engine.process_image(image)
                lr_image, bicubic_image, baseline_image, e3_image, ft_image, hr_image, report = outputs
                use_finetune = hr_image is None and ft_image is not None
                restored = ft_image if use_finetune else e3_image
                width, height = restored.size
                filename = save_pil_to_cache(
                    restored, cache_dir=download.GRADIO_CACHE,
                    name=f"chan-dung-phuc-hoi-{width}x{height}", format="png",
                )
            except ValueError as error:
                return reset_result(str(error))
            except (OSError, RuntimeError):
                LOGGER.exception("Portrait restoration failed")
                return reset_result("Chưa xử lý được ảnh này. Hãy tải lại ảnh rồi thử lại.")

            note = "Ảnh đã phục hồi ×4." if hr_image is None else "Kết quả thử trên ảnh được thu nhỏ từ ảnh rõ."
            selected_model = "Fine-tune 5k EMA" if use_finetune else "SwinIR E3 EMA"
            return {
                before: gr.update(
                    value=lr_image, label="Ảnh đầu vào" if hr_image is None else "Ảnh đã thu nhỏ",
                ),
                after: restored,
                result_status: f"**{width}×{height} px** · {note}",
                download: gr.update(value=filename, visible=True),
                metrics: f"**Ảnh phục hồi dùng {selected_model}.**  \n{report}",
                bicubic: bicubic_image,
                baseline: baseline_image,
                swinir: e3_image,
                finetune: gr.update(value=ft_image, visible=ft_image is not None),
                hr: gr.update(value=hr_image, visible=hr_image is not None),
            }

        result_state = [result_status, empty_status, download]
        input_image.change(
            on_image_change, input_image, [mode_notice, run_button, *result_state],
            queue=False, show_progress="hidden",
        )
        run_button.click(
            start, outputs=[input_image, run_button, *result_state], queue=False, show_progress="hidden",
        ).then(
            restore, input_image, [
                *result_state, before, after, metrics, bicubic, baseline, swinir, finetune, hr,
            ], show_progress="hidden",
        ).then(finish, input_image, [input_image, run_button], queue=False, show_progress="hidden")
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
    launch_options = {}
    if int(gr.__version__.split(".", 1)[0]) >= 6:
        launch_options = {**_app_appearance(), "footer_links": ["settings"]}
    build_app(engine).launch(server_name="127.0.0.1", server_port=args.port, **launch_options)


if __name__ == "__main__":
    main()
