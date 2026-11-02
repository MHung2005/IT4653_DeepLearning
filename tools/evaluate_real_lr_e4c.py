"""Run frozen models on real LR crops and prepare blind visual reviews."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from face_sr.config import load_config
from face_sr.data.degrade import bicubic_upsample
from face_sr.models.registry import build_model
from tools.prepare_real_lr_e4c import sha256_file


METHODS = (
    "bicubic",
    "residual_small",
    "face_swinir_ema",
    "real_esrgan_x4plus",
    "gfpgan_v13_unaligned",
)

E3_EXPECTED_SHA = "40d435e173c77643a4c16cd24c59eb57480a54323c95061934c1551716891323"
E3_EXPECTED_STEP = 30000
FT_5K_EXPECTED_SHA = "7b8ef3632ffc71337b7bd7c5763b41d32c970703af7968d039fb0bc1ab3a08da"
FT_5K_EXPECTED_STEP = 5000


def get_render_font(size: int = 14) -> ImageFont.ImageFont:
    """Load a clean TrueType font or fall back to default."""
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert tensor [3, H, W] in [0, 1] to PIL Image."""
    arr = (t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def load_items(manifest_path: Path, root: Path) -> list[dict]:
    items = json.loads(manifest_path.read_text())["items"]
    if len(items) != 30 or len({item["id"] for item in items}) != 30:
        raise ValueError("Expected 30 unique, frozen real-LR samples")
    for item in items:
        crop = root / "crops" / f"{item['id']}.png"
        with Image.open(crop) as image:
            if image.size != (64, 64):
                raise ValueError(f"Expected native 64×64 LR crop: {crop}")
            if hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() != item["crop_rgb_sha256"]:
                raise ValueError(f"Native LR pixel checksum mismatch: {crop}")
    return items


def load_swinir_ema_model(
    checkpoint_path: Path,
    config_path: Path,
    device: torch.device,
    expected_step: int,
    expected_sha256: str,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Strictly load SwinIR EMA weights and verify provenance."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    actual_sha = sha256_file(checkpoint_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {checkpoint_path}: expected {expected_sha256}, got {actual_sha}"
        )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "ema_state_dict" not in ckpt:
        raise KeyError(f"Checkpoint {checkpoint_path} has no 'ema_state_dict'")
    actual_step = ckpt.get("step")
    if actual_step != expected_step:
        raise ValueError(
            f"Step mismatch for {checkpoint_path}: expected step {expected_step}, got {actual_step}"
        )
    cfg = load_config(config_path)
    model = build_model(cfg["model"]).to(device)
    model.eval()
    model.load_state_dict(ckpt["ema_state_dict"], strict=True)
    meta = {
        "step": actual_step,
        "sha256": actual_sha,
        "path": str(checkpoint_path),
    }
    return model, meta


def create_balanced_pairs(num_samples: int = 30, seed: int = 42) -> list[tuple[str, str]]:
    """Create balanced (exact 15 e3-first, 15 5k-first) model assignments with fixed seed."""
    if num_samples % 2 != 0:
        raise ValueError("num_samples must be even for exact balance")
    half = num_samples // 2
    pairs = [("e3", "5k")] * half + [("5k", "e3")] * half
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs


def render_blind_sheet(
    pil_lr: Image.Image,
    pil_bic: Image.Image,
    pil_a: Image.Image,
    pil_b: Image.Image,
    font: ImageFont.ImageFont,
) -> Image.Image:
    """Render a 4-panel comparison sheet: LR Input, Bicubic, Model A, Model B."""
    panels = [
        ("LR Input (Nearest)", pil_lr),
        ("Bicubic (4x)", pil_bic),
        ("Model A", pil_a),
        ("Model B", pil_b),
    ]
    panel_w = 256
    panel_h = 256
    header_h = 32
    total_w = panel_w * len(panels)
    total_h = panel_h + header_h

    canvas = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for i, (title, img) in enumerate(panels):
        x = i * panel_w
        canvas.paste(img.convert("RGB"), (x, header_h))
        draw.text((x + 12, 8), title, fill=(20, 24, 30), font=font)
        if i > 0:
            draw.line([(x, 0), (x, total_h)], fill=(220, 224, 230), width=1)

    return canvas


def run_blind_e3_vs_5k(
    items: list[dict],
    root: Path,
    e3_ckpt_path: Path = Path("runs/phase_e3_30k/best.pt"),
    ft_ckpt_path: Path = Path("runs/phase_e4_finetune_5k/checkpoint_step_5000.pt"),
    e3_config_path: Path = Path("configs/face_swinir.yaml"),
    ft_config_path: Path = Path("configs/face_swinir_sparnethd_finetune.yaml"),
    seed: int = 42,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    review_dir: Optional[Path] = None,
    keys_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute blinded pairwise review setup for E3 vs 5k."""
    review_dir = review_dir or (root / "blind_review_e3_vs_5k")
    keys_dir = keys_dir or (root / "blind_evaluation_keys")

    # Strict overwrite guard: refuse to overwrite existing review kit or answer keys
    if review_dir.exists():
        raise FileExistsError(
            f"Target review directory already exists: '{review_dir}'. "
            "Refusing to overwrite existing review kit. Please specify a new path via --review-dir and --keys-dir."
        )
    if keys_dir.exists():
        raise FileExistsError(
            f"Target keys directory already exists: '{keys_dir}'. "
            "Refusing to overwrite existing answer keys. Please specify a new path via --review-dir and --keys-dir."
        )

    if review_dir.resolve() == (root / "blind_review").resolve():
        raise ValueError("Cannot overwrite existing 'runs/real_lr_e4c/blind_review'")
    if review_dir.resolve() == (root / "outputs").resolve():
        raise ValueError("Cannot overwrite existing 'runs/real_lr_e4c/outputs'")

    review_dir.mkdir(parents=True, exist_ok=False)
    keys_dir.mkdir(parents=True, exist_ok=False)

    print("==================================================================")
    print("  Real-World LR Blinded Pairwise Review: E3 vs Fine-Tune 5k       ")
    print("  (Đánh giá A/B ẩn tên model với người chấm)                     ")
    print("==================================================================")
    print(f" Samples:          {len(items)} native 64x64 crops")
    print(f" Review Directory: {review_dir}")
    print(f" Keys Directory:   {keys_dir} (PRIVATE, separate)")

    # 1. Load models strictly
    device = torch.device(device_str)
    print(f" Device:           {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    model_e3, meta_e3 = load_swinir_ema_model(
        e3_ckpt_path, e3_config_path, device, E3_EXPECTED_STEP, E3_EXPECTED_SHA
    )
    print(f" Loaded E3 EMA:    step={meta_e3['step']}, SHA={meta_e3['sha256']}")

    model_5k, meta_5k = load_swinir_ema_model(
        ft_ckpt_path, ft_config_path, device, FT_5K_EXPECTED_STEP, FT_5K_EXPECTED_SHA
    )
    print(f" Loaded 5k EMA:    step={meta_5k['step']}, SHA={meta_5k['sha256']}")

    # 2. Balanced Permutation
    pairs = create_balanced_pairs(len(items), seed=seed)
    a_is_e3_count = sum(1 for a, _ in pairs if a == "e3")
    a_is_5k_count = sum(1 for a, _ in pairs if a == "5k")
    print(f" Assignment:       Balanced seed={seed} (Model A is E3: {a_is_e3_count}, Model A is 5k: {a_is_5k_count})")
    print("------------------------------------------------------------------")

    font = get_render_font(14)
    times = []
    answer_key_rows = []
    answer_key_dict = {}

    for idx, (item, (model_a_name, model_b_name)) in enumerate(zip(items, pairs), 1):
        crop_path = root / "crops" / f"{item['id']}.png"
        with Image.open(crop_path) as raw_im:
            if raw_im.size != (64, 64):
                raise ValueError(f"Expected native 64x64, got {raw_im.size} in {crop_path}")
            rgb_im = raw_im.convert("RGB")

        x = TF.to_tensor(rgb_im).unsqueeze(0).to(device)
        lr_preview_tensor = TF.resize(x.squeeze(0), [256, 256], interpolation=InterpolationMode.NEAREST)
        bicubic_tensor = bicubic_upsample(x, hr_size=256).squeeze(0)

        start_t = time.perf_counter()
        with torch.inference_mode():
            out_e3 = model_e3(x).squeeze(0).clamp(0.0, 1.0)
            out_5k = model_5k(x).squeeze(0).clamp(0.0, 1.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start_t)

        pil_lr = tensor_to_pil(lr_preview_tensor)
        pil_bic = tensor_to_pil(bicubic_tensor)
        pil_e3 = tensor_to_pil(out_e3)
        pil_5k = tensor_to_pil(out_5k)

        if model_a_name == "e3":
            pil_a, pil_b = pil_e3, pil_5k
            meta_a, meta_b = meta_e3, meta_5k
        else:
            pil_a, pil_b = pil_5k, pil_e3
            meta_a, meta_b = meta_5k, meta_e3

        sheet = render_blind_sheet(pil_lr, pil_bic, pil_a, pil_b, font)
        sheet_path = review_dir / f"{item['id']}.png"
        sheet.save(sheet_path)

        answer_key_rows.append({
            "sample_id": item["id"],
            "model_a": model_a_name,
            "model_b": model_b_name,
            "model_a_step": meta_a["step"],
            "model_b_step": meta_b["step"],
            "model_a_sha256": meta_a["sha256"],
            "model_b_sha256": meta_b["sha256"],
        })
        answer_key_dict[item["id"]] = {
            "model_a": model_a_name,
            "model_b": model_b_name,
            "model_a_step": meta_a["step"],
            "model_b_step": meta_b["step"],
            "model_a_sha256": meta_a["sha256"],
            "model_b_sha256": meta_b["sha256"],
        }
        print(f"  [{idx:02d}/30] Generated sheet: {sheet_path.name}")

    # 3. Create blank scoring sheet (CSV)
    scoring_csv_path = review_dir / "scoring_sheet.csv"
    with open(scoring_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id",
            "reviewer_id",
            "face_clarity_A_B_Tie",
            "lr_fidelity_A_B_Tie",
            "fewer_artifacts_A_B_Tie",
            "overall_preference_A_B_Tie",
            "notes",
        ])
        for item in items:
            writer.writerow([item["id"], "", "", "", "", "", ""])

    # 4. Create blank scoring sheet (Markdown)
    scoring_md_path = review_dir / "scoring_sheet.md"
    md_lines = [
        "# Phiếu Chấm Điểm: Đánh Giá A/B Ẩn Tên Model Với Người Chấm (Blinded Pairwise Evaluation Sheet)",
        "",
        "**Reviewer ID / Họ tên:** ____________________  ",
        "**Ngày chấm:** ____________________  ",
        "",
        "### Hướng dẫn điền:",
        "- Đối chiếu **Model A** và **Model B** trong tương quan với ảnh mốc **LR Input** và **Bicubic**.",
        "- Với mỗi tiêu chí, điền: **A** (Model A tốt hơn), **B** (Model B tốt hơn), hoặc **Hòa** (hai bên tương đương, không thể phân định rõ).",
        "- **Lựa chọn tổng thể:** Ưu tiên model nào mang lại cảm nhận khuôn mặt tự nhiên, hợp lý và ít lỗi nhất.",
        "",
        "| Sample ID | Độ rõ nét khuôn mặt (A/B/Hòa) | Độ trung thành LR (A/B/Hòa) | Ít artifact hơn (A/B/Hòa) | Tổng thể ưa chuộng (A/B/Hòa) | Ghi chú |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for item in items:
        md_lines.append(f"| `{item['id']}` | | | | | |")
    md_lines.append("")
    scoring_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 5. Create scoring guide
    guide_path = review_dir / "SCORING_GUIDE.md"
    guide_content = """# Hướng Dẫn Chấm Điểm: Đánh Giá A/B Ẩn Tên Model Với Người Chấm (Blinded Pairwise Review Guide)

## 1. Mục Đích & Nguyên Tắc Bảo Mật
- **Mục đích:** Đánh giá độc lập chất lượng phục hồi khuôn mặt thực tế giữa hai mô hình (**Model A** và **Model B**) trên 30 ảnh crop native 64×64 từ tập WIDER FACE.
- **Bảo mật (Đánh giá A/B ẩn tên model với người chấm - Blinded Pairwise Review):**
  - Người chấm (Reviewer) hoàn toàn không biết Model A hay B tương ứng với mô hình nào. Thứ tự A/B đã được hoán đổi ngẫu nhiên và cân bằng chính xác 15/15 theo seed bí mật.
  - Tên tệp, nhãn hiển thị và cấu trúc thư mục không chứa bất kỳ manh mối nào về checkpoint.
  - **Answer key được lưu trữ riêng biệt ngoài thư mục reviewer** và chỉ được mở sau khi tất cả người chấm đã lưu/nộp phiếu chấm hoàn chỉnh.

## 2. Quy Trình Chấm Nhóm Độc Lập
1. **Ít nhất 2 người chấm độc lập:** Mỗi reviewer tự chấm toàn bộ 30 mẫu mà không trao đổi hay xem điểm của nhau.
2. **Khóa phiếu chấm trước khi mở đáp án:** Chỉ giải mã answer key sau khi toàn bộ phiếu đã được thu thập.
3. **Lưu ý thống kê mẫu:** 30 crop này đến từ khoảng 20 ảnh chụp gốc (một số ảnh chứa 2 khuôn mặt). Vì vậy, khi phân tích kết quả, không xem 30 phiếu là 30 cảnh hoàn toàn độc lập.

## 3. Các Tiêu Chí Đánh Giá (Điền: A, B, hoặc Hòa)
Với mỗi mẫu ảnh gồm 4 cột `[LR Input (Nearest) | Bicubic (4x) | Model A | Model B]`:

1. **Độ rõ nét khuôn mặt (Face Clarity):**
   - Các chi tiết đặc trưng (mắt, con ngươi, sống mũi, khóe môi, chân mày) có sắc nét, tách bạch không? Có bị mờ đục hoặc bết màu không?
2. **Độ trung thành với cấu trúc LR (LR Fidelity):**
   - Hình thái khuôn mặt, hướng nhìn, góc mặt, bóng sáng có nhất quán với ảnh LR gốc không? Có bị biến dạng nhân dạng hoặc suy đoán sai cấu trúc không?
3. **Ít artifact hơn (Fewer Artifacts):**
   - Bề mặt da có mịn màng tự nhiên không? Có bị nhiễu hạt gợn (ringing), vệt ô vuông nén JPEG (blocking), hay viền răng cưa giả không?
4. **Lựa chọn tổng thể (Overall Preference):**
   - Mô hình nào mang lại kết quả tổng thể hài hòa, tự nhiên và đáng tin cậy nhất cho khuôn mặt này?
5. **Ghi chú (Notes):**
   - Ghi lại các điểm dị thường nếu có (ví dụ: "A nét mắt nhưng da sần", "B mịn da nhưng mất chi tiết môi").
"""
    guide_path.write_text(guide_content, encoding="utf-8")

    # 6. Save Answer Key (CSV & JSON) outside review_dir
    key_csv_path = keys_dir / "answer_key.csv"
    with open(key_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "model_a", "model_b", "model_a_step", "model_b_step", "model_a_sha256", "model_b_sha256"
        ])
        writer.writeheader()
        writer.writerows(answer_key_rows)

    key_json_path = keys_dir / "answer_key.json"
    key_json_path.write_text(json.dumps({
        "seed": seed,
        "balance": {"model_a_is_e3": a_is_e3_count, "model_a_is_5k": a_is_5k_count},
        "mapping": answer_key_dict,
    }, indent=2), encoding="utf-8")

    # 7. Save Provenance
    prov_path = keys_dir / "provenance.json"
    prov_data = {
        "title": "Real-World Photograph LR Blinded Pairwise Review Provenance",
        "protocol": "Randomized blinded A/B comparison (blinded pairwise review) on 30 native 64x64 WIDER FACE crops",
        "manifest_path": "tools/real_lr_e4c_manifest.json",
        "total_samples": len(items),
        "checkpoints": {
            "e3": meta_e3,
            "finetune_5k": meta_5k,
        },
        "permutation_seed": seed,
        "balance": {
            "total_samples": len(items),
            "model_a_is_e3": a_is_e3_count,
            "model_a_is_5k": a_is_5k_count,
        },
        "device": str(device),
        "inference_wallclock_seconds": round(sum(times), 3),
        "mean_seconds_per_crop": round(sum(times) / len(times), 4),
        "review_directory": str(review_dir),
        "keys_directory": str(keys_dir),
        "metric_protocol": "Real photographs have no ground-truth HR. PSNR and SSIM are strictly not computed.",
        "sample_checksums": [
            {
                "id": it["id"],
                "source_file": it["source_file"],
                "crop_rgb_sha256": it["crop_rgb_sha256"],
            }
            for it in items
        ],
    }
    prov_path.write_text(json.dumps(prov_data, indent=2), encoding="utf-8")

    print("==================================================================")
    print(" Blinded Pairwise Review Kit Created Successfully!")
    print(f" Review Sheets (30 images): {review_dir}")
    print(f" Blank Scoring Sheet (CSV): {scoring_csv_path}")
    print(f" Blank Scoring Sheet (MD):  {scoring_md_path}")
    print(f" Scoring Guide:             {guide_path}")
    print(f" Answer Key (CSV & JSON):   {keys_dir}")
    print(f" Provenance Record:         {prov_path}")
    print(f" Total Inference Time:      {prov_data['inference_wallclock_seconds']}s")
    print("==================================================================")

    return {
        "review_dir": review_dir,
        "keys_dir": keys_dir,
        "total_samples": len(items),
        "timing": prov_data["inference_wallclock_seconds"],
    }


def project(items: list[dict], root: Path, threads: int) -> None:
    import torch

    from demo.phase_e_app import PhaseE4DemoEngine

    torch.set_num_threads(threads)
    engine = PhaseE4DemoEngine(
        "runs/final_baseline/best.pt",
        "runs/phase_e3_30k/best.pt",
        device=torch.device("cpu"),
    )
    times = []
    for item in items:
        sample_dir = root / "outputs" / item["id"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(root / "crops" / f"{item['id']}.png") as image:
            start = time.perf_counter()
            lr_preview, bicubic, residual, swinir, _, hr, _ = engine.process_image(image)
            times.append(time.perf_counter() - start)
        if hr is not None:
            raise RuntimeError("Real LR must have no HR reference or PSNR")
        for name, result in (
            ("lr_nearest", lr_preview),
            ("bicubic", bicubic),
            ("residual_small", residual),
            ("face_swinir_ema", swinir),
        ):
            if result.size != (256, 256):
                raise ValueError(f"Wrong output shape: {item['id']} {name}")
            result.save(sample_dir / f"{name}.png")
    report = {
        "samples": len(items),
        "checkpoint_swinir_sha256": engine.swinir_sha256,
        "checkpoint_swinir_step": engine.swinir_step,
        "device": "cpu",
        "threads": threads,
        "total_seconds": round(sum(times), 3),
        "mean_seconds_per_crop": round(sum(times) / len(times), 3),
        "hr_reference": False,
        "psnr_computed": False,
    }
    (root / "project_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def references(items: list[dict], root: Path, threads: int) -> None:
    """Run direct x4 Real-ESRGAN and an exploratory unaligned GFPGAN probe."""
    import cv2
    import numpy as np
    import torch
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils import img2tensor, tensor2img
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean
    from torchvision.transforms.functional import normalize

    torch.set_num_threads(threads)
    esr_path = root / "models" / "RealESRGAN_x4plus.pth"
    gfp_path = root / "models" / "GFPGANv1.3.pth"
    esr = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    esr.load_state_dict(torch.load(esr_path, map_location="cpu")["params_ema"], strict=True)
    esr.eval()
    gfp = GFPGANv1Clean(
        out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
        fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
        narrow=1, sft_half=True,
    )
    gfp.load_state_dict(torch.load(gfp_path, map_location="cpu")["params_ema"], strict=True)
    gfp.eval()
    times = {"real_esrgan_x4plus": [], "gfpgan_v13_unaligned": []}
    for item in items:
        sample_dir = root / "outputs" / item["id"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        rgb = np.asarray(Image.open(root / "crops" / f"{item['id']}.png").convert("RGB"))
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
        start = time.perf_counter()
        with torch.inference_mode():
            esr_out = esr(x).squeeze(0).clamp(0, 1)
        times["real_esrgan_x4plus"].append(time.perf_counter() - start)
        esr_img = Image.fromarray((esr_out.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
        esr_img.save(sample_dir / "real_esrgan_x4plus.png")

        # Official GFPGAN aligned-face path resizes to 512; these crops are centered
        # but not landmark aligned, so this is an exploratory input-domain probe.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        aligned_input = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        tensor = img2tensor(aligned_input / 255.0, bgr2rgb=True, float32=True)
        normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        start = time.perf_counter()
        with torch.inference_mode():
            restored = gfp(tensor.unsqueeze(0), return_rgb=False, weight=0.5)[0]
        times["gfpgan_v13_unaligned"].append(time.perf_counter() - start)
        out_bgr = tensor2img(restored.squeeze(0), rgb2bgr=True, min_max=(-1, 1))
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(out_rgb).resize((256, 256), Image.Resampling.LANCZOS).save(
            sample_dir / "gfpgan_v13_unaligned.png"
        )
    report = {
        "samples": len(items), "device": "cpu", "threads": threads,
        "real_esrgan_sha256": sha256_file(esr_path),
        "gfpgan_sha256": sha256_file(gfp_path),
        "mean_seconds_per_crop": {
            name: round(sum(values) / len(values), 3) for name, values in times.items()
        },
        "gfpgan_protocol": "Native 64 LR resized to 512, treated as aligned, then 512 output resized to 256. Crop was not landmark aligned; exploratory only.",
        "hr_reference": False, "psnr_computed": False,
    }
    (root / "references_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def blind(items: list[dict], root: Path) -> None:
    review_dir = root / "blind_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    orders = []
    for _ in range(len(items) // len(METHODS)):
        base = list(METHODS)
        rng.shuffle(base)
        rotations = list(range(len(METHODS)))
        rng.shuffle(rotations)
        orders.extend(base[offset:] + base[:offset] for offset in rotations)
    with (root / "answer_key.csv").open("w", newline="") as key_file, (
        review_dir / "ratings_template.csv"
    ).open("w", newline="") as rating_file:
        key_writer = csv.writer(key_file)
        key_writer.writerow(["sample_id", "panel", "method"])
        rating_writer = csv.writer(rating_file)
        rating_writer.writerow([
            "sample_id", "reviewer_id", "clearest_panel_A-E", "most_faithful_panel_A-E",
            "least_artifacts_panel_A-E", "notes",
        ])
        for item, order in zip(items, orders):
            sample_dir = root / "outputs" / item["id"]
            panels = ["lr_nearest"] + order
            canvas = Image.new("RGB", (256 * len(panels), 284), "white")
            draw = ImageDraw.Draw(canvas)
            for col, method in enumerate(panels):
                path = sample_dir / f"{method}.png"
                with Image.open(path) as image:
                    if image.size != (256, 256):
                        raise ValueError(f"Wrong blind review panel size: {path}")
                    canvas.paste(image.convert("RGB"), (col * 256, 28))
                label = "LR INPUT" if col == 0 else chr(ord("A") + col - 1)
                draw.text((col * 256 + 8, 8), label, fill="black")
                if col:
                    key_writer.writerow([item["id"], label, method])
            canvas.save(review_dir / f"{item['id']}.png")
            rating_writer.writerow([item["id"], "", "", "", "", ""])
    print(f"Prepared {len(items)} blind grids in {review_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("project", "references", "blind", "blind_e3_vs_5k"))
    parser.add_argument("--manifest", type=Path, default=Path("tools/real_lr_e4c_manifest.json"))
    parser.add_argument("--root", type=Path, default=Path("runs/real_lr_e4c"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--e3-ckpt", type=Path, default=Path("runs/phase_e3_30k/best.pt"))
    parser.add_argument("--ft-ckpt", type=Path, default=Path("runs/phase_e4_finetune_5k/checkpoint_step_5000.pt"))
    parser.add_argument("--e3-config", type=Path, default=Path("configs/face_swinir.yaml"))
    parser.add_argument("--ft-config", type=Path, default=Path("configs/face_swinir_sparnethd_finetune.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--review-dir", type=Path, default=None)
    parser.add_argument("--keys-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive")
    items = load_items(args.manifest, args.root)

    if args.mode == "project":
        project(items, args.root, args.threads)
    elif args.mode == "references":
        references(items, args.root, args.threads)
    elif args.mode == "blind":
        blind(items, args.root)
    elif args.mode == "blind_e3_vs_5k":
        run_blind_e3_vs_5k(
            items=items,
            root=args.root,
            e3_ckpt_path=args.e3_ckpt,
            ft_ckpt_path=args.ft_ckpt,
            e3_config_path=args.e3_config,
            ft_config_path=args.ft_config,
            seed=args.seed,
            device_str=args.device,
            review_dir=args.review_dir,
            keys_dir=args.keys_dir,
        )


if __name__ == "__main__":
    main()
