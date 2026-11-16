"""Build a publishable paired LR/HR illustration from a CC0 portrait.

This example is outside CelebAMask-HQ. Its numbers describe one image only and
must not be mixed with the project's validation or test averages.
"""

from pathlib import Path
import hashlib
import sys

from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.phase_e_app import PhaseE4DemoEngine
from face_sr.metrics import calculate_psnr


SOURCE = ROOT / "reports/assets/bodor_portre_cc0.jpg"
SOURCE_SHA256 = "41c64fe9d810f153e1bce58e3cbafc293e0b9ffa96880e37d1158659f0bae68c"
OUTPUT = ROOT / "reports/images/cc0_paired_track_a.png"


def main() -> None:
    actual = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"CC0 portrait checksum mismatch: {actual}")
    with Image.open(SOURCE) as source:
        # A fixed, central face crop, then a 256x256 RGB reference image.
        hr = source.convert("RGB").crop((497, 0, 1009, 512)).resize(
            (256, 256), Image.Resampling.LANCZOS
        )

    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = PhaseE4DemoEngine(
        ROOT / "runs/final_baseline/best.pt",
        ROOT / "runs/phase_e3_30k/best.pt",
        device=torch.device("cpu"),
        finetune_checkpoint=ROOT / "runs/phase_e4_finetune_5k/checkpoint_step_5000.pt",
    )
    lr, bicubic, baseline, e3, finetune, target, _ = engine.process_image(hr)
    assert all(image is not None and image.size == (256, 256)
               for image in (lr, bicubic, baseline, e3, finetune, target))

    def psnr(image: Image.Image) -> float:
        return calculate_psnr(TF.to_tensor(image), TF.to_tensor(target), crop_border=4)[0]

    panels = [
        (lr, "LR 64 x 64 (phóng gần nhất)"),
        (bicubic, f"Bicubic: {psnr(bicubic):.2f} dB"),
        (baseline, f"ResidualSmall: {psnr(baseline):.2f} dB"),
        (e3, f"SwinIR 30k (EMA): {psnr(e3):.2f} dB"),
        (finetune, f"Fine-tune 5k: {psnr(finetune):.2f} dB"),
        (target, "HR gốc 256 x 256"),
    ]
    cell_w, cell_h, image_size = 280, 298, 256
    canvas = Image.new("RGB", (cell_w * 3, cell_h * 2), "white")
    draw = ImageDraw.Draw(canvas)
    face_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    for index, (image, label) in enumerate(panels):
        col, row = index % 3, index // 3
        x, y = col * cell_w + 12, row * cell_h + 12
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + image_size - 1, y + image_size - 1), outline="#b3bdc6")
        draw.text((x, y + image_size + 8), label, font=face_font, fill="#182936")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT, optimize=True)
    print(f"Saved {OUTPUT}")
    for _, label in panels:
        print(label)


if __name__ == "__main__":
    main()
