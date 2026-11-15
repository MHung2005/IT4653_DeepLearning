"""Generate a Kaggle T4 notebook for two face-specific reconstruction pilots."""

import base64
import json
from pathlib import Path


def cell(kind: str, source: str) -> dict:
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def main() -> None:
    encoded_code = base64.b64encode(Path("artifacts/face_sr_code.zip").read_bytes()).decode("ascii")
    cells = [
        cell("markdown", """# Face SR: SPARNet and HiFaceGAN generator pilots on Kaggle T4

Enable **GPU T4** and **Internet**. Add an authorized CelebAMask-HQ image source as a Notebook input. The code is embedded in this notebook and contains no face images. Both pilots use L1 reconstruction to check the face-specific generators on identical pairs. They do not reproduce the papers' full GAN recipes or demonstrate convergence in 200 steps.
"""),
        cell("code", """from pathlib import Path
import base64, io, os, subprocess, sys, zipfile

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'pillow==12.3.0'], check=True)

image_roots = [p for p in Path('/kaggle/input').rglob('CelebA-HQ-img') if (p / '0.jpg').is_file()]
assert len(image_roots) == 1, f'Expected one CelebA-HQ-img directory, found: {image_roots}'
image_root = image_roots[0]
project = Path('/kaggle/working/face_sr_project')
project.mkdir(exist_ok=True)
code_base64 = '__CODE_B64__'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(code_base64))) as archive:
    archive.extractall(project)
os.chdir(project)
print('Images:', image_root)
print('Project:', project)
subprocess.run(['nvidia-smi'], check=True)
""".replace("__CODE_B64__", encoded_code)),
        cell("markdown", """## Verify source and generate frozen validation pairs

Training reads original JPEGs and creates HR 512px and LR 128px in memory. Only the 256-image validation benchmark is stored as PNG (about 87 MB). The notebook verifies that all 30,000 image names exist and the 256 pair checksums match the local frozen benchmark.
"""),
        cell("code", """import csv, hashlib
with open('data/manifest.csv', newline='') as stream:
    source_rows = list(csv.DictReader(stream))
missing = [row['relative_hr_path'] for row in source_rows
           if not (image_root / row['relative_hr_path']).is_file()]
assert not missing, f'Missing {len(missing)} source images; first: {missing[:5]}'
print('Verified source filenames:', len(source_rows))
benchmark_pairs = Path('/kaggle/working/benchmark_val256')
common = ['python', '-m', 'tools.build_pairs', '--manifest', 'data/manifest.csv',
          '--sources', 'data/sources.json', '--workers', '4',
          '--source-root', f'celebamask_hq={image_root}']
subprocess.run(common + ['--benchmark', 'benchmarks/celebahq_val_256.json',
                         '--output-dir', str(benchmark_pairs)], check=True)
actual = hashlib.sha256((benchmark_pairs / 'pairs.csv').read_bytes()).hexdigest()
expected = '7179289a3b1b8006aa4b690f1186ffcd935d3f659f4b5b9dce9b0176ff9f36aa'
assert actual == expected, f'Kaggle images or Pillow output differ from frozen validation: {actual}'
"""),
        cell("markdown", """## Train SPARNet-x4 for 200 pilot steps

This uses one T4. The second T4 is a separate 16 GB device, not extra VRAM for this process. Check the reported `max_vram_gb`, loss, and saved checkpoint before extending training. If the notebook session ends, download the checkpoint in `/kaggle/working/runs/` and attach it to a later session to resume.
"""),
        cell("code", """sparnet_dir = Path('/kaggle/working/runs/sparnet_x4_pilot_128_10')
subprocess.run(['python', '-m', 'tools.train_reconstruction', '--architecture', 'sparnet',
                '--source-root', str(image_root),
                '--upstream', 'external/Face-SPARNet', '--output', str(sparnet_dir),
                '--max-steps', '200', '--batch-size', '1', '--workers', '2',
                '--max-ch', '128', '--res-depth', '10', '--save-every', '50',
                '--log-every', '10'], check=True)
"""),
        cell("markdown", """## Train HiFaceGAN generator for 200 pilot steps

This uses the author's collaborative suppression/replenishment generator with `ngf=48`, fed only a bicubic enlargement of the same LR128. This stage uses L1 loss, so label it **HiFaceGAN-x4-L1 architecture variant**, not the paper's GAN result.
"""),
        cell("code", """import torchvision
print('Torchvision:', torchvision.__version__)
hiface_dir = Path('/kaggle/working/runs/hifacegan_x4_pilot_48')
subprocess.run(['python', '-m', 'tools.train_reconstruction', '--architecture', 'hifacegan',
                '--source-root', str(image_root), '--upstream', 'external/Face-Renovation',
                '--output', str(hiface_dir), '--ngf', '48', '--max-steps', '200',
                '--batch-size', '1', '--workers', '2', '--save-every', '50',
                '--log-every', '10'], check=True)
"""),
        cell("markdown", """## Evaluate on the frozen validation set

Save per-image PSNR/SSIM and a few output images. The held-out test split is reserved until configuration and checkpoint selection are complete.
"""),
        cell("code", """for method, output_dir, upstream in (
        ('bicubic', Path('/kaggle/working/runs'), None),
        ('sparnet', sparnet_dir, 'external/Face-SPARNet'),
        ('hifacegan', hiface_dir, 'external/Face-Renovation')):
    command = ['python', '-m', 'tools.evaluate', '--pairs', str(benchmark_pairs),
               '--method', method, '--output', str(output_dir / f'{method}_val256.csv')]
    if upstream:
        command += ['--checkpoint', str(output_dir / 'latest.pt'),
                    '--upstream', upstream,
                    '--samples-dir', str(output_dir / 'samples')]
    subprocess.run(command, check=True)
"""),
        cell("code", """subprocess.run(['python', '-m', 'tools.compare_results',
                '--bicubic', '/kaggle/working/runs/bicubic_val256.csv',
                '--sparnet', str(sparnet_dir / 'sparnet_val256.csv'),
                '--hifacegan', str(hiface_dir / 'hifacegan_val256.csv'),
                '--output', '/kaggle/working/runs/pilot_comparison.json'], check=True)
"""),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                 "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    output = Path("kaggle/Face_SR_Pilot.ipynb")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
