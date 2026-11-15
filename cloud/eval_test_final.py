"""Run the final 2,824-image CelebA-HQ test evaluation across all four methods."""

import modal


CODE_ARCHIVE = "artifacts/face_sr_code.zip"
OUTPUT_RUN = "deep_learning_face_sr/final_test_2824_v1"

SPARNET_CKPT = "/runs/deep_learning_face_sr/celebahq_l1_pilot_v2/sparnet/latest.pt"
HIFACE_CKPT = "/runs/deep_learning_face_sr/hifacegan_stable_gate_v2/hifacegan/latest.pt"
PSFRGAN_CKPT = "/runs/deep_learning_face_sr/psfrgan_gate_v1/psfrgan/step010000.pt"
FPN_CKPT = "/runs/deep_learning_face_sr/psfrgan_gate_v1/fpn/latest.pt"

EXPECTED_MANIFEST_SHA256 = "1b3c0a29d4618dbfa2c603e86f4ab713b64fb29f7679aacd86b270165d83e5c7"
EXPECTED_TEST_CONTENT_SHA256 = "b01164ff9e85e064978fe7310e11449ca4a943132b12ae4992339d800806aa2f"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "numpy==1.26.4",
        "pillow==12.3.0",
        "lpips==0.1.4",
    )
    .run_commands('python -c "import lpips; lpips.LPIPS(net=\'alex\', version=\'0.1\')"')
    .add_local_file(CODE_ARCHIVE, "/root/face_sr_code.zip")
)
app = modal.App("deep-face-sr-final-test")
data_volume = modal.Volume.from_name("face-sr-data-v2")
runs_volume = modal.Volume.from_name("face-sr-runs-v2")


def _sha256_path(path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_checkpoints() -> dict:
    from pathlib import Path
    import torch

    paths = {
        "sparnet": Path(SPARNET_CKPT),
        "hifacegan": Path(HIFACE_CKPT),
        "psfrgan": Path(PSFRGAN_CKPT),
        "psfr_fpn": Path(FPN_CKPT),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint missing ({name}): {path}")

    hashes = {name: _sha256_path(path) for name, path in paths.items()}
    spar = torch.load(paths["sparnet"], map_location="cpu", weights_only=False)
    hiface = torch.load(paths["hifacegan"], map_location="cpu", weights_only=False)
    psfr = torch.load(paths["psfrgan"], map_location="cpu", weights_only=False)
    fpn = torch.load(paths["psfr_fpn"], map_location="cpu", weights_only=False)

    if spar["step"] != 25_000 or spar["identity"]["model"] != "SPARNet-x4-L1":
        raise ValueError(f"Unexpected SPARNet checkpoint: step={spar['step']}, id={spar['identity']}")
    if hiface["step"] != 10_000 or hiface["identity"]["model"] != "HiFaceGAN-x4-L1":
        raise ValueError(f"Unexpected HiFaceGAN checkpoint: step={hiface['step']}, id={hiface['identity']}")
    if fpn["step"] != 10_000 or fpn["identity"]["model"] != "PSFR-FPN-x4":
        raise ValueError(f"Unexpected FPN checkpoint: step={fpn['step']}, id={fpn['identity']}")
    if psfr["step"] != 10_000 or psfr["identity"]["model"] != "PSFRGAN-x4-L1":
        raise ValueError(f"Unexpected PSFRGAN checkpoint: step={psfr['step']}, id={psfr['identity']}")
    psfr_fpn_meta = psfr["identity"].get("fpn", {})
    if psfr_fpn_meta.get("step") != 10_000:
        raise ValueError(f"PSFRGAN FPN step is not 10,000: {psfr_fpn_meta}")
    if psfr_fpn_meta.get("checkpoint_sha256") != hashes["psfr_fpn"]:
        raise ValueError("PSFRGAN FPN checkpoint_sha256 does not match fpn/latest.pt")

    return {
        "sparnet": {
            "path": SPARNET_CKPT,
            "sha256": hashes["sparnet"],
            "step": spar["step"],
            "identity": spar["identity"],
        },
        "hifacegan": {
            "path": HIFACE_CKPT,
            "sha256": hashes["hifacegan"],
            "step": hiface["step"],
            "identity": hiface["identity"],
        },
        "psfrgan": {
            "path": PSFRGAN_CKPT,
            "sha256": hashes["psfrgan"],
            "step": psfr["step"],
            "identity": psfr["identity"],
        },
        "psfr_fpn": {
            "path": FPN_CKPT,
            "sha256": hashes["psfr_fpn"],
            "step": fpn["step"],
            "identity": fpn["identity"],
        },
    }


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=600,
    volumes={"/runs": runs_volume.with_mount_options(read_only=True)},
)
def verify_checkpoints() -> dict:
    return _audit_checkpoints()


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=5400,
    volumes={
        "/source": data_volume.with_mount_options(read_only=True),
        "/runs": runs_volume,
    },
)
def run_final_test() -> dict:
    import csv
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    project = Path("/root/face_sr_project")
    project.mkdir(exist_ok=True)
    with zipfile.ZipFile("/root/face_sr_code.zip") as archive:
        archive.extractall(project)
    os.chdir(project)

    manifest_sha = _sha256_path(Path("data/manifest.csv"))
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")

    checkpoints = _audit_checkpoints()

    source = Path("/source/CelebAMask-HQ/CelebA-HQ-img")
    output = Path("/runs") / OUTPUT_RUN
    output.mkdir(parents=True, exist_ok=True)
    completed = output / "comparison_test2824.json"
    info_path = output / "test_run_info.json"
    if completed.is_file() and info_path.is_file():
        return json.loads(info_path.read_text(encoding="utf-8"))

    def run(*arguments: str) -> None:
        print("RUN", " ".join(arguments), flush=True)
        subprocess.run([sys.executable, "-m", *arguments], check=True)

    test_pairs_dir = Path("/tmp/test_pairs_2824")
    run(
        "tools.build_pairs",
        "--manifest", "data/manifest.csv",
        "--sources", "data/sources.json",
        "--workers", "4",
        "--source-root", f"celebamask_hq={source}",
        "--benchmark", "benchmarks/celebahq_test_2824.json",
        "--output-dir", str(test_pairs_dir),
    )

    pairs_csv_sha = _sha256_path(test_pairs_dir / "pairs.csv")
    recipe_sha = _sha256_path(test_pairs_dir / "recipe.json")
    with (test_pairs_dir / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        pair_rows = list(csv.DictReader(stream))
    if len(pair_rows) != 2824 or any(row["split"] != "test" for row in pair_rows):
        raise ValueError(f"Expected 2,824 test rows, got {len(pair_rows)}")
    content_digest = hashlib.sha256(
        "\n".join(
            f"{row['source']},{row['image_id']},{row['hr_sha256']},{row['lr_sha256']}"
            for row in pair_rows
        ).encode("utf-8")
    ).hexdigest()
    if content_digest != EXPECTED_TEST_CONTENT_SHA256:
        raise ValueError(
            f"Test pairs content digest differs from local frozen pairs: {content_digest}"
        )

    methods = (
        ("bicubic", None, None, "bicubic_test2824.csv"),
        ("sparnet", SPARNET_CKPT, "external/Face-SPARNet", "sparnet_step25000_test2824.csv"),
        ("hifacegan", HIFACE_CKPT, "external/Face-Renovation", "hifacegan_step10000_test2824.csv"),
        ("psfrgan", PSFRGAN_CKPT, "external/PSFRGAN", "psfrgan_step10000_test2824.csv"),
    )

    try:
        summaries = {}
        csv_paths = {}
        sample_dirs = {}
        for method, ckpt_path, upstream, csv_name in methods:
            out_csv = output / csv_name
            out_json = out_csv.with_suffix(".json")
            samples_dir = output / "samples_12" / method
            csv_paths[method] = out_csv
            sample_dirs[method] = samples_dir
            if not (out_csv.is_file() and out_json.is_file() and samples_dir.is_dir()
                    and len(list(samples_dir.glob("*.png"))) == 12):
                cmd = [
                    "tools.evaluate",
                    "--pairs", str(test_pairs_dir),
                    "--split", "test",
                    "--method", method,
                    "--output", str(out_csv),
                    "--samples-dir", str(samples_dir),
                    "--sample-ids", "benchmarks/celebahq_test_vis_12.json",
                    "--lpips",
                    "--lpips-net", "alex",
                ]
                if ckpt_path is not None:
                    cmd.extend(["--checkpoint", ckpt_path])
                if upstream is not None:
                    cmd.extend(["--upstream", upstream])
                run(*cmd)
                runs_volume.commit()
            summaries[method] = json.loads(out_json.read_text(encoding="utf-8"))

        pairs_csv_sha_after = _sha256_path(test_pairs_dir / "pairs.csv")
        if pairs_csv_sha_after != pairs_csv_sha:
            raise RuntimeError("Test pairs.csv changed during evaluation")

        run(
            "tools.compare_results",
            "--bicubic", str(csv_paths["bicubic"]),
            "--sparnet", str(csv_paths["sparnet"]),
            "--hifacegan", str(csv_paths["hifacegan"]),
            "--psfrgan", str(csv_paths["psfrgan"]),
            "--repeats", "2000",
            "--seed", "42",
            "--output", str(completed),
        )
        comparison = json.loads(completed.read_text(encoding="utf-8"))

        comparisons_dir = output / "comparisons_12"
        run(
            "tools.make_comparison_grid",
            "--pairs", str(test_pairs_dir),
            "--split", "test",
            "--ids", "benchmarks/celebahq_test_vis_12.json",
            "--bicubic-dir", str(sample_dirs["bicubic"]),
            "--sparnet-dir", str(sample_dirs["sparnet"]),
            "--hifacegan-dir", str(sample_dirs["hifacegan"]),
            "--psfrgan-dir", str(sample_dirs["psfrgan"]),
            "--bicubic-csv", str(csv_paths["bicubic"]),
            "--sparnet-csv", str(csv_paths["sparnet"]),
            "--hifacegan-csv", str(csv_paths["hifacegan"]),
            "--psfrgan-csv", str(csv_paths["psfrgan"]),
            "--output-dir", str(comparisons_dir),
        )

        # Save immutable test metadata & sha sums
        test_recipe = json.loads((test_pairs_dir / "recipe.json").read_text(encoding="utf-8"))
        (output / "test_pairs_recipe.json").write_text(
            json.dumps(test_recipe, indent=2) + "\n", encoding="utf-8"
        )
        info = {
            "status": "final_test_complete",
            "output": str(output),
            "split": "test",
            "count": 2824,
            "manifest_sha256": manifest_sha,
            "test_benchmark_sha256": _sha256_path(Path("benchmarks/celebahq_test_2824.json")),
            "vis_12_benchmark_sha256": _sha256_path(Path("benchmarks/celebahq_test_vis_12.json")),
            "test_pairs_csv_sha256": pairs_csv_sha,
            "test_pairs_csv_sha256_after": pairs_csv_sha_after,
            "test_pairs_recipe_sha256": recipe_sha,
            "test_pairs_content_sha256": content_digest,
            "checkpoints": checkpoints,
            "summaries": summaries,
            "comparison": comparison,
        }
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        runs_volume.commit()
        return info
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main(verify_only: bool = False):
    import json
    from pathlib import Path

    if verify_only:
        verified = verify_checkpoints.remote()
        Path("runs/final_test_2824_v1").mkdir(parents=True, exist_ok=True)
        Path("runs/final_test_2824_v1/verified_checkpoints.json").write_text(
            json.dumps(verified, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(verified, indent=2))
        return

    result = run_final_test.remote()
    Path("runs/final_test_2824_v1").mkdir(parents=True, exist_ok=True)
    Path("runs/final_test_2824_v1/test_run_info.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
