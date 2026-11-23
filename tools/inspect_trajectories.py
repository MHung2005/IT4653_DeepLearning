import json
from pathlib import Path

def print_validation_trajectories():
    for arch in ["sparnet", "hifacegan", "psfrgan"]:
        print(f"\n{'='*25} {arch.upper()} Validation Trajectory {'='*25}")
        print(f"{'Step':>6} | {'Macro LPIPS':>12} | {'Macro PSNR':>11} | {'Macro SSIM':>11} | {'Mild LPIPS':>11} | {'Med LPIPS':>11} | {'Sev LPIPS':>11}")
        print("-" * 88)

        # Collect all validation files
        arch_dir = Path(f"runs/track_b_b3_v1/{arch}")
        val_files = sorted(arch_dir.glob("val_step_*.json"))

        # Also include step 0 from training_summary or candidate_registry
        reg_file = arch_dir / f"candidate_registry_{arch}.json"
        if reg_file.exists():
            reg = json.loads(reg_file.read_text())
            step0 = next((c for c in reg.get("candidates", []) if c.get("adaptation_step") == 0), None)
            if step0:
                pt = step0.get("per_tier_means", {})
                print(f"{0:6d} | {step0['macro_mean_lpips']:12.4f} | {step0['macro_mean_psnr_rgb']:11.4f} | {step0['macro_mean_ssim_rgb']:11.4f} | "
                      f"{pt.get('val256_mild', {}).get('lpips', 0.0):11.4f} | {pt.get('val256_medium', {}).get('lpips', 0.0):11.4f} | {pt.get('val256_severe', {}).get('lpips', 0.0):11.4f} (baseline)")

        for vf in val_files:
            data = json.loads(vf.read_text())
            step = data.get("adaptation_step", data.get("step"))
            pt = data.get("per_tier", data.get("per_tier_means", {}))
            mild_lpips = pt.get("val256_mild", {}).get("lpips_mean", pt.get("val256_mild", {}).get("lpips", 0.0))
            med_lpips = pt.get("val256_medium", {}).get("lpips_mean", pt.get("val256_medium", {}).get("lpips", 0.0))
            sev_lpips = pt.get("val256_severe", {}).get("lpips_mean", pt.get("val256_severe", {}).get("lpips", 0.0))
            print(f"{step:6d} | {data['macro_mean_lpips']:12.4f} | {data['macro_mean_psnr_rgb']:11.4f} | {data['macro_mean_ssim_rgb']:11.4f} | "
                  f"{mild_lpips:11.4f} | {med_lpips:11.4f} | {sev_lpips:11.4f}")

if __name__ == "__main__":
    print_validation_trajectories()
