"""Profile the pinned HiFaceGAN x4 generator on Modal T4, no face data."""

import modal


image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.6.0", "torchvision==0.21.0", "numpy==1.26.4")
         .add_local_file("artifacts/face_sr_code.zip", "/root/face_sr_code.zip"))
app = modal.App("face-sr-hifacegan-profile")


@app.function(image=image, gpu="T4", timeout=180, cpu=2, memory=8192)
def profile(ngf: int, steps: int) -> dict:
    import sys
    import time
    import zipfile

    import torch

    with zipfile.ZipFile("/root/face_sr_code.zip") as archive:
        archive.extractall("/root/face_sr_project")
    sys.path.insert(0, "/root/face_sr_project")
    from face_sr.hifacegan import make_hifacegan

    model = make_hifacegan("/root/face_sr_project/external/Face-Renovation", ngf=ngf).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(steps):
        x = torch.randn(1, 3, 128, 128, device="cuda")
        target = torch.randn(1, 3, 512, 512, device="cuda")
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            prediction = model(x)
            loss = torch.nn.functional.l1_loss(prediction, target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        timings.append(time.monotonic() - start)
    return {"gpu": torch.cuda.get_device_name(), "ngf": ngf, "steps": steps,
            "output_shape": list(prediction.shape),
            "seconds_per_step_after_warmup": sum(timings[1:]) / max(1, len(timings) - 1),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
            "generator_parameters": sum(p.numel() for p in model.parameters()),
            "torch_version": torch.__version__}


@app.local_entrypoint()
def main(ngf: int = 48, steps: int = 2):
    import json
    print(json.dumps(profile.remote(ngf, steps), indent=2))
