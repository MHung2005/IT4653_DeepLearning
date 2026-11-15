"""Submit the deployed guarded HiFaceGAN gate as a durable background call."""

import modal


launcher = modal.App("deep-face-sr-hiface-gate-launcher")


@launcher.local_entrypoint()
def main():
    deployed = modal.Function.from_name("deep-face-sr-hiface-stable-gate-v2", "train_gate")
    call = deployed.spawn()
    print(call.object_id)
