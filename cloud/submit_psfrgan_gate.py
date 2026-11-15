"""Submit the deployed PSFRGAN gate as a durable background call."""

import modal


launcher = modal.App("deep-face-sr-psfrgan-gate-launcher")


@launcher.local_entrypoint()
def main():
    deployed = modal.Function.from_name("deep-face-sr-psfrgan-gate", "train_gate")
    call = deployed.spawn()
    print(call.object_id)
