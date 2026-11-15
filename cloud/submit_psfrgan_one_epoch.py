"""Submit the deployed PSFRGAN one-epoch continuation as a background call."""

import modal


launcher = modal.App("deep-face-sr-psfrgan-one-epoch-launcher")


@launcher.local_entrypoint()
def main():
    deployed = modal.Function.from_name(
        "deep-face-sr-psfrgan-one-epoch", "train_one_epoch"
    )
    call = deployed.spawn()
    print(call.object_id)
