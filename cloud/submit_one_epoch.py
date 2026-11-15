"""Submit the deployed one-epoch training Function without owning its lifecycle."""

import modal


launcher = modal.App("deep-face-sr-one-epoch-launcher")


@launcher.local_entrypoint()
def main():
    deployed = modal.Function.from_name(
        "deep-face-sr-celebahq-one-epoch", "train_one_epoch"
    )
    call = deployed.spawn()
    print(call.object_id)
