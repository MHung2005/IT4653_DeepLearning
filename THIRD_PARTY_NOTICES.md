# Third-party notices

This repository vendors model architecture code and the CelebAMask-HQ metadata needed to rebuild frozen splits.  The vendored trees carry their own license files and are identified by upstream commit:

| Tree | Code | Upstream | License | Revision |
| --- | --- | --- | --- | --- |
| `face_sr/models/hifacegan/` | HiFaceGAN / Face-Renovation generator, discriminator, encoder, loss, SyncBN | <https://github.com/Lotayou/Face-Renovation> | GNU GPL-3.0 | `d7996608de9da325039ad71d6c73962941715d22` |
| `face_sr/models/sparnet/` | SPARNet generator and blocks | <https://github.com/chaofengc/Face-SPARNet> | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International | `b1a09862b7b8048c5a2544c9efd52461796ec895` |
| `face_sr/models/psfrgan/` | PSFRGAN generator, ParseNet, blocks | <https://github.com/chaofengc/PSFRGAN> | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International | `ab853cdc4957abe254f2b8831cb7b01aed2f68d8` |

The adapters in `face_sr/hifacegan.py`, `face_sr/sparnet.py`, and `face_sr/psfrgan.py`, the training/evaluation pipeline, cloud runners, and this README are the original project work.  This repository currently grants no separate license for the original code unless one is added.

## Dataset

The experiments use CelebAMask-HQ with its official dataset agreement: 30,000 images, 24,183 train / 2,993 val / 2,824 test, non-commercial research use.  It is not redistributed here; download the source tree referenced by `data/sources.json` and the component-label annotations, then verify `data/manifest.csv` and the metadata in [`docs/DATA.md`](docs/DATA.md).

## Checkpoints

Released checkpoints are the original project's outputs, built from the vendored architectures above.  See [`checkpoints/manifest.json`](checkpoints/manifest.json) for per-file provenance and [`checkpoints/README.md`](checkpoints/README.md) for upload/fetch instructions.
