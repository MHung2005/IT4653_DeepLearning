"""Vendored model architectures used by the face super-resolution project.

The code in this package is adapted from three upstream repositories.  Only the
network definitions needed to build the project's x4 models are bundled here;
the original training loops, dataloaders, and metric packages are not.

Upstream revisions (also recorded in the adapters as ``UPSTREAM_COMMIT``):

* ``hifacegan`` — [Face-Renovation](https://github.com/Lotayou/Face-Renovation) @ d7996608de9da325039ad71d6c73962941715d22
* ``sparnet``   — [Face-SPARNet](https://github.com/chaofengc/Face-SPARNet) @ b1a09862b7b8048c5a2544c9efd52461796ec895
* ``psfrgan``   — [PSFRGAN](https://github.com/chaofengc/PSFRGAN) @ ab853cdc4957abe254f2b8831cb7b01aed2f68d8

Each subpackage keeps the upstream ``LICENSE`` file.  Import changes relative
to upstream are limited to converting top-level ``models.*`` imports into
relative imports so the three architectures can coexist in one process.
"""
