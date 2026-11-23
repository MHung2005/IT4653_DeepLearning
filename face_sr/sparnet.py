"""Load the vendored SPARNet generator at a pinned revision."""

from pathlib import Path

from .models.sparnet import SPARNet


UPSTREAM_COMMIT = "b1a09862b7b8048c5a2544c9efd52461796ec895"


def make_sparnet(upstream: str | Path | None = None, *, min_ch: int = 32, max_ch: int = 128,
                 res_depth: int = 10):
    """Build SPARNet from the bundled model code.

    ``upstream`` is accepted for backwards compatibility with older scripts and
    is ignored: the pinned upstream sources now live in ``face_sr.models.sparnet``.
    """
    del upstream
    return SPARNet(min_ch=min_ch, max_ch=max_ch, in_size=128, out_size=512,
                   min_feat_size=16, res_depth=res_depth, norm_type="bn",
                   att_name="spar")
