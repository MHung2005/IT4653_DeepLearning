"""Load the author's SPARNet generator at a pinned revision."""

import sys
import hashlib
from pathlib import Path


UPSTREAM_COMMIT = "b1a09862b7b8048c5a2544c9efd52461796ec895"
UPSTREAM_SHA256 = {
    "sparnet.py": "1a5efb15ce13d4e3b89bb42d14752a275beaa2bce7ee19956263d59d652d23e1",
    "blocks.py": "c4bd46e3c939d16a511f97da83ebd19d00b32af64ddaf6c298cf587c2d725c5e",
}


def make_sparnet(upstream: str | Path, *, min_ch: int = 32, max_ch: int = 128,
                 res_depth: int = 10):
    root = Path(upstream).resolve()
    for name, expected in UPSTREAM_SHA256.items():
        source = root / "models" / name
        if not source.is_file():
            raise FileNotFoundError(f"SPARNet upstream missing at {root}; run tools/fetch_upstreams.py")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SPARNet upstream file differs from pinned version: {source}")
    # The original implementation uses absolute `models.*` imports.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from models.sparnet import SPARNet

    return SPARNet(min_ch=min_ch, max_ch=max_ch, in_size=128, out_size=512,
                   min_feat_size=16, res_depth=res_depth, norm_type="bn",
                   att_name="spar")
