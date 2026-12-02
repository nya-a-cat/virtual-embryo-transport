"""Integrity report of the external heart files on this VM: shapes, stage counts, a content fingerprint and
the raw download sizes / gzip integrity. Compare against the reference values recorded in docs/STATUS.md."""
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np

EXT = Path("/content/vec/data/external")
for p in sorted(EXT.glob("raw_*")):
    ok = subprocess.run(["gzip", "-t", str(p)]).returncode == 0 if p.suffix == ".gz" else None
    print(f"{p.name:34s} {p.stat().st_size:>12d} bytes  gzip_ok={ok}")
for s in ("cd1", "c57bl6"):
    a = ad.read_h5ad(EXT / f"ucsc_heart_{s}.h5ad")
    st = a.obs["stage"].astype(float)
    X = a.X
    print(f"\n{s}: shape {a.shape}, nnz {X.nnz}, sum {float(X.sum()):.3f}, max {float(X.max()):.3f}")
    print("  stages:", dict(st.value_counts().sort_index()))
    lib = np.asarray(np.expm1(X).sum(1)).ravel()
    print("  library size after normalisation: median %.1f, min %.1f, max %.1f" % (np.median(lib), lib.min(), lib.max()))
    print("  first genes:", list(a.var_names[:6]), " first cells:", list(a.obs_names[:3]))
