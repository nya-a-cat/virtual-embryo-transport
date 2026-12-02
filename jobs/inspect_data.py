"""Print the structure of every downloaded h5ad (backed mode, cheap)."""
from pathlib import Path

import anndata as ad
import numpy as np

for p in sorted(Path("/content/vec/data").rglob("*.h5ad")):
    a = ad.read_h5ad(p, backed="r")
    print("=" * 100)
    print(p.relative_to("/content/vec/data"), a.shape, "X:", type(a.X).__name__)
    print("  obs:", {c: str(a.obs[c].dtype) for c in a.obs.columns})
    for c in ("celltype", "stage", "genotype", "sample_id", "section", "slide", "embryo"):
        if c in a.obs:
            vc = a.obs[c].value_counts()
            print(f"  {c}: n={len(vc)} top={dict(vc.head(8))}")
    print("  obsm:", {k: a.obsm[k].shape for k in a.obsm.keys()})
    print("  layers:", list(a.layers.keys()), "uns:", list(a.uns.keys())[:10])
    sub = a.X[:200]
    sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
    print("  X sample: min %.3f max %.3f frac0 %.3f int-like %s" % (sub.min(), sub.max(), (sub == 0).mean(),
                                                                     bool(np.allclose(sub, np.round(sub)))))
    if "spatial_3D" in a.obsm:
        C = np.asarray(a.obsm["spatial_3D"])
        print("  spatial_3D range:", C.min(0).round(1), C.max(0).round(1))
    a.file.close()
