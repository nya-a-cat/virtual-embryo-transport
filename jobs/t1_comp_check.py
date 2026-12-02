"""Sanity check of the tilt's composition effect: resampled cell-type shares of the carrier under several
tilt settings, beside the carrier's own shares and (for carrier E9.5) the true E10.5 shares."""
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import tilt
from vec.data import load, panel
from vec.external import direction

genes = tuple(panel("T1__val"))
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))


def shares(labels, w=None):
    types, inv = np.unique(labels, return_inverse=True)
    s = np.bincount(inv, weights=w, minlength=len(types))
    return dict(zip(types.tolist(), (s / s.sum()).round(3).tolist()))


truth = shares(load("rna", 10.5, genes).celltype)
for t in (9.5, 10.5):
    car = load("rna", t, genes)
    zb, zw, info = tilt.split_by_type(tilt.score_ext(car.X, d), car.celltype)
    base = shares(car.celltype)
    print(f"\n== carrier E{t}: own shares (top) ->", dict(sorted(base.items(), key=lambda kv: -kv[1])[:8]))
    if t == 9.5:
        print("   true E10.5 shares (top)   ->", dict(sorted(truth.items(), key=lambda kv: -kv[1])[:8]))
    for bb, bw in [(1.25, 1.25), (2.0, 0.9), (2.0, 1.5), (1.0, 1.25), (0.5, 1.25)]:
        w, ess = tilt.weights([zb, zw], [bb, bw])
        s = shares(car.celltype, w)
        top = dict(sorted(s.items(), key=lambda kv: -kv[1])[:6])
        print(f"   between={bb} within={bw} ess={ess:.0f}: Blood {base.get('Blood', 0):.3f} -> {s.get('Blood', 0):.3f} | {top}")
