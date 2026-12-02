"""Robustness of the external tilt: how much of it is carried by haemoglobin genes (possible ambient-RNA
signal in the external late-stage droplets)? Prints the top genes of the direction, then scores the fold with
the haemoglobin genes removed from the direction. Carrier E9.5."""
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import tilt
from vec.data import load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift
from vec.external import direction, lfc

genes = tuple(panel("T1__val"))
car = load("rna", 9.5, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
order = np.argsort(d)
print("direction top up:  ", [(genes[i], round(float(d[i]), 2)) for i in order[::-1][:25]])
print("direction top down:", [(genes[i], round(float(d[i]), 2)) for i in order[:25]])
hb = np.array([bool(re.match(r"^(Hb[abqez]|Alas2$|Slc4a1$|Gypa$|Snca$|Bpgm$)", g)) for g in genes])
print("haemoglobin-like genes:", [g for g, m in zip(genes, hb) if m], "share of |d|^2: %.3f" %
      (float((d[hb] ** 2).sum()) / float((d ** 2).sum())), flush=True)

blood = car.celltype == "Blood"
for name, dd, LL in [("full", d, L), ("no-Hb in tilt", np.where(hb, 0, d), L),
                     ("no-Hb in tilt and LFC", np.where(hb, 0, d), np.where(hb, 0, L))]:
    zb, zw, info = tilt.split_by_type(tilt.score_ext(car.X, dd), car.celltype)
    for bb, bw in [(2.0, 0.9), (1.25, 1.25)]:
        t0 = time.time()
        w, ess = tilt.weights([zb, zw], [bb, bw])
        idx = np.random.default_rng(0).choice(car.n, 5118, replace=True, p=w)
        X = lfc_shift(car.X[idx], LL, 0.3)
        for board in ("T1:fold_ref8.5", "T1:val"):
            res = evaluate(board, None, pred=(X, None))
            print(f"{name:22s} between={bb} within={bw} blood {blood.mean():.3f}->{float(w[blood].sum()):.3f} "
                  f"{board} {res['headline']:6.2f}", {k: round(v, 2) for k, v in res["skill"].items()},
                  f"({time.time() - t0:.0f}s)", flush=True)
