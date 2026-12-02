"""T1: variants of the external tilt score. (a) between-type vs within-type strength, using our own official
cell-type labels of the carrier; (b) gene-weighted projections. Carrier E9.5.
usage: bt_t1_type.py <board> [<board> ...]"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift, pb
from vec.external import direction, lfc

genes = tuple(panel("T1__val"))
car = load("rna", 9.5, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
mu = pb(car.X)
rng0 = np.random.default_rng(1)
var = car.X[rng0.choice(car.n, 4000, replace=False)].var(0)
std = lambda z: (z - z.mean()) / (z.std() + 1e-9)
Z = {"ext": tilt.score_ext(car.X, d),
     "lfcclip": std((car.X - mu) @ np.clip(L, -3, 3)),
     "whiten": std((car.X - mu) @ (d / (var + 0.1))),
     "sqrtw": std((car.X - mu) @ (d / np.sqrt(var + 0.05)))}
types, inv = np.unique(car.celltype, return_inverse=True)
zbar = np.array([Z["ext"][inv == k].mean() for k in range(len(types))])
zb = zbar[inv]                      # between-type part (not re-standardised: same units as z_ext)
zw = Z["ext"] - zb                  # within-type residual
print("types", len(types), "between-type share of variance %.2f" % (zb.var() / Z["ext"].var()), flush=True)
print({t: round(float(v), 2) for t, v in sorted(zip(types, zbar), key=lambda kv: -kv[1])}, flush=True)

CONFIGS = [("ext", [Z["ext"]], [1.25])]
CONFIGS += [(f"{k} b={b}", [Z[k]], [b]) for k in ("lfcclip", "whiten", "sqrtw") for b in (1.0, 1.5)]
CONFIGS += [(f"between={bb} within={bw}", [zb, zw], [bb, bw])
            for bb, bw in [(1.25, 0.0), (2.0, 0.0), (3.0, 0.0), (2.0, 0.6), (2.0, 1.25), (3.0, 1.25), (1.25, 2.0),
                           (0.0, 1.25)]]
for board in sys.argv[1:]:
    rows = []
    for name, scores, betas in CONFIGS:
        t0 = time.time()
        w, ess = tilt.weights(scores, betas)
        idx = np.random.default_rng(0).choice(car.n, 5118, replace=True, p=w)
        X = lfc_shift(car.X[idx], L, 0.3)
        res = evaluate(board, None, pred=(X, None))
        note = f"{name} ess={ess:.0f}"
        rows.append({"note": note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board} {res['headline']:6.2f} +- {res['sd']:.2f} {note:34s} {sk} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(rows, open(OUT / f"t1type_{board.replace(':', '_')}.json", "w"), indent=1)
