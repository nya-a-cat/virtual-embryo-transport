"""Heart extrapolation: between-type / within-type external tilt. Carrier = heart E9.5.
usage: bt_heart_bw.py <board> [<board> ...]"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift
from vec.external import direction, lfc
from vec.methods import rms_radius

genes = tuple(panel("T2__heart__val_extrap"))
car = load("heart", 9.5, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
zb, zw, info = tilt.split_by_type(tilt.score_ext(car.X, d), car.celltype)
print("types", info["n_types"], "between share %.2f" % info["between_share"], info["type_means"], flush=True)
r0 = rms_radius(car.C)
N = 8393
GRID = [(0.5, 0.5, 0.6)] + list(itertools.product([1.0, 2.0, 3.0], [0.0, 0.3, 0.6], [0.6])) + [(2.0, 0.3, 0.3),
                                                                                           (2.0, 0.3, 1.0)]
for board in sys.argv[1:]:
    rows = []
    for bb, bw, lam in GRID:
        t0 = time.time()
        w, ess = tilt.weights([zb, zw], [bb, bw])
        rng = np.random.default_rng(0)
        idx = rng.choice(car.n, N, replace=True, p=w)
        X = lfc_shift(car.X[idx], L, lam)
        C = car.C[idx] + rng.normal(scale=2.0, size=(N, 3))
        C = (C - C.mean(0)) * (1.3 * r0 / rms_radius(C))
        res = evaluate(board, None, pred=(X, C))
        note = f"between={bb} within={bw} lam={lam} ess={ess:.0f}"
        rows.append({"note": note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board} {res['headline']:6.2f} +- {res['sd']:.2f} {note:42s} {sk} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(rows, open(OUT / f"heartbw_{board.replace(':', '_')}.json", "w"), indent=1)
