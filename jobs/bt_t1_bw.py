"""T1: between-type / within-type external tilt, refined grid.
usage: bt_t1_bw.py <carrier_stage> <board> [<board> ...]"""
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

t_car = float(sys.argv[1])
genes = tuple(panel("T1__val"))
car = load("rna", t_car, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
zb, zw, info = tilt.split_by_type(tilt.score_ext(car.X, d), car.celltype)
print("carrier", t_car, "types", info["n_types"], "between share %.2f" % info["between_share"], flush=True)
GRID = list(itertools.product([1.5, 2.0, 2.5], [0.3, 0.6, 0.9], [0.3])) + [(2.0, 0.6, 0.0), (2.0, 0.6, 0.6),
                                                                         (2.5, 0.6, 0.6)]
for board in sys.argv[2:]:
    rows = []
    for bb, bw, lam in GRID:
        t0 = time.time()
        w, ess = tilt.weights([zb, zw], [bb, bw])
        idx = np.random.default_rng(0).choice(car.n, 5118, replace=True, p=w)
        X = lfc_shift(car.X[idx], L, lam) if lam else car.X[idx]
        res = evaluate(board, None, pred=(X, None))
        note = f"between={bb} within={bw} lam={lam} ess={ess:.0f}"
        rows.append({"note": note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board} {res['headline']:6.2f} +- {res['sd']:.2f} {note:42s} {sk} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(rows, open(OUT / f"t1bw_{t_car}_{board.replace(':', '_')}.json", "w"), indent=1)
