"""T1: pseudocount (low-count shrinkage) x tilt x lam for the count-space LFC model.
usage: bt_t1_pc.py <board> <carrier_stage>"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift, pb
from vec.external import direction, lfc

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load("rna", t_car, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
z = (car.X - pb(car.X)) @ d
z = (z - z.mean()) / z.std()
LF = {pc: lfc(genes, late=(14.5, 17.5), strains=("cd1",), pseudo=pc)[0] for pc in [0.05]}
rows = []
for pc, beta, lam in itertools.product(list(LF), [1.0, 1.25, 1.5, 2.0, 2.5], [0.3, 0.45, 0.6]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum(); ess = 1.0 / float((w ** 2).sum())
    idx = rng.choice(car.n, 5118, replace=True, p=w)
    X = lfc_shift(car.X[idx], LF[pc], lam)
    res = evaluate(board, None, pred=(X, None))
    note = f"beta={beta} lam={lam} ess={ess:.0f}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {note:28s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"t1beta2_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
