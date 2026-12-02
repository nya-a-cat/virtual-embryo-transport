"""Heart extrapolation: tilt x count-space LFC x radius multiplier x cell count, carrier = last stage.
usage: bt_heart2.py <board> <carrier_stage>"""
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
from vec.methods import rms_radius

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load("heart", t_car, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
z = (car.X - pb(car.X)) @ d
z = (z - z.mean()) / z.std()
r0 = rms_radius(car.C)
rows = []
for beta, lam, rmul, n in itertools.product([0.25, 0.5], [0.0, 0.3, 0.6], [1.0, 1.15, 1.3], [8393, 4000]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, n, replace=True, p=w)
    X = car.X[idx]
    if lam:
        X = lfc_shift(X, L, lam)
    C = car.C[idx] + rng.normal(scale=2.0, size=(n, 3))
    C = (C - C.mean(0)) * (rmul * r0 / rms_radius(C))
    res = evaluate(board, None, pred=(X, C))
    note = f"beta={beta} lam={lam} rmul={rmul} n={n}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {note:36s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"heart2_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
