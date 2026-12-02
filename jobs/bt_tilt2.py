"""Tilt + external direction where the carrier is the LAST observed stage and the scoring reference may be an
earlier stage (b.ref). usage: bt_tilt2.py <board> <carrier_stage>"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import match_mean, pb
from vec.external import direction
from vec.methods import rms_radius, size_at

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load(b.setting, t_car, genes)
mu = pb(car.X)
d, have = direction(genes, late=(14.5, 17.5), strains=("cd1",))
z = (car.X - mu) @ d
z = (z - z.mean()) / (z.std() + 1e-9)
n = 5118 if b.task == "T1" else 8393
rows = []
for beta, lam, rmode in itertools.product([0.0, 0.25, 0.5, 0.75], [0.0, 0.4, 0.8, 1.2, 1.6],
                                          ["copy", "time"] if b.needs_coords else ["none"]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, n, replace=True, p=w)
    X = car.X[idx]
    if lam > 0:
        X = match_mean(X, np.maximum(mu + lam * d, 0))
    C = None
    if b.needs_coords:
        C = car.C[idx] + rng.normal(scale=2.0, size=(n, 3))
        C = C - C.mean(0)
        if rmode == "time":
            rad = {t: rms_radius(load(b.setting, t, genes).C) for _, t in b.train}
            C = C * (size_at(sorted(rad.items()), b.target[1], "last2") / rms_radius(C))
    res = evaluate(board, None, pred=(X, C))
    note = f"beta={beta} lam={lam} radius={rmode}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f}±{res['sd']:.2f} {note:34s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"tilt2_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
