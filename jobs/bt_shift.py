"""Mean scaling vs switch-on/off shifting (expr.shift_detect) at fixed tilt. usage: bt_shift.py <board> <beta>"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import match_mean, pb, shift_detect
from vec.external import direction
from vec.methods import rms_radius, size_at

board, beta = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
last = load(*b.ref, genes)
mu = pb(last.X)
d, have = direction(genes, late=(14.5, 17.5), strains=("cd1",))
z = (last.X - mu) @ d
z = (z - z.mean()) / (z.std() + 1e-9)
n = 2000 if b.task == "T1" else 8393
r_target = None
if b.needs_coords:
    rad = {t: rms_radius(load(b.setting, t, genes).C) for _, t in b.train}
    r_target = size_at(sorted(rad.items()), b.target[1], "last2")
rows = []
for mode, lam in itertools.product(["scale", "detect1.2", "detect1.5", "detect2"], [0.8, 1.2, 1.6, 2.4]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(last.n, n, replace=True, p=w)
    X = last.X[idx]
    tgt = np.maximum(mu + lam * d, 0)
    X = match_mean(X, tgt) if mode == "scale" else shift_detect(X, tgt, z[idx], cap=float(mode[6:]), rng=rng)
    C = None
    if b.needs_coords:
        C = last.C[idx] + rng.normal(scale=2.0, size=(n, 3))
        C = (C - C.mean(0)) * (r_target / rms_radius(C))
    res = evaluate(board, None, pred=(X, C))
    note = f"{mode} lam={lam} beta={beta}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f}±{res['sd']:.2f} {note:30s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"shift_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
