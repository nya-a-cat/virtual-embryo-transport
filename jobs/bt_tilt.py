"""Composition shift by exponential tilting: resample carrier cells with weight exp(beta * z_i), where z_i is
the standardised projection of cell i onto the external developmental direction; then move per-gene means
by lam * direction. usage: bt_tilt.py T1:val|T2:heart:val_extrap"""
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

board = sys.argv[1]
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
    times = sorted(t for _, t in b.train)
    rad = {t: rms_radius(load(b.setting, t, genes).C) for t in times}
    r_target = size_at(sorted(rad.items()), b.target[1], "last2")
rows = []
for beta, lam, final_match in itertools.product([0.0, 0.25, 0.5, 0.75], [0.0, 0.35, 0.8, 1.2, 1.6, 2.4],
                                                [True, False]):
    if (lam == 0) == final_match or (not final_match and lam > 0):
        continue
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(last.n, n, replace=True, p=w)
    X = last.X[idx]
    if final_match:
        X = match_mean(X, np.maximum(mu + lam * d, 0))
    C = None
    if b.needs_coords:
        C = last.C[idx] + rng.normal(scale=2.0, size=(n, 3))
        C = (C - C.mean(0)) * (r_target / rms_radius(C))
    res = evaluate(board, None, pred=(X, C))
    note = f"beta={beta} lam={lam} match={final_match}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f}±{res['sd']:.2f} {note:34s} {sk} ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / f"tilt_{board.replace(':', '_')}.json", "w"), indent=1)
best = max(rows, key=lambda r: r["headline"])
print("BEST", round(best["headline"], 2), best["note"])
