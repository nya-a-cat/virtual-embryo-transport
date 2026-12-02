"""Count-space LFC shift vs log-mean scaling, with tilt. usage: bt_lfc.py <board> <carrier_stage>"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift, match_mean, pb
from vec.external import direction, lfc
from vec.methods import rms_radius

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load(b.setting, t_car, genes)
mu = pb(car.X)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L1, _ = lfc(genes, strains=("cd1",))
L2, have2 = lfc(genes, strains=("c57bl6",), early=(14.5, 14.5), late=(16.5, 17.5))  # no E9.5 in C57: sign check only
agree = np.where(have2, (np.sign(L1) == np.sign(L2)).astype(np.float32), 0.5)
z = (car.X - mu) @ d
z = (z - z.mean()) / (z.std() + 1e-9)
n = 5118 if b.task == "T1" else 8393
rows = []
for beta, mode, lam in itertools.product([0.25, 0.5], ["lfc", "lfc_agree", "lfc_norenorm", "scale"],
                                         [0.1, 0.2, 0.35, 0.5, 0.8]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, n, replace=True, p=w)
    X = car.X[idx]
    if mode == "scale":
        X = match_mean(X, np.maximum(mu + 2 * lam * d, 0))
    elif mode == "lfc":
        X = lfc_shift(X, L1, lam)
    elif mode == "lfc_agree":
        X = lfc_shift(X, L1 * agree, lam)
    else:
        X = lfc_shift(X, L1, lam, renorm=False)
    C = None
    if b.needs_coords:
        C = car.C[idx] + rng.normal(scale=2.0, size=(n, 3))
        C = C - C.mean(0)
    res = evaluate(board, None, pred=(X, C))
    note = f"beta={beta} {mode} lam={lam}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f}±{res['sd']:.2f} {note:34s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"lfc_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
