"""T1: late-window / strain-pooling / tilt-direction grid for the count-space LFC model.
usage: bt_lfc3.py <board> <carrier_stage>"""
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
from vec.external import lfc

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load(b.setting, t_car, genes)
mu = pb(car.X)
N = 5118
LF = {}
for late, ls in itertools.product([(14.5, 15.5), (14.5, 17.5), (14.5, 18.5), (14.5, 22.5)],
                                  [("cd1",), ("cd1", "c57bl6")]):
    LF[(late, ls)] = lfc(genes, late=late, strains=("cd1",), late_strains=ls)[0]
rows = []
for (late, ls), beta, lam in itertools.product(list(LF), [0.25, 0.35], [0.6, 0.8, 1.0]):
    t0 = time.time()
    L = LF[(late, ls)]
    z = np.log1p(np.expm1(car.X.astype(np.float64)) @ np.maximum(L, 0) + 1) \
        - np.log1p(np.expm1(car.X.astype(np.float64)) @ np.maximum(-L, 0) + 1)
    z = (z - z.mean()) / (z.std() + 1e-9)
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, N, replace=True, p=w)
    X = lfc_shift(car.X[idx], L, lam)
    res = evaluate(board, None, pred=(X, None))
    note = f"late={late} strains={'+'.join(ls)} beta={beta} lam={lam}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {note:56s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"lfc3_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
