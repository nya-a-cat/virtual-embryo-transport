"""T1: own carrier (tilt + count-space LFC) mixed with a fraction p of platform-corrected external late cells.
usage: bt_extcells.py <board> <carrier_stage>"""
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
from vec.external import corrected_cells, direction, lfc

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
car = load(b.setting, t_car, genes)
e95 = load("rna", 9.5, genes).X
mu = pb(car.X)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L1, _ = lfc(genes, strains=("cd1",))
z = (car.X - mu) @ d
z = (z - z.mean()) / (z.std() + 1e-9)
EXT = {w: corrected_cells(genes, e95, late=w) for w in [(14.5, 14.5), (14.5, 15.5)]}
print({w: v.shape for w, v in EXT.items()}, flush=True)
N = 5118
rows = []
for win, p, lam in itertools.product(list(EXT), [0.0, 0.03, 0.06, 0.1, 0.15, 0.25], [0.5, 0.8]):
    t0 = time.time()
    rng = np.random.default_rng(0)
    k = int(round(p * N))
    w = np.exp(0.25 * z); w /= w.sum()
    idx = rng.choice(car.n, N - k, replace=True, p=w)
    X = lfc_shift(car.X[idx], L1, lam)
    if k:
        E = EXT[win]
        X = np.vstack([X, E[rng.choice(E.shape[0], k, replace=E.shape[0] < k)]])
    res = evaluate(board, None, pred=(X, None))
    note = f"ext={win} p={p} lam={lam}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{kk[:6]}={v:.2f}" for kk, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {note:36s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"extcells_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
