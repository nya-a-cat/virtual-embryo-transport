"""T1: combine external tilt with own-data tilts (own step direction, stage-classifier density ratio).
Carrier E9.5, previous stage E8.5. usage: bt_t1_own.py <board> [<board> ...]"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import tilt
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift
from vec.external import direction, lfc

genes = tuple(panel("T1__val"))
car, prev = load("rna", 9.5, genes), load("rna", 8.5, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
t0 = time.time()
Z = {"ext": tilt.score_ext(car.X, d), "own": tilt.score_own(car.X, prev.X), "lr": tilt.score_lr(car.X, prev.X)}
print("scores ready (%.0fs); corr ext-own %.2f ext-lr %.2f own-lr %.2f" % (
    time.time() - t0, np.corrcoef(Z["ext"], Z["own"])[0, 1], np.corrcoef(Z["ext"], Z["lr"])[0, 1],
    np.corrcoef(Z["own"], Z["lr"])[0, 1]), flush=True)
GRID = [(be, kind, bo, lam) for be, (kind, bo), lam in itertools.product(
    [0.0, 0.75, 1.25], [("own", 0.0), ("own", 0.5), ("own", 1.0), ("lr", 0.5), ("lr", 1.0), ("lr", 1.5)],
    [0.3, 0.6])]
for board in sys.argv[1:]:
    rows = []
    for be, kind, bo, lam in GRID:
        if be == 0 and bo == 0:
            continue
        t0 = time.time()
        w, ess = tilt.weights([Z["ext"], Z[kind]], [be, bo])
        rng = np.random.default_rng(0)
        idx = rng.choice(car.n, 5118, replace=True, p=w)
        X = lfc_shift(car.X[idx], L, lam)
        res = evaluate(board, None, pred=(X, None))
        note = f"ext={be} {kind}={bo} lam={lam} ess={ess:.0f}"
        rows.append({"note": note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board} {res['headline']:6.2f} +- {res['sd']:.2f} {note:38s} {sk} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(rows, open(OUT / f"t1own_{board.replace(':', '_')}.json", "w"), indent=1)
    print("BEST", board, max(rows, key=lambda r: r["headline"])["note"], flush=True)
