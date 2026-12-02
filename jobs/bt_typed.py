"""T1: cell-type-resolved external model. usage: bt_typed.py <board> <carrier_stage>"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.typed import TypeModel, generate

board, t_car = sys.argv[1], float(sys.argv[2])
b = VAL[board]
genes = tuple(panel(b.panel))
anchor = load("rna", 9.5, genes)
car = load("rna", t_car, genes)
t0 = time.time()
tm = TypeModel(genes, anchor)
held = np.random.default_rng(1).choice(anchor.n, 2000, replace=False)
print("classifier self-agreement on E9.5 (train data, optimistic):",
      round(float((tm.predict_own(anchor.X[held]) == anchor.celltype[held]).mean()), 3), f"({time.time() - t0:.0f}s)")
car_types = tm.predict_own(car.X)
OUTS = {late: tm.per_type(late=late) for late in [(14.5, 15.5), (14.5, 17.5)]}
_, _, shift, counts = OUTS[(14.5, 15.5)]
print("external cells per predicted type (E9.5, late):", counts)
print("log-odds shifts:", {k: round(v, 2) for k, v in shift.items()}, flush=True)
rows = []
for late, lam, gamma in itertools.product(list(OUTS), [0.6, 0.8, 1.0, 1.3], [0.0, 0.25, 0.5, 0.8]):
    t0 = time.time()
    X = generate(car.X, car_types, OUTS[late], 5118, lam=lam, gamma=gamma)
    res = evaluate(board, None, pred=(X, None))
    note = f"late={late} lam={lam} gamma={gamma}"
    rows.append({"note": note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {note:40s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"typed_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
