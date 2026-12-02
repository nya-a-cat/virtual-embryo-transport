"""Sweep C (heart extrapolation, GPU): carrier heart E9.5 (own coordinates), uniform tilt beta along the external
direction, count-space external LFC lam, positional jitter, radius x1.3 (recipe of jobs/make_test.py::heart_v2).
beta x lam x n x jitter = 54 configs on T2:heart:fold_ref8.75 and T2:heart:val_extrap. Robust selection:
vec/robust.py."""
import itertools
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, robust
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import pb
from vec.external import direction, lfc
from vec.methods import rms_radius

BETA, LAM, NS, JIT, RMUL = (0.25, 0.5, 0.75), (0.3, 0.6, 0.9), (4000, 8393), (0.0, 2.0, 5.0), 1.3
PARAMS = ("beta", "lam", "n", "jitter")
BOARDS = ["T2:heart:fold_ref8.75", "T2:heart:val_extrap"]
genes = tuple(panel("T2__heart__val_extrap"))
car = load("heart", 9.5, genes)
d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
z = (car.X - pb(car.X)) @ d
z = (z - z.mean()) / z.std()
r0 = rms_radius(car.C)
Xc = gpu.t(car.X)
rows = []
for beta, n, js in itertools.product(BETA, NS, JIT):
    rng = np.random.default_rng(0)
    w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, n, replace=True, p=w)
    C = car.C[idx] + rng.normal(scale=2.0, size=(n, 3)) * (js / 2.0)    # same draws as heart_v2 at jitter 2
    C = ((C - C.mean(0)) * (RMUL * r0 / rms_radius(C))).astype(np.float32)
    Xi = Xc[torch.as_tensor(idx, device=gpu.DEV)]
    for lam in LAM:
        t0 = time.time()
        X = gpu.lfc_shift(Xi, L, lam)
        for board in BOARDS:
            res = evaluate(board, None, pred=(X, C))
            rows.append({"board": board, "beta": beta, "lam": lam, "n": n, "jitter": js, **res})
            sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
            print(f"{board:22s} {res['headline']:6.2f} +- {res['sd']:.2f} beta={beta} lam={lam} n={n} jit={js} {sk} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    json.dump(rows, open(OUT / "sweep_heart.json", "w"), indent=1)

A = robust.analyse(rows, PARAMS, BOARDS)
robust.report(A, extra=[("current candidate setting (beta 0.5, lam 0.6, 8393, jitter 2)", (0.5, 0.6, 8393, 2.0))])
print("\nMARGINALS (mean headline over the other parameters)")
for p in PARAMS:
    for v in sorted({r[p] for r in rows}):
        print(f"  {p:7s} {str(v):6s} " + " ".join(
            f"{np.mean([r['headline'] for r in rows if r[p] == v and r['board'] == b]):6.2f}" for b in BOARDS))
json.dump({"rows": rows, "analysis": robust.jsonable(A)}, open(OUT / "sweep_heart.json", "w"), indent=1, default=str)
print("SWEEP_HEART DONE", flush=True)
