"""Sweep B (T1, GPU): between x within tilt x count-space LFC x late window x emitted cells = 320 configs.
Carrier E9.5 scored on T1:fold_ref8.5 and T1:val; carrier E8.5 on T1:fold_8.5_to_10.5 (2-day). External
direction / LFC from CD1, haemoglobin genes masked (as jobs/make_test.py::t1_bw). Robust selection: vec/robust.py.
"""
import itertools
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, robust, tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.external import direction, hb_mask, lfc

BB, BW, LAM = (0.5, 1.0, 1.5, 2.0, 2.5), (0.6, 0.9, 1.25, 1.5), (0.15, 0.3, 0.45, 0.6)
WINS, NS = ((14.5, 15.5), (14.5, 17.5)), (3000, 5118)
PARAMS = ("between", "within", "lam", "window", "n")
BOARDS = ["T1:fold_ref8.5", "T1:val", "T1:fold_8.5_to_10.5"]
genes = tuple(panel("T1__val"))
hb = hb_mask(genes)

rows = []
for t_car, boards in [(9.5, ("T1:fold_ref8.5", "T1:val")), (8.5, ("T1:fold_8.5_to_10.5",))]:
    car = load("rna", t_car, genes)
    Xc = gpu.t(car.X)
    for win in WINS:
        d, _ = direction(genes, late=win, strains=("cd1",))
        L, _ = lfc(genes, late=win, strains=("cd1",))
        d, L = np.where(hb, 0, d), np.where(hb, 0, L)
        zb, zw, _ = tilt.split_by_type(gpu.score_proj(Xc, d), car.celltype)
        ws = f"{win[0]}-{win[1]}"
        for bb, bw in itertools.product(BB, BW):
            w, ess = tilt.weights([zb, zw], [bb, bw])
            for n in NS:
                idx = np.random.default_rng(0).choice(car.n, n, replace=True, p=w)
                Xi = Xc[torch.as_tensor(idx, device=gpu.DEV)]
                for lam in LAM:
                    t0 = time.time()
                    X = gpu.lfc_shift(Xi, L, lam)
                    for board in boards:
                        res = evaluate(board, None, pred=(X, None))
                        rows.append({"board": board, "between": bb, "within": bw, "lam": lam, "window": ws, "n": n,
                                     "ess": ess, **res})
                        print(f"{board:20s} {res['headline']:6.2f} +- {res['sd']:.2f} bb={bb} bw={bw} lam={lam} "
                              f"win={ws} n={n} ess={ess:.0f} ({time.time() - t0:.1f}s)", flush=True)
        json.dump(rows, open(OUT / "sweep_t1.json", "w"), indent=1)
    del Xc
    torch.cuda.empty_cache()

A = robust.analyse(rows, PARAMS, BOARDS)
robust.report(A, extra=[("candidate A setting (1.5/0.9/0.45, 14.5-17.5, 5118)", (1.5, 0.9, 0.45, "14.5-17.5", 5118)),
                        ("candidate B setting (0.5/1.25/0.45, 14.5-17.5, 5118)", (0.5, 1.25, 0.45, "14.5-17.5", 5118))])
# with between-type strength held at each candidate's value: best robust (within, lam, window, n)
for bb in (1.5, 0.5):
    sub = [r for r in rows if r["between"] == bb]
    B = robust.analyse(sub, PARAMS, BOARDS)
    print(f"\nRESTRICTED to between={bb} (regret relative to the full-grid best per board):")
    best = A["best_per_board"]
    info = B["info"]
    worst = {c: max(best[b] - info[c]["scores"][b] for b in BOARDS) for c in info}
    for c in sorted(info, key=lambda c: worst[c])[:5]:
        print(f"  {robust.fmt(c, PARAMS):60s} " + " ".join(f"{info[c]['scores'][b]:6.2f}" for b in BOARDS)
              + f" worstR(full) {worst[c]:.2f} plateau(sub) {info[c]['plateau']:.2f}")
    print(f"  sub-grid robust choice: {robust.fmt(B['choice'], PARAMS)}")
# marginal effect of each parameter (mean over the others), per board
print("\nMARGINALS (mean headline over the other parameters)")
for i, p in enumerate(PARAMS):
    for v in sorted({r[p] for r in rows}, key=str):
        print(f"  {p:8s} {str(v):10s} " + " ".join(
            f"{np.mean([r['headline'] for r in rows if r[p] == v and r['board'] == b]):6.2f}" for b in BOARDS))
json.dump({"rows": rows, "analysis": robust.jsonable(A)}, open(OUT / "sweep_t1.json", "w"), indent=1, default=str)
print("SWEEP_T1 DONE", flush=True)
