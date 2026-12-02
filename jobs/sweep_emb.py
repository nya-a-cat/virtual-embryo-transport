"""Sweep A (embryo): hurdle operator on a carrier mixing left- and right-bracket expression.

p   fraction of emitted cells whose expression (and label) comes from the matched right-bracket cell
fm  OT displacement fraction for positions (0 = left cell's own position)
op  type (per-type hurdle on each cell's own label, global fallback) | global
n = 5000, radius log-interpolated (vec.legacy.interp_mix). (p, fm, op) = (0, 0, type) is the legacy method.
Grid built once (seed 0), each scored on 3 truth/reference subsamples; then the legacy row and the top configs
are rebuilt with seeds 1 and 2 to check build noise. Robust selection: vec/robust.py.
"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, robust
from vec.boards import VAL
from vec.data import OUT, panel
from vec.evaluate import evaluate
from vec.legacy import interp_mix

FOLDS = [("T2:embryo:val_interp", 7.25, 8.0, 7.5), ("T2:embryo:fold_ref6.75", 7.25, 8.0, 7.5),
         ("T2:embryo:fold_7.25", 6.75, 7.5, 7.25)]
BOARDS = [b for b, *_ in FOLDS]
PS, FMS, OPS = (0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.15, 0.3, 0.5), ("type", "global")
PARAMS = ("p", "fm", "op")
LEGACY = (0.0, 0.0, "type")


def run(configs, seed, rows):
    for board, tl, tr, t in FOLDS:
        genes = tuple(panel(VAL[board].panel))
        for p, fm, op in configs:
            t0 = time.time()
            X, C = interp_mix(genes, tl, tr, t, p, fm, op, 5000, seed)
            res = evaluate(board, None, pred=(gpu.t(X), C))
            rows.append({"board": board, "p": p, "fm": fm, "op": op, "build_seed": seed, **res})
            print(f"seed{seed} {board:24s} {res['headline']:6.2f} +- {res['sd']:.2f} p={p} fm={fm} op={op:6s}",
                  " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items()), f"({time.time() - t0:.0f}s)",
                  flush=True)


rows = []
run(list(itertools.product(PS, FMS, OPS)), 0, rows)
json.dump(rows, open(OUT / "sweep_emb.json", "w"), indent=1)

A = robust.analyse(rows, PARAMS, BOARDS)
ranked = robust.report(A, extra=[("legacy (p=0, fm=0, type)", LEGACY),
                                 ("emb_best_close setting (p=0, fm=0.15, type)", (0.0, 0.15, "type"))])

# build-noise check: legacy, the robust choice and the 5 best by worst regret, rebuilt with seeds 1, 2
check = [LEGACY, A["choice"]] + [c for c in ranked[:5]]
check = list(dict.fromkeys(check))
rows2 = [r for r in rows if (r["p"], r["fm"], r["op"]) in check]
for s in (1, 2):
    run(check, s, rows2)
print("\nBUILD-SEED MEAN (seeds 0-2) per board; delta vs legacy")
M = {c: {b: float(np.mean([r["headline"] for r in rows2 if (r["p"], r["fm"], r["op"]) == c and r["board"] == b]))
         for b in BOARDS} for c in check}
SD = {c: {b: float(np.std([r["headline"] for r in rows2 if (r["p"], r["fm"], r["op"]) == c and r["board"] == b]))
          for b in BOARDS} for c in check}
for c in check:
    d = [M[c][b] - M[LEGACY][b] for b in BOARDS]
    print(f"  {robust.fmt(c, PARAMS):30s} " + " ".join(f"{M[c][b]:6.2f}+-{SD[c][b]:.2f}" for b in BOARDS)
          + f" | mean {np.mean(list(M[c].values())):6.2f} | delta " + " ".join(f"{x:+.2f}" for x in d)
          + f" mean {np.mean(d):+.2f}", flush=True)
json.dump({"grid": rows, "seed_check": rows2, "analysis": robust.jsonable(A),
           "seed_mean": [{"config": list(c), "mean": M[c], "sd": SD[c]} for c in check]},
          open(OUT / "sweep_emb.json", "w"), indent=1, default=str)
print("SWEEP_EMB DONE", flush=True)
