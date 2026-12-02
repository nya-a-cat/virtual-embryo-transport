"""Embryo: factorial backtest separating the ingredients of the legacy method and the new recipe.

Factors (vec/legacy.py):
  op    type (per-type hurdle, global fallback) | global (hurdle only) | rank (global quantile rank-map)
  n     2000 | 5000 | board truth_cells
  geom  own (carrier coords) | morph15 (OT 0.15, carrier expression) | morph30o (OT 0.3, right-bracket
        expression; op rank only)
legacy = (type, 5000, own); new = (rank, 2000, morph30o).

Folds: target E7.5 from E7.25/E8.0 on val_interp (published anchors) and fold_ref6.75; target E7.25 from
E6.75/E7.5 on fold_7.25. Prediction built once (seed 0), scored on 3 truth/reference subsamples (GPU metrics).
"""
import itertools
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import gpu
from vec.boards import VAL
from vec.data import OUT, panel
from vec.evaluate import evaluate
from vec.legacy import interp

E = "embryo"
FOLDS = [("T2:embryo:val_interp", 7.25, 8.0, 7.5), ("T2:embryo:fold_ref6.75", 7.25, 8.0, 7.5),
         ("T2:embryo:fold_7.25", 6.75, 7.5, 7.25)]
OPS, NS, GEOMS = ("type", "global", "rank"), ("2000", "5000", "truth"), ("own", "morph15", "morph30o")
CONFIGS = [c for c in itertools.product(OPS, NS, GEOMS) if not (c[2] == "morph30o" and c[0] != "rank")]

rows = []
for board, tl, tr, t in FOLDS:
    genes = tuple(panel(VAL[board].panel))
    for op, ns, geom in CONFIGS:
        n = VAL[board].truth_cells if ns == "truth" else int(ns)
        t0 = time.time()
        X, C = interp(genes, tl, tr, t, op, n, geom)
        res = evaluate(board, None, pred=(gpu.t(X), C))
        rows.append({"board": board, "op": op, "n": ns, "n_cells": int(X.shape[0]), "geom": geom, **res})
        print(f"{board:24s} {res['headline']:6.2f} +- {res['sd']:.2f}  {op:6s} {ns:5s} {geom:8s}",
              " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items()), f"({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(rows, open(OUT / "emb_factorial.json", "w"), indent=1)

# summary: marginal effects (mean over the other factors, per board and averaged over boards)
boards = [b for b, *_ in FOLDS]
H = {(r["board"], r["op"], r["n"], r["geom"]): r["headline"] for r in rows}
print("\nMARGINALS (mean headline over the other factors; morph30o only exists with rank)")
for name, levels, pos in (("op", OPS, 1), ("n", NS, 2), ("geom", GEOMS, 3)):
    for lv in levels:
        per = [np.mean([v for k, v in H.items() if k[0] == b and k[pos] == lv]) for b in boards]
        print(f"  {name:5s} {lv:8s}", " ".join(f"{p:6.2f}" for p in per), f"| mean {np.mean(per):6.2f}")
# same marginals restricted to the balanced sub-design (geom own/morph15 only)
print("MARGINALS, balanced sub-design (geom in own/morph15)")
for name, levels, pos in (("op", OPS, 1), ("n", NS, 2), ("geom", GEOMS[:2], 3)):
    for lv in levels:
        per = [np.mean([v for k, v in H.items() if k[0] == b and k[pos] == lv and k[3] != "morph30o"])
               for b in boards]
        print(f"  {name:5s} {lv:8s}", " ".join(f"{p:6.2f}" for p in per), f"| mean {np.mean(per):6.2f}")
print("\nRANKING by mean over boards (min over boards; per board)")
cfg_scores = {c: [H[(b,) + c] for b in boards] for c in CONFIGS}
for c, s in sorted(cfg_scores.items(), key=lambda kv: -np.mean(kv[1])):
    print(f"  {'/'.join(c):24s} mean {np.mean(s):6.2f} min-gap {min(s[i] - max(v[i] for v in cfg_scores.values()) for i in range(3)):6.2f}",
          " ".join(f"{x:6.2f}" for x in s))
print("FACTORIAL DONE", flush=True)
