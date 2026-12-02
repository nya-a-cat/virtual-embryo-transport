"""T1: exclude whole-cell technical gene classes from the external direction and LFC (literature-motivated:
nuclei vs dissociated cells). Carrier E9.5 on two folds, carrier E8.5 on the 2-day fold. Runs on the GPU."""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.external import TECH_CLASSES, direction, hb_mask, lfc, tech_mask

genes = tuple(panel("T1__val"))
d0, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
L0, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
MASKS = {"none": np.zeros(len(genes), bool), "hb only": hb_mask(genes)}
for c in TECH_CLASSES:
    MASKS[f"hb+{c}"] = tech_mask(genes, (c,))
MASKS["hb+all"] = tech_mask(genes)
MASKS["hb+mito+ribo+artifact"] = tech_mask(genes, ("mito", "ribo", "artifact"))
MASKS["hb+ieg+hsp"] = tech_mask(genes, ("ieg", "hsp"))
for k, m in MASKS.items():
    print(f"{k:24s} genes {int(m.sum()):4d}  share of |d|^2 {float((d0[m] ** 2).sum() / (d0 ** 2).sum()):.3f}  "
          f"share of |LFC|^2 {float((L0[m] ** 2).sum() / (L0 ** 2).sum()):.3f}", flush=True)

rows = []
for t_car, boards, (bb, bw, lam) in [(9.5, ("T1:fold_ref8.5", "T1:val"), (2.0, 0.9, 0.3)),
                                     (8.5, ("T1:fold_8.5_to_10.5",), (1.25, 1.25, 0.45))]:
    car = load("rna", t_car, genes)
    Xc = gpu.t(car.X)
    for name, m in MASKS.items():
        t0 = time.time()
        d, L = np.where(m, 0, d0), np.where(m, 0, L0)
        zb, zw, _ = tilt.split_by_type(gpu.score_proj(Xc, d), car.celltype)
        w, ess = tilt.weights([zb, zw], [bb, bw])
        idx = np.random.default_rng(0).choice(car.n, 5118, replace=True, p=w)
        X = gpu.lfc_shift(Xc[torch.as_tensor(idx, device=gpu.DEV)], L, lam)
        for board in boards:
            res = evaluate(board, None, pred=(X, None))
            rows.append({"board": board, "mask": name, **res})
            sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
            print(f"{board:20s} {res['headline']:6.2f} +- {res['sd']:.2f} {name:24s} ess={ess:.0f} {sk} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    del Xc
    torch.cuda.empty_cache()
json.dump(rows, open(OUT / "t1tech.json", "w"), indent=1)
