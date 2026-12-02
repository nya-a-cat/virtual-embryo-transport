"""T1: growth weights learned from ancestor-descendant mapping (own data, E8.5 -> E9.5), applied to E9.5
cells to predict E10.5; alone and combined with the external between/within tilt. GPU."""
import itertools
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.external import direction, hb_mask, lfc
from vec.growth import GrowthModel

genes = tuple(panel("T1__val"))
s85, s95, s105 = load("rna", 8.5, genes), load("rna", 9.5, genes), load("rna", 10.5, genes)
hb = hb_mask(genes)
d = np.where(hb, 0, direction(genes, late=(14.5, 17.5), strains=("cd1",))[0])
L = np.where(hb, 0, lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0])

t0 = time.time()
gm = GrowthModel([s85.X, s95.X]).fit([(s85.X, s95.X)])       # the fold may not see E10.5
g = gm.predict(s95.X)
print(f"growth model fitted in {time.time() - t0:.0f}s", flush=True)

Xc = gpu.t(s95.X)
z = gpu.score_proj(Xc, d)
zb, zw, _ = tilt.split_by_type(z, s95.celltype)
print("corr(growth, ext z) %.3f; corr(growth, ext between) %.3f" % (np.corrcoef(g, z)[0, 1],
                                                                   np.corrcoef(g, zb)[0, 1]), flush=True)
# diagnostic only: how well does the learned growth agree with the realised E9.5 -> E10.5 descendant mass?
m_true = GrowthModel.descendant_mass(gm.embed(s95.X), gm.embed(s105.X))
print("spearman(predicted growth, realised log mass) %.3f; for ext z %.3f" % (
    __import__("scipy.stats").stats.spearmanr(g, np.log(m_true + 0.5))[0],
    __import__("scipy.stats").stats.spearmanr(z, np.log(m_true + 0.5))[0]), flush=True)
types = np.unique(s95.celltype)
gm_type = {t: round(float(g[s95.celltype == t].mean()), 2) for t in types}
print("growth by type:", dict(sorted(gm_type.items(), key=lambda kv: -kv[1])), flush=True)

GRID = [(0.0, 0.0, bg) for bg in (0.5, 1.0, 1.5, 2.0)]
GRID += [(2.0, 0.9, bg) for bg in (0.0, 0.25, 0.5, 1.0)]
GRID += [(1.0, 0.9, bg) for bg in (0.5, 1.0)] + [(1.5, 0.6, 0.5), (2.0, 0.6, 0.5), (1.25, 1.25, 0.5)]
rows = []
for bb, bw, bg in GRID:
    w, ess = tilt.weights([zb, zw, g], [bb, bw, bg])
    idx = np.random.default_rng(0).choice(s95.n, 5118, replace=True, p=w)
    X = gpu.lfc_shift(Xc[torch.as_tensor(idx, device=gpu.DEV)], L, 0.3)
    blood = float(w[s95.celltype == "Blood"].sum())
    for board in ("T1:fold_ref8.5", "T1:val"):
        t0 = time.time()
        res = evaluate(board, None, pred=(X, None))
        note = f"between={bb} within={bw} growth={bg} ess={ess:.0f} blood={blood:.3f}"
        rows.append({"board": board, "note": note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board:16s} {res['headline']:6.2f} +- {res['sd']:.2f} {note:58s} {sk} ({time.time() - t0:.1f}s)",
              flush=True)
json.dump(rows, open(OUT / "t1growth.json", "w"), indent=1)
