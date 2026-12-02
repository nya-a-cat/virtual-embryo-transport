"""Diagnostic only (uses the fold's truth, never used to build a prediction): how high can pure reweighting of
carrier cells go? Resample E9.5 cells in proportion to their realised E10.5 descendant mass (the 'oracle
growth') and score it, with and without the external LFC shift. Tells us whether the remaining gap on T1 is
composition (reweighting) or within-state change (which reweighting cannot express)."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, tilt
from vec.data import load, panel
from vec.evaluate import evaluate
from vec.external import direction, hb_mask, lfc
from vec.growth import GrowthModel

genes = tuple(panel("T1__val"))
s85, s95, s105 = load("rna", 8.5, genes), load("rna", 9.5, genes), load("rna", 10.5, genes)
hb = hb_mask(genes)
d = np.where(hb, 0, direction(genes, late=(14.5, 17.5), strains=("cd1",))[0])
L = np.where(hb, 0, lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0])
gm = GrowthModel([s95.X, s105.X])
Z95, Z105 = gm.embed(s95.X), gm.embed(s105.X)
Xc = gpu.t(s95.X)
zb, zw, _ = tilt.split_by_type(gpu.score_proj(Xc, d), s95.celltype)


def run(name, w, lam):
    w = w / w.sum()
    ess = 1.0 / float((w ** 2).sum())
    idx = np.random.default_rng(0).choice(s95.n, 5118, replace=True, p=w)
    X = Xc[torch.as_tensor(idx, device=gpu.DEV)]
    if lam:
        X = gpu.lfc_shift(X, L, lam)
    out = []
    for board in ("T1:fold_ref8.5", "T1:val"):
        r = evaluate(board, None, pred=(X, None))
        out.append(f"{board} {r['headline']:.2f} " + " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items()))
    print(f"{name:44s} ess={ess:6.0f} blood={float(w[s95.celltype == 'Blood'].sum()):.3f} | " + " | ".join(out),
          flush=True)


w_ext, _ = tilt.weights([zb, zw], [2.0, 0.9])
run("current recipe (ext tilt 2.0/0.9, lfc 0.3)", w_ext, 0.3)
for k in (5, 15, 50):
    m = GrowthModel.descendant_mass(Z95, Z105, k=k)
    run(f"ORACLE growth k={k}, no shift", m + 1e-9, 0.0)
    run(f"ORACLE growth k={k}, lfc 0.3", m + 1e-9, 0.3)
    run(f"ORACLE growth k={k} smoothed (m+0.2), lfc 0.3", m + 0.2, 0.3)
# upper reference: real E10.5 cells (a disjoint random sample of the truth stage itself)
idx = np.random.default_rng(5).choice(s105.n, 5118, replace=False)
for board in ("T1:fold_ref8.5", "T1:val"):
    r = evaluate(board, None, pred=(gpu.t(s105.X[idx]), None))
    print(f"real E10.5 cells (reference) {board} {r['headline']:.2f} " +
          " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items()), flush=True)
