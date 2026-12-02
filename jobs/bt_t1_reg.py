"""T1: gene-level regression of the pseudobulk change. Train on E8.5 -> E9.5, test on carrier E9.5 -> E10.5.
Reports correlation of the predicted change with the truth, then scores populations whose pseudobulk is
imposed from the regression (tilted carrier + per-gene count-space scaling)."""
import json
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "/content/vec/repo")
from vec import genereg, tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import lfc_shift, match_logmean, pb
from vec.external import lfc

genes = tuple(panel("T1__val"))
s85, s95, s105 = load("rna", 8.5, genes), load("rna", 9.5, genes), load("rna", 10.5, genes)
ext = genereg.ext_features(genes)
t0 = time.time()
F85, names = genereg.features(s85.X, genes, ext)
F95, _ = genereg.features(s95.X, genes, ext)
y_train = pb(s95.X) - pb(s85.X)
y_true = pb(s105.X) - pb(s95.X)
print("features", F85.shape, names, f"({time.time() - t0:.0f}s)", flush=True)

L = lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0]
z = tilt.score_ext(s95.X, ext["dir_logmean"])
w, ess = tilt.weights([z], [1.25])
rng = np.random.default_rng(0)
idx = rng.choice(s95.n, 5118, replace=True, p=w)
base = lfc_shift(s95.X[idx], L, 0.3)                 # current best recipe
cur = pb(base) - pb(s95.X)


def report(name, pred):
    print(f"  {name:22s} pearson {np.corrcoef(pred, y_true)[0, 1]:.3f} spearman {spearmanr(pred, y_true)[0]:.3f} "
          f"slope {float(pred @ y_true) / float(pred @ pred + 1e-12):.2f}", flush=True)


print("change E9.5->E10.5, predicted vs true:")
report("current recipe", cur)
preds = {}
for kind in ("ridge", "gbm"):
    model = genereg.fit([F85], [y_train], kind)
    preds[kind] = model.predict(F95).astype(np.float32)
    report(f"{kind} (train 8.5->9.5)", preds[kind])
preds["gbm+cur"] = 0.5 * preds["gbm"] / preds["gbm"].std() * cur.std() + 0.5 * cur
report("gbm+cur blend", preds["gbm+cur"])

rows = []
for board in ("T1:fold_ref8.5", "T1:val"):
    res = evaluate(board, None, pred=(base, None))
    print(f"{board} {res['headline']:6.2f} current recipe", {k: round(v, 2) for k, v in res["skill"].items()}, flush=True)
    for kind, kappa in [("gbm", 1.0), ("gbm", 1.5), ("gbm+cur", 1.0), ("ridge", 1.0)]:
        t0 = time.time()
        target = np.maximum(pb(s95.X) + kappa * preds[kind], 0)
        X = match_logmean(s95.X[idx], target)
        res = evaluate(board, None, pred=(X, None))
        note = f"{kind} kappa={kappa}"
        rows.append({"board": board, "note": note, **res})
        print(f"{board} {res['headline']:6.2f} +- {res['sd']:.2f} {note:20s}",
              {k: round(v, 2) for k, v in res["skill"].items()}, f"({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / "t1reg.json", "w"), indent=1)
