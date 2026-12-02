"""T3: is there a knockout response shared across genes? Compare pseudobulk responses and score
cross-KO transfer in both directions with the official DE metrics."""
import sys

import anndata as ad
import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import score
from vec.data import DATA, load, official_subsample, panel
from vec.expr import pb

genes = tuple(panel("T3__gata4"))
for rel in ["validation/T3/E8.75_gata4_ko_1.h5ad", "validation/T3/E8.75_gata4_ko_2.h5ad",
            "released/T3/E9.5_mab21l2_ko.h5ad"]:
    a = ad.read_h5ad(DATA / rel, backed="r")
    print(rel, {c: dict(a.obs[c].value_counts().head(4)) for c in ("time", "perturb_batch", "condition", "genotype")
                if c in a.obs})
    a.file.close()

wt875, wt95 = load("heart", 8.75, genes), load("heart", 9.5, genes)
g = load("gata4", 8.75, genes); m = load("mab21l2", 9.5, genes)
g1 = g.take(np.where(g.group == "M164-KO1")[0]); g2 = g.take(np.where(g.group == "M164-KO2")[0])
D = {"gata4_1": pb(g1.X) - pb(wt875.X), "gata4_2": pb(g2.X) - pb(wt875.X), "mab21l2": pb(m.X) - pb(wt95.X),
     "dev_8.75_9.5": pb(wt95.X) - pb(wt875.X)}
names = list(D)
print("pearson of responses:")
M = np.corrcoef(np.vstack([D[k] for k in names]))
for i, k in enumerate(names):
    print(f"  {k:14s}", " ".join(f"{v:6.2f}" for v in M[i]), f"  |d|={np.linalg.norm(D[k]):.2f}")
gi = genes.index("Gata4"); mi = genes.index("Mab21l2")
print("Gata4 own change in gata4 KO:", D["gata4_1"][gi], D["gata4_2"][gi], " Mab21l2 own in mab KO:", D["mab21l2"][mi])
for k in names:
    top = np.argsort(D[k])
    print(f"{k} down:", [genes[i] for i in top[:12]])
    print(f"{k} up:  ", [genes[i] for i in top[-12:][::-1]])


def de_eval(pred_delta, truth_X, ref_X, label):
    """Score a pseudobulk delta (added to the reference by multiplicative per-gene rescale)."""
    from vec.expr import match_mean
    rs = []
    for s in range(3):
        T = official_subsample(truth_X, 2320, 100 + s); R = official_subsample(ref_X, 2483, 200 + s)
        pred = match_mean(R.X.copy(), np.maximum(pb(R.X) + pred_delta, 0))
        rs.append(score.metrics("T3", pred, T.X, R.X, which=["de_score", "de_direction", "severity_slope"]))
    out = {k: np.mean([r[k] for r in rs]) for k in rs[0]}
    print(f"  {label:40s} " + " ".join(f"{k}={v:.3f}" for k, v in out.items()))


print("\ncross-KO transfer, target = gata4 rep2 vs WT 8.75:")
for k in ["mab21l2", "dev_8.75_9.5", "gata4_1"]:
    de_eval(D[k], g2, wt875, f"delta from {k}")
    de_eval(-D[k], g2, wt875, f"minus delta from {k}")
print("\ncross-KO transfer, target = mab21l2 vs WT 9.5:")
for k in ["gata4_1", "gata4_2", "dev_8.75_9.5"]:
    for sign in (1, -1):
        rs = []
        for s in range(3):
            T = official_subsample(m, 2320, 100 + s); R = official_subsample(wt95, 2483, 200 + s)
            from vec.expr import match_mean
            pred = match_mean(R.X.copy(), np.maximum(pb(R.X) + sign * D[k], 0))
            rs.append(score.metrics("T3", pred, T.X, R.X, which=["de_score", "de_direction", "severity_slope"]))
        print(f"  {sign:+d}*{k:20s} " + " ".join(f"{kk}={np.mean([r[kk] for r in rs]):.3f}" for kk in rs[0]))
