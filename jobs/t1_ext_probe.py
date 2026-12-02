"""Which pseudobulk change direction predicts E9.5 -> E10.5 (T1 val) and heart E9.5 -> E10.5 (T2 val)?
Candidates: own trend (E8.5->E9.5), external heart E9.5 -> late stages, and blends. Scores DES / DCS
(the 50% of T1 that depends only on the change vector) with official-size subsamples."""
import sys

import anndata as ad
import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import score
from vec.data import DATA, load, official_subsample, panel
from vec.expr import match_mean, pb

ext = ad.read_h5ad(DATA / "external" / "ucsc_heart_cd1.h5ad")
est = ext.obs["stage"].astype(float).values
ext_genes = {g: i for i, g in enumerate(ext.var_names)}


def ext_pb(lo, hi):
    m = (est >= lo) & (est <= hi)
    X = ext.X[m]
    return np.asarray(X.mean(0)).ravel(), int(m.sum())


E95, n95 = ext_pb(9.5, 9.5)
LATE = {k: ext_pb(*r) for k, r in {"14.5": (14.5, 14.5), "14.5-15.5": (14.5, 15.5), "14.5-17.5": (14.5, 17.5),
                                     "E18": (18, 18)}.items()}
print("ext cells E9.5", n95, {k: v[1] for k, v in LATE.items()}, flush=True)


def run(board_panel, setting, t_prev, t_ref, t_tgt, n_truth, n_ref):
    genes = tuple(panel(board_panel))
    idx = np.array([ext_genes.get(g, -1) for g in genes])
    have = idx >= 0
    print(f"\n== {board_panel}: {have.sum()} / {len(genes)} genes in external", flush=True)
    prev, ref, tgt = load(setting, t_prev, genes), load(setting, t_ref, genes), load(setting, t_tgt, genes)
    own = pb(ref.X) - pb(prev.X)
    cands = {"own trend": own}
    for k, (late, _) in LATE.items():
        d = np.zeros(len(genes), np.float32); d[have] = late[idx[have]] - E95[idx[have]]
        cands[f"ext {k}"] = d
        cands[f"ext {k} + own"] = d / (np.std(d[have]) + 1e-9) + own / (np.std(own) + 1e-9)
        dz = d.copy(); dz[~have] = own[~have] * np.std(d[have]) / (np.std(own) + 1e-9)
        cands[f"ext {k} fill own"] = dz
    true = pb(tgt.X) - pb(ref.X)
    for name, d in cands.items():
        rs = []
        for s in range(3):
            T = official_subsample(tgt, n_truth, 100 + s); R = official_subsample(ref, n_ref, 200 + s)
            P = match_mean(R.X.copy(), np.maximum(pb(ref.X) + d * (np.std(true) / (np.std(d) + 1e-9)), 0))
            rs.append(score.metrics("T1", P, T.X, R.X, which=["de_score", "de_direction"]))
        r = {k: np.mean([x[k] for x in rs]) for k in rs[0]}
        c = np.corrcoef(d, true)[0, 1]
        print(f"  {name:28s} de_score={r['de_score']:.3f} de_direction={r['de_direction']:.3f} pearson={c:.3f}",
              flush=True)


run("T2__heart__val_extrap", "heart", 8.75, 9.5, 10.5, 8393, 5374)
run("T1__val", "rna", 8.5, 9.5, 10.5, 1249, 1706)
