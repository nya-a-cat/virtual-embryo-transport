"""Gene-level regression of the pseudobulk change (target minus carrier, log1p-mean space).

Features are computable for any carrier stage from our own cells plus the external heart reference
(protected window already removed). The model is trained on stage pairs whose target is released /
validation data and applied to a later carrier.
"""
from __future__ import annotations

import numpy as np

from . import tilt
from .expr import lfc_shift, pb
from .external import direction, lfc

WINDOWS = [(14.5, 14.5), (15.5, 15.5), (16.5, 17.5), (18.0, 18.5)]   # CD1 labels its last fetal stage E18


def ext_features(genes):
    f = {}
    for w in WINDOWS:
        f[f"lfc_cd1_{w[0]}"] = lfc(genes, late=w, strains=("cd1",))[0]
        f[f"lfc_pool_{w[0]}"] = lfc(genes, late=w, strains=("cd1",), late_strains=("cd1", "c57bl6"))[0]
    f["lfc_late_vs_mid"] = lfc(genes, late=(17.5, 18.5), early=(14.5, 15.5), strains=("cd1",))[0]
    d, have = direction(genes, late=(14.5, 17.5), strains=("cd1",))
    f["dir_logmean"] = d
    f["have_ext"] = have.astype(np.float32)
    return f


def features(car_X, genes, ext=None, seed=0, n_sub=4000):
    """Per-gene feature matrix (G x F) and names for a carrier population."""
    ext = ext_features(genes) if ext is None else ext
    rng = np.random.default_rng(seed)
    sub = car_X[rng.choice(car_X.shape[0], min(n_sub, car_X.shape[0]), replace=False)]
    m = pb(car_X)
    f = dict(ext)
    f["mean"] = m
    f["det"] = (car_X > 0).mean(0).astype(np.float32)
    f["var"] = sub.var(0)
    z = tilt.score_ext(car_X, ext["dir_logmean"])
    for beta in (0.5, 1.25):
        w, _ = tilt.weights([z], [beta])
        f[f"tilt_{beta}"] = np.asarray(w.astype(np.float32) @ car_X).ravel() - m
    for lam, key in ((0.5, "lfc_cd1_14.5"), (0.5, "lfc_pool_16.5"), (1.0, "lfc_pool_16.5")):
        f[f"applied_{key}_{lam}"] = pb(lfc_shift(sub, ext[key], lam)) - pb(sub)
    names = sorted(f)
    return np.vstack([f[k] for k in names]).T.astype(np.float32), names


def fit(F_list, y_list, kind="gbm", seed=0):
    F, y = np.vstack(F_list), np.concatenate(y_list)
    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(F, y)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=seed).fit(F, y)
