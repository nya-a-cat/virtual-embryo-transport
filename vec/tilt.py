"""Cell-level 'maturity' scores used for exponential-tilt resampling of carrier cells.

All scores are standardised over the carrier. Sources:
  ext   projection on the external heart direction (log-mean E14.5-17.5 minus E9.5)
  own   projection on our own pseudobulk step (carrier stage minus the stage before it)
  lr    logit of a logistic classifier 'carrier stage vs previous stage' on PCs of our own cells: tilting by
        exp(beta * logit) is density-ratio extrapolation, p_next ~ p_t * (p_t / p_prev)^beta
"""
from __future__ import annotations

import numpy as np

from .expr import pb


def _std(z):
    return (z - z.mean()) / (z.std() + 1e-9)


def score_ext(car_X, direction):
    return _std((car_X - pb(car_X)) @ direction)


def score_own(car_X, prev_X):
    return _std((car_X - pb(car_X)) @ (pb(car_X) - pb(prev_X)))


def score_lr(car_X, prev_X, n_hvg=3000, n_pc=50, n_fit=8000, C=0.1, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    ia = rng.choice(car_X.shape[0], min(n_fit, car_X.shape[0]), replace=False)
    ib = rng.choice(prev_X.shape[0], min(n_fit, prev_X.shape[0]), replace=False)
    pool_var = np.vstack([car_X[ia[:2000]], prev_X[ib[:2000]]]).var(0)
    cols = np.argsort(-pool_var)[:n_hvg]
    A, B = car_X[ia][:, cols], prev_X[ib][:, cols]
    mu, sd = np.vstack([A, B]).mean(0), np.vstack([A, B]).std(0) + 0.1
    pca = PCA(n_pc, random_state=seed).fit((np.vstack([A, B]) - mu) / sd)
    Z = pca.transform((np.vstack([A, B]) - mu) / sd)
    y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    clf = LogisticRegression(C=C, max_iter=2000).fit(Z, y)
    out = np.empty(car_X.shape[0], np.float32)
    for s in range(0, car_X.shape[0], 4000):
        blk = (car_X[s:s + 4000][:, cols] - mu) / sd
        out[s:s + 4000] = clf.decision_function(pca.transform(blk))
    return _std(out)


def split_by_type(z, celltype):
    """Decompose a standardised score into its between-type part (the type mean, same units as z) and the
    within-type residual, so composition and within-type selection can be tilted with different strengths.
    `celltype` must be OUR OWN labels of the carrier cells."""
    types, inv = np.unique(celltype, return_inverse=True)
    zbar = np.array([z[inv == k].mean() for k in range(len(types))])
    zb = zbar[inv]
    return zb, z - zb, {"n_types": len(types), "between_share": float(zb.var() / z.var()),
                        "type_means": dict(zip(types.tolist(), zbar.round(3).tolist()))}


def weights(scores, betas):
    """w ~ exp(sum_k beta_k z_k); returns (w, effective sample size)."""
    logw = sum(b * z for b, z in zip(betas, scores))
    logw = logw - logw.max()
    w = np.exp(logw); w /= w.sum()
    return w, 1.0 / float((w ** 2).sum())
