"""Expression operators shared by every task.

The architecture splits a prediction into two parts:
  (A) a target *marginal* per gene, given as a quantile function on a fixed grid (this fixes the
      pseudobulk, hence DES / DCS / severity, and most of MMD);
  (B) a *carrier* population of real cells whose within-gene ranks are kept (this keeps gene-gene
      co-variation, hence the variogram, and in T2 the spatial neighbourhoods).
`rank_map` writes (A) onto (B).
"""
from __future__ import annotations

import numpy as np

GRID = 201  # quantile grid points


def pb(X):
    return np.asarray(X.mean(0)).ravel()


def quantiles(X, grid=GRID):
    """Per-gene quantile functions, shape (grid, G)."""
    u = np.linspace(0, 1, grid)
    return np.quantile(X, u, axis=0).astype(np.float32)


def combine(Qs, weights):
    """Affine combination of quantile functions (weights may be negative = extrapolation); clipped >= 0."""
    Q = sum(w * q for w, q in zip(weights, Qs))
    Q = np.maximum.accumulate(np.maximum(Q, 0), axis=0)  # keep monotone and non-negative
    return Q.astype(np.float32)


def rank_map(carrier, Q, rng=None, chunk=4096):
    """Replace each gene's values in `carrier` with Q evaluated at the cell's within-gene rank.
    Ties (mostly zeros) are broken at random so the zero fraction follows Q, not the carrier."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, G = carrier.shape
    grid = Q.shape[0]
    out = np.empty((n, G), np.float32)
    for s in range(0, G, chunk):
        blk = carrier[:, s:s + chunk]
        jitter = rng.random(blk.shape, dtype=np.float32) * 1e-4
        r = np.argsort(np.argsort(blk + jitter, axis=0), axis=0)
        u = (r + 0.5) / n * (grid - 1)
        lo = np.floor(u).astype(np.int32)
        hi = np.minimum(lo + 1, grid - 1)
        t = (u - lo).astype(np.float32)
        q = Q[:, s:s + chunk]
        cols = np.arange(q.shape[1])[None, :]
        out[:, s:s + chunk] = (1 - t) * q[lo, cols] + t * q[hi, cols]
    return out


def hurdle_map(carrier, left, right, f, rng=None):
    """Per gene: zero rate blended linearly between left and right, non-zero quantile functions blended
    (W2 geodesic); carrier cells keep their within-gene rank. This is the legacy 'anchoring' operator
    (hurdle + quantile), reimplemented for comparison."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, G = carrier.shape
    u = np.linspace(0, 1, 101)
    zl, zr = (left == 0).mean(0), (right == 0).mean(0)
    z = (1 - f) * zl + f * zr
    out = np.zeros((n, G), np.float32)
    jitter = rng.random(carrier.shape, dtype=np.float32) * 1e-4
    order = np.argsort(carrier + jitter, axis=0)
    for j in range(G):
        n_zero = int(round(z[j] * n))
        nz = n - n_zero
        if nz <= 0:
            continue
        lv, rv = left[:, j][left[:, j] > 0], right[:, j][right[:, j] > 0]
        if len(lv) == 0 and len(rv) == 0:
            continue
        ql = np.quantile(lv, u) if len(lv) else np.zeros_like(u)
        qr = np.quantile(rv, u) if len(rv) else np.zeros_like(u)
        q = (1 - (f if len(rv) else 0)) * ql + (f if len(rv) else 0) * qr if len(lv) else qr
        target = np.interp((np.arange(nz) + 0.5) / nz, u, q)
        out[order[n_zero:, j], j] = target
    return out


def match_mean(X, target_mean, max_scale=4.0):
    """Per-gene multiplicative rescale so the column means equal `target_mean` (zeros stay zero).
    Genes that are all-zero in X but need mass get it on the cells with the highest total expression."""
    m = pb(X)
    s = np.where(m > 1e-8, target_mean / np.maximum(m, 1e-8), 1.0)
    s = np.clip(s, 1 / max_scale, max_scale).astype(np.float32)
    Y = X * s[None, :]
    need = (m <= 1e-8) & (target_mean > 1e-4)
    if need.any():
        top = np.argsort(-X.sum(1))[: max(1, X.shape[0] // 10)]
        Y[np.ix_(top, np.where(need)[0])] = (target_mean[need] * X.shape[0] / len(top))[None, :]
    return Y


def lfc_shift(X, lfc, lam=1.0, renorm=True, target_sum=None):
    """Apply a per-gene log fold change in count space: counts = expm1(X) * exp(lam * lfc), optionally
    renormalised to each cell's original total, then log1p again."""
    C = np.expm1(X.astype(np.float64))
    tot = C.sum(1, keepdims=True)
    C = C * np.exp(lam * lfc)[None, :]
    if renorm:
        C = C * (tot / np.maximum(C.sum(1, keepdims=True), 1e-12))
    return np.log1p(C).astype(np.float32)


def match_logmean(X, target, iters=22, chunk=4096, max_log_scale=5.0):
    """Per-gene count-space scaling s_g so that mean_i log1p(expm1(x_ig) * s_g) equals target_g (bisection on
    log s_g; the mean is monotone in s_g). Zeros stay zero; genes that cannot reach the target are clipped at
    exp(+-max_log_scale)."""
    X = np.asarray(X, np.float32)
    out = np.empty_like(X)
    for s in range(0, X.shape[1], chunk):
        C = np.expm1(X[:, s:s + chunk].astype(np.float64))
        t = np.asarray(target[s:s + chunk], np.float64)
        lo = np.full(C.shape[1], -max_log_scale); hi = np.full(C.shape[1], max_log_scale)
        for _ in range(iters):
            mid = (lo + hi) / 2
            m = np.log1p(C * np.exp(mid)[None, :]).mean(0)
            up = m < t
            lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        out[:, s:s + chunk] = np.log1p(C * np.exp((lo + hi) / 2)[None, :]).astype(np.float32)
    return out


def shift_detect(X, target_mean, propensity, cap=1.5, rng=None):
    """Move each gene's mean to `target_mean` the way development does: first rescale expressing cells by at
    most `cap` (or 1/cap), then switch cells on/off. Cells are switched on in order of `propensity`
    (highest first) with values drawn from the gene's own non-zero distribution, and switched off in the
    reverse order, so the non-zero value distribution keeps its shape."""
    rng = np.random.default_rng(0) if rng is None else rng
    X = X.copy()
    n = X.shape[0]
    order_on = np.argsort(-propensity)
    order_off = np.argsort(propensity)
    m = X.mean(0)
    for g in np.where(np.abs(target_mean - m) > 1e-4)[0]:
        x = X[:, g]
        nz = x > 0
        tgt = float(target_mean[g])
        if nz.sum() == 0:
            continue
        s = np.clip(tgt / max(m[g], 1e-9), 1 / cap, cap)
        x[nz] *= s
        cur = x.mean()
        if tgt > cur + 1e-6:
            pool = x[nz]
            mean_nz = pool.mean()
            k = int(min(round((tgt - cur) * n / max(mean_nz, 1e-6)), (~nz).sum()))
            if k > 0:
                cand = order_on[~nz[order_on]][:k]
                x[cand] = rng.choice(pool, k)
        elif tgt < cur - 1e-6:
            on = np.where(x > 0)[0]
            mean_nz = x[on].mean()
            k = int(min(round((cur - tgt) * n / max(mean_nz, 1e-6)), len(on) - 1))
            if k > 0:
                off = order_off[(x[order_off] > 0)][:k]
                x[off] = 0
        X[:, g] = x
    return X


def impose_delta(X, ref_mean, delta, strength=1.0):
    """Shift the population so that pb(X) - ref_mean moves toward `delta` (used when the change vector
    is predicted separately from the population, e.g. T3)."""
    target = np.maximum(pb(X) + strength * (ref_mean + delta - pb(X)), 0)
    return match_mean(X, target)


def subsample(X, n, rng, *others):
    idx = rng.choice(X.shape[0], n, replace=X.shape[0] < n)
    return (X[idx],) + tuple(None if o is None else o[idx] for o in others)
