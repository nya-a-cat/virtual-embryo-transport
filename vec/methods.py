"""One architecture for all tasks: (A) target marginals as affine combinations of observed quantile
functions, (B) a carrier of real cells whose ranks (and coordinates) are kept, (C) rank-mapping (A)
onto (B), then an optional pseudobulk-level correction.

A prediction is described by a `Spec` (pure data, so it can be logged with the submission):
  sources   [(setting, stage, weight)]  quantile functions combined with these weights
  carrier   (setting, stage)            whose cells carry ranks and coordinates
  n_cells   number of cells to emit
  scale     multiplier on the carrier's coordinates (after centring)
  delta     optional extra pseudobulk shift: [(setting, stage, weight)] combined as weighted pseudobulks,
            added to the marginal-implied pseudobulk with `delta_gain`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import expr
from .data import load


@dataclass
class Spec:
    sources: list
    carrier: tuple
    n_cells: int = 2000
    scale: float = 1.0
    delta: list = field(default_factory=list)
    delta_gain: float = 0.0
    carrier_mix: list = field(default_factory=list)  # optional [(setting, stage, frac)] extra carrier cells
    radius: float = 0.0    # if > 0, final RMS radius of the coordinates (overrides `scale`)
    tilt: tuple = ()       # (setting, stage, beta): resample carrier cells ~ exp(beta * z) along pb(stage)-pb(carrier)
    morph: tuple = ()    # (setting, stage, f[, expr_from]) displacement-interpolate the carrier toward it
    seed: int = 0
    note: str = ""

    def as_dict(self):
        return asdict(self)


_QCACHE: dict = {}


def qf(setting, t, genes):
    key = (setting, t, genes)
    if key not in _QCACHE:
        _QCACHE[key] = expr.quantiles(load(setting, t, genes).X)
    return _QCACHE[key]


def rms_radius(C):
    C = C - C.mean(0)
    return float(np.sqrt((C ** 2).sum(1).mean()))


def build(spec: Spec, genes: tuple):
    rng = np.random.default_rng(spec.seed)
    car = load(*spec.carrier, genes)
    n_main = spec.n_cells - sum(int(round(f * spec.n_cells)) for _, _, f in spec.carrier_mix)
    w = None
    if spec.tilt:
        s_, t_, beta = spec.tilt
        dvec = expr.pb(load(s_, t_, genes).X) - expr.pb(car.X)
        z = (car.X - expr.pb(car.X)) @ dvec
        z = (z - z.mean()) / (z.std() + 1e-9)
        w = np.exp(beta * z); w /= w.sum()
    idx = rng.choice(car.n, min(n_main, car.n) if w is None else n_main,
                     replace=(car.n < n_main) or (w is not None), p=w)
    X, C = car.X[idx], (None if car.C is None else car.C[idx])
    for s, t, f in spec.carrier_mix:
        extra = load(s, t, genes)
        k = int(round(f * spec.n_cells))
        j = rng.choice(extra.n, k, replace=extra.n < k)
        X = np.vstack([X, extra.X[j]])
        if C is not None:
            C = np.vstack([C, (extra.C[j] - extra.C.mean(0)) / rms_radius(extra.C) * rms_radius(car.C)
                           + car.C.mean(0)])
    if spec.morph:
        X, C = morph(car, load(*spec.morph[:2], genes), spec.morph[2], len(idx), rng,
                     expr_from=spec.morph[3] if len(spec.morph) > 3 else "carrier", weights=w,
                     alpha=spec.morph[4] if len(spec.morph) > 4 else 0.0)
    if spec.sources:
        Q = expr.combine([qf(s, t, genes) for s, t, _ in spec.sources], [w for _, _, w in spec.sources])
        X = expr.rank_map(X, Q, rng)
    if spec.delta and spec.delta_gain:
        d = sum(w * expr.pb(load(s, t, genes).X) for s, t, w in spec.delta)
        X = expr.match_mean(X, np.maximum(expr.pb(X) + spec.delta_gain * d, 0))
    if C is not None:
        C = (C - C.mean(0)) * spec.scale
        if spec.radius > 0:
            C = C * (spec.radius / rms_radius(C))
    return X.astype(np.float32), (None if C is None else C.astype(np.float32))


_FLIPS = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def canonical(C):
    """Centre, rotate to principal axes (right-handed), scale to unit RMS radius (as the scorer does)."""
    X = C - C.mean(0)
    r = float(np.sqrt((X ** 2).sum(1).mean()))
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    if np.linalg.det(Vt) < 0:
        Vt[-1] *= -1
    return X @ Vt.T / r, r


def _sw(A, B, rng, n_proj=64):
    D = rng.normal(size=(n_proj, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    m = min(len(A), len(B))
    pa = np.sort((A[rng.choice(len(A), m, False)]) @ D.T, 0)
    pb_ = np.sort((B[rng.choice(len(B), m, False)]) @ D.T, 0)
    return float(np.abs(pa - pb_).mean())


_MORPH_CACHE: dict = {}


def morph(car, other, f, n, rng, expr_from="carrier", m=2500, weights=None, alpha=0.0, return_index=False):
    """Optimal-transport displacement interpolation between two embryos in the canonical frame.
    Both clouds are subsampled to m points, matched one-to-one (exact assignment on squared distance,
    after choosing the proper sign flip that best aligns them), and each matched pair is placed at
    (1-f) a + f b. f may exceed 1 (extrapolation along the matched displacement). Output radius is the
    carrier's; callers rescale. Expression comes from the carrier cell (or the matched other cell).

    alpha > 0 makes the matching expression-aware, as in fused spatial alignment methods (PASTE, moscot,
    DeST-OT, Spateo): cost = (1 - alpha) * spatial + alpha * expression, each term divided by its mean;
    expression distance is taken in a 20-PC space fitted on the two subsamples pooled."""
    from scipy.optimize import linear_sum_assignment
    key = (car.setting, car.t, other.t, m, round(float(alpha), 3))
    if key not in _MORPH_CACHE:
        r0 = np.random.default_rng(12345)
        ia = r0.choice(car.n, min(m, car.n), False); ib = r0.choice(other.n, min(m, other.n), False)
        A, ra = canonical(car.C[ia]); B, _ = canonical(other.C[ib])
        flip = min(_FLIPS, key=lambda fl: _sw(A, B * np.array(fl), np.random.default_rng(0)))
        B = B * np.array(flip)
        cost = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        if alpha > 0:
            from sklearn.decomposition import PCA
            Ea, Eb = car.X[ia], other.X[ib]
            pca = PCA(20, random_state=0).fit(np.vstack([Ea, Eb]))
            Pa, Pb = pca.transform(Ea), pca.transform(Eb)
            ce = ((Pa ** 2).sum(1)[:, None] + (Pb ** 2).sum(1)[None, :] - 2 * Pa @ Pb.T).clip(min=0)
            cost = (1 - alpha) * cost / cost.mean() + alpha * ce / ce.mean()
        ra_, cb = linear_sum_assignment(cost)
        _MORPH_CACHE[key] = (ia[ra_], ib[cb], A[ra_], B[cb], ra)
    ia, ib, A, B, ra = _MORPH_CACHE[key]
    P = ((1 - f) * A + f * B) * ra
    if weights is None:
        j = rng.choice(len(ia), n, replace=len(ia) < n)
    else:
        p = weights[ia] / weights[ia].sum()
        j = rng.choice(len(ia), n, replace=True, p=p)
    X = (car.X[ia[j]] if expr_from == "carrier" else other.X[ib[j]])
    jitter = rng.normal(scale=0.01 * ra, size=(n, 3))
    if return_index:
        return X, (P[j] + jitter).astype(np.float32), ia[j], ib[j]
    return X, (P[j] + jitter).astype(np.float32)


def interp_weights(ta, tb, t, progress=None):
    """Weights (wa, wb) of the two bracketing stages; `progress` overrides the time fraction."""
    f = (t - ta) / (tb - ta) if progress is None else progress
    return 1 - f, f


def size_at(stages, t, mode="loglinear"):
    """Coordinate RMS radius predicted at time t from [(time, radius)] (fit in log radius vs time)."""
    ts = np.array([s for s, _ in stages]); r = np.log([r for _, r in stages])
    if mode == "last2":
        ts, r = ts[-2:], r[-2:]
    A = np.vstack([ts, np.ones_like(ts)]).T
    k, c = np.linalg.lstsq(A, r, rcond=None)[0]
    return float(np.exp(k * t + c))
