"""GPU (torch) versions of the heavy operations: generation (tilt, resampling, count-space shift) and the
expensive metrics (MMD, variogram, neighbourhood MMD).

The metric math mirrors veckit line by line. Every random index is drawn on the CPU with numpy's Generator in
the same call order as veckit, so the cells / gene pairs entering each statistic are identical and results
agree with the official CPU code up to float rounding (checked by jobs/gpu_check.py). The cheap, rank-based
metrics (DES, DCS, severity) and the shape metrics still call the official functions.
"""
from __future__ import annotations

import numpy as np
import torch

from . import score

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F64 = torch.float64


def t(x, dtype=torch.float32):
    return x.to(DEV, dtype) if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), dtype=dtype, device=DEV)


def n_rows(X):
    return X.shape[0]


# ------------------------------------------------------------------------------------------ generation
def lfc_shift(X, lfc, lam=1.0, renorm=True):
    """expm1 -> multiply by exp(lam * lfc) -> renormalise each cell to its original total -> log1p."""
    C = torch.expm1(X.to(F64))
    tot = C.sum(1, keepdim=True)
    C = C * torch.exp(lam * t(lfc, F64))[None, :]
    if renorm:
        C = C * (tot / C.sum(1, keepdim=True).clamp_min(1e-12))
    return torch.log1p(C).to(torch.float32)


def score_proj(X, direction):
    """Standardised projection of every cell on a direction (same as tilt.score_ext)."""
    d = t(direction)
    z = X @ d - (X.mean(0) @ d)
    z = (z - z.mean()) / (z.std(unbiased=False) + 1e-9)
    return z.cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------ metrics
_TRUTH: dict = {}


def _truth_state(true_X, n_pc):
    """PCA fitted on the truth (sklearn, identical to veckit) with its mean / components on the GPU."""
    key = score._key(true_X) + (n_pc,)
    if key not in _TRUTH:
        from sklearn.decomposition import PCA
        if key not in score._PCA_CACHE:
            score._PCA_CACHE[key] = PCA(n_components=min(n_pc, true_X.shape[1]), random_state=0).fit(true_X)
        pca = score._PCA_CACHE[key]
        _TRUTH[key] = {"mean": t(pca.mean_, F64), "comp": t(pca.components_, F64), "X": t(true_X), "seed": {}}
    return _TRUTH[key]


def _project(X, st):
    return X.to(F64) @ st["comp"].T - st["mean"] @ st["comp"].T


def _sq(A, B):
    return torch.cdist(A, B, p=2, compute_mode="donot_use_mm_for_euclid_dist").pow(2)


def mmd_unbiased(pred, true_X, n=2000, n_pc=30, seed=0, scales=(0.25, 0.5, 1.0, 2.0, 4.0)):
    st = _truth_state(true_X, n_pc)
    rng = np.random.default_rng(seed)
    ia = rng.choice(n_rows(pred), min(n, n_rows(pred)), replace=False)
    ib = rng.choice(true_X.shape[0], min(n, true_X.shape[0]), replace=False)
    A = _project(pred[torch.as_tensor(ia, device=DEV)], st)
    skey = (seed, n)
    if skey not in st["seed"]:
        B = _project(st["X"][torch.as_tensor(ib, device=DEV)], st)
        d2 = _sq(B, B)
        gamma0 = 1.0 / (float(torch.quantile(d2[d2 > 0], 0.5)) + 1e-9) if d2.numel() <= 16_000_000 else \
            1.0 / (float(np.median(d2[d2 > 0].cpu().numpy())) + 1e-9)
        st["seed"][skey] = (B, d2, gamma0)
    B, Dbb, gamma0 = st["seed"][skey]
    Daa, Dab = _sq(A, A), _sq(A, B)
    na, nb = A.shape[0], B.shape[0]
    tot = 0.0
    for s in scales:
        g = gamma0 * s
        Kaa, Kbb, Kab = torch.exp(-g * Daa), torch.exp(-g * Dbb), torch.exp(-g * Dab)
        tot += float((Kaa.sum() - Kaa.diagonal().sum()) / (na * (na - 1))
                     + (Kbb.sum() - Kbb.diagonal().sum()) / (nb * (nb - 1)) - 2 * Kab.mean())
    return tot / len(scales)


def variogram_score(pred, true_X, n_pairs=20000, n_cells=1500, p=0.5, seed=0):
    st = _truth_state(true_X, 30)
    rng = np.random.default_rng(seed)
    ia = rng.choice(n_rows(pred), min(n_cells, n_rows(pred)), replace=False)
    ib = rng.choice(true_X.shape[0], min(n_cells, true_X.shape[0]), replace=False)
    G = true_X.shape[1]
    i = rng.integers(0, G, n_pairs); j = rng.integers(0, G, n_pairs)
    keep = i != j
    i, j = torch.as_tensor(i[keep], device=DEV), torch.as_tensor(j[keep], device=DEV)

    def v(M):
        return (M[:, i] - M[:, j]).abs().pow(p).to(F64).mean(0)

    va = v(pred[torch.as_tensor(ia, device=DEV)])
    vb = v(st["X"][torch.as_tensor(ib, device=DEV)])
    return float(((va - vb) ** 2).mean())


def _nb_pb(X, C, k=15, chunk=4096):
    """Mean expression of each cell's k nearest spatial neighbours (self included, as in veckit)."""
    Ct = t(C, F64)
    out = torch.empty((Ct.shape[0], X.shape[1]), dtype=torch.float32, device=DEV)
    for s in range(0, Ct.shape[0], chunk):
        idx = torch.cdist(Ct[s:s + chunk], Ct, compute_mode="donot_use_mm_for_euclid_dist").topk(k, largest=False).indices
        out[s:s + chunk] = X[idx.reshape(-1)].reshape(idx.shape[0], k, -1).mean(1)
    return out


_NB_TRUTH: dict = {}


def neighborhood_mmd(pred, pred_C, true_X, true_C, k=15, n=2000):
    key = score._key(true_X, np.asarray(true_C)) + (k,)
    if key not in _NB_TRUTH:
        _NB_TRUTH[key] = score._t2._knn_neighborhood_pb(true_X, true_C, k)   # official CPU, once per truth
    return mmd_unbiased(_nb_pb(pred, pred_C, k), _NB_TRUTH[key], n=n)


def metrics(task, pred, true_X, ref_X, pred_C=None, true_C=None, seed=0):
    """Same keys and definitions as score.metrics; `pred` is a torch tensor on the GPU (cells x genes)."""
    pred = t(pred)
    pb_row = pred.to(F64).mean(0).cpu().numpy().astype(np.float32)[None, :]
    out = {"de_score": score.core.de_score(pb_row, true_X, ref_X)["score"],
           "de_direction": score.core.de_direction(pb_row, true_X, ref_X),
           "mmd_u": mmd_unbiased(pred, true_X, seed=seed),
           "variogram": variogram_score(pred, true_X, seed=seed)}
    if task == "T3":
        out["severity_slope"] = score.core.severity_slope(pb_row, true_X, ref_X)[0]
    if task == "T2":
        Cn = pred_C.cpu().numpy() if isinstance(pred_C, torch.Tensor) else np.asarray(pred_C)
        out["d2_shape"] = score.shape.d2_distance(Cn, true_C, seed=seed)
        out["occupancy_dice"] = score.shape.occupancy_dice(Cn, true_C, seed=seed)[0]
        out["scale_log_ratio"] = score.shape.scale_log_ratio(Cn, true_C)
        out["neighborhood_mmd"] = neighborhood_mmd(pred, Cn, true_X, true_C)
    return {k: (float(v) if v is not None else float("nan")) for k, v in out.items()}
