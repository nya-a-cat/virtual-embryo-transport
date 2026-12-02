"""Leaderboard headline, reproduced from the official veckit metric functions.

Only the metrics that carry weight are computed (the frozen cell-type probe feeds an unweighted
constraint, so it is skipped). Weights and the skill map follow virtualembryo.ai/challenge/evaluation
as of 2026-11-11; anchors come from panels/index.json for validation boards, or are measured
(copy_last / wt_identity floor, split-half ceiling) for our own backtest folds.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VK = ROOT / "veckit"
sys.path.insert(0, str(VK))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


core = _load("vk_core", VK / "common" / "core_metrics.py")
shape = _load("vk_shape", VK / "common" / "shape_metrics.py")
_t1 = _load("t1_metrics", VK / "T1" / "metrics.py")
_reuse = types.ModuleType("_reuse")
_reuse.t1_metrics = _t1
sys.modules["_reuse"] = _reuse
_t2 = _load("vk_t2_metrics", VK / "T2" / "metrics.py")

# ---- caching of truth-side work (identical results, computed once per truth/reference pair) ----------
# de_genes(true, ref) and the truth-fitted PCA in mmd_unbiased do not depend on the prediction; on T1
# (32k genes) they dominate scoring time.
_DE_CACHE: dict = {}
_orig_de_genes = core.de_genes


def _key(*arrays):
    """Address + shape + a strided content fingerprint, so a recycled buffer never hits a stale entry."""
    out = []
    for a in arrays:
        flat = a.reshape(-1)
        fp = float(flat[:: max(1, flat.size // 4096)].astype(np.float64).sum())
        out.append((a.__array_interface__["data"][0], a.shape, fp))
    return tuple(out)


def _cached_de_genes(X_cond, X_ref, alpha=0.05, min_lfc=core.MIN_LFC, min_cells=10):
    k = _key(np.asarray(X_cond), np.asarray(X_ref)) + (alpha, min_lfc, min_cells)
    if k not in _DE_CACHE:
        _DE_CACHE[k] = _orig_de_genes(X_cond, X_ref, alpha, min_lfc, min_cells)
    return _DE_CACHE[k]


core.de_genes = _cached_de_genes

_PCA_CACHE: dict = {}
_orig_mmd = core.mmd_unbiased


def _cached_mmd(pred_X, true_X, n=2000, n_pc=30, seed=0, scales=(0.25, 0.5, 1.0, 2.0, 4.0)):
    """Same computation as veckit's mmd_unbiased, with the PCA fit and truth-side kernel cached."""
    from sklearn.decomposition import PCA
    from sklearn.metrics.pairwise import rbf_kernel
    pred_X, true_X = core.to_dense(pred_X), core.to_dense(true_X)
    k = _key(true_X) + (n_pc,)
    if k not in _PCA_CACHE:
        _PCA_CACHE[k] = PCA(n_components=min(n_pc, true_X.shape[1]), random_state=0).fit(true_X)
    pca = _PCA_CACHE[k]
    rng = np.random.default_rng(seed)
    A = pca.transform(pred_X[rng.choice(pred_X.shape[0], min(n, pred_X.shape[0]), replace=False)])
    B = pca.transform(true_X[rng.choice(true_X.shape[0], min(n, true_X.shape[0]), replace=False)])
    d2 = np.sum((B[:, None] - B[None, :]) ** 2, -1)
    gamma0 = 1.0 / (np.median(d2[d2 > 0]) + 1e-9)
    na, nb = A.shape[0], B.shape[0]
    tot = 0.0
    for s in scales:
        g = gamma0 * s
        Kaa, Kbb, Kab = rbf_kernel(A, A, g), rbf_kernel(B, B, g), rbf_kernel(A, B, g)
        np.fill_diagonal(Kaa, 0.0); np.fill_diagonal(Kbb, 0.0)
        tot += (Kaa.sum() / (na * (na - 1)) + Kbb.sum() / (nb * (nb - 1)) - 2 * Kab.mean())
    return float(tot / len(scales))


core.mmd_unbiased = _cached_mmd

# metric -> (group, within-group weight, lower_is_better, two_sided)
WEIGHTS = {
    "T1": {"groups": {"des": .25, "dcs": .25, "mmd": .30, "css": .20},
           "metrics": {"de_score": ("des", 1, False), "de_direction": ("dcs", 1, False),
                       "mmd_u": ("mmd", 1, True), "variogram": ("css", 1, True)}},
    "T2": {"groups": {"change": .25, "dist": .25, "shape": .25, "local": .25},
           "metrics": {"de_score": ("change", .5, False), "de_direction": ("change", .5, False),
                       "mmd_u": ("dist", .6, True), "variogram": ("dist", .4, True),
                       "d2_shape": ("shape", 1 / 3, True), "occupancy_dice": ("shape", 1 / 3, False),
                       "scale_log_ratio": ("shape", 1 / 3, True),
                       "neighborhood_mmd": ("local", 1, True)}},
    "T3": {"groups": {"des": .30, "dcs": .25, "sev": .25, "dist": .20},
           "metrics": {"de_score": ("des", 1, False), "de_direction": ("dcs", 1, False),
                       "severity_slope": ("sev", 1, True), "mmd_u": ("dist", .6, True),
                       "variogram": ("dist", .4, True)}},
}
TWO_SIDED = {"scale_log_ratio", "severity_slope"}


def metrics(task, pred_X, true_X, ref_X, pred_C=None, true_C=None, seed=0, which=None):
    """Raw values of the weighted metrics. `ref_X` is the preceding stage (T1/T2) or matched WT (T3)."""
    want = set(WEIGHTS[task]["metrics"]) if which is None else set(which)
    out = {}
    if {"de_score"} & want:
        out["de_score"] = core.de_score(pred_X, true_X, ref_X)["score"]
    if "de_direction" in want:
        out["de_direction"] = core.de_direction(pred_X, true_X, ref_X)
    if "severity_slope" in want:
        out["severity_slope"] = core.severity_slope(pred_X, true_X, ref_X)[0]
    if "mmd_u" in want:
        out["mmd_u"] = core.mmd_unbiased(pred_X, true_X, seed=seed)
    if "variogram" in want:
        out["variogram"] = core.variogram_score(pred_X, true_X, seed=seed)
    if task == "T2":
        if "d2_shape" in want:
            out["d2_shape"] = shape.d2_distance(pred_C, true_C, seed=seed)
        if "occupancy_dice" in want:
            out["occupancy_dice"] = shape.occupancy_dice(pred_C, true_C, seed=seed)[0]
        if "scale_log_ratio" in want:
            out["scale_log_ratio"] = shape.scale_log_ratio(pred_C, true_C)
        if "neighborhood_mmd" in want:
            out["neighborhood_mmd"] = _t2.neighborhood_mmd(pred_X, pred_C, true_X, true_C)
    return {k: (float(v) if v is not None else float("nan")) for k, v in out.items()}


def skill(name, value, floor, ceiling):
    lower = WEIGHTS_LOWER.get(name, True)
    if name in TWO_SIDED:
        value, floor, ceiling = abs(value), abs(floor), abs(ceiling)
        lower = True
    if not np.isfinite(value):
        return 0.0
    s = core.skill(value, floor, ceiling, lower_is_better=lower)
    return 0.0 if not np.isfinite(s) else s


WEIGHTS_LOWER = {m: spec[2] for t in WEIGHTS.values() for m, spec in t["metrics"].items()}


def headline(task, raw, anchors):
    """Weighted 0-100 board score from raw metric values and {metric: {floor, ceiling}} anchors."""
    w = WEIGHTS[task]
    tot = 0.0
    sk = {}
    for m, (g, wm, _) in w["metrics"].items():
        a = anchors[m]
        sk[m] = skill(m, raw.get(m, float("nan")), a["floor"], a["ceiling"])
        tot += w["groups"][g] * wm * sk[m]
    return 100 * tot, sk


def board_keys():
    return set(json.loads((ROOT / "panels" / "index.json").read_text()))


def published_anchors(board):
    idx = json.loads((ROOT / "panels" / "index.json").read_text())
    return idx[board].get("anchors")


def measured_anchors(task, true_X, ref_X, floor_X, true_C=None, floor_C=None, seed=0):
    """Floor = `floor_X` (copy_last / wt_identity) scored against the full target; ceiling = one half of
    the target scored against the other half (the official construction)."""
    floor = metrics(task, floor_X, true_X, ref_X, floor_C, true_C, seed=seed)
    a, b = core.split_half(true_X.shape[0], seed=seed)
    ceil = metrics(task, true_X[a], true_X[b], ref_X,
                   None if true_C is None else true_C[a], None if true_C is None else true_C[b], seed=seed)
    if task == "T3":
        floor["severity_slope"] = core.SEVERITY_LOG_WORST
    return {m: {"floor": floor[m], "ceiling": ceil[m]} for m in floor}
