"""Bracket interpolation for the embryo board, factored so each ingredient can be switched separately.

interp(genes, tl, tr, t, op, n, geom) builds a prediction at time t from the left bracket tl (carrier) and the
right bracket tr, at time fraction f = (t - tl) / (tr - tl):

  op    "type"   per-cell-type hurdle + quantile anchoring (vec.expr.hurdle_map), global hurdle fallback for
                 types with < 20 cells in the carrier or either bracket   (the legacy P3 method)
        "global" global hurdle + quantile anchoring only
        "rank"   global quantile interpolation written by rank (vec.expr.rank_map; the Spec `sources` path)
  n     number of output cells (carrier cells drawn from the left bracket without replacement)
  geom  "own"     carrier's own coordinates                                          (legacy)
        "morph15" OT displacement interpolation 0.15 toward the right bracket, carrier expression
        "morph30o" OT displacement interpolation 0.30, expression from the matched right-bracket cells
                  (only with op "rank"; this is the Spec recipe with morph=(E, tr, 0.30, "other"))
  In all cases the coordinates are centred and rescaled to the log-interpolated RMS radius.

legacy(genes, tl, tr, t, n=5000) is the exact method behind the 73.49 embryo entry.
"""
from __future__ import annotations

import numpy as np

from . import expr
from .data import load
from .methods import morph, qf, rms_radius

GEOMS = {"own": None, "morph15": (0.15, "carrier"), "morph30o": (0.30, "other")}


def _hurdle(op, car, lab, L, R, f, rng):
    out = expr.hurdle_map(car, L.X, R.X, f, rng)                       # global
    if op == "type":
        for ty in np.unique(lab):
            rows = np.where(lab == ty)[0]
            lb, rb = L.X[L.celltype == ty], R.X[R.celltype == ty]
            if len(rows) >= 20 and len(lb) >= 20 and len(rb) >= 20:
                out[rows] = expr.hurdle_map(car[rows], lb, rb, f, rng)
    return out


def interp(genes, tl, tr, t, op="type", n=5000, geom="own", seed=0, setting="embryo"):
    if geom == "morph30o" and op != "rank":
        raise ValueError("morph30o takes expression from the right bracket; only op 'rank' is defined")
    rng = np.random.default_rng(seed)
    L, R = load(setting, tl, genes), load(setting, tr, genes)
    f = (t - tl) / (tr - tl)
    if GEOMS[geom] is None:
        idx = np.sort(rng.choice(L.n, min(n, L.n), replace=False))
        car, lab, C = L.X[idx], L.celltype[idx], L.C[idx]
    else:
        fm, src = GEOMS[geom]
        car, C, ia, ib = morph(L, R, fm, n, rng, expr_from=src, m=max(2500, n), return_index=True)
        lab = L.celltype[ia]
    if op == "rank":
        Q = expr.combine([qf(setting, tl, genes), qf(setting, tr, genes)], [1 - f, f])
        X = expr.rank_map(car, Q, rng)
    else:
        X = _hurdle(op, car, lab, L, R, f, rng)
    C = C - C.mean(0)
    r = rms_radius(L.C) ** (1 - f) * rms_radius(R.C) ** f
    return X.astype(np.float32), (C * (r / rms_radius(C))).astype(np.float32)


def legacy(genes, tl, tr, t, n=5000, seed=0, setting="embryo"):
    return interp(genes, tl, tr, t, "type", n, "own", seed, setting)


def interp_mix(genes, tl, tr, t, p=0.0, fm=0.0, op="type", n=5000, seed=0, setting="embryo"):
    """Hurdle operator on a mixed carrier. Cells come from the OT matching of the left and right brackets
    (vec.methods.morph, m = max(2500, n)); positions are the matched displacement interpolation at fm (fm = 0:
    the left cell's own position); a random fraction p of the emitted cells take their expression AND cell-type
    label from the matched right-bracket cell, the rest from the left cell. Then the hurdle operator (op "type":
    per-type on each emitted cell's own label, global fallback; op "global") at the time fraction
    f = (t - tl) / (tr - tl), coordinates rescaled to the log-interpolated radius.
    p = fm = 0 is exactly interp(..., op, n, "own") (the legacy method for op "type")."""
    if p == 0 and fm == 0:
        return interp(genes, tl, tr, t, op, n, "own", seed, setting)
    rng = np.random.default_rng(seed)
    L, R = load(setting, tl, genes), load(setting, tr, genes)
    f = (t - tl) / (tr - tl)
    car, C, ia, ib = morph(L, R, fm, n, rng, expr_from="carrier", m=max(2500, n), return_index=True)
    lab = L.celltype[ia].copy()
    k = int(round(p * len(ia)))
    if k > 0:
        rows = np.arange(len(ia)) if k == len(ia) else np.sort(rng.choice(len(ia), k, replace=False))
        car = car.copy()
        car[rows] = R.X[ib[rows]]
        lab = lab.astype(object)
        lab[rows] = R.celltype[ib[rows]]
    X = _hurdle(op, car, lab, L, R, f, rng)
    C = C - C.mean(0)
    r = rms_radius(L.C) ** (1 - f) * rms_radius(R.C) ** f
    return X.astype(np.float32), (C * (r / rms_radius(C))).astype(np.float32)
