"""Score a Spec on a validation board: official-size truth/reference subsamples, several seeds,
published anchors -> headline (mean over seeds) plus mean raw metrics and per-metric skills."""
from __future__ import annotations

import functools

import numpy as np

from . import methods, score
from .boards import VAL
from .data import load, official_subsample, panel


@functools.lru_cache(maxsize=16)
def truth_ref(board, seed):
    b = VAL[board]
    genes = tuple(panel(b.panel))
    tgt, ref = load(*b.target, genes), load(*b.ref, genes)
    if board == "T3:gata4":
        tgt = tgt.take(np.where(tgt.group == "M164-KO2")[0])
    return official_subsample(tgt, b.truth_cells, 100 + seed), official_subsample(ref, b.ref_cells, 200 + seed)


@functools.lru_cache(maxsize=16)
def measured(board, seed):
    """Floor = reference working copy (copy_last); ceiling = split-half of the truth working copy."""
    b = VAL[board]
    T, R = truth_ref(board, seed)
    return score.measured_anchors(b.task, T.X, R.X, R.X, T.C, R.C)


def evaluate(board, spec, seeds=(0, 1, 2), pred=None):
    b = VAL[board]
    genes = tuple(panel(b.panel))
    published = score.published_anchors(board) if board in score.board_keys() else None
    heads, raws, skills = [], [], []
    for s in seeds:
        T, R = truth_ref(board, s)
        anchors = published or measured(board, s)
        if pred is None:
            spec.seed = s
            X, C = methods.build(spec, genes)
        else:
            X, C = pred
        if type(X).__module__.startswith("torch"):      # GPU path: same statistics, torch implementation
            from . import gpu
            raw = gpu.metrics(b.task, X, T.X, R.X, C, T.C, seed=0)
        else:
            raw = score.metrics(b.task, X, T.X, R.X, C, T.C, seed=0)
        h, sk = score.headline(b.task, raw, anchors)
        heads.append(h); raws.append(raw); skills.append(sk)
    mean = lambda rows: {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    return {"headline": float(np.mean(heads)), "sd": float(np.std(heads)), "raw": mean(raws),
            "skill": mean(skills)}
