"""Robust configuration selection over a parameter grid scored on a few folds.

Rule: regret of a config on a fold = best score on that fold - its score; rank by the WORST regret over folds
(minimax regret); configs within `tol` of the best minimax regret form the near-best set; among them prefer the
one whose grid neighbours (one parameter moved one grid step) are also near-best (plateau), then the least
extreme parameters (mean normalised distance from the grid centre), then the smaller worst regret.
"""
from __future__ import annotations

import numpy as np


def table(rows, params, boards, key="headline"):
    """{config tuple: {board: score}} for configs scored on every board."""
    S = {}
    for r in rows:
        S.setdefault(tuple(r[p] for p in params), {})[r["board"]] = r[key]
    return {c: v for c, v in S.items() if all(b in v for b in boards)}


def analyse(rows, params, boards, key="headline", tol=1.0):
    S = table(rows, params, boards, key)
    grid = {p: sorted({c[i] for c in S}, key=lambda v: (isinstance(v, str), v)) for i, p in enumerate(params)}
    best = {b: max(v[b] for v in S.values()) for b in boards}
    reg = {c: {b: best[b] - v[b] for b in boards} for c, v in S.items()}
    worst = {c: max(r.values()) for c, r in reg.items()}
    m = min(worst.values())
    near = {c for c in S if worst[c] <= m + tol}

    def nbrs(c):
        out = []
        for i, p in enumerate(params):
            g = grid[p]
            j = g.index(c[i])
            for jj in (j - 1, j + 1):
                if 0 <= jj < len(g):
                    cc = c[:i] + (g[jj],) + c[i + 1:]
                    if cc in S:
                        out.append(cc)
        return out

    def plateau(c):
        ns = nbrs(c)
        return float(np.mean([x in near for x in ns])) if ns else 0.0

    def extreme(c):
        e = []
        for i, p in enumerate(params):
            g = grid[p]
            if len(g) > 2:
                mid = (len(g) - 1) / 2
                e.append(abs(g.index(c[i]) - mid) / mid)
        return float(np.mean(e)) if e else 0.0

    choice = min(near, key=lambda c: (-plateau(c), extreme(c), worst[c]))
    info = {c: {"scores": S[c], "mean": float(np.mean(list(S[c].values()))), "regret": reg[c],
                "worst_regret": worst[c], "plateau": plateau(c), "extreme": extreme(c), "near": c in near}
            for c in S}
    region = {p: {str(v): sum(1 for c in near if c[i] == v) for v in grid[p]} for i, p in enumerate(params)}
    return {"params": list(params), "boards": list(boards), "best_per_board": best, "minimax": m,
            "n_configs": len(S), "n_near": len(near), "choice": choice, "region": region, "info": info}


def fmt(c, params):
    return " ".join(f"{p}={v}" for p, v in zip(params, c))


def report(A, top=10, extra=()):
    """Print top-`top` by worst regret, the plateau region, the choice and named extra configs."""
    params, boards, info = A["params"], A["boards"], A["info"]
    print(f"configs {A['n_configs']}  best per board " + " ".join(f"{b}={v:.2f}" for b, v in
                                                                    A["best_per_board"].items()))
    print(f"best minimax regret {A['minimax']:.2f}; near-best set (within 1.0) has {A['n_near']} configs")
    hdr = " ".join(f"{b.split(':')[-1][:14]:>14s}" for b in boards)
    print(f"  {'config':52s} {hdr}   mean  worstR plat")
    ranked = sorted(info, key=lambda c: (info[c]["worst_regret"], -info[c]["mean"]))

    def line(c, tag=""):
        i = info[c]
        print(f"  {fmt(c, params):52s} " + " ".join(f"{i['scores'][b]:14.2f}" for b in boards)
              + f" {i['mean']:6.2f} {i['worst_regret']:6.2f} {i['plateau']:.2f} {tag}")

    for c in ranked[:top]:
        line(c)
    print("plateau region (count of near-best configs per parameter value):")
    for p, d in A["region"].items():
        print(f"  {p}: {d}")
    print("ROBUST CHOICE:")
    line(A["choice"], "<- choice")
    for name, c in extra:
        if c in info:
            print(f"{name}:")
            line(c, f"(rank {ranked.index(c) + 1})")
    return ranked


def jsonable(A):
    out = dict(A)
    out["choice"] = list(A["choice"])
    out["info"] = [{"config": list(c), **v} for c, v in A["info"].items()]
    return out
