"""Build test-board candidate files and run the free server format check on each.

usage: make_test.py <candidate-name> [...]     (names from CANDIDATES below; 'all' builds every one)
Files go to /content/vec/out/sub/<name>.h5ad with a JSON sidecar (spec, sha, format-check reply).
Nothing here spends a P3 attempt.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import methods
from vec.boards import TEST
from vec.data import OUT, load, panel
from vec.methods import Spec, rms_radius
from vec.submit import format_check, write_h5ad

H, E = "heart", "embryo"


def emb_radius(t):
    g = tuple(panel("T2__embryo__test_interp"))
    ra, rb = rms_radius(load(E, 7.5, g).C), rms_radius(load(E, 8.0, g).C)
    f = (t - 7.5) / 0.5
    return ra ** (1 - f) * rb ** f


def t3_gata4_pooled():
    """Pooled Gata4 KO cells; the Gata4 column itself is rank-mapped back to the WT E8.75 marginal, since the
    loss of Gata4 transcript is specific to that knockout."""
    import numpy as np
    from vec.expr import quantiles, rank_map
    genes = tuple(panel("T3__bcatenin"))
    ko, wt = load("gata4", 8.75, genes), load(H, 8.75, genes)
    rng = np.random.default_rng(0)
    idx = rng.choice(ko.n, 7449, replace=False)
    X = ko.X[idx].copy()
    g = genes.index("Gata4")
    X[:, [g]] = rank_map(X[:, [g]], quantiles(wt.X[:, [g]]), rng)
    return X, ko.C[idx]


def t3_stage(f, n=5000):
    """WT E8.75 cells (all of them) with every gene's marginal moved a fraction f toward WT E9.5 by quantile
    interpolation, then n cells drawn (seed 0); own spatial_3D coordinates of the drawn carrier cells, centred.
    Exactly the generator validated in jobs/t3_ko.py / jobs/t3_fine.py (vec/ko.py::Transfer.build)."""
    def make():
        from vec.ko import Transfer
        genes = tuple(panel("T3__bcatenin"))
        T = Transfer(genes, (H, 8.75), load(H, 8.75, genes).celltype, [])
        X, idx = T.build(f=f, n=n, seed=0)
        C = T.wt.C[idx]
        return X, C - C.mean(0)
    return make


def t3_mix_stage(p, f, n=7449):
    """Fraction p of real WT E9.5 cells plus (1-p) WT E8.75 cells with marginals moved a fraction f toward
    WT E9.5 by quantile interpolation (seed 0), using max_cells and centred spatial_3D coordinates."""
    def make():
        from vec.ko import NEXT, Transfer
        genes = tuple(panel("T3__bcatenin"))
        T = Transfer(genes, (H, 8.75), load(H, 8.75, genes).celltype, [])
        X, i0, i1 = T.build_mix(p, f, n=n, seed=0)
        nxt = load(*NEXT[(H, 8.75)], genes)
        C = np.vstack([T.wt.C[i0] - T.wt.C[i0].mean(0), nxt.C[i1] - nxt.C[i1].mean(0)])
        assert np.isfinite(X).all() and np.isfinite(C).all()
        return X, C
    return make


def heart_e95(f, lam, n=8393, clip=None, cap=5.0):
    """Heart E9.5 cells (the last original training stage, i.e. the stage the organisers' copy_last floor
    reproduces) drawn uniformly without replacement; per-gene means moved a fraction f toward WT E10.5 by
    count-space scaling (zeros stay zero, within-cell structure kept); then the external count-space LFC lam
    (UCSC mouse-dev-heart, haemoglobin genes masked). Own coordinates rescaled to the same absolute RMS radius
    rule as heartA (E10.5 radius x 1.3). Motivated by attempt 1 (E10.5 carrier) scoring below the floor on
    every distribution metric; no property of the target is derived from any score."""
    def make():
        from vec.expr import lfc_shift, match_logmean, pb
        from vec.external import hb_mask, lfc
        from vec.methods import rms_radius
        genes = tuple(panel("T2__heart__test_extrap"))
        e95, e105 = load(H, 9.5, genes), load(H, 10.5, genes)
        rng = np.random.default_rng(0)
        idx = rng.choice(e95.n, n, replace=False)
        X = e95.X[idx]
        if f:
            # cap: a gene barely expressed at E9.5 but higher in the broader E10.5 sample would otherwise
            # have its few expressing cells scaled up to ~e^5, far beyond any observed value
            X = match_logmean(X, (1 - f) * pb(e95.X) + f * pb(e105.X), max_log_scale=cap)
        if lam:
            L = np.where(hb_mask(genes), 0, lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0])
            if clip is not None:   # low-expression genes get huge, noisy ratios in the external data
                L = np.clip(L, -clip, clip)
            X = lfc_shift(X, L, lam)
        C = e95.C[idx] - e95.C[idx].mean(0)
        C = C * (1.3 * rms_radius(e105.C) / rms_radius(C))
        assert np.isfinite(X).all() and (X >= 0).all() and np.isfinite(C).all()
        return X, C
    return make


def heart_tilt():
    """E10.5 heart cells resampled with an exponential tilt (beta 0.25) along the external developmental
    direction; own coordinates kept (centred)."""
    import numpy as np
    from vec.expr import pb
    from vec.external import direction
    genes = tuple(panel("T2__heart__test_extrap"))
    car = load(H, 10.5, genes)
    d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
    z = (car.X - pb(car.X)) @ d
    z = (z - z.mean()) / z.std()
    rng = np.random.default_rng(0)
    w = np.exp(0.25 * z); w /= w.sum()
    idx = rng.choice(car.n, 8393, replace=True, p=w)
    C = car.C[idx] + rng.normal(scale=2.0, size=(8393, 3))
    return car.X[idx], C - C.mean(0)


def t1_lfc_tilt(lam, beta=0.25):
    """E10.5 cells tilted (beta 0.25) along the external log-mean direction, then shifted in count space by
    lam x external LFC (CD1 E9.5 -> E14.5-17.5), renormalised per cell. lam is set from the developmental
    clock (own steps regressed on the external axis), not from any test score."""
    def make():
        import numpy as np
        from vec.expr import lfc_shift, pb
        from vec.external import direction, lfc
        genes = tuple(panel("T1__test"))
        car = load("rna", 10.5, genes)
        d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
        L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
        z = (car.X - pb(car.X)) @ d
        z = (z - z.mean()) / z.std()
        rng = np.random.default_rng(0)
        w = np.exp(beta * z); w /= w.sum()
        idx = rng.choice(car.n, 5118, replace=True, p=w)
        return lfc_shift(car.X[idx], L, lam), None
    return make


def t1_bw(bb, bw, lam):
    """E10.5 cells resampled with an external-direction tilt split into a between-type part (strength bb,
    our own official E10.5 cell-type labels) and a within-type part (strength bw), then shifted in count space
    by lam x external LFC (CD1 E9.5 -> E14.5-17.5), renormalised per cell."""
    def make():
        import numpy as np
        from vec import tilt
        from vec.expr import lfc_shift
        from vec.external import direction, hb_mask, lfc
        genes = tuple(panel("T1__test"))
        car = load("rna", 10.5, genes)
        d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
        L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
        hb = hb_mask(genes)
        d, L = np.where(hb, 0, d), np.where(hb, 0, L)
        zb, zw, info = tilt.split_by_type(tilt.score_ext(car.X, d), car.celltype)
        w, ess = tilt.weights([zb, zw], [bb, bw])
        print("E10.5 types", info["n_types"], "between share %.2f" % info["between_share"], "ess %.0f" % ess,
              {k: v for k, v in sorted(info["type_means"].items(), key=lambda kv: -kv[1])}, flush=True)
        idx = np.random.default_rng(0).choice(car.n, 5118, replace=True, p=w)
        types, counts = np.unique(car.celltype[idx], return_counts=True)
        print("resampled composition", dict(sorted(zip(types.tolist(), (counts / 5118).round(3).tolist()),
                                                   key=lambda kv: -kv[1])[:10]), flush=True)
        return lfc_shift(car.X[idx], L, lam), None
    return make


def heart_v2(beta, lam, rmul):
    """E10.5 heart cells tilted along the external direction, count-space external LFC lam, own coordinates
    scaled by rmul (growth guess; 1.3 = one day of E9.5->E10.5 growth)."""
    def make():
        import numpy as np
        from vec.expr import lfc_shift, pb
        from vec.external import direction, lfc
        from vec.methods import rms_radius
        genes = tuple(panel("T2__heart__test_extrap"))
        car = load(H, 10.5, genes)
        d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
        L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
        z = (car.X - pb(car.X)) @ d
        z = (z - z.mean()) / z.std()
        rng = np.random.default_rng(0)
        w = np.exp(beta * z); w /= w.sum()
        idx = rng.choice(car.n, 8393, replace=True, p=w)
        X = lfc_shift(car.X[idx], L, lam) if lam else car.X[idx]
        C = car.C[idx] + rng.normal(scale=2.0, size=(8393, 3))
        C = (C - C.mean(0)) * (rmul * rms_radius(car.C) / rms_radius(C))
        return X, C
    return make


def emb_close(op, n, geom):
    """Embryo E7.75 from brackets E7.5 (carrier) / E8.0 at fraction 0.5, radius log-interpolated (vec/legacy.py)."""
    def make():
        from vec.legacy import interp
        return interp(tuple(panel("T2__embryo__test_interp")), 7.5, 8.0, 7.75, op, n, geom)
    return make


def emb_mix_close(p, fm, op, n=5000):
    """Embryo E7.75 from brackets E7.5 / E8.0 at fraction 0.5: hurdle operator on a carrier whose expression comes
    from the matched E8.0 cell for a fraction p of cells, OT positions at fm (vec/legacy.py::interp_mix)."""
    def make():
        from vec.legacy import interp_mix
        return interp_mix(tuple(panel("T2__embryo__test_interp")), 7.5, 8.0, 7.75, p, fm, op, n)
    return make


CUSTOM = {
          # T3 attempt-2 recommendation (2026-11-13): dominates t3_dev03 across all 3 leave-one-genotype-out folds
          # (Mab21l2 +6.57, Gata4 r2 +16.30, r1 +11.25 over wt_identity, worstMMD 43.5, fl 0.26; jobs/t3_mix_check.py)
          "t3_mix20_f10": ("T3:bcatenin", t3_mix_stage(0.20, 0.10, 7449),
                           "20% real WT E9.5 cells + 80% WT E8.75 cells moved 0.10 toward WT E9.5 (quantile "
                           "interpolation), 7449 cells (max_cells), own centred coordinates"),
          # earlier T3 attempt-2 baseline (Mab21l2 +6.01, Gata4 r2 +15.79, r1 +10.82)
          "t3_dev03": ("T3:bcatenin", t3_stage(0.3),
                       "WT E8.75 cells, marginals moved 0.3 of the way toward WT E9.5 (quantile interpolation), "
                       "5000 cells, own coordinates"),
          # robust choice of jobs/sweep_emb.py (2026-11-13): +3.7 over legacy (mean of 3 builds), >= +2.7 on each fold
          "emb_hurdle_mix_close": ("T2:embryo:test_interp", emb_mix_close(1.0, 0.3, "global"),
                                   "global hurdle anchoring E7.5/E8.0 at f=0.5 on 5000 OT-matched cells: expression "
                                   "from the matched E8.0 cell (p=1), positions OT morph 0.3 toward E8.0, "
                                   "log-interpolated radius"),
          "emb_legacy_close": ("T2:embryo:test_interp", emb_close("type", 5000, "own"),
                               "legacy method: E7.5 carrier (5000), per-type hurdle anchoring E7.5/E8.0 at f=0.5, "
                               "own coordinates at the log-interpolated radius"),
          # best robust config of jobs/bt_emb_factorial.py (> legacy on all 3 folds, but each by < 1 point)
          "emb_best_close": ("T2:embryo:test_interp", emb_close("type", 5000, "morph15"),
                             "legacy expression operator (per-type hurdle, E7.5/E8.0, f=0.5), 5000 cells, OT morph "
                             "0.15 toward E8.0 keeping carrier expression, log-interpolated radius"),
          **{f"t1_bw{int(bb * 100):03d}_{int(bw * 100):03d}_l045": (
              "T1:test", t1_bw(bb, bw, 0.45),
              f"E10.5 cells, external tilt between-type {bb} / within-type {bw}, ext LFC 0.45, haemoglobin genes "
              "excluded from the external signal (UCSC mouse-dev-heart)")
             for bb, bw in [(2.0, 0.9), (1.5, 0.9), (1.0, 1.25), (0.5, 1.25)]},
          "t1_bw200_125_l030": ("T1:test", t1_bw(2.0, 1.25, 0.3),
                                "E10.5 cells, external tilt between-type 2.0 / within-type 1.25, ext LFC 0.3, "
                                "haemoglobin genes excluded from the external signal (UCSC mouse-dev-heart)"),
          "t1A_b125_l045": ("T1:test", t1_lfc_tilt(0.45, 1.25),
                            "E10.5 cells, tilt 1.25 + count-space external LFC 0.45 (UCSC mouse-dev-heart)"),
          "t1B_b15_l08": ("T1:test", t1_lfc_tilt(0.8, 1.5),
                          "E10.5 cells, tilt 1.5 + count-space external LFC 0.8 (UCSC mouse-dev-heart)"),
          "heart_e95_f025_l06cc": ("T2:heart:test_extrap", heart_e95(0.25, 0.6, clip=1.5, cap=1.0),
                                   "E9.5 cells, means 0.25 toward E10.5 (per-gene scale capped at e^1), ext LFC 0.6 "
                                   "clipped to +-1.5 (UCSC mouse-dev-heart, cells in (E9.5, E13.5] removed), radius = "
                                   "E10.5 x 1.3"),
          "heart_e95_f025_l06c": ("T2:heart:test_extrap", heart_e95(0.25, 0.6, clip=1.5),
                                  "E9.5 cells, means 0.25 toward E10.5, ext LFC 0.6 clipped to +-1.5 (UCSC "
                                  "mouse-dev-heart, cells in (E9.5, E13.5] removed), radius = E10.5 x 1.3"),
          "heart_e95_f025_l06": ("T2:heart:test_extrap", heart_e95(0.25, 0.6),
                                 "E9.5 cells, means 0.25 toward E10.5, ext LFC 0.6 (UCSC mouse-dev-heart, "
                                 "cells in (E9.5, E13.5] removed), radius = E10.5 x 1.3"),
          "heartA_b05_l06_r13": ("T2:heart:test_extrap", heart_v2(0.5, 0.6, 1.3),
                                 "E10.5 cells, tilt 0.5, ext LFC 0.6, radius x1.3 (UCSC mouse-dev-heart)"),
          "heartB_b05_l06_r16": ("T2:heart:test_extrap", heart_v2(0.5, 0.6, 1.6),
                                 "E10.5 cells, tilt 0.5, ext LFC 0.6, radius x1.6 (UCSC mouse-dev-heart)"),
          "heartA_b05_l03_r15": ("T2:heart:test_extrap", heart_v2(0.5, 0.3, 1.5),
                                 "E10.5 cells, tilt 0.5, ext LFC 0.3, radius x1.5 (UCSC mouse-dev-heart)"),
          "heartB_b025_l06_r13": ("T2:heart:test_extrap", heart_v2(0.25, 0.6, 1.3),
                                  "E10.5 cells, tilt 0.25, ext LFC 0.6, radius x1.3 (UCSC mouse-dev-heart)"),
          "t1_lfc_tilt_lam10": ("T1:test", t1_lfc_tilt(1.0),
                                "E10.5 cells, tilt 0.25 + count-space external LFC lam 1.0 (UCSC mouse-dev-heart)"),
          "t1_lfc_tilt_lam16": ("T1:test", t1_lfc_tilt(1.6),
                                "E10.5 cells, tilt 0.25 + count-space external LFC lam 1.6 (UCSC mouse-dev-heart)"),"t3A_gata4_pooled": ("T3:bcatenin", t3_gata4_pooled,
                               "pooled Gata4 KO E8.75 cells (official validation answers), Gata4 column mapped to WT"),
          "heart_tilt025": ("T2:heart:test_extrap", heart_tilt,
                            "E10.5 cells tilted along external heart direction (UCSC mouse-dev-heart, E9.5 vs E14.5-17.5)")}

CANDIDATES = {
    # T3 B: complementary hypothesis to A -- the KO embryo is developmentally delayed (WT E8.75 toward E8.5)
    "t3B_delay": ("T3:bcatenin", lambda: Spec([(H, 8.75, 0.3), (H, 8.5, 0.7)], (H, 8.75), 5000,
                                              note="WT E8.75 marginals moved toward WT E8.5 (delay), f=0.7")),
    "emb_f50_morph30": ("T2:embryo:test_interp", lambda: Spec([(E, 7.5, 0.5), (E, 8.0, 0.5)], (E, 7.5), 2000,
                                                              radius=emb_radius(7.75), morph=(E, 8.0, 0.30, "other"),
                                                              note="E7.5/E8.0 quantile midpoint, OT morph 0.30")),
    # T3: pooled Gata4 KO embryos at the same stage (replicate transfer scored 81 on the Gata4 board)
    "t3_gata4cells": ("T3:bcatenin", lambda: Spec([], ("gata4", 8.75), 5000,
                                                   note="pooled Gata4 KO E8.75 cells as the KO-state carrier")),
    # T3: WT E8.75 moved 0.8 of the way to WT E9.5 (stage-offset model, 67 on the Gata4 board)
    "t3_dev08": ("T3:bcatenin", lambda: Spec([(H, 8.75, 0.2), (H, 9.5, 0.8)], (H, 8.75), 5000,
                                             note="WT E8.75 marginals moved toward E9.5, f=0.8")),
    # T2 embryo E7.75: bracket E7.5 / E8.0, expression weight = time fraction, light OT morph
    "emb_f50_morph15": ("T2:embryo:test_interp", lambda: Spec([(E, 7.5, 0.5), (E, 8.0, 0.5)], (E, 7.5), 2000,
                                                              radius=emb_radius(7.75), morph=(E, 8.0, 0.15, "other"),
                                                              note="E7.5/E8.0 quantile midpoint, OT morph 0.15")),
}

names = list(CANDIDATES) + list(CUSTOM) if sys.argv[1:] == ["all"] else sys.argv[1:]
for name in names:
    if name in CUSTOM:
        board, fn, note = CUSTOM[name]
        b = TEST[board]
        genes = tuple(panel(b.panel))
        X, C = fn()
        spec = methods.Spec([], ("custom", 0), X.shape[0], note=note)
    else:
        board, make = CANDIDATES[name]
        b = TEST[board]
        genes = tuple(panel(b.panel))
        spec = make()
        X, C = methods.build(spec, genes)
    path = OUT / "sub" / f"{name}.h5ad"
    sha = write_h5ad(path, X, genes, C if b.needs_coords else None, meta={"spec": spec.as_dict(), "board": board})
    code, body = format_check(board, path, name)
    side = {"name": name, "board": board, "sha": sha, "cells": int(X.shape[0]), "spec": spec.as_dict(),
            "format_check": {"http": code, "body": body}}
    (OUT / "sub" / f"{name}.json").write_text(json.dumps(side, indent=1, default=str))
    print(name, board, X.shape, sha, "format-check", code, json.dumps(body, default=str)[:300], flush=True)
    Xn = np.asarray(X)
    print(f"  {name}: cells {Xn.shape[0]} genes {Xn.shape[1]} rms_radius "
          f"{rms_radius(C) if C is not None else float('nan'):.3f} zero_frac {(Xn == 0).mean():.4f} "
          f"X min {Xn.min():.4f} max {Xn.max():.4f}", flush=True)
