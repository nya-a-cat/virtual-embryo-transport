"""T1: state-conditional external change on top of the current recipe.

alpha is tied to elapsed time a priori: alpha = days / span, span = mean late-window stage - 9.5 (~6.5 days).
Folds: carrier E9.5 -> E10.5 (1 day; both reference conventions) and carrier E8.5 -> E10.5 (2 days, primary).
Variants: (a) per-cell LFC applied multiplicatively (zeros stay zero); (b) the same plus a Poisson count
redraw from the kNN-smoothed carrier profile, depth calibrated on a null redraw so the zero fraction is kept;
(c) fan-out: 40% unmoved, 30% at alpha, 30% at 2 alpha. Gate = match quality q (cells with poor external
match barely move). GPU."""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, tilt
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.external import direction, hb_mask, lfc
from vec.statedelta import StateDelta

genes = tuple(panel("T1__val"))
s85, s95 = load("rna", 8.5, genes), load("rna", 9.5, genes)
hb = hb_mask(genes)
d = np.where(hb, 0, direction(genes, late=(14.5, 17.5), strains=("cd1",))[0])
Lg = np.where(hb, 0, lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0])
t0 = time.time()
sd = StateDelta(genes, s95.X)
print(f"state-delta model {time.time() - t0:.0f}s; OT mass {sd.ot_mass:.3f}; lfc_e range "
      f"{sd.lfc_e.min():.2f}..{sd.lfc_e.max():.2f}", flush=True)
SPAN = 16.0 - 9.5


def recipe(car, n=5118):
    Xc = gpu.t(car.X)
    zb, zw, _ = tilt.split_by_type(gpu.score_proj(Xc, d), car.celltype)
    w, _ = tilt.weights([zb, zw], [2.0, 0.9])
    idx = np.random.default_rng(0).choice(car.n, n, replace=True, p=w)
    return idx, Xc


def apply_mult(Xsel, cl, q, alpha):
    C = torch.expm1(Xsel.double())
    tot = C.sum(1, keepdim=True)
    C = C * torch.exp(alpha * gpu.t(q, torch.float64)[:, None] * gpu.t(cl, torch.float64))
    C = C * (tot / C.sum(1, keepdim=True).clamp_min(1e-12))
    return torch.log1p(C).float()


def smooth_counts(Xc, idx, car_Z, k=10):
    Zc = gpu.t(car_Z)
    out = torch.empty((len(idx), Xc.shape[1]), dtype=torch.float64, device=gpu.DEV)
    sel = torch.as_tensor(idx, device=gpu.DEV)
    for s in range(0, len(idx), 512):
        nn = torch.cdist(Zc[sel[s:s + 512]], Zc).topk(k, largest=False).indices
        out[s:s + 512] = torch.expm1(Xc[nn.reshape(-1)].double()).reshape(nn.shape[0], k, -1).mean(1)
    return out


def redraw(rate, depth, seed=0):
    g = torch.Generator(device=gpu.DEV).manual_seed(seed)
    p = rate / rate.sum(1, keepdim=True)
    lam = (p * depth).float()
    cnt = torch.poisson(lam, generator=g).double()
    return torch.log1p(cnt / cnt.sum(1, keepdim=True).clamp_min(1) * 1e4).float()


rows = []
for name, car, days, boards in [("carrier E9.5, 1 day", s95, 1.0, ("T1:fold_ref8.5", "T1:val")),
                                ("carrier E8.5, 2 days", s85, 2.0, ("T1:fold_8.5_to_10.5",))]:
    idx, Xc = recipe(car)
    Xsel = Xc[torch.as_tensor(idx, device=gpu.DEV)]
    cl, q = sd.cell_lfc(car.X[idx])
    print(f"\n== {name}: match quality q median {np.median(q):.2f}, q<0.3 share {(q < 0.3).mean():.2f}", flush=True)
    a0 = days / SPAN
    base = gpu.lfc_shift(Xsel, Lg, 0.3)
    car_Z = sd.mpca.transform((car.X[:, sd.have][:, sd.mcols] - sd.own_ms[0]) / sd.own_ms[1])
    sm = smooth_counts(Xc, idx, car_Z)
    zf_own = float((Xsel == 0).float().mean())
    depth = None
    for dep in (1500, 2500, 4000, 6000, 9000):         # null redraw: match the carrier's zero fraction
        zf = float((redraw(sm, dep) == 0).float().mean())
        if depth is None or abs(zf - zf_own) < abs(best - zf_own):
            depth, best = dep, zf
    print(f"   zero fraction carrier {zf_own:.3f}; null redraw depth {depth} -> {best:.3f}", flush=True)
    cands = {"current recipe": base,
             "null redraw (no change)": gpu.lfc_shift(redraw(sm, depth), Lg, 0.3)}
    for mult in (0.5, 1.0, 2.0):
        a = a0 * mult
        cands[f"mult alpha={a:.2f}"] = gpu.lfc_shift(apply_mult(Xsel, cl, q, a), Lg, 0.3)
        rate = sm * torch.exp(a * gpu.t(q, torch.float64)[:, None] * gpu.t(cl, torch.float64))
        cands[f"redraw alpha={a:.2f}"] = gpu.lfc_shift(redraw(rate, depth), Lg, 0.3)
    n = len(idx)
    cut = np.random.default_rng(3).permutation(n)
    i1, i2 = cut[: int(0.4 * n)], cut[int(0.4 * n): int(0.7 * n)]
    m1 = apply_mult(Xsel, cl, q, a0)
    m2 = apply_mult(Xsel, cl, q, 2 * a0)
    fan = m2.clone()
    fan[torch.as_tensor(i1, device=gpu.DEV)] = Xsel[torch.as_tensor(i1, device=gpu.DEV)]
    fan[torch.as_tensor(i2, device=gpu.DEV)] = m1[torch.as_tensor(i2, device=gpu.DEV)]
    cands[f"fan-out 40/30/30 alpha={a0:.2f}"] = gpu.lfc_shift(fan, Lg, 0.3)
    for cname, X in cands.items():
        for board in boards:
            r = evaluate(board, None, pred=(X, None))
            rows.append({"fold": name, "board": board, "note": cname, **r})
            print(f"   {board:20s} {r['headline']:6.2f} +- {r['sd']:.2f} {cname:30s}",
                  " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items()), flush=True)
json.dump(rows, open(OUT / "t1sd.json", "w"), indent=1)
