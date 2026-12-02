"""T1: cell-level displacement on top of the current recipe (tilt + external LFC).

For each carrier cell x (stage S) its 'ancestor profile' a(x) is the mean of its k nearest cells of the
previous stage S-1 in a PC space fitted on S-1 and S only. The cell is moved by gamma times its own last step:
    additive:  x' = max(x + gamma * (x - a(x)), 0)                         (log space)
    ratio:     x' = log1p(expm1(x) * ((expm1(x)+e)/(expm1(a)+e))^gamma)    (count space, zeros stay zero)
Only a fraction `frac` of the resampled cells is moved; the rest are left as they are.
Fold: carrier E9.5, previous stage E8.5, target E10.5 (never used to build the prediction). GPU."""
import itertools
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
from vec.growth import GrowthModel

genes = tuple(panel("T1__val"))
s85, s95 = load("rna", 8.5, genes), load("rna", 9.5, genes)
hb = hb_mask(genes)
d = np.where(hb, 0, direction(genes, late=(14.5, 17.5), strains=("cd1",))[0])
L = np.where(hb, 0, lfc(genes, late=(14.5, 17.5), strains=("cd1",))[0])
Xc, Xp = gpu.t(s95.X), gpu.t(s85.X)
zb, zw, _ = tilt.split_by_type(gpu.score_proj(Xc, d), s95.celltype)
w, ess = tilt.weights([zb, zw], [2.0, 0.9])
idx = np.random.default_rng(0).choice(s95.n, 5118, replace=True, p=w)
X0 = Xc[torch.as_tensor(idx, device=gpu.DEV)]

gm = GrowthModel([s85.X, s95.X])
Zc, Zp = gpu.t(gm.embed(s95.X[idx])), gpu.t(gm.embed(s85.X))
ANC = {}
for k in (5, 30):
    a = torch.empty_like(X0)
    for s in range(0, X0.shape[0], 256):
        nn = torch.cdist(Zc[s:s + 256], Zp).topk(k, largest=False).indices
        a[s:s + 256] = Xp[nn.reshape(-1)].reshape(nn.shape[0], k, -1).mean(1)
    ANC[k] = a
step = {k: float((X0 - a).abs().mean()) for k, a in ANC.items()}
print("mean |x - a(x)| per gene:", step, flush=True)


def move(mode, k, gamma, frac, seed=0):
    a = ANC[k]
    if mode == "additive":
        Xm = (X0 + gamma * (X0 - a)).clamp_min(0)
    else:
        C, A = torch.expm1(X0.double()), torch.expm1(a.double())
        Xm = torch.log1p(C * ((C + 0.05) / (A + 0.05)).pow(gamma)).float()
    if frac < 1:
        keep = torch.as_tensor(np.random.default_rng(seed).random(X0.shape[0]) >= frac, device=gpu.DEV)
        Xm = torch.where(keep[:, None], X0, Xm)
    return Xm


rows = []
base = gpu.lfc_shift(X0, L, 0.3)
for board in ("T1:fold_ref8.5", "T1:val"):
    r = evaluate(board, None, pred=(base, None))
    print(f"{board:16s} {r['headline']:6.2f} current recipe", {k: round(v, 2) for k, v in r["skill"].items()},
          flush=True)
for mode, k, gamma, frac in itertools.product(["additive", "ratio"], [5, 30], [0.25, 0.5, 1.0], [0.3, 1.0]):
    t0 = time.time()
    X = gpu.lfc_shift(move(mode, k, gamma, frac), L, 0.3)
    for board in ("T1:fold_ref8.5", "T1:val"):
        r = evaluate(board, None, pred=(X, None))
        note = f"{mode} k={k} gamma={gamma} frac={frac}"
        rows.append({"board": board, "note": note, **r})
        print(f"{board:16s} {r['headline']:6.2f} +- {r['sd']:.2f} {note:36s}",
              " ".join(f"{kk[:6]}={v:.2f}" for kk, v in r["skill"].items()), f"({time.time() - t0:.1f}s)",
              flush=True)
json.dump(rows, open(OUT / "t1disp.json", "w"), indent=1)
