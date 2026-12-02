"""Numerical check of the GPU metric path against the official CPU path, on real predictions, with timings.
The GPU path may be used for selection only if every metric agrees to rounding."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import gpu, score, tilt
from vec.boards import VAL
from vec.data import load, panel
from vec.evaluate import evaluate, truth_ref
from vec.expr import lfc_shift
from vec.external import direction, lfc
from vec.methods import rms_radius

print("device", gpu.DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
worst = 0.0
for board, setting in [("T1:val", "rna"), ("T2:heart:val_extrap", "heart"), ("T3:gata4", "heart")]:
    b = VAL[board]
    genes = tuple(panel(b.panel))
    car = load(*b.ref, genes)
    d, _ = direction(genes, late=(14.5, 17.5), strains=("cd1",))
    L, _ = lfc(genes, late=(14.5, 17.5), strains=("cd1",))
    z = tilt.score_ext(car.X, d)
    zg = gpu.score_proj(gpu.t(car.X), d)
    print(f"\n== {board}: tilt score max|cpu-gpu| = {np.abs(z - zg).max():.2e}", flush=True)
    w, _ = tilt.weights([z], [0.5])
    n = 5118 if b.task == "T1" else min(8393, b.max_cells)
    idx = np.random.default_rng(0).choice(car.n, n, replace=True, p=w)
    X = lfc_shift(car.X[idx], L, 0.4)
    Xg = gpu.lfc_shift(gpu.t(car.X)[torch.as_tensor(idx, device=gpu.DEV)], L, 0.4)
    print(f"   lfc_shift max|cpu-gpu| = {float(np.abs(X - Xg.cpu().numpy()).max()):.2e}", flush=True)
    C = None
    if b.needs_coords:
        C = car.C[idx] + np.random.default_rng(1).normal(scale=2.0, size=(n, 3)).astype(np.float32)
        C = (C - C.mean(0)) * (1.2 * rms_radius(car.C) / rms_radius(C))
    T, R = truth_ref(board, 0)
    t0 = time.time(); cpu = score.metrics(b.task, X, T.X, R.X, C, T.C, seed=0); t_cpu = time.time() - t0
    t0 = time.time(); g1 = gpu.metrics(b.task, Xg, T.X, R.X, C, T.C, seed=0); t_g1 = time.time() - t0
    t0 = time.time(); g2 = gpu.metrics(b.task, Xg, T.X, R.X, C, T.C, seed=0); t_g2 = time.time() - t0
    for k in cpu:
        rel = abs(cpu[k] - g2[k]) / (abs(cpu[k]) + 1e-12)
        worst = max(worst, rel)
        print(f"   {k:18s} cpu {cpu[k]: .8f}  gpu {g2[k]: .8f}  rel diff {rel:.1e}")
    print(f"   time: cpu {t_cpu:.1f}s, gpu first {t_g1:.1f}s, gpu cached {t_g2:.2f}s", flush=True)
    t0 = time.time(); r_cpu = evaluate(board, None, pred=(X, C)); t_cpu = time.time() - t0
    t0 = time.time(); r_gpu = evaluate(board, None, pred=(Xg, C)); t_gpu = time.time() - t0
    print(f"   headline (3 seeds): cpu {r_cpu['headline']:.4f} ({t_cpu:.1f}s)  gpu {r_gpu['headline']:.4f} "
          f"({t_gpu:.1f}s)", flush=True)
print(f"\nWORST relative difference over all metrics: {worst:.1e}")
