"""Parity test for generic pathway/TF target priors on top of t3_dev03 (released + P2 data only).

Constructs textbook Gata4 direct-target gene lists (WITHOUT inspecting challenge Gata4 KO DE results),
applies them on top of the t3_dev03 base (WT same-stage cells rank-mapped f=0.3 toward next WT stage),
and evaluates across 3 build seeds x 5 scoring seeds on T3:gata4, T3:gata4_r1, and T3:mab21l2 (control).

Also tests a diagnostic variant including Gata4 itself (remember Ctnnb1 is absent from the 500-gene panel,
so ONLY the Gata4-excluded lists are apples-to-apples with T3:bcatenin), plus a mismatched pathway list
as specificity control.

Writes out/t3_prior_parity.json.
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import ko
from vec.data import OUT, load, panel
from vec.evaluate import evaluate, truth_ref
from vec.expr import pb

T0 = time.time()
genes = tuple(panel("T3__gata4"))
gi = {g: i for i, g in enumerate(genes)}

# Strictly pre-specified from textbook / developmental cardiology literature, intersected with the 500-gene
# panel (zero peeking at challenge DE statistics).
# 1) Core Gata4-activated cardiac & endodermal direct targets (excluding Gata4 itself for parity with Ctnnb1).
GATA4_STRICT = ["Nppa", "Nppb", "Mef2c", "Hand2", "Tbx5", "Myh7", "Myl7", "Afp"]
# 2) Broader canonical Gata4-activated cardiac / endoderm targets (excluding Gata4).
GATA4_BROAD = GATA4_STRICT + ["Myl4", "Gja1", "Gja5", "Acta2", "Ttn", "Foxa2", "Sox17", "Hhex"]
# 3) Diagnostic only: includes the knocked-out gene itself (Ctnnb1 is NOT in T3__bcatenin.genes.txt).
GATA4_STRICT_PLUS_KO = GATA4_STRICT + ["Gata4"]
# 4) Mismatched specificity control (canonical Wnt targets tested on Gata4 and Mab21l2).
WNT_MISMATCH_CTRL = ["Dkk1", "Wif1", "Bambi", "Tbx6", "Dll1", "Nkx1-2", "Isl1", "Fgf8", "Fgf10", "Msx2", "Pitx2"]

for lst in (GATA4_STRICT, GATA4_BROAD, GATA4_STRICT_PLUS_KO, WNT_MISMATCH_CTRL):
    missing = [g for g in lst if g not in gi]
    assert not missing, f"missing genes in panel: {missing}"

SEEDS = (0, 1, 2, 3, 4)
BUILDS = (0, 1, 2)
CTX = {
    "T3:gata4": ko.Transfer(genes, ("heart", 8.75), load("heart", 8.75, genes).celltype, []),
    "T3:mab21l2": ko.Transfer(genes, ("heart", 9.5), load("heart", 9.5, genes).celltype, []),
}
CTX["T3:gata4_r1"] = CTX["T3:gata4"]


def apply_prior(X, gene_list, mode, strength):
    """Apply a downward expression prior to `gene_list` on a copy of `X` without touching other genes."""
    idx = np.array([gi[g] for g in gene_list], dtype=int)
    Y = X.copy()
    if mode == "none" or strength == 0:
        return Y
    if mode == "count_lfc":
        # Multiply counts on target genes by exp(-strength), preserving zeros and leaving other genes untouched.
        C = np.expm1(Y[:, idx].astype(np.float64)) * np.exp(-strength)
        Y[:, idx] = np.log1p(C).astype(np.float32)
        return Y
    if mode == "mean_add":
        # Shift target genes' column means down by `strength` (floored at 0) via multiplicative rescale on nonzero cells.
        m = Y[:, idx].mean(0)
        tgt = np.maximum(m - strength, 0.0)
        s = np.where(m > 1e-8, tgt / np.maximum(m, 1e-8), 1.0).astype(np.float32)
        Y[:, idx] *= s[None, :]
        return Y
    if mode == "log_scale":
        Y[:, idx] *= np.float32(strength)
        return Y
    raise ValueError(mode)


CONFIGS = [
    ("wt_identity", dict(f=0.0, p=0.0, gl=[], mode="none", strength=0.0)),
    ("t3_dev03 (f=+0.3)", dict(f=0.3, p=0.0, gl=[], mode="none", strength=0.0)),
    ("mix p=0.15 + f=0.15", dict(f=0.15, p=0.15, gl=[], mode="none", strength=0.0)),
]
for name, gl in [
    ("strict8", GATA4_STRICT),
    ("broad16", GATA4_BROAD),
    ("strict+KO", GATA4_STRICT_PLUS_KO),
    ("wnt_ctrl11", WNT_MISMATCH_CTRL),
]:
    for mode, strength in [
        ("count_lfc", 0.35),
        ("count_lfc", 0.70),
        ("count_lfc", 1.20),
        ("mean_add", 0.15),
        ("mean_add", 0.35),
        ("log_scale", 0.70),
    ]:
        if name in ("strict+KO", "wnt_ctrl11") and not (
            (mode == "count_lfc" and strength in (0.70, 1.20)) or (mode == "mean_add" and strength == 0.35)
        ):
            continue
        CONFIGS.append((f"{name} {mode}={strength}", dict(f=0.3, p=0.0, gl=gl, mode=mode, strength=strength)))

rows = []
for name, kw in CONFIGS:
    res = {}
    for board, T in CTX.items():
        hs, sks, floors = [], [], 0
        for b in BUILDS:
            X = T.build_mix(kw["p"], kw["f"], seed=b)[0] if kw["p"] else T.build(f=kw["f"], seed=b)[0]
            X = apply_prior(X, kw["gl"], kw["mode"], kw["strength"])
            Xt = torch.as_tensor(X, device="cuda")
            for s in SEEDS:
                r = evaluate(board, None, seeds=(s,), pred=(Xt, None))
                hs.append(r["headline"])
                sks.append(r["skill"])
                floors += int(r["skill"]["severity_slope"] <= 0.5 + 1e-9)
        sk = {m: float(np.mean([x[m] for x in sks])) for m in sks[0]}
        res[board] = {
            "headline": float(np.mean(hs)),
            "sd": float(np.std(hs)),
            "skill": sk,
            "sev_floor_frac": floors / len(hs),
        }
    rows.append({"cand": name, **{k: v for k, v in kw.items() if k != "gl"}, "n_genes": len(kw["gl"]), "res": res})
    line = " | ".join(
        f"{b.split(':')[1]:8s} {v['headline']:6.2f}±{v['sd']:4.2f} "
        f"DES {100 * v['skill']['de_score']:4.1f} DCS {100 * v['skill']['de_direction']:4.1f} "
        f"SEV {100 * v['skill']['severity_slope']:4.1f}(fl {v['sev_floor_frac']:.2f}) "
        f"MMD {100 * v['skill']['mmd_u']:4.1f} VAR {100 * v['skill']['variogram']:4.1f}"
        for b, v in res.items()
    )
    print(f"{name:26s} {line}  [{time.time() - T0:.0f}s]", flush=True)

base = next(r["res"] for r in rows if r["cand"] == "t3_dev03 (f=+0.3)")
print("\ndelta vs t3_dev03 (gata4 / gata4_r1 / mab21l2):", flush=True)
for r in rows:
    d = {b: r["res"][b]["headline"] - base[b]["headline"] for b in base}
    print(
        f"{r['cand']:26s}  gata4 {d['T3:gata4']:+6.2f}  gata4_r1 {d['T3:gata4_r1']:+6.2f}  "
        f"mab21l2 {d['T3:mab21l2']:+6.2f}",
        flush=True,
    )

# Post-hoc biological diagnostic (AFTER all runs above) to understand hit rate of pre-specified lists
print("\npost-hoc diagnostic: observed logFC (KO - WT) on pre-specified lists (for explanation only):", flush=True)
for board in ("T3:gata4", "T3:gata4_r1", "T3:mab21l2"):
    T, R = truth_ref(board, 0)
    dt = pb(T.X) - pb(R.X)
    wt_m = pb(R.X)
    for lname, gl in [("GATA4_STRICT", GATA4_STRICT), ("GATA4_BROAD", GATA4_BROAD), ("WNT_CTRL", WNT_MISMATCH_CTRL)]:
        vals = [(g, round(float(dt[gi[g]]), 3), round(float(wt_m[gi[g]]), 3)) for g in gl]
        n_neg25 = sum(1 for _, v, _ in vals if v <= -0.25)
        n_pos25 = sum(1 for _, v, _ in vals if v >= 0.25)
        n_neg = sum(1 for _, v, _ in vals if v < 0)
        print(f"  {board:12s} {lname:14s} neg={n_neg}/{len(gl)} (<= -0.25: {n_neg25}, >= +0.25: {n_pos25})  {vals}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / "t3_prior_parity.json", "w"), indent=1)
print(f"DONE {time.time() - T0:.0f}s", flush=True)
