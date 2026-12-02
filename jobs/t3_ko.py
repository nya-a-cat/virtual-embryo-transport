"""T3 knockout anatomy, WT population models and leave-one-genotype-out transfer (2026-11-13).

1. anatomy: label-transfer WT cell types to KO cells (classifier of the matching WT stage), split the pseudobulk
   response into composition and within-type parts (Shapley), score each part alone on DES / DCS / severity;
   compare the two Gata4 embryos.
2. popmodel: WT-based population models of each KO sample (MMD / variogram skills; oracle composition is a
   diagnostic only).
3. logo: WT-carrier transfer from another genotype, full headline, directions G->M, M->G(r2), M->G(r1), r1->r2.
Writes out/t3_ko.json. Released data only.
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import ko, score
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate, measured, truth_ref
from vec.expr import pb
from vec.methods import qf

T0 = time.time()
genes = tuple(panel("T3__gata4"))
gi = {g: i for i, g in enumerate(genes)}
H = "heart"
W = {t: load(H, t, genes) for t in (8.5, 8.75, 9.5, 10.5)}
G = load("gata4", 8.75, genes)
g1 = G.take(np.where(G.group == "M164-KO1")[0])
g2 = G.take(np.where(G.group == "M164-KO2")[0])
M = load("mab21l2", 9.5, genes)
OUTJ = {"meta": {}}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------- labelling
clf875, cv875, acc875 = ko.stage_labeller(W[8.75].X, W[8.75].celltype)
clf95, cv95, acc95 = ko.stage_labeller(W[9.5].X, W[9.5].celltype)
voc875, voc95 = list(np.unique(W[8.75].celltype)), list(np.unique(W[9.5].celltype))
log(f"classifier CV accuracy: WT E8.75 {acc875:.3f} ({len(voc875)} types), WT E9.5 {acc95:.3f} ({len(voc95)} types)"
    f"  [{time.time() - T0:.0f}s]")
L = {"g": clf875.predict(G.X), "m95": clf95.predict(M.X), "m875": clf875.predict(M.X),
     "w95_875": clf875.predict(W[9.5].X), "g95": clf95.predict(G.X), "w875_95": clf95.predict(W[8.75].X)}
L["g1"] = L["g"][G.group == "M164-KO1"]
L["g2"] = L["g"][G.group == "M164-KO2"]
OUTJ["meta"].update(acc875=acc875, acc95=acc95)
for name, S, lab in (("Gata4", G, L["g"]), ("Mab21l2", M, L["m95"])):
    log(f"{name}: native label -> transferred label (majority, fraction)")
    for k in np.unique(S.celltype):
        m = S.celltype == k
        u, c = np.unique(lab[m], return_counts=True)
        log(f"   {k:45s} n={m.sum():6d} -> {u[c.argmax()]} ({c.max() / m.sum():.2f})")
log(f"[{time.time() - T0:.0f}s]")

# ------------------------------------------------------------------------------------------- scoring helpers
SEEDS = (0, 1, 2)


def anchors(board, s):
    return score.published_anchors(board) if board in score.board_keys() else measured(board, s)


def ev_de(board, delta):
    """DES / DCS / severity skills of a pseudobulk-level prediction pb(ref copy) + delta."""
    sk, raw = [], []
    for s in SEEDS:
        T, R = truth_ref(board, s)
        P = (pb(R.X) + delta)[None, :].astype(np.float32)
        r = score.metrics("T3", P, T.X, R.X, which=["de_score", "de_direction", "severity_slope"])
        a = anchors(board, s)
        sk.append({m: score.skill(m, r[m], a[m]["floor"], a[m]["ceiling"]) for m in r})
        raw.append(r)
    return ({m: float(np.mean([x[m] for x in sk])) for m in sk[0]},
            {m: float(np.mean([x[m] for x in raw])) for m in raw[0]})


def ev(board, X):
    r = evaluate(board, None, seeds=SEEDS, pred=(torch.as_tensor(np.asarray(X, np.float32), device="cuda"), None))
    return r


def fmt(r):
    s = r["skill"]
    return (f"{r['headline']:6.2f}±{r['sd']:.2f} DES {100 * s['de_score']:5.1f} DCS {100 * s['de_direction']:5.1f} "
            f"SEV {100 * s['severity_slope']:5.1f} MMD {100 * s['mmd_u']:5.1f} VAR {100 * s['variogram']:5.1f}")


# ------------------------------------------------------------------------------------------- 1. anatomy
log("\n=== 1. anatomy (Shapley split of pb(KO) - pb(WT same stage)) ===")
SAMPLES = {
    "Gata4 r1": (g1.X, L["g1"], W[8.75].X, cv875, voc875, "T3:gata4_r1"),
    "Gata4 r2": (g2.X, L["g2"], W[8.75].X, cv875, voc875, "T3:gata4"),
    "Gata4 pooled": (G.X, L["g"], W[8.75].X, cv875, voc875, None),
    "Mab21l2": (M.X, L["m95"], W[9.5].X, cv95, voc95, "T3:mab21l2"),
    "Mab21l2 (E8.75 vocab)": (M.X, L["m875"], W[9.5].X, L["w95_875"], voc875, None),
}
DEC, anat = {}, []
for name, (Xk, lk, Xw, lw, voc, board) in SAMPLES.items():
    D, C, Wt, pK, pW = ko.decompose(Xk, lk, Xw, lw, voc)
    DEC[name] = (D, C, Wt, pK, pW)
    dd = float(D @ D)
    de = np.abs(D) >= 0.25
    row = {"sample": name, "comp_share": float(C @ C) / dd, "within_share": float(Wt @ Wt) / dd,
           "cross_share": 2 * float(C @ Wt) / dd, "n_lfc25": int(de.sum()),
           "comp_share_de": float(C[de] @ C[de]) / max(float(D[de] @ D[de]), 1e-12),
           "within_share_de": float(Wt[de] @ Wt[de]) / max(float(D[de] @ D[de]), 1e-12), "tv_comp": ko.tv(pK, pW),
           "corr_comp_D": float(np.corrcoef(C, D)[0, 1]), "corr_within_D": float(np.corrcoef(Wt, D)[0, 1])}
    lr = np.log((pK + 1e-3) / (pW + 1e-3))
    order = np.argsort(lr)
    row["top_up"] = [(voc[i], round(float(pW[i]), 3), round(float(pK[i]), 3)) for i in order[::-1][:5]]
    row["top_down"] = [(voc[i], round(float(pW[i]), 3), round(float(pK[i]), 3)) for i in order[:5]]
    if board:
        for part, vec_ in (("full", D), ("comp", C), ("within", Wt)):
            sk, raw = ev_de(board, vec_)
            row[f"de_{part}"] = sk
            row[f"raw_{part}"] = raw
    anat.append(row)
    log(f"{name:24s} comp {row['comp_share']:.2f} within {row['within_share']:.2f} cross {row['cross_share']:+.2f} | "
        f"on |lfc|>=0.25 ({row['n_lfc25']} genes): comp {row['comp_share_de']:.2f} within {row['within_share_de']:.2f}"
        f" | TV(composition) {row['tv_comp']:.3f}")
    log(f"    up: {row['top_up']}\n    down: {row['top_down']}")
    if board:
        for part in ("full", "comp", "within"):
            s = row[f"de_{part}"]
            log(f"    {part:6s} alone on {board:12s} DES {100 * s['de_score']:5.1f} DCS {100 * s['de_direction']:5.1f} "
                f"SEV {100 * s['severity_slope']:5.1f}  raw {row[f'raw_{part}']}")
# replicate cross-transfer at pseudobulk level
for a, b, board in (("Gata4 r1", "Gata4 r2", "T3:gata4"), ("Gata4 r2", "Gata4 r1", "T3:gata4_r1")):
    for i, part in enumerate(("full", "comp", "within")):
        sk, raw = ev_de(board, DEC[a][i])
        anat.append({"sample": f"{a} {part} -> {b}", "de": sk, "raw": raw})
        log(f"    {a} {part:6s} -> {board:12s} DES {100 * sk['de_score']:5.1f} DCS {100 * sk['de_direction']:5.1f} "
            f"SEV {100 * sk['severity_slope']:5.1f}")
r1, r2 = DEC["Gata4 r1"], DEC["Gata4 r2"]
emb = {"tv_r1_r2": ko.tv(r1[3], r2[3]), "corr_D": float(np.corrcoef(r1[0], r2[0])[0, 1]),
       "corr_comp": float(np.corrcoef(r1[1], r2[1])[0, 1]), "corr_within": float(np.corrcoef(r1[2], r2[2])[0, 1]),
       "n_de_r1": int((np.abs(r1[0]) >= .25).sum()), "n_de_r2": int((np.abs(r2[0]) >= .25).sum()),
       "n_de_both_same_sign": int(((np.abs(r1[0]) >= .25) & (np.abs(r2[0]) >= .25) & (np.sign(r1[0]) == np.sign(r2[0]))).sum()),
       "norm_D_r1": float(np.linalg.norm(r1[0])), "norm_D_r2": float(np.linalg.norm(r2[0])),
       "corr_logratio_comp": float(np.corrcoef(np.log((r1[3] + 1e-3) / (r1[4] + 1e-3)),
                                               np.log((r2[3] + 1e-3) / (r2[4] + 1e-3)))[0, 1])}
gp, mm = DEC["Gata4 pooled"], DEC["Mab21l2 (E8.75 vocab)"]
cross = {"corr_D": float(np.corrcoef(gp[0], mm[0])[0, 1]), "corr_comp": float(np.corrcoef(gp[1], mm[1])[0, 1]),
         "corr_within": float(np.corrcoef(gp[2], mm[2])[0, 1]),
         "corr_logratio_comp": float(np.corrcoef(np.log((gp[3] + 1e-3) / (gp[4] + 1e-3)),
                                                 np.log((mm[3] + 1e-3) / (mm[4] + 1e-3)))[0, 1])}
log(f"Gata4 embryos: {emb}")
log(f"Gata4 vs Mab21l2 (E8.75 vocabulary): {cross}  [{time.time() - T0:.0f}s]")
OUTJ.update(anatomy=anat, embryos=emb, cross_genotype=cross)


# ------------------------------------------------------------------------------------------- transfer contexts
def ctx(tgt, tgt_lab, voc, src=None):
    return ko.Transfer(genes, tgt, tgt_lab, voc, **(src or {}))


A875 = pb(W[9.5].X) - pb(W[8.75].X)
A95 = pb(W[10.5].X) - pb(W[9.5].X)
coef_g = ko.stage_coef(pb(G.X) - pb(W[8.75].X), A875)
coef_g1 = ko.stage_coef(pb(g1.X) - pb(W[8.75].X), A875)
coef_m = ko.stage_coef(pb(M.X) - pb(W[9.5].X), A95)
log(f"stage coefficients on own forward WT axis: Gata4 {coef_g:+.3f} (r1 {coef_g1:+.3f}), Mab21l2 {coef_m:+.3f}")
OUTJ["meta"].update(coef_g=coef_g, coef_g1=coef_g1, coef_m=coef_m)

SRC_G = dict(src_ko=(G.X, L["g95"]), src_wt=(W[8.75].X, L["w875_95"]), src_gene=gi["Gata4"], src_coef=coef_g,
             src_ko_stage=(qf("gata4", 8.75, genes), qf(H, 8.75, genes)))
SRC_M = dict(src_ko=(M.X, L["m875"]), src_wt=(W[9.5].X, L["w95_875"]), src_gene=gi["Mab21l2"], src_coef=coef_m,
             src_ko_stage=(qf("mab21l2", 9.5, genes), qf(H, 9.5, genes)))
SRC_R1 = dict(src_ko=(g1.X, L["g1"]), src_wt=(W[8.75].X, cv875), src_gene=None, src_coef=coef_g1,
              src_ko_stage=(qf("gata4_r1", 8.75, genes), qf(H, 8.75, genes)))

# ------------------------------------------------------------------------------------------- 2. population models
log("\n=== 2. WT-based population models of each KO sample ===")
pop = []


def oracle_ratio(lk, lw, voc):
    r = ko.props(lk, voc, 0.5) / ko.props(lw, voc, 0.5)
    return dict(zip(voc, r.tolist()))


TARGETS = {"T3:gata4": (("heart", 8.75), cv875, voc875, L["g2"], g2.X, (8.5, 9.5), g1.X, "r1 cells"),
           "T3:gata4_r1": (("heart", 8.75), cv875, voc875, L["g1"], g1.X, (8.5, 9.5), g2.X, "r2 cells"),
           "T3:mab21l2": (("heart", 9.5), cv95, voc95, L["m95"], M.X, (8.75, 10.5), None, None)}
rng = np.random.default_rng(0)
for board, (tgt, lab, voc, lk, Xk, (tp, tn), Xrep, repname) in TARGETS.items():
    Tc = ctx(tgt, lab, voc, dict(src_ko=(Xk, lk), src_wt=(W[tgt[1]].X, lab)))   # oracle: source = the target itself
    orc = oracle_ratio(lk, lab, voc)
    rows = [("WT same stage", Tc.build()[0]),
            (f"WT E{tp} cells", W[tp].X[rng.choice(W[tp].n, 5000, replace=False)]),
            (f"WT E{tn} cells", W[tn].X[rng.choice(W[tn].n, 5000, replace=False)]),
            (f"cells 50/50 same + E{tn}", np.vstack([Tc.build(n=2500)[0], W[tn].X[rng.choice(W[tn].n, 2500, False)]])),
            (f"cells 75/25 same + E{tn}", np.vstack([Tc.build(n=3750)[0], W[tn].X[rng.choice(W[tn].n, 1250, False)]])),
            (f"cells 75/25 same + E{tp}", np.vstack([Tc.build(n=3750)[0], W[tp].X[rng.choice(W[tp].n, 1250, False)]])),
            ("quantile f=-0.3", Tc.build(f=-0.3)[0]), ("quantile f=+0.3", Tc.build(f=0.3)[0]),
            ("quantile f=+0.6", Tc.build(f=0.6)[0]),
            ("ORACLE composition (reweight)", Tc.build(comp_ratio=orc)[0]),
            ("ORACLE composition + ORACLE within-type shift", Tc.build(comp_ratio=orc, within=Tc.deltas("zero", 1.0))[0]),
            ("ORACLE within-type shift only", Tc.build(within=Tc.deltas("zero", 1.0))[0])]
    if Xrep is not None:
        rows.append((f"Gata4 {repname} (other embryo)", Xrep[rng.choice(len(Xrep), 5000, replace=False)]))
    for name, X in rows:
        r = ev(board, X)
        pop.append({"board": board, "model": name, **r})
        log(f"{board:12s} {name:48s} {fmt(r)}")
log(f"[{time.time() - T0:.0f}s]")
OUTJ["popmodel"] = pop

# ------------------------------------------------------------------------------------------- 3. LOGO transfer
log("\n=== 3. leave-one-genotype-out transfer (WT carrier) ===")
DIRS = {"G->M": (ctx(("heart", 9.5), cv95, voc95, SRC_G), "T3:mab21l2"),
        "M->G2": (ctx(("heart", 8.75), cv875, voc875, SRC_M), "T3:gata4"),
        "r1->r2": (ctx(("heart", 8.75), cv875, voc875, SRC_R1), "T3:gata4")}
DIRS["M->G1"] = (DIRS["M->G2"][0], "T3:gata4_r1")


def candidates(T):
    a = float(np.clip(T.src_coef, -1, 1))
    c = [("wt_identity", lambda: T.build())]
    for f in (-0.6, -0.3, 0.2, 0.4, 0.6, 0.8):
        c.append((f"stage f={f:+.1f}", lambda f=f: T.build(f=f)))
    c.append(("stage f=learned", lambda: T.build(f=a)))
    for g in (0.5, 1.0):
        c.append((f"comp g={g}", lambda g=g: T.build(gamma=g)))
    c += [("within zero x0.5", lambda: T.build(within=T.deltas("zero", 0.5))),
          ("within zero x1.0", lambda: T.build(within=T.deltas("zero", 1.0))),
          ("within ->glob n0=200", lambda: T.build(within=T.deltas("glob", 1.0, 200))),
          ("within ->glob n0=2000", lambda: T.build(within=T.deltas("glob", 1.0, 2000))),
          ("pb shift x0.5", lambda: T.build(glob_gain=0.5)),
          ("pb shift x1.0", lambda: T.build(glob_gain=1.0)),
          ("comp1 + within x0.5", lambda: T.build(gamma=1.0, within=T.deltas("zero", 0.5))),
          ("comp1 + within->glob200", lambda: T.build(gamma=1.0, within=T.deltas("glob", 1.0, 200))),
          ("comp0.5 + within x0.5", lambda: T.build(gamma=0.5, within=T.deltas("zero", 0.5)))]
    for f in (0.4, 0.8):
        c.append((f"stage {f} + comp1", lambda f=f: T.build(f=f, gamma=1.0)))
        c.append((f"stage {f} + comp0.5", lambda f=f: T.build(f=f, gamma=0.5)))
        c.append((f"stage {f} + within x0.5", lambda f=f: T.build(f=f, within=T.deltas("zero", 0.5))))
    c += [("stage learned + comp1", lambda: T.build(f=a, gamma=1.0)),
          ("stage 0.8 + comp1 + within x0.5", lambda: T.build(f=0.8, gamma=1.0, within=T.deltas("zero", 0.5))),
          ("stage learned + comp1 + within x0.5", lambda: T.build(f=a, gamma=1.0, within=T.deltas("zero", 0.5))),
          ("other KO cells (stage-corrected)", lambda: T.other_ko_cells()[0])]
    return c


logo = []
for d, (T, board) in DIRS.items():
    log(f"--- {d} on {board} (learned stage coef {T.src_coef:+.3f}) ---")
    for name, make in candidates(T):
        X = make()
        X = X[0] if isinstance(X, tuple) else X
        r = ev(board, X)
        logo.append({"dir": d, "board": board, "cand": name, **r})
        log(f"{d:7s} {name:38s} {fmt(r)}")
    log(f"[{time.time() - T0:.0f}s]")
OUTJ["logo"] = logo

# summary: candidates above wt_identity in both cross-genotype directions
base = {(r["dir"]): r["headline"] for r in logo if r["cand"] == "wt_identity"}
log("\n=== summary: headline minus wt_identity ===")
for name in dict.fromkeys(r["cand"] for r in logo):
    h = {r["dir"]: r["headline"] - base[r["dir"]] for r in logo if r["cand"] == name}
    ok = h["G->M"] > 0 and h["M->G2"] > 0
    log(f"{name:38s} " + " ".join(f"{k} {v:+6.2f}" for k, v in h.items()) + ("   BOTH>0" if ok else ""))
OUT.mkdir(parents=True, exist_ok=True)
json.dump(OUTJ, open(OUT / "t3_ko.json", "w"), indent=1, default=str)
log(f"DONE {time.time() - T0:.0f}s")
