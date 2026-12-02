"""T3: decompose each knockout response into a developmental-delay part (projection on the wild-type stage
axis) and a residual, and test whether residuals are shared across genotypes (literature: knockout responses
are largely systematic). Cross-genotype transfer is scored in both directions with the official DE metrics."""
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import score
from vec.data import load, official_subsample, panel
from vec.expr import match_mean, pb

genes = tuple(panel("T3__gata4"))
w85, w875, w95, w105 = (load("heart", t, genes) for t in (8.5, 8.75, 9.5, 10.5))
g, m = load("gata4", 8.75, genes), load("mab21l2", 9.5, genes)
Dg = pb(g.X) - pb(w875.X)                 # Gata4 response (E8.75)
Dm = pb(m.X) - pb(w95.X)                  # Mab21l2 response (E9.5)
A875 = pb(w95.X) - pb(w875.X)             # WT axis at E8.75
A95 = pb(w105.X) - pb(w95.X)              # WT axis at E9.5


def split(D, A):
    a = float(D @ A / (A @ A))
    return a, D - a * A


ag, rg = split(Dg, A875)
am, rm = split(Dm, A95)
am2, rm2 = split(Dm, A875)
print(f"Gata4:   delay coefficient {ag:+.3f} (share of |D|^2 {1 - rg @ rg / (Dg @ Dg):.2f})")
print(f"Mab21l2: delay coefficient {am:+.3f} on E9.5 axis (share {1 - rm @ rm / (Dm @ Dm):.2f}); "
      f"{am2:+.3f} on E8.75 axis")
print(f"corr(residual Gata4, residual Mab21l2) = {np.corrcoef(rg, rm)[0, 1]:+.3f}  (E8.75 axis for both: "
      f"{np.corrcoef(rg, rm2)[0, 1]:+.3f}); corr(raw) = {np.corrcoef(Dg, Dm)[0, 1]:+.3f}")
for name, R in (("Gata4 residual", rg), ("Mab21l2 residual", rm)):
    top = np.argsort(R)
    print(f"{name} down: {[genes[i] for i in top[:10]]}")
    print(f"{name} up:   {[genes[i] for i in top[-10:][::-1]]}")


def de_eval(delta, truth, ref, n_t, n_r, label):
    rs = []
    for s in range(3):
        T, R = official_subsample(truth, n_t, 100 + s), official_subsample(ref, n_r, 200 + s)
        P = match_mean(R.X.copy(), np.maximum(pb(ref.X) + delta, 0))
        rs.append(score.metrics("T3", P, T.X, R.X, which=["de_score", "de_direction", "severity_slope"]))
    r = {k: np.mean([x[k] for x in rs]) for k in rs[0]}
    print(f"  {label:48s} " + " ".join(f"{k}={v:+.3f}" for k, v in r.items()), flush=True)


g2 = g.take(np.where(g.group == "M164-KO2")[0])
print("\ntarget Gata4 (rep 2) vs WT E8.75:")
for c in (0.3, 0.6, 1.0):
    de_eval(c * A875, g2, w875, 2320, 2483, f"delay only, {c} x WT axis")
for c in (0.5, 1.0):
    de_eval(0.6 * A875 + c * rm2, g2, w875, 2320, 2483, f"0.6 x WT axis + {c} x Mab21l2 residual")
    de_eval(c * rm2, g2, w875, 2320, 2483, f"{c} x Mab21l2 residual only")
print("\ntarget Mab21l2 vs WT E9.5:")
for c in (-0.6, -0.3, 0.3, 0.6):
    de_eval(c * A95, m, w95, 2320, 2483, f"delay only, {c} x WT axis")
for c in (0.5, 1.0):
    de_eval(c * rg, m, w95, 2320, 2483, f"{c} x Gata4 residual only")
    de_eval(c * Dg, m, w95, 2320, 2483, f"{c} x Gata4 raw response")
