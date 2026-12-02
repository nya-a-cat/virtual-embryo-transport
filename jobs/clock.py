"""Developmental clock on the external axis (no scorer involved): regress own count-space LFCs of each step
on the external LFC (E9.5 -> E14.5-15.5) over well-expressed genes. The slope is progress per step in
external-axis units."""
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.data import load, panel
from vec.external import lfc

genes = tuple(panel("T1__val"))
L, have = lfc(genes, late=(14.5, 15.5), strains=("cd1",), late_strains=("cd1", "c57bl6"))
M = {t: np.expm1(load("rna", t, genes).X.astype(np.float64)).mean(0) for t in (8.5, 9.5, 10.5)}
expressed = have & (np.minimum.reduce([M[t] for t in M]) > 0.05) & np.isfinite(L)
print("genes used", int(expressed.sum()))
for a, b in [(8.5, 9.5), (9.5, 10.5), (8.5, 10.5)]:
    own = np.log((M[b] + 0.05) / (M[a] + 0.05))
    x, y = L[expressed], own[expressed]
    slope = float((x @ y) / (x @ x))
    r = float(np.corrcoef(x, y)[0, 1])
    print(f"step E{a}->E{b}: slope on external axis {slope:.3f}  pearson {r:.3f}")
