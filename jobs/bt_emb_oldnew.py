"""Embryo: legacy P3 method (73.49 on the test board) vs the new candidate recipe, and the value of a closer
bracket.

legacy: carrier = left-bracket cells (5000), per-cell-type hurdle+quantile anchoring between the brackets at
        the time fraction, coordinates = carrier shape scaled to the log-interpolated radius.
new:    carrier = left-bracket cells (2000), global quantile interpolation at the time fraction, OT morph 0.3
        toward the right bracket with expression from the matched right cells, log-interpolated radius.

A. method comparison, target E7.5 from E7.25/E8.0 (published-anchor board and reference-two-back fold)
B. bracket closeness, target E7.25 (ref E6.75): far brackets E6.75/E8.0 vs close brackets E6.75/E7.5
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.legacy import legacy                                     # shared implementation (same code as before)
from vec.methods import Spec, rms_radius

E = "embryo"


def new(genes, tl, tr, t):
    f = (t - tl) / (tr - tl)
    r = rms_radius(load(E, tl, genes).C) ** (1 - f) * rms_radius(load(E, tr, genes).C) ** f
    return Spec([(E, tl, 1 - f), (E, tr, f)], (E, tl), 2000, radius=r, morph=(E, tr, 0.30, "other"))


rows = []


def report(tag, board, res):
    rows.append({"tag": tag, "board": board, **res})
    print(f"{board:24s} {res['headline']:6.2f} +- {res['sd']:.2f} {tag:34s}",
          " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items()), flush=True)


for board in ("T2:embryo:val_interp", "T2:embryo:fold_ref6.75"):
    genes = tuple(panel(VAL[board].panel))
    report("A legacy (E7.25/E8.0)", board, evaluate(board, None, pred=legacy(genes, 7.25, 8.0, 7.5)))
    report("A new (E7.25/E8.0)", board, evaluate(board, new(genes, 7.25, 8.0, 7.5)))
board = "T2:embryo:fold_7.25"
genes = tuple(panel(VAL[board].panel))
report("B legacy far (E6.75/E8.0)", board, evaluate(board, None, pred=legacy(genes, 6.75, 8.0, 7.25)))
report("B legacy close (E6.75/E7.5)", board, evaluate(board, None, pred=legacy(genes, 6.75, 7.5, 7.25)))
report("B new far (E6.75/E8.0)", board, evaluate(board, new(genes, 6.75, 8.0, 7.25)))
report("B new close (E6.75/E7.5)", board, evaluate(board, new(genes, 6.75, 7.5, 7.25)))
json.dump(rows, open(OUT / "emb_oldnew.json", "w"), indent=1)
