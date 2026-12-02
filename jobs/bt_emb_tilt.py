"""Embryo interpolation: OT morph + quantile midpoint + own-direction tilt toward the later bracket.
usage: bt_emb_tilt.py <board>   (boards whose target lies between E7.25 and E8.0)"""
import itertools
import json
import sys
import time

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.methods import Spec, rms_radius

board = sys.argv[1]
b = VAL[board]
genes = tuple(panel(b.panel))
E = "embryo"
ta, tb = 7.25, 8.0
ft = (b.target[1] - ta) / (tb - ta)
r = rms_radius(load(E, ta, genes).C) ** (1 - ft) * rms_radius(load(E, tb, genes).C) ** ft
rows = []
for beta, fg, ef in itertools.product([0.0, 0.25, 0.5, 1.0], [0.15, 0.3], ["other", "carrier"]):
    t0 = time.time()
    sp = Spec([(E, ta, 1 - ft), (E, tb, ft)], (E, ta), 2000, radius=r, morph=(E, tb, fg, ef),
              tilt=((E, tb, beta) if beta else ()), note=f"beta={beta} fg={fg} expr={ef}")
    res = evaluate(board, sp)
    rows.append({"note": sp.note, **res})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f} +- {res['sd']:.2f} {sp.note:32s} {sk} ({time.time() - t0:.0f}s)", flush=True)
json.dump(rows, open(OUT / f"embtilt_{board.replace(':', '_')}.json", "w"), indent=1)
print("BEST", max(rows, key=lambda r: r["headline"])["note"])
