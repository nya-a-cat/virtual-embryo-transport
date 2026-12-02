"""Embryo interpolation: expression-aware (fused) matching in the OT morph vs purely spatial matching.
Target E7.5 from E7.25 / E8.0, on the published-anchor board and the reference-two-back fold."""
import itertools
import json
import sys
import time

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.methods import Spec, rms_radius

E, ta, tb = "embryo", 7.25, 8.0
rows = []
for board in ("T2:embryo:val_interp", "T2:embryo:fold_ref6.75"):
    b = VAL[board]
    genes = tuple(panel(b.panel))
    ft = (b.target[1] - ta) / (tb - ta)
    r = rms_radius(load(E, ta, genes).C) ** (1 - ft) * rms_radius(load(E, tb, genes).C) ** ft
    for alpha, fg, ef in itertools.product([0.0, 0.25, 0.5, 0.75], [0.15, 0.3, 0.5], ["other", "carrier"]):
        t0 = time.time()
        sp = Spec([(E, ta, 1 - ft), (E, tb, ft)], (E, ta), 2000, radius=r, morph=(E, tb, fg, ef, alpha),
                  note=f"alpha={alpha} fg={fg} expr={ef}")
        res = evaluate(board, sp)
        rows.append({"board": board, "note": sp.note, **res})
        sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
        print(f"{board:24s} {res['headline']:6.2f} +- {res['sd']:.2f} {sp.note:32s} {sk} ({time.time() - t0:.0f}s)",
              flush=True)
json.dump(rows, open(OUT / "emb_fused.json", "w"), indent=1)
