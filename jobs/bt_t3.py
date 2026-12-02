"""T3 backtest on the Gata4 board (truth = replicate 2). Families:
  dev   WT E8.75 cells, marginals moved toward WT E9.5 by f (the 'stage offset' hypothesis)
  rep1  Gata4 replicate-1 cells (diagnostic: how far another same-stage KO embryo gets)
  mab   Mab21l2 response transferred onto WT E8.75 (known to fail; kept as a control)
"""
import itertools
import json
import sys
import time

sys.path.insert(0, "/content/vec/repo")
from vec.data import OUT
from vec.evaluate import evaluate
from vec.methods import Spec

H = "heart"
specs = [Spec([], (H, 8.75), 2483, note="wt_identity (floor)")]
for f, n in itertools.product([0.1, 0.2, 0.3, 0.45, 0.6, 0.8], [2320, 5000]):
    specs.append(Spec([(H, 8.75, 1 - f), (H, 9.5, f)], (H, 8.75), n, note=f"dev f={f} n={n}"))
for f in [0.3, 0.6]:
    specs.append(Spec([(H, 8.75, 1 - f), (H, 9.5, f)], (H, 9.5), 2320, note=f"dev f={f} carrier=9.5"))
for n in [2320, 5000]:
    specs.append(Spec([], ("gata4_r1", 8.75), n, note=f"rep1 cells n={n}"))
for g in [0.5, 1.0]:
    specs.append(Spec([], (H, 8.75), 2320, delta=[("mab21l2", 9.5, 1), (H, 9.5, -1)], delta_gain=g,
                      note=f"mab transfer g={g}"))
rows = []
for sp in specs:
    t0 = time.time()
    r = evaluate("T3:gata4", sp)
    rows.append({"note": sp.note, **r, "spec": sp.as_dict()})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items())
    raw = " ".join(f"{k[:6]}={v:.3f}" for k, v in r["raw"].items())
    print(f"{r['headline']:6.2f}±{r['sd']:.2f}  {sp.note:26s} {sk} | {raw} ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / "bt_T3_gata4.json", "w"), indent=1)
