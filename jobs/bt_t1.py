"""T1 backtest on the validation board (predict E10.5 from E8.5 / E9.5)."""
import itertools
import json
import sys
import time

sys.path.insert(0, "/content/vec/repo")
from vec.data import OUT
from vec.evaluate import evaluate
from vec.methods import Spec

board = "T1:val"
specs = [Spec([], ("rna", 9.5), 1706, note="copy_last (floor)")]
for d, n in itertools.product([0.0, 0.25, 0.5, 0.75, 1.0, 1.5], [1249, 3000, 5000]):
    specs.append(Spec([("rna", 8.5), ("rna", 9.5)] and [("rna", 8.5, -d), ("rna", 9.5, 1 + d)],
                      ("rna", 9.5), n, note=f"extrap d={d} n={n}"))
rows = []
for sp in specs:
    t0 = time.time()
    r = evaluate(board, sp)
    rows.append({"note": sp.note, **r, "spec": sp.as_dict()})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items())
    raw = " ".join(f"{k[:6]}={v:.4f}" for k, v in r["raw"].items())
    print(f"{r['headline']:6.2f}±{r['sd']:.2f}  {sp.note:28s} {sk} | {raw} ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / "bt_T1_val.json", "w"), indent=1)
