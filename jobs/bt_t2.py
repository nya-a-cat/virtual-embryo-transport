"""Backtest grid on the T2 validation boards. usage: bt_t2.py <board> [quick]"""
import itertools
import json
import sys
import time

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.methods import Spec, rms_radius, size_at

board = sys.argv[1]
b = VAL[board]
genes = tuple(panel(b.panel))
S = b.setting
times = [t for _, t in b.train]
radius = {t: rms_radius(load(S, t, genes).C) for t in times}
t_star = b.target[1]
print("radii", {t: round(r, 1) for t, r in radius.items()}, "target t", t_star, flush=True)
truth_r = rms_radius(load(*b.target, genes).C)
print("TRUE target radius (diagnostic only)", round(truth_r, 1), flush=True)

specs = []
if t_star < max(times):   # interpolation
    ta = max(t for t in times if t < t_star); tb = min(t for t in times if t > t_star)
    ftime = (t_star - ta) / (tb - ta)
    for f, car, n, fs in itertools.product([0.2, 1 / 3, 0.45, 0.55, 0.7], [ta, tb], [b.truth_cells, 2000],
                                          ["time", "expr"]):
        fsz = ftime if fs == "time" else f
        r = radius[ta] ** (1 - fsz) * radius[tb] ** fsz
        specs.append(Spec([(S, ta, 1 - f), (S, tb, f)], (S, car), n, r / radius[car],
                          note=f"interp f={f:.2f} car={car} n={n} size={fs}"))
else:                     # extrapolation from the last two stages
    ta, tb = sorted(times)[-2:]
    for d, n, sz in itertools.product([0, 0.25, 0.5, 0.75, 1.0], [2000, b.truth_cells], ["loglinear", "last2"]):
        k = d * (t_star - tb) / (tb - ta)
        r = size_at(sorted(radius.items()), t_star, sz)
        specs.append(Spec([(S, ta, -k), (S, tb, 1 + k)], (S, tb), n, r / radius[tb],
                          note=f"extrap d={d} n={n} size={sz}"))
# do-nothing reference and pure carrier rows
specs.append(Spec([], b.ref, b.ref_cells, 1.0, note="copy_last (floor)"))

rows = []
for sp in specs:
    t0 = time.time()
    r = evaluate(board, sp)
    rows.append({"note": sp.note, **r, "spec": sp.as_dict()})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in r["skill"].items())
    print(f"{r['headline']:6.2f}±{r['sd']:.2f}  {sp.note:45s} {sk}  ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / f"bt_{board.replace(':', '_')}.json", "w"), indent=1)
best = max(rows, key=lambda r: r["headline"])
print("BEST", round(best["headline"], 2), best["note"])
