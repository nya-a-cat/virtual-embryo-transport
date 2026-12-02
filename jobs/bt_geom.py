"""Geometry backtest: OT displacement interpolation between stages. usage: bt_geom.py <board>"""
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
times = sorted(t for _, t in b.train)
radius = {t: rms_radius(load(S, t, genes).C) for t in times}
t_star = b.target[1]
specs = []
if t_star < max(times):
    ta = max(t for t in times if t < t_star); tb = min(t for t in times if t > t_star)
    ft = (t_star - ta) / (tb - ta)
    r = radius[ta] ** (1 - ft) * radius[tb] ** ft
    for fe, fg, car, ef, n in itertools.product([0.2, 1 / 3, 0.5], [0.0, 0.15, 0.3, 0.45, 0.6], [ta],
                                               ["carrier", "other"], [b.truth_cells, 2000]):
        specs.append(Spec([(S, ta, 1 - fe), (S, tb, fe)], (S, ta), n, radius=r, morph=(S, tb, fg, ef),
                          note=f"fe={fe:.2f} fg={fg:.2f} expr={ef} n={n}"))
else:
    ta, tb = times[-2:]
    r = size_at(sorted(radius.items()), t_star, "last2")
    for de, fg, n in itertools.product([0.0, 0.5, 1.0], [0.0, -0.25, -0.5, -1.0], [2000, b.truth_cells]):
        k = de * (t_star - tb) / (tb - ta)
        specs.append(Spec([(S, ta, -k), (S, tb, 1 + k)], (S, tb), n, radius=r, morph=(S, ta, fg),
                          note=f"extrap de={de} fg={fg} n={n}"))
rows = []
for sp in specs:
    t0 = time.time()
    res = evaluate(board, sp)
    rows.append({"note": sp.note, **res, "spec": sp.as_dict()})
    sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
    print(f"{res['headline']:6.2f}±{res['sd']:.2f}  {sp.note:40s} {sk} ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / f"geom_{board.replace(':', '_')}.json", "w"), indent=1)
best = max(rows, key=lambda r: r["headline"])
print("BEST", round(best["headline"], 2), best["note"])
