"""T1 / heart val: carrier = real cells of the last observed stage; per-gene means moved by lam * external
heart direction (E9.5 -> E14.5-17.5). usage: bt_t1_ext.py T1:val|T2:heart:val_extrap"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec.boards import VAL
from vec.data import OUT, load, panel
from vec.evaluate import evaluate
from vec.expr import match_mean, pb
from vec.external import direction
from vec.methods import rms_radius, size_at

board = sys.argv[1]
b = VAL[board]
genes = tuple(panel(b.panel))
last = load(*b.ref, genes)
mu = pb(last.X)
rows = []
for late in [(14.5, 15.5), (14.5, 17.5)]:
    for strains in [("cd1",), ("cd1", "c57bl6")]:
        d, have = direction(genes, late=late, strains=strains)
        for lam in [0.0, 0.1, 0.2, 0.35, 0.5, 0.8]:
            for n in ([1249, 4000] if b.task == "T1" else [8393]):
                t0 = time.time()
                rng = np.random.default_rng(0)
                idx = rng.choice(last.n, n, replace=last.n < n)
                X = match_mean(last.X[idx], np.maximum(mu + lam * d, 0))
                C = None
                if b.needs_coords:
                    times = sorted(t for _, t in b.train)
                    rad = {t: rms_radius(load(b.setting, t, genes).C) for t in times}
                    r = size_at(sorted(rad.items()), b.target[1], "last2")
                    C = last.C[idx] - last.C[idx].mean(0)
                    C = C * (r / rms_radius(C))
                res = evaluate(board, None, pred=(X, C))
                note = f"late={late} strains={'+'.join(strains)} lam={lam} n={n}"
                rows.append({"note": note, **res})
                sk = " ".join(f"{k[:6]}={v:.2f}" for k, v in res["skill"].items())
                print(f"{res['headline']:6.2f}±{res['sd']:.2f} {note:52s} {sk} ({time.time() - t0:.0f}s)", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(OUT / f"ext_{board.replace(':', '_')}.json", "w"), indent=1)
best = max(rows, key=lambda r: r["headline"])
print("BEST", round(best["headline"], 2), best["note"])
