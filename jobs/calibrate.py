"""Check the local scorer against the published anchors: score copy_last (floor) and split-half
(ceiling) on official-size subsamples, several seeds, and print beside the published values."""
import json
import sys

import numpy as np

sys.path.insert(0, "/content/vec/repo")
from vec import score
from vec.boards import VAL
from vec.data import load, official_subsample, panel

SEEDS = range(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
res = {}
for key, b in VAL.items():
    genes = tuple(panel(b.panel))
    tgt, ref = load(*b.target, genes), load(*b.ref, genes)
    if key == "T3:gata4":   # truth working copy = replicate 2 only
        tgt = tgt.take(np.where(tgt.group == "M164-KO2")[0])
    pub = score.published_anchors(key)
    rows_f, rows_c = [], []
    for s in SEEDS:
        T = official_subsample(tgt, b.truth_cells, 100 + s)
        R = official_subsample(ref, b.ref_cells, 200 + s)
        a = score.measured_anchors(b.task, T.X, R.X, R.X, T.C, R.C)
        rows_f.append({m: v["floor"] for m, v in a.items()})
        rows_c.append({m: v["ceiling"] for m, v in a.items()})
    print("=" * 90, "\n", key, f"truth {T.n} ref {R.n}")
    out = {}
    for m in pub:
        f = np.array([r[m] for r in rows_f]); c = np.array([r[m] for r in rows_c])
        print(f"  {m:18s} floor pub {pub[m]['floor']:10.5f} ours {f.mean():10.5f}±{f.std():.5f}   "
              f"ceil pub {pub[m]['ceiling']:10.5f} ours {c.mean():10.5f}±{c.std():.5f}")
        out[m] = {"floor": float(f.mean()), "ceiling": float(c.mean())}
    res[key] = out
    sys.stdout.flush()
json.dump(res, open("/content/vec/out_calibration.json", "w"), indent=1)
