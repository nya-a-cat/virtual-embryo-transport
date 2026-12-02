"""Final check for T3 attempt 2: n=5000 vs n=7449 (max_cells) and quantile f vs real next-stage cell mix,
over 5 build seeds x 5 scoring seeds on T3:mab21l2, T3:gata4, T3:gata4_r1.
Writes out/t3_final_check.json.
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import ko
from vec.data import OUT, load, panel
from vec.evaluate import evaluate

T0 = time.time()
genes = tuple(panel("T3__gata4"))
SEEDS = (0, 1, 2, 3, 4)
BUILDS = (0, 1, 2, 3, 4)
CTX = {
    "T3:mab21l2": ko.Transfer(genes, ("heart", 9.5), load("heart", 9.5, genes).celltype, []),
    "T3:gata4": ko.Transfer(genes, ("heart", 8.75), load("heart", 8.75, genes).celltype, []),
}
CTX["T3:gata4_r1"] = CTX["T3:gata4"]
print("WT cell counts: E8.75", CTX["T3:gata4"].wt.n, "E9.5", CTX["T3:mab21l2"].wt.n, flush=True)

CANDS = [
    ("wt_identity n=5000", dict(f=0.0, p=0.0, n=5000)),
    ("t3_dev03 (f=0.3 n=5000)", dict(f=0.30, p=0.0, n=5000)),
    ("f=0.30 n=7449", dict(f=0.30, p=0.0, n=7449)),
    ("f=0.25 n=5000", dict(f=0.25, p=0.0, n=5000)),
    ("f=0.25 n=7449", dict(f=0.25, p=0.0, n=7449)),
    ("f=0.20 n=7449", dict(f=0.20, p=0.0, n=7449)),
    ("mix p=0.15+f=0.15 n=5000", dict(f=0.15, p=0.15, n=5000)),
    ("mix p=0.15+f=0.15 n=7449", dict(f=0.15, p=0.15, n=7449)),
    ("mix p=0.10+f=0.20 n=7449", dict(f=0.20, p=0.10, n=7449)),
    ("mix p=0.20+f=0.10 n=7449", dict(f=0.10, p=0.20, n=7449)),
    ("mix p=0.20+f=0.00 n=7449", dict(f=0.00, p=0.20, n=7449)),
]

rows = []
for name, kw in CANDS:
    res = {}
    for board, T in CTX.items():
        hs, sks, floors = [], [], 0
        for b in BUILDS:
            X = T.build_mix(kw["p"], kw["f"], n=kw["n"], seed=b)[0] if kw["p"] else T.build(f=kw["f"], n=kw["n"], seed=b)[0]
            Xt = torch.as_tensor(X, device="cuda")
            for s in SEEDS:
                r = evaluate(board, None, seeds=(s,), pred=(Xt, None))
                hs.append(r["headline"])
                sks.append(r["skill"])
                floors += int(r["skill"]["severity_slope"] <= 0.5 + 1e-9)
        sk = {m: float(np.mean([x[m] for x in sks])) for m in sks[0]}
        res[board] = {"headline": float(np.mean(hs)), "sd": float(np.std(hs)), "skill": sk, "sev_floor_frac": floors / len(hs)}
    rows.append({"cand": name, **kw, "res": res})
    line = " | ".join(
        f"{b.split(':')[1]:8s} {v['headline']:6.2f}±{v['sd']:4.2f} "
        f"DES {100 * v['skill']['de_score']:4.1f} DCS {100 * v['skill']['de_direction']:4.1f} "
        f"SEV {100 * v['skill']['severity_slope']:4.1f}(fl {v['sev_floor_frac']:.2f}) "
        f"MMD {100 * v['skill']['mmd_u']:4.1f} VAR {100 * v['skill']['variogram']:4.1f}"
        for b, v in res.items()
    )
    print(f"{name:26s} {line}  [{time.time() - T0:.0f}s]", flush=True)

base = rows[0]["res"]
print("\ndelta vs wt_identity (mab21l2 / gata4 / gata4_r1) | min | mean(M, G2) | worst_mmd", flush=True)
for r in rows:
    d = {b: r["res"][b]["headline"] - base[b]["headline"] for b in base}
    mn = min(d.values())
    wm = min(100 * r["res"][b]["skill"]["mmd_u"] for b in base)
    print(
        f"{r['cand']:26s} {d['T3:mab21l2']:+6.2f} {d['T3:gata4']:+6.2f} {d['T3:gata4_r1']:+6.2f}  "
        f"min {mn:+6.2f}  mean(M,G2) {(d['T3:mab21l2'] + d['T3:gata4']) / 2:+6.2f}  worstMMD {wm:4.1f}",
        flush=True,
    )

json.dump(rows, open(OUT / "t3_final_check.json", "w"), indent=1)
print(f"DONE {time.time() - T0:.0f}s", flush=True)
