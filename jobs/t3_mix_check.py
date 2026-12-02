"""High-power check (10 build seeds x 5 scoring seeds) comparing t3_dev03 against p+f stage-mix
candidates up to p=0.35 on T3:mab21l2, T3:gata4, T3:gata4_r1.
Writes out/t3_mix_check.json.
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
BUILDS = tuple(range(10))
CTX = {
    "T3:mab21l2": ko.Transfer(genes, ("heart", 9.5), load("heart", 9.5, genes).celltype, []),
    "T3:gata4": ko.Transfer(genes, ("heart", 8.75), load("heart", 8.75, genes).celltype, []),
}
CTX["T3:gata4_r1"] = CTX["T3:gata4"]

CANDS = [
    ("wt_identity n=5000", dict(p=0.00, f=0.00, n=5000)),
    ("t3_dev03 (f=0.30 n=5000)", dict(p=0.00, f=0.30, n=5000)),
    ("mix p=0.20+f=0.10 n=5000", dict(p=0.20, f=0.10, n=5000)),
    ("mix p=0.20+f=0.10 n=7449", dict(p=0.20, f=0.10, n=7449)),
    ("mix p=0.25+f=0.05 n=7449", dict(p=0.25, f=0.05, n=7449)),
    ("mix p=0.25+f=0.10 n=7449", dict(p=0.25, f=0.10, n=7449)),
    ("mix p=0.30+f=0.00 n=7449", dict(p=0.30, f=0.00, n=7449)),
    ("mix p=0.35+f=0.00 n=7449", dict(p=0.35, f=0.00, n=7449)),
]

rows = []
for name, kw in CANDS:
    res = {}
    for board, T in CTX.items():
        hs, sks, floors, build_means = [], [], 0, []
        for b in BUILDS:
            X = T.build_mix(kw["p"], kw["f"], n=kw["n"], seed=b)[0] if kw["p"] else T.build(f=kw["f"], n=kw["n"], seed=b)[0]
            Xt = torch.as_tensor(X, device="cuda")
            bhs = []
            for s in SEEDS:
                r = evaluate(board, None, seeds=(s,), pred=(Xt, None))
                hs.append(r["headline"])
                bhs.append(r["headline"])
                sks.append(r["skill"])
                floors += int(r["skill"]["severity_slope"] <= 0.5 + 1e-9)
            build_means.append(float(np.mean(bhs)))
        sk = {m: float(np.mean([x[m] for x in sks])) for m in sks[0]}
        res[board] = {
            "headline": float(np.mean(hs)),
            "sd": float(np.std(hs)),
            "build_sd": float(np.std(build_means)),
            "skill": sk,
            "sev_floor_frac": floors / len(hs),
        }
    rows.append({"cand": name, **kw, "res": res})
    line = " | ".join(
        f"{b.split(':')[1]:8s} {v['headline']:6.2f}±{v['sd']:4.2f}(b{v['build_sd']:4.2f}) "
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

json.dump(rows, open(OUT / "t3_mix_check.json", "w"), indent=1)
print(f"DONE {time.time() - T0:.0f}s", flush=True)
