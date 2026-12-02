"""T3 refinement of the only family that transfers across genotypes (genotype-free WT stage shift): finer f grid,
next-stage cell mixtures, 3 build seeds x 5 scoring seeds, on the three KO boards (Mab21l2 E9.5, Gata4 r2 and r1
E8.75). Also records how often severity sits at its floor. Writes out/t3_fine.json."""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/content/vec/repo")
from vec import ko, score
from vec.data import OUT, load, panel
from vec.evaluate import evaluate

T0 = time.time()
genes = tuple(panel("T3__gata4"))
SEEDS = (0, 1, 2, 3, 4)
BUILDS = (0, 1, 2)
CTX = {"T3:mab21l2": ko.Transfer(genes, ("heart", 9.5), load("heart", 9.5, genes).celltype, []),
       "T3:gata4": ko.Transfer(genes, ("heart", 8.75), load("heart", 8.75, genes).celltype, [])}
CTX["T3:gata4_r1"] = CTX["T3:gata4"]
CANDS = [("wt_identity", dict(f=0.0, p=0.0))]
CANDS += [(f"stage f={f:+.2f}", dict(f=f, p=0.0)) for f in (-0.3, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 0.8)]
CANDS += [(f"mix next p={p}", dict(f=0.0, p=p)) for p in (0.1, 0.2, 0.3, 0.5)]
CANDS += [(f"mix next p={p} + f={f}", dict(f=f, p=p)) for p, f in ((0.15, 0.15), (0.2, 0.3), (0.1, 0.4))]

rows = []
for name, kw in CANDS:
    res = {}
    for board, T in CTX.items():
        hs, sks, floors = [], [], 0
        for b in BUILDS:
            X = T.build_mix(kw["p"], kw["f"], seed=b)[0] if kw["p"] else T.build(f=kw["f"], seed=b)[0]
            for s in SEEDS:
                r = evaluate(board, None, seeds=(s,), pred=(torch.as_tensor(X, device="cuda"), None))
                hs.append(r["headline"]); sks.append(r["skill"])
                floors += int(r["skill"]["severity_slope"] <= 0.5 + 1e-9)
        sk = {m: float(np.mean([x[m] for x in sks])) for m in sks[0]}
        res[board] = {"headline": float(np.mean(hs)), "sd": float(np.std(hs)), "skill": sk,
                      "sev_floor_frac": floors / len(hs)}
    rows.append({"cand": name, **kw, "res": res})
    line = " | ".join(f"{b.split(':')[1]:8s} {v['headline']:6.2f}±{v['sd']:4.2f} DES {100 * v['skill']['de_score']:4.1f} "
                      f"DCS {100 * v['skill']['de_direction']:4.1f} SEV {100 * v['skill']['severity_slope']:4.1f}"
                      f"(fl {v['sev_floor_frac']:.2f}) MMD {100 * v['skill']['mmd_u']:4.1f} VAR {100 * v['skill']['variogram']:4.1f}"
                      for b, v in res.items())
    print(f"{name:26s} {line}  [{time.time() - T0:.0f}s]", flush=True)

base = rows[0]["res"]
print("\nheadline minus wt_identity (Mab21l2 / Gata4 r2 / Gata4 r1), min over the two genotypes, mean", flush=True)
for r in rows:
    d = {b: r["res"][b]["headline"] - base[b]["headline"] for b in base}
    mn = min(d["T3:mab21l2"], min(d["T3:gata4"], d["T3:gata4_r1"]))
    print(f"{r['cand']:26s} {d['T3:mab21l2']:+6.2f} {d['T3:gata4']:+6.2f} {d['T3:gata4_r1']:+6.2f}   min {mn:+6.2f}  "
          f"mean(M, G2) {(d['T3:mab21l2'] + d['T3:gata4']) / 2:+6.2f}", flush=True)
json.dump(rows, open(OUT / "t3_fine.json", "w"), indent=1)
print(f"DONE {time.time() - T0:.0f}s", flush=True)
