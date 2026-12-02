"""External data: UCSC 'Mouse Developing Heart' (E9.5-P9, chamber-dissected hearts).

Downloads the CD1 and C57BL/6 wild-type sets, drops every cell staged after E9.5 up to and including
E13.5 (the protected extrapolation window), log-normalises like the challenge data, and saves
/content/vec/data/external/ucsc_heart_<strain>.h5ad with obs['stage'] (float) and obs['ext_celltype'].
The removal is recorded in uns['removed_window'] for the method summary.
"""
import gzip
import io
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/content/vec/data/external"); OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://cells.ucsc.edu/mouse-dev-heart/{s}/{f}"
EXPECTED_CELLS = {"cd1": 19073, "c57bl6": 16773}   # cells kept after removing the (E9.5, E13.5] window


def get(strain, f):
    import time
    p = OUT / f"raw_{strain}_{f}"
    def intact():
        if not (p.exists() and p.stat().st_size > 0):
            return False
        # a truncated transfer can still exit 0: verify the gzip stream end to end
        return not f.endswith(".gz") or subprocess.run(["gzip", "-t", str(p)]).returncode == 0

    for attempt in range(8):
        if intact():
            return p
        p.unlink(missing_ok=True)
        subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-delay", "10", "-o", str(p),
                        BASE.format(s=strain, f=f)])
        if intact():
            return p
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"download failed: {strain}/{f}")


def stage_of(v):
    v = str(v)
    m = re.search(r"E\s*(\d+(?:\.\d+)?)", v)
    if m:
        return float(m.group(1))
    m = re.search(r"P\s*(\d+)", v)
    if m:
        return 19.5 + float(m.group(1))   # P0 ~ E19.5
    return np.nan


for strain in [a for a in sys.argv[1:] if not a.startswith("--")] or ["cd1", "c57bl6"]:
    done = OUT / f"ucsc_heart_{strain}.h5ad"
    if done.exists() and "--force" not in sys.argv:
        import anndata as ad
        n_have = ad.read_h5ad(done, backed="r").n_obs
        if n_have == EXPECTED_CELLS[strain]:
            print(strain, "already ingested and intact", flush=True)
            continue
        done.unlink()                      # corrupt or partial: rebuild
    meta = pd.read_csv(get(strain, "meta.tsv"), sep="\t", index_col=0)
    print(strain, "meta", meta.shape, list(meta.columns), flush=True)
    for c in meta.columns:
        if meta[c].nunique() < 60:
            print("  ", c, dict(meta[c].value_counts().head(25)))
    stcol = next(c for c in meta.columns if re.search(r"stage|time|age", c, re.I))
    st = meta[stcol].map(stage_of)
    keep = (st <= 9.5) | (st > 13.5)
    print(f"  stage column {stcol!r}; keep {int(keep.sum())} / {len(st)}; removed window (9.5, 13.5]: "
          f"{int(((st > 9.5) & (st <= 13.5)).sum())}; unparsed {int(st.isna().sum())}", flush=True)
    import anndata as ad
    from scipy import sparse
    mat = get(strain, "exprMatrix.tsv.gz")
    with gzip.open(mat, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cells = header[1:]
    # A truncated download once produced a 6-cell file without any error: the matrix header must list the
    # same cells as the metadata.
    if len(cells) != len(meta) or set(cells) != set(meta.index):
        mat.unlink(missing_ok=True)
        raise RuntimeError(f"{strain}: matrix header has {len(cells)} cells, metadata has {len(meta)}; "
                           "download removed, rerun")
    keep_cells = set(meta.index[keep.fillna(False).values])
    kept = [c for c in cells if c in keep_cells]
    # multithreaded parse of the wide text matrix (genes x cells); only the kept cells are materialised
    import pyarrow.csv as pacsv
    t_parse = time.time()
    tbl = pacsv.read_csv(mat, read_options=pacsv.ReadOptions(block_size=256 << 20),
                         parse_options=pacsv.ParseOptions(delimiter="\t"),
                         convert_options=pacsv.ConvertOptions(include_columns=[header[0]] + kept))
    genes = [str(g).split("|")[0] for g in tbl.column(0).to_pylist()]
    dense = np.empty((len(kept), tbl.num_rows), np.float32)
    for k, c in enumerate(kept):
        dense[k] = tbl.column(c).to_numpy(zero_copy_only=False)
    del tbl
    X = sparse.csr_matrix(dense)
    del dense

    class _Cols:                      # keeps the lines below unchanged
        columns = kept
    df = _Cols
    print(f"  matrix {X.shape} max {X.max()} (parsed in {time.time() - t_parse:.0f}s)", flush=True)
    if X.max() > 50:   # raw counts -> challenge convention (normalise_total 1e4, log1p)
        lib = np.asarray(X.sum(1)).ravel()
        X = sparse.diags(1e4 / np.maximum(lib, 1)) @ X
        X.data = np.log1p(X.data)
    obs = meta.loc[df.columns].copy()
    obs["stage"] = obs[stcol].map(stage_of).values
    a = ad.AnnData(X, obs=obs.astype(str).assign(stage=obs["stage"].values),
                   var=pd.DataFrame(index=pd.Index(genes).astype(str)))
    a.var_names_make_unique()
    if a.n_obs != EXPECTED_CELLS[strain]:
        raise RuntimeError(f"{strain}: kept {a.n_obs} cells, expected {EXPECTED_CELLS[strain]}")
    a.uns["removed_window"] = "cells staged after E9.5 up to and including E13.5 removed before any use"
    a.write_h5ad(OUT / f"ucsc_heart_{strain}.h5ad", compression="gzip")
    print("  saved", a.shape, dict(pd.Series(a.obs["stage"]).value_counts().sort_index()), flush=True)
