"""Write prediction files and talk to the submission API.

`format_check` is free and unlimited. `submit` spends one of the two P3 attempts on that board and is
refused unless the environment variable VEC_CONFIRM_SUBMIT equals the board key (set by hand, per board,
after the team has approved that exact file).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

API = "https://kg.virtualembryo.ai/challenge/submissions"
FIELDS = {
    "T1:test": {"task": "T1"},
    "T2:heart:test_extrap": {"task": "T2", "setting": "heart", "mode": "extrap"},
    "T2:embryo:test_interp": {"task": "T2", "setting": "embryo", "mode": "interp"},
    "T3:bcatenin": {"task": "T3", "target": "bcatenin"},
}


def write_h5ad(path: Path, X, genes, C=None, meta=None):
    import anndata as ad
    import pandas as pd
    from scipy import sparse
    X = np.asarray(X, np.float32)
    assert np.isfinite(X).all() and (X >= 0).all()
    a = ad.AnnData(sparse.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])]),
                   var=pd.DataFrame(index=list(genes)))
    if C is not None:
        a.obsm["spatial_3D"] = np.asarray(C, np.float32)
    if meta:
        a.uns["vec_meta"] = json.dumps(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(path, compression="gzip")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _post(path: Path, fields: dict):
    import requests
    tok = Path("/content/vec/token").read_text().strip()
    with open(path, "rb") as fh:
        r = requests.post(API, data=fields, files={"file": (path.name, fh, "application/octet-stream")},
                          headers={"Authorization": "Bearer " + tok, "Accept": "application/json",
                                   "User-Agent": "vec-submit/0.2.0"}, timeout=(180, 900))
    try:
        body = r.json()
    except ValueError:
        body = {"text": r.text[:500]}
    return r.status_code, body


def format_check(board: str, path: Path, model: str):
    return _post(path, {**FIELDS[board], "model": model, "format_only": "true"})


def submit(board: str, path: Path, model: str):
    if os.environ.get("VEC_CONFIRM_SUBMIT") != board:
        raise PermissionError(f"refusing to spend a P3 attempt on {board} without VEC_CONFIRM_SUBMIT={board}")
    return _post(path, {**FIELDS[board], "model": model})
