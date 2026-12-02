"""Stage loading. Every stage is returned dense float32 on a given gene panel, with coordinates."""
from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VEC_DATA", "/content/vec/data"))
OUT = Path(os.environ.get("VEC_OUT", "/content/vec/out"))

# (setting, stage) -> files (relative to DATA). Several files are concatenated.
FILES = {
    ("rna", 8.5): ["released/T1/E8.5_RNA.h5ad"],
    ("rna", 9.5): ["released/T1/E9.5_RNA.h5ad"],
    ("rna", 10.5): ["validation/T1/E10.5_RNA.h5ad"],
    ("embryo", 6.75): ["released/T2/E6.75.h5ad"],
    ("embryo", 7.25): ["released/T2/E7.25.h5ad"],
    ("embryo", 7.5): ["validation/T2/E7.5.h5ad"],
    ("embryo", 8.0): ["released/T2/E8.0.h5ad"],
    ("heart", 8.25): ["released/T2/E8.25_late.h5ad"],
    ("heart", 8.5): ["validation/T2/E8.5.h5ad"],
    ("heart", 8.75): ["released/T2/E8.75.h5ad"],
    ("heart", 9.5): ["released/T2/E9.5.h5ad"],
    ("heart", 10.5): ["validation/T2/E10.5.h5ad"],
    ("mab21l2", 9.5): ["released/T3/E9.5_mab21l2_ko.h5ad"],
    ("gata4", 8.75): ["validation/T3/E8.75_gata4_ko_1.h5ad", "validation/T3/E8.75_gata4_ko_2.h5ad"],
    ("gata4_r1", 8.75): ["validation/T3/E8.75_gata4_ko_1.h5ad"],
    ("gata4_r2", 8.75): ["validation/T3/E8.75_gata4_ko_2.h5ad"],
}


def panel(name: str) -> list[str]:
    """Gene panel of a board, e.g. 'T2__embryo__test_interp'."""
    return [g.strip() for g in (ROOT / "panels" / f"{name}.genes.txt").read_text().splitlines() if g.strip()]


def board_index() -> dict:
    return json.loads((ROOT / "panels" / "index.json").read_text())


@dataclass
class Stage:
    setting: str
    t: float
    X: np.ndarray            # cells x genes, float32, log-normalised
    genes: list
    C: np.ndarray | None     # cells x 3
    celltype: np.ndarray
    group: np.ndarray        # embryo / sample label (for replicate-aware splits)

    @property
    def n(self):
        return self.X.shape[0]

    def take(self, idx):
        return Stage(self.setting, self.t, self.X[idx], self.genes,
                     None if self.C is None else self.C[idx], self.celltype[idx], self.group[idx])


@functools.lru_cache(maxsize=24)
def load(setting: str, t: float, genes: tuple | None = None) -> Stage:
    import anndata as ad
    from scipy import sparse

    Xs, Cs, cts, grps, names = [], [], [], [], None
    for rel in FILES[(setting, t)]:
        a = ad.read_h5ad(DATA / rel)
        names = [str(g) for g in a.var_names]
        if genes is not None:
            pos = {g: i for i, g in enumerate(names)}
            missing = [g for g in genes if g not in pos]
            if missing:
                raise KeyError(f"{rel}: {len(missing)} panel genes missing, e.g. {missing[:5]}")
            a = a[:, [pos[g] for g in genes]]
            names = list(genes)
        X = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
        Xs.append(X.astype(np.float32))
        Cs.append(np.asarray(a.obsm["spatial_3D"], np.float32)[:, :3] if "spatial_3D" in a.obsm else None)
        cts.append(np.asarray(a.obs["celltype"]).astype(str))
        g = a.obs["embryo"] if "embryo" in a.obs else (a.obs["sample_id"] if "sample_id" in a.obs else None)
        grps.append(np.asarray(g).astype(str) if g is not None else np.array([Path(rel).stem] * a.n_obs))
    C = None if any(c is None for c in Cs) else np.vstack(Cs)
    return Stage(setting, t, np.vstack(Xs), names, C, np.concatenate(cts), np.concatenate(grps))


def official_subsample(st: Stage, n: int, seed: int) -> Stage:
    """Mimic the organisers' working copies, which are uniform subsamples of the full stage."""
    rng = np.random.default_rng(seed)
    return st.take(rng.choice(st.n, min(n, st.n), replace=False))
