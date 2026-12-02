"""External heart reference (UCSC Mouse Developing Heart; cells staged in (E9.5, E13.5] removed at
ingest, see jobs/ext_heart.py). Provides per-gene pseudobulk change directions on any panel."""
from __future__ import annotations

import functools

import numpy as np

from .data import DATA


EXPECTED_CELLS = {"cd1": 19073, "c57bl6": 16773}   # after removing the (E9.5, E13.5] window at ingest
EXPECTED_NNZ = {"cd1": 69389468, "c57bl6": 54688978}   # content fingerprint of a correct ingest


@functools.lru_cache(maxsize=4)
def _ext(strains=("cd1", "c57bl6")):
    import anndata as ad
    parts = []
    for s in strains:
        p = DATA / "external" / f"ucsc_heart_{s}.h5ad"
        a_s = ad.read_h5ad(p)          # a missing file must fail loudly, never be skipped
        if a_s.n_obs != EXPECTED_CELLS[s] or a_s.X.nnz != EXPECTED_NNZ[s]:
            raise RuntimeError(f"external file {p.name} has {a_s.n_obs} cells / {a_s.X.nnz} non-zeros, expected "
                               f"{EXPECTED_CELLS[s]} / {EXPECTED_NNZ[s]} (corrupt ingest: rerun jobs/ext_heart.py "
                               "--force)")
        parts.append(a_s)
    if len(parts) > 1:
        a = ad.concat(parts, join="inner")
    else:
        a = parts[0]
    st = a.obs["stage"].astype(float).values
    assert not ((st > 9.5) & (st <= 13.5)).any(), "protected window present in external data"
    return a, st


def ext_pb(lo, hi, strains=("cd1", "c57bl6")):
    a, st = _ext(strains)
    m = (st >= lo) & (st <= hi)
    return np.asarray(a.X[m].mean(0)).ravel(), list(a.var_names)


def lfc(genes, late=(14.5, 17.5), early=(9.5, 9.5), strains=("cd1",), pseudo=0.05, late_strains=None):
    """Per-gene log fold change of mean normalised counts (expm1 of the log1p data), ext(late)/ext(early).
    `late_strains` (default = strains) lets the late mean pool more strains than the early one."""
    if late_strains and tuple(late_strains) != tuple(strains):
        a2, st2 = _ext(tuple(late_strains))
        a1, st1 = _ext(tuple(strains))
        out = np.zeros(len(genes), np.float32)

        def mc(a, st, lo, hi_):
            pos = {g: i for i, g in enumerate(a.var_names)}
            idx = np.array([pos.get(g, -1) for g in genes])
            m = (st >= lo) & (st <= hi_)
            Xm = a.X[m].copy(); Xm.data = np.expm1(Xm.data)
            v = np.asarray(Xm.mean(0)).ravel()
            res = np.full(len(genes), np.nan); res[idx >= 0] = v[idx[idx >= 0]]
            return res

        h, l_ = mc(a2, st2, *late), mc(a1, st1, *early)
        ok = np.isfinite(h) & np.isfinite(l_)
        out[ok] = np.log((h[ok] + pseudo) / (l_[ok] + pseudo))
        return out, ok
    a, st = _ext(strains)
    pos = {g: i for i, g in enumerate(a.var_names)}
    idx = np.array([pos.get(g, -1) for g in genes])
    have = idx >= 0

    def mean_counts(lo, hi):
        m = (st >= lo) & (st <= hi)
        Xm = a.X[m]
        Xm = Xm.copy()
        Xm.data = np.expm1(Xm.data)
        return np.asarray(Xm.mean(0)).ravel()

    hi, lo = mean_counts(*late), mean_counts(*early)
    out = np.zeros(len(genes), np.float32)
    out[have] = np.log((hi[idx[have]] + pseudo) / (lo[idx[have]] + pseudo))
    return out, have


HB_PATTERN = r"^(Hb[abqez]|Alas2$|Slc4a1$|Gypa$|Snca$|Bpgm$)"


def hb_mask(genes):
    """Haemoglobin / erythrocyte genes. Their level in the external dissociated-cell preparations reflects
    sample handling (erythrocyte removal, ambient RNA), not development, so they are excluded from the
    external direction and LFC."""
    import re
    return np.array([bool(re.match(HB_PATTERN, g)) and g != "Hbegf" for g in genes])


# Gene classes whose level differs between dissociated whole cells (the external data) and nuclei / in-situ
# measurements (our data) for technical reasons. Sources: nuclei-vs-cells comparisons (mitochondrial and
# ribosomal transcripts higher in whole cells), dissociation-stress signatures (van den Brink et al. 2017;
# Denisenko et al. 2020), and known rRNA-contamination / nuclear-retention markers.
TECH_CLASSES = {
    "mito": r"^mt-",
    "ribo": r"^(Rp[sl]\d|Rplp\d|Rpsa$|Mrp[sl]\d)",
    "ieg": r"^(Fos|Fosb|Jun|Junb|Jund|Atf3|Egr1|Ier2|Ier3|Btg1|Btg2|Dusp1|Socs3)$",
    "hsp": r"^(Hsp[a-z]?\d|Hsp90|Hsph1$|Dnaj[abc]\d)",
    "artifact": r"^(Malat1|Gm42418|AY036118|Neat1)$",
    "sex": r"^(Xist|Tsix|Ddx3y|Eif2s3y|Uty|Kdm5d)$",
}


def tech_mask(genes, classes=("mito", "ribo", "ieg", "hsp", "artifact", "sex"), with_hb=True):
    import re
    m = hb_mask(genes) if with_hb else np.zeros(len(genes), bool)
    for c in classes:
        rx = re.compile(TECH_CLASSES[c])
        m |= np.array([bool(rx.match(g)) for g in genes])
    return m


def corrected_cells(genes, our_e95_X, late=(14.5, 15.5), strains=("cd1",), clip=20.0, pseudo=0.05):
    """External late-stage cells moved onto our platform: per-gene count ratio r_g = our E9.5 mean /
    external E9.5 mean (both normalised counts, clipped to [1/clip, clip]), applied in count space, each
    cell renormalised to our median library size, then log1p. Genes absent externally are left at 0."""
    a, st = _ext(strains)
    pos = {g: i for i, g in enumerate(a.var_names)}
    idx = np.array([pos.get(g, -1) for g in genes])
    have = idx >= 0

    def dense_counts(mask):
        Xm = a.X[mask][:, idx[have]]
        Xm = Xm.toarray() if hasattr(Xm, "toarray") else np.asarray(Xm)
        return np.expm1(Xm.astype(np.float64))

    e95 = dense_counts(st == 9.5).mean(0)
    ours = np.expm1(our_e95_X[:, have].astype(np.float64)).mean(0)
    r = np.clip((ours + pseudo) / (e95 + pseudo), 1 / clip, clip)
    L = dense_counts((st >= late[0]) & (st <= late[1])) * r[None, :]
    lib = float(np.median(np.expm1(our_e95_X.astype(np.float64)).sum(1)))
    L = L * (lib / np.maximum(L.sum(1, keepdims=True), 1e-9))
    out = np.zeros((L.shape[0], len(genes)), np.float32)
    out[:, have] = np.log1p(L).astype(np.float32)
    return out


def direction(genes, late=(14.5, 17.5), early=(9.5, 9.5), strains=("cd1", "c57bl6"), fill=None):
    """ext(late) - ext(early) on `genes`; genes missing externally get `fill` (or 0)."""
    hi, names = ext_pb(*late, strains=strains)
    lo, _ = ext_pb(*early, strains=strains)
    pos = {g: i for i, g in enumerate(names)}
    idx = np.array([pos.get(g, -1) for g in genes])
    have = idx >= 0
    d = np.zeros(len(genes), np.float32)
    d[have] = hi[idx[have]] - lo[idx[have]]
    if fill is not None:
        d[~have] = fill[~have]
    return d, have
