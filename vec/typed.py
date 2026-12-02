"""Cell-type-resolved use of the external reference (T1).

A classifier is trained on OUR cells with OUR official labels (anchor stage E9.5), on shared genes
standardised within each dataset against that dataset's own E9.5 cells (so temporal change survives the
platform gap). External cells are labelled with it -- the external authors' labels are never used, since
they were derived with the protected stages present. Per type k the external reference then gives
  * a within-type count-space LFC, shrunk toward the global LFC by n_k / (n_k + n0);
  * a composition change, the log-odds shift of type k between external E9.5 and the late window.
"""
from __future__ import annotations

import numpy as np

from .external import _ext


def _std_fit(X):
    mu = X.mean(0)
    sd = X.std(0) + 0.1
    return mu, sd


class TypeModel:
    def __init__(self, genes, anchor, n_hvg=2000, n_pc=50, strains=("cd1", "c57bl6"), seed=0):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        a, st = _ext(strains)
        pos = {g: i for i, g in enumerate(a.var_names)}
        gidx = np.array([pos.get(g, -1) for g in genes])
        shared = np.where(gidx >= 0)[0]
        var = anchor.X[:, shared].var(0)
        self.cols = shared[np.argsort(-var)[:n_hvg]]
        self.ext_cols = gidx[self.cols]
        self.genes = genes
        self.a, self.st = a, st
        Xo = anchor.X[:, self.cols]
        self.own_std = _std_fit(Xo)
        e95 = self._ext_dense(st == 9.5)
        self.ext_std = _std_fit(e95)
        Z = (Xo - self.own_std[0]) / self.own_std[1]
        self.pca = PCA(n_pc, random_state=seed).fit(Z)
        self.labels = np.unique(anchor.celltype)
        self.clf = LogisticRegression(max_iter=2000, C=0.5).fit(self.pca.transform(Z), anchor.celltype)

    def _ext_dense(self, mask):
        Xm = self.a.X[mask][:, self.ext_cols]
        return np.asarray(Xm.toarray() if hasattr(Xm, "toarray") else Xm, np.float32)

    def predict_own(self, X):
        Z = (X[:, self.cols] - self.own_std[0]) / self.own_std[1]
        return self.clf.predict(self.pca.transform(Z))

    def predict_ext(self, mask):
        Z = (self._ext_dense(mask) - self.ext_std[0]) / self.ext_std[1]
        return self.clf.predict(self.pca.transform(Z))

    def per_type(self, late=(14.5, 15.5), n0=50, pseudo=0.05):
        """Returns (global_lfc, {type: lfc_k}, {type: logodds_shift}, counts) on the full gene list."""
        a, st = self.a, self.st
        pos = {g: i for i, g in enumerate(a.var_names)}
        gidx = np.array([pos.get(g, -1) for g in self.genes])
        have = gidx >= 0
        m_e, m_l = st == 9.5, (st >= late[0]) & (st <= late[1])
        lab_e, lab_l = self.predict_ext(m_e), self.predict_ext(m_l)

        def mean_counts(mask, sub=None):
            Xm = a.X[mask]
            if sub is not None:
                Xm = Xm[sub]
            Xm = Xm.copy(); Xm.data = np.expm1(Xm.data)
            out = np.full(len(self.genes), np.nan)
            out[have] = np.asarray(Xm.mean(0)).ravel()[gidx[have]]
            return out

        g_e, g_l = mean_counts(m_e), mean_counts(m_l)
        glob = np.where(have, np.log((g_l + pseudo) / (g_e + pseudo)), 0.0)
        lfc_k, shift_k, counts = {}, {}, {}
        ne, nl = len(lab_e), len(lab_l)
        for k in self.labels:
            ie, il = lab_e == k, lab_l == k
            counts[k] = (int(ie.sum()), int(il.sum()))
            pe, pl = (ie.sum() + 0.5) / (ne + 0.5), (il.sum() + 0.5) / (nl + 0.5)
            shift_k[k] = float(np.log(pl / (1 - pl)) - np.log(pe / (1 - pe)))
            n = min(ie.sum(), il.sum())
            if n < 5:
                lfc_k[k] = glob.copy()
                continue
            le, ll = mean_counts(m_e, ie), mean_counts(m_l, il)
            raw = np.where(have, np.log((ll + pseudo) / (le + pseudo)), 0.0)
            w = n / (n + n0)
            lfc_k[k] = w * raw + (1 - w) * glob
        return glob.astype(np.float32), lfc_k, shift_k, counts


def generate(carrier_X, carrier_types, model_out, n, lam=0.8, gamma=0.5, rng=None, renorm=True):
    """Resample carrier cells to the shifted composition, then apply each cell's type-specific LFC."""
    rng = np.random.default_rng(0) if rng is None else rng
    glob, lfc_k, shift_k, _ = model_out
    types, inv = np.unique(carrier_types, return_inverse=True)
    p0 = np.bincount(inv, minlength=len(types)) / len(inv)
    logit = np.log(p0 + 1e-6) + gamma * np.array([shift_k.get(t, 0.0) for t in types])
    p1 = np.exp(logit); p1 /= p1.sum()
    w_cell = (p1 / np.maximum(p0, 1e-9))[inv]
    w_cell /= w_cell.sum()
    idx = rng.choice(len(carrier_types), n, replace=True, p=w_cell)
    X = carrier_X[idx].astype(np.float64)
    C = np.expm1(X)
    tot = C.sum(1, keepdims=True)
    for j, t in enumerate(types):
        rows = inv[idx] == j
        if rows.any():
            C[rows] *= np.exp(lam * lfc_k.get(t, glob))[None, :]
    if renorm:
        C *= tot / np.maximum(C.sum(1, keepdims=True), 1e-12)
    return np.log1p(C).astype(np.float32)
