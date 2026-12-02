"""T3 knockout anatomy and cross-genotype transfer, using released data only.

* `TypeClf`: wild-type cell-type classifier for one stage (standardise on WT, PCA, logistic regression). KO files
  use a different label vocabulary, so every population (KO or WT, any stage) is labelled with the classifier of
  the stage whose vocabulary we need. WT cells of the training stage get cross-fitted labels (two halves), so
  WT and KO labels carry the same kind of classifier noise.
* `decompose`: symmetric (Shapley) split of a pseudobulk response into a composition part and a within-type part
  (they add up exactly to pb(KO) - pb(WT)).
* `Transfer`: builds WT-carrier predictions for a target stage from a *source* knockout (another genotype):
  stage-axis quantile shift, composition reweighting by the source's per-type KO/WT ratios, per-type within-type
  shift (with shrinkage), pseudobulk shift, and stage-corrected source KO cells (analogue of attempt 1).
"""
from __future__ import annotations

import numpy as np

from . import expr
from .data import load
from .methods import qf

NEXT = {("heart", 8.5): ("heart", 8.75), ("heart", 8.75): ("heart", 9.5), ("heart", 9.5): ("heart", 10.5)}
PREV = {("heart", 8.75): ("heart", 8.5), ("heart", 9.5): ("heart", 8.75), ("heart", 10.5): ("heart", 9.5)}


class TypeClf:
    def __init__(self, X, labels, n_pc=50, max_train=20000, seed=0):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 0.1
        idx = rng.choice(len(X), min(max_train, len(X)), replace=False)
        Z = self._z(X[idx])
        self.pca = PCA(n_pc, random_state=seed).fit(Z)
        self.clf = LogisticRegression(max_iter=600, C=0.5).fit(self.pca.transform(Z), labels[idx])

    def _z(self, X):
        return (X - self.mu) / self.sd

    def predict(self, X, chunk=50000):
        return np.concatenate([self.clf.predict(self.pca.transform(self._z(X[s:s + chunk])))
                               for s in range(0, len(X), chunk)])


def stage_labeller(X, labels, seed=0):
    """Full classifier plus cross-fitted labels for the training cells themselves; also the CV accuracy."""
    rng = np.random.default_rng(seed)
    full = TypeClf(X, labels, seed=seed)
    half = rng.random(len(X)) < 0.5
    cv = np.empty(len(X), dtype=labels.dtype)
    for m in (half, ~half):
        c = TypeClf(X[~m], labels[~m], seed=seed)
        cv[m] = c.predict(X[m])
    return full, cv, float((cv == labels).mean())


def props(lab, vocab, pseudo=0.0):
    c = np.array([(lab == k).sum() for k in vocab], float) + pseudo
    return c / c.sum()


def type_means(X, lab, vocab):
    return {k: X[lab == k].mean(0) for k in vocab if (lab == k).any()}


def decompose(Xk, lk, Xw, lw, vocab):
    pK, pW = props(lk, vocab), props(lw, vocab)
    mK, mW = type_means(Xk, lk, vocab), type_means(Xw, lw, vocab)
    G = Xk.shape[1]
    comp, within = np.zeros(G), np.zeros(G)
    for i, k in enumerate(vocab):
        if k not in mK and k not in mW:
            continue
        a = mK.get(k, mW.get(k)); b = mW.get(k, a)
        comp += (pK[i] - pW[i]) * (a + b) / 2
        within += (pK[i] + pW[i]) / 2 * (a - b)
    D = expr.pb(Xk) - expr.pb(Xw)
    return D, comp, within, pK, pW


def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def stage_coef(D, A):
    return float(D @ A / (A @ A))


class Transfer:
    """Target: WT cells of `tgt` (setting, t), labelled in the target-stage vocabulary (cross-fitted).
    Source: a KO sample `src_ko` (X, labels in the target vocabulary) and its matched WT `src_wt` (X, labels)."""

    def __init__(self, genes, tgt, tgt_lab, vocab, src_ko=None, src_wt=None, src_gene=None, src_coef=None,
                 src_ko_stage=None):
        self.genes, self.tgt, self.vocab = genes, tgt, list(vocab)
        self.wt = load(*tgt, genes)
        self.lab = tgt_lab
        self.src_ko, self.src_wt = src_ko, src_wt
        self.src_gene = src_gene          # index of the source's knocked-out gene: its own change is not transferred
        self.src_coef = src_coef          # source response projected on its own WT forward stage axis
        self.src_ko_stage = src_ko_stage  # (Q_srcKO, Q_srcWT) quantiles for stage-corrected KO cells
        self._pool = {}

    # ---- learned quantities -------------------------------------------------------------------------
    def ratios(self, gamma=1.0):
        (Xk, lk), (Xw, lw) = self.src_ko, self.src_wt
        r = props(lk, self.vocab, 0.5) / props(lw, self.vocab, 0.5)
        return {k: float(v) ** gamma for k, v in zip(self.vocab, r)}

    def global_delta(self):
        d = expr.pb(self.src_ko[0]) - expr.pb(self.src_wt[0])
        if self.src_gene is not None:
            d[self.src_gene] = 0.0
        return d

    def deltas(self, mode="zero", lam=1.0, n0=200):
        """Per-type mean log-shift of the source. mode 'zero': lam * delta_k (shrink toward no change);
        'glob': w_k delta_k + (1 - w_k) delta_global with w_k = n_k / (n_k + n0) (shrink toward the global shift)."""
        (Xk, lk), (Xw, lw) = self.src_ko, self.src_wt
        g = self.global_delta()
        out = {}
        for k in self.vocab:
            a, b = lk == k, lw == k
            n = min(a.sum(), b.sum())
            if n < 10:
                out[k] = lam * g if mode == "glob" else np.zeros_like(g)
                continue
            d = Xk[a].mean(0) - Xw[b].mean(0)
            if self.src_gene is not None:
                d[self.src_gene] = 0.0
            if mode == "zero":
                out[k] = lam * d
            else:
                w = n / (n + n0)
                out[k] = lam * (w * d + (1 - w) * g)
        return out

    # ---- generation ---------------------------------------------------------------------------------
    def pool(self, f):
        """All target WT cells, marginals moved by quantile interpolation a fraction |f| toward the next (f > 0)
        or previous (f < 0) WT stage."""
        key = round(f, 4)
        if key not in self._pool:
            if f == 0:
                self._pool[key] = self.wt.X
            else:
                other = NEXT[self.tgt] if f > 0 else PREV[self.tgt]
                Q = expr.combine([qf(*self.tgt, self.genes), qf(*other, self.genes)], [1 - abs(f), abs(f)])
                self._pool[key] = expr.rank_map(self.wt.X, Q, np.random.default_rng(7))
        return self._pool[key]

    def build(self, f=0.0, gamma=0.0, within=None, glob_gain=0.0, n=5000, seed=0, comp_ratio=None):
        """Returns (X, idx): idx indexes the target WT cells (for coordinates)."""
        rng = np.random.default_rng(seed)
        P = self.pool(f)
        if gamma or comp_ratio is not None:
            r = comp_ratio if comp_ratio is not None else self.ratios(gamma)
            w = np.array([r.get(k, 1.0) for k in self.lab]); w /= w.sum()
            idx = rng.choice(len(P), n, replace=True, p=w)
        else:
            idx = rng.choice(len(P), n, replace=len(P) < n)
        X = P[idx].copy()
        if within is not None:
            lab = self.lab[idx]
            for k, d in within.items():
                rows = np.where(lab == k)[0]
                if len(rows) == 0:
                    continue
                X[rows] = expr.match_mean(X[rows], np.maximum(expr.pb(X[rows]) + d, 0))
        if glob_gain:
            X = expr.match_mean(X, np.maximum(expr.pb(X) + glob_gain * self.global_delta(), 0))
        return X.astype(np.float32), idx

    def build_mix(self, p, f=0.0, n=5000, seed=0):
        """A fraction p of the cells are real cells of the next WT stage (expression as observed), the rest are
        target WT cells with marginals moved by f. Returns (X, idx_target, idx_next)."""
        rng = np.random.default_rng(seed + 1000)
        k = int(round(p * n))
        X0, i0 = self.build(f=f, n=n - k, seed=seed)
        nxt = load(*NEXT[self.tgt], self.genes)
        i1 = rng.choice(nxt.n, k, replace=nxt.n < k)
        return np.vstack([X0, nxt.X[i1]]).astype(np.float32), i0, i1

    def other_ko_cells(self, n=5000, seed=0):
        """Source KO cells, marginals moved by the WT stage difference (target WT - source WT quantiles); the
        source's knocked-out gene is mapped to the target WT marginal. Same stage: (almost) the raw KO cells."""
        rng = np.random.default_rng(seed)
        Xk = self.src_ko[0]
        Qk, Qw = self.src_ko_stage
        Qt = qf(*self.tgt, self.genes)
        idx = rng.choice(len(Xk), n, replace=len(Xk) < n)
        X = expr.rank_map(Xk[idx], expr.combine([Qk, Qt, Qw], [1, 1, -1]), rng)
        if self.src_gene is not None:
            g = self.src_gene
            X[:, [g]] = expr.rank_map(Xk[idx][:, [g]], Qt[:, [g]], rng)
        return X, None
