"""Growth weights from ancestor-descendant mapping (the Waddington-OT / TOME / PRESCIENT idea, own data only).

For a stage pair A -> B, every B cell is mapped to its k nearest A cells in a shared PC space; an A cell's
'descendant mass' is the share of B cells mapped to it (mean 1). A regressor then learns log descendant
mass from a cell's position in that space, so it can be applied to the cells of a later stage to predict
which of them will expand.
"""
from __future__ import annotations

import numpy as np
import torch

from . import gpu


class GrowthModel:
    def __init__(self, stages, n_hvg=3000, n_pc=50, seed=0):
        """`stages`: list of cells x genes arrays that may be used to define the feature space."""
        rng = np.random.default_rng(seed)
        sub = np.vstack([X[rng.choice(X.shape[0], min(4000, X.shape[0]), replace=False)] for X in stages])
        self.cols = np.argsort(-sub.var(0))[:n_hvg]
        S = sub[:, self.cols]
        self.mu, self.sd = S.mean(0), S.std(0) + 0.1
        from sklearn.decomposition import PCA
        self.pca = PCA(n_pc, random_state=seed).fit((S - self.mu) / self.sd)
        self.reg = None

    def embed(self, X, chunk=4000):
        out = np.empty((X.shape[0], self.pca.n_components_), np.float32)
        for s in range(0, X.shape[0], chunk):
            out[s:s + chunk] = self.pca.transform((X[s:s + chunk][:, self.cols] - self.mu) / self.sd)
        return out

    @staticmethod
    def descendant_mass(ZA, ZB, k=10, chunk=4096):
        """Mean-1 mass on A cells: each B cell spreads 1/k over its k nearest A cells."""
        A, B = gpu.t(ZA), gpu.t(ZB)
        m = torch.zeros(A.shape[0], dtype=torch.float64, device=gpu.DEV)
        for s in range(0, B.shape[0], chunk):
            idx = torch.cdist(B[s:s + chunk], A).topk(k, largest=False).indices.reshape(-1)
            m.index_add_(0, idx, torch.full((idx.numel(),), 1.0 / k, dtype=torch.float64, device=gpu.DEV))
        return (m * (A.shape[0] / B.shape[0])).cpu().numpy()

    def fit(self, pairs, k=10, smooth=0.5):
        """`pairs`: list of (X_A, X_B). Learns log((mass + smooth) / (1 + smooth)) from the PC coordinates."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        Zs, ys = [], []
        for XA, XB in pairs:
            ZA, ZB = self.embed(XA), self.embed(XB)
            m = self.descendant_mass(ZA, ZB, k)
            Zs.append(ZA); ys.append(np.log((m + smooth) / (1 + smooth)))
        self.reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                                 min_samples_leaf=50, l2_regularization=1.0, random_state=0)
        self.reg.fit(np.vstack(Zs), np.concatenate(ys))
        return self

    def predict(self, X):
        g = self.reg.predict(self.embed(X))
        return (g - g.mean()) / (g.std() + 1e-9)
