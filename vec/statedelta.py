"""State-conditional external change (T1).

Inside the external heart atlas only, every external E9.5 cell e gets a late-stage 'descendant profile' from
an unbalanced entropic OT plan to the late window (E14.5-17.5), and a per-gene log fold change
    LFC_e = log((late_barycentre_e + p) / (smoothed_e + p)).
Because both terms come from the same platform, platform effects largely cancel. Our own carrier cells are
mapped to external E9.5 cells by kNN (each dataset standardised against its own E9.5 cells; mapping only,
nothing external is emitted) and inherit the kNN-average LFC, gated by match quality. Protected stages
(E9.5, E13.5] are absent from the external files by construction.
"""
from __future__ import annotations

import numpy as np
import torch

from . import gpu
from .external import _ext, hb_mask


def _dense(Xs):
    return np.asarray(Xs.toarray() if hasattr(Xs, "toarray") else Xs, np.float32)


class StateDelta:
    def __init__(self, genes, own_e95_X, late=(14.5, 17.5), strains=("cd1",), n_hvg=2000, n_pc=30,
                 k_smooth=10, reg=0.05, reg_m=1.0, pseudo=0.05, n_late=4000, seed=0):
        import ot
        from sklearn.decomposition import PCA
        a, st = _ext(strains)
        pos = {g: i for i, g in enumerate(a.var_names)}
        gidx = np.array([pos.get(g, -1) for g in genes])
        self.have = gidx >= 0
        self.genes = genes
        rng = np.random.default_rng(seed)
        e_rows = np.where(st == 9.5)[0]
        l_rows = np.where((st >= late[0]) & (st <= late[1]))[0]
        l_rows = rng.choice(l_rows, min(n_late, len(l_rows)), replace=False)
        E = _dense(a.X[e_rows][:, gidx[self.have]])          # ext E9.5, log1p, shared genes
        Lt = _dense(a.X[l_rows][:, gidx[self.have]])         # ext late
        # --- OT inside the external data (shared PC space of E9.5 + late, ext genes only) ----------------
        var = np.vstack([E, Lt]).var(0)
        cols = np.argsort(-var)[:n_hvg]
        mu, sd = np.vstack([E, Lt])[:, cols].mean(0), np.vstack([E, Lt])[:, cols].std(0) + 0.1
        pca = PCA(n_pc, random_state=seed).fit((np.vstack([E, Lt])[:, cols] - mu) / sd)
        Ze, Zl = pca.transform((E[:, cols] - mu) / sd), pca.transform((Lt[:, cols] - mu) / sd)
        M = ot.dist(Ze, Zl); M /= M.mean()
        P = ot.unbalanced.sinkhorn_unbalanced(np.full(len(Ze), 1 / len(Ze)), np.full(len(Zl), 1 / len(Zl)),
                                              M, reg, reg_m, numItermax=3000)
        P = P / np.maximum(P.sum(1, keepdims=True), 1e-300)
        Cl = np.expm1(Lt.astype(np.float64))
        late_bary = P @ Cl                                      # e x genes, counts
        # smoothed own profile of each external E9.5 cell (kNN within ext E9.5)
        Dee = ((Ze[:, None, :] - Ze[None, :, :]) ** 2).sum(-1)
        nn = np.argsort(Dee, 1)[:, :k_smooth]
        Ce = np.expm1(E.astype(np.float64))
        smooth = Ce[nn].mean(1)
        lfc_e = np.log((late_bary + pseudo) / (smooth + pseudo)).astype(np.float32)
        hb = hb_mask(np.array(genes)[self.have])
        lfc_e[:, hb] = 0.0
        self.lfc_e = lfc_e                                      # e x shared genes
        self.global_lfc = np.log((Cl.mean(0) + pseudo) / (Ce.mean(0) + pseudo)).astype(np.float32)
        self.global_lfc[hb] = 0.0
        # --- cross-platform mapping space: each dataset standardised against its own E9.5 cells ----------
        own = own_e95_X[:, self.have]
        v2 = own[rng.choice(own.shape[0], min(4000, own.shape[0]), replace=False)].var(0)
        mcols = np.argsort(-(v2 / (v2.mean() + 1e-9) + var / (var.mean() + 1e-9)))[:n_hvg]
        self.mcols = mcols
        self.own_ms = own[:, mcols].mean(0), own[:, mcols].std(0) + 0.1
        self.ext_ms = E[:, mcols].mean(0), E[:, mcols].std(0) + 0.1
        Zo = (own[:, mcols] - self.own_ms[0]) / self.own_ms[1]
        Zx = (E[:, mcols] - self.ext_ms[0]) / self.ext_ms[1]
        self.mpca = PCA(n_pc, random_state=seed).fit(np.vstack([Zo[rng.choice(len(Zo), min(4000, len(Zo)), False)],
                                                                Zx]))
        self.Zx = self.mpca.transform(Zx).astype(np.float32)
        d_self = np.sort(((self.Zx[:, None] - self.Zx[None]) ** 2).sum(-1), 1)[:, 1:16].mean(1)
        self.d_ref = float(np.median(d_self))                   # typical within-external neighbour distance
        self.ot_mass = float(P.sum())

    def cell_lfc(self, X, k=15):
        """Per-cell LFC (cells x genes, zeros where the gene is absent externally) and match quality in (0, 1]."""
        Z = self.mpca.transform((X[:, self.have][:, self.mcols] - self.own_ms[0]) / self.own_ms[1])
        Zt, Xt = gpu.t(Z), gpu.t(self.Zx)
        out = np.zeros((X.shape[0], len(self.genes)), np.float32)
        q = np.empty(X.shape[0], np.float32)
        L = gpu.t(self.lfc_e)
        hv = torch.as_tensor(np.where(self.have)[0], device=gpu.DEV)
        for s in range(0, X.shape[0], 2048):
            dist = torch.cdist(Zt[s:s + 2048], Xt).pow(2)
            dv, nn = dist.topk(k, largest=False)
            blk = L[nn.reshape(-1)].reshape(nn.shape[0], k, -1).mean(1)
            o = torch.zeros((blk.shape[0], len(self.genes)), device=gpu.DEV)
            o[:, hv] = blk
            out[s:s + 2048] = o.cpu().numpy()
            q[s:s + 2048] = torch.exp(-dv.mean(1) / (3 * self.d_ref)).cpu().numpy()
        return out, q
