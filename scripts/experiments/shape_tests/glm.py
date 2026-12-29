"""Group t per parcel with shared covariates Z and optional per-parcel covariates C, for many group vectors.

Frisch-Waugh: everything is residualised on Z; per parcel, the per-parcel covariates are projected out too.
    Y : (n, parcels)          outcome
    G : (n, k)                group vectors (column 0 = real labels, others = permutations)
    Z : (n, q)                shared covariates incl. intercept
    C : (n, parcels, c)       per-parcel covariates, or None
Returns t : (k, parcels).
"""

import numpy as np


def _residualise(A, Z):
    return A - Z @ np.linalg.lstsq(Z, A, rcond=None)[0]


def group_t(Y, G, Z, C=None):
    n = len(Y)
    y = _residualise(Y, Z)                                    # (n, p)
    g = _residualise(G, Z)                                    # (n, k)
    gy = g.T @ y                                              # (k, p)
    gg = np.repeat((g * g).sum(0)[:, None], Y.shape[1], 1)    # (k, p)
    yy = (y * y).sum(0)                                       # (p,)
    df = n - Z.shape[1] - 1
    if C is not None:
        c = _residualise(C.reshape(n, -1), Z).reshape(C.shape).transpose(1, 0, 2)   # (p, n, c)
        U = np.linalg.qr(c)[0]                                                       # (p, n, c) orthonormal
        Uy = np.einsum('pnc,np->pc', U, y)
        Ug = np.einsum('pnc,nk->pck', U, g)
        gy -= np.einsum('pck,pc->kp', Ug, Uy)
        gg -= (Ug ** 2).sum(1).T
        yy = yy - (Uy ** 2).sum(1)
        df -= C.shape[2]
    beta = gy / gg
    residual = yy - beta * gy
    return beta / np.sqrt(np.maximum(residual, 1e-30) / df / gg)
