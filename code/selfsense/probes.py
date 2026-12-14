"""Self-sensing with one-bit difference probes.

A probe multiplies the focused word element-wise by p_n in {+1, -1}
(a pi flip of half of the aperture), which any one-bit RIS can apply.
The sum probe (all +1) is the service configuration itself.
"""
from __future__ import annotations

import numpy as np

from .geometry import Scenario
from .channel import channel


def dominant_basis(F: np.ndarray, w: np.ndarray, M: np.ndarray, r: int = 2):
    """Top-r eigenvectors of M and the corresponding per-element phase fields."""
    ev, V = np.linalg.eigh(M)
    order = np.argsort(ev)[::-1]
    ev, V = ev[order], V[:, order]
    return ev[:r], V[:, :r], F @ V[:, :r]


def sign_probes(Gfield: np.ndarray) -> np.ndarray:
    """One sign probe per dominant phase field: p_k = sign(g_k)."""
    P = np.sign(Gfield)
    P[P == 0] = 1.0
    return P.T                                    # r x N


def fisher_exact(sc: Scenario, theta, probes, snr_pilot: float,
                 include_sum: bool = True, h: float = 1e-7) -> np.ndarray:
    """Fisher information for e (6) from exact-channel probe outputs, with the
    unknown complex path gain as nuisance (Schur complement).

    snr_pilot: |h_fresh|^2 / sigma^2 accumulated over one probe (all samples).
    """
    pats = ([None] if include_sum else []) + list(probes)
    h0 = channel(sc, theta)
    sigma2 = abs(h0) ** 2 / snr_pilot
    Jall = []
    for p in pats:
        hp = channel(sc, theta, pattern=p)
        grads = []
        for i in range(6):
            ep = np.zeros(6); ep[i] = h
            grads.append((channel(sc, theta, e=ep, pattern=p)
                          - channel(sc, theta, e=-ep, pattern=p)) / (2 * h))
        Jall.append(np.concatenate([grads, [hp, 1j * hp]]))
    I = np.zeros((8, 8))
    for g in Jall:
        g = np.asarray(g)
        I += 2.0 / sigma2 * np.real(np.outer(g.conj(), g))
    A, B, C = I[:6, :6], I[:6, 6:], I[6:, 6:]
    return A - B @ np.linalg.pinv(C) @ B.T


def monopulse_estimate(y0: complex, yk: np.ndarray, Bmat: np.ndarray) -> np.ndarray:
    """Closed-form estimate of the dominant coordinates c from probe ratios.

    Linearised: y_k / y_0 = s_k - j (B c)_k with s_k = sum w p_k (known).
    """
    z = -np.imag(yk / y0)
    return np.linalg.solve(Bmat, z)
