"""Phase sensitivities of every element to the UAV pose error and to the
user displacement, computed EXACTLY by central finite differences of the
spherical path lengths (no far-field approximation), plus the weighted
dispersion matrix M of the paper (Section 3.2).
"""
from __future__ import annotations

import numpy as np

from .geometry import Scenario
from .channel import nominal_weights


def _phase(sc: Scenario, e=None, d=None) -> np.ndarray:
    dB, dU, _, _ = sc.path_lengths(e, d)
    return sc.nu * (dB + dU)


def uav_sensitivity(sc: Scenario, h_t: float = 1e-7, h_r: float = 1e-7) -> np.ndarray:
    """N x 6 matrix: d(phase_n)/d(e_i) at e = 0."""
    N = sc.Na ** 2
    J = np.zeros((N, 6))
    for i in range(6):
        h = h_t if i < 3 else h_r
        ep = np.zeros(6); ep[i] = h
        J[:, i] = (_phase(sc, e=ep) - _phase(sc, e=-ep)) / (2 * h)
    return J


def user_sensitivity(sc: Scenario, h: float = 1e-7) -> np.ndarray:
    """N x 3 matrix: d(phase_n)/d(user displacement) at d = 0."""
    N = sc.Na ** 2
    G = np.zeros((N, 3))
    for i in range(3):
        dp = np.zeros(3); dp[i] = h
        G[:, i] = (_phase(sc, d=dp) - _phase(sc, d=-dp)) / (2 * h)
    return G


def differential(J: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Remove the amplitude-weighted common phase: F = J - 1 w^T J."""
    return J - w @ J


def dispersion_matrix(F: np.ndarray, w: np.ndarray) -> np.ndarray:
    """M = sum_n w_n f_n f_n^T (the pose dispersion matrix of the paper)."""
    return (F * w[:, None]).T @ F


def weighted_projection_fraction(v: np.ndarray, basis: np.ndarray, w: np.ndarray) -> float:
    """Fraction of the w-weighted energy of the phase field v inside span(basis)."""
    Wh = np.sqrt(w)[:, None]
    Q, _ = np.linalg.qr(Wh * basis)
    x = np.sqrt(w) * v
    e = x @ x
    return float(np.sum((Q.T @ x) ** 2) / e) if e > 0 else 1.0


def setup(sc: Scenario):
    w = nominal_weights(sc)
    J = uav_sensitivity(sc)
    G = user_sensitivity(sc)
    F = differential(J, w)
    Fu = differential(G, w)
    M = dispersion_matrix(F, w)
    return w, F, Fu, M
