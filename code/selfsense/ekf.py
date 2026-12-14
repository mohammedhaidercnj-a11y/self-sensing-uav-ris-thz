"""Extended Kalman filter on the monopulse probe ratios (EKF-on-monopulse baseline).

The tracker in the spirit of monopulse + EKF beam trackers for UAV links (Song and
Ko, IEEE TVT 2021), transplanted to the RIS ramp subspace so that it consumes
exactly the same three pilot slots as the closed-form self-sensing round.

State per trial: x = [c1, c2, v1, v2], the residual ramp error of the current word
(coordinates on span(G)) and its rate. Corrections that are applied to the word
are subtracted from c (shift). Constant-velocity model:
    c(t+dt) = c(t) + v dt + w_c,   v(t+dt) = v(t) + w_v,
    cov(w_c) = Qc dt + qv dt^3/3,  cov(w_v) = qv dt,  cross qv dt^2/2,
where Qc is the platform-jitter diffusion mapped into ramp coordinates (known to
the BS, as in the paper's motion model) and qv is the tuned velocity diffusion.
Measurement: m = -Im(y_k / y_0) = tan(B c) + n, with the noise variance of the
ratio, (1 + |y_k/y_0|^2) / (2 rho_eff), rho_eff = |y_0|^2/sigma^2 - 1 per round.
"""
from __future__ import annotations

import numpy as np


class MonoEKF:
    def __init__(self, T, B, Qc, qv, p0c, p0v):
        self.B = np.asarray(B, float)
        self.Qc = np.asarray(Qc, float)
        self.qv = float(qv)
        self.x = np.zeros((T, 4))
        P0 = np.diag([p0c, p0c, p0v, p0v])
        self.P = np.repeat(P0[None], T, axis=0)

    def shift(self, c):
        """A correction c (T x 2) was applied to the word: the residual drops by c."""
        self.x[:, :2] -= c

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = np.zeros((4, 4))
        I2 = np.eye(2)
        Q[:2, :2] = self.Qc * dt + self.qv * dt ** 3 / 3 * I2
        Q[:2, 2:] = Q[2:, :2] = self.qv * dt ** 2 / 2 * I2
        Q[2:, 2:] = self.qv * dt * I2
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q

    def update(self, y0, yk, sigma):
        T = y0.shape[0]
        ratio = yk / y0[:, None]                                    # T x 2
        m = -np.imag(ratio)
        rho = np.maximum(np.abs(y0) ** 2 / sigma ** 2 - 1.0, 1.0)
        Rd = (1.0 + np.abs(ratio) ** 2) / (2.0 * rho[:, None])     # T x 2
        z = np.clip(self.x[:, :2] @ self.B.T, -1.3, 1.3)
        hx = np.tan(z)
        Hc = (1.0 / np.cos(z) ** 2)[:, :, None] * self.B[None]      # T x 2 x 2
        H = np.concatenate([Hc, np.zeros((T, 2, 2))], axis=2)       # T x 2 x 4
        Ht = np.transpose(H, (0, 2, 1))
        S = H @ self.P @ Ht
        S[:, 0, 0] += Rd[:, 0]
        S[:, 1, 1] += Rd[:, 1]
        K = self.P @ Ht @ np.linalg.inv(S)                          # T x 4 x 2
        innov = m - hx
        self.x = self.x + np.einsum("tij,tj->ti", K, innov)
        IKH = np.eye(4)[None] - K @ H
        R = np.zeros((T, 2, 2))
        R[:, 0, 0], R[:, 1, 1] = Rd[:, 0], Rd[:, 1]
        self.P = IKH @ self.P @ np.transpose(IKH, (0, 2, 1)) + K @ R @ np.transpose(K, (0, 2, 1))

    def command(self, lookahead):
        """Correction to send: the residual predicted at the time it takes effect."""
        return self.x[:, :2] + self.x[:, 2:] * lookahead


def ramp_sensitivity(geometry, nu, theta0, P, B, eps_e=1e-5, eps_d=1e-4):
    """Noise-free probe estimate of the ramp error per unit pose error (2 x 6) and
    per unit user displacement (2 x 3), by central differences around the nominal
    geometry with the word theta0 focused on it. geometry(E, D) returns (L, A, ...)
    for 1 x 6 pose errors E and 1 x 3 displacements D."""
    def c_of(E, D):
        L, A = geometry(E, D)[:2]
        X = A[0] * np.exp(1j * (theta0 - nu * L[0]))
        h0 = X.sum()
        hk = np.array([(X * P[i]).sum() for i in range(2)])
        return np.linalg.solve(B, np.arctan(-np.imag(hk / h0)))
    SE = np.zeros((2, 6))
    SD = np.zeros((2, 3))
    z6, z3 = np.zeros((1, 6)), np.zeros((1, 3))
    for j in range(6):
        e = z6.copy(); e[0, j] = eps_e
        SE[:, j] = (c_of(e, z3) - c_of(-e, z3)) / (2 * eps_e)
    for j in range(3):
        d = z3.copy(); d[0, j] = eps_d
        SD[:, j] = (c_of(z6, d) - c_of(z6, -d)) / (2 * eps_d)
    return SE, SD
