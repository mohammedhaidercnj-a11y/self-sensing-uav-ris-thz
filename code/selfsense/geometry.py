"""Reference geometry of the UAV-mounted RIS link with a mobile user.

Conventions follow the authors' earlier work (ICCA 2026): a rigid planar
N_a x N_a panel with half-wavelength pitch, carried by a UAV at q with attitude R.
The UAV pose error is e = [dq; w] (translation, right-relative rotation vector),
and the user displacement is d (3 coordinates).  All lengths in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

C0 = 299_792_458.0


def skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def expm_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula for exp([w]_x)."""
    th = np.linalg.norm(w)
    if th < 1e-14:
        return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1.0 - np.cos(th)) * (k @ k)


@dataclass
class Scenario:
    fc: float = 300e9                      # carrier frequency [Hz]
    Na: int = 24                           # panel side (elements)
    pB: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 2.0]))
    pU: np.ndarray = field(default_factory=lambda: np.array([8.0, 0.0, 1.5]))
    q: np.ndarray = field(default_factory=lambda: np.array([4.0, 1.0, 5.0]))
    tilt_deg: float = 10.0                 # extra rotation about body y
    kappa: float = 1e-3                    # absorption [Np/m]

    @property
    def lam(self) -> float:
        return C0 / self.fc

    @property
    def nu(self) -> float:
        return 2.0 * np.pi / self.lam

    def attitude(self) -> np.ndarray:
        """Panel normal bisects the directions to BS and user, then tilted."""
        dB = (self.pB - self.q) / np.linalg.norm(self.pB - self.q)
        dU = (self.pU - self.q) / np.linalg.norm(self.pU - self.q)
        n = dB + dU
        n /= np.linalg.norm(n)
        x = np.cross([0.0, 1.0, 0.0], n)
        if np.linalg.norm(x) < 1e-9:
            x = np.array([1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        R0 = np.stack([x, y, n], axis=1)
        t = np.deg2rad(self.tilt_deg)
        Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        return R0 @ Ry

    def body_positions(self) -> np.ndarray:
        d = self.lam / 2.0
        g = (np.arange(self.Na) - (self.Na - 1) / 2.0) * d
        X, Y = np.meshgrid(g, g)
        return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)

    def aperture(self) -> float:
        return np.sqrt(2.0) * self.Na * self.lam / 2.0

    def fraunhofer(self) -> float:
        return 2.0 * self.aperture() ** 2 / self.lam

    def element_positions(self, e: np.ndarray | None = None) -> np.ndarray:
        """World positions of all elements under UAV pose error e (6,)."""
        R = self.attitude()
        rb = self.body_positions()
        if e is None:
            e = np.zeros(6)
        Rp = R @ expm_so3(e[3:])
        return self.q + e[:3] + rb @ Rp.T

    def path_lengths(self, e: np.ndarray | None = None, d: np.ndarray | None = None):
        """Exact two-hop lengths (BS-element, element-user) under errors e, d."""
        r = self.element_positions(e)
        pU = self.pU + (np.zeros(3) if d is None else d)
        dB = np.linalg.norm(r - self.pB, axis=1)
        dU = np.linalg.norm(r - pU, axis=1)
        return dB, dU, r, pU
