"""Exact spherical-wave channel of the RIS-reflected path and phase design.

The amplitude follows a two-hop free-space cascade with cosine element
patterns and molecular absorption exp(-kappa L / 2); it is used only to weight
elements, so its absolute level does not affect any of the normalised results.
"""
from __future__ import annotations

import numpy as np

from .geometry import Scenario


def amplitudes(sc: Scenario, dB, dU, r, pU) -> np.ndarray:
    R = sc.attitude()
    n = R[:, 2]
    cin = np.clip(((sc.pB - r) @ n) / dB, 0.0, None)
    cout = np.clip(((pU - r) @ n) / dU, 0.0, None)
    L = dB + dU
    return np.sqrt(cin * cout) / (dB * dU) * np.exp(-sc.kappa * L / 2.0)


def design_phases(sc: Scenario, bits: int | None = None) -> np.ndarray:
    """Focused configuration for the nominal geometry, optionally quantised."""
    dB, dU, _, _ = sc.path_lengths()
    L0 = dB + dU
    theta = np.mod(sc.nu * (L0 - L0.mean()), 2.0 * np.pi)
    if bits is not None:
        step = 2.0 * np.pi / 2 ** bits
        theta = np.mod(np.round(theta / step) * step, 2.0 * np.pi)
    return theta


def channel(sc: Scenario, theta: np.ndarray, e=None, d=None, pattern=None) -> complex:
    """Exact reflected channel h(e, d) for phase word theta.

    pattern: optional real +-1 per-element multiplier (difference probe).
    """
    dB, dU, r, pU = sc.path_lengths(e, d)
    A = amplitudes(sc, dB, dU, r, pU)
    p = 1.0 if pattern is None else pattern
    return np.sum(A * p * np.exp(1j * theta) * np.exp(-1j * sc.nu * (dB + dU)))


def nominal_weights(sc: Scenario) -> np.ndarray:
    dB, dU, r, pU = sc.path_lengths()
    A = amplitudes(sc, dB, dU, r, pU)
    return A / A.sum()
