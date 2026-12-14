"""Auxiliary-beam-pair (ABP) ratio inversion matched to the actual RIS beam.

The power-only beam pair of E3/E12 estimates a ramp coordinate c from the power
ratio r = (P+ - P-)/(P+ + P-) of two words offset by +-delta along the ramp g.
The classical ABP inversion c = artanh(r)/(2 mu delta) assumes a Gaussian beam,
|sum_n w_n exp(j u g_n)|^2 = exp(-mu u^2). The beam of a uniform-amplitude
aperture is sinc-like, not Gaussian, so this inversion is biased away from c = 0.

The matched inversion below tabulates the exact ratio of the nominal beam,
    r(c) = (P(delta - c) - P(delta + c)) / (P(delta - c) + P(delta + c)),
    P(u) = |sum_n w_n exp(j u (g_n - g_bar))|^2,
on its monotone branch around c = 0 and inverts it by interpolation.
"""
from __future__ import annotations

import numpy as np


def beam_power(w: np.ndarray, g: np.ndarray, u: np.ndarray, chunk: int = 128) -> np.ndarray:
    """P(u) = |sum_n w_n exp(j u (g_n - g_bar))|^2 for a vector of offsets u."""
    gt = g - w @ g
    u = np.atleast_1d(np.asarray(u, dtype=float))
    out = np.empty(u.size)
    for i in range(0, u.size, chunk):
        out[i:i + chunk] = np.abs(np.exp(1j * np.outer(u[i:i + chunk], gt)) @ w) ** 2
    return out


class MatchedRatio:
    """Exact ratio table r(c) of one ramp direction and its inverse."""

    def __init__(self, w: np.ndarray, g: np.ndarray, delta: float, n: int = 1201, span: float = 3.0):
        c = np.linspace(0.0, span * delta, n)
        pp = beam_power(w, g, delta - c)
        pm = beam_power(w, g, delta + c)
        r = (pp - pm) / (pp + pm)
        stop = np.argmax(np.diff(r) <= 0) if np.any(np.diff(r) <= 0) else r.size - 1
        c, r = c[:stop + 1], r[:stop + 1]            # monotone branch, r(0) = 0
        self.c = np.concatenate([-c[:0:-1], c])
        self.r = np.concatenate([-r[:0:-1], r])
        self.r_max = float(r[-1])

    def invert(self, rr: np.ndarray) -> np.ndarray:
        return np.interp(rr, self.r, self.c)
