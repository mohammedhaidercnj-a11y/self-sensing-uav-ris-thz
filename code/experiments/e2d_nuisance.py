"""E2d - Fisher information with a path that bypasses the RIS, and the
switching threshold between the three-slot and the antipodal probes.

Measurement model for slot s with RIS word theta_s (focused word, its inverse
theta + pi, or a sign probe and its inverse):
    y_s = exp(j eps s) [ g h_s(c) + d exp(j eps_d s) ] + n_s,  n_s ~ CN(0, sigma^2)
c (2)   : coordinates of the phase error in span(G)       (wanted)
g       : complex gain of the RIS path                     (nuisance)
d       : complex amplitude of the non-RIS path            (nuisance)
eps     : common phase drift per slot (CFO + Doppler)      (nuisance)
eps_d   : extra drift of the non-RIS path (relative Doppler)(nuisance)
For each nuisance set we report kappa_eff,k = J_c,kk / (rho mu_k) after the
Schur complement, and the smallest eigenvalue ratio of the 2x2 information,
for the three-slot scheme (3 slots) and the antipodal scheme (6 slots).
Then the noise-free bias of the three-slot arctan estimator for a non-RIS
path K dB below the RIS path (random phase), its dispersion S_bias(K), and the
threshold K_th at which S_bias equals the post-sensing dispersion S_post.
Output: results/e2d_nuisance.csv, results/e2d_threshold.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                          # noqa: E402
from selfsense.channel import design_phases, channel             # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402

RHO = e3.SNR_PILOT
H = 1e-6


def scenarios():
    yield "reference N=24", Scenario(Na=24)
    yield "reference N=48", Scenario(Na=48)
    yield "vehicle N=96", Scenario(Na=96, pB=np.array([-20.0, 10.0, 10.0]),
                                   pU=np.array([5.0, 20.0, 1.5]), q=np.array([0.0, 0.0, 15.0]))


def words(theta, P, scheme):
    """List of (word, pattern) per slot."""
    if scheme == "three":
        return [(theta, None), (theta, P[0]), (theta, P[1])]
    return [(theta, None), (theta, -np.ones_like(P[0])),
            (theta, P[0]), (theta, -P[0]), (theta, P[1]), (theta, -P[1])]


def fim(sc, theta, G2, P, scheme, k_db, nuis, eps=0.0, eps_d=0.0):
    """Schur-complement information for c given the nuisance set."""
    slots = words(theta, P, scheme)
    h0 = channel(sc, theta)
    sigma2 = abs(h0) ** 2 / RHO
    d0 = 0.0 if k_db is None else abs(h0) * 10 ** (-k_db / 20) * np.exp(1j * 0.7)
    cols = []                                               # derivative of the mean for each parameter
    for s, (th, p) in enumerate(slots):
        rot = np.exp(1j * eps * s)
        hs = channel(sc, th, pattern=p)
        dc = [(channel(sc, th + H * G2[:, k], pattern=p) - channel(sc, th - H * G2[:, k], pattern=p)) / (2 * H)
              for k in range(2)]
        ds = d0 * np.exp(1j * eps_d * s)
        m = rot * (hs + ds)
        row = [rot * dc[0], rot * dc[1]]
        if "g" in nuis:
            row += [rot * hs, 1j * rot * hs]
        if "d" in nuis:
            row += [rot * np.exp(1j * eps_d * s), 1j * rot * np.exp(1j * eps_d * s)]
        if "eps" in nuis:
            row += [1j * s * m]
        if "eps_d" in nuis:
            row += [1j * s * rot * ds]
        cols.append(row)
    Dm = np.array(cols)                                     # slots x params
    I = 2.0 / sigma2 * np.real(Dm.conj().T @ Dm)
    A, B, C = I[:2, :2], I[:2, 2:], I[2:, 2:]
    if C.size:
        J = A - B @ np.linalg.pinv(C, rcond=1e-12) @ B.T
    else:
        J = A
    return J


def bias_disp(sc, theta, G2, P, B, mu, k_db, nphase=64):
    """Mean dispersion of the noise-free three-slot arctan estimate, c = 0."""
    h0 = channel(sc, theta)
    hk = np.array([channel(sc, theta, pattern=p) for p in P])
    out = []
    for ph in np.linspace(0, 2 * np.pi, nphase, endpoint=False):
        d = abs(h0) * 10 ** (-k_db / 20) * np.exp(1j * ph)
        z = np.arctan(-np.imag((hk + d) / (h0 + d)))
        z0 = np.arctan(-np.imag(hk / h0))
        c = np.linalg.solve(B, z - z0)
        out.append(float(mu @ c ** 2))
    return float(np.mean(out))


def main():
    rows, trows = [], []
    for name, sc in scenarios():
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        P = sign_probes(G2)
        B = (P * w) @ G2
        mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
        theta = design_phases(sc)
        cases = [("none", None, (), 0, 0),
                 ("gain", None, ("g",), 0, 0),
                 ("gain+path K=20", 20.0, ("g", "d"), 0, 0),
                 ("gain+path K=5", 5.0, ("g", "d"), 0, 0),
                 ("gain+path+drift K=10", 10.0, ("g", "d", "eps", "eps_d"), 2 * np.pi * 5e3 * 1e-6,
                  2 * np.pi * 3e4 * 1e-6)]
        for scheme in ("three", "antipodal"):
            for lab, k_db, nuis, eps, eps_d in cases:
                J = fim(sc, theta, G2, P, scheme, k_db, nuis, eps, eps_d)
                lam = np.linalg.eigvalsh(J)
                kap = np.diag(J) / (RHO * mu)
                S_post = float(np.trace(np.diag(mu) @ np.linalg.pinv(J)))
                row = dict(case=name, Na=sc.Na, scheme=scheme, nuisance=lab,
                           kappa_eff_1=float(kap[0]), kappa_eff_2=float(kap[1]),
                           kappa_per_slot=float(kap.mean() / (3 if scheme == "three" else 6)),
                           eig_ratio=float(lam.min() / lam.max()),
                           S_post_rho=S_post * RHO)
                rows.append(row)
                print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        # switching threshold
        kappa = 1.5 * sc.Na ** 2 / (sc.Na ** 2 - 1)
        S_post = 2.0 / (kappa * RHO)
        f = lambda k: np.log(bias_disp(sc, theta, G2, P, B, mu, k)) - np.log(S_post)
        k_th = brentq(f, 0.0, 80.0)
        Binv1 = np.linalg.solve(B, np.ones(2))
        k_th_cf = 10 * np.log10(float(mu @ Binv1 ** 2) * kappa * RHO / 4)
        for k_db in (40.0, 30.0, 20.0, 10.0, 5.0):
            trows.append(dict(case=name, Na=sc.Na, k_db=k_db, S_bias=bias_disp(sc, theta, G2, P, B, mu, k_db),
                              S_post=S_post, K_th_db=k_th, K_th_closed_db=k_th_cf))
        print(f"{name}: K_th = {k_th:.2f} dB (closed form {k_th_cf:.2f} dB)", flush=True)
    for fn, rr in (("e2d_nuisance.csv", rows), ("e2d_threshold.csv", trows)):
        with open(e3.OUT / fn, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rr[0]))
            wr.writeheader()
            wr.writerows(rr)


if __name__ == "__main__":
    main()
