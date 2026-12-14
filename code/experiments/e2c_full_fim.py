"""E2c - Full Fisher information with probe coupling: bound versus estimator.

For each geometry we compute, on the 2-D subspace c (phase field G c):
  J      = V^T I V           full 2 x 2 FIM of the exact channel, complex gain
                             removed by the Schur complement (probes may couple)
  S_full = tr(diag(mu) J^-1) dispersion bound from the full FIM
  S_diag = sum_k mu_k / J_kk  the decoupled approximation of Theorem 2
  S_psi  = 2 / (kappa(psi) rho)  closed form for the ramp angle psi
  S_mc   = Monte Carlo dispersion of the arctan-monopulse estimator
           (and of its two-pass variant) for a small prior (5-ms state age,
           user at 1.4 m/s), i.e. in the regime where a bound applies.
Geometries: the reference one (N = 24, 48) and the three E7 placements with
the most oblique ramps (smallest kappa), plus one near-aligned E7 placement.
Output: results/e2c_full_fim.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                                # noqa: E402
from selfsense.channel import design_phases, channel                   # noqa: E402
from selfsense.sensitivity import setup                                # noqa: E402
from selfsense.probes import dominant_basis, sign_probes, fisher_exact # noqa: E402
import e2_duality as e2                                                 # noqa: E402
import e7_geometries as e7                                              # noqa: E402

AGE = 0.005
TRIALS = 1500


def kappa_psi(psi_deg):
    p = np.deg2rad(psi_deg) % (np.pi / 2)
    p = min(p, np.pi / 2 - p)
    a, b = np.cos(p), np.sin(p)
    return 6 * (a / 2 + b * b / (6 * a)) ** 2


def ramp_angle(sc, w, G2):
    rb = sc.body_positions()[:, :2]
    g = G2[:, 0] - w @ G2[:, 0]
    a, *_ = np.linalg.lstsq(rb, g, rcond=None)
    return float(np.degrees(np.arctan2(a[1], a[0])) % 90)


def mc(sc, w, F, ev, V, G2, rng):
    P = sign_probes(G2)
    B = (P * w) @ G2
    theta = design_phases(sc)
    L = np.linalg.cholesky(AGE * e2.Q)
    dB0, dU0, _, _ = sc.path_lengths()
    L0 = dB0 + dU0
    h0 = channel(sc, theta)
    sigma = abs(h0) / np.sqrt(e2.SNR_PILOT)
    u = (sc.pU - sc.q) / np.linalg.norm(sc.pU - sc.q)
    t1 = np.cross(u, [0, 0, 1.0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    noise = lambda: sigma * (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)

    def est(th, e, d):
        y0 = channel(sc, th, e, d) + noise()
        yk = np.array([channel(sc, th, e, d, pattern=p) + noise() for p in P])
        return G2 @ np.linalg.solve(B, np.arctan(-np.imag(yk / y0)))

    S1, S2 = [], []
    for _ in range(TRIALS):
        e = L @ rng.standard_normal(6)
        ang = rng.uniform(0, 2 * np.pi)
        d = 1.4 * AGE * (np.cos(ang) * t1 + np.sin(ang) * t2)
        dB, dU, _, _ = sc.path_lengths(e, d)
        dphi = sc.nu * ((dB + dU) - L0)
        diff = dphi - w @ dphi
        c1 = est(theta, e, d)
        c2 = c1 + est(np.mod(theta + c1, 2 * np.pi), e, d)
        for corr, S in ((c1, S1), (c2, S2)):
            r = diff - corr
            r -= w @ r
            S.append(w @ r ** 2)
    return float(np.mean(S1)), float(np.mean(S2))


def main():
    e7c = pd.read_csv(e2.OUT / "e7_geometries.csv").drop_duplicates("geom").set_index("geom")
    k = e7c[["kappa_1", "kappa_2"]].min(axis=1)
    pick = list(k.nsmallest(3).index) + [int((k - 1.5).abs().idxmin())]
    rng_geo = np.random.default_rng(777)
    scen = {}
    for g in range(int(max(pick)) + 1):            # replay the E7 draws in order
        sc, _ = e7.draw(rng_geo)
        if g in pick:
            scen[f"E7 #{g}"] = sc
    cases = [("reference", Scenario(Na=24)), ("reference", Scenario(Na=48))] + list(scen.items())
    rows = []
    rng = np.random.default_rng(4242)
    rho = e2.SNR_PILOT
    for name, sc in cases:
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        I = fisher_exact(sc, design_phases(sc), sign_probes(G2), rho)
        J = V.T @ I @ V
        Mc = np.diag(ev)
        S_full = float(np.trace(Mc @ np.linalg.inv(J)))
        S_diag = float(np.sum(ev / np.diag(J)))
        psi = ramp_angle(sc, w, G2)
        S_psi = 2.0 / (kappa_psi(psi) * rho)
        coupling = float(abs(J[0, 1]) / np.sqrt(J[0, 0] * J[1, 1]))
        s1, s2 = mc(sc, w, F, ev, V, G2, rng)
        row = dict(case=name, Na=sc.Na, psi_deg=psi, kappa_psi=kappa_psi(psi),
                   kappa_diag_1=float(J[0, 0] / (rho * ev[0])), kappa_diag_2=float(J[1, 1] / (rho * ev[1])),
                   fim_coupling=coupling, S_full=S_full, S_diag=S_diag, S_psi=S_psi,
                   S_mc_atan=s1, S_mc_atan_2pass=s2, mc_over_full=s1 / S_full)
        rows.append(row)
        print({k_: (round(v_, 6) if isinstance(v_, float) else v_) for k_, v_ in row.items()}, flush=True)
    with open(e2.OUT / "e2c_full_fim.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
