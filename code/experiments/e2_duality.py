"""E2 - Sensing-reliability duality and aperture-independent coherence.

(a) Exact-channel Fisher information of two one-bit difference probes
    (plus the service word) versus kappa * SNR * M on the dominant subspace.
(b) Monte Carlo on the EXACT spherical channel: UAV jitter accumulated over
    20 ms plus a walking user (1.4 m/s, 20 ms), noisy probes, closed-form
    monopulse estimate, phase correction, and the residual differential-phase
    dispersion S_post, compared with the bound r / (kappa * SNR).
Outputs: results/e2_fisher.csv, results/e2_montecarlo.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfsense.geometry import Scenario                       # noqa: E402
from selfsense.channel import design_phases, channel          # noqa: E402
from selfsense.sensitivity import setup                       # noqa: E402
from selfsense.probes import dominant_basis, sign_probes, fisher_exact, monopulse_estimate  # noqa: E402

OUT = ROOT.parent / "results"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261208)

SNR_FRESH_DB = 14.01           # fresh SNR of the reference link [dB]
SAMPLES = 100                  # 1 us pilot at 100 MHz
SNR_PILOT = 10 ** (SNR_FRESH_DB / 10) * SAMPLES

# Reference diffusion (per second): 1e-4 m per position axis, (1, 0.8, 0.5) deg attitude
SD = np.r_[1e-4 * np.ones(3), np.deg2rad([1.0, 0.8, 0.5])]
XI = np.eye(6)
XI[0, 4] = XI[4, 0] = 0.25
XI[1, 3] = XI[3, 1] = -0.20
XI[2, 5] = XI[5, 2] = 0.15
Q = np.diag(SD) @ XI @ np.diag(SD)


def fisher_table(sizes):
    rows = []
    for Na in sizes:
        sc = Scenario(Na=Na)
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        P = sign_probes(G2)
        theta = design_phases(sc)
        I = fisher_exact(sc, theta, P, SNR_PILOT)
        ratio = np.diag(V.T @ I @ V) / (SNR_PILOT * ev)
        rows.append(dict(Na=Na, kappa_1=ratio[0], kappa_2=ratio[1],
                         eig_M_1=ev[0], eig_M_2=ev[1]))
        print(f"Na={Na:3d}  kappa = {ratio[0]:.4f}, {ratio[1]:.4f}")
    return rows


def monte_carlo(Na, age_s=0.02, v_user=1.4, trials=4000, bits=None):
    sc = Scenario(Na=Na)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    theta = design_phases(sc, bits)
    kap = np.diag(V.T @ fisher_exact(sc, theta, P, SNR_PILOT) @ V) / (SNR_PILOT * ev)
    B = (P * w) @ G2                                    # 2 x 2
    Sig = age_s * Q
    L = np.linalg.cholesky(Sig)
    dB0, dU0, _, _ = sc.path_lengths()
    L0 = dB0 + dU0
    h0 = channel(sc, theta)
    sigma = abs(h0) / np.sqrt(SNR_PILOT)
    # user moves transversally to the RIS-user line by v*age in a random direction
    u = (sc.pU - sc.q) / np.linalg.norm(sc.pU - sc.q)
    t1 = np.cross(u, [0, 0, 1.0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    S_pre, S_post, g_pre, g_post = [], [], [], []
    for _ in range(trials):
        e = L @ RNG.standard_normal(6)
        ang = RNG.uniform(0, 2 * np.pi)
        d = v_user * age_s * (np.cos(ang) * t1 + np.sin(ang) * t2)
        dB, dU, _, _ = sc.path_lengths(e, d)
        dphi = sc.nu * ((dB + dU) - L0)
        diff = dphi - w @ dphi
        S_pre.append(w @ diff ** 2)
        noise = lambda: sigma * (RNG.standard_normal() + 1j * RNG.standard_normal()) / np.sqrt(2)
        y0 = channel(sc, theta, e, d) + noise()
        yk = np.array([channel(sc, theta, e, d, pattern=p) + noise() for p in P])
        c_hat = monopulse_estimate(y0, yk, B)
        corr = G2 @ c_hat
        res = diff - corr
        res -= w @ res
        S_post.append(w @ res ** 2)
        g_pre.append(abs(channel(sc, theta, e, d)) ** 2 / abs(h0) ** 2)
        g_post.append(abs(channel(sc, np.mod(theta + corr, 2 * np.pi), e, d)) ** 2 / abs(h0) ** 2)
    return dict(Na=Na, age_ms=age_s * 1e3, v_user=v_user, trials=trials,
                bits="cont" if bits is None else bits,
                S_pre_mean=float(np.mean(S_pre)), S_post_mean=float(np.mean(S_post)),
                S_post_p99=float(np.quantile(S_post, 0.99)),
                kappa_min=float(kap.min()), bound=float(np.sum(1.0 / (kap * SNR_PILOT))),
                gain_pre_mean=float(np.mean(g_pre)), gain_post_mean=float(np.mean(g_post)),
                gain_post_p01=float(np.quantile(g_post, 0.01)))


def main():
    fis = fisher_table([16, 24, 48, 96])
    with open(OUT / "e2_fisher.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(fis[0])); wr.writeheader(); wr.writerows(fis)
    mc = []
    for Na in [16, 24, 48, 96]:
        r = monte_carlo(Na, trials=2000 if Na >= 96 else 4000)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        mc.append(r)
    for age in [0.005, 0.05, 0.1]:
        r = monte_carlo(24, age_s=age)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        mc.append(r)
    with open(OUT / "e2_montecarlo.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(mc[0])); wr.writeheader(); wr.writerows(mc)


if __name__ == "__main__":
    main()
