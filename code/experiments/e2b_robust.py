"""E2b - Robust monopulse estimation for large prior errors.

For a linear phase ramp split by a sign probe, the two half-aperture sums have
equal magnitude and opposite mean phase +-beta, so
    y_k / y_0 = -j tan(beta_k),   beta_k = (B c)_k   (exact for a ramp).
The linear estimator uses z_k = -Im(y_k/y_0) ~ beta_k and saturates when
|beta| grows; the arctan estimator inverts tan() at no extra pilot cost.
A second pass (three more pilot slots around the corrected word) is also tested.

Cases: the ones where the linear estimator failed in E2, plus a small-error
control case. Same channel, noise model and motion law as E2.
Output: results/e2b_robust.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                                   # noqa: E402
from selfsense.channel import design_phases, channel                      # noqa: E402
from selfsense.sensitivity import setup                                   # noqa: E402
from selfsense.probes import dominant_basis, sign_probes, fisher_exact    # noqa: E402
import e2_duality as e2                                                    # noqa: E402

CASES = [(24, 0.02), (24, 0.05), (24, 0.10), (48, 0.02), (48, 0.05), (96, 0.02)]
METHODS = ["linear", "atan", "linear_2pass", "atan_2pass"]


def estimate(sc, theta, e, d, P, B, G2, sigma, rng, use_atan):
    noise = lambda: sigma * (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
    y0 = channel(sc, theta, e, d) + noise()
    yk = np.array([channel(sc, theta, e, d, pattern=p) + noise() for p in P])
    z = -np.imag(yk / y0)
    if use_atan:
        z = np.arctan(z)
    return G2 @ np.linalg.solve(B, z)


def run_case(Na, age, trials, rng):
    sc = Scenario(Na=Na)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    theta = design_phases(sc)
    kap = np.diag(V.T @ fisher_exact(sc, theta, P, e2.SNR_PILOT) @ V) / (e2.SNR_PILOT * ev)
    B = (P * w) @ G2
    L = np.linalg.cholesky(age * e2.Q)
    dB0, dU0, _, _ = sc.path_lengths()
    L0 = dB0 + dU0
    h0 = channel(sc, theta)
    sigma = abs(h0) / np.sqrt(e2.SNR_PILOT)
    u = (sc.pU - sc.q) / np.linalg.norm(sc.pU - sc.q)
    t1 = np.cross(u, [0, 0, 1.0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    res = {m: dict(S=[], g=[]) for m in METHODS}
    S_pre = []
    for _ in range(trials):
        e = L @ rng.standard_normal(6)
        ang = rng.uniform(0, 2 * np.pi)
        d = 1.4 * age * (np.cos(ang) * t1 + np.sin(ang) * t2)
        dB, dU, _, _ = sc.path_lengths(e, d)
        dphi = sc.nu * ((dB + dU) - L0)
        diff = dphi - w @ dphi
        S_pre.append(w @ diff ** 2)
        for m in METHODS:
            use_atan = m.startswith("atan")
            corr = estimate(sc, theta, e, d, P, B, G2, sigma, rng, use_atan)
            if m.endswith("2pass"):
                th1 = np.mod(theta + corr, 2 * np.pi)
                corr = corr + estimate(sc, th1, e, d, P, B, G2, sigma, rng, use_atan)
            r = diff - corr
            r -= w @ r
            res[m]["S"].append(w @ r ** 2)
            res[m]["g"].append(abs(channel(sc, np.mod(theta + corr, 2 * np.pi), e, d)) ** 2 / abs(h0) ** 2)
    rows = []
    bound = float(np.sum(1.0 / (kap * e2.SNR_PILOT)))
    for m in METHODS:
        S = np.array(res[m]["S"])
        g = np.array(res[m]["g"])
        rows.append(dict(Na=Na, age_ms=age * 1e3, method=m, trials=trials,
                         pilots=6 if m.endswith("2pass") else 3,
                         S_pre_mean=float(np.mean(S_pre)), S_post_mean=float(S.mean()),
                         S_post_p99=float(np.quantile(S, 0.99)), bound=bound,
                         ratio_to_bound=float(S.mean() / bound),
                         gain_mean=float(g.mean()), gain_p01=float(np.quantile(g, 0.01))))
    return rows


def main():
    rng = np.random.default_rng(20261209)
    rows = []
    for Na, age in CASES:
        r = run_case(Na, age, trials=1000 if Na < 96 else 500, rng=rng)
        rows += r
        print(f"Na={Na} age={age*1e3:.0f}ms S_pre={r[0]['S_pre_mean']:.4f}  " + "  ".join(
            f"{x['method']}: x{x['ratio_to_bound']:.2f} g01={x['gain_p01']:.3f}" for x in r), flush=True)
    with open(e2.OUT / "e2b_robust.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
