"""E2f - Accuracy per unit of pilot energy (revision).

One sensing round on the exact channel of the 24x24 pedestrian geometry, from a
random error c0 in the two ramp coordinates. Every estimator returns the
correction c_hat; the residual dispersion is S = sum_k mu_k (c0_k + c_hat_k)^2.
Because the schemes use different numbers of slots of equal energy, the figure of
merit is S times the number of slots, i.e. the dispersion each scheme would reach
with one slot's worth of pilot energy (inverse information per slot).

Schemes: three (3 slots), anti (antipodal probe, 6), abp (power beam pair, 4),
abp_anti (antipodal beam pair, 8); beam-pair offsets s * delta, delta = 1/sqrt(2 mu),
s in SCALES. Optional bypass path K dB below the RIS path, random phase per trial.
Usage: python e2f_energy.py   Output: results/e2f_energy.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                           # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402

T = 20000
SCALES = (0.5, 0.75, 1.0, 1.5)
PRIOR_S = 0.02                       # prior dispersion sum_k mu_k E c_k^2 (rad^2)


def run(snr_db, K_db, seed):
    rng = np.random.default_rng(seed)
    sc = Scenario(Na=24)
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    _, _, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    B = (P * w) @ G2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    L, A = bt.geometry(np.zeros((T, 6)), np.zeros((T, 3)))
    W0 = bt.focus(L)
    href = abs(bt.h(W0[:1], L[:1], A[:1])[0])
    sigma = href / np.sqrt(10 ** (snr_db / 10) * e3.SAMPLES)
    c0 = rng.standard_normal((T, 2)) * np.sqrt(PRIOR_S / (2 * mu))
    W = W0 + c0 @ G2.T
    ab = 0.0 if K_db is None else href * 10 ** (-K_db / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi, T))

    def y(theta, pattern=None):
        n = sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
        return bt.h(theta, L, A, pattern) + ab + n

    def disp(ch):
        e = c0 + ch
        return float(np.mean(e ** 2 @ mu))

    out = {}
    y0 = y(W)
    yk = np.stack([y(W, P[i]) for i in range(2)], axis=1)
    out["three", 1.0] = (disp(np.linalg.solve(B, np.arctan(-np.imag(yk / y0[:, None])).T).T), 3)
    d0 = (y(W) - y(W, -np.ones(W.shape[1]))) / 2
    dk = np.stack([(y(W, P[i]) - y(W, -P[i])) / 2 for i in range(2)], axis=1)
    out["anti", 1.0] = (disp(np.linalg.solve(B, np.arctan(-np.imag(dk / d0[:, None])).T).T), 6)
    for s in SCALES:
        c = np.zeros((T, 2))
        ca = np.zeros((T, 2))
        for i in range(2):
            off = s * delta[i] * G2[:, i]
            pp, pm = np.abs(y(W + off)) ** 2, np.abs(y(W - off)) ** 2
            rr = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
            c[:, i] = np.arctanh(rr) / (2 * mu[i] * s * delta[i])
            qp = np.abs((y(W + off) - y(W + off, -np.ones(W.shape[1]))) / 2) ** 2
            qm = np.abs((y(W - off) - y(W - off, -np.ones(W.shape[1]))) / 2) ** 2
            rr = np.clip((qp - qm) / (qp + qm), -0.999, 0.999)
            ca[:, i] = np.arctanh(rr) / (2 * mu[i] * s * delta[i])
        out["abp", s] = (disp(c), 4)
        out["abp_anti", s] = (disp(ca), 8)
    rho = 10 ** (snr_db / 10) * e3.SAMPLES
    return out, rho


def main():
    rows = []
    for j, (snr_db, K_db) in enumerate([(14.0, None), (0.0, None), (-5.0, None), (-10.0, None),
                                        (14.0, 5.0), (0.0, 5.0), (-5.0, 5.0)]):
        out, rho = run(snr_db, K_db, 5100 + j)
        ref = out["three", 1.0][0] * 3 if K_db is None else out["anti", 1.0][0] * 6
        for (m, s), (S, n) in out.items():
            rows.append(dict(snr_db=snr_db, K_db=K_db, method=m, scale=s, slots=n, S=S,
                             S_times_slots=S * n, rel_energy=S * n / ref, pilot_snr_db=10 * np.log10(rho)))
        best = {m: min((v[0] * v[1], s) for (mm, s), v in out.items() if mm == m) for m in ("abp", "abp_anti")}
        print(f"snr={snr_db} K={K_db} | three S*n={out['three', 1.0][0] * 3:.2e} anti={out['anti', 1.0][0] * 6:.2e} "
              f"abp best={best['abp'][0]:.2e}@{best['abp'][1]} abp_anti best={best['abp_anti'][0]:.2e}@{best['abp_anti'][1]}"
              f" | ref={ref:.2e}", flush=True)
    with open(e3.OUT / "e2f_energy.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
