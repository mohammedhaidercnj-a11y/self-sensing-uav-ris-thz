"""E16 - Beam pairs with a matched ratio inversion (revision 3).

E2f compared the probe with auxiliary beam pairs whose power ratio is inverted
with the Gaussian-beam formula c = artanh(r)/(2 mu delta). The RIS beam is not
Gaussian (sinc-like), so that inversion has a gain error of about +12 % near
focus and more at larger errors, which inflates the beam pair's dispersion.
E16 repeats E2f with the SAME measurements (same seeds, same draws) and inverts
the same powers a second time with the exact ratio of the nominal beam
(selfsense.abp.MatchedRatio). The probe, antipodal and Gaussian-ABP columns
therefore reproduce results/e2f_energy.csv exactly, and the matched columns
differ only in the inversion.

Usage: python e16_abp_matched.py      Output: results/e16_abp_matched.csv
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
from selfsense.abp import MatchedRatio                           # noqa: E402
import e3_tracking as e3                                          # noqa: E402

T = 20000
SCALES = (0.5, 0.75, 1.0, 1.5)
PRIOR_S = 0.02


def run(snr_db, K_db, seed):
    rng = np.random.default_rng(seed)                 # identical draw order to e2f_energy.run
    sc = Scenario(Na=24)
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    _, _, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    B = (P * w) @ G2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    tables = {s: [MatchedRatio(w, G2[:, i], s * delta[i]) for i in range(2)] for s in SCALES}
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
        c, ca, cm, cam = (np.zeros((T, 2)) for _ in range(4))
        for i in range(2):
            off = s * delta[i] * G2[:, i]
            pp, pm = np.abs(y(W + off)) ** 2, np.abs(y(W - off)) ** 2
            r1 = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
            c[:, i] = np.arctanh(r1) / (2 * mu[i] * s * delta[i])
            cm[:, i] = tables[s][i].invert((pp - pm) / (pp + pm))
            qp = np.abs((y(W + off) - y(W + off, -np.ones(W.shape[1]))) / 2) ** 2
            qm = np.abs((y(W - off) - y(W - off, -np.ones(W.shape[1]))) / 2) ** 2
            r2 = np.clip((qp - qm) / (qp + qm), -0.999, 0.999)
            ca[:, i] = np.arctanh(r2) / (2 * mu[i] * s * delta[i])
            cam[:, i] = tables[s][i].invert((qp - qm) / (qp + qm))
        out["abp", s] = (disp(c), 4)
        out["abp_anti", s] = (disp(ca), 8)
        out["abp_m", s] = (disp(cm), 4)
        out["abp_anti_m", s] = (disp(cam), 8)
    rho = 10 ** (snr_db / 10) * e3.SAMPLES
    return out, rho


def main():
    rows = []
    for j, (snr_db, K_db) in enumerate([(14.0, None), (0.0, None), (-5.0, None), (-10.0, None),
                                        (14.0, 5.0), (0.0, 5.0), (-5.0, 5.0)]):
        out, rho = run(snr_db, K_db, 5100 + j)          # same seeds as e2f_energy.py
        ref = out["three", 1.0][0] * 3 if K_db is None else out["anti", 1.0][0] * 6
        for (m, s), (S, n) in out.items():
            rows.append(dict(snr_db=snr_db, K_db=K_db, method=m, scale=s, slots=n, S=S,
                             S_times_slots=S * n, rel_energy=S * n / ref, pilot_snr_db=10 * np.log10(rho)))
        best = {m: min((v[0] * v[1] / ref, s) for (mm, s), v in out.items() if mm == m)
                for m in ("abp", "abp_m", "abp_anti", "abp_anti_m")}
        print(f"snr={snr_db} K={K_db} | " + " ".join(f"{m}={b[0]:.3f}@{b[1]}" for m, b in best.items()),
              flush=True)
    with open(e3.OUT / "e16_abp_matched.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
