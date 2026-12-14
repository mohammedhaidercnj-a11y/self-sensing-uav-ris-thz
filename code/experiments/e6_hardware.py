"""E6 - Hardware limits: phase resolution and correction latency.

Same closed-loop simulator as E3 (diffusion pose model, user at speed v).
(a) b-bit RIS (b = 1, 2, 3, continuous): the loop keeps a continuous word
    internally and loads its b-bit quantization; the sign probes are exact pi
    flips on any b. Gains are reported against the continuous genie and
    against the b-bit genie (quantized focus on the true geometry).
    The power-only ABP baseline is run with the same quantization: its offset
    probe words must also be loaded with b bits.
(b) Latency: the correction computed from the pilots at time t is loaded at
    t + delay (delay = 0, 1, 2, 5 ms).
Output: results/e6_hardware.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                         # noqa: E402
from selfsense.sensitivity import setup                         # noqa: E402
from selfsense.probes import dominant_basis, sign_probes        # noqa: E402
import e3_tracking as e3                                         # noqa: E402


def quant(theta, bits):
    if bits is None:
        return theta
    step = 2 * np.pi / 2 ** bits
    return np.mod(np.round(theta / step) * step, 2 * np.pi)


def run(sc, v, trials, rng, bits=None, delay=0.0, tau=e3.TAU, method="proposed"):
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    B = (P * w) @ G2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    L0, A0 = bt.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
    href = abs(bt.h(bt.focus(L0), L0, A0)[0])
    sigma = href / np.sqrt(e3.SNR_PILOT)
    T = trials
    E, D = np.zeros((T, 6)), np.zeros((T, 3))
    ang = rng.uniform(0, 2 * np.pi, T)
    vel = v * np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=1)
    th_c = np.repeat(bt.focus(L0), T, axis=0)          # internal continuous word
    th_hw = quant(th_c, bits)                           # word loaded on the RIS
    pending = []                                        # (apply_step, correction)
    k_tau, k_del = int(round(tau / e3.DT)), int(round(delay / e3.DT))
    g_c, g_b = [], []
    noise = lambda: sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    for k in range(1, int(round(e3.HORIZON / e3.DT)) + 1):
        E = E + np.sqrt(e3.DT) * rng.standard_normal((T, 6)) @ e3.LQ.T
        D = D + vel * e3.DT
        L, A = bt.geometry(E, D)
        while pending and pending[0][0] <= k:
            th_c = np.mod(th_c + pending.pop(0)[1], 2 * np.pi)
            th_hw = quant(th_c, bits)
        if k % k_tau == 0:
            if method == "proposed":
                y0 = bt.h(th_hw, L, A) + noise()
                yk = np.stack([bt.h(th_hw, L, A, pattern=P[i]) + noise() for i in range(2)], axis=1)
                z = np.arctan(-np.imag(yk / y0[:, None]))
                corr = np.linalg.solve(B, z.T).T @ G2.T
            else:                                     # ABP: offset words, also quantized
                c_abp = np.zeros((T, 2))
                for i in range(2):
                    pp = np.abs(bt.h(quant(np.mod(th_c + delta[i] * G2[:, i], 2 * np.pi), bits), L, A) + noise()) ** 2
                    pm = np.abs(bt.h(quant(np.mod(th_c - delta[i] * G2[:, i], 2 * np.pi), bits), L, A) + noise()) ** 2
                    r = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                    c_abp[:, i] = np.arctanh(r) / (2 * mu[i] * delta[i])
                corr = c_abp @ G2.T
            if k_del == 0:
                th_c = np.mod(th_c + corr, 2 * np.pi)
                th_hw = quant(th_c, bits)
            else:
                pending.append((k + k_del, corr))
        h = np.abs(bt.h(th_hw, L, A)) ** 2
        g_c.append(h / A.sum(axis=1) ** 2)
        g_b.append(h / np.abs(bt.h(quant(bt.focus(L), bits), L, A)) ** 2)
    g_c, g_b = np.concatenate(g_c), np.concatenate(g_b)
    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    return dict(method=method, Na=sc.Na, v_mps=v, bits="cont" if bits is None else bits, delay_ms=delay * 1e3,
                trials=T, gain_vs_cont_mean=float(g_c.mean()), gain_vs_bbit_mean=float(g_b.mean()),
                gain_vs_bbit_p01=float(np.quantile(g_b, 0.01)), outage_vs_bbit=float(np.mean(g_b < thr)))


def main():
    rows = []
    for Na, trials in ((24, 200), (48, 100)):
        for v in (1.4, 5.0):
            for method in ("proposed", "abp"):
                for bits in (1, 2, 3, None):
                    r = run(Scenario(Na=Na), v, trials, np.random.default_rng(31 + Na), bits=bits, method=method)
                    rows.append(r)
                    print(r, flush=True)
            for dl in (1e-3, 2e-3, 5e-3):
                r = run(Scenario(Na=Na), v, trials, np.random.default_rng(31 + Na), delay=dl)
                rows.append(r)
                print(r, flush=True)
    with open(e3.OUT / "e6_hardware.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
