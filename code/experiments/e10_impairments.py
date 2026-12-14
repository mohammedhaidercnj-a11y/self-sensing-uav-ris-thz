"""E10 - Sensitivity to measurement impairments (48 x 48 RIS, user at 1.4 m/s).

Closed-loop simulator of E3 with the self-sensing loop, its antipodal
variant, and power-only ABP, under one impairment at a time:
  amp_db    element amplitude imbalance: each element's amplitude is scaled by
            10^(s X / 20), X ~ N(0, 1), fixed per trial (s in dB)
  phase_deg static element phase errors xi_n ~ N(0, s^2), fixed per trial
            (uncalibrated unit cells); the estimator does not know them
  cfo_hz    residual carrier-frequency offset at the receiver: pilot slot k
            (1 us apart) is rotated by 2 pi f k T_slot
  k_db      a path that does not pass through the RIS (multipath or direct
            leakage) with power K dB below the focused RIS path and a random
            phase at every sensing instant; it is common to all pilot slots
Methods:
  proposed  focused word + two sign probes (3 slots), arctan monopulse
  antipodal each word is followed by its inverse (all elements + pi); the
            differences (y+ - y-)/2 cancel any component that does not pass
            through the RIS (6 slots)
  abp       power-only auxiliary-beam pairs (4 slots)
  abp_anti  fair beam pairs: every pair word and its inverse, coherent
            half-difference, then power ratio (8 slots)
Additional impairment:
  cell      non-ideal one-bit unit cell: the flipped state has relative
            response alpha * exp(j (pi + Delta)) instead of -1 (cell = (alpha_db,
            Delta_deg)); applies to the probes and to the inverted words
  calib     with cell: the probe ratio at focus is measured once, from 10
            rounds right after the initial refresh (c = 0), and subtracted
Tracking loss is measured against a genie that knows the motion but has the
same hardware (same amplitude and phase errors), so the table isolates the
effect of the impairment on tracking. With k_db the data gain is that of the
RIS path, which is the part the loop controls.
Output: results/e10_impairments.csv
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

CONFIGS = ([dict()] + [dict(amp_db=x) for x in (1.0, 2.0, 3.0)]
           + [dict(phase_deg=x) for x in (10.0, 20.0, 30.0)]
           + [dict(cfo_hz=x) for x in (1e3, 1e4, 5e4)]
           + [dict(k_db=x) for x in (20.0, 10.0, 5.0)])
METHODS = ("proposed", "antipodal", "abp", "abp_anti")
CELL_CONFIGS = [dict(cell=(a, d), calib=cb) for a, d in ((1.0, 0.0), (0.0, 20.0), (1.0, 20.0), (2.0, 30.0))
                for cb in (False, True)]


def run(sc, v, trials, rng, method, amp_db=0.0, phase_deg=0.0, cfo_hz=0.0, k_db=None, tau=e3.TAU,
        cell=None, calib=False):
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
    T, Nel = trials, sc.Na ** 2
    gamp = 10 ** (amp_db * rng.standard_normal((T, Nel)) / 20)        # amplitude imbalance
    xi = np.deg2rad(phase_deg) * rng.standard_normal((T, Nel))        # element phase errors
    hd_amp = 0.0 if k_db is None else href * 10 ** (-k_db / 20)
    E, D = np.zeros((T, 6)), np.zeros((T, 3))
    ang = rng.uniform(0, 2 * np.pi, T)
    vel = v * np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=1)
    th = np.repeat(bt.focus(L0), T, axis=0)
    k_tau = int(round(tau / e3.DT))
    noise = lambda: sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    rot = lambda k: np.exp(1j * 2 * np.pi * cfo_hz * k * e3.T_SLOT)
    rng_c = np.random.default_rng(4242)                                # calibration noise, own generator
    noise_c = lambda: sigma * (rng_c.standard_normal(T) + 1j * rng_c.standard_normal(T)) / np.sqrt(2)
    flip = -1.0 if cell is None else -10 ** (-cell[0] / 20) * np.exp(1j * np.deg2rad(cell[1]))

    def pat(p):                                                       # +-1 pattern -> cell response
        return None if p is None else np.where(np.real(p) > 0, 1.0 + 0j, flip)

    def hw(theta, L, A, pattern=None):                                # RIS path with hardware errors
        return bt.h(theta + xi, L, A * gamp, pat(pattern))

    ones = np.ones(Nel)
    if calib:
        L0b, A0b = bt.geometry(np.zeros((T, 6)), np.zeros((T, 3)))
        acc = np.zeros((T, 2), complex)
        for _ in range(10):
            y0c = hw(th0 := np.repeat(bt.focus(L0), T, axis=0), L0b, A0b) + noise_c()
            acc += np.stack([(hw(th0, L0b, A0b, P[i]) + noise_c()) / y0c for i in range(2)], axis=1)
        off_t = acc / 10                                              # per trial (hardware differs)


    g_out = []
    for k in range(1, int(round(e3.HORIZON / e3.DT)) + 1):
        E = E + np.sqrt(e3.DT) * rng.standard_normal((T, 6)) @ e3.LQ.T
        D = D + vel * e3.DT
        L, A = bt.geometry(E, D)
        if k % k_tau == 0:
            hd = hd_amp * np.exp(1j * rng.uniform(0, 2 * np.pi, T))   # common non-RIS term
            if method == "abp_anti":
                c = np.zeros((T, 2))
                for i in range(2):
                    pw = []
                    for sgn in (1, -1):
                        thp = th + sgn * delta[i] * G2[:, i]
                        a_ = hw(thp, L, A) + hd + noise()
                        b_ = hw(thp, L, A, -ones) + hd + noise()
                        pw.append(np.abs((a_ - b_) / 2) ** 2)
                    r = np.clip((pw[0] - pw[1]) / (pw[0] + pw[1]), -0.999, 0.999)
                    c[:, i] = np.arctanh(r) / (2 * mu[i] * delta[i])
            elif method == "abp":
                c = np.zeros((T, 2))
                for i in range(2):
                    pp = np.abs(hw(th + delta[i] * G2[:, i], L, A) + hd + noise()) ** 2
                    pm = np.abs(hw(th - delta[i] * G2[:, i], L, A) + hd + noise()) ** 2
                    r = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                    c[:, i] = np.arctanh(r) / (2 * mu[i] * delta[i])
            else:
                if method == "proposed":
                    y0 = (hw(th, L, A) + hd + noise()) * rot(0)
                    yk = np.stack([(hw(th, L, A, P[i]) + hd + noise()) * rot(1 + i) for i in range(2)], axis=1)
                else:                                                  # antipodal pairs, 6 slots
                    y0 = ((hw(th, L, A) + hd + noise()) * rot(0)
                          - (hw(th, L, A, -ones) + hd + noise()) * rot(1)) / 2
                    yk = np.stack([((hw(th, L, A, P[i]) + hd + noise()) * rot(2 + 2 * i)
                                    - (hw(th, L, A, -P[i]) + hd + noise()) * rot(3 + 2 * i)) / 2
                                   for i in range(2)], axis=1)
                ratio = yk / y0[:, None]
                if calib and method == "proposed":
                    ratio = ratio - off_t                                  # remove the cell offset
                z = np.arctan(-np.imag(ratio))
                c = np.linalg.solve(B, z.T).T
            th = np.mod(th + c @ G2.T, 2 * np.pi)
        gnum = np.abs(hw(th, L, A)) ** 2
        gref = np.abs(hw(bt.focus(L), L, A)) ** 2                       # genie with same hardware
        g_out.append(gnum / gref)
    G = np.array(g_out)
    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    row = dict(method=method, Na=sc.Na, v_mps=v, amp_db=amp_db, phase_deg=phase_deg, cfo_hz=cfo_hz,
               k_db=np.nan if k_db is None else k_db, trials=T,
               cell_amp_db=np.nan if cell is None else cell[0], cell_deg=np.nan if cell is None else cell[1],
               calib=calib,
               loss_mean_db=float(-10 * np.log10(G.mean())),
               loss_p01_db=float(-10 * np.log10(max(np.quantile(G, 0.01), 1e-3))))
    row.update(e3.ci_stats(G, thr, np.random.default_rng(3)))
    return row


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "base"
    rows = []
    cfgs = {"base": CONFIGS, "kfair": [dict(k_db=x) for x in (20.0, 10.0, 5.0)], "cell": CELL_CONFIGS}[part]
    meths = {"base": METHODS, "kfair": ("abp_anti",), "cell": ("proposed", "antipodal", "abp", "abp_anti")}[part]
    for cfg in cfgs:
        for m in meths:
            if cfg.get("calib", False) and m != "proposed":
                continue
            r = run(Scenario(Na=48), 1.4, 100, np.random.default_rng(606), m, **cfg)
            rows.append(r)
            print(f"{cfg} {m:9s} loss={r['loss_mean_db']:.3f} dB  p01={r['loss_p01_db']:.2f} dB  P1={r['outage']:.4f}", flush=True)
    name = "e10_impairments.csv" if part == "base" else f"e10_{part}.csv"
    with open(e3.OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
