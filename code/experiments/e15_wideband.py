"""E15 - Wideband operation and beam squint (revision 3).

The vehicular pass of E11 (96x96 RIS, car at 30 m/s, tau = 1 ms, 0.5-ms step,
0.2-s trials) with a signal of bandwidth B around 300 GHz, sampled at M = 5
subcarriers f_m = f_c + B (m/4 - 1/2). The RIS word is frequency-flat (a
phase-shifting surface), so at f_m every element sees the extra phase
-(nu_m - nu_c) L_n: beam squint. Pilot slots span the band; the total pilot
energy per slot equals that of the narrow-band link (per-subcarrier noise
sigma sqrt(M)), so only the squint differs from E11.

Words compared (same motion and noise):
  flat genie : flat word focused on the true geometry at f_c (best a phase-only
               surface can do without tracking error; it still squints)
  wb         : self-sensing with band-combined ratios
               r_k = sum_m y_k(f_m) y_0(f_m)^* / sum_m |y_0(f_m)|^2
  nb         : self-sensing with a pilot at f_c only (same pilot energy)
Metrics: band-averaged gain relative to the flat genie (tracking loss; outage
if more than 1 dB below), squint loss of the flat genie relative to a
true-time-delay (per-subcarrier) focus, and the net SE averaged over the band.

Usage: python e15_wideband.py [i]   (i indexes B in BANDS)
Output: results/e15_wideband[_i].csv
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
from selfsense.geometry import C0                                 # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402
import e11_vehicle as e11                                         # noqa: E402

BANDS = (0.1e9, 1e9, 2e9, 5e9, 10e9)
M_SC = 5
T, HORIZON, DT, TAU, V = 30, 0.2, 0.5e-3, 1e-3, 30.0


def run(B, seed):
    sc = Scenario(Na=e11.NA, pB=e11.PB, pU=e11.PU, q=e11.Q)
    snr_db = e11.link_snr_db(sc)
    snr_ref = 10 ** (snr_db / 10)
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    _, _, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    Bm = (P * w) @ G2
    fm = sc.fc + B * (np.arange(M_SC) / (M_SC - 1) - 0.5)
    dnu = 2 * np.pi * (fm - sc.fc) / C0                           # nu_m - nu_c
    ic = M_SC // 2
    rng = np.random.default_rng(seed)
    L0, A0 = bt.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
    href = float(A0.sum())
    sig_nb = href / np.sqrt(snr_ref * e3.SAMPLES)
    sig_wb = sig_nb * np.sqrt(M_SC)
    E = np.zeros((T, 6)); D = np.zeros((T, 3))
    vel = np.tile([V, 0.0, 0.0], (T, 1))
    th0 = np.repeat(bt.focus(L0), T, axis=0)
    W = {"wb": th0.copy(), "nb": th0.copy()}
    gains = {k: [] for k in ("flat", "wb", "nb")}
    ses = {k: [] for k in ("ttd", "flat", "wb", "nb")}
    steps, k_tau = int(round(HORIZON / DT)), int(round(TAU / DT))

    def cn(s):
        return s * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)

    for k in range(1, steps + 1):
        E = E + np.sqrt(DT) * rng.standard_normal((T, 6)) @ e3.LQ.T
        D = D + vel * DT
        L, A = bt.geometry(E, D)
        Lc = L - L.mean(axis=1, keepdims=True)
        Ec = A * np.exp(-1j * sc.nu * Lc)                         # amplitude x carrier phase (common phase removed)
        dE = np.exp(-1j * dnu[:, None, None] * Lc[None])          # M x T x N squint factors

        def h(theta, pattern=None, sub=None):
            X = Ec * np.exp(1j * theta) * (1.0 if pattern is None else pattern)
            if sub is not None:
                return (X * dE[sub]).sum(axis=1)
            return np.einsum("tn,mtn->mt", X, dE)                 # M x T

        if k % k_tau == 0:
            th = W["wb"]
            y0 = h(th) + np.stack([cn(sig_wb) for _ in range(M_SC)])
            yk = [h(th, P[i]) + np.stack([cn(sig_wb) for _ in range(M_SC)]) for i in range(2)]
            num = np.stack([np.sum(yk[i] * np.conj(y0), axis=0) for i in range(2)], axis=1)
            z = np.arctan(-np.imag(num / np.sum(np.abs(y0) ** 2, axis=0)[:, None]))
            W["wb"] = th + np.linalg.solve(Bm, z.T).T @ G2.T
            th = W["nb"]
            y0 = h(th, sub=ic) + cn(sig_nb)
            yk = np.stack([h(th, P[i], sub=ic) + cn(sig_nb) for i in range(2)], axis=1)
            z = np.arctan(-np.imag(yk / y0[:, None]))
            W["nb"] = th + np.linalg.solve(Bm, z.T).T @ G2.T
        ttd = A.sum(axis=1) ** 2                                   # per-subcarrier focus
        g_flat = np.abs(np.einsum("tn,mtn->mt", A, dE)) ** 2       # flat genie (focused at f_c)
        ses["ttd"].append(np.log2(1 + snr_ref * ttd / href ** 2))
        ses["flat"].append(np.mean(np.log2(1 + snr_ref * g_flat / href ** 2), axis=0))
        gains["flat"].append(g_flat.mean(axis=0) / ttd)
        for m_ in ("wb", "nb"):
            g = np.abs(h(W[m_])) ** 2
            gains[m_].append(g.mean(axis=0) / g_flat.mean(axis=0))
            ses[m_].append(np.mean(np.log2(1 + snr_ref * g / href ** 2), axis=0))
    ov = 3 * e3.T_SLOT / TAU
    rows = []
    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    rng_ci = np.random.default_rng(1)
    for m_ in ("flat", "wb", "nb"):
        G = np.array(gains[m_])
        row = dict(B_GHz=B / 1e9, method=m_, trials=T, snr_db=snr_db,
                   mean_rel_gain_db=float(10 * np.log10(G.mean())),
                   worst1_db=float(-10 * np.log10(np.quantile(G, 0.01))))
        row.update(e3.ci_stats(G, thr, rng_ci))
        se = np.mean(np.array(ses[m_])) * (1 - (ov if m_ in ("wb", "nb") else 0.0))
        row.update(se_bps_hz=float(se), se_ttd=float(np.mean(np.array(ses["ttd"]))))
        rows.append(row)
    return rows


def main():
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = []
    for i, B in enumerate(BANDS):
        if only is not None and i != only:
            continue
        r = run(B, 1500 + i)
        rows += r
        s = {x["method"]: x for x in r}
        print(f"B={B/1e9:.1f} GHz | squint of flat genie: {s['flat']['mean_rel_gain_db']:.3f} dB "
              f"(worst1 {s['flat']['worst1_db']:.3f}) SE flat {s['flat']['se_bps_hz']:.3f} / TTD {s['flat']['se_ttd']:.3f} | "
              + " ".join(f"{m}: loss {-s[m]['mean_rel_gain_db']:.3f} dB worst1 {s[m]['worst1_db']:.3f} "
                         f"P1 {100*s[m]['outage']:.3f}% SE {s[m]['se_bps_hz']:.3f}" for m in ("wb", "nb")), flush=True)
    name = "e15_wideband" + ("" if only is None else f"_{only}") + ".csv"
    with open(e3.OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
