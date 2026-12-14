"""E14 - Rotor-rate attitude vibration, bounded (Ornstein-Uhlenbeck) jitter and a
hierarchical codebook baseline, in the pedestrian geometry of E3.

The motion model of E3 is a pose diffusion; a multirotor also vibrates at the rotor
and blade rates (tens to hundreds of Hz), faster than the sensing interval. Here the
attitude error is
    omega(t) = omega_diff(t) + a * sin(2 pi f t + phi),   phi ~ U(0, 2 pi) per axis,
on a 0.1-ms step, so that the vibration is resolved. Optionally the diffusion is
replaced by an Ornstein-Uhlenbeck process with the same short-term diffusion and
correlation time T_OU (bounded jitter).

Prediction (zero latency, error-free sensing): the loop samples the vibration at the
sensing instants and holds it for tau, so the vibration part of the residual has
mean dispersion
    S_vib = a^2 (1 - sinc(2 pi f tau)) * tr(M_rot),   sinc(x) = sin(x)/x,
against a^2/2 * tr(M_rot) if the vibration were left alone; M_rot is the rotation
block of the dispersion matrix M. The loop therefore helps for f tau < 0.30 and
doubles the vibration loss for f tau >> 1. A loop gain g < 1 (exponential smoothing
of the estimates) trades tracking speed for vibration rejection.

Schemes: proposed (3 slots, loop gain 1), proposed_g (loop gain G_LP), abp (4 slots),
hbt (hierarchical codebook search, 4 L slots), all every tau; genie.
Revision scheme 'harm' (rotor-aware feed-forward): the vibration frequency f is known
from the motor-speed telemetry of the flight controller. The same three-slot probe
round, taken at dithered instants (mean interval tau, uniform jitter of +-tau/2 so
that the vibration phase is not aliased), drives two loops on the measured residual
r_k in ramp coordinates: a slow loop  base += G_S r_k  and a harmonic loop
A += 2 G_H r_k exp(-j 2 pi f t_k) (complex amplitude per ramp axis). Between rounds
the controller updates the word every simulation step with base + Re{A exp(j 2 pi f t)}
in span(G); this needs no pilots, only the two complex amplitudes per round.
Usage: python e13_vibration.py [vib|ou|hbt|all]
Output: results/e13_<part>.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                           # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402

G_LP = 0.5
G_S, G_H = 0.5, 0.25
HBT_LEVELS, HBT_SPAN = 6, 2.0
SNR_ABS_DB = 10.0


def predicted_vib_loss_db(M, a, f, tau, gain=1.0):
    """Mean extra loss (dB) from the vibration, open loop and closed loop (gain 1)."""
    trM = np.trace(M[3:, 3:])
    x = 2 * np.pi * f * tau
    s_open = a ** 2 / 2 * trM
    s_loop = a ** 2 * (1 - np.sin(x) / x) * trM
    return -10 * np.log10(1 - s_open), -10 * np.log10(1 - s_loop)


def sim(sc, v, trials, seed, horizon, dt, tau, vib=None, t_ou=None,
        schemes=("proposed", "proposed_g", "abp", "hbt"), dither=False):
    rng = np.random.default_rng(seed)
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    B = (P * w) @ G2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    L0, A0 = bt.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
    href = abs(bt.h(bt.focus(L0), L0, A0)[0])
    snr_ref = 10 ** (e3.SNR_FRESH_DB / 10)
    sigma = href / np.sqrt(snr_ref * e3.SAMPLES)
    T = trials
    ang = rng.uniform(0, 2 * np.pi, T)
    vel = v * np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=1)
    ph = rng.uniform(0, 2 * np.pi, (T, 3))
    Ed = np.zeros((T, 6))
    D = np.zeros((T, 3))
    th = {s: np.repeat(bt.focus(L0), T, axis=0) for s in schemes}
    rngs = {s: np.random.default_rng(seed + 1000 * (i + 1)) for i, s in enumerate(schemes)}
    slots = {"proposed": 3, "proposed_g": 3, "abp": 4, "hbt": 4 * HBT_LEVELS, "harm": 3, "proposed_d": 3}
    base = {s: th[s].copy() for s in schemes if s == "harm"}
    Ah = np.zeros((T, 2), complex)
    rng_d = np.random.default_rng(seed + 99)
    next_d = k_tau_d = None
    gains = {s: [] for s in schemes}
    snrs = {s: [] for s in schemes + ("genie",)}
    k_tau = int(round(tau / dt))
    steps = int(round(horizon / dt))
    jit = max(1, k_tau // 2)
    next_d = k_tau + int(rng_d.integers(-jit, jit + 1))
    fvib = 0.0 if vib is None else vib[1]
    for k in range(1, steps + 1):
        t = k * dt
        dW = np.sqrt(dt) * rng.standard_normal((T, 6)) @ e3.LQ.T
        Ed = Ed + dW - (Ed * dt / t_ou if t_ou else 0.0)
        D = D + vel * dt
        E = Ed.copy()
        if vib is not None:
            a, f = vib
            E[:, 3:] += a * np.sin(2 * np.pi * f * t + ph)
        L, A = bt.geometry(E, D)
        Ag = A.sum(axis=1)
        if "harm" in schemes:                              # feed-forward word, every step
            th["harm"] = np.mod(base["harm"] + np.real(Ah * np.exp(1j * 2 * np.pi * fvib * t)) @ G2.T, 2 * np.pi)
        dith_now = k == next_d
        if dith_now:
            next_d = k + k_tau + int(rng_d.integers(-jit, jit + 1))
        if k % k_tau == 0 or dith_now:
            for s in schemes:
                is_d = s in ("harm", "proposed_d")
                if (is_d and not dith_now) or (not is_d and k % k_tau != 0):
                    continue
                r_ = rngs[s]
                nz = lambda: sigma * (r_.standard_normal(T) + 1j * r_.standard_normal(T)) / np.sqrt(2)
                W = th[s]
                if s in ("proposed", "proposed_g", "harm", "proposed_d"):
                    y0 = bt.h(W, L, A) + nz()
                    yk = np.stack([bt.h(W, L, A, pattern=P[i]) + nz() for i in range(2)], axis=1)
                    c = np.linalg.solve(B, np.arctan(-np.imag(yk / y0[:, None])).T).T
                    if s == "proposed_g":
                        c = G_LP * c
                    if s == "harm":
                        base["harm"] = np.mod(base["harm"] + G_S * c @ G2.T, 2 * np.pi)
                        Ah = Ah + 2 * G_H * c * np.exp(-1j * 2 * np.pi * fvib * t)
                        th["harm"] = np.mod(base["harm"] + np.real(Ah * np.exp(1j * 2 * np.pi * fvib * t)) @ G2.T,
                                            2 * np.pi)
                        continue
                elif s == "abp":
                    c = np.zeros((T, 2))
                    for i in range(2):
                        pp = np.abs(bt.h(W + delta[i] * G2[:, i], L, A) + nz()) ** 2
                        pm = np.abs(bt.h(W - delta[i] * G2[:, i], L, A) + nz()) ** 2
                        rr = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                        c[:, i] = np.arctanh(rr) / (2 * mu[i] * delta[i])
                else:                                         # hierarchical codebook search
                    c = np.zeros((T, 2))
                    for i in range(2):
                        half = HBT_SPAN * delta[i]
                        for _ in range(HBT_LEVELS):
                            half /= 2
                            pp = np.abs(bt.h(W + np.outer(c[:, i] + half, G2[:, i]), L, A) + nz()) ** 2
                            pm = np.abs(bt.h(W + np.outer(c[:, i] - half, G2[:, i]), L, A) + nz()) ** 2
                            c[:, i] += np.where(pp >= pm, half, -half)
                th[s] = np.mod(W + c @ G2.T, 2 * np.pi)
        for s in schemes:
            hh = np.abs(bt.h(th[s], L, A)) ** 2
            gains[s].append(hh / Ag ** 2)
            snrs[s].append(snr_ref * hh / href ** 2)
        snrs["genie"].append(snr_ref * Ag ** 2 / href ** 2)
    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    rng_ci = np.random.default_rng(1)
    rows = []
    for s in schemes + ("genie",):
        s_ = np.array(snrs[s])
        ov = 0.0 if s == "genie" else slots[s] * e3.T_SLOT / tau
        row = dict(Na=sc.Na, v=v, scheme=s, trials=T, tau_ms=tau * 1e3,
                   vib_deg=0.0 if vib is None else float(np.rad2deg(vib[0])),
                   vib_hz=0.0 if vib is None else vib[1], t_ou=t_ou or 0.0,
                   overhead=ov, se=float((1 - ov) * np.mean(np.log2(1 + s_))),
                   outage_abs=float(np.mean(s_ < 10 ** (SNR_ABS_DB / 10))))
        if s != "genie":
            G = np.array(gains[s])
            w1 = -10 * np.log10(np.maximum(np.quantile(G, 0.01, axis=0), 1e-3))
            row.update(loss_mean_db=float(-10 * np.log10(G.mean())), worst1_max_db=float(w1.max()),
                       worst1_median_db=float(np.median(w1)))
            row.update(e3.ci_stats(G, thr, rng_ci))
        if vib is not None:
            po, pl = predicted_vib_loss_db(M, vib[0], vib[1], tau)
            row.update(pred_open_db=po, pred_loop_db=pl)
        rows.append(row)
    return rows


def configs(part):
    out = []
    if part in ("vib", "all"):
        for Na in (24, 48):
            for a_deg in (0.05, 0.1, 0.2):
                for f in (50.0, 100.0, 200.0):
                    out.append(dict(Na=Na, v=1.4, vib=(np.deg2rad(a_deg), f), tau=5e-3))
            out.append(dict(Na=Na, v=1.4, vib=(np.deg2rad(0.1), 100.0), tau=1e-3))
            out.append(dict(Na=Na, v=1.4, vib=None, tau=5e-3))
    if part in ("ou", "all"):
        for Na in (24, 48):
            out.append(dict(Na=Na, v=1.4, vib=None, tau=5e-3, t_ou=0.2))
    if part == "harm":                                     # revision: rotor-aware feed-forward
        for Na, a_deg in ((24, 0.2), (48, 0.1), (48, 0.2)):
            for f in (100.0, 200.0):
                out.append(dict(Na=Na, v=1.4, vib=(np.deg2rad(a_deg), f), tau=5e-3, horizon=0.4,
                                schemes=("proposed", "proposed_d", "harm")))
        out.append(dict(Na=48, v=1.4, vib=None, tau=5e-3, horizon=0.4, schemes=("proposed", "proposed_d", "harm")))
    if part in ("hbt", "all"):
        for Na in (24, 48):
            for v in (1.4, 5.0):
                out.append(dict(Na=Na, v=v, vib=None, tau=5e-3, horizon=0.5, dt=1e-3, trials=100))
    return out


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    rows = []
    t0 = time.time()
    for i, c in enumerate(configs(part)):
        sc = Scenario(Na=c["Na"])
        r = sim(sc, c["v"], c.get("trials", 40), 1400 + 11 * i, c.get("horizon", 0.2), c.get("dt", 1e-4),
                c["tau"], c.get("vib"), c.get("t_ou"),
                **({"schemes": c["schemes"]} if "schemes" in c else {}))
        rows += r
        print(f"[{part}] {i} " + " ".join(f"{k}={v}" for k, v in c.items()) + " | " + "  ".join(
            f"{x['scheme']}: out={100 * x.get('outage', 0):.2f}% L={x.get('loss_mean_db', 0):.3f} "
            f"pred={x.get('pred_loop_db', float('nan')):.3f}/{x.get('pred_open_db', float('nan')):.3f}"
            for x in r) + f" [{time.time() - t0:.0f}s]", flush=True)
        keys = []
        for x in rows:
            for kk in x:
                if kk not in keys:
                    keys.append(kk)
        with open(e3.OUT / f"e13_{part}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
