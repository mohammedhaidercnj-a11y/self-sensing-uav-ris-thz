"""E3 - Closed-loop self-sensing versus baselines for a moving user.

Time-domain simulation on the EXACT spherical-wave channel.
Every trial: the UAV pose diffuses (Q per second, as in E1/E2) and the user
walks at constant speed v in a random horizontal direction for HORIZON s.
At every 1-ms step each scheme holds a phase word; its gain is measured
against the genie word that is focused on the true geometry.

Schemes (identical channel, noise and motion realisations):
  static     : word designed at t = 0 and never changed
  periodic   : full refresh with perfect CSI every T_REF s (cost N^2 pilot slots)
  user_only  : periodic refresh + perfect knowledge of the user trajectory
               (isolates the effect of platform jitter)
  sensor     : IMU attitude (sigma 0.1 deg, every step) + RTK-GNSS user position
               (sigma 2 cm, 10 Hz, constant-velocity extrapolation with the
               true velocity) -> word focused on the sensed geometry; no pilots
  periodic_X : the same refresh every X ms (5, 10, 20) - tuned-period baselines
  abp        : power-only auxiliary-beam-pair tracking every TAU s (4 slots)
  proposed   : self-sensing every TAU s: focused word + two one-bit sign
               probes (3 pilot slots, noisy), closed-form arctan-monopulse
               estimate (E2b), ramp correction; no full refresh at all
  genie      : perfect word at every step (upper bound, gain = 1)

Outputs: results/e3_tracking.csv (one row per scheme and speed)
"""
from __future__ import annotations

import csv
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfsense.geometry import Scenario, expm_so3                 # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402

OUT = ROOT.parent / "results"
OUT.mkdir(exist_ok=True)

SNR_FRESH_DB = 14.01
SNR_REF = 10 ** (SNR_FRESH_DB / 10)
SAMPLES = 100                       # samples per pilot slot (1 us at 100 MHz)
SNR_PILOT = SNR_REF * SAMPLES
T_SLOT = 1e-6                       # pilot slot duration [s]

DT = 1e-3                           # simulation step [s]
HORIZON = 0.5                       # trial length [s]
TAU = 5e-3                          # self-sensing interval [s]
T_REF = 50e-3                       # full-refresh period of the baselines [s]
OUTAGE_LOSS_DB = 1.0                # outage: gain more than 1 dB below genie
SIG_IMU = np.deg2rad(0.1)           # IMU attitude error (per axis, rad)
SIG_GNSS = 0.02                     # RTK-GNSS position error (per axis, m)
T_GNSS = 0.1                        # GNSS update period [s]

SD = np.r_[1e-4 * np.ones(3), np.deg2rad([1.0, 0.8, 0.5])]
XI = np.eye(6)
XI[0, 4] = XI[4, 0] = 0.25
XI[1, 3] = XI[3, 1] = -0.20
XI[2, 5] = XI[5, 2] = 0.15
Q = np.diag(SD) @ XI @ np.diag(SD)
LQ = np.linalg.cholesky(Q)


class Batch:
    """Vectorised exact channel for a batch of trials (T trials x N elements)."""

    def __init__(self, sc: Scenario):
        self.sc = sc
        self.R = sc.attitude()
        self.rb = sc.body_positions()
        self.n = self.R[:, 2]
        self.nu = sc.nu

    def geometry(self, E, D):
        """E: T x 6 pose errors, D: T x 3 user displacements -> (L, A)."""
        sc = self.sc
        T = E.shape[0]
        r = np.empty((T, self.rb.shape[0], 3))
        for i in range(T):
            Rp = self.R @ expm_so3(E[i, 3:])
            r[i] = sc.q + E[i, :3] + self.rb @ Rp.T
        pU = sc.pU + D                                     # T x 3
        vB = sc.pB - r
        vU = pU[:, None, :] - r
        dB = np.linalg.norm(vB, axis=2)
        dU = np.linalg.norm(vU, axis=2)
        cin = np.clip((vB @ self.n) / dB, 0.0, None)
        cout = np.clip((vU @ self.n) / dU, 0.0, None)
        L = dB + dU
        A = np.sqrt(cin * cout) / (dB * dU) * np.exp(-sc.kappa * L / 2.0)
        return L, A

    def h(self, theta, L, A, pattern=None):
        p = 1.0 if pattern is None else pattern
        return np.sum(A * p * np.exp(1j * (theta - self.nu * L)), axis=1)

    def focus(self, L):
        return np.mod(self.nu * (L - L.mean(axis=1, keepdims=True)), 2 * np.pi)


def ci_stats(g_steps, thr, rng_ci):
    """g_steps: steps x trials gains. Returns time-fraction outage with a 95%
    bootstrap CI over independent trials, and the fraction of trials with any
    outage with its exact (Clopper-Pearson) 95% upper bound."""
    from scipy.stats import beta
    per_trial = np.mean(g_steps < thr, axis=0)                 # trials
    T = per_trial.size
    boot = rng_ci.choice(per_trial, size=(1000, T), replace=True).mean(axis=1)
    k_any = int(np.sum(per_trial > 0))
    up_any = float(beta.ppf(0.975, k_any + 1, T - k_any)) if k_any < T else 1.0
    return dict(outage=float(per_trial.mean()),
                outage_ci_lo=float(np.quantile(boot, 0.025)),
                outage_ci_hi=float(np.quantile(boot, 0.975)),
                trials_with_outage=k_any, any_outage_ci_hi=up_any)


def run_speed(sc, v, trials, rng, tau=TAU, t_ref=T_REF, sig_imu=SIG_IMU, sig_gnss=SIG_GNSS,
              estimator="atan", snr_db=SNR_FRESH_DB, t_refs=(5e-3, 10e-3, 20e-3),
              with_abp=True, heading=None, with_ekf=False, ekf_qv=1.0, ekf_seed=None):
    """Closed-loop comparison. 'periodic' is the refresh with period t_ref
    (50 ms); 'periodic_<ms>' are the extra refresh periods in t_refs.
    'abp' is power-only auxiliary-beam-pair tracking (Zhu et al., 2017)
    adapted to the RIS: every tau, each axis is probed with the word offset by
    +-Delta along its ramp (4 pilot slots); c is estimated from the power
    ratio r = (P+ - P-)/(P+ + P-) = tanh(2 mu c Delta), Delta = 1/sqrt(2 mu).
    'ekf' (with_ekf=True) is the EKF-on-monopulse baseline (selfsense.ekf): the
    same three pilot slots every tau, filtered by a constant-velocity EKF whose
    velocity diffusion is ekf_qv times (user ramp rate)^2 per second; its pilot
    noise comes from a separate generator so the other schemes are unchanged."""
    snr_ref = 10 ** (snr_db / 10)
    snr_pilot = snr_ref * SAMPLES
    bt = Batch(sc)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)                                    # 2 x N
    B = (P * w) @ G2                                       # 2 x 2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    L0, A0 = bt.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
    href = abs(bt.h(bt.focus(L0), L0, A0)[0])
    sigma = href / np.sqrt(snr_pilot)                      # fixed noise floor

    T = trials
    E = np.zeros((T, 6))
    D = np.zeros((T, 3))
    ang = rng.uniform(0, 2 * np.pi, T)
    if heading is not None:                                # fixed direction (vehicle on a road)
        ang = np.full(T, float(heading))
    vel = v * np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=1)

    theta0 = np.repeat(bt.focus(L0), T, axis=0)
    per_names = [f"periodic_{int(round(x * 1e3))}" for x in t_refs]
    base = ["static", "periodic"] + per_names + ["user_only", "sensor"] + (["abp"] if with_abp else []) + ["proposed"]
    if with_ekf:
        base.append("ekf")
    th = {k: theta0.copy() for k in base}
    E_ref = E.copy()                                       # pose at last 50-ms refresh
    D_gnss = D.copy()                                      # last GNSS fix
    t_gnss = 0.0

    names = list(th) + ["genie"]
    gains = {k: [] for k in names}
    snrs = {k: [] for k in names}
    steps = int(round(HORIZON / DT))
    k_tau = int(round(tau / DT))
    k_ref = int(round(t_ref / DT))
    k_refs = [int(round(x / DT)) for x in t_refs]
    k_gnss = int(round(T_GNSS / DT))
    noise = lambda: sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    if with_ekf:
        from selfsense.ekf import MonoEKF, ramp_sensitivity
        rng_e = np.random.default_rng(ekf_seed)
        noise_e = lambda: sigma * (rng_e.standard_normal(T) + 1j * rng_e.standard_normal(T)) / np.sqrt(2)
        SEk, SDk = ramp_sensitivity(bt.geometry, bt.nu, bt.focus(L0)[0], P, B)
        Qc = SEk @ Q @ SEk.T
        vc = max(v, 0.5) * np.linalg.norm(SDk[:, :2], 2)          # ramp rate of the user
        ekf = MonoEKF(T, B, Qc, ekf_qv * vc ** 2, np.trace(Qc) * tau, vc ** 2)

    for k in range(1, steps + 1):
        t = k * DT
        E = E + np.sqrt(DT) * rng.standard_normal((T, 6)) @ LQ.T
        D = D + vel * DT
        L, A = bt.geometry(E, D)
        Ag = A.sum(axis=1)                                 # genie |h|

        # ---- updates that happen at this step (before the data is sent) ----
        if k % k_ref == 0:                                 # full refresh (perfect CSI)
            th["periodic"] = bt.focus(L)
            E_ref = E.copy()
        for nm, kr in zip(per_names, k_refs):
            if k % kr == 0:
                th[nm] = bt.focus(L)
        # user_only: pose frozen at last refresh, user known exactly
        Lu, _ = bt.geometry(E_ref, D)
        th["user_only"] = bt.focus(Lu)
        # sensor-aided: IMU every step, GNSS at 10 Hz + CV extrapolation
        if k % k_gnss == 0:
            D_gnss = D + sig_gnss * rng.standard_normal((T, 3))
            t_gnss = t
        E_hat = E.copy()
        E_hat[:, 3:] += sig_imu * rng.standard_normal((T, 3))
        E_hat[:, :3] = 0.0                                 # translation not sensed
        D_hat = D_gnss + vel * (t - t_gnss)
        Ls, _ = bt.geometry(E_hat, D_hat)
        th["sensor"] = bt.focus(Ls)
        if k % k_tau == 0:
            # proposed: three pilot slots, monopulse, ramp correction
            thp = th["proposed"]
            y0 = bt.h(thp, L, A) + noise()
            yk = np.stack([bt.h(thp, L, A, pattern=P[i]) + noise() for i in range(2)], axis=1)
            z = -np.imag(yk / y0[:, None])                 # T x 2
            if estimator == "atan":                       # exact for a ramp (E2b)
                z = np.arctan(z)
            c_hat = np.linalg.solve(B, z.T).T              # T x 2
            th["proposed"] = np.mod(thp + c_hat @ G2.T, 2 * np.pi)
            if with_abp:                                   # power-only ABP, 4 slots
                tha = th["abp"]
                c_abp = np.zeros((T, 2))
                for i in range(2):
                    pp = np.abs(bt.h(tha + delta[i] * G2[:, i], L, A) + noise()) ** 2
                    pm = np.abs(bt.h(tha - delta[i] * G2[:, i], L, A) + noise()) ** 2
                    r = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                    c_abp[:, i] = np.arctanh(r) / (2 * mu[i] * delta[i])
                th["abp"] = np.mod(tha + c_abp @ G2.T, 2 * np.pi)
            if with_ekf:                                   # EKF on the same three slots
                the = th["ekf"]
                y0e = bt.h(the, L, A) + noise_e()
                yke = np.stack([bt.h(the, L, A, pattern=P[i]) + noise_e() for i in range(2)], axis=1)
                ekf.predict(tau)
                ekf.update(y0e, yke, sigma)
                c_e = ekf.command(tau / 2)
                th["ekf"] = np.mod(the + c_e @ G2.T, 2 * np.pi)
                ekf.shift(c_e)

        for name in th:
            hh = np.abs(bt.h(th[name], L, A)) ** 2
            gains[name].append(hh / Ag ** 2)
            snrs[name].append(snr_ref * hh / href ** 2)
        gains["genie"].append(np.ones(T))
        snrs["genie"].append(snr_ref * Ag ** 2 / href ** 2)

    N = sc.Na ** 2
    overhead = {"static": 0.0, "genie": 0.0, "sensor": 0.0,
                "periodic": min(1.0, N * T_SLOT / t_ref), "user_only": min(1.0, N * T_SLOT / t_ref),
                "proposed": 3 * T_SLOT / tau, "abp": 4 * T_SLOT / tau, "ekf": 3 * T_SLOT / tau}
    for nm, x in zip(per_names, t_refs):
        overhead[nm] = min(1.0, N * T_SLOT / x)
    rows = []
    thr = 10 ** (-OUTAGE_LOSS_DB / 10)
    rng_ci = np.random.default_rng(1)
    for name in names:
        G = np.array(gains[name])                          # steps x trials
        s_ = np.array(snrs[name])
        se = (1 - overhead[name]) * np.mean(np.log2(1 + s_))
        row = dict(Na=sc.Na, v_mps=v, scheme=name, trials=T, snr_db=snr_db)
        row.update(ci_stats(G, thr, rng_ci))
        row.update(outage_05db=float(np.mean(G < 10 ** (-0.05))),
                   gain_mean=float(np.mean(G)),
                   gain_p01=float(np.quantile(G, 0.01)),
                   overhead=float(overhead[name]),
                   se_bps_hz=float(se))
        rows.append(row)
    return rows


def main():
    rng = np.random.default_rng(20261208)
    speeds = [0.0, 0.5, 1.4, 3.0, 5.0, 8.0]
    rows = []
    t0 = time.time()
    for Na, trials in ((24, 200), (48, 100)):
      for v in speeds:
        r = run_speed(Scenario(Na=Na), v, trials=trials, rng=rng)
        rows += r
        print(f"Na={Na} v={v:4.1f} m/s  " + "  ".join(
              f"{x['scheme']}: P1={x['outage']:.4f} P05={x['outage_05db']:.4f} g01={x['gain_p01']:.3f}"
              for x in r), f"[{time.time() - t0:.0f}s]", flush=True)
    with open(OUT / "e3_tracking.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
