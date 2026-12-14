"""E12 - Integrated vehicular test: adaptive probing under all impairments at once.

Geometry of E11: 96 x 96 RIS on a UAV hovering at 15 m, BS mast at (-20, 10, 10) m,
car roof antenna at 1.5 m driving along +x, 20 m from the UAV's ground track.
Sensing interval from Proposition 3 for each speed (tau = 1.5, 1, 1 ms), 0.5-ms
step. Every trial starts from a full refresh with perfect CSI of the actual
hardware; the genie keeps perfect CSI at every step (elementwise optimum of the
actual cascaded channel, including the hardware errors).

Impairments of the base configuration (all on at once):
  element amplitude imbalance 1 dB rms, element phase error 10 deg rms (fixed per trial)
  oscillator offset 5 kHz plus the Doppler shift of every path from the car's velocity;
  slot s of a round is rotated by exp(j 2 pi f s T_p) for each path
  control latency: a correction is applied lat steps after it is computed (1 step = 0.5 ms);
  when the latency exceeds tau, the BS subtracts the corrections still in flight
  (inflight=True), otherwise the same error would be corrected twice
  paths that bypass the RIS: 'direct' (BS-car line of sight), 'multi' (line of sight,
  ground and wall reflections from image sources), 'diffuse' (8 scatterers with random
  Doppler up to v/lambda, changing inside a round); total power K dB below the RIS path
Optional stress settings: bypass path switched on at t_on; extra relative Doppler of
the bypass path; a ground bounce of the RIS beam itself (RIS-dependent, image user);
blockage of the RIS path (att dB for dur s).

Methods (same sensing instants, per-slot SNR and motion; independent noise):
  three            focused word + two sign probes, 3 slots
  three_x2         the three-slot round sent twice and averaged, 6 slots (equal energy
                   and time to the antipodal round)
  antipodal        every word and its inverse, half-differences, 6 slots
  adaptive         Algorithm 1: residual test + antipodal check every M rounds
  adaptive_nores   Algorithm 1 without the residual test (periodic checks only)
  adaptive_nocheck Algorithm 1 without the periodic checks (residual test only)
  abp              power-only beam pairs, 4 slots
  abp_anti         fair beam pairs: every pair word and its inverse, coherent half-difference
                   then power, 8 slots (removes a bypass path exactly as the antipodal round)
  abp_m, abp_anti_m the same two beam pairs with the ratio inverted on the exact beam of the
                   RIS (selfsense.abp.MatchedRatio) instead of the Gaussian-beam artanh formula;
                   own pilot-noise generator (seed + 900000), part 'matched' (revision 3)
  (cfg abp_scale scales the pair offset delta of all ABP variants)
References: genie (perfect CSI, no pilots) and no_ris (bypass paths only).
Net spectral efficiency: (1 - pilot time / elapsed time) * mean log2(1 + SNR) of the
data; the control link and the processing time are not charged.

Usage: python e12_integrated.py [main|sweeps|latency|stress|reappear|reappear2|design|design2|all|rev|fair|matched|abpdelta] [i]
Output: results/e12_<part>.csv and results/e12_<part>_trials.npz
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario, expm_so3                # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402
import e11_vehicle as e11                                         # noqa: E402

METHODS = ("three", "three_x2", "antipodal", "adaptive", "adaptive_nores", "adaptive_nocheck", "abp")
SLOTS = {"three": 3, "three_x2": 6, "antipodal": 6, "abp": 4, "abp_anti": 8, "abp_m": 4, "abp_anti_m": 8}
M_CHECK, GAMMA = 20, 5.0
HBT_LEVELS, HBT_SPAN = 6, 2.0        # hierarchical search: 6 levels per axis, first offsets +-delta
SNR_ABS_DB = 10.0                    # absolute outage: data SNR below 10 dB
DT = 0.5e-3
BASE = dict(v=30.0, K=10.0, paths="direct", cfo=5e3, amp_db=1.0, phase_deg=10.0, lat=1,
            extra_fd=0.0, t_on=None, bounce_db=None, block=None, inflight=True,
            gamma=GAMMA, M=M_CHECK)
Y_WALL = 28.0


class Fast:
    def __init__(self, sc):
        self.sc = sc
        self.R = sc.attitude()
        self.rb = sc.body_positions()
        self.n = self.R[:, 2]
        w, F, Fu, M = setup(sc)
        self.w = w
        ev, V, self.G2 = dominant_basis(F, w, M, 2)
        self.P = sign_probes(self.G2)
        self.B = (self.P * w) @ self.G2
        self.mu = np.array([w @ (self.G2[:, k] - w @ self.G2[:, k]) ** 2 for k in range(2)])
        self.delta = 1.0 / np.sqrt(2 * self.mu)
        self.Eabp = [[np.exp(1j * s * self.delta[i] * self.G2[:, i]) for s in (1, -1)] for i in range(2)]
        L0, A0, _ = self.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
        self.href = float(A0.sum())                              # focused, ideal hardware
        th0 = np.mod(sc.nu * (L0 - L0.mean()), 2 * np.pi)
        h0 = np.sum(A0 * np.exp(1j * (th0 - sc.nu * L0)))
        self.s0 = np.real(np.array([np.sum(A0 * p * np.exp(1j * (th0 - sc.nu * L0))) for p in self.P]) / h0)

    def geometry(self, E, D, image_user=False):
        sc = self.sc
        T = E.shape[0]
        r = np.empty((T, self.rb.shape[0], 3))
        for i in range(T):
            r[i] = sc.q + E[i, :3] + self.rb @ (self.R @ expm_so3(E[i, 3:])).T
        pU = sc.pU + D
        if image_user:
            pU = pU * np.array([1.0, 1.0, -1.0])
        vB = sc.pB - r
        vU = pU[:, None, :] - r
        dB = np.linalg.norm(vB, axis=2)
        dU = np.linalg.norm(vU, axis=2)
        cin = np.clip((vB @ self.n) / dB, 0.0, None)
        cout = np.clip(np.abs(vU @ self.n) / dU, 0.0, None)
        L = dB + dU
        A = np.sqrt(cin * cout) / (dB * dU) * np.exp(-sc.kappa * L / 2.0)
        return L, A, r


def bypass_sources(sc, kind):
    """Image sources (position, reflection coefficient) of the paths that bypass the RIS."""
    pB = sc.pB
    if kind == "direct":
        return [(pB, 1.0)]
    if kind == "multi":
        return [(pB, 1.0), (pB * np.array([1, 1, -1.0]), -0.6),
                (np.array([pB[0], 2 * Y_WALL - pB[1], pB[2]]), 0.4)]
    return []


def run(fs, cfg, tau, trials, horizon, seed, methods=METHODS):
    METHODS = tuple(methods)
    sc = fs.sc
    rng = np.random.default_rng(seed)
    T, N = trials, sc.Na ** 2
    nu, lam = sc.nu, sc.lam
    snr_ref = 10 ** ((e11.link_snr_db(sc) if cfg.get("snr_db") is None else cfg["snr_db"]) / 10)
    rho = snr_ref * e3.SAMPLES
    sigma = fs.href / np.sqrt(rho)
    gamp = 10 ** (cfg["amp_db"] * rng.standard_normal((T, N)) / 20)
    xi = np.deg2rad(cfg["phase_deg"]) * rng.standard_normal((T, N))
    vel = np.tile([cfg["v"], 0.0, 0.0], (T, 1))
    p_tot = 0.0 if cfg["K"] is None else fs.href ** 2 * 10 ** (-cfg["K"] / 10)
    srcs = bypass_sources(sc, cfg["paths"])
    amps, phis = [], []
    if srcs:
        g2 = np.array([abs(g) ** 2 for _, g in srcs])
        amps = [np.sqrt(p_tot / g2.sum()) * g for _, g in srcs]
        phis = rng.uniform(0, 2 * np.pi, (len(srcs), T))
    if cfg["paths"] == "diffuse":
        Md = 8
        f_d = rng.uniform(-1, 1, (Md, T)) * cfg["v"] / lam
        ph_d = rng.uniform(0, 2 * np.pi, (Md, T))
        a_d = np.sqrt(p_tot / Md)
    bounce = None if cfg["bounce_db"] is None else -10 ** (cfg["bounce_db"] / 20)

    def channel_C(L, A, Li=None, Ai=None):
        C = A * gamp * np.exp(1j * (xi - nu * L))
        if Li is not None:
            C = C + bounce * Ai * gamp * np.exp(1j * (xi - nu * Li))
        return C

    E, D = np.zeros((T, 6)), np.zeros((T, 3))
    L, A, r = fs.geometry(E, D)
    Li, Ai = (fs.geometry(E, D, True)[:2] if bounce is not None else (None, None))
    C = channel_C(L, A, Li, Ai)
    th0 = -np.angle(C)                                            # full refresh at t = 0
    W = {m: np.exp(1j * th0) for m in METHODS}
    pend = {m: [] for m in METHODS}
    mode = {m: np.full(T, 3) for m in METHODS if m.startswith("adaptive")}
    slots = {m: np.zeros(T) for m in METHODS}
    det = {m: dict(rounds=0, six=np.zeros(T), fa=np.zeros(T), miss=np.zeros(T), fire=np.zeros(T),
                   weak=np.zeros(T), strong=np.zeros(T)) for m in mode}
    gains = {m: [] for m in METHODS}
    snrs = {m: [] for m in METHODS + ("genie", "no_ris")}
    valid = []
    k_tau = int(round(tau / DT))
    steps = int(round(horizon / DT))
    n_rounds = 0
    noise = lambda: sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    # revision methods draw their pilot noise from their own generator, so that the
    # schemes of the original tables reproduce exactly
    rng_x = np.random.default_rng(seed + 700000)
    noise_x = lambda: sigma * (rng_x.standard_normal(T) + 1j * rng_x.standard_normal(T)) / np.sqrt(2)
    rng_a = np.random.default_rng(seed + 800000)                  # fair-ABP methods: own generator
    noise_a = lambda: sigma * (rng_a.standard_normal(T) + 1j * rng_a.standard_normal(T)) / np.sqrt(2)
    NEWA = ("abp_anti",)
    rng_m = np.random.default_rng(seed + 900000)                  # matched-ABP methods: own generator
    noise_m = lambda: sigma * (rng_m.standard_normal(T) + 1j * rng_m.standard_normal(T)) / np.sqrt(2)
    NEWB = ("abp_m", "abp_anti_m")
    sc_abp = cfg.get("abp_scale", 1.0)
    mtab = None
    if any(m in METHODS for m in NEWB):
        from selfsense.abp import MatchedRatio
        mtab = [MatchedRatio(fs.w, fs.G2[:, i], sc_abp * fs.delta[i]) for i in range(2)]
    Eabp = [[np.exp(1j * s * sc_abp * fs.delta[i] * fs.G2[:, i]) for s in (1, -1)] for i in range(2)]
    NEWM = ("hbt", "adaptive_ekf")
    cur = {"noise": noise}
    Tp = e3.T_SLOT
    blk = cfg["block"]
    ekfs = {}
    if "ekf" in METHODS or "adaptive_ekf" in METHODS:             # EKF-on-monopulse baseline
        from selfsense.ekf import MonoEKF, ramp_sensitivity
        rng_e = np.random.default_rng(seed + 500000)
        noise_e = lambda: sigma * (rng_e.standard_normal(T) + 1j * rng_e.standard_normal(T)) / np.sqrt(2)
        L0, A0, _ = fs.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
        th_n = np.mod(nu * (L0[0] - L0[0].mean()), 2 * np.pi)
        geo = lambda E_, D_: fs.geometry(E_, D_)[:2]
        SEk, SDk = ramp_sensitivity(geo, nu, th_n, fs.P, fs.B)
        Qc = SEk @ e3.Q @ SEk.T
        vc = np.linalg.norm(SDk @ np.array([cfg["v"], 0.0, 0.0]))
        for m_ in ("ekf", "adaptive_ekf"):
            if m_ in METHODS:
                ekfs[m_] = MonoEKF(T, fs.B, Qc, cfg.get("ekf_qv", 1.0) * vc ** 2, np.trace(Qc) * tau, vc ** 2)
        ekf = ekfs.get("ekf")

    def est(y0, yk):
        z = np.arctan(-np.imag(yk / y0[:, None]))
        return np.linalg.solve(fs.B, z.T).T

    for k in range(1, steps + 1):
        t = k * DT
        E = E + np.sqrt(DT) * rng.standard_normal((T, 6)) @ e3.LQ.T
        D = D + vel * DT
        L, A, r = fs.geometry(E, D)
        if bounce is not None:
            Li, Ai, _ = fs.geometry(E, D, True)
        C = channel_C(L, A, Li, Ai)
        blocked = blk is not None and blk[0] <= t < blk[0] + blk[1]
        if blocked:
            C = C * 10 ** (-blk[2] / 20)
        # bypass paths at this instant: list of (complex amplitude, Doppler incl. CFO)
        pU = sc.pU + D
        qc = sc.q + E[:, :3]
        uR = (pU - qc) / np.linalg.norm(pU - qc, axis=1, keepdims=True)
        fR = -np.sum(vel * uR, axis=1) / lam + cfg["cfo"]
        comps = []
        on = cfg["t_on"] is None or t >= cfg["t_on"]
        if on and p_tot > 0:
            for (src, _), a, ph in zip(srcs, amps, phis):
                dvec = pU - src
                dist = np.linalg.norm(dvec, axis=1)
                fD = -np.sum(vel * dvec, axis=1) / dist / lam + cfg["cfo"] + cfg["extra_fd"]
                comps.append((a * np.exp(1j * (ph - nu * dist)), fD))
            if cfg["paths"] == "diffuse":
                for m_ in range(Md):
                    comps.append((a_d * np.exp(1j * (ph_d[m_] + 2 * np.pi * f_d[m_] * t)),
                                  f_d[m_] + cfg["cfo"] + cfg["extra_fd"]))
        p_byp = sum(np.abs(c) ** 2 for c, _ in comps) if comps else np.zeros(T)
        for m in METHODS:                                         # apply due corrections
            keep = []
            for (ka, c) in pend[m]:
                if ka <= k:
                    W[m] = W[m] * np.exp(1j * (c @ fs.G2.T))
                    if m in ekfs:
                        ekfs[m].shift(c)
                else:
                    keep.append((ka, c))
            pend[m] = keep
        if k % k_tau == 0:
            n_rounds += 1

            def y(hval, s):
                out = hval * np.exp(1j * 2 * np.pi * fR * s * Tp) + cur["noise"]()
                for c, f in comps:
                    out = out + c * np.exp(1j * 2 * np.pi * f * s * Tp)
                return out

            for m in METHODS:
                cur["noise"] = (noise_a if m in NEWA else noise_m if m in NEWB
                                else noise_x if m in NEWM else noise)
                X = C * W[m]
                h0 = X.sum(axis=1)
                if m == "hbt":                                    # hierarchical codebook search, 4 L slots
                    c = np.zeros((T, 2))
                    s_ = 0
                    for i in range(2):
                        half = HBT_SPAN * fs.delta[i]
                        for lev in range(HBT_LEVELS):
                            half /= 2
                            pp = np.abs(y((X * np.exp(1j * (c[:, i] + half)[:, None] * fs.G2[:, i])).sum(axis=1), s_)) ** 2
                            pm = np.abs(y((X * np.exp(1j * (c[:, i] - half)[:, None] * fs.G2[:, i])).sum(axis=1), s_ + 1)) ** 2
                            s_ += 2
                            c[:, i] += np.where(pp >= pm, half, -half)
                    slots[m] += 4 * HBT_LEVELS
                elif m == "ekf":
                    hk = [(X * fs.P[i]).sum(axis=1) for i in range(2)]
                    y0 = h0 * np.exp(1j * 2 * np.pi * fR * 0 * Tp) + noise_e()
                    yk = np.stack([hk[i] * np.exp(1j * 2 * np.pi * fR * (1 + i) * Tp) + noise_e()
                                   for i in range(2)], axis=1)
                    for cc, f in comps:
                        y0 = y0 + cc
                        yk = yk + np.stack([cc * np.exp(1j * 2 * np.pi * f * (1 + i) * Tp) for i in range(2)], axis=1)
                    ekf.predict(tau)
                    ekf.update(y0, yk, sigma)
                    c = ekf.command(cfg["lat"] * DT + tau / 2)
                    slots[m] += 3
                elif m == "abp":
                    c = np.zeros((T, 2))
                    for i in range(2):
                        pp = np.abs(y((X * Eabp[i][0]).sum(axis=1), 2 * i)) ** 2
                        pm = np.abs(y((X * Eabp[i][1]).sum(axis=1), 2 * i + 1)) ** 2
                        rr = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                        c[:, i] = np.arctanh(rr) / (2 * fs.mu[i] * sc_abp * fs.delta[i])
                    slots[m] += 4
                elif m == "abp_m":                                 # power ABP, matched inversion
                    c = np.zeros((T, 2))
                    for i in range(2):
                        pp = np.abs(y((X * Eabp[i][0]).sum(axis=1), 2 * i)) ** 2
                        pm = np.abs(y((X * Eabp[i][1]).sum(axis=1), 2 * i + 1)) ** 2
                        c[:, i] = mtab[i].invert((pp - pm) / (pp + pm))
                    slots[m] += 4
                elif m == "abp_anti_m":                            # antipodal ABP, matched inversion
                    c = np.zeros((T, 2))
                    for i in range(2):
                        pw = []
                        for j in range(2):
                            hj = (X * Eabp[i][j]).sum(axis=1)
                            s_ = 4 * i + 2 * j
                            a_, b_ = y(hj, s_), y(-hj, s_ + 1)
                            pw.append(np.abs((a_ - b_) / 2) ** 2)
                        c[:, i] = mtab[i].invert((pw[0] - pw[1]) / (pw[0] + pw[1]))
                    slots[m] += 8
                elif m == "abp_anti":                              # fair ABP: antipodal pairs
                    c = np.zeros((T, 2))
                    for i in range(2):
                        pw = []
                        for j in range(2):
                            hj = (X * Eabp[i][j]).sum(axis=1)
                            s_ = 4 * i + 2 * j
                            a_, b_ = y(hj, s_), y(-hj, s_ + 1)
                            pw.append(np.abs((a_ - b_) / 2) ** 2)
                        rr = np.clip((pw[0] - pw[1]) / (pw[0] + pw[1]), -0.999, 0.999)
                        c[:, i] = np.arctanh(rr) / (2 * fs.mu[i] * sc_abp * fs.delta[i])
                    slots[m] += 8
                else:
                    hk = [(X * fs.P[i]).sum(axis=1) for i in range(2)]

                    def three(off=0):
                        y0 = y(h0, off)
                        yk = np.stack([y(hk[i], off + 1 + i) for i in range(2)], axis=1)
                        res = np.max(np.abs(np.real(yk / y0[:, None]) - fs.s0), axis=1)
                        return y0, yk, res

                    def anti(off=0):
                        a0, b0 = y(h0, off), y(-h0, off + 1)
                        pr = [(y(hk[i], off + 2 + 2 * i), y(-hk[i], off + 3 + 2 * i)) for i in range(2)]
                        yk = np.stack([(a - b) / 2 for a, b in pr], axis=1)
                        sums = np.stack([(a0 + b0) / 2] + [(a + b) / 2 for a, b in pr], axis=1)
                        anti.half = ((a0 - b0) / 2, yk)
                        return est((a0 - b0) / 2, yk), np.mean(np.abs(sums) ** 2, axis=1) - sigma ** 2 / 2

                    if m == "three":
                        y0, yk, _ = three()
                        c = est(y0, yk)
                        slots[m] += 3
                    elif m == "three_x2":
                        y0a, yka, _ = three(0)
                        y0b, ykb, _ = three(3)
                        c = est((y0a + y0b) / 2, (yka + ykb) / 2)
                        slots[m] += 6
                    elif m == "antipodal":
                        c, _ = anti()
                        slots[m] += 6
                    else:
                        use_res = m != "adaptive_nores"
                        use_chk = m != "adaptive_nocheck"
                        check = use_chk and ((n_rounds - 1) % cfg["M"] == 0)
                        y0, yk, res = three()
                        c3 = est(y0, yk)
                        c6, pd = anti(3)
                        fire = use_res & (res > cfg["gamma"] / np.sqrt(2 * rho)) & (mode[m] == 3) & (not check)
                        use6 = (mode[m] == 6) | check | fire
                        c = np.where(use6[:, None], c6, c3)
                        if m == "adaptive_ekf":                   # EKF on whichever round was used
                            y0h, ykh = anti.half
                            ym0 = np.where(use6, y0h, y0)
                            ymk = np.where(use6[:, None], ykh, yk)
                            sg = np.where(use6, sigma / np.sqrt(2), sigma)
                            ekfs[m].predict(tau)
                            ekfs[m].update(ym0, ymk, sg)
                            c = ekfs[m].command(cfg["lat"] * DT + tau / 2)
                        slots[m] += np.where(use6, 6, 3) + np.where(fire, 3, 0)
                        strong = p_byp > sigma ** 2
                        dd = det[m]
                        dd["rounds"] += 1
                        dd["six"] += use6
                        dd["fire"] += fire
                        dd["weak"] += ~strong
                        dd["strong"] += strong
                        dd["fa"] += use6 & ~strong & (not check)     # unnecessary antipodal rounds
                        dd["miss"] += ~use6 & strong                 # three-slot rounds with a strong path
                        mode[m] = np.where(use6, np.where(pd > sigma ** 2, 6, 3), mode[m])
                if cfg.get("inflight", True) and pend[m]:     # corrections already sent but not applied
                    c = c - sum(cp for _, cp in pend[m])
                pend[m].append((k + cfg["lat"], c))
            for m in METHODS:                                     # zero latency: apply now
                if cfg["lat"] == 0:
                    for (ka, c) in pend[m]:
                        W[m] = W[m] * np.exp(1j * (c @ fs.G2.T))
                        if m in ekfs:
                            ekfs[m].shift(c)
                    pend[m] = []
        gen = np.abs(C).sum(axis=1) ** 2
        for m in METHODS:
            g = np.abs((C * W[m]).sum(axis=1)) ** 2
            gains[m].append(g / gen)
            snrs[m].append(snr_ref * g / fs.href ** 2)
        snrs["genie"].append(snr_ref * gen / fs.href ** 2)
        snrs["no_ris"].append(snr_ref * p_byp / fs.href ** 2)
        valid.append(not blocked)

    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    rng_ci = np.random.default_rng(1)
    valid = np.array(valid)
    rows, per_trial = [], {}
    elapsed = n_rounds * tau
    for m in METHODS + ("genie", "no_ris"):
        s_ = np.array(snrs[m])
        ov = np.zeros(T) if m in ("genie", "no_ris") else slots[m] * Tp / elapsed
        se_t = (1 - ov) * np.mean(np.log2(1 + s_), axis=0)
        boot = rng_ci.choice(se_t, size=(2000, T), replace=True).mean(axis=1)
        row = dict(cfg, method=m, tau_ms=tau * 1e3, trials=T, horizon_s=horizon,
                   overhead=float(ov.mean()), se=float(se_t.mean()),
                   se_ci_lo=float(np.quantile(boot, 0.025)), se_ci_hi=float(np.quantile(boot, 0.975)))
        row["block"] = str(cfg["block"])
        row["outage_abs"] = float(np.mean(s_[valid] < 10 ** (SNR_ABS_DB / 10)))   # data SNR below SNR_ABS_DB
        if m in METHODS:
            G = np.array(gains[m])[valid]
            w1 = -10 * np.log10(np.maximum(np.quantile(G, 0.01, axis=0), 1e-3))   # per-trial worst-1% loss
            row.update(loss_mean_db=float(-10 * np.log10(G.mean())),
                       worst1_median_db=float(np.median(w1)), worst1_p90_db=float(np.quantile(w1, 0.9)),
                       worst1_max_db=float(w1.max()))
            row.update(e3.ci_stats(G, thr, rng_ci))
            per_trial[m] = w1
            if m in det:
                dd = det[m]
                row.update(frac_six=float(dd["six"].sum() / (dd["rounds"] * T)),
                           fire_rate=float(dd["fire"].sum() / (dd["rounds"] * T)),
                           false_switch=float(dd["fa"].sum() / max(dd["weak"].sum(), 1)),
                           miss_rate=float(dd["miss"].sum() / max(dd["strong"].sum(), 1)))
        rows.append(row)
    return rows, per_trial


def configs(part):
    out = []
    if part in ("main", "all"):
        for v in (10.0, 20.0, 30.0):
            for K in (None, 20.0, 10.0, 5.0):
                out.append(("main", dict(BASE, v=v, K=K), 120, 0.5))
    if part in ("sweeps", "all"):
        for key, vals in (("cfo", (0.0, 20e3, 50e3)), ("phase_deg", (0.0, 20.0, 30.0)),
                          ("amp_db", (0.0, 2.0, 3.0)), ("lat", (0, 2, 4))):
            for x in vals:
                out.append(("sweeps", dict(BASE, **{key: x}), 60, 0.5))
        out.append(("sweeps", dict(BASE, cfo=0.0, phase_deg=0.0, amp_db=0.0, lat=0), 60, 0.5))   # nothing but the path
    if part in ("latency", "all"):
        for lat in (2, 4, 6):
            out.append(("latency", dict(BASE, lat=lat), 60, 0.5))
        out.append(("latency", dict(BASE, lat=4, inflight=False), 60, 0.5))
    if part in ("design", "design2", "all"):
        Ks = (None, 25.0, 10.0)
        grid = [dict(gamma=g) for g in (3.0, 4.0, 6.0)] + [dict(M=m) for m in (5, 50)]
        half = 0 if part == "design" else 1
        sel = [(K, gm) for K in Ks for gm in grid] + [(25.0, {})]
        if part != "all":
            sel = sel[half::2]
        for K, gm in sel:
            out.append((part, dict(BASE, K=K, **gm), 60, 0.5))
    if part in ("ekf", "ekf2", "ekf3"):                # main-grid configs, original seeds, plus the EKF
        sel = [(10.0, None, 0), (20.0, 10.0, 6), (30.0, None, 8), (10.0, 10.0, 2), (30.0, 10.0, 10),
               (20.0, None, 4), (30.0, 5.0, 11)]
        sel = {"ekf": [sel[0]], "ekf2": [sel[6]], "ekf3": [sel[2], sel[4]]}[part]
        for v, K, i in sel:
            out.append((part, dict(BASE, v=v, K=K, seed=1200 + 7 * i), 120, 0.5))
    if part.startswith("ekftune"):             # short tuning runs of the EKF velocity diffusion
        for qv in (0.01, 0.1, 1.0, 10.0):
            out.append((part, dict(BASE, v=30.0, K=None, ekf_qv=qv, seed=9100), 30, 0.25))
    if part in ("rev", "fair", "matched"):     # revision: codebook baseline, adaptive+EKF, low SNR
        for K in (None, 10.0, 5.0):
            out.append((part, dict(BASE, K=K), 40, 0.25))
        for snr in (0.0, -5.0):
            for K in (None, 10.0):
                out.append((part, dict(BASE, K=K, snr_db=snr), 40, 0.25))
    if part == "abpdelta":
        for scl in (0.5, 0.75, 1.5, 2.0):
            for K, snr in ((None, None), (5.0, None), (None, -5.0)):
                out.append((part, dict(BASE, K=K, snr_db=snr, abp_scale=scl), 40, 0.25))
    if part in ("reappear", "all"):
        out += [("reappear", dict(BASE, K=0.0, t_on=0.25), 60, 0.5),
                ("reappear", dict(BASE, K=-3.0, t_on=0.25), 60, 0.5)]
    if part in ("reappear2", "all"):
        out += [("reappear2", dict(BASE, K=-3.0), 60, 0.5)]
    if part in ("stress", "all"):
        out += [("stress", dict(BASE, t_on=0.25), 60, 0.5),
                ("stress", dict(BASE, paths="multi"), 60, 0.5),
                ("stress", dict(BASE, paths="diffuse"), 60, 0.5),
                ("stress", dict(BASE, paths="diffuse", K=20.0), 60, 0.5),
                ("stress", dict(BASE, extra_fd=100e3), 60, 0.5),
                ("stress", dict(BASE, extra_fd=300e3), 60, 0.5),
                ("stress", dict(BASE, K=None, bounce_db=-15.0), 60, 0.5),
                ("stress", dict(BASE, K=None, block=(0.2, 0.05, 20.0)), 60, 0.5)]
    return out


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    sc = Scenario(Na=e11.NA, pB=e11.PB, pU=e11.PU, q=e11.Q)
    fs = Fast(sc)
    snr = e11.link_snr_db(sc)
    taus = {}
    for v in (10.0, 20.0, 30.0):
        ts = e11.tau_star(sc, v, snr)
        taus[v] = max(DT, round(ts / DT) * DT)
    rows, trials_out = [], {}
    use = METHODS + ("ekf",) if part.startswith("ekf") else METHODS
    if part == "rev":
        use = ("three", "adaptive", "adaptive_ekf", "abp", "hbt")
    if part == "fair":                         # same configs and seeds as "rev", plus the fair ABP
        use = ("three", "adaptive", "adaptive_ekf", "abp", "abp_anti", "hbt")
    if part == "matched":                      # same configs and seeds as "fair", plus matched ABP
        use = ("three", "adaptive", "adaptive_ekf", "abp", "abp_anti", "hbt", "abp_m", "abp_anti_m")
    if part == "abpdelta":                     # pair-offset sweep of both ABP variants
        use = ("adaptive", "abp", "abp_anti")
    only = int(sys.argv[2]) if len(sys.argv) > 2 else None    # run a single configuration
    suffix = "" if only is None else f"_{only}"
    for i, (tag, cfg, trials, hor) in enumerate(configs(part)):
        if only is not None and i != only:
            continue
        cfg = dict(cfg)
        seed = cfg.pop("seed", 1200 + 7 * i)
        if part.startswith("ekftune"):
            use = ("three", "ekf")
        r, pt = run(fs, cfg, taus[cfg["v"]], trials, hor, seed, use)
        rows += r
        for m, arr in pt.items():
            trials_out[f"{i}_{m}"] = arr
        s = {x["method"]: x for x in r}
        print(f"[{tag}] {i} v={cfg['v']} K={cfg['K']} paths={cfg['paths']} cfo={cfg['cfo']} ph={cfg['phase_deg']} "
              f"amp={cfg['amp_db']} lat={cfg['lat']} fd+={cfg['extra_fd']} on={cfg['t_on']} b={cfg['bounce_db']} "
              f"blk={cfg['block']} | " + " ".join(
                  f"{m}:{100 * s[m]['outage']:.2f}%/{s[m]['se']:.3f}" for m in use)
              + f" genie:{s['genie']['se']:.3f} noRIS:{s['no_ris']['se']:.3f}"
              + (f" | det fa={s['adaptive']['false_switch']:.4f} miss={s['adaptive']['miss_rate']:.4f}"
                 if "adaptive" in s else "") + f" | qv={cfg.get('ekf_qv', '-')}", flush=True)
        keys = []
        for x in rows:
            for kk in x:
                if kk not in keys:
                    keys.append(kk)
        with open(e3.OUT / f"e12_{part}{suffix}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        np.savez_compressed(e3.OUT / f"e12_{part}{suffix}_trials.npz", **trials_out)


if __name__ == "__main__":
    main()
