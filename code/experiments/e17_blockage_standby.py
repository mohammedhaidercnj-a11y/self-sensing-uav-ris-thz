"""E17 - The UAV-mounted RIS as a standby path under intermittent blockage
(revision 4).

E14 compares the UAV link with a direct link through an obstacle of fixed loss
L_b and finds a break-even loss of about 32 dB for the 96x96 surface. Blockage
is intermittent, however: a pedestrian or a vehicle crosses the direct path for
a fraction of the time. E17 asks what the UAV adds as a standby path, kept
aligned by self-sensing, beside a direct link that is usually unblocked.

Model (vehicular geometry of E11/E14, link budget and antennas of E14):
  * the car repeats the pass x = 5 ... 20 m at 30 m/s, 1-ms steps (tau = 1 ms);
  * the direct path is blocked by a two-state Markov process with blocked
    fraction P_B and mean event duration D_B; each event attenuates the direct
    path by L_b dB (fixed classes, or uniform in [20, 50] dB per event);
  * SE = log2(1 + SNR); outage when SE < R_MIN (2 bit/s/Hz, SNR < 4.8 dB).
Schemes (all on the same blockage trace):
  direct   : direct link only (antennas pointed at each other)
  ris      : UAV link only, self-sensing with 3 pilot slots per 1-ms interval
  hot      : direct link plus the UAV link as a hot standby. Every interval the
             BS spends the 3 sensing slots on the UAV path, so the RIS word stays
             aligned; a blockage is detected at the next interval boundary and
             the link moves to whichever path is better, and back when the
             blockage ends. Cost: 3 slots per interval (0.3 %).
  cold     : direct link plus the UAV link without tracking, used as a
             conventional backup: when the direct link falls into outage, the
             RIS is re-acquired by exhaustive refresh (N^2 slots of 1 us, as
             the baseline of E3), during which no data flows, and the link
             stays on the UAV until the blockage ends.
  cold_hs  : the same backup re-acquired by an SNR-aware hierarchical search
             (revision 4b): level l = 1 ... ceil(log2 N^2) compares two beams
             that each cover N^2 / 2^l cells, whose pilot SNR is the focused
             one times 2^l / N^2 (energy conservation); each beam is repeated
             until it reaches D_HS = 13 dB, so the search costs
             sum_l 2 max(1, ceil(10^((D_HS - SNR_l)/10))) slots.
Both cold schemes take the RIS at its genie SNR after re-acquisition and pay
the sensing overhead from then on; a re-acquisition shorter than a step
silences that fraction of the step.
Hot and cold standby both assume that the BS and the roof antenna can steer to
the UAV for the pilot slots of a round (electronically steered arrays).
  oracle   : the better path in every step, no delay and no overhead.
The RIS link is taken at its genie SNR; E11/E12 put self-sensing at 99.0-99.5 %
of the genie SE, which shifts every RIS number by less than 1 %.

Usage: python e17_blockage_standby.py      Output: results/e17_blockage.csv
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
import e3_tracking as e3                                         # noqa: E402
import e11_vehicle as e11                                        # noqa: E402
import e14_link_physics as e14                                   # noqa: E402

DT = 1e-3                       # step = sensing interval tau [s]
T_TOTAL = 3600.0                # simulated time per case [s]
V = 30.0                        # car speed [m/s]
X0, X1 = 5.0, 20.0
P_B = 0.2                       # fraction of time the direct path is blocked
D_BS = (0.05, 0.2, 0.5)         # mean blockage durations [s]
LB_CLASSES = (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, "U20-50")
SIZES = (96, 192)
SENSE_SLOTS = 3
R_MIN = 2.0                     # bit/s/Hz
D_HS = 13.0                     # detection SNR per hierarchical comparison [dB]


def snr_tables(na, xs):
    ris, dr = [], []
    for x in xs:
        pU = np.array([x, 20.0, 1.5])
        sc = Scenario(Na=na, pB=e11.PB, pU=pU, q=e11.Q)
        ris.append(e11.link_snr_db(sc))
        dr.append(e14.friis_snr_db(np.linalg.norm(pU - sc.pB), sc.lam, sc.kappa))
    return np.array(ris), np.array(dr)


def blockage_trace(rng, n, d_b, lb_class):
    """Two-state Markov chain; returns the per-step loss of the direct path (0 when clear)."""
    p_end = DT / d_b                                     # blocked -> clear
    p_start = p_end * P_B / (1 - P_B)                    # clear -> blocked (stationary fraction P_B)
    u = rng.random(n)
    blocked = np.zeros(n, bool)
    state = rng.random() < P_B
    for i in range(n):                                   # 6e5 steps: plain loop is fast enough
        state = (u[i] >= p_end) if state else (u[i] < p_start)
        blocked[i] = state
    start = np.flatnonzero(blocked & ~np.r_[False, blocked[:-1]])
    loss = np.zeros(n)
    ev = np.cumsum(blocked & ~np.r_[False, blocked[:-1]])  # event index per step
    if lb_class == "U20-50":
        lev = rng.uniform(20.0, 50.0, len(start) + 1)
    else:
        lev = np.full(len(start) + 1, float(lb_class))
    loss[blocked] = lev[ev[blocked]]
    return blocked, loss


def hs_slots(na, snr_db):
    """Pilot slots of an SNR-aware hierarchical search over the N^2 focused beams."""
    rho_db = snr_db + 10 * np.log10(e3.SAMPLES)
    lev = int(np.ceil(np.log2(na * na)))
    tot = 0
    for l in range(1, lev + 1):
        snr_l = rho_db + 10 * np.log10(min(1.0, 2.0 ** l / (na * na)))
        tot += 2 * max(1, int(np.ceil(10 ** ((D_HS - snr_l) / 10))))
    return tot


def run(na, d_b, lb_class, seed, snr_ris_x, snr_dir_x, xs):
    rng = np.random.default_rng(seed)
    n = int(T_TOTAL / DT)
    t = np.arange(n) * DT
    x = X0 + np.mod(t * V, X1 - X0)
    s_ris = np.interp(x, xs, snr_ris_x)
    s_dir_los = np.interp(x, xs, snr_dir_x)
    blocked, loss = blockage_trace(rng, n, d_b, lb_class)
    se = lambda s: np.log2(1 + 10 ** (s / 10))
    se_dir = se(s_dir_los - loss)
    oh = SENSE_SLOTS * e3.T_SLOT / DT
    se_ris = se(s_ris) * (1 - oh)
    ris_better = se_ris > se_dir
    # a change of the blockage state is seen at the next interval boundary (one step late)
    seen_better = np.r_[False, ris_better[:-1]]
    hot = np.where(seen_better, se_ris, se_dir * (1 - oh))
    # cold standbys: re-acquire once the direct link is seen in outage, then the RIS link until the
    # blockage ends (seen one step late); the re-acquisition is silent
    fail = np.r_[False, (se_dir < R_MIN)[:-1]]
    ev = np.cumsum(blocked & ~np.r_[False, blocked[:-1]])
    first_fail = np.zeros(n, bool)
    idx = np.flatnonzero(fail & blocked)
    if idx.size:
        keep = np.r_[True, ev[idx[1:]] != ev[idx[:-1]]]
        first_fail[idx[keep]] = True
    use = np.zeros(n, bool)
    on = np.flatnonzero(first_fail)
    for i in on:                                                             # backup until the event ends
        j = i
        while j < n and blocked[j]:
            j += 1
        use[i:min(j + 1, n)] = True

    def cold_link(t_acq):
        v = se_dir.copy()
        v[use] = se_ris[use]
        full, frac = int(t_acq // DT), (t_acq % DT) / DT
        for i in on:
            v[i:i + full] = 0.0
            if i + full < n and use[i + full]:
                v[i + full] *= 1 - frac
        return v

    cold = cold_link(na * na * e3.T_SLOT)
    n_hs = hs_slots(na, float(np.min(snr_ris_x)))
    cold_hs = cold_link(n_hs * e3.T_SLOT)
    oracle = np.maximum(se(s_ris), se_dir)
    out = []
    for name, v in (("direct", se_dir), ("ris", se_ris), ("hot", hot), ("cold", cold), ("cold_hs", cold_hs),
                    ("oracle", oracle)):
        out.append(dict(N=na, D_b_s=d_b, L_b=lb_class, scheme=name, mean_se=float(v.mean()),
                        outage_pct=100 * float(np.mean(v < R_MIN)),
                        mean_se_blocked=float(v[blocked].mean()), outage_blocked_pct=100 * float(np.mean(v[blocked] < R_MIN)),
                        p5_se=float(np.quantile(v, 0.05)), blocked_frac=float(blocked.mean()),
                        reacq_slots={"cold": na * na, "cold_hs": n_hs}.get(name, 0)))
    return out


def main():
    xs = np.linspace(X0, X1, 31)
    rows = []
    for na in SIZES:
        ris_x, dir_x = snr_tables(na, xs)
        print(f"N={na}: hierarchical search {hs_slots(na, float(ris_x.min()))} slots", flush=True)
        print(f"N={na}: RIS SNR {ris_x.min():.1f}..{ris_x.max():.1f} dB, direct LOS {dir_x.min():.1f}..{dir_x.max():.1f} dB",
              flush=True)
        for j, d_b in enumerate(D_BS):
            for k, lb in enumerate(LB_CLASSES):
                rows += run(na, d_b, lb, 1700 + 10 * j + k, ris_x, dir_x, xs)   # same trace for both N
    with open(e3.OUT / "e17_blockage.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for na in SIZES:
        for d_b in D_BS:
            print(f"\nN={na}, D_b={1e3 * d_b:.0f} ms: mean SE | outage %  (direct / ris / hot / cold / cold_hs / oracle)")
            for lb in LB_CLASSES:
                r = {q["scheme"]: q for q in rows if q["N"] == na and q["D_b_s"] == d_b and q["L_b"] == lb}
                sch = ("direct", "ris", "hot", "cold", "cold_hs", "oracle")
                print(f"  L_b={str(lb):>6}: " + " ".join(f"{r[s]['mean_se']:5.2f}" for s in sch) + " | "
                      + " ".join(f"{r[s]['outage_pct']:5.2f}" for s in sch))


if __name__ == "__main__":
    main()
