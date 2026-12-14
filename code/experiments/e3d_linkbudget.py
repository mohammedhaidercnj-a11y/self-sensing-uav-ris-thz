"""E3d - Pedestrian tracking with the link-budget SNR of each surface and the
sensing interval of Proposition 4 (revision 3).

E3 runs every surface at the 14-dB SNR of the 24x24 reference link and senses
every 5 ms. Here each surface gets its own link-budget SNR (Table budget: 7.2,
14.3 and 26.3 dB for N = 16, 24, 48 with 30-dBi antennas, continuous phases) and
two intervals: the fixed 5 ms of E3 and the optimum tau* of the loss model
(Proposition 4, evaluated at that SNR; 0.5-ms simulation step when tau* < 2 ms).

Usage: python e3d_linkbudget.py [i]    Output: results/e3d_linkbudget[_i].csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                               # noqa: E402
from selfsense.sensitivity import setup, dispersion_matrix            # noqa: E402
import e3_tracking as e3                                               # noqa: E402
import e11_vehicle as e11                                              # noqa: E402

CASES = [(Na, v) for Na in (16, 24, 48) for v in (1.4, 5.0, 8.0)]
TRIALS = {16: 100, 24: 100, 48: 60}


def tau_star(sc, v, snr_db):
    """Minimizer of the loss model (Prop. 4) for a user in a random horizontal direction."""
    w, F, Fu, M = setup(sc)
    Mu = dispersion_matrix(Fu, w)
    a = np.trace(M @ e3.Q)
    mu = 0.5 * (Mu[0, 0] + Mu[1, 1])
    kappa = 1.5 * sc.Na ** 2 / (sc.Na ** 2 - 1)
    snr = 10 ** (snr_db / 10)
    s_post = 2.0 / (kappa * snr * e3.SAMPLES)
    K = snr / ((1 + snr) * np.log(2)); cg = np.log2(1 + snr)
    f = lambda t: cg * 3 * e3.T_SLOT / t + K * (s_post + a * t / 2 + mu * v ** 2 * t ** 2 / 3)
    return float(minimize_scalar(f, bounds=(1e-5, 0.05), method="bounded").x)


def main():
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = []
    for i, (Na, v) in enumerate(CASES):
        if only is not None and i != only:
            continue
        sc = Scenario(Na=Na)
        snr = e11.link_snr_db(sc)
        ts = tau_star(sc, v, snr)
        for label, tau_req in (("fixed5ms", 5e-3), ("tau_star", ts)):
            e3.DT = 0.5e-3 if tau_req < 2e-3 else 1e-3
            tau = max(e3.DT, round(tau_req / e3.DT) * e3.DT)
            rng = np.random.default_rng(3300 + 10 * i + (label == "tau_star"))
            r = e3.run_speed(sc, v, trials=TRIALS[Na], rng=rng, tau=tau, snr_db=snr, t_refs=(20e-3,))
            for x in r:
                x.update(case=label, tau_star_ms=ts * 1e3, tau_ms=tau * 1e3, dt_ms=e3.DT * 1e3)
            rows += r
            s = {x["scheme"]: x for x in r}
            print(f"N={Na} v={v} SNR={snr:.2f} dB tau*={ts*1e3:.2f} ms [{label} tau={tau*1e3:.1f}] " + "  ".join(
                f"{k}: P1={100*s[k]['outage']:.3f}% any={s[k]['trials_with_outage']} g01={s[k]['gain_p01']:.3f} SE={s[k]['se_bps_hz']:.3f}"
                for k in ("periodic_20", "periodic", "sensor", "abp", "proposed", "genie")), flush=True)
    name = "e3d_linkbudget" + ("" if only is None else f"_{only}") + ".csv"
    with open(e3.OUT / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
