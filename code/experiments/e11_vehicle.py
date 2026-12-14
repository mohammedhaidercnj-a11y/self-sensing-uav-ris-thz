"""E11 - Vehicular user: a car passing a UAV-mounted RIS at 10-30 m/s.

Geometry: UAV hovering at (0, 0, 15) m, BS mast at (-20, 10, 10) m, vehicle
roof antenna at 1.5 m height starting at (5, 20) m and driving along +x
(a lane 20 m from the UAV's ground projection); 23-25 m link distances.
A 96 x 96 RIS (4.8 cm) gives the same 14.0-dB SNR as the reference link with
the link budget of Section 3 (10 dBm, 30-dBi antennas, 100 MHz, NF 7 dB).
The sensing interval of each speed follows Proposition 1 (computed below);
a full refresh costs 96^2 slots = 9.2 ms, so refresh periods of 20 and 50 ms
are used. 60 trials of 0.2 s (the car moves up to 6 m).
Output: results/e11_vehicle.csv
"""
import csv
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                         # noqa: E402
from selfsense.channel import amplitudes                        # noqa: E402
from selfsense.sensitivity import setup, dispersion_matrix      # noqa: E402
import e3_tracking as e3                                         # noqa: E402

NA = 96
PB, PU, Q = np.array([-20.0, 10.0, 10.0]), np.array([5.0, 20.0, 1.5]), np.array([0.0, 0.0, 15.0])


def link_snr_db(sc):
    dB, dU, r, pU = sc.path_lengths()
    A = amplitudes(sc, dB, dU, r, pU)
    a = (sc.lam / (4 * np.pi)) ** 2 * np.sqrt(1e6 * 0.8) * A        # 30+30 dBi, eta = 0.8
    noise = 1.380649e-23 * 290 * 1e8 * 10 ** 0.7
    return float(10 * np.log10(0.01 * abs(a.sum()) ** 2 / noise))


def tau_star(sc, v, snr_db):
    w, F, Fu, M = setup(sc)
    Mu = dispersion_matrix(Fu, w)
    a = np.trace(M @ e3.Q)
    mu = float(Mu[0, 0])                                             # driving along +x
    kappa = 1.5 * NA ** 2 / (NA ** 2 - 1)
    snr = 10 ** (snr_db / 10)
    s_post = 2.0 / (kappa * snr * e3.SAMPLES)
    K = snr / ((1 + snr) * np.log(2)); cg = np.log2(1 + snr)
    f = lambda t: cg * 3 * e3.T_SLOT / t + K * (s_post + a * t / 2 + mu * v ** 2 * t ** 2 / 3)
    return float(minimize_scalar(f, bounds=(1e-5, 0.05), method="bounded").x)


def main():
    sc = Scenario(Na=NA, pB=PB, pU=PU, q=Q)
    snr = link_snr_db(sc)
    print(f"SNR {snr:.2f} dB, d_F = {sc.fraunhofer():.1f} m", flush=True)
    e3.HORIZON = 0.2
    rows = []
    for v in (10.0, 20.0, 30.0):
        ts = tau_star(sc, v, snr)
        e3.DT = 0.5e-3 if ts < 2e-3 else 1e-3
        tau = max(e3.DT, round(ts / e3.DT) * e3.DT)
        r = e3.run_speed(sc, v, trials=60, rng=np.random.default_rng(int(v)), tau=tau, snr_db=snr,
                         t_ref=50e-3, t_refs=(20e-3,), heading=0.0)
        for x in r:
            x.update(tau_star_ms=ts * 1e3, tau_ms=tau * 1e3, dt_ms=e3.DT * 1e3)
        rows += r
        s = {x["scheme"]: x for x in r}
        print(f"v={v} tau*={ts*1e3:.2f}ms tau={tau*1e3:.2f}ms  " + "  ".join(
            f"{k}: P1={s[k]['outage']:.4f} g01={s[k]['gain_p01']:.3f} SE={s[k]['se_bps_hz']:.3f}"
            for k in ("periodic_20", "periodic", "sensor", "abp", "proposed", "genie")), flush=True)
    with open(e3.OUT / "e11_vehicle.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
