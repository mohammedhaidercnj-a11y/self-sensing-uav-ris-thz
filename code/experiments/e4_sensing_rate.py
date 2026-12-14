"""E4 - Sensing-rate law: spectral-efficiency loss versus sensing interval.

Model (Section 6): between two sensing instants the dispersion grows from the
post-sensing floor S_post = sum 1/(kappa rho), by pose diffusion (rate tr(MQ))
and by user drift (m_u v^2 t^2), where m_u is the user-field dispersion per m^2
averaged over horizontal directions. The predicted loss relative to the genie
    dSE(tau) = SE_g * 3 T_p / tau + K * (S_post + tr(MQ) tau / 2 + m_u v^2 tau^2 / 3),
    K = SNR / ((1 + SNR) ln 2),
is compared with the E3 simulator run at several sensing intervals.
Output: results/e4_sensing_rate.csv
"""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                               # noqa: E402
from selfsense.sensitivity import setup, dispersion_matrix            # noqa: E402
from selfsense.probes import dominant_basis                           # noqa: E402
import e3_tracking as e3                                               # noqa: E402

TAUS_MS = [1, 2, 3, 5, 10, 20, 50]


def model(Na, v, tau):
    sc = Scenario(Na=Na)
    w, F, Fu, M = setup(sc)
    Mu = dispersion_matrix(Fu, w)
    a = np.trace(M @ e3.Q)
    mu = 0.5 * (Mu[0, 0] + Mu[1, 1])
    kappa = 1.5 * Na ** 2 / (Na ** 2 - 1)
    s_post = 2.0 / (kappa * e3.SNR_PILOT)
    snr = e3.SNR_REF
    K = snr / ((1 + snr) * np.log(2))
    seg = np.log2(1 + snr)
    tau = np.asarray(tau, dtype=float)
    return seg * 3 * e3.T_SLOT / tau + K * (s_post + a * tau / 2 + mu * v ** 2 * tau ** 2 / 3)


def main():
    rows = []
    for Na, trials in ((24, 200), (48, 100)):
        for v in (1.4, 5.0):
            for tms in TAUS_MS:
                rng = np.random.default_rng(900 + tms)
                r = e3.run_speed(Scenario(Na=Na), v, trials=trials, rng=rng, tau=tms * 1e-3,
                                 with_abp=False, t_refs=())
                s = {x["scheme"]: x for x in r}
                loss = s["genie"]["se_bps_hz"] - s["proposed"]["se_bps_hz"]
                pred = float(model(Na, v, tms * 1e-3))
                rows.append(dict(Na=Na, v_mps=v, tau_ms=tms, se_loss_sim=loss, se_loss_model=pred,
                                 outage=s["proposed"]["outage"], gain_p01=s["proposed"]["gain_p01"]))
                print(f"Na={Na} v={v} tau={tms}ms  loss sim={loss:.4f} model={pred:.4f}"
                      f"  P1={s['proposed']['outage']:.4f}", flush=True)
    with open(e3.OUT / "e4_sensing_rate.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
