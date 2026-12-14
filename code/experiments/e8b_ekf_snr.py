"""E13 - EKF-on-monopulse baseline at low SNR (pedestrian setting of E8).

The EKF consumes the same three pilot slots per round as self-sensing
(selfsense.ekf). The schemes of E8 are rerun with the same seed (55) so their
numbers are unchanged; the EKF's pilot noise comes from its own generator.
Part 'tune': velocity-diffusion grid at -5 dB (30 trials, seed 77).
Part 'main': all E8 SNRs with the selected diffusion (100 trials).
Output: results/e8b_ekf_<part>.csv
"""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario          # noqa: E402
import e3_tracking as e3                          # noqa: E402
from e8_snr_sweep import SNRS                     # noqa: E402

QV_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "main"
    qv_sel = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    rows = []
    if part == "tune":
        jobs = [(snr, qv, 30, 77) for snr in (-5.0, 5.0) for qv in QV_GRID]
    else:
        jobs = [(snr, qv_sel, 100, 55) for snr in SNRS]
    for snr, qv, trials, seed in jobs:
        r = e3.run_speed(Scenario(Na=48), 1.4, trials=trials, rng=np.random.default_rng(seed),
                         snr_db=snr, t_refs=(5e-3,), with_ekf=True, ekf_qv=qv, ekf_seed=seed + 1000)
        for x in r:
            x["ekf_qv"] = qv
        rows += r
        s = {x["scheme"]: x for x in r}
        print(f"SNR={snr:6.2f} qv={qv:g} " + "  ".join(
            f"{k}: P1={s[k]['outage']:.4f} g01={s[k]['gain_p01']:.3f} se={s[k]['se_bps_hz']:.3f}"
            for k in ("abp", "proposed", "ekf")), flush=True)
        with open(e3.OUT / f"e8b_ekf_{part}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
