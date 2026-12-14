"""E8 - Sensitivity to the link SNR (48 x 48 RIS, user at 1.4 m/s).

The fresh SNR of the reference link (14 dB, see the link budget) is swept;
the pilot SNR follows it (100 samples per slot). All E3 schemes, including the
power-only ABP baseline, are rerun with common random numbers.
Output: results/e8_snr_sweep.csv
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

SNRS = [-10.0, -5.0, 0.0, 5.0, 10.0, 14.01, 20.0]


def main():
    rows = []
    for snr in SNRS:
        r = e3.run_speed(Scenario(Na=48), 1.4, trials=100, rng=np.random.default_rng(55),
                         snr_db=snr, t_refs=(5e-3,))
        rows += r
        s = {x["scheme"]: x for x in r}
        print(f"SNR={snr:6.2f} dB  " + "  ".join(
            f"{k}: P1={s[k]['outage']:.4f} g01={s[k]['gain_p01']:.3f}" for k in ("sensor", "abp", "proposed")), flush=True)
    with open(e3.OUT / "e8_snr_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
