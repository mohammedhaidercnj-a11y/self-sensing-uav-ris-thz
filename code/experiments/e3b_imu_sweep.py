"""E3b - How accurate must an IMU be to match one-bit self-sensing?

Same simulator as E3 (48 x 48 RIS, user at 1.4 and 5 m/s). The sensor-aided
baseline is rerun for several IMU attitude errors (per axis, white per step),
keeping RTK-GNSS at 2 cm. Only the 'sensor' and 'proposed' rows are kept.
Output: results/e3b_imu_sweep.csv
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

SIG_DEG = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


def main():
    rows = []
    for v in (1.4, 5.0):
        for sd in SIG_DEG:
            rng = np.random.default_rng(777)      # common random numbers across sd
            r = e3.run_speed(Scenario(Na=48), v, trials=100, rng=rng, sig_imu=np.deg2rad(sd),
                             with_abp=False, t_refs=())
            for x in r:
                if x["scheme"] in ("sensor", "proposed"):
                    x["imu_deg"] = sd
                    rows.append(x)
            s = {x["scheme"]: x for x in r}
            print(f"v={v} imu={sd} deg  sensor P1={s['sensor']['outage']:.4f} g01={s['sensor']['gain_p01']:.3f}"
                  f" | proposed P1={s['proposed']['outage']:.4f} g01={s['proposed']['gain_p01']:.3f}", flush=True)
    with open(e3.OUT / "e3b_imu_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
