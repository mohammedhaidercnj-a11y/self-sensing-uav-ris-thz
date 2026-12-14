"""E3c - How accurate must the user position be to match self-sensing?

48 x 48 RIS, user at 1.4 m/s. The sensor-aided baseline is rerun for several
GNSS errors (per axis, 10 Hz fixes) with a near-ideal IMU (0.01 deg) and with
the E3 IMU (0.1 deg). Output: results/e3c_gnss_sweep.csv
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

GNSS_CM = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]


def main():
    rows = []
    for imu in (0.01, 0.1):
        for cm in GNSS_CM:
            rng = np.random.default_rng(778)
            r = e3.run_speed(Scenario(Na=48), 1.4, trials=100, rng=rng,
                             sig_imu=np.deg2rad(imu), sig_gnss=cm / 100,
                             with_abp=False, t_refs=())
            s = {x["scheme"]: x for x in r}
            for k in ("sensor", "proposed"):
                x = dict(s[k]); x["imu_deg"] = imu; x["gnss_cm"] = cm
                rows.append(x)
            print(f"imu={imu} gnss={cm}cm  sensor P1={s['sensor']['outage']:.4f} g01={s['sensor']['gain_p01']:.3f}"
                  f" | proposed P1={s['proposed']['outage']:.4f} g01={s['proposed']['gain_p01']:.3f}", flush=True)
    with open(e3.OUT / "e3c_gnss_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
