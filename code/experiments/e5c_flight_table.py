"""E5c - Per-flight statistics of the LIVE-RIS motion traces (revision 3).

For each of the 18 motion-capture flights: duration, number of 0.5-s windows,
rms attitude change and rms position change within a window (the quantities that
the closed loop must absorb, relative to the window start), the largest angular
rate, and the outage of self-sensing and of the sensor-aided baseline per flight
(48x48 RIS, 1.4 m/s) from results/e5_per_window.csv.

Usage: python e5c_flight_table.py [root of the LIVE-RIS dataset]
Output: results/e5c_flight_table.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import e3_tracking as e3                                          # noqa: E402
import e5_flight_replay as e5                                     # noqa: E402


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "data" / "risdataset")
    files, W, owner = e5.load_windows(root, np.eye(3))
    per = pd.read_csv(e3.OUT / "e5_per_window.csv")
    per = per[(per.Na == 48) & (per.v_mps == 1.4)]
    rows = []
    for fi, f in enumerate(files):
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        t = a[:, 0] - a[0, 0]
        rpy = np.unwrap(a[:, 1:4], axis=0)
        dt = np.diff(t)
        ok = dt > 0                                               # the files repeat a few time stamps
        rate = np.degrees(np.linalg.norm(np.diff(rpy, axis=0)[ok], axis=1) / dt[ok])
        Ew = W[owner == fi]                                       # windows x steps x 6
        att = np.degrees(np.sqrt(np.mean(np.sum(Ew[:, :, 3:] ** 2, axis=2))))
        pos = 1e3 * np.sqrt(np.mean(np.sum(Ew[:, :, :3] ** 2, axis=2)))
        name = pathlib.Path(f).name
        g = per[per.flight_file == name]
        out = {s: 100 * g[g.scheme == s].outage_frac.mean() for s in ("proposed", "sensor", "periodic")}
        rows.append(dict(flight=name.replace("_MCS_RISPose_", " ").replace(".csv", ""),
                         duration_s=float(t[-1]), windows=int(Ew.shape[0]),
                         att_rms_deg=float(att), pos_rms_mm=float(pos), rate_p99_deg_s=float(np.quantile(rate, 0.99)),
                         outage_selfsensing_pct=out["proposed"], outage_sensor_pct=out["sensor"],
                         outage_refresh50_pct=out["periodic"]))
    with open(e3.OUT / "e5c_flight_table.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
