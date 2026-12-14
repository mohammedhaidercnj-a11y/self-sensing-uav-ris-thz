"""E1 - Unification: user displacement acts in the UAV tilt subspace.

For each panel size and user distance, computes (exact spherical geometry)
the fraction of the user-induced differential-phase energy that falls OUTSIDE
(i) the dominant 2-D tilt subspace of the UAV and (ii) the full 6-D UAV span.
Output: results/e1_unification.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfsense.geometry import Scenario                       # noqa: E402
from selfsense.sensitivity import setup, weighted_projection_fraction  # noqa: E402
from selfsense.probes import dominant_basis                   # noqa: E402

OUT = ROOT.parent / "results"
OUT.mkdir(exist_ok=True)

SIZES = [16, 24, 48, 96, 128, 192, 256]
DIST = [0.5, 1.0, 2.0, 5.0, 8.03, 15.0, 30.0]   # RIS-to-user distance [m]; 8.03 m = reference


def user_at(sc0: Scenario, dist: float) -> np.ndarray:
    u = (sc0.pU - sc0.q) / np.linalg.norm(sc0.pU - sc0.q)
    return sc0.q + dist * u


def local_axes(sc: Scenario):
    """Two transverse axes and the radial axis of the RIS-to-user line."""
    u = (sc.pU - sc.q) / np.linalg.norm(sc.pU - sc.q)
    t1 = np.cross(u, [0.0, 0.0, 1.0]); t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    return {"transverse_1": t1, "transverse_2": t2, "radial": u}


def wnorm2(v, w):
    v = v - w @ v
    return float(w @ v ** 2)


def main() -> None:
    rows = []
    base = Scenario()
    for Na in SIZES:
        for dist in DIST:
            sc = Scenario(Na=Na, pU=user_at(base, dist))
            w, F, Fu, M = setup(sc)
            _, _, G2 = dominant_basis(F, w, M, 2)
            ax = local_axes(sc)
            fields = {k: Fu @ a for k, a in ax.items()}
            e_tr = 0.5 * (wnorm2(fields["transverse_1"], w) + wnorm2(fields["transverse_2"], w))
            for k, v in fields.items():
                e_v = wnorm2(v, w)
                f2 = weighted_projection_fraction(v, G2, w)
                rows.append(dict(Na=Na, dist_m=dist, dist_over_dF=dist / sc.fraunhofer(),
                                 axis=k, rms_rad_per_mm=np.sqrt(e_v) * 1e-3,
                                 leak_2d_fraction=max(1 - f2, 1e-16),
                                 leak_2d_rel_transverse=max((1 - f2) * e_v / e_tr, 1e-16)))
            r = rows[-3:]
            print(f"Na={Na:3d} d={dist:6.2f} d/dF={dist / sc.fraunhofer():8.3g} | "
                  + " | ".join(f"{x['axis'][:5]} rms/mm={x['rms_rad_per_mm']:.2e} "
                               f"leak={x['leak_2d_fraction']:.1e} rel={x['leak_2d_rel_transverse']:.1e}"
                               for x in r))
    with open(OUT / "e1_unification.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
