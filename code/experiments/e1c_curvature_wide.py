"""E1c - Proposition 1 over random geometries, distances and incidence angles.

The 50 random placements of E7 (same seed), each with N in {24, 96, 200} and the
user moved along its own direction to d_U in {2, 5, 10, 20} m (where the panel
still faces it), for steps of 1, 5 and 20 cm in the two transverse directions and
the radial one. For each case: the exact phase change, its w-weighted residual
outside {1, x, y} (affine fit in panel coordinates), the closed form and the bound
of Proposition 1. Steps with |delta| > d_U / 20 are excluded (second-order regime).
Output: results/e1c_curvature_wide.csv (one row per case) and a summary on screen.
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                          # noqa: E402
from selfsense.channel import nominal_weights                    # noqa: E402
import e3_tracking as e3                                          # noqa: E402
import e7_geometries as e7                                        # noqa: E402
import e1b_curvature as e1b                                       # noqa: E402


def main():
    rng = np.random.default_rng(777)                              # the E7 placements
    rows = []
    for g in range(50):
        sc0, _ = e7.draw(rng)
        u = (sc0.pU - sc0.q) / np.linalg.norm(sc0.pU - sc0.q)
        for Na in (24, 96, 200):
            for dU in (2.0, 5.0, 10.0, 20.0):
                sc = Scenario(Na=Na, pB=sc0.pB, pU=sc0.q + dU * u, q=sc0.q)
                n = sc.attitude()[:, 2]
                if n @ u < 0.15:                                  # grazing: skip
                    continue
                w = nominal_weights(sc)
                rb = sc.body_positions()[:, :2]
                R, k, d, t1, t2 = e1b.frame(sc)
                for lab, vec in (("transverse_1", t1), ("transverse_2", t2), ("radial", k)):
                    for L in (0.01, 0.05, 0.2):
                        if L > d / 20:
                            continue
                        delta = L * vec
                        S_cf, S_bd, sin_t, _ = e1b.closed_form(sc, delta)
                        S_aff, S_tot = e1b.exact(sc, w, rb, delta)
                        rows.append(dict(geom=g, Na=Na, d_U=d, sin_theta=sin_t, direction=lab, L_m=L,
                                         S_exact=S_aff, S_closed=S_cf, S_bound=S_bd,
                                         closed_over_exact=S_cf / S_aff if S_aff > 1e-30 else np.nan,
                                         bound_over_exact=S_bd / S_aff if S_aff > 1e-30 else np.nan))
    with open(e3.OUT / "e1c_curvature_wide.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    r = np.array([x["closed_over_exact"] for x in rows])
    b = np.array([x["bound_over_exact"] for x in rows])
    s = np.array([x["sin_theta"] for x in rows])
    dd = np.array([x["d_U"] for x in rows])
    ok = np.isfinite(r)
    print(f"cases {len(rows)} (finite {ok.sum()}), sin(theta) in [{s.min():.2f}, {s.max():.2f}], d_U in [{dd.min():.1f}, {dd.max():.1f}] m")
    print(f"closed/exact: min {np.nanmin(r):.3f} median {np.nanmedian(r):.3f} max {np.nanmax(r):.3f}; "
          f"95% of cases within [{np.nanquantile(r, 0.025):.3f}, {np.nanquantile(r, 0.975):.3f}]")
    print(f"bound/exact: min {np.nanmin(b):.3f}; violations {int(np.sum(b[ok] < 1))}")


if __name__ == "__main__":
    main()
