"""E7 - Generality over random link geometries (24 x 24 RIS).

For G random placements of the BS, the UAV and the user, we check
(a) the Fisher efficiency of the exact channel against (3/2) N^2/(N^2 - 1),
(b) the equivalent-tilt identity of Theorem 1 (relative field mismatch),
(c) the closed-loop comparison of E3 at 1.4 m/s (40 trials of 0.5 s each).
Placement: UAV at height 3-8 m; BS at height 2 m, 3-8 m horizontally from the
UAV; user at height 1.5 m, 4-15 m horizontally from the UAV, in a random
direction (cases with grazing incidence, s_n < 0.3, are redrawn).
Outputs: results/e7_geometries.csv (one row per geometry and scheme)
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                                # noqa: E402
from selfsense.channel import design_phases                            # noqa: E402
from selfsense.sensitivity import setup                                # noqa: E402
from selfsense.probes import dominant_basis, sign_probes, fisher_exact # noqa: E402
import e3_tracking as e3                                                # noqa: E402

N_GEOM = 50
NA = 24


def draw(rng):
    while True:
        q = np.array([0.0, 0.0, rng.uniform(3, 8)])
        a, b = rng.uniform(0, 2 * np.pi, 2)
        rb, ru = rng.uniform(3, 8), rng.uniform(4, 15)
        pB = np.array([rb * np.cos(a), rb * np.sin(a), 2.0])
        pU = np.array([ru * np.cos(b), ru * np.sin(b), 1.5])
        sc = Scenario(Na=NA, pB=pB, pU=pU, q=q)
        n = sc.attitude()[:, 2]
        s = (pB - q) / np.linalg.norm(pB - q) + (pU - q) / np.linalg.norm(pU - q)
        if n @ s > 0.3:
            return sc, float(n @ s)


def equiv_tilt_mismatch(sc, w, F, Fu):
    R = sc.attitude(); n = R[:, 2]
    kB = (sc.pB - sc.q) / np.linalg.norm(sc.pB - sc.q)
    kU = (sc.pU - sc.q) / np.linalg.norm(sc.pU - sc.q)
    dU = np.linalg.norm(sc.pU - sc.q); sn = n @ (kB + kU)
    Pperp = np.eye(3) - np.outer(kU, kU); Pi = np.eye(3) - np.outer(n, n)
    worst = 0.0
    for j in range(3):
        d = Pperp @ np.eye(3)[j]
        if np.linalg.norm(d) < 1e-6:
            continue
        d = 1e-3 * d / np.linalg.norm(d)
        fu = Fu @ d; fu -= w @ fu
        om = -np.cross(n, Pi @ d) / (sn * dU)
        fr = F[:, 3:] @ (R.T @ om); fr -= w @ fr
        worst = max(worst, (w @ (fu - fr) ** 2) / (w @ fu ** 2))
    return worst


def main():
    rng = np.random.default_rng(777)
    rows = []
    kref = 1.5 * NA ** 2 / (NA ** 2 - 1)
    for g in range(N_GEOM):
        sc, sn = draw(rng)
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        I = fisher_exact(sc, design_phases(sc), sign_probes(G2), e3.SNR_PILOT)
        kap = np.diag(V.T @ I @ V) / (e3.SNR_PILOT * ev)
        mis = equiv_tilt_mismatch(sc, w, F, Fu)
        dU = float(np.linalg.norm(sc.pU - sc.q)); dB = float(np.linalg.norm(sc.pB - sc.q))
        r = e3.run_speed(sc, 1.4, trials=40, rng=np.random.default_rng(1000 + g), t_refs=(5e-3,))
        for x in r:
            x.update(geom=g, s_n=sn, d_B=dB, d_U=dU, kappa_1=float(kap[0]), kappa_2=float(kap[1]),
                     kappa_relerr=float(np.max(np.abs(kap - kref)) / kref), tilt_mismatch=float(mis))
            rows.append(x)
        s = {x["scheme"]: x for x in r}
        print(f"g={g:2d} s_n={sn:.2f} dB={dB:.1f} dU={dU:.1f} kappa_err={np.max(np.abs(kap-kref))/kref:.1e} "
              f"mis={mis:.1e} | P1 per5={s['periodic_5']['outage']:.4f} sensor={s['sensor']['outage']:.4f} "
              f"abp={s['abp']['outage']:.4f} prop={s['proposed']['outage']:.4f}", flush=True)
    with open(e3.OUT / "e7_geometries.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
