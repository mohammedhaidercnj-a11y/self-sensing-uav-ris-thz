"""E9 - A realistic aperture: 200 x 200 RIS (10 cm side) at 300 GHz.

At 8 m the user is in the radiating near field (d_F = 2 D^2 / lambda = 40 m).
We report (a) the Fisher efficiency of the exact channel versus the closed
form, (b) the closed-loop comparison of E3 (20 trials; fewer than E3 because each
step evaluates 40,000 elements) with the 5-ms interval of the small surfaces
and with the interval of Proposition 1 for this aperture (0.75 ms).
A full refresh costs N^2 = 40,000 pilot slots (40 ms), so periodic refresh at
50 ms already spends 80% of the time on pilots.
Output: results/e9_large_ris.csv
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

NA = 200


def main():
    sc = Scenario(Na=NA)
    print(f"side {NA*sc.lam/2*100:.1f} cm, diagonal D = {sc.aperture()*100:.1f} cm, d_F = {sc.fraunhofer():.1f} m", flush=True)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    I = fisher_exact(sc, design_phases(sc), sign_probes(G2), e3.SNR_PILOT)
    kap = np.diag(V.T @ I @ V) / (e3.SNR_PILOT * ev)
    kref = 1.5 * NA ** 2 / (NA ** 2 - 1)
    print(f"kappa exact {kap}, closed form {kref:.6f}, rel err {np.max(np.abs(kap-kref))/kref:.1e}", flush=True)
    rows = []
    # (i) the 5-ms interval used for the small surfaces, (ii) the interval of
    #     Proposition 1 for this aperture (0.7-0.85 ms), on a finer time grid.
    cases = [(5e-3, 1e-3, 0.25, (1.4,)), (0.75e-3, 0.25e-3, 0.1, (1.4, 5.0))]
    for tau, dt, horizon, speeds in cases:
        e3.DT, e3.HORIZON = dt, horizon
        for v in speeds:
            r = e3.run_speed(sc, v, trials=20, rng=np.random.default_rng(99), tau=tau, t_refs=())
            for x in r:
                x.update(tau_ms=tau * 1e3, kappa_1=float(kap[0]), kappa_2=float(kap[1]),
                         kappa_closed=kref, diag_cm=sc.aperture() * 100, d_F=sc.fraunhofer())
            rows += r
            print(f"tau={tau*1e3:.2f}ms v={v}  " + "  ".join(
                f"{x['scheme']}: P1={x['outage']:.4f} g01={x['gain_p01']:.3f} ovh={x['overhead']:.4f}" for x in r), flush=True)
    with open(e3.OUT / "e9_large_ris.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
