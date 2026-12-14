"""E2d-wide - Proposition 2 beyond its hypotheses.

Over the 50 random placements of E7 (N = 24) we check, with the exact channel:
  (a) the smallest eigenvalue of the three-slot information for c with a and d
      unknown, relative to the largest, at c = 0 and at random c drawn with the
      dispersion of a 5-ms state age (the operating point of the loop), K = 10 dB;
  (b) the same for the antipodal round, and its efficiency J_kk / (rho mu_k);
  (c) the noise-free bias dispersion of the three-slot estimate against the
      closed form (Eq. Sbias) at K = 20 dB, and the crossing point K_th
      against 10 log10 rho.
Output: results/e2d_wide.csv and a summary on screen.
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
from scipy.optimize import brentq

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.channel import design_phases, channel             # noqa: E402
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis, sign_probes         # noqa: E402
import e3_tracking as e3                                          # noqa: E402
import e7_geometries as e7                                        # noqa: E402
import e2d_nuisance as e2d                                        # noqa: E402

RHO = e3.SNR_PILOT


def fim_at(sc, theta, G2, P, scheme, k_db):
    J = e2d.fim(sc, theta, G2, P, scheme, k_db, ("g", "d"))
    lam = np.linalg.eigvalsh(J)
    return J, float(lam.min() / lam.max())


def main():
    rng = np.random.default_rng(777)
    rng_c = np.random.default_rng(99)
    rows = []
    for g in range(50):
        sc, _ = e7.draw(rng)
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        P = sign_probes(G2)
        B = (P * w) @ G2
        mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
        th = design_phases(sc)
        S_age = float(np.trace(M @ e3.Q) * 5e-3)                  # prior dispersion at 5 ms
        c = rng_c.standard_normal(2) * np.sqrt(S_age / (2 * mu))
        th_c = np.mod(th - G2 @ c, 2 * np.pi)                      # word with a residual error c
        _, r3_0 = fim_at(sc, th, G2, P, "three", 10.0)
        _, r3_c = fim_at(sc, th_c, G2, P, "three", 10.0)
        Ja, ra = fim_at(sc, th, G2, P, "antipodal", 10.0)
        _, ra_c = fim_at(sc, th_c, G2, P, "antipodal", 10.0)
        Jn = e2d.fim(sc, th, G2, P, "three", None, ("g",))
        kap3 = np.diag(Jn) / (RHO * mu)
        kapa = np.diag(Ja) / (RHO * mu)
        S_b = e2d.bias_disp(sc, th, G2, P, B, mu, 20.0)
        Binv1 = np.linalg.solve(B, np.ones(2))
        S_b_cf = 10 ** (-2.0) / 2 * float(mu @ Binv1 ** 2)
        S_post = float(np.sum(1.0 / (kap3 * RHO)))
        f = lambda k: np.log(e2d.bias_disp(sc, th, G2, P, B, mu, k, nphase=32)) - np.log(S_post)
        k_th = brentq(f, 0.0, 80.0)
        sbal = np.abs((P * w).sum(axis=1)).max()
        rows.append(dict(geom=g, balance=float(sbal), eig3_c0=r3_0, eig3_c=r3_c, eigA_c0=ra, eigA_c=ra_c,
                         kappa3_min=float(kap3.min()), kappaA_over_kappa3=float((kapa / kap3).mean()),
                         Sbias_exact=S_b, Sbias_closed=S_b_cf, Sbias_ratio=S_b / S_b_cf, K_th_db=k_th))
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    with open(e3.OUT / "e2d_wide.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    print(f"three-slot eig ratio: c=0 max {a['eig3_c0'].max():.2e}, c!=0 max {a['eig3_c'].max():.2e}")
    print(f"antipodal eig ratio: min {a['eigA_c0'].min():.3f}; kappaA/kappa3 in [{a['kappaA_over_kappa3'].min():.4f}, {a['kappaA_over_kappa3'].max():.4f}]")
    print(f"S_bias exact/closed in [{a['Sbias_ratio'].min():.3f}, {a['Sbias_ratio'].max():.3f}]; "
          f"K_th in [{a['K_th_db'].min():.2f}, {a['K_th_db'].max():.2f}] dB vs 10log10 rho = {10*np.log10(RHO):.2f} dB")


if __name__ == "__main__":
    main()
