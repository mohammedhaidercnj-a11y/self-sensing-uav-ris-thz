"""E1d - Validity of the fixed probe map B and ramp basis G (assumption A6).

G and B are computed once from the nominal geometry. For a user displaced by D,
with the word refocused on the displaced geometry, we measure
  (i) the effective probe map B(D) = dz/dc of the noise-free arctan statistic
      z = arctan(-Im(y_k/y_0)) for ramps c along the nominal G (central differences),
      and its relative error ||B0^-1 B(D) - I||_2 (the loop-gain error of the
      fixed-B estimator; the loop converges while it stays below 1);
  (ii) the largest principal angle between span(G(D)), recomputed at D, and span(G).
Geometries: the vehicular geometry of E11/E12 (96 x 96, car along +x, 0-15 m) and the
reference geometry with the 48 x 48 RIS (8 directions, 0-4 m).
Output: results/e1d_b_validity.csv
"""
import csv
import pathlib
import sys

import numpy as np
from scipy.linalg import subspace_angles

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                            # noqa: E402
from selfsense.sensitivity import setup                            # noqa: E402
from selfsense.probes import dominant_basis                        # noqa: E402
import e11_vehicle as e11                                           # noqa: E402
import e12_integrated as e12                                        # noqa: E402
import e3_tracking as e3                                            # noqa: E402


def probe_map(fs, D, eps=1e-3):
    L, A, _ = fs.geometry(np.zeros((1, 6)), D[None])
    L, A = L[0], A[0]
    nu = fs.sc.nu
    th = np.mod(nu * (L - L.mean()), 2 * np.pi)

    def z(c):
        X = A * np.exp(1j * (th + fs.G2 @ c - nu * L))
        h0 = X.sum()
        return np.arctan(-np.imag(np.array([(X * fs.P[i]).sum() for i in range(2)]) / h0))
    Bd = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2); e[j] = eps
        Bd[:, j] = (z(e) - z(-e)) / (2 * eps)
    return -Bd                       # adding the ramp c leaves the error -c


def basis_at(sc0, D):
    sc = Scenario(Na=sc0.Na, pB=sc0.pB, pU=sc0.pU + D, q=sc0.q)
    w, F, Fu, M = setup(sc)
    return dominant_basis(F, w, M, 2)[2]


def main():
    rows = []
    cases = [("vehicle", Scenario(Na=e11.NA, pB=e11.PB, pU=e11.PU, q=e11.Q),
              [np.array([x, 0.0, 0.0]) for x in (0.5, 1, 2, 5, 10, 15)]),
             ("pedestrian48", Scenario(Na=48),
              [r * np.array([np.cos(a), np.sin(a), 0.0]) for r in (0.25, 0.5, 1, 2, 4)
               for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])]
    for name, sc, Ds in cases:
        fs = e12.Fast(sc)
        B0 = fs.B
        dU = np.linalg.norm(sc.pU - sc.q)
        for D in Ds:
            Bd = probe_map(fs, D)
            gerr = np.linalg.norm(np.linalg.solve(B0, Bd) - np.eye(2), 2)
            rel = np.linalg.norm(Bd - B0) / np.linalg.norm(B0)
            ang = np.degrees(np.max(subspace_angles(fs.G2, basis_at(sc, D))))
            rows.append(dict(case=name, N=sc.Na, d_U=dU, dx=D[0], dy=D[1], step=np.linalg.norm(D),
                             step_over_dU=np.linalg.norm(D) / dU, B_rel_err=rel, loop_gain_err=gerr,
                             max_angle_deg=ang))
            print(name, np.round(D, 2), f"step/dU={np.linalg.norm(D)/dU:.3f} Brel={rel:.4f} "
                  f"gain_err={gerr:.4f} angle={ang:.2f} deg", flush=True)
    with open(e3.OUT / "e1d_b_validity.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
