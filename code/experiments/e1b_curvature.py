"""E1b - Near-field curvature: closed form of the error outside span(G).

For a user displacement delta, the exact phase change of element n is
nu (d_U,n(delta) - d_U,n(0)). Its part outside span{1, G} is the error the
two-parameter loop cannot correct. Proposition 3 predicts it in closed form
from the quadratic term of the spherical path length:
    S_perp = nu^2 D^4 [ (A11^2 + A22^2)/180 + A12^2/36 ],
    A = -[ sym(u v^T) + (k.delta)/2 (I - u u^T) ] / d_U^2,
with D the side of the square aperture, k the unit vector from the RIS
centre to the user, u and v the in-plane components of k and of the
transverse displacement (I - k k^T) delta, and the simple bound
    S_perp <= nu^2 D^4 (sin(t) |delta_perp| + |delta_r| / sqrt 2)^2 / (72 d_U^4).
We compare the exact residual with both, for transverse and radial steps,
and tabulate the displacement L_max after which the residual alone costs
0.1 dB (S = 0.023), i.e. the distance between full refreshes for which the
2-D model suffices.
Output: results/e1b_curvature.csv, results/e1b_lmax.csv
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
from selfsense.sensitivity import setup                          # noqa: E402
from selfsense.probes import dominant_basis                      # noqa: E402
import e3_tracking as e3                                          # noqa: E402

S_TOL = 1 - 10 ** (-0.1 / 10)            # 0.1-dB loss


def scenarios():
    yield "reference N=24", Scenario(Na=24)
    yield "reference N=48", Scenario(Na=48)
    yield "reference N=200", Scenario(Na=200)
    yield "vehicle N=96", Scenario(Na=96, pB=np.array([-20.0, 10.0, 10.0]),
                                   pU=np.array([5.0, 20.0, 1.5]), q=np.array([0.0, 0.0, 15.0]))


def frame(sc):
    R = sc.attitude()
    k = sc.pU - sc.q
    d = np.linalg.norm(k)
    k /= d
    t1 = np.cross(k, R[:, 2]); t1 /= np.linalg.norm(t1)      # transverse, in the plane of the aperture
    t2 = np.cross(k, t1)                                       # transverse, out of it
    return R, k, d, t1, t2


def closed_form(sc, delta):
    R, k, d, _, _ = frame(sc)
    E = R[:, :2]
    u = E.T @ k
    v = E.T @ ((np.eye(3) - np.outer(k, k)) @ delta)
    A = -(0.5 * (np.outer(u, v) + np.outer(v, u)) + 0.5 * (k @ delta) * (np.eye(2) - np.outer(u, u))) / d ** 2
    D = sc.Na * sc.lam / 2
    S = sc.nu ** 2 * D ** 4 * ((A[0, 0] ** 2 + A[1, 1] ** 2) / 180 + A[0, 1] ** 2 / 36)
    dr = k @ delta
    dp = np.linalg.norm(delta - dr * k)
    sin_t = np.linalg.norm(u)
    bound = sc.nu ** 2 * D ** 4 * (sin_t * dp + abs(dr) / np.sqrt(2)) ** 2 / (72 * d ** 4)
    return S, bound, sin_t, d


def exact(sc, w, basis, delta):
    _, dU0, _, _ = sc.path_lengths()
    _, dU1, _, _ = sc.path_lengths(d=delta)
    phi = sc.nu * (dU1 - dU0)
    Wh = np.sqrt(w)
    X = np.column_stack([np.ones_like(w), basis]) * Wh[:, None]
    coef, *_ = np.linalg.lstsq(X, Wh * phi, rcond=None)
    r = Wh * phi - X @ coef
    return float(r @ r), float(w @ (phi - w @ phi) ** 2)


def main():
    rows, lrows = [], []
    for name, sc in scenarios():
        w, F, Fu, M = setup(sc)
        ev, V, G2 = dominant_basis(F, w, M, 2)
        rb = sc.body_positions()[:, :2]
        R, k, d, t1, t2 = frame(sc)
        for lab, vec in (("transverse (in-plane)", t1), ("transverse (out-of-plane)", t2), ("radial", k)):
            for L in (0.05, 0.2, 1.0):
                delta = L * vec
                S_cf, S_bd, sin_t, _ = closed_form(sc, delta)
                S_G, S_tot = exact(sc, w, G2, delta)
                S_aff, _ = exact(sc, w, rb, delta)
                rows.append(dict(case=name, Na=sc.Na, d_U=d, sin_theta=sin_t, direction=lab, L_m=L,
                                 S_total=S_tot, S_out_G=S_G, S_out_affine=S_aff, S_closed=S_cf,
                                 S_bound=S_bd, leak_frac=S_G / S_tot,
                                 closed_over_exact=S_cf / S_aff if S_aff > 0 else np.nan))
                print(f"{name:16s} {lab:26s} L={L:5.2f} S_tot={S_tot:.3e} outG={S_G:.3e} "
                      f"outAff={S_aff:.3e} closed={S_cf:.3e} bound={S_bd:.3e}", flush=True)
        # displacement after which the uncorrected residual reaches S_TOL (bound and closed form)
        for lab, vec in (("transverse (in-plane)", t1), ("transverse (out-of-plane)", t2), ("radial", k)):
            s1, b1, sin_t, _ = closed_form(sc, vec)          # quadratic in L
            lrows.append(dict(case=name, Na=sc.Na, D_cm=100 * sc.Na * sc.lam / 2, d_U=d, sin_theta=sin_t,
                              direction=lab, L_max_closed=float(np.sqrt(S_TOL / s1)) if s1 > 0 else np.inf,
                              L_max_bound=float(np.sqrt(S_TOL / b1))))
            print(f"   L_max {lab:26s} closed={lrows[-1]['L_max_closed']:.3g} m  bound={lrows[-1]['L_max_bound']:.3g} m")
    for fn, rr in (("e1b_curvature.csv", rows), ("e1b_lmax.csv", lrows)):
        with open(e3.OUT / fn, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rr[0]))
            wr.writeheader()
            wr.writerows(rr)


if __name__ == "__main__":
    main()
