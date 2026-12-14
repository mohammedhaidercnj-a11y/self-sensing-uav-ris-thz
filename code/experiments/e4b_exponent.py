"""E4b - Exponent of the sensing-rate law (revision).

Proposition 4 (generalized sensing rate): if the dispersion grows between
sensing instants as S_post + c t^(2H), the optimal interval is
    tau* = ( 3 (2H+1) T_p C_g / (2H alpha c) )^(1/(2H+1)),
so tau* scales as c^(-1/2) for a random-walk attitude (H = 1/2) and as
c^(-1/3) = v^(-2/3) for a constant-velocity drift (H = 1).

The closed-loop simulator of E3 (24 x 24 RIS, reference link) is run
  'diff' : user at rest, attitude diffusion Q scaled by s in {1, 4, 16}
  'drift': attitude diffusion scaled by 0.01, user speed v in {1.4, 2.8, 5.6} m/s
over a grid of sensing intervals; the simulated optimum is located by a
parabola fitted to the loss against log(tau) around the grid minimum, and its
slope against log(s) or log(v) is compared with -1/2 and -2/3.
Usage: python e4b_exponent.py <case index 0..5>
Output: results/e4b_exponent_<i>.csv
"""
import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                               # noqa: E402
from selfsense.sensitivity import setup, dispersion_matrix            # noqa: E402
import e3_tracking as e3                                               # noqa: E402

TAUS_MS = [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45]
CASES = [("diff", 1.0, 0.0), ("diff", 4.0, 0.0), ("diff", 16.0, 0.0),
         ("drift", 0.01, 1.4), ("drift", 0.01, 2.8), ("drift", 0.01, 5.6)]
NA, TRIALS = 24, 100


def model_terms(s, v):
    sc = Scenario(Na=NA)
    w, F, Fu, M = setup(sc)
    Mu = dispersion_matrix(Fu, w)
    a = s * np.trace(M @ e3.Q)
    mu = 0.5 * (Mu[0, 0] + Mu[1, 1])
    kappa = 1.5 * NA ** 2 / (NA ** 2 - 1)
    s_post = 2.0 / (kappa * e3.SNR_PILOT)
    snr = e3.SNR_REF
    alpha = snr / ((1 + snr) * np.log(2))
    cg = np.log2(1 + snr)
    return a, mu * v ** 2, s_post, alpha, cg


def model_loss(s, v, tau):
    a, b, s_post, alpha, cg = model_terms(s, v)
    tau = np.asarray(tau, float)
    return cg * 3 * e3.T_SLOT / tau + alpha * (s_post + a * tau / 2 + b * tau ** 2 / 3)


def tau_star_model(s, v):
    t = np.exp(np.linspace(np.log(1e-4), np.log(0.2), 20001))
    return float(t[np.argmin(model_loss(s, v, t))])


def main():
    i = int(sys.argv[1])
    kind, s, v = CASES[i]
    e3.LQ = np.sqrt(s) * np.linalg.cholesky(e3.Q)
    rows = []
    for tms in TAUS_MS:
        rng = np.random.default_rng(4400 + i)                       # common random numbers over tau
        r = e3.run_speed(Scenario(Na=NA), v, trials=TRIALS, rng=rng, tau=tms * 1e-3,
                         with_abp=False, t_refs=())
        sx = {x["scheme"]: x for x in r}
        loss = sx["genie"]["se_bps_hz"] - sx["proposed"]["se_bps_hz"]
        rows.append(dict(case=i, kind=kind, q_scale=s, v_mps=v, tau_ms=tms, se_loss_sim=loss,
                         se_loss_model=float(model_loss(s, v, tms * 1e-3)),
                         tau_star_model_ms=1e3 * tau_star_model(s, v)))
        print(f"case {i} {kind} s={s} v={v} tau={tms}ms sim={loss:.5f} model={rows[-1]['se_loss_model']:.5f}",
              flush=True)
    with open(e3.OUT / f"e4b_exponent_{i}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
