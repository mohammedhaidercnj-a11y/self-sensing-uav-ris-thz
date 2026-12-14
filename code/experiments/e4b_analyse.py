"""Fit the simulated optimum sensing interval of E4b and compare exponents."""
import csv, glob, pathlib, sys
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2] / "results"
rows = []
for f in sorted(glob.glob(str(R / "e4b_exponent_*.csv"))):
    rows += list(csv.DictReader(open(f)))
cases = {}
for r in rows:
    cases.setdefault((r["kind"], float(r["q_scale"]), float(r["v_mps"])), []).append(r)
out = []
for key, rs in sorted(cases.items()):
    t = np.array([float(r["tau_ms"]) for r in rs]); o = np.argsort(t); t = t[o]
    ls = np.array([float(rs[i]["se_loss_sim"]) for i in o]); lm = np.array([float(rs[i]["se_loss_model"]) for i in o])
    def fit(y):
        i = int(np.argmin(y)); j = slice(max(0, i - 2), min(len(t), i + 3))
        p = np.polyfit(np.log(t[j]), y[j], 2)
        return float(np.exp(-p[1] / (2 * p[0]))) if p[0] > 0 else float(t[i])
    out.append(dict(kind=key[0], s=key[1], v=key[2], tau_sim=fit(ls), tau_fit_model=fit(lm),
                    tau_model=float(rs[0]["tau_star_model_ms"]), loss_min_sim=float(ls.min()), n=len(t)))
for x in out:
    print(x)
for kind, var in (("diff", "s"), ("drift", "v")):
    xs = [x for x in out if x["kind"] == kind]
    if len(xs) >= 2:
        X = np.log([x[var] for x in xs])
        for k in ("tau_sim", "tau_model"):
            print(kind, k, "slope vs log", var, np.polyfit(X, np.log([x[k] for x in xs]), 1)[0])
