"""E5 statistics clustered by flight.

Windows of the same flight are correlated, so the 18 flights are treated as
the independent units: per-flight outage (mean over its windows), the number
of flights with any outage and its exact 95% upper bound, and a cluster
bootstrap (resampling flights) 95% CI of the mean outage.
Input: results/e5_per_window.csv. Output: results/e5_flight_stats.csv
"""
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import beta

RES = pathlib.Path(__file__).resolve().parents[2] / "results"


def main():
    d = pd.read_csv(RES / "e5_per_window.csv")
    rng = np.random.default_rng(5)
    rows = []
    for (na, v, sch), g in d.groupby(["Na", "v_mps", "scheme"]):
        per_f = g.groupby("flight").outage_frac.mean().values          # 18 flights
        F = per_f.size
        k = int(np.sum(g.groupby("flight").outage_frac.max().values > 0))
        boot = rng.choice(per_f, size=(5000, F), replace=True).mean(axis=1)
        rows.append(dict(Na=na, v_mps=v, scheme=sch, flights=F, flights_with_outage=k,
                         flight_any_ci_hi=float(beta.ppf(0.975, k + 1, F - k)) if k < F else 1.0,
                         outage_mean=float(per_f.mean()),
                         outage_ci_lo=float(np.quantile(boot, 0.025)),
                         outage_ci_hi=float(np.quantile(boot, 0.975)),
                         outage_flight_min=float(per_f.min()), outage_flight_max=float(per_f.max())))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "e5_flight_stats.csv", index=False)
    print(out[out.scheme.isin(["periodic_5", "periodic", "user_only", "sensor", "abp", "proposed"])]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
