"""Figures added in the revision (same style as make_figures.py).

fig_e4b_exponent: loss versus interval for the diffusion cases, and the fitted
                  optimum interval versus the disturbance scale (exponents).
fig_e2f_energy:   pilot energy each scheme needs for the probe's accuracy.
Run:  python experiments/make_figures_rev.py   (from the code/ folder)
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from make_figures import COL, MRK, LS, RES, W2, plt, save   # noqa: E402


def tau_fits():
    """Simulated and model optimum per case, from e4b_analyse.py."""
    out = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(__file__), "e4b_analyse.py")],
                         capture_output=True, text=True, check=True).stdout
    return pd.DataFrame([eval(l) for l in out.splitlines() if l.startswith("{")])


def fig_exponent():
    from matplotlib.lines import Line2D
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "e4b_exponent_*.csv"))))
    fits = tau_fits()
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    ax = axs[0]
    hs = []
    for i, s in enumerate((1.0, 4.0, 16.0)):
        d = df[(df.kind == "diff") & (df.q_scale == s)].sort_values("tau_ms")
        ax.loglog(d.tau_ms, d.se_loss_sim, color=COL[i], marker=MRK[i], ls="none")
        ax.loglog(d.tau_ms, d.se_loss_model, color=COL[i], ls=LS[i], lw=1.0)
        f = fits[(fits.kind == "diff") & (fits.s == s)].iloc[0]
        ax.axvline(f.tau_sim, color=COL[i], lw=0.6, ls=":")
        lab = r"$\mathbf{Q}$" if s == 1 else rf"${s:g}\,\mathbf{{Q}}$"
        hs.append(Line2D([], [], color=COL[i], marker=MRK[i], ls=LS[i], lw=1.0, label=lab))
    ax.set_xlabel(r"Sensing interval $\tau$ (ms)")
    ax.set_ylabel("Spectral-efficiency loss vs. genie (bit/s/Hz)")
    ax.set_title("(a) Attitude diffusion, $v=0$", fontsize=9)
    ax.grid(True, which="major")
    ax.legend(handles=hs, frameon=False, loc="upper left")

    ax = axs[1]
    groups = (("diff", "s", 1.0, r"diffusion, $\mathbf{Q}$ scale", "-1/2"),
              ("drift", "v", 1.4, "drift, $v/1.4$ m/s", "-2/3"))
    hs = []
    for i, (kind, var, ref, lab, th) in enumerate(groups):
        f = fits[fits.kind == kind].sort_values(var)
        x = f[var].values / ref
        p = np.polyfit(np.log(x), np.log(f.tau_sim.values), 1)[0]
        ax.loglog(x, f.tau_sim, color=COL[i], marker=MRK[i], ls="none")
        ax.loglog(x, f.tau_model, color=COL[i], ls=LS[i], lw=1.0)
        hs.append(Line2D([], [], color=COL[i], marker=MRK[i], ls=LS[i], lw=1.0,
                         label=f"{lab}: slope ${p:.2f}$ (theory ${th}$)"))
    ax.set_xlabel(r"Relative disturbance (scale of $\mathbf{Q}$ or speed)")
    ax.set_ylabel(r"Optimal interval $\tau^\star$ (ms)")
    ax.set_title("(b) Exponent of the law", fontsize=9)
    ax.set_xlim(0.8, 20)
    ax.set_ylim(1.5, 22)
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(ScalarFormatter())
        a_.set_minor_formatter(NullFormatter())
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_yticks([2, 4, 8, 16])
    ax.grid(True, which="major")
    ax.legend(handles=hs, frameon=False, fontsize=6.8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_e4b_exponent")


def fig_energy():
    # revision 3: e16 repeats E2f with the same draws and adds the beam pairs
    # inverted on the exact beam (matched); fall back to e2f if e16 is missing
    f16 = os.path.join(RES, "e16_abp_matched.csv")
    df = pd.read_csv(f16 if os.path.exists(f16) else os.path.join(RES, "e2f_energy.csv"))
    df["K"] = df.K_db.fillna(-1)
    best = df.groupby(["snr_db", "K", "method"]).rel_energy.min().reset_index()
    cases = [(14.0, -1), (0.0, -1), (-5.0, -1), (-10.0, -1), (14.0, 5.0), (0.0, 5.0), (-5.0, 5.0)]
    names = ["three", "anti", "abp", "abp_anti", "abp_m", "abp_anti_m"]
    labels = ["Three-slot probe (3)", "Antipodal probe (6)", "ABP, Gaussian inv. (4)",
              "Antip. ABP, Gaussian inv. (8)", "ABP, matched inv. (4)", "Antip. ABP, matched inv. (8)"]
    names = [m for m in names if m in set(best.method)]
    fig, ax = plt.subplots(figsize=(W2, 2.7))
    w = 0.8 / len(names)
    for j, m in enumerate(names):
        lab = labels[["three", "anti", "abp", "abp_anti", "abp_m", "abp_anti_m"].index(m)]
        y = [best[(best.snr_db == s) & (best.K == k) & (best.method == m)].rel_energy.iloc[0] for s, k in cases]
        ax.bar(np.arange(len(cases)) + (j - (len(names) - 1) / 2) * w, y, w, color=COL[j % len(COL)], label=lab,
               hatch=["", "///", "", "...", "xx", "\\\\"][j], edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#6b6b6b", lw=0.6, ls=":")
    ax.axvline(3.5, color="#9c9c9c", lw=0.6)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"{s:g} dB".replace("-", "−") for s, _ in cases])
    ax.text(1.5, 1500, "no bypass path", ha="center", fontsize=7.5, color="#6b6b6b")
    ax.text(5.0, 1500, "bypass path, $K=5$ dB", ha="center", fontsize=7.5, color="#6b6b6b")
    ax.set_ylim(0.5, 4000)
    ax.set_xlabel("Link SNR")
    ax.set_ylabel("Pilot energy for equal\naccuracy (relative to probe)")
    ax.grid(True, axis="y", which="major")
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig_e2f_energy")


if __name__ == "__main__":
    fig_exponent()
    fig_energy()
