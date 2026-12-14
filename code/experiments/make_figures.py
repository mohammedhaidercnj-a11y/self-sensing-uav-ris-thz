"""Build the paper figures from the CSV files in results/.

Every figure is saved twice in figures/: a vector PDF (for the LaTeX source,
as Elsevier asks) and a 600-dpi PNG (for quick viewing).
Run:  python experiments/make_figures.py   (from the code/ folder)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# Validated categorical order (blue, orange, aqua, yellow); markers and line
# styles carry identity too, so the figures also work in grayscale print.
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd8", "#d6336c"]  # validated, never cycled
MRK = ["o", "s", "^", "D", "v", "P"]
LS = ["-", "--", "-.", ":", "-", (0, (5, 1, 1, 1))]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.color": "#d9d9d9",
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
W1 = 3.3   # 0.6 x text width of elsarticle preprint (in)
W2 = 5.4   # full text width of elsarticle preprint, 390 pt (in)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=600)
    plt.close(fig)
    print("saved", name)


def fig_unification():
    df = pd.read_csv(os.path.join(RES, "e1_unification.csv"))
    sizes = [16, 48, 128, 256]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    for i, na in enumerate(sizes):
        d = df[df.Na == na]
        tr = d[d.axis.str.startswith("transverse")].groupby("dist_over_dF")[
            "leak_2d_fraction"].max()
        rd = d[d.axis == "radial"].set_index("dist_over_dF")["leak_2d_rel_transverse"]
        kw = dict(color=COL[i], marker=MRK[i], ls=LS[i], label=rf"$N_a={na}$")
        axs[0].loglog(tr.index, tr.values, **kw)
        axs[1].loglog(rd.index, rd.values, **kw)
    for ax in axs:
        ax.axvline(1.0, color="#9c9c9c", lw=0.6, ls=":")
        ax.grid(True, which="major")
        ax.set_xlabel(r"RIS–user distance / Fraunhofer distance, $d/d_F$")
    axs[0].text(1.08, axs[0].get_ylim()[0] * 3, "far field", fontsize=7.5, color="#6b6b6b")
    axs[0].set_ylabel("Transverse energy outside\n2-D tilt subspace (fraction)")
    axs[1].set_ylabel("Radial residual energy\nrelative to transverse")
    axs[0].set_title("(a) Transverse user motion", fontsize=9)
    axs[1].set_title("(b) Radial user motion", fontsize=9)
    axs[0].legend(frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, "fig_e1_unification")


def fig_fisher():
    df = pd.read_csv(os.path.join(RES, "e2_fisher.csv"))
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    ax.plot(df.Na, df.kappa_1, color=COL[0], marker=MRK[0], label=r"$\kappa_1$")
    ax.plot(df.Na, df.kappa_2, color=COL[1], marker=MRK[1], ls="--", label=r"$\kappa_2$")
    ax.axhline(1.5, color="#6b6b6b", lw=0.6, ls=":")
    ax.text(df.Na.iloc[-1], 1.5012, r"$\kappa=3/2$", ha="right", fontsize=7, color="#6b6b6b")
    ax.set_xscale("log", base=2)
    ax.set_xticks(df.Na)
    ax.set_xticklabels([f"{n}×{n}" for n in df.Na])
    ax.set_ylim(1.495, 1.51)
    ax.set_xlabel(r"RIS size $N_a\times N_a$")
    ax.set_ylabel(r"Fisher efficiency $\kappa=J/(\mathrm{SNR}\,\mu)$")
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_e2_kappa")


def fig_duality():
    df = pd.read_csv(os.path.join(RES, "e2_montecarlo.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    # (a) versus aperture at 20 ms
    a = df[df.age_ms == 20.0].sort_values("Na")
    x = np.arange(len(a))
    axs[0].semilogy(x, a.S_pre_mean, color=COL[1], marker=MRK[1], ls="--", label="before sensing")
    axs[0].semilogy(x, a.S_post_mean, color=COL[0], marker=MRK[0], label="after one-bit sensing (mean)")
    axs[0].semilogy(x, a.S_post_p99, color=COL[2], marker=MRK[2], ls="-.", label="after sensing (99th pct.)")
    axs[0].semilogy(x, a.bound, color="#262626", ls=":", lw=1.0, label=r"bound $2/(\kappa\,\mathrm{SNR}_\mathrm{p})$")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([f"{n}×{n}" for n in a.Na])
    axs[0].set_xlabel(r"RIS size $N_a\times N_a$ (state age 20 ms)")
    axs[0].set_title("(a) Dispersion vs. aperture", fontsize=9)
    # (b) versus state age at Na=24
    b = df[df.Na == 24].sort_values("age_ms")
    axs[1].loglog(b.age_ms, b.S_pre_mean, color=COL[1], marker=MRK[1], ls="--", label="before sensing")
    axs[1].loglog(b.age_ms, b.S_post_mean, color=COL[0], marker=MRK[0], label="after sensing (mean)")
    axs[1].loglog(b.age_ms, b.S_post_p99, color=COL[2], marker=MRK[2], ls="-.", label="after sensing (99th pct.)")
    axs[1].loglog(b.age_ms, b.bound, color="#262626", ls=":", lw=1.0, label="bound")
    axs[1].set_xlabel("State age since last sensing (ms), $N_a=24$")
    axs[1].set_title("(b) Dispersion vs. sensing interval", fontsize=9)
    for ax in axs:
        ax.set_ylabel(r"Phase dispersion $S$ (rad$^2$)")
        ax.grid(True, which="major")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_e2_duality")


def fig_tracking():
    df = pd.read_csv(os.path.join(RES, "e3_tracking.csv"))
    order = [("proposed", "Self-sensing (proposed)"), ("abp", "ABP, power only"),
             ("sensor", "IMU + RTK-GNSS"), ("periodic_5", "Refresh every 5 ms"),
             ("periodic", "Refresh every 50 ms")]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
    for ax, na in zip(axs, (24, 48)):
        d = df[df.Na == na]
        for i, (key, lab) in enumerate(order):
            s_ = d[d.scheme == key].sort_values("v_mps")
            loss = -10 * np.log10(np.clip(s_.gain_p01.values, 1e-3, None))
            ax.plot(s_.v_mps, loss, color=COL[i], marker=MRK[i], ls=LS[i], label=lab)
        ax.axhline(1.0, color="#9c9c9c", lw=0.6, ls=":")
        ax.set_ylim(0, 4)
        ax.set_xlabel("User speed (m/s)")
        ax.set_title(f"({'a' if na == 24 else 'b'}) RIS ${na}\\times{na}$", fontsize=9)
        ax.grid(True)
    axs[0].set_ylabel("Worst-1% loss vs. genie (dB)")
    axs[0].text(0.1, 1.1, "1-dB outage threshold", fontsize=7.5, color="#6b6b6b")
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_e3_tracking")


def fig_efficiency():
    df = pd.read_csv(os.path.join(RES, "e3_tracking.csv"))
    d = df[df.Na == 48]
    order = [("proposed", "Self-sensing (0.06% pilots)"), ("abp", "ABP (0.08%)"),
             ("sensor", "IMU + RTK-GNSS (no pilots)"), ("periodic_5", "Refresh 5 ms (46%)"),
             ("periodic_20", "Refresh 20 ms (12%)"), ("periodic", "Refresh 50 ms (4.6%)")]
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    g = d[d.scheme == "genie"].sort_values("v_mps")
    ax.plot(g.v_mps, g.se_bps_hz, color="#262626", ls=":", lw=1.0, label="Genie")
    for i, (key, lab) in enumerate(order):
        s_ = d[d.scheme == key].sort_values("v_mps")
        ax.plot(s_.v_mps, s_.se_bps_hz, color=COL[i], marker=MRK[i], ls=LS[i], label=lab)
    ax.set_xlabel("User speed (m/s)")
    ax.set_ylabel("Net spectral efficiency (bit/s/Hz)")
    ax.grid(True)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_e3_efficiency")


def fig_rate():
    df = pd.read_csv(os.path.join(RES, "e4_sensing_rate.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), sharey=True)
    for ax, na in zip(axs, (24, 48)):
        for i, v in enumerate((1.4, 5.0)):
            d = df[(df.Na == na) & (df.v_mps == v)].sort_values("tau_ms")
            ax.loglog(d.tau_ms, d.se_loss_sim, color=COL[i], marker=MRK[i], ls="none",
                      label=f"simulation, $v={v:g}$ m/s")
            ax.loglog(d.tau_ms, d.se_loss_model, color=COL[i], ls=LS[i], lw=1.0,
                      label=f"model, $v={v:g}$ m/s")
        ax.set_xlabel(r"Sensing interval $\tau$ (ms)")
        ax.set_title(f"({'a' if na == 24 else 'b'}) RIS ${na}\\times{na}$", fontsize=9)
        ax.grid(True, which="major")
    axs[0].set_ylabel("Spectral-efficiency loss vs. genie (bit/s/Hz)")
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_e4_rate")


def fig_flights():
    f_csv = os.path.join(RES, "e5_per_window.csv")
    if not os.path.exists(f_csv):
        print("fig_e5_flights skipped: run E5 first")
        return
    d = pd.read_csv(f_csv)
    d = d[(d.Na == 48) & (d.v_mps == 1.4)]
    order = [("proposed", "Self-sensing"), ("abp", "ABP"), ("sensor", "IMU + RTK-GNSS"),
             ("user_only", "Refresh 50 ms + known user"), ("periodic", "Refresh 50 ms")]
    fig, ax = plt.subplots(figsize=(W2, 2.5))
    for i, (key, lab) in enumerate(order):
        f = d[d.scheme == key].groupby("flight").outage_frac.mean() * 100
        ax.plot(f.index + 1 + (i - 2) * 0.08, f.values, color=COL[i], marker=MRK[i], ls="none",
                ms=4.5, label=lab)
    ax.set_xticks(range(1, 19))
    ax.set_xlabel("Flight (LIVE-RIS motion-capture trace)")
    ax.set_ylabel("Outage per flight (%)")
    ax.set_ylim(-1, 32)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    save(fig, "fig_e5_flights")


def fig_integrated():
    f_csv = os.path.join(RES, "e12_main.csv")
    f_npz = os.path.join(RES, "e12_main_trials.npz")
    if not (os.path.exists(f_csv) and os.path.exists(f_npz)):
        print("fig_e12_integrated skipped: run E12 (main) first")
        return
    d = pd.read_csv(f_csv)
    tr = np.load(f_npz)
    d["Kp"] = d.K.fillna(40.0)
    meth = [("three", "3 slots"), ("three_x2", "3 slots sent twice (6)"), ("antipodal", "Antipodal (6)"),
            ("adaptive", "Adaptive 3/6"), ("abp", "ABP (4)")]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
    # (a) distribution over trials of the worst-1% loss, 30 m/s, K = 10 dB
    cfgs = d[["v", "K"]].drop_duplicates().reset_index(drop=True)
    idx = int(cfgs[(cfgs.v == 30.0) & (cfgs.K == 10.0)].index[0])
    for i, (m, lab) in enumerate(meth):
        x = np.sort(tr[f"{idx}_{m}"])
        y = np.arange(1, x.size + 1) / x.size
        axs[0].step(x, y, where="post", color=COL[i], lw=1.5 if i else 2.6, ls=LS[i], label=lab,
                    zorder=3 if i == 1 else 2)
    axs[0].text(26, 0.5, "3 slots and\n3 slots ×2\nclipped at 30 dB", fontsize=6, ha="right", va="center",
                color="#555555")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Worst-1% loss per trial (dB)")
    axs[0].set_ylabel("Fraction of trials")
    axs[0].axvline(1.0, color="#bdbdbd", lw=0.8, ls="--")
    axs[0].set_title("(a) 30 m/s, $K$ = 10 dB", fontsize=9)
    axs[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    # (b) net SE relative to the genie versus K, 30 m/s
    g = d[(d.method == "genie") & (d.v == 30.0)].sort_values("Kp", ascending=False)
    for i, (m, lab) in enumerate(meth):
        x = d[(d.method == m) & (d.v == 30.0)].sort_values("Kp", ascending=False)
        rel = 100 * x.se.values / g.se.values
        lo = 100 * x.se_ci_lo.values / g.se.values
        hi = 100 * x.se_ci_hi.values / g.se.values
        pos = {40.0: 0, 20.0: 1, 10.0: 2, 5.0: 3}           # categorical: no bypass, then K = 20, 10, 5 dB
        xp = np.array([pos[k] for k in x.Kp]) + (i - 2) * 0.06
        axs[1].errorbar(xp[1:], rel[1:], yerr=[(rel - lo)[1:], (hi - rel)[1:]], color=COL[i], marker=MRK[i],
                        ms=4, lw=1.3, ls=LS[i], capsize=2, label=lab)
        axs[1].errorbar(xp[:1], rel[:1], yerr=[(rel - lo)[:1], (hi - rel)[:1]], color=COL[i], marker=MRK[i],
                        ms=4, lw=0, capsize=2)
    axs[1].axvline(0.5, color="#bdbdbd", lw=0.8, ls=":")
    axs[1].set_xticks([0, 1, 2, 3])
    axs[1].set_xticklabels(["none", "20", "10", "5"])
    axs[1].set_xlim(-0.4, 3.4)
    axs[1].set_xlabel("Bypass path below RIS path, $K$ (dB)")
    axs[1].set_ylabel("Net SE / genie (%)")
    axs[1].set_title("(b) 30 m/s", fontsize=9)
    axs[1].grid(True, axis="y")
    fig.tight_layout()
    save(fig, "fig_e12_integrated")


if __name__ == "__main__":
    fig_unification()
    fig_fisher()
    fig_duality()
    fig_tracking()
    fig_efficiency()
    fig_rate()
    fig_flights()
    fig_integrated()
