"""E5 - Replay of real UAV-mounted RIS flight poses with a moving user.

Pose source: LIVE-RIS dataset (Mueller, Weinberger, Sezgin, Moennigmann),
Zenodo record 23011126, CC BY 4.0. We use the motion-capture (MCS) RIS pose
files: 3 scenarios x 3 RIS modes x 2 flights = 18 traces of 10 s at 50 Hz.
Each trace is cut into 0.5-s windows; the pose error of a window is the
deviation from its first sample (translation in metres; small-angle rotation
vector of the body-frame attitude increment R(t0)^T R(t), with R built from the
XYZ (roll-pitch-yaw) Euler angles; position increment rotated from NWU into the
body frame and then into the simulated RIS frame), interpolated to the 1-ms step.
Only the measured MOTION is reused; the channel is our 300-GHz model.

The dataset is not redistributed here: download risdataset.zip from Zenodo
and extract it, then run
    python experiments/e5_flight_replay.py <path-to-extracted-risdataset>

Schemes as in E3, plus 5-ms periodic refresh and the power-only ABP baseline;
Per-window results are also written (results/e5_per_window.csv) so that
statistics can be clustered by flight: windows of one flight are not independent. The sensor-aided baseline now also senses the UAV position
(RTK-GNSS, 2 cm), because real hover drift is centimetre-scale.
Output: results/e5_flight_replay.csv
"""
from __future__ import annotations

import csv
import glob
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                         # noqa: E402
from selfsense.sensitivity import setup                         # noqa: E402
from selfsense.probes import dominant_basis, sign_probes        # noqa: E402
import e3_tracking as e3                                         # noqa: E402

WIN = 0.5            # window length [s]


# Mounting: the panel lies in the UAV body x-y plane and faces down (dataset
# README, Fig. 3), so the RIS body axes are (x_b, -y_b, -z_b): a rotation by pi
# about x_b, with our panel normal as the third axis.
C_MOUNT = np.diag([1.0, -1.0, -1.0])
EULER = "xyz"       # extrinsic x-y-z = R_z(yaw) R_y(pitch) R_x(roll), ArduPilot/aerospace convention


def window_increments(t, rpy, xyz, t0, tq, R_sim, euler=EULER):
    """Pose increments of one window, expressed for the simulated RIS.

    R(t) is built from the Euler angles; the attitude increment is the body-frame
    rotation R(t0)^T R(t), mapped to the RIS body axes and converted to a
    rotation vector (our e[3:], right-relative); the position increment is
    rotated from NWU into the body frame at t0, mapped to the RIS axes and then
    into the world frame of the simulation (our e[:3])."""
    from scipy.spatial.transform import Rotation as Rot
    ang = np.stack([np.interp(t0 + tq, t, np.unwrap(rpy[:, j])) for j in range(3)], axis=1)
    pos = np.stack([np.interp(t0 + tq, t, xyz[:, j]) for j in range(3)], axis=1)
    R = Rot.from_euler(euler, ang)
    R0 = R[0]
    w_b = (R0.inv() * R).as_rotvec()                      # body-frame increments
    dp_b = R0.inv().apply(pos - pos[0])
    E = np.empty((tq.size, 6))
    E[:, 3:] = w_b @ C_MOUNT.T
    E[:, :3] = (dp_b @ C_MOUNT.T) @ R_sim.T
    return E


def load_windows(root, R_sim, euler=EULER, legacy=False):
    files = sorted(glob.glob(str(pathlib.Path(root) / "Scenario_*" / "*" / "Flight*" / "*_MCS_RISPose_*.csv")))
    if not files:
        sys.exit(f"No MCS_RISPose files under {root}")
    tq = np.arange(0.0, WIN + 1e-9, e3.DT)
    wins, owner = [], []
    for fi, f in enumerate(files):
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        t = a[:, 0] - a[0, 0]
        rpy, xyz = a[:, 1:4], a[:, 4:7]
        n_w = int(np.floor(t[-1] / WIN))
        for k in range(n_w):
            t0 = k * WIN
            if legacy:                                    # earlier approximation, kept for comparison
                E = np.empty((tq.size, 6))
                for j in range(3):
                    E[:, j] = np.interp(t0 + tq, t, xyz[:, j]) - np.interp(t0, t, xyz[:, j])
                    E[:, 3 + j] = np.interp(t0 + tq, t, rpy[:, j]) - np.interp(t0, t, rpy[:, j])
            else:
                E = window_increments(t, rpy, xyz, t0, tq, R_sim, euler)
            wins.append(E)
            owner.append(fi)
    return files, np.stack(wins), np.array(owner)   # W x steps x 6, flight id per window


def replay(sc, Ewin, v, rng, tau=e3.TAU, t_ref=e3.T_REF, sig_imu=e3.SIG_IMU, sig_gnss=e3.SIG_GNSS):
    bt = e3.Batch(sc)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    P = sign_probes(G2)
    B = (P * w) @ G2
    mu = np.array([w @ (G2[:, k] - w @ G2[:, k]) ** 2 for k in range(2)])
    delta = 1.0 / np.sqrt(2 * mu)
    L0, A0 = bt.geometry(np.zeros((1, 6)), np.zeros((1, 3)))
    href = abs(bt.h(bt.focus(L0), L0, A0)[0])
    sigma = href / np.sqrt(e3.SNR_PILOT)
    T = Ewin.shape[0]
    ang = rng.uniform(0, 2 * np.pi, T)
    vel = v * np.stack([np.cos(ang), np.sin(ang), np.zeros(T)], axis=1)
    D = np.zeros((T, 3))
    theta0 = np.repeat(bt.focus(L0), T, axis=0)
    th = {k: theta0.copy() for k in ("static", "periodic", "periodic_5", "user_only", "sensor", "abp", "proposed")}
    E_ref = np.zeros((T, 6))
    D_gnss, Eq_gnss, t_gnss = D.copy(), np.zeros((T, 3)), 0.0
    names = list(th) + ["genie"]
    gains = {k: [] for k in names}
    steps = Ewin.shape[1] - 1
    k_tau, k_ref = int(round(tau / e3.DT)), int(round(t_ref / e3.DT))
    k_gnss = int(round(e3.T_GNSS / e3.DT))
    noise = lambda: sigma * (rng.standard_normal(T) + 1j * rng.standard_normal(T)) / np.sqrt(2)
    for k in range(1, steps + 1):
        t = k * e3.DT
        E = Ewin[:, k, :]
        D = D + vel * e3.DT
        L, A = bt.geometry(E, D)
        Ag = A.sum(axis=1)
        if k % k_ref == 0:
            th["periodic"] = bt.focus(L)
            E_ref = E.copy()
        if k % 5 == 0:
            th["periodic_5"] = bt.focus(L)
        Lu, _ = bt.geometry(E_ref, D)
        th["user_only"] = bt.focus(Lu)
        if k % k_gnss == 0:
            D_gnss = D + sig_gnss * rng.standard_normal((T, 3))
            Eq_gnss = E[:, :3] + sig_gnss * rng.standard_normal((T, 3))
            t_gnss = t
        E_hat = np.empty_like(E)
        E_hat[:, 3:] = E[:, 3:] + sig_imu * rng.standard_normal((T, 3))
        E_hat[:, :3] = Eq_gnss
        Ls, _ = bt.geometry(E_hat, D_gnss + vel * (t - t_gnss))
        th["sensor"] = bt.focus(Ls)
        if k % k_tau == 0:
            thp = th["proposed"]
            y0 = bt.h(thp, L, A) + noise()
            yk = np.stack([bt.h(thp, L, A, pattern=P[i]) + noise() for i in range(2)], axis=1)
            z = np.arctan(-np.imag(yk / y0[:, None]))
            th["proposed"] = np.mod(thp + np.linalg.solve(B, z.T).T @ G2.T, 2 * np.pi)
            tha = th["abp"]
            c_abp = np.zeros((T, 2))
            for i in range(2):
                pp = np.abs(bt.h(tha + delta[i] * G2[:, i], L, A) + noise()) ** 2
                pm = np.abs(bt.h(tha - delta[i] * G2[:, i], L, A) + noise()) ** 2
                r = np.clip((pp - pm) / (pp + pm), -0.999, 0.999)
                c_abp[:, i] = np.arctanh(r) / (2 * mu[i] * delta[i])
            th["abp"] = np.mod(tha + c_abp @ G2.T, 2 * np.pi)
        for name in th:
            gains[name].append(np.abs(bt.h(th[name], L, A)) ** 2 / Ag ** 2)
        gains["genie"].append(np.ones(T))
    thr = 10 ** (-e3.OUTAGE_LOSS_DB / 10)
    rows = []
    rng_ci = np.random.default_rng(2)
    for name in names:
        G = np.array(gains[name])
        row = dict(Na=sc.Na, v_mps=v, scheme=name, windows=T)
        row.update(e3.ci_stats(G, thr, rng_ci))
        row.update(gain_mean=float(G.mean()), gain_p01=float(np.quantile(G, 0.01)))
        row["_per_window"] = np.mean(G < thr, axis=0)          # outage fraction per window
        rows.append(row)
    return rows


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[1] / "data" / "risdataset")
    R_sim = Scenario().attitude()
    files, W, owner = load_windows(root, R_sim)
    _, W_old, _ = load_windows(root, R_sim, legacy=True)
    _, W_alt, _ = load_windows(root, R_sim, euler="XYZ")
    def rel(a, b):
        return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))) / np.sqrt(np.mean(np.sum(b ** 2, axis=-1))))
    print("frame check (rms relative difference over all windows and steps):"
          f" rotation old-vs-new {rel(W_old[..., 3:] @ C_MOUNT.T, W[..., 3:]):.4f},"
          f" rotation intrinsic-vs-extrinsic {rel(W_alt[..., 3:], W[..., 3:]):.4f},"
          f" |translation| old-vs-new {rel(np.linalg.norm(W_old[..., :3], axis=-1, keepdims=True), np.linalg.norm(W[..., :3], axis=-1, keepdims=True)):.4f}",
          flush=True)
    with open(e3.OUT / "e5_frame_check.csv", "w") as fh:
        fh.write("quantity,rms_relative_difference\n")
        fh.write(f"rotation_old_vs_new,{rel(W_old[..., 3:] @ C_MOUNT.T, W[..., 3:])}\n")
        fh.write(f"rotation_intrinsic_vs_extrinsic,{rel(W_alt[..., 3:], W[..., 3:])}\n")
        fh.write(f"translation_norm_old_vs_new,{rel(np.linalg.norm(W_old[..., :3], axis=-1, keepdims=True), np.linalg.norm(W[..., :3], axis=-1, keepdims=True))}\n")
    att = np.rad2deg(np.sqrt((W[:, -1, 3:] ** 2).mean(axis=0)))
    pos = 1e3 * np.sqrt((W[:, -1, :3] ** 2).mean(axis=0))
    print(f"{len(files)} traces, {W.shape[0]} windows; rms change over {WIN}s: "
          f"attitude {np.round(att, 2)} deg, position {np.round(pos, 1)} mm", flush=True)
    names = [pathlib.Path(f).name for f in files]
    rng = np.random.default_rng(20261210)
    rows, perwin = [], []
    for Na in (24, 48):
        for v in (0.0, 1.4, 5.0):
            r = replay(Scenario(Na=Na), W, v, rng)
            for x in r:
                pw = x.pop("_per_window")
                for wi, (fr, fid) in enumerate(zip(pw, owner)):
                    perwin.append(dict(Na=Na, v_mps=v, scheme=x["scheme"], window=wi,
                                       flight=int(fid), flight_file=names[fid], outage_frac=float(fr)))
            rows += r
            print(f"Na={Na} v={v}  " + "  ".join(
                f"{x['scheme']}: P1={x['outage']:.4f} g01={x['gain_p01']:.3f}" for x in r), flush=True)
    out = e3.OUT / "e5_flight_replay.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(e3.OUT / "e5_per_window.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(perwin[0]))
        wr.writeheader()
        wr.writerows(perwin)


if __name__ == "__main__":
    main()
