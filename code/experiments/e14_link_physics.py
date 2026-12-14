"""E14 - Physical size of the paths that bypass the RIS, value of the UAV, and
user-antenna pointing (revision 3; deterministic, no Monte Carlo).

E10/E12 parametrize a bypass path by its power K dB below the RIS path. Here K is
derived from the geometry of E11/E12 with the same link budget (10 dBm, 30-dBi
antennas, 100 MHz, NF 7 dB, absorption 1e-3 Np/m) and a parabolic antenna pattern
with a 30-dB floor (the shape of the 3GPP TR 38.901 element pattern),
    A(psi) = min(12 (psi / psi_3dB)^2, 30) dB,  psi_3dB = sqrt(41253 / G) = 6.4 deg.
While the UAV link is in use both antennas point at the UAV, so a path from any
other direction is attenuated by both patterns. Three bypass paths are evaluated
along the car pass (x = 5 ... 20 m, i.e. 0.5 s at 30 m/s):
    direct  BS -> car through an obstacle of loss L_b (dB)
    ground  BS -> ground -> car, reflection coefficient 0.6 (as in E12 'multi')
    wall    BS -> wall at y = 28 m -> car, coefficient 0.4 (as in E12 'multi')
Value of the UAV: without the UAV the two antennas point at each other and the
link is the direct path through the obstacle; its SNR is compared with the RIS link.
Pointing: angular rate of the UAV seen from the car and the gain lost by a
pointing error psi ~ Rayleigh(sigma) of the roof antenna.
Size of the RIS (revision 4): the break-even blockage loss above which the RIS
link beats the direct link, for N = 96 ... 256 cells per side (same geometry).
Pattern floor (revision 5): TR 38.901 is specified up to 100 GHz, so its shape is
used only as a generic gain-scaled pattern; the bypass powers K are recomputed
for floors of 20, 25, 30, 35 and 40 dB.

Usage: python e14_link_physics.py
Output: results/e14_bypass_paths.csv, results/e14_value_uav.csv, results/e14_pointing.csv,
        results/e14_ris_size.csv, results/e14_floor.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from selfsense.geometry import Scenario                         # noqa: E402
import e3_tracking as e3                                         # noqa: E402
import e11_vehicle as e11                                        # noqa: E402

PT_W = 0.01                     # 10 dBm
G_LIN = 1000.0                  # 30 dBi, BS and user
NOISE_W = 1.380649e-23 * 290 * 1e8 * 10 ** 0.7
PSI3 = np.sqrt(41253.0 / G_LIN)  # deg
A_MAX = 30.0
Y_WALL = 28.0
GAMMA_GROUND, GAMMA_WALL = 0.6, 0.4
L_B = (0.0, 20.0, 30.0, 40.0, 50.0, 60.0)
SIZES = (96, 128, 160, 192, 256)
FLOORS = (20.0, 25.0, 30.0, 35.0, 40.0)


def att_db(psi_deg):
    return np.minimum(12.0 * (np.asarray(psi_deg) / PSI3) ** 2, A_MAX)


def angle_deg(a, b):
    c = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def friis_snr_db(d, lam, kappa, gamma=1.0):
    p = PT_W * G_LIN ** 2 * (lam / (4 * np.pi * d)) ** 2 * np.exp(-kappa * d) * gamma ** 2
    return float(10 * np.log10(p / NOISE_W))


def bypass_rows():
    rows = []
    for x in np.linspace(5.0, 20.0, 31):
        pU = np.array([x, 20.0, 1.5])
        sc = Scenario(Na=e11.NA, pB=e11.PB, pU=pU, q=e11.Q)
        lam, ka = sc.lam, sc.kappa
        snr_ris = e11.link_snr_db(sc)
        pB, q = sc.pB, sc.q
        # direct path (pointed antennas): BS boresight -> UAV, car boresight -> UAV
        d_dir = np.linalg.norm(pU - pB)
        psiB = angle_deg(q - pB, pU - pB)
        psiU = angle_deg(q - pU, pB - pU)
        snr_dir_free = friis_snr_db(d_dir, lam, ka)
        # ground bounce: image of the car below ground; wall bounce: image of the car across the wall
        out = dict(x_m=x, snr_ris_db=snr_ris, d_direct_m=d_dir, snr_direct_los_db=snr_dir_free,
                   psi_bs_direct_deg=psiB, psi_car_direct_deg=psiU,
                   att_direct_db=float(att_db(psiB) + att_db(psiU)))
        for name, img, gam in (("ground", pU * np.array([1, 1, -1.0]), GAMMA_GROUND),
                               ("wall", np.array([x, 2 * Y_WALL - 20.0, 1.5]), GAMMA_WALL)):
            d = np.linalg.norm(img - pB)
            dep = img - pB                                         # leaves the BS toward the image
            src = pB * (np.array([1, 1, -1.0]) if name == "ground" else 1.0)
            if name == "wall":
                src = np.array([pB[0], 2 * Y_WALL - pB[1], pB[2]])
            arr = src - pU                                         # arrives at the car from the BS image
            a = float(att_db(angle_deg(q - pB, dep)) + att_db(angle_deg(q - pU, arr)))
            snr = friis_snr_db(d, lam, ka, gam)
            out[f"K_{name}_db"] = snr_ris - (snr - a)
            out[f"att_{name}_db"] = a
        for lb in L_B:
            out[f"K_direct_Lb{int(lb)}_db"] = snr_ris - (snr_dir_free - lb - out["att_direct_db"])
        rows.append(out)
    return rows


def main():
    rows = bypass_rows()
    with open(e3.OUT / "e14_bypass_paths.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # value of the UAV: re-pointed direct link through the obstacle versus the RIS link
    vrows = []
    for r in (rows[0], rows[len(rows) // 2], rows[-1]):
        se_ris = np.log2(1 + 10 ** (r["snr_ris_db"] / 10))
        for lb in L_B:
            snr_nu = r["snr_direct_los_db"] - lb
            vrows.append(dict(x_m=r["x_m"], L_b_db=lb, snr_no_uav_db=snr_nu, se_no_uav=np.log2(1 + 10 ** (snr_nu / 10)),
                              snr_ris_db=r["snr_ris_db"], se_ris=se_ris,
                              breakeven_Lb_db=r["snr_direct_los_db"] - r["snr_ris_db"]))
    with open(e3.OUT / "e14_value_uav.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(vrows[0]))
        wr.writeheader()
        wr.writerows(vrows)

    # size of the RIS: SNR of the RIS link and break-even blockage loss along the pass
    srows = []
    for na in SIZES:
        for x in (5.0, 12.5, 20.0):
            pU = np.array([x, 20.0, 1.5])
            sc = Scenario(Na=na, pB=e11.PB, pU=pU, q=e11.Q)
            snr_ris = e11.link_snr_db(sc)
            snr_dir = friis_snr_db(np.linalg.norm(pU - sc.pB), sc.lam, sc.kappa)
            srows.append(dict(N=na, aperture_mm=1e3 * na * sc.lam / 2, x_m=x, snr_ris_db=snr_ris,
                              snr_direct_los_db=snr_dir, breakeven_Lb_db=snr_dir - snr_ris))
    with open(e3.OUT / "e14_ris_size.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(srows[0]))
        wr.writeheader()
        wr.writerows(srows)

    # pattern floor: bypass powers for other sidelobe floors (both ends)
    global A_MAX
    a0, frows = A_MAX, []
    for fl in FLOORS:
        A_MAX = fl
        rr = bypass_rows()
        frows.append(dict(floor_db=fl, **{f"{k}_{m}": f(r[k] for r in rr)
                                          for k in ("K_direct_Lb0_db", "K_ground_db", "K_wall_db")
                                          for m, f in (("min", min), ("max", max))}))
    A_MAX = a0
    with open(e3.OUT / "e14_floor.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(frows[0]))
        wr.writeheader()
        wr.writerows(frows)

    # pointing: angular rate of the UAV seen from the car (30 m/s) and loss of a pointing error
    xs = np.linspace(-40.0, 40.0, 8001)
    dirs = np.stack([e11.Q - np.array([x, 20.0, 1.5]) for x in xs])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dang = np.degrees(np.arccos(np.clip(np.sum(dirs[1:] * dirs[:-1], axis=1), -1, 1)))
    rate = dang / ((xs[1] - xs[0]) / 30.0)
    rng = np.random.default_rng(14)
    prow = []
    for sig in (0.5, 1.0, 2.0, 3.0):
        psi = sig * np.sqrt(rng.standard_normal(200000) ** 2 + rng.standard_normal(200000) ** 2)
        loss = att_db(psi)
        prow.append(dict(sigma_deg=sig, mean_loss_db=float(loss.mean()), p99_loss_db=float(np.quantile(loss, 0.99)),
                         max_rate_deg_s_30mps=float(rate.max()), psi3db_deg=PSI3,
                         rotation_in_3_slots_deg=float(rate.max() * 3e-6)))
    with open(e3.OUT / "e14_pointing.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(prow[0]))
        wr.writeheader()
        wr.writerows(prow)

    r0 = rows[0]
    print(f"psi3dB={PSI3:.2f} deg; RIS SNR {min(r['snr_ris_db'] for r in rows):.2f}..{max(r['snr_ris_db'] for r in rows):.2f} dB; "
          f"direct LOS SNR {min(r['snr_direct_los_db'] for r in rows):.1f}..{max(r['snr_direct_los_db'] for r in rows):.1f} dB")
    for k in ("att_direct_db", "K_ground_db", "K_wall_db", "K_direct_Lb0_db", "K_direct_Lb20_db", "K_direct_Lb40_db"):
        v = [r[k] for r in rows]
        print(f"{k}: {min(v):.1f} .. {max(v):.1f}")
    print("break-even L_b:", ", ".join(f"{v['breakeven_Lb_db']:.1f}" for v in vrows[::len(L_B)]))
    for v in vrows[:len(L_B)]:
        print(f"L_b={v['L_b_db']:.0f}: no-UAV SNR {v['snr_no_uav_db']:.1f} dB SE {v['se_no_uav']:.2f} | RIS SE {v['se_ris']:.2f}")
    for p in prow:
        print(p)
    for fr in frows:
        print(f"floor {fr['floor_db']:.0f} dB: K direct(L_b=0) {fr['K_direct_Lb0_db_min']:.1f}..{fr['K_direct_Lb0_db_max']:.1f}, "
              f"ground {fr['K_ground_db_min']:.1f}..{fr['K_ground_db_max']:.1f}, wall {fr['K_wall_db_min']:.1f}..{fr['K_wall_db_max']:.1f}")
    for na in SIZES:
        v = [r for r in srows if r["N"] == na]
        print(f"N={na} ({v[0]['aperture_mm']:.0f} mm): RIS SNR {min(r['snr_ris_db'] for r in v):.1f}..{max(r['snr_ris_db'] for r in v):.1f} dB, "
              f"break-even L_b {min(r['breakeven_Lb_db'] for r in v):.1f}..{max(r['breakeven_Lb_db'] for r in v):.1f} dB")


if __name__ == "__main__":
    main()
