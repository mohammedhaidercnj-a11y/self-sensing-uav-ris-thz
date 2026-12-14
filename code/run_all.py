"""Run every experiment, the check, and rebuild the figures.

Usage (from the code/ folder):  python run_all.py
Time: about 10-12 hours on two cores on a laptop (E3, E7, E9 and E10 take most of it).
"""
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
STEPS = [
    "tests/test_kappa.py",
    "experiments/e1_unification.py",
    "experiments/e1b_curvature.py",
    "experiments/e1c_curvature_wide.py",
    "experiments/e2_duality.py",
    "experiments/e2b_robust.py",
    "experiments/e3_tracking.py",
    "experiments/e3b_imu_sweep.py",
    "experiments/e3c_gnss_sweep.py",
    "experiments/e4_sensing_rate.py",
    "experiments/e6_hardware.py",
    "experiments/e7_geometries.py",
    "experiments/e8_snr_sweep.py",
    "experiments/e9_large_ris.py",
    "experiments/e2c_full_fim.py",
    "experiments/e2d_nuisance.py",
    "experiments/e2d_wide.py",
    "experiments/e10_impairments.py",
    "experiments/e11_vehicle.py",
    "experiments/e12_integrated.py main",
    "experiments/e12_integrated.py sweeps",
    "experiments/e12_integrated.py latency",
    "experiments/e12_integrated.py stress",
    "experiments/e12_integrated.py reappear",
    "experiments/e12_integrated.py reappear2",
    "experiments/e12_integrated.py design",
    "experiments/e12_integrated.py design2",
    "experiments/e12_integrated.py ekftune",
    "experiments/e12_integrated.py ekf",
    "experiments/e12_integrated.py ekf2",
    "experiments/e12_integrated.py ekf3",
    "experiments/e8b_ekf_snr.py tune",
    "experiments/e8b_ekf_snr.py main 1.0",
    "experiments/e1d_b_validity.py",
    # revision: codebook baseline, adaptive loop + EKF, low SNR (Table tab:rev);
    # one process per configuration -> results/e12_rev_<i>.csv (they can run in parallel)
    "experiments/e12_integrated.py rev 0",
    "experiments/e12_integrated.py rev 1",
    "experiments/e12_integrated.py rev 2",
    "experiments/e12_integrated.py rev 3",
    "experiments/e12_integrated.py rev 4",
    "experiments/e12_integrated.py rev 5",
    "experiments/e12_integrated.py rev 6",
    # paper's E13: rotor vibration, bounded (OU) jitter, codebook tracking
    "experiments/e13_vibration.py vib",
    "experiments/e13_vibration.py ou",
    "experiments/e13_vibration.py hbt",
    # revision: rotor-aware feed-forward, equal-energy test, exponent law,
    # imperfect inversion, antipodal beam pair and its offset sweep
    "experiments/e13_vibration.py harm",
    "experiments/e2f_energy.py",
    *[f"experiments/e4b_exponent.py {i}" for i in range(6)],
    "experiments/e4b_analyse.py",
    "experiments/e10_impairments.py kfair",
    "experiments/e10_impairments.py cell",
    *[f"experiments/e12_integrated.py fair {i}" for i in range(7)],
    *[f"experiments/e12_integrated.py abpdelta {i}" for i in range(12)],
    "experiments/fig_system.py",
    # revision 3: matched-inversion beam pairs, per-surface link budget and tau*,
    # physical bypass paths / value of the UAV / pointing, wideband squint, flight table
    "experiments/e16_abp_matched.py",
    *[f"experiments/e12_integrated.py matched {i}" for i in range(7)],
    *[f"experiments/e3d_linkbudget.py {i}" for i in range(9)],
    "experiments/e14_link_physics.py",
    *[f"experiments/e15_wideband.py {i}" for i in range(5)],
    # revision 4: extra-slot pilot energy (analysis of E16), standby path under intermittent blockage
    "experiments/e16b_extra_slots.py",
    "experiments/e17_blockage_standby.py",
]

DATA = HERE.parent / "data" / "risdataset"

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    script, *args = step.split()
    r = subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"Step failed: {step}")
if DATA.exists():
    print("\n=== experiments/e5_flight_replay.py ===", flush=True)
    subprocess.run([sys.executable, str(HERE / "experiments/e5_flight_replay.py"), str(DATA)], cwd=HERE, check=True)
    print("\n=== experiments/e5_flight_stats.py ===", flush=True)
    subprocess.run([sys.executable, str(HERE / "experiments/e5_flight_stats.py")], cwd=HERE, check=True)
    print("\n=== experiments/e5c_flight_table.py ===", flush=True)
    subprocess.run([sys.executable, str(HERE / "experiments/e5c_flight_table.py"), str(DATA)], cwd=HERE, check=True)
else:
    print("\nE5 skipped: extract risdataset.zip (Zenodo record 23011126) into ../data/risdataset")
print("\n=== experiments/make_figures.py ===", flush=True)
subprocess.run([sys.executable, str(HERE / "experiments/make_figures.py")], cwd=HERE, check=True)
print("\nAll steps finished. Results in ../results, figures in ../figures.")
