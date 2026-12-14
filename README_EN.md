# One Subspace for Two Motions: Self-Sensing UAV-Mounted RIS for Terahertz Vehicular Links — simulation code

This package reproduces every number, table and figure of the manuscript, including
the checks that the paper reports only as numbers in the text. Repository: https://github.com/mohammedhaidercnj-a11y/self-sensing-uav-ris-thz

## Layout

| Folder | Content |
|---|---|
| `code/selfsense/` | library: geometry, exact spherical-wave channel, sensitivities, one-bit probes, Fisher information, exact-beam ratio table for beam pairs (`abp.py`) |
| `code/experiments/` | one script per experiment (numbers as in the paper) and the figure scripts |
| `code/tests/` | `test_kappa.py`: checks the closed form of the Fisher constant (Theorem 2) |
| `results/` | CSV output of every experiment (NPZ for the E12 distributions), `logs/` |
| `figures/` | figures (PDF for the paper, PNG for viewing) |
| `docs/proof_notes.md` | status of each analytical result: assumptions, proof, and the script that checks it |

## Running

```bash
cd code
pip install -r requirements.txt     # numpy, scipy, pandas, matplotlib
python run_all.py                    # all experiments and figures; about 12 h on a desktop
python tests/test_kappa.py
```

E5 needs the LIVE-RIS dataset (Zenodo record 23011126, CC BY 4.0): extract
`risdataset.zip` into `data/risdataset`. Run every script from `code/`; each
writes its CSV to `results/`. Scripts that take an index (`e3d`, `e12 ... i`,
`e15`) run one configuration per process and can run in parallel. Seeds and
settings: the last section of this file.
Every scheme added after the first runs draws its pilot noise from its own generator, so
the other columns reproduce exactly (checked: E16 vs E2f and E12 `matched` vs `fair`
differ by 0.0).

## Where each result comes from

Figure and table numbers are those of the compiled paper (Tables 1–10, Figs. 1–3);
results stated only in the text are listed by experiment. Figures marked
"code only" are produced by the package but not printed in the paper.

| Paper | Script | Output |
|---|---|---|
| Table 1 (related work), Table 3 (parameters) | text of the paper | — |
| Fig. 1 | `experiments/fig_system.tex` (TikZ) | compiled with the paper |
| Table 2 (link budget) | `link_snr_db` in `e11_vehicle.py`, used by `e3d_linkbudget.py` | SNR printed in `results/logs` |
| E1 (text; figure code only) | `e1_unification.py` | `e1_unification.csv` |
| Prop. 1 check, $L_{\max}$ (text, Sec. 4) | `e1b_curvature.py`, `e1c_curvature_wide.py` | `e1b_*.csv`, `e1c_curvature_wide.csv` |
| (A6) validity of B and G (text, Sec. 5) | `e1d_b_validity.py` | `e1d_b_validity.csv` |
| E2, Fig. 2, Fisher constant (text) | `e2_duality.py`, `tests/test_kappa.py` | `e2_duality.csv` |
| Full Fisher matrix (text, E2) | `e2c_full_fim.py` | `e2c_full_fim.csv` |
| Arctan estimator (text, Sec. 5.3) | `e2b_robust.py` | `e2b_robust.csv` |
| E2d (text, Sec. 5.4) | `e2d_nuisance.py`, `e2d_wide.py` | `e2d_*.csv` |
| E2f (text; figure code only) | `e2f_energy.py` (Gaussian inversion), `e16_abp_matched.py` (same draws, matched inversion) | `e2f_energy.csv`, `e16_abp_matched.csv` |
| E16b, extra-slot pilot energy (text of E2f, after Lemma 1, abstract) | `e16b_extra_slots.py` (reads `e16_abp_matched.csv`) | `e16b_extra_slots.csv` |
| E3, Table 4 (tracking figure code only) | `e3_tracking.py` | `e3_tracking.csv` |
| Sensor accuracy (text, E3) | `e3b_imu_sweep.py`, `e3c_gnss_sweep.py` | `e3b_*.csv`, `e3c_*.csv` |
| E3d (text, Sec. 7.7) | `e3d_linkbudget.py i`, i = 0…8 | `e3d_linkbudget_<i>.csv` |
| E4, Fig. 3 | `e4_sensing_rate.py` | `e4_sensing_rate.csv` |
| E4b exponents (text, E4) | `e4b_exponent.py i`, `e4b_analyse.py` | `e4b_*.csv` |
| E5, Table 5; per-flight values (text) | `e5_flight_replay.py`, `e5_flight_stats.py`, `e5c_flight_table.py <risdataset>` | `e5_*.csv`, `e5c_flight_table.csv` |
| E6, E7, E9 (text) | `e6_hardware.py`, `e7_geometries.py`, `e9_large_ris.py` | CSV of the same name |
| E8, Table 6 | `e8_snr_sweep.py`; EKF columns `e8b_ekf_snr.py tune`, `main 1.0` | `e8_snr_sweep.csv`, `e8b_ekf_*.csv` |
| E10 (text) | `e10_impairments.py` (and parts `kfair`, `cell`) | `e10_impairments.csv`, `e10_kfair.csv`, `e10_cell.csv` |
| E11 (text) | `e11_vehicle.py` | `e11_vehicle.csv` |
| E12, Table 7 (30 m/s rows; 10 and 20 m/s in the CSV; figure code only) | `e12_integrated.py main` (+ `ekf*`) | `e12_main.csv`, `e12_ekf*.csv`, `*_trials.npz` |
| E12, Table 8 (outage; net SE in the text) | `e12_integrated.py rev i`, `fair i`, `matched i` (i = 0…6) | `e12_rev_<i>.csv`, `e12_fair_<i>.csv`, `e12_matched_<i>.csv` |
| E12 ablations, sweeps, stress, thresholds, beam-pair offset (text) | `e12_integrated.py stress`, `reappear*`, `sweeps`, `latency`, `design*`, `abpdelta i` | `e12_*.csv` |
| E13 (text) | `e13_vibration.py vib|ou|hbt|harm` | `e13_*.csv` |
| E14, Table 9 ((a) antenna-floor sweep 20-40 dB, (b) RIS size); bypass-path powers, value of the UAV and pointing in the text (TR 38.901 is specified only up to 100 GHz, so its shape is used as a generic pattern and its floor is swept) | `e14_link_physics.py` | `e14_bypass_paths.csv`, `e14_floor.csv`, `e14_value_uav.csv`, `e14_pointing.csv`, `e14_ris_size.csv` |
| E17, Table 10 (standby path under intermittent blockage; hot, exhaustive and hierarchical re-acquisition) | `e17_blockage_standby.py` | `e17_blockage.csv` |
| E15 (text) | `e15_wideband.py i`, i = 0…4 | `e15_wideband_<i>.csv` |
| Figures | `make_figures.py`, `make_figures_extra.py` | `figures/` |

## Settings and random seeds

NumPy `default_rng`. Closed-loop runs use a 1-ms step and 0.5-s trials, except
E9 (0.25-ms step, 0.1 s at τ = 0.75 ms), E11 (0.5-ms step, 0.2 s), E12 (0.5-ms
step, 0.5 s; 120 trials in the main grid, 60 elsewhere; 40 trials of 0.25 s for
Table 8) and E13 (0.1-ms step, 40 trials of 0.2 s; codebook comparison 1-ms step,
100 trials of 0.5 s). E12 uses L_c = 20 and γ = 5; the codebook search uses 6 levels
from the 3-dB offset.

- E2: 20261208; E2b: 20261209; E2c: 4242 (Monte Carlo) and 777 (placements)
- E3: 20261208; E3b: 777; E3c: 778; E4: 900 + τ in ms; E4b: 4400 + i (same for every interval)
- E5: 20261210; E6: 31 + N; E7: 777 (placements) and 1000 + g for placement g
- E8: 55 (shared draws), 1055 (EKF pilot noise), 77 (EKF tuning); E9: 99; E10: 606, calibration noise 4242
- E11: the speed in m/s (10, 20, 30)
- E12: 1200 + 7i for configuration i of each part; EKF pilot noise seed + 500000;
  codebook and adaptive-EKF of Table 8 seed + 700000; antipodal beam pair seed + 800000;
  matched beam pairs (part `matched`, same configurations and seeds as part `fair`) seed + 900000
- E13: 1400 + 11i for configuration i, scheme j draws pilot noise from seed + 1000j, feed-forward dithering seed + 99
- E2f: 5100 + j for case j; E16 reuses them and the same draws (probe and Gaussian columns identical to E2f)
- E3d: 3300 + 10i for case i, + 1 for the run at τ*; 0.5-ms step when τ* < 2 ms
- E15: 1500 + i for bandwidth i; 0.5-ms step, 30 trials of 0.2 s
- E16b: no random draws (reads E16)
- E17: 1700 + 10j + k for blockage-duration case j and loss class k; both surfaces share each trace
- E14: deterministic apart from the pointing draws (seed 14); E1b, E1c, E1d, E2d, E5c: deterministic (E2d wide residual draw: seed 99)

Within a run all schemes share the motion and noise draws.
