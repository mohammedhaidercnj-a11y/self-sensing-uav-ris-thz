# Proof and verification notes

This file records, for every analytical result of the manuscript, where it is proved, what it assumes, and which script checks it numerically. Status labels: **proved** (argument in the manuscript), **computer-assisted** (checked by a script in `code/`), **numerical** (supported by simulation only), **open**.

| Result (manuscript) | Assumptions | Status | Check (script → output) |
|---|---|---|---|
| Theorem 1, unification and equivalent tilt | first order in the motion; no grazing incidence ($s_n \neq 0$) | proved (Appendix A) | `e1_unification.py`, `e7_geometries.py`: tilt-field mismatch ≤ 6e-6 (reference, N ≤ 96), ≤ 2.3e-7 over 50 placements |
| Remark 2, UAV translation | first order | computer-assisted | `e1_unification.py`: leakage 5e-7 (N = 24), 2e-6 (N = 48) |
| Proposition 1, curvature residual and bound | uniform weights, square aperture; first order in the step δ | proved (in text) | `e1b_curvature.py`, `e1c_curvature_wide.py`: 4950 cases; closed form within 0.84–1.05 of exact for steps ≤ 1 % of d_U, bound never violated there; 6 violations (≤ 31 %) only at sin θ_U < 0.1 with steps ≥ 2.5 % of d_U |
| Theorem 2, Fisher efficiency κ | (A1) balanced probes, (A2) decoupled probes, c = 0 | proved (Appendix B); κ(ψ) in the continuum limit | `tests/test_kappa.py` (≤ 1.3e-7), `e2c_full_fim.py` (full FIM, coupling < 1e-6), `e7_geometries.py` (κ ∈ [1.336, 1.503]) |
| arctan identity | axis-aligned ramp, uniform amplitudes | proved only for ψ = 0; approximation otherwise | `e2b_robust.py`: ≤ 1.22× the bound (one pass), 0.97–1.02× (two passes) |
| Proposition 2, non-RIS path | (B1) one bypass path constant over a round, (B2) balanced probes, (B3) c = 0, (B4) no drift | proved (in text) | `e2d_nuisance.py` (N = 24, 48, 96), `e2d_wide.py` (50 placements, c ≠ 0): three-slot FIM singular (eig. ratio ≤ 1e-14 at c = 0, ≤ 2e-3 at a 5-ms residual); antipodal = 2× three-slot efficiency; S_bias within 0.8 % of the closed form; crossing at 33.97–34.03 dB vs 10 log10 ρ = 34.01 dB |
| Proposition 3, sensing-rate law | small-loss expansion; user drift dominates for the cube-root form | proved (in text) | `e4_sensing_rate.py`, `e9_large_ris.py`, `e11_vehicle.py` |
| Detector thresholds γ, M (Section 5.4) | Gaussian residual, no drift for (eq. pfa); uniform bypass phase for the miss probability | proved (closed forms in text); drift effect numerical | `e12_integrated.py design/design2`: false-switch and miss rates for γ ∈ {3,4,5,6}, M ∈ {5,20,50} |
| Adaptive switching rule (Algorithm 1) | thresholds from Proposition 2 | numerical | `e12_integrated.py` (main, sweeps, stress): false-switch and miss rates, outage and net SE with 95 % intervals |

## Open points

- The (d/d_F)^(-1) trend of the leakage outside span(G) in E1 is empirical. Proposition 1 gives the residual outside the ramp space; span(G) absorbs part of it because rotations also bend the phase front.
- Proposition 2 is local (c = 0) and assumes one bypass path that is constant over a round. Time-varying multipath and a RIS-dependent ground bounce are tested numerically in E12 (stress part), not analysed.
- The closed-loop reliability certificate (open-loop certificate with the post-sensing covariance as initial state) is not developed.

## Corrections made during the work

- The sign of the equivalent tilt in the first draft was wrong; the numerical check caught it.
- An earlier note claimed probe off-diagonals of ~1e-12; the true value is 0.5 % of the diagonal (the full-FIM coupling is < 1e-6).
- E5 first applied NWU position increments directly along the simulation axes and used Euler-angle differences as the rotation vector. The replay now builds rotation matrices from the XYZ (roll–pitch–yaw) Euler angles, takes the body-frame increment R(t0)ᵀR(t), maps the body axes to the RIS axes (panel facing down) and rotates the position increments into the simulated RIS frame. The rotation increments changed by 2.2 % rms; results are reported after the correction.
