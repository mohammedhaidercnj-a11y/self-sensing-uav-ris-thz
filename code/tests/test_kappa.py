"""Check Theorem 2: exact-channel Fisher constant equals (3/2) N^2/(N^2-1).

This test can fail: it recomputes the FIM from the exact spherical-wave
channel (no reuse of the CSV) and compares it with the closed form.
Run: python tests/test_kappa.py   (from the code/ folder)
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfsense.geometry import Scenario                    # noqa: E402
from selfsense.channel import design_phases                # noqa: E402
from selfsense.sensitivity import setup                    # noqa: E402
from selfsense.probes import dominant_basis, sign_probes, fisher_exact  # noqa: E402

SNR = 10 ** (14.01 / 10) * 100
TOL = 1e-5


def kappa_exact(N):
    sc = Scenario(Na=N)
    w, F, Fu, M = setup(sc)
    ev, V, G2 = dominant_basis(F, w, M, 2)
    I = fisher_exact(sc, design_phases(sc), sign_probes(G2), SNR)
    return np.diag(V.T @ I @ V) / (SNR * ev)


def main():
    ok = True
    for N in (16, 24, 32):
        k = kappa_exact(N)
        ref = 1.5 * N * N / (N * N - 1)
        err = np.max(np.abs(k - ref)) / ref
        flag = "PASS" if err < TOL else "FAIL"
        ok &= err < TOL
        print(f"N={N:3d}  kappa={k[0]:.8f},{k[1]:.8f}  closed form={ref:.8f}  rel.err={err:.1e}  {flag}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
