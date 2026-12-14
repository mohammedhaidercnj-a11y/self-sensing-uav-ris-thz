"""E16b - Pilot energy of each scheme when the reference slot doubles as the
demodulation reference (revision 4; analysis of results/e16_abp_matched.csv,
no new simulation).

The reference slot y0 of the three-slot round is received on the focused word,
i.e. on the configuration that carries the data. A link sends a demodulation
reference on that configuration in every interval anyway (e.g. the DMRS of NR),
so if y0 is that reference only the two probe slots are extra pilot energy. The
same holds for the slot y(w) of the antipodal round (five extra slots out of six).
The beam pairs measure four (eight) offset configurations, none of which carries
data, so all their slots are extra. E16b recomputes the relative pilot energy of
E16 with the extra slots only; the dispersions are those of E16 (same seeds).

Usage: python e16b_extra_slots.py     Output: results/e16b_extra_slots.csv
"""
from __future__ import annotations

import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import e3_tracking as e3                                          # noqa: E402

EXTRA = {"three": 2, "anti": 5, "abp": 4, "abp_anti": 8, "abp_m": 4, "abp_anti_m": 8}


def main():
    with open(e3.OUT / "e16_abp_matched.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    cases = sorted({(float(r["snr_db"]), r["K_db"]) for r in rows}, key=lambda c: (c[1] != "", -c[0]))
    out = []
    for snr, K in cases:
        sub = [r for r in rows if float(r["snr_db"]) == snr and r["K_db"] == K]
        best = {}
        for r in sub:
            m, S, n = r["method"], float(r["S"]), int(r["slots"])
            if m not in best or S < best[m][0]:
                best[m] = (S, n, float(r["scale"]))
        ref = "three" if K == "" else "anti"
        e_all = best[ref][0] * best[ref][1]
        e_extra = best[ref][0] * EXTRA[ref]
        for m, (S, n, s) in best.items():
            out.append(dict(snr_db=snr, K_db=K, method=m, best_scale=s, slots=n, extra_slots=EXTRA[m], S=S,
                            rel_energy_all_slots=S * n / e_all, rel_energy_extra_slots=S * EXTRA[m] / e_extra))
        line = " ".join(f"{m}={S * EXTRA[m] / e_extra:.2f}({S * n / e_all:.2f})" for m, (S, n, s) in best.items()
                        if m != ref)
        print(f"SNR {snr:5.1f} K {K or '-':>4} ref={ref}: extra-slot energy (all-slot) {line}")
    with open(e3.OUT / "e16b_extra_slots.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    for m in ("abp_m", "abp_anti_m", "abp"):
        v = [o["rel_energy_extra_slots"] for o in out if o["method"] == m and o["K_db"] == ""]
        print(f"no bypass path, {m}: {min(v):.2f}..{max(v):.2f} (extra slots)")
    v = [o["rel_energy_extra_slots"] for o in out if o["method"] == "abp_anti_m" and o["K_db"] != ""]
    print(f"bypass path K=5 dB, abp_anti_m: {min(v):.2f}..{max(v):.2f} (extra slots)")


if __name__ == "__main__":
    main()
