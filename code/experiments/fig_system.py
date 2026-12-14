"""Figure 1: system model, drawn in TikZ (fig_system.tex) and compiled with pdflatex.

Shows the geometry and notation of Section 3: BS at p_B, the blocked direct path and
its residual d (K dB below the RIS path), the UAV-mounted N x N RIS at q with normal n,
element offset r_n and pose error e = [t, omega], the user at p_U with displacement
delta and velocity v, the exact element distances d_B,n and d_U,n, the BS-RIS control
link carrying c-hat, and an inset with the 2-D phase-error ramp and the two sign probes.
Requires pdflatex (TikZ) and pdftoppm. Output: figures/fig_loop.pdf/.png
"""
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.abspath(os.path.join(HERE, "..", "..", "figures"))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(HERE, "fig_system.tex"), tmp)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "fig_system.tex"], cwd=tmp,
                       check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(tmp, "fig_system.pdf"), os.path.join(FIG, "fig_loop.pdf"))
        subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", "fig_system.pdf", os.path.join(FIG, "fig_loop")],
                       cwd=tmp, check=True)
    print("saved fig_loop (pdf, png)")


if __name__ == "__main__":
    main()
