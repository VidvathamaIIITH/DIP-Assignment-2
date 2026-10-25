# Digital Image Processing — Assignment 2

Vidvathama R (2024122002)

**Report:** [`report/latex/main.pdf`](report/latex/main.pdf). The LaTeX source is in `report/latex/`, and `report/latex_overleaf.zip` can be uploaded to Overleaf directly. A Markdown/HTML version is in `report/report.{md,html,pdf}`.

| folder | contents |
|---|---|
| `code/` | `common.py` (from-scratch DFT, filters, metrics, bilateral, Kuwahara, …), `p1.py` … `p6.py`, `p5_real.py`, `p6_real.py` (real-photo case studies), `build_report.py`, `build_latex.py` |
| `outputs/P1` … `outputs/P6` | every figure, `tables.md` / `tables_real.md` and `results.json` produced by the scripts |
| `predictions/` | dated pre-implementation predictions for §1.2 and §2.2 |
| `data/`, `Q3/`, `Q5,6/` | input images |

Reproduce: `cd code`, run `p1.py` … `p6.py`, `p5_real.py`, `p6_real.py`, then `build_report.py` and `python build_latex.py --compile`.
Requirements: Python 3.11, NumPy, SciPy and scikit-image (used only to check results), Matplotlib, Pillow, PyMuPDF, and a LaTeX distribution.
