# Digital Image Processing — Assignment 2

Vidvathama R (2024122002)

**Report:** [`report/2024122002_Vidvathama.pdf`](report/2024122002_Vidvathama.pdf) (ACM `sigconf` format, 36 pages). The LaTeX source is in `report/latex/` (`main.tex`, `sections/`, `refs.bib`, `figs/`), and `report/latex_overleaf.zip` can be uploaded to Overleaf directly. A longer Markdown/HTML version is in `report/report.{md,html,pdf}`.

Repository: <https://github.com/VidvathamaIIITH/DIP-Assignment-2>

| folder | contents |
|---|---|
| `code/` | `common.py` (from-scratch DFT, filters, metrics, bilateral, Kuwahara, …), `p1.py` … `p6.py`, `p5_real.py`, `p6_real.py` (real-photo case studies), `build_report.py`, `build_latex.py` |
| `outputs/P1` … `outputs/P6` | every figure, `tables.md` / `tables_real.md` and `results.json` produced by the scripts |
| `predictions/` | dated pre-implementation predictions for §1.2 and §2.2 |
| `data/`, `Q3/`, `Q5,6/` | input images |

Reproduce: `cd code`, run `p1.py` … `p6.py`, `p5_real.py`, `p6_real.py`, then `build_report.py` (Markdown/HTML) and `build_latex.py` (refreshes `report/latex/figs/`; its long-form LaTeX goes to `report/latex_long/`). Compile the report with `cd report/latex && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Requirements: Python 3.11, NumPy, SciPy and scikit-image (used only to check results), Matplotlib, Pillow, PyMuPDF, and a LaTeX distribution.
