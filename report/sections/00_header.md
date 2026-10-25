# Digital Image Processing — Assignment 2: Report

**Vidvathama R** · Roll no. **2024122002** · Released 8 Oct 2026 · Due 29 Oct 2026

## Machine and software (every number in this report was produced on this machine)

| item | value |
|---|---|
| CPU | AMD Ryzen 5 5600H with Radeon Graphics (6 cores / 12 threads) |
| RAM | 15.41 GiB usable (16 GB installed) |
| OS | Windows 11 (10.0.26200) |
| Python / NumPy | 3.11.9 / **2.3.3** |
| Other libraries | SciPy 1.16.2, scikit-image 0.26.0 — used **only** to check results (e.g. `scipy.signal.fftconvolve`, `scipy.ndimage.gaussian_filter`, `skimage.metrics.structural_similarity`), plus `scipy.special.sici` for the sine integral $\mathrm{Si}$; matplotlib, Pillow for I/O and plots |

## How the code is organised (and the "from scratch" rule)

* [`code/common.py`](../code/common.py) holds the shared from-scratch building blocks: DFT matrix and 2-D DFT, direct circular and linear convolution, `make_filter`, the padded frequency-domain pipeline, separable Gaussian blur, PSNR, SSIM (Wang et al. 2004), bilateral filter, Kuwahara (integral images), soft Kuwahara, histogram equalisation, local std, connected-component labelling. All are NumPy array arithmetic. `numpy.fft` is used for transforms wherever the assignment allows it.
* One script per problem: [`p1.py`](../code/p1.py) … [`p6.py`](../code/p6.py), plus [`p5_real.py`](../code/p5_real.py) and [`p6_real.py`](../code/p6_real.py) for the real-photo case studies (the latter loads the `p6.py` functions through `p6lib.py`). Each writes its figures, a `results.json` and a `tables.md` (`tables_real.md` for the real photos) into `outputs/P<k>/`. Every table in this report is copied verbatim from those files by the report builders. To reproduce everything: `cd code`, run `p1.py` … `p6.py`, `p5_real.py`, `p6_real.py`, then `build_report.py` (Markdown/HTML/PDF) and `build_latex.py` (LaTeX).
* Our SSIM and the library routines were cross-checked on test data: SSIM matches `skimage` to $10^{-16}$, the Gaussian blur matches `ndimage.gaussian_filter` to $10^{-13}$, and Kuwahara matches a naive loop implementation to $10^{-12}$.

## Data used

| problem | file | provenance |
|---|---|---|
| 1, 2 (cameraman) | `data/test_image_512.png`, `data/cameraman.tif` | Figure 1 of the assignment PDF, extracted losslessly (embedded 512×512 8-bit PNG) |
| 2 | `data/characters_test_pattern.tif`, `text_gaps.tif`, `thumb_print.tif` | Gonzalez & Woods DIP 3/e book images Fig0441(a) (688×688), Fig0419(a) (444×508), Fig0457(a) (962×1026) |
| 3 | `Q3/tunnel_image.jpg` | provided |
| 4 | `data/p4_ground_truth.png` | Figure 2 of the assignment PDF, extracted losslessly (512×512) |
| 5, 6 | `Q5,6/reference_image.jpg` | provided (3072×2048 RGB) |
| 5.2(c) | `data/my_noisy_photo.jpg` | supplied real photo (325×325 grey JPEG, no EXIF); provenance analysed in §5.2(c) |
| 6.4 | `data/my_motion_blur.jpg` | supplied real photo (640×427 RGB JPEG; EXIF copyright field: Harry Fisch); §6.4 |

## Notes and interpretations

1. **Problem 7 (Lens distortion, 10 marks)** appears in the marks table of the assignment PDF, but the PDF contains **no problem statement** for it (the document ends after Problem 6). It is not answered here and must be obtained from the instructor.
2. **Real photos (Problems 5.2(c) and 6.4).** The supplied photos `data/my_noisy_photo.jpg` and `data/my_motion_blur.jpg` are analysed in full in §5.2(c) and §6.4, and their metadata are reported there. §5.2(c) also analyses a low-light phone JPEG (`Q3/tunnel_image.jpg`), which shows the noise of a real camera pipeline.
3. **Dated predictions** (§1.2 and §2.2) were written on 2026-10-08 into [`predictions/`](../predictions/) before the corresponding experiment code was written; the file timestamps are the record.
4. Problem 4's statement refers to "Sections 2.1, 2.2, 2.3"; we read these as 4.1, 4.2, 4.3.
5. The Problem 3 and Problems 5–6 images are processed at reduced resolution (4×4 and 2×2 block means respectively), as stated in each section. This keeps parameter sweeps tractable; the 5/6 reference stays ≥ 1024×1024 as required.
