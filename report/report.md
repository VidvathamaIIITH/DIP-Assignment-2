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


---

# Problem 1 — DFT and the machinery of frequency

Code: [`code/p1.py`](../code/p1.py) (shared helpers in [`code/common.py`](../code/common.py)). Test image: the 512×512 grey-scale image of Figure 1, extracted losslessly from the assignment PDF (`data/test_image_512.png`).

## 1.1 Building and validating the DFT

**Implementation.** The 1-D DFT matrix is $W_N[k,n]=e^{-j2\pi kn/N}$, $k,n=0..N-1$. The integer product $kn$ is reduced modulo $N$ *before* the exponential, so every twiddle factor is evaluated with an argument in $[0,2\pi)$ (accurate to ~1 ulp). By row–column separability,

$$F = W_M\, f\, W_N^{T},\qquad f = \tfrac{1}{MN}\,W_M^{*}\,F\,W_N^{*T}.$$

The forward transform applies the 1-D DFT to every column (left product) and then to every row (right product). Non-square images are supported.

**Table — 1.1 Custom DFT (W_M f W_N^T) vs numpy.fft.fft2**

| image | max abs err | max err / max\|F\| | mean abs err | round-trip max\|idft(dft f)-f\| | custom time (ms) | numpy time (ms) |
|---|---|---|---|---|---|---|
| cameraman 512x512 | 5.599e-09 | 1.655e-16 | 2.079e-11 | 6.379e-12 | 89.3348 | 31.747 |
| synthetic sinusoids 512x512 | 7.407e-09 | 2.208e-16 | 1.926e-11 | 4.221e-12 | 89.0153 | 22.7853 |
| random 256x384 (non-square) | 2.074e-09 | 1.655e-16 | 2.738e-11 | 5.997e-12 | 36.0531 | 6.181 |
| random 1024x1024 | 2.980e-08 | 2.229e-16 | 7.996e-11 | 1.032e-11 | 548.48 | 115.42 |


The relative error is at the level of double-precision machine epsilon ($\approx 2\times10^{-16}$) for every size, including a non-square image. The absolute errors of ~$10^{-8}$ only reflect the magnitude of the coefficients (up to $3.4\times10^{7}$). The matrix method costs $O(N^3)$ instead of $O(N^2\log N)$, so it is 3–5× slower than `numpy.fft.fft2` here and the gap grows with $N$.

### 1.1a Conjugate symmetry

For a real image $f=f^{*}$:

$$\begin{aligned}F^{*}(-u,-v)&=\Big(\sum_{x,y} f(x,y)\,e^{+j2\pi(ux/M+vy/N)}\Big)^{*}=\sum_{x,y} f^{*}(x,y)\,e^{-j2\pi(ux/M+vy/N)}\\&=\sum_{x,y} f(x,y)\,e^{-j2\pi(ux/M+vy/N)} = F(u,v).\end{aligned}$$

So $|F(u,v)|=|F(-u,-v)|$ (even magnitude) and $\angle F(u,v)=-\angle F(-u,-v)$ (odd phase); indices are taken modulo $M,N$.

**Redundant region.** Any half-plane is redundant. With the DFT layout, the columns $v=N/2+1,\dots,N-1$ (i.e. $v<0$) are fully determined by the columns $v=1,\dots,N/2-1$. Only the columns $v=0..N/2$ need to be stored, which is the $N\times(N/2+1)$ array of `numpy.fft.rfft2`. Inside the stored half, the columns $v=0$ and $v=N/2$ are themselves symmetric in $u$. The four self-conjugate points $(0,0),(0,N/2),(N/2,0),(N/2,N/2)$ must be **real**. The count matches: $N^2$ real numbers in, $N^2$ independent real numbers out.

**Table — 1.1a Conjugate symmetry F(u,v) = F\*(-u,-v) on the cameraman (custom DFT)**

| quantity | value |
|---|---|
| max \|F(u,v) - F\*(-u,-v)\| | 5.206e-09 |
| max \|F\| (scale) | 3.383e+07 |
| relative | 1.539e-16 |
| Im F(0, 0) (self-conjugate point, must be real) | 0 |
| Im F(0, 256) (self-conjugate point, must be real) | -2.073e-09 |
| Im F(256, 0) (self-conjugate point, must be real) | -2.070e-09 |
| Im F(256, 256) (self-conjugate point, must be real) | -2.752e-13 |
| independent real numbers in the spectrum | N^2 = 262144 (N^2/2+2 complex non-redundant samples) |


**Why viewers still show the full plane.**
1. After `fftshift` the full plane is centred on DC. A spatial feature at orientation $\phi$ then appears as a line through the centre at $\phi+90^\circ$; showing only a half-plane would cut those lines in half and hide the point symmetry that tells us the image is real.
2. Radially defined filters $H(D(u,v))$ (Problem 2) are designed and inspected on the full centred rectangle.
3. The spectrum of a *complex* image (e.g. an intermediate product $F\cdot H$ with a non-zero-phase $H$, or an analytic signal) has no symmetry, so a general-purpose tool must display everything.
4. Memory is not a concern for display.

The redundancy is exploited for *computation and storage* (`rfft2`, which halves memory and time), not for visualisation.

### 1.1b Shift and convolution theorems (custom DFT, test image)

**Shift theorem.** $f(x-x_0,y-y_0)\;\leftrightarrow\;F(u,v)\,e^{-j2\pi(ux_0/M+vy_0/N)}$. Shifts are circular (`np.roll`) because the DFT assumes periodicity.

**Table — 1.1b Shift theorem: DFT{f(x-x0,y-y0)} vs F(u,v) exp(-j2pi(u x0 + v y0)/N)**

| shift (x0,y0) | max \|measured - predicted\| | relative to max\|F\| | max \|\|F_s\| - \|F\|\| (magnitude invariance) |
|---|---|---|---|
| (10,0) | 9.639e-09 | 2.849e-16 | 3.460e-09 |
| (0,25) | 6.473e-08 | 1.913e-15 | 3.725e-09 |
| (37,-81) | 8.693e-08 | 2.569e-15 | 4.657e-09 |
| (256,256) | 1.652e-06 | 4.884e-14 | 4.889e-09 |
| (100,200) | 4.973e-07 | 1.470e-14 | 4.307e-09 |
| (-5,3) | 9.059e-09 | 2.678e-16 | 6.519e-09 |

**Table — 1.1b Shift theorem, per-frequency phase check for (x0,y0) = (37,-81)**

| (u,v) | \|F\| | \|F_shift\| | measured phase change (rad) | theory -2pi(u x0+v y0)/N (rad) | \|diff\| |
|---|---|---|---|---|---|
| (1,0) | 6.393e+06 | 6.393e+06 | -0.4541 | -0.4541 | 0 |
| (0,1) | 6.379e+06 | 6.379e+06 | 0.994 | 0.994 | 0 |
| (3,7) | 722773.33 | 722773.33 | -0.6872 | -0.6872 | 1.776e-15 |
| (10,-20) | 34534.63 | 34534.63 | 0.7118 | 0.7118 | 4.441e-16 |
| (100,50) | 4918.73 | 4918.73 | -1.988 | -1.988 | 2.665e-15 |
| (255,255) | 1029.67 | 1029.67 | -0.54 | -0.54 | 1.910e-14 |
| (-60,31) | 10369.88 | 10369.88 | 1.5094 | 1.5094 | 7.105e-15 |


The magnitude is invariant to the shift, and the phase changes by exactly the predicted linear ramp, to $10^{-14}$ rad.

**Circular convolution theorem.** $(f\circledast h)(x,y)=\sum_{m,n}h(m,n)f((x-m)\bmod M,(y-n)\bmod N)\;\leftrightarrow\;F(u,v)H(u,v)$, with $h$ zero-padded to $M\times N$. The spatial side is computed directly (from scratch, sum of rolled copies) and compared with $\text{IDFT}\{F H\}$, both with our DFT.

**Table — 1.1b Circular convolution theorem: spatial f (\*) h vs IDFT{F H} (custom DFT)**

| kernel | max \|g\| | max \|g_spatial - g_freq\| | relative | max \|DFT{f\*h} - F H\| / max\|DFT{f\*h}\| |
|---|---|---|---|---|
| 5x5 Gaussian (sigma=1) | 254.74 | 2.814e-12 | 1.105e-14 | 1.758e-16 |
| 3x3 Sobel-x | 860.00 | 1.751e-11 | 2.036e-14 | 1.859e-14 |
| 5x5 Laplacian | 1851.00 | 6.446e-11 | 3.482e-14 | 5.641e-14 |
| 7x7 random | 4462.77 | 2.956e-11 | 6.623e-15 | 2.118e-16 |

**Table — 1.1b Convolution theorem per frequency (7x7 random kernel)**

| (u,v) | measured DFT{f (\*) h}(u,v) | predicted F(u,v) H(u,v) | \|diff\| |
|---|---|---|---|
| (0,0) | -562740322.3612+0.0000j | -562740322.3612+0.0000j | 1.192e-07 |
| (1,2) | 38766335.6128+2602.3238j | 38766335.6128+2602.3238j | 2.268e-08 |
| (17,40) | -7450.2126-94943.8578j | -7450.2126-94943.8578j | 8.188e-10 |
| (128,300) | -3617.0967-3164.6886j | -3617.0967-3164.6886j | 3.949e-11 |
| (511,3) | 3029023.1075+1567553.0326j | 3029023.1075+1567553.0326j | 2.068e-08 |


### 1.1c Sinusoid parameter recovery and resolution limit

Ground truth for the synthetic image ($N=512$, $x$ = row, $y$ = column), recorded before analysis:

$$s(x,y)=128+\sum_{i=1}^{4}A_i\cos\!\Big(2\pi\frac{u_ix+v_iy}{N}+\phi_i\Big),$$

| $i$ | $(u_i,v_i)$ cycles/image | $A_i$ | $\phi_i$ (rad) |
|---|---|---|---|
| 1 | (8, 3) | 50 | $\pi/4=0.7854$ |
| 2 | (20, −45) | 30 | −1.2 |
| 3 | (60, 100) | 20 | 2.0 |
| 4 | (0, 150) | 10 | −2.5 |

Each cosine contributes two conjugate impulses, $\tfrac{A_iN^2}{2}e^{\pm j\phi_i}$ at $\pm(u_i,v_i)$. Hence, **from the spectral peaks alone**, $\hat A=2|F(\hat u,\hat v)|/N^2$, $\hat\phi=\angle F(\hat u,\hat v)$, and the DC level is $F(0,0)/N^2$. The peaks are the 8-neighbour local maxima of $|F|$ above $10^{-3}\max|F|$ (DC excluded), keeping one of each conjugate pair. No ground-truth information is used.

![synthetic spectrum](../outputs/P1/1_1c_sinusoid_spectrum.png)
*Synthetic image of four 2-D sinusoids (left) and its centred log-magnitude spectrum (right); the eight detected peaks (four conjugate pairs) are circled.*

**Table — 1.1c Recovered sinusoid parameters from spectral peaks (A = 2\|F\|/N^2, phi = angle F); DC recovered = 128.000000 (true 128.0)**

| peak (u,v) | true (u,v) | A recovered | A true | phi recovered | phi true | \|dA\| | \|dphi\| |
|---|---|---|---|---|---|---|---|
| (8,3) | (8,3) | 50 | 50 | 0.7854 | 0.7854 | 7.105e-15 | 2.220e-15 |
| (20,-45) | (20,-45) | 30 | 30 | -1.2 | -1.2 | 3.553e-15 | 5.773e-15 |
| (60,100) | (60,100) | 20 | 20 | 2 | 2 | 1.421e-14 | 1.998e-14 |
| (0,150) | (0,150) | 10 | 10 | -2.5 | -2.5 | 3.553e-15 | 1.910e-14 |

Peak detector: 8-neighbour local maxima of |F| (DC excluded) above 1e-3 * max; 8 peaks found (= 2 x 4 conjugate pairs).


The recovery is exact to round-off because the chosen frequencies lie **on** the DFT grid. For an off-grid tone the energy leaks over neighbouring bins (Dirichlet kernel) and the peak amplitude is biased ("scalloping"):

**Table — 1.1c Off-grid tone u = 20.5 cycles/image (A = 60): leakage**

| bin u | 2\|F(u,0)\|/N^2 |
|---|---|
| 18 | 7.1712 |
| 19 | 12.2748 |
| 20 | 37.7498 |
| 21 | 38.6348 |
| 22 | 13.1607 |
| 23 | 8.0588 |

An off-grid tone is not represented by a single bin: its energy leaks (Dirichlet kernel), peak amplitude drops to ~2/pi of A (scalloping loss).


**Resolution limit.** The $N$-point DFT samples the DTFT of the finite (windowed) image at $u/N$ cycles/pixel, i.e. at integer **cycles/image**:

$$\Delta f=\frac{1}{N}\ \text{cycles/pixel}=1\ \text{cycle/image}.$$

*Origin.* Observing only $N$ samples multiplies the infinite signal by a rectangular window of length $N$. In frequency this convolves every spectral line with $W(f)=\frac{\sin(\pi Nf)}{\sin(\pi f)}$, whose main lobe has its first zeros at $\pm1/N$. Two tones closer than about one main-lobe half-width (the Rayleigh criterion, $1/N$) merge into a single lobe. Equivalently, the DFT basis functions $e^{j2\pi ux/N}$ are orthogonal over the window only for integer frequency differences. The limit depends only on the **extent** $N$ of the observation (in pixels), not on the sampling rate. Zero-padding samples the same blurred DTFT more densely, but it cannot separate tones closer than ~1 cycle/image:

![resolution](../outputs/P1/1_1c_resolution_limit.png)
*Resolution limit: two equal cosines 0.5, 1, 1.5 and 2 cycles/image apart (N = 512). Blue: densely sampled DTFT (16× zero padding); orange stems: the N-point DFT. Tones closer than ≈ 1 cycle/image merge into one lobe.*

**Table — 1.1c Resolution check (N = 512): number of distinct maxima in the densely sampled DTFT**

| separation (cycles/image) | # maxima | verdict |
|---|---|---|
| 0.5 | 1 | NOT resolved |
| 1 | 2 | resolved |
| 1.5 | 2 | resolved |
| 2 | 2 | resolved |

Delta f = 1 cycle/image = 1/N cycles/pixel; zero-padding interpolates the spectrum but cannot separate tones closer than ~1 cycle/image.


## 1.2 Phase vs magnitude

**Pre-implementation prediction (dated 2026-10-08, written before any code for this part existed).** The full text is in [`predictions/P1_2_phase_magnitude_prediction.md`](../predictions/P1_2_phase_magnitude_prediction.md). Summary of the derivation:

* Hybrid $G=|W|e^{j\angle F}$ (with $W$ = DFT of i.i.d. $U(0,1)$ noise). $G$ is Hermitian because $|W|$ is even and $\angle F$ is odd, so $g$ is real.
* By superposition, $G=F\cdot\frac{|W|}{|F|}$, i.e. $g=f\circledast h$ with a zero-phase filter $H=|W|/|F|$. Write $|W|=\mu_W+e(u,v)$. Then $g=\mu_W\,\underbrace{\text{IDFT}\{e^{j\angle F}\}}_{\text{whitened image}}+\underbrace{\text{IDFT}\{e\,e^{j\angle F}\}}_{\text{speckle}}+\text{const}$. Here $|W|$ is Rayleigh distributed: $\mu_W=\tfrac{\sqrt\pi}{2}Ns\approx131$, $\mathrm{std}=0.463Ns\approx68.5$. The DC term $\sum w = N^2/2$ gives an offset of 0.5.
* Shift theorem: an impulse at $(x_0,y_0)$ has unit magnitude and linear phase, so the flat-magnitude reconstruction puts impulse-like responses **exactly at the positions** encoded by the phase. A step edge has phase = linear ramp + $\pm\pi/2$, which becomes a thin odd doublet at the edge. Natural images have $|F|\propto f^{-\alpha}$, so whitening is a high-frequency boost of order ~1 (a "fractional derivative").
* Prediction: an edge/line drawing of the cameraman on a mid-grey background, with correct positions, no regional tone, and flat areas nearly uniform. With noise magnitude: the same skeleton plus granular speckle at ~5.6 dB below it; correlation with the flat-magnitude result ≈ 0.89. Zero phase: real, even, a peak at the origin, no recognisable structure.

![phase/magnitude](../outputs/P1/1_2_phase_magnitude.png)
*Phase vs magnitude. Top: test image; phase + flat magnitude; phase + |DFT(uniform noise)|; magnitude with zero phase (centred). Bottom: second natural image r; |R| with the phase of f; |F| with the phase of r; zero-phase reconstruction on a log scale.*
![crops](../outputs/P1/1_2_crops.png)
*Crops of the test image, the flat-magnitude and the noise-magnitude reconstructions: edges sit exactly where the phase puts them.*

**Table — 1.2 Phase/magnitude reconstructions - quantitative checks**

| quantity | value |
|---|---|
| max \|Im\| of flat-magnitude reconstruction | 2.786e-17 |
| max \|Im\| of noise-magnitude reconstruction | 4.580e-15 |
| mean of noise-magnitude reconstruction (pred. 0.5 = DC of U(0,1)) | 0.4984 |
| mean \|W(u,v)\|, (u,v)!=0 (pred. 0.886 N s = 131.0) | 130.91 |
| std \|W(u,v)\|  (pred. 0.463 N s = 68.5) | 68.5692 |
| corr(noise-mag recon, flat-mag recon) (pred. ~0.89) | 0.8858 |
| corr(\|flat-mag recon\| blurred, \|grad f\|) | 0.6857 |
| corr(\|noise-mag recon\| blurred, \|grad f\|) | 0.6713 |
| corr(swap recon [\|ref\|, phase cam], cameraman) | 0.8384 |
| corr(swap recon [\|ref\|, phase cam], ref) | 0.522 |
| corr(swap recon [\|cam\|, phase ref], ref) | 0.8384 |
| corr(flat-mag recon, cameraman) | 0.1841 |
| zero-phase recon: max \|g(x,y) - g(-x,-y)\| (evenness) | 1.364e-12 |
| zero-phase recon: max \|Im\| | 1.478e-12 |
| zero-phase recon: argmax location | (0, 0) |
| zero-phase recon: g(0,0) / sum\|F\|/N^2 (all cosines in phase at origin) | 1 |
| zero-phase recon: fraction of energy within radius 5 of origin | 0.0518 |


### 1.2a Flat magnitude — result and reconciliation

The flat-magnitude reconstruction is exactly the predicted edge drawing: the coat outline, face, camera, tripod legs and skyline buildings appear as thin bright/dark doublets in the right places, and the grass becomes fine texture. The large dark coat and bright sky are *not* distinguishable (correlation with $f$ itself is only 0.18). The local energy, however, follows the gradient magnitude (correlation 0.69).

**Why a flat magnitude isolates phase more cleanly than swapping magnitudes between two natural images.** A constant magnitude is the DFT magnitude of a **unit impulse**. Imposing it is the same as filtering $f$ with the whitening filter $1/|F|$, which carries *no structure of its own* (its spectrum is flat, so it introduces no orientation, scale or position). Everything left comes from the phase.

In a swap $|R|e^{j\angle F}$, the second image's magnitude is an *image-specific* filter $|R|/|F|$. Natural images share a $1/f^{\alpha}$ envelope, so the swap mostly preserves the phase donor (correlation 0.84 with the cameraman). But $|R|$ also carries $r$'s own anisotropy: dominant edge orientations, texture scales, and border/periodicity streaks. These imprint on the result as cloudy, streaky low-frequency content (correlation 0.52 with $r$ as well; visible as the sky/mountain haze in the swap panel). The swap therefore confounds "phase information" with "the other image's spectral envelope". The flat magnitude removes the confound.

**Reconciliation with the prediction.**
* All qualitative predictions were confirmed: positions are exact, there is no regional tone, the result is real, and the noise-magnitude result shows the skeleton plus speckle.
* The predicted Rayleigh statistics matched closely: $\mu_W$ = 130.91 (predicted 131.0), std = 68.57 (68.5), mean offset 0.498 (0.5).
* The predicted correlation of ≈ 0.89 between the noise-magnitude and flat-magnitude reconstructions came out at **0.886**.
* Two refinements. (i) The speckle is visually *less* disturbing than its 5.6 dB energy share suggests. It is spatially incoherent (it carries the same phases but random weights), so it reads as texture, whereas the edge responses are phase-coherent across many frequencies and therefore spatially concentrated. (ii) Whitening also boosts the highest frequencies, where the cameraman has little signal (and JPEG/quantisation residue), so the flat-magnitude image is grainier in flat regions than an idealised edge map would be.

### 1.2b Zero phase

$\text{IDFT}\{|F|\}$ is real and even ($g(x,y)=g(-x,-y)$, verified to $10^{-12}$) because $|F|$ is real and even. All cosine components are in phase at the origin, so $g(0,0)=\frac1{N^2}\sum|F|$, the global maximum (verified: ratio = 1). Away from the origin the components add incoherently. The result is a bright central peak (at the corners before `fftshift`) on a weak, point-symmetric background. That background contains a cross along the axes (the strong horizontal/vertical edges and the image border discontinuity) and faint diagonal streaks (tripod legs) — the "directional" information of $|F|$ survives, the positions do not. The peak holds only ~5 % of the energy within radius 5. This is a refinement of the prediction: the energy is spread in a symmetric haze, but there is no recognisable object because all positional (phase) information is gone.

## 1.3 Padding, wrap-around and computational overhead

**Visual evidence.** Kernel: the 5×5 Laplacian (a 31×31 box is added for a visually striking case). The "linear" reference is computed directly in the spatial domain (from scratch) and checked against `scipy.signal.fftconvolve`.

![wraparound](../outputs/P1/1_3a_wraparound.png)
*Wrap-around. Top: 5×5 Laplacian, zero-padded (P = 516, equal to linear convolution) vs unpadded circular (P = 512), their absolute difference and a zoom; the corruption is confined to the 2-px border band. Bottom: the same for a 31×31 box filter (15-px band), with a column profile showing grass from the bottom leaking into the sky at the top.*

Unpadded ($P=N=512$) multiplication of DFTs computes a **circular** convolution. Pixels within $(M-1)/2$ of a border receive contributions from the opposite side. For the Laplacian this produces false edge responses in exactly the 2-pixel border band. The sky at the top is differenced against the grass at the bottom: errors up to 1608 grey levels, in all 4080 band pixels and none outside it. For the 31×31 box, a 15-px band at the top mixes in grass and dark-coat values from the bottom (column profile, last panel).

**Table — 1.3a Where does the unpadded circular result differ from linear convolution?**

| quantity | value |
|---|---|
| corrupted pixels (\|circ - lin\| > 1e-6) | 4080 |
| pixels in the (M-1)/2 = 2-px border band | 4080 |
| corrupted pixels OUTSIDE the 2-px band | 0 |
| corrupted rows fully inside image interior columns | [0, 1, 510, 511] |
| corrupted cols fully inside image interior rows | [0, 1, 510, 511] |
| max \|circular - linear\| | 1608.00 |
| max \|padded - linear\| (P=516) | 5.901e-12 |
| check vs scipy.signal.fftconvolve (same) | 6.131e-12 |


**Minimal padding (derivation).** The linear convolution of an $N$-sample signal with an $M$-sample kernel has support $N+M-1$. A length-$P$ DFT product equals the linear result **aliased** with period $P$:

$$y_c[n]=\sum_{k\in\mathbb Z} y_\ell[n+kP],\qquad 0\le n<P.$$

The copies $y_\ell[n+kP]$ do not overlap the base copy iff $P\ge N+M-1$. Applying this separably in each dimension, for an $N\times N$ image and an $M\times M$ kernel:

$$N_{x,\text{pad}}=N_{y,\text{pad}}=N+M-1\quad(=516\text{ here}).$$

If only the centred same-size output is kept, the first alias that lands inside the kept window comes from $n+P\le N+M-2$ with $n\ge (M-1)/2$, so $P\ge N+\tfrac{M-1}{2}$ (=514) is enough. This is confirmed numerically below. The general rule for *exact* equivalence with full linear convolution remains $P\ge N+M-1$.

**Table — 1.3a 5x5 Laplacian, N = 512, M = 5: DFT size P vs exactness of linear convolution**

| P | P >= N+M-1 ? | max err vs FULL linear conv | max err vs 'same' crop |
|---|---|---|---|
| 512 | no | 1819.00 | nan |
| 513 | no | 1819.00 | nan |
| 514 | no | 1223.00 | 4.968e-12 |
| 515 | no | 254.00 | 1.046e-11 |
| 516 | yes | 5.901e-12 | 5.901e-12 |
| 517 | yes | 8.185e-12 | 8.185e-12 |
| 520 | yes | 2.032e-12 | 2.032e-12 |
| 1024 | yes | 1.368e-12 | 1.368e-12 |

Full linear convolution is exact iff P >= N+M-1 = 516. The centred same-size crop alone only needs P >= N+(M-1)/2 = 514.


### 1.3b Cost

*Memory.* Each padded array grows by $(P/N)^2$: 1.0157× for $P=516$, and 4× for the $P=2N$ rule used in Problem 2. One complex128 512² array is 4 MiB; at $P=1024$ it is 16 MiB. A full filtering pass holds ≥3 such arrays (image spectrum, filter, product).

*Time.* An FFT costs $O(P^2\log P^2)$, so the asymptotic factor is $\frac{P^2\log P^2}{N^2\log N^2}$: 1.017 for $P=516$ and 4.44 for $P=2N$. The asymptotic order is unchanged — padding only multiplies the constant.

**Table — 1.3b Cost of zero padding: one P x P complex FFT (numpy.fft.fft2), median of 15 runs**

| P | memory factor (P/N)^2 | theoretical time factor (P^2 log P^2)/(N^2 log N^2) | measured time (ms) | measured factor |
|---|---|---|---|---|
| 512 | 1 | 1 | 13.9314 | 1 |
| 516 | 1.0157 | 1.017 | 30.5183 | 2.1906 |
| 518 | 1.0236 | 1.0255 | 30.16 | 2.1649 |
| 520 | 1.0315 | 1.0341 | 20.6643 | 1.4833 |
| 540 | 1.1124 | 1.1219 | 16.3107 | 1.1708 |
| 1024 | 4 | 4.4444 | 109.91 | 7.8896 |

516 = 2^2*3*43 and 518 = 2*7*37 contain large primes; 520 = 2^3*5*13, 540 = 2^2*3^3*5 are smooth.


The measurements show the hidden constant that matters in practice: the **prime factorisation of $P$**. The mathematically minimal $P=516=2^2\cdot3\cdot43$ (and 518 = 2·7·37) is ~1.8× *slower* than 512, while the larger 5-smooth $P=540=2^2\cdot3^3\cdot5$ is even *faster* than 512 on this machine. $P=1024$ costs 6.8× (more than the 4.4× theory; the 16 MiB working arrays no longer fit in cache, so memory bandwidth adds to the operation count — the asymptotic formula ignores this constant).

**Table — 1.3b Convolution routes for a 512x512 image and 5x5 kernel**

| route | time (ms) |
|---|---|
| direct spatial (25 shifted adds, from scratch) | 7.3052 |
| our FFT route, P = 516 | 93.5548 |
| scipy.signal.fftconvolve (pads to next_fast_len) | 16.5883 |
| scipy.fft.next_fast_len(516, real=True) | 540 |


**Relation to library routines.** `scipy.signal.fftconvolve` does exactly this trade-off internally:
1. It computes the full linear size $s_1+s_2-1$ per axis (the $P\ge N+M-1$ rule).
2. It rounds each axis **up** to `scipy.fft.next_fast_len(...)`, a 2·3·5·7·11-smooth length (516 → 540 here). It accepts a little extra memory to avoid slow prime-size FFTs.
3. It uses real FFTs (`rfftn`), halving memory and time via the conjugate symmetry of 1.1a.
4. It crops the `'same'`/`'valid'` region afterwards.

For a 5×5 kernel the direct spatial sum (25 multiply–adds per pixel, $O(N^2M^2)$) is the fastest route of all (5 ms). This is why `scipy.signal.convolve(method='auto')` chooses direct convolution for small kernels and FFT convolution only when $M^2$ exceeds roughly $\log N$-scaled FFT costs. `oaconvolve` (overlap-add) is used when one operand is much larger than the other.


---

# Problem 2 — Frequency-domain filtering: ideal, Butterworth, Gaussian

Code: [`code/p2.py`](../code/p2.py); `make_filter` is in [`code/common.py`](../code/common.py).

**Images.** `characters_test_pattern.tif` (688×688), `text_gaps.tif` (444×508), `thumb_print.tif` (962×1026) are the Gonzalez & Woods (DIP 3/e, Ch. 4) originals, `Fig0441(a)`, `Fig0419(a)` and `Fig0457(a)`, renamed to the assignment's file names. `cameraman.tif` is the 512×512 image of Figure 1. The step-edge image $s$ is synthesised: 512×512, $A=50$, centred square of side 256 with $B=200$ (rows/columns 128–383).

**Pipeline.** Every filtering in this problem uses the zero-padded pipeline of §1.3:
1. Place the $M\times N$ image in the top-left of a $P\times Q=2M\times2N$ zero array.
2. Compute the FFT and `fftshift` it (equivalent to multiplying by $(-1)^{x+y}$).
3. Multiply by a real, zero-phase $H$ built on the $P\times Q$ grid from its formula, with $D(u,v)=\sqrt{(u-P/2)^2+(v-Q/2)^2}$.
4. `ifftshift`, inverse FFT, take the real part (the imaginary part is ~$10^{-13}$ because $H$ is Hermitian-symmetric about the centre), and crop $M\times N$.

For non-square images $D$ is in index units on the $P\times Q$ grid, as in Gonzalez & Woods.

## 2.1 Filter construction and transfer functions

```python
def make_filter(kind, P, D0, n=None, highpass=False):
    D = dist_grid(P)                       # P may be int or (P, Q)
    if kind == 'ideal':        H = (D <= D0).astype(float)
    elif kind == 'butterworth': H = 1 / (1 + (D / D0) ** (2 * n))
    elif kind == 'gaussian':    H = np.exp(-D**2 / (2 * D0**2))
    return 1 - H if highpass else H
```

![six transfer functions](../outputs/P2/2_1_radial_profiles.png)
*Radial profiles of all six transfer functions (ILPF, BLPF n = 2, matched GLPF and their high-pass complements) on a common axis, D0 = 40, P = 1024; dotted: Gaussian with the same numerical D0 (not matched).*


### 2.1a Cutoff semantics

At $D=D_0$:
* $H_{ILPF}=1$, because the definition uses $D\le D_0$; the function jumps from 1 to 0 just beyond $D_0$, so the "cutoff" is the location of a discontinuity.
* $H_{BLPF}=\frac{1}{1+1}=\tfrac12$ for **every** order $n$.
* $H_{GLPF}=e^{-1/2}=0.6065$.

**Table — 2.1a Low-pass transfer functions evaluated at D = D0 (numerical vs analytic)**

| D0 | ILPF num | ILPF theory | BLPF n=2 num | BLPF theory | BLPF n=7 num | GLPF(D0) num | GLPF theory e^-1/2 | GLPF(D0'=D0/1.1774) num | matched theory |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |
| 40 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |
| 80 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |

Matched pairing used everywhere below: Gaussian parameter D0' = D0 / sqrt(2 ln 2) = 0.8493 D0 (half amplitude at D = D0, same as Butterworth of any order); the ideal filter's discontinuity is also at D0.


So the same number $D_0$ means "full pass" for the ideal filter, "half amplitude" for the Butterworth, and "60.65 % amplitude" (the 1σ point) for the Gaussian. A Gaussian with the same $D_0$ passes visibly more energy than the Butterworth, so comparing them at the same $D_0$ confounds *filter shape* with *bandwidth*.

**Matched Gaussian.** Require $e^{-D_0^2/2D_0'^2}=\tfrac12$:

$$\frac{D_0^2}{2D_0'^2}=\ln 2\;\Rightarrow\; D_0'=\frac{D_0}{\sqrt{2\ln2}}=\frac{D_0}{1.1774}=0.8493\,D_0 .$$

**Matched pairing used in every later comparison:** a "cutoff" $D_0$ means the half-amplitude radius. Butterworth (any $n$) uses $D_0$, the Gaussian uses $D_0'=D_0/1.1774$, and the ideal filter has its discontinuity at $D_0$.

### 2.1b Energy-based cutoff selection

$\alpha(r)=100\sum_{D\le r}|F|^2/\sum|F|^2$ on the padded ($P=1376$) centred spectrum; the radii are reported on that grid, which is the one the filters are built on.

**Table — 2.1b Power-retention radii for characters_test_pattern (688x688, padded P = 1376)**

| alpha target (%) | smallest radius r (padded grid) | alpha(r) achieved (%) | radius on unpadded 688 grid (reference) |
|---|---|---|---|
| 90 | 15.2971 | 90.0033 | 1.4142 |
| 95 | 45.5412 | 95.0001 | 19.0263 |
| 99 | 409.04 | 99 | 195.88 |
| 99.5 | 558.74 | 99.5 | 274.05 |

DC term alone carries 22.39 % of the padded power.


![alpha](../outputs/P2/2_1b_alpha_curve.png)
*Enclosed spectral power α(r) of the zero-padded characters test pattern, with the 90, 95, 99 and 99.5 % radii.*

**Why so much power sits at small radii.** $|F(0,0)|^2=(\sum f)^2$ grows with the *square* of the mean, and the pattern is a light-grey page (mean = 207.3). On the unpadded 688-grid the DC coefficient alone holds **89.6 %** of the total power, which is why the unpadded 90 % radius is just 1.41. Zero padding multiplies the image by a 688×688 box inside the 1376×1376 frame, which spreads the mean's power into the box's sinc-shaped spectrum around DC. On the padded grid, DC holds 22.4 % and the 90 % radius is 15.3. Beyond the mean, the large uniform regions and the slowly varying envelope put most of the remaining power at low frequencies; natural and graphic images have spectra falling roughly as $|F|^2\propto 1/f^{2}$ or faster.

**Why the remaining high frequencies still matter.** Power is a squared-amplitude measure dominated by large, smooth areas. What we *see* — edges, character strokes, the 1-px squares, the fine noise patches — occupies few pixels but needs *all* frequencies, with the correct phases, to stay sharp and in place (§1.2 showed that edge positions live in the phase and are spread over the whole spectrum). Removing the last 5 % of power ($D_0=45.5$) already turns the text and bars into blobs (§2.2c grid). The visual importance of a frequency band is not proportional to its energy.

### 2.1c Inverse design

Given $H(10)=\tfrac{16}{17}$ and $H(40)=\tfrac{1}{17}$ with $H=1/(1+(D/D_0)^{2n})$:

1. $\frac{1}{1+(10/D_0)^{2n}}=\frac{16}{17}\Rightarrow (10/D_0)^{2n}=\frac{17}{16}-1=\frac1{16}$.
2. $\frac{1}{1+(40/D_0)^{2n}}=\frac{1}{17}\Rightarrow (40/D_0)^{2n}=16$.
3. Divide (2) by (1): $(40/10)^{2n}=16\cdot16=256\Rightarrow 4^{2n}=4^4\Rightarrow \boxed{n=2}$.
4. Substitute into (1): $(10/D_0)^4=\tfrac1{16}\Rightarrow 10/D_0=\tfrac12\Rightarrow\boxed{D_0=20}$. Check with (2): $(40/20)^4=16$ ✓.

**Smallest order with $H(2D_0)\le0.01$:** $\frac{1}{1+2^{2n}}\le 0.01\iff 4^n\ge 99\iff n\ge\frac{\ln 99}{\ln 4}=3.3147\Rightarrow \boxed{n=4}$. Check: $n=3$ gives $1/65=0.0154>0.01$ ✗; $n=4$ gives $1/257=0.00389$ ✓.

**Table — 2.1c Inverse design: recovered n, D0 and minimal order for H(2D0) <= 0.01**

| quantity | value |
|---|---|
| n from ratio  (40/10)^(2n) = 256 | 2 |
| D0 from (10/D0)^(2n) = 1/16 | 20 |
| make_filter(n=2, D0=20) at D=10 | 0.9412 |
| target 16/17 | 0.9412 |
| make_filter(n=2, D0=20) at D=40 | 0.0588 |
| target 1/17 | 0.0588 |
| continuous min order: log(99)/log(4) | 3.3147 |
| make_filter(n=3, D0=20) at D=2D0=40 | 0.0154 |
| make_filter(n=4, D0=20) at D=2D0=40 | 0.0039 |
| n=4 also at a diagonal grid point D=sqrt(24^2+32^2)=40 | 0.0039 |


## 2.2 Ringing — prediction, measurement, reconciliation

**Pre-implementation prediction (dated 2026-10-08, written before `p2.py` existed).** The full text is in [`predictions/P2_2_ringing_prediction.md`](../predictions/P2_2_ringing_prediction.md). Summary:

* Far from the corners, the middle row sees an image that varies only in $x$: $s(x,y)=s_1(x)$. Its DFT is $S_1(u)\,\delta(v)$, confined to the line $v=0$. Hence $G(u,v)=H(u,0)S_1(u)\delta(v)$, and only the 1-D slice $H(u,0)$ matters. For the ILPF this slice is a 1-D ideal low-pass with cutoff $f_c=D_0/P$ cycles/pixel.
* The 1-D ideal LPF has impulse response $h(x)=\frac{\sin(2\pi f_cx)}{\pi x}$. Its step response is $\int_{-\infty}^x h=\frac12+\frac1\pi\mathrm{Si}(2\pi f_cx)$. For an edge at $x_e$ from $A$ to $B$:
$$g(x)=A+(B-A)\Big[\tfrac12+\tfrac1\pi\,\mathrm{Si}\big(2\pi\tfrac{D_0}{P}(x-x_e)\big)\Big].$$
* (i) The extrema satisfy $h=0$, i.e. $x-x_e=k\,P/(2D_0)$. The first maximum has value $\mathrm{Si}(\pi)=1.851937$, so
$$\text{OS}=100\Big(\frac{\mathrm{Si}(\pi)}{\pi}-\frac12\Big)=\mathbf{8.95\,\%}\ \text{for every } D_0 \quad(\max g = 213.4).$$
* (ii) The first peak is at $d_1=\dfrac{P}{2D_0}$ px = 51.2, 25.6, 12.8, 6.4 px for $D_0=10,20,40,80$ ($P=1024$).
* Gaussian: $H(u,0)=e^{-u^2/2D_0^2}$, whose spatial kernel is a positive Gaussian with $\sigma_s=P/(2\pi D_0)$. Then $g=A+(B-A)\,\Phi((x-x_e)/\sigma_s)$ is monotone, so the predicted overshoot is **0 %**.
* Discrepancies expected in advance: the discrete passband holds $2D_0+1$ samples (Dirichlet kernel, first peak near $P/(2D_0+1)$); the opposite edge and the finite square height perturb small-$D_0$ results; the zero-padded border adds a third edge.

### 2.2a Ideal filter — measured vs predicted

The edge is at $x_e=127.5$. OS $=100(\max g-B)/(B-A)$ on row 256. The first-peak distance is measured to the first local maximum inside the square (integer and parabolic sub-pixel).

**Table — 2.2a ILPF on the step edge, middle row y=256: predicted vs measured**

| D0 | OS pred. single edge (%) | OS pred. continuous, all 4 edges (%) | OS pred. discrete 1-D (%) | OS measured 2-D (%) | d1 pred. P/(2D0) | d1 pred. discrete P/(2D0+1) | d1 discrete 1-D model (sub-px) | d1 measured (integer px) | d1 measured (sub-px) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 8.949 | 6.6411 | 7.7749 | 3.4399 | 51.2 | 48.7619 | 44.1818 | 50.5 | 50.4504 |
| 20 | 8.949 | 9.2704 | 9.2105 | 11.4468 | 25.6 | 24.9756 | 25.6088 | 26.5 | 26.1965 |
| 40 | 8.949 | 9.8744 | 9.7208 | 8.2688 | 12.8 | 12.642 | 12.8107 | 12.5 | 12.7563 |
| 80 | 8.949 | 9.4141 | 9.4252 | 8.7791 | 6.4 | 6.3602 | 6.4381 | 6.5 | 6.4338 |

Distances are measured from the edge at x = 127.5 to the first local maximum inside the square.


![profiles](../outputs/P2/2_2a_profiles.png)
*Row-256 profiles of the ILPF-filtered step edge for D0 = 10, 20, 40, 80: measured (2-D), continuous Si prediction (all four edges), discrete 1-D prediction and the Gaussian with the same D0; magenta: predicted first peak P/(2D0).*

**Peak distance.** The prediction $P/(2D_0)$ is confirmed within ±0.5 px for $D_0\ge20$ (12.76 vs 12.8; 6.43 vs 6.4). The integer measurements are quantised to half-integers because the edge sits between pixels. At $D_0=10$ the measured 50.45 px is close to the single-edge value. The discrete 1-D model predicts 44.2 px there, because the ripple from the opposite edge (256 px ≈ 2.5 ripple periods away) shifts the maximum.

**Overshoot.** Three effects separate the 8.95 % continuous value from the measurements:
1. *Discrete frequency grid.* The ILPF keeps the integer frequencies $|u|\le D_0$, i.e. $2D_0+1$ samples. The kernel is a periodic Dirichlet kernel, not a sinc. Its step response overshoots by 9.2–9.7 % (the discrete 1-D column), slightly *more* than the continuous Gibbs value, because the effective cutoff is $(D_0+\tfrac12)/P$ and the sampled Si-curve is evaluated at integer offsets from a half-integer edge.
2. *Several edges on the row.* The opposite square edge and the zero-padded border (50 → 0) add their own Si-tails. The "all 4 edges" continuous prediction shows how much this matters at $D_0=10$ (6.64 %) and how quickly it vanishes for larger $D_0$.
3. *Finite square height (2-D effect).* The square is only 256 px tall, so the image is not purely $x$-varying. The top and bottom edges ring *vertically*, and at row 256 this ripple adds to or subtracts from the horizontal overshoot (−4.3 points at $D_0=10$, +2.2 at $D_0=20$). The decisive check is below: when every row is identical, the 2-D filtering reproduces the discrete 1-D model **exactly** (to round-off), and as the square is made taller the measurement converges to it.

**Table — 2.2a Reconciliation: overshoot on the middle row as the square is made taller (isotropic ILPF, same cutoff D0/1024 cycles/px)**

| D0 | OS discrete 1-D model (%) | OS 2-D, rows identical (infinite height) | OS 2-D, square 256 tall (original) | square 768 tall | square 1792 tall | square 3840 tall |
|---|---|---|---|---|---|---|
| 10 | 7.7749 | 7.7749 | 3.4399 | 6.6243 | 6.7185 | 6.8463 |
| 20 | 9.2105 | 9.2105 | 11.4468 | 9.8032 | 9.4397 | 9.3444 |
| 40 | 9.7208 | 9.7208 | 8.2688 | 9.2858 | 9.4795 | 9.6202 |
| 80 | 9.4252 | 9.4252 | 8.7791 | 9.2286 | 9.3241 | 9.3698 |

The infinite-height 2-D result reproduces the discrete 1-D model to round-off (validating the v = 0 argument); as the square grows taller the measurement converges to it. The 512x512 discrepancy is 2-D ringing from the top/bottom edges 128 px away (ripple period P/D0 = 102 px at D0 = 10).


**Near a corner.**

![corner](../outputs/P2/2_2a_corner.png)
*ILPF D0 = 40 near a corner: output, zoom on the top-left corner, and row profiles at the middle row, 4 px and 0.5 px inside the top edge.*

**Table — 2.2a ILPF D0=40: overshoot measured on rows approaching the top edge / corners**

| row y | distance to top edge (px) | max g on row | OS (%) | argmax x |
|---|---|---|---|---|
| 256 | 128.50 | 212.40 | 8.2688 | 140 |
| 200 | 72.5 | 213.93 | 9.2887 | 140 |
| 160 | 32.5 | 213.21 | 8.8092 | 140 |
| 140 | 12.5 | 228.49 | 18.9942 | 370 |
| 132 | 4.5 | 183.51 | -10.9961 | 141 |
| 128 | 0.5 | 137.66 | -41.5586 | 140 |
| 127 | -0.5 | 125.60 | -49.5978 | 371 |

Global 2-D maximum of g: 228.82 at (row, col) = (141, 141) (OS = 19.22 %); a 1-D Gibbs argument cannot predict this value.


Close to the top edge (rows 128–140) the profile is no longer a 1-D step. At row 128 the row lies on the edge itself, so the plateau is ≈ $A+(B-A)/2$ and OS is negative. At row 140 (12.5 px inside) the vertical Gibbs ripple of the top edge is at its first maximum ($d_1=12.8$!) and *adds* to the horizontal one: OS = 19 %. The global maximum, 228.8 (19.2 %), is at (141, 141), one ripple distance from **both** edges of the corner.

The 1-D argument fails here because near a corner $s$ varies in both $x$ and $y$. Its spectrum is spread over the whole $(u,v)$ plane (the product of two sinc-like spectra), not confined to $v=0$. So the *whole* 2-D disc $H(u,v)$ acts, and the 2-D ILPF kernel is the radially symmetric jinc $\propto J_1(2\pi f_c r)/r$, not a separable product of sincs. Superposing the ringing of two perpendicular edges, which the corner geometry brings into phase along the diagonal, gives roughly twice the 1-D overshoot.

**Gaussian.** As predicted, the overshoot is 0 (|OS| < $10^{-8}$ %, i.e. round-off) for all $D_0$, both for the same-$D_0$ and the matched $D_0'$ Gaussian, and every profile is monotone:

**Table — 2.2 Gaussian LPF on the step edge: predicted vs measured overshoot**

| D0 | variant | Gaussian parameter | OS predicted (%) | OS measured (%) | sigma_s = P/(2 pi D0) (px) | profile monotone on rising side (x = 60..256)? |
|---|---|---|---|---|---|---|
| 10 | same D0 | 10 | 0 | -8.337e-13 | 16.2975 | yes |
| 10 | matched D0' | 8.493 | 0 | -5.149e-09 | 19.1888 | yes |
| 20 | same D0 | 20 | 0 | 3.790e-14 | 8.1487 | yes |
| 20 | matched D0' | 16.986 | 0 | 1.895e-14 | 9.5944 | yes |
| 40 | same D0 | 40 | 0 | 3.790e-14 | 4.0744 | yes |
| 40 | matched D0' | 33.973 | 0 | 3.790e-14 | 4.7972 | yes |
| 80 | same D0 | 80 | 0 | 6.516e-10 | 2.0372 | yes |
| 80 | matched D0' | 67.946 | 0 | 1.895e-13 | 2.3986 | yes |


### 2.2b Butterworth order sweep ($D_0=40$)

The 1-D kernel is $h(x)=\mathcal F^{-1}\{H(u,0)\}$ with $H(u,0)=1/(1+(|u|/D_0)^{2n})$ on the 1024-point grid.

**Table — 2.2b Butterworth order sweep at D0 = 40 (P = 1024): overshoot and 1-D kernel ratio**

| n | OS measured (%) | \|min h\| / max h | min h | sum h |
|---|---|---|---|---|
| 1 | 9.302e-06 | 2.519e-06 | -2.938e-07 | 1 |
| 2 | 3.359 | 0.0432 | -0.0037 | 1 |
| 3 | 5.6032 | 0.0966 | -0.0079 | 1 |
| 5 | 7.4995 | 0.1577 | -0.0125 | 1 |
| 10 | 8.4865 | 0.1999 | -0.0157 | 1 |
| 20 | 8.4337 | 0.2124 | -0.0166 | 1 |
| ideal (n -> inf) | 8.2688 | 0.2173 | -0.0172 | 1 |
| continuous Gibbs limit | 8.949 | 0.2172 | - | 1 |

Continuous sinc: |min| / max = |sin(4.4934)/4.4934| = 0.2172 (first side-lobe).


![butterworth](../outputs/P2/2_2b_butterworth.png)
*Left: 1-D kernels h(x) = IDFT{H(u,0)} of BLPFs (D0 = 40) of increasing order and of the ILPF, normalised to their maximum. Right: the corresponding step-edge profiles.*

The overshoot rises monotonically with $n$ from 0 ($n=1$) through 3.4 % ($n=2$), 5.6 %, 7.5 %, to ≈ 8.4–8.5 % for $n=10,20$, approaching the measured ideal-filter value (8.27 % in this 2-D geometry; the continuous limit is 8.95 %). The non-monotone last step (n = 10 → 20 → ideal) is a discrete-grid effect: at $D=40$ exactly the Butterworth passes 0.5 while the ILPF passes 1.

**Why $n=1$ does not ring.** $H(u,0)=\frac{1}{1+(u/D_0)^2}$ is a Lorentzian. Its inverse Fourier transform is a two-sided exponential, $h(x)\propto e^{-2\pi D_0|x|/P}>0$ everywhere. The measured $|\min h|/\max h=2.5\times10^{-6}$ is round-off and periodic-wrap level, and the 2-D overshoot is $10^{-5}$ %. For $n\ge2$ the transfer function has a "shoulder" (flat passband with steeper roll-off). Its kernel must therefore oscillate, and the first negative lobe grows from 4.3 % ($n=2$) of the peak to 21.2 % ($n=20$), close to the sinc's 21.72 %. The overshoot tracks $|\min h|/\max h$ monotonically: the negative lobes are what subtract on the dark side and push the bright side above $B$.

**Proof: a non-negative, unit-sum kernel cannot overshoot.** Let $h(k)\ge0$ with $\sum_k h(k)=1$, and let the input satisfy $A\le s\le B$ everywhere (true for a step, with zero-padding only lowering values to $0\le A$). Then
$$g(x)=\sum_k h(k)\,s(x-k)\le\sum_k h(k)\,B=B,\qquad g(x)\ge\sum_k h(k)\,A=A .$$
$g(x)$ is a convex combination of input values, so $\min s\le g\le\max s$: no overshoot and no undershoot. $\blacksquare$

The converse also holds in the sense that matters here: if $h$ has a negative lobe at offset $k_0$, then a step positioned so that this lobe falls on the dark side and the positive mass on the bright side gives $g>B$. That is exactly the ILPF/high-order-BLPF situation.

### 2.2c Visual comparison on the characters pattern

Radii from 2.1b; BLPF $n=2$; GLPF with matched $D_0'=D_0/1.1774$.

![grid](../outputs/P2/2_2c_grid.png)
*ILPF, BLPF (n = 2) and matched GLPF applied to the characters test pattern at the 90 / 95 / 99 / 99.5 % power radii. Red and cyan boxes and arrows mark two places where the ideal filter rings: the vertical bars and the large black squares.*
![zoom](../outputs/P2/2_2c_zoom.png)
*Zoomed insets at D0 = 45.5 of the two marked regions: ghost bars and ripple frames for the ILPF, almost none for BLPF and GLPF.*

**Ringing locations in the ideal case** (red/cyan boxes and arrows):
1. *The vertical bars:* multiple ghost copies of each bar and ripples in the white gaps between them, and in the background below the bars.
2. *The large black squares (top right):* bright/dark halos framing each square, with ripple "frames" repeating outward. At $D_0=45.5$ the ripples also cover the whole page (wave patterns around the large "a" and the circles).

At $D_0=409$ and $559$ the ripples are faint but still measurable around the bars.

**Table — 2.2c Ringing vs sharpness on the characters pattern (background std below the bars = ringing; max \|dI/dx\| across bars = sharpness)**

| D0 | ringing ILPF | ringing BLPF2 | ringing GLPF | sharpness ILPF | sharpness BLPF2 | sharpness GLPF |
|---|---|---|---|---|---|---|
| 15.2971 | 12.6353 | 3.5782 | 2.1882 | 2.2623 | 1.7752 | 1.5105 |
| 45.5412 | 6.8678 | 0.5881 | 0.0822 | 18.9577 | 12.9193 | 12.7133 |
| 409.04 | 1.1884 | 0.004 | 0.0057 | 150.56 | 142.33 | 138.25 |
| 558.74 | 0.9987 | 0.0088 | 0.008 | 193.84 | 178.60 | 169.15 |


**Sharpness–ringing trade-off.** At the same half-amplitude radius the ILPF keeps the steepest edges (max gradient 18.96 vs 12.92 BLPF and 12.71 GLPF at $D_0=45.5$; 150.6 vs 142.3 vs 138.3 at $D_0=409$). It does so because it passes every frequency up to $D_0$ at full gain. It pays with ringing 10–100× larger than the other two: background std 6.87 vs 0.59 vs 0.08 at $D_0=45.5$. The Gaussian is the smoothest roll-off: it never rings, but it is the blurriest. Butterworth $n=2$ sits in between — nearly ringing-free with slightly sharper edges than the Gaussian — which is why it is the usual practical compromise.

### 2.2d Gaussian equivalence

**Derivation.** On the $P$-point grid, index $u$ corresponds to $f=u/P$ cycles/pixel, so $H(f)=e^{-P^2f^2/2D_0^2}$. A spatial Gaussian $g(x)=\frac{1}{\sqrt{2\pi}\sigma_s}e^{-x^2/2\sigma_s^2}$ has Fourier transform $e^{-2\pi^2\sigma_s^2f^2}$. Equating the exponents,

$$2\pi^2\sigma_s^2=\frac{P^2}{2D_0^2}\ \Rightarrow\ \boxed{\sigma_s=\frac{P}{2\pi D_0}}\quad(P=1024:\ 16.30,\ 4.07,\ 1.02\ \text{px for } D_0=10,40,160).$$

The comparison uses `scipy.ndimage.gaussian_filter` (verification only) with `mode='constant'`, matching the zero padding.

**Table — 2.2d Frequency-domain GLPF (P=1024, cameraman) vs scipy.ndimage.gaussian_filter(sigma = P/(2 pi D0), mode=constant)**

| D0 | sigma_s (px) | max\|g_freq - g_spatial\| truncate=4 | max diff truncate=10 | max diff, 20-px border excluded | H at Nyquist (u = P/2) |
|---|---|---|---|---|---|
| 10 | 16.2975 | 0.0155 | 1.705e-13 | 1.705e-13 | 0 |
| 40 | 4.0744 | 0.0128 | 1.421e-13 | 1.421e-13 | 2.646e-36 |
| 160 | 1.0186 | 0.0965 | 0.0962 | 0.0962 | 0.006 |


**Why the error is not zero.**
1. **Kernel truncation.** `gaussian_filter` cuts the kernel at `truncate`·σ (4σ by default) and renormalises; the frequency-domain filter has infinite support (periodic over $P$). This gives the 0.013–0.016 errors at $D_0=10,40$, which disappear (to $10^{-13}$) with `truncate=10`.
2. **Sampling in the "wrong" domain.** The frequency filter samples a Gaussian in *frequency* and is cut at the Nyquist limit $|u|\le P/2$. `gaussian_filter` samples a Gaussian in *space*, and the DTFT of a sampled Gaussian is the **periodised** (aliased) frequency Gaussian $\sum_k e^{-2\pi^2\sigma_s^2(f-k)^2}$. The two agree only if the frequency Gaussian is negligible at $|f|=\tfrac12$.

**Why it grows with $D_0$.** A large $D_0$ means a wide frequency Gaussian and a narrow spatial one. At $D_0=160$, $H(P/2)=e^{-512^2/2\cdot160^2}=0.006$, so the frequency-domain filter truncates the tails at Nyquist while the spatial filter aliases them back. With $\sigma_s=1.02$ px the sampled spatial kernel is no longer a faithful Gaussian. This error does **not** vanish with a longer spatial kernel (0.096 for both truncations) and is spread over the whole image, not just the border.

## 2.3 Applications

### 2.3a Noise–blur trade-off (cameraman, σ = 20, seed 2026)

The noise is added to the 0–255 image and **not** clipped before filtering; outputs are clipped to [0, 255] for PSNR. $D_0$ is the half-amplitude radius on the 1024-grid; the Gaussian uses $D_0'=D_0/1.1774$. The mandated sweep is $D_0=5..150$. Because all three curves were still rising at 150, the sweep was extended to 400 to locate the true maxima (shaded region of the plot).

![psnr](../outputs/P2/2_3a_psnr_sweep.png)
*PSNR vs half-amplitude radius D0 for the three low-pass families on the noisy cameraman (σ = 20); the shaded band is the extension beyond the mandated 5–150.*

**Table — 2.3a Optimal D0 (half-amplitude radius, P = 1024) for cameraman + N(0, 20^2) noise, seed 2026; noisy PSNR = 22.42 dB**

| family | optimal D0 (sweep 5..400) | peak PSNR (dB) | best D0 within mandated 5..150 | PSNR at that D0 (dB) | equiv. spatial sigma_s (px) |
|---|---|---|---|---|---|
| ILPF | 223 | 26.425 | 150 | 25.6745 | - |
| BLPF n=2 | 240 | 27.5776 | 150 | 26.6114 | - |
| GLPF (D0'=D0/1.1774) | 252 | 27.6431 | 150 | 26.5095 | 0.7615 |


![best](../outputs/P2/2_3a_best_outputs.png)
*Noisy cameraman and the PSNR-optimal output of each low-pass family.*

**Why the curves peak where they do.** Low-pass filtering white noise of variance $\sigma^2$ leaves a residual noise variance $\sigma^2\cdot\frac{1}{PQ}\sum H^2$, which grows like the pass area $\propto D_0^2$. The signal error is the energy $\sum (1-H)^2|F|^2$ removed from the image, which falls as $D_0$ grows because the cameraman's spectrum decays roughly as $1/f^2$. The optimum lies where the image PSD drops to about the noise level — the "SNR = 1" radius. The cameraman has a lot of fine texture (grass, coat folds) and σ = 20 is moderate, so this radius is high: ≈ 0.22–0.25 of the padded grid, i.e. a spatial Gaussian of only $\sigma_s\approx0.76$ px. Within the mandated 5–150 window the best value is therefore at the window edge (D0 = 150) for every family.

**Why the ideal filter has the lowest peak (26.43 dB vs 27.58/27.64 dB).** The MMSE-optimal linear gain is the smooth Wiener curve $W(f)=\frac{S_{ff}}{S_{ff}+S_{nn}}$ (Problem 5), which tapers gradually where SNR ≈ 1. The Gaussian and the $n=2$ Butterworth have exactly this kind of gradual roll-off. The ILPF is the worst possible approximation of it: it passes every noisy frequency inside $D_0$ at full gain and deletes all signal just outside. It also adds Gibbs ringing (2.2) around every edge, a structured error that counts fully in the MSE. Its optimum is also at a slightly lower radius (223 vs 240/252), because ringing penalises pushing the brick wall outward. The Gaussian and BLPF $n=2$ are within 0.07 dB of each other.

### 2.3b Character repair (text_gaps.tif, Gaussian LPF)

The broken strokes have gaps of 1–2 px (the original Gonzalez file name is "text gaps of 1 and 2 pixels"). The Gaussian must have a spatial σ comparable to the gap ($\sigma_s=P/(2\pi D_0)$, with $P,Q=888,1016$, so $D_0=90$ gives $\sigma_s\approx1.6$–$1.8$ px) but smaller than the white space inside and between letters (~3–4 px).

To make the choice objective, each output is Otsu-thresholded (implemented from scratch) and compared with reference glyphs. A reference glyph is a connected component of the original ink after a 1-px dilation, which bridges exactly the 1–2 px gaps. A glyph is *broken* if its ink lands in more than one output component, and two glyphs are *merged* if one output component covers both:

**Table — 2.3b text_gaps: glyph integrity after GLPF + Otsu threshold**

| filter | Gaussian D0 | half-amplitude radius | Otsu threshold | # dark components | # broken glyphs | # merged glyphs |
|---|---|---|---|---|---|---|
| original (threshold 128) | - | - | - | 266 | 55 | 0 |
| GLPF | 40 | 47.1 | 218 | 39 | 0 | 34 |
| GLPF | 60 | 70.6 | 213 | 68 | 0 | 44 |
| GLPF | 70 | 82.4 | 209 | 134 | 2 | 44 |
| GLPF | 80 | 94.2 | 206 | 181 | 8 | 12 |
| GLPF | 90 | 106.00 | 200 | 198 | 11 | 0 |
| GLPF | 100 | 117.70 | 197 | 198 | 11 | 0 |
| GLPF | 120 | 141.30 | 192 | 201 | 14 | 0 |
| GLPF | 160 | 188.40 | 180 | 205 | 18 | 0 |
| GLPF | 240 | 282.60 | 158 | 223 | 32 | 0 |

Reference glyphs = 8-connected components of the original ink dilated by one pixel (186 glyphs; the gaps in this image are 1-2 px). A glyph is "broken" if its ink falls into >1 output components, two glyphs are "merged" if one output component covers ink of >1 reference glyph. The floor of ~11 "broken" glyphs is an artefact of the reference (i/j dots and quote marks fused to neighbouring strokes by the dilation, but legitimately separate).

2.3b ILPF at the same half-amplitude radius (106.0): # components = 147, broken = 7, merged = 33; background std (rows 400-440 blank strip) GLPF = 2.474, ILPF = 8.778


The original has 55 broken glyphs. Strong blur ($D_0\le80$) joins everything but merges neighbouring letters (12–44 merges, illegible at 40–70). Weak blur ($D_0\ge120$) is crisp but leaves gaps (14–32 broken). **$D_0=90$ (half-amplitude radius 106) is the smallest radius with zero merged glyphs**, and the broken count there (11) is at the floor of the metric: those 11 are i/j dots and quote marks that the dilation fused, not real breaks. This is the chosen value; Gonzalez & Woods used 80 on this image, consistent with our visual sweep, where $D_0=80$ also looks fine but merges 12 letter pairs.

![text](../outputs/P2/2_3b_text_repair.png)
*Character repair: original, GLPF with D0 = 90 and the ideal filter at the same half-amplitude radius, with zooms.*
![text sweep](../outputs/P2/2_3b_text_sweep.png)
*GLPF outputs for D0 = 40, 70, 90, 160 and 240: merging below D0 ≈ 80, remaining gaps above ≈ 120.*

**Ideal filter at the same half-amplitude radius (106).** The brick-wall's sinc/jinc kernel has negative lobes (2.2b). Every stroke gets ghost echoes ~$P/(2D_0)\approx4$–5 px away — about one stroke spacing — so ripples fill the counters of letters and the gaps between them. The paper also becomes a textured grey (background std 8.78 vs 2.47 for the Gaussian). After thresholding there are 33 merged glyphs and only 147 components (vs 198 for the Gaussian): the ringing *joins different characters* instead of just closing gaps, and legibility is clearly worse (right column of the figure).

### 2.3c High-pass filtering, the DC term, HFE and ridge maps (thumb_print.tif)

The common half-amplitude radius is $D_0=50$ on the 1924×2052 grid: IHPF $D_0=50$, BHPF $n=4$ $D_0=50$, GHPF $D_0'=42.47$.

**Table — 2.3c High-pass outputs on thumb_print (half-amplitude radius 50, P x Q = (1924, 2052)); input mean = 142.728**

| filter | H_HP(P/2,Q/2) | mean of full padded output | mean of cropped output | min | max |
|---|---|---|---|---|---|
| IHPF | 0 | 0 | 1.3771 | -119.01 | 161.73 |
| BHPF n=4 | 0 | 1.179e-16 | 1.4101 | -111.86 | 161.20 |
| GHPF | 0 | 0 | 1.9949 | -98.1158 | 160.59 |


**Mean of the output.** For every high-pass filter $H_{HP}(P/2,Q/2)=1-H_{LP}(0)=1-1=0$. The centre of the shifted spectrum is the DC coefficient, $F(0,0)=\sum f$, so the output's DC coefficient is $0\cdot F(0,0)=0$. The mean of the full padded output is therefore exactly 0 (to $10^{-16}$), whatever the input mean (142.7). The cropped region has a small non-zero mean (1.4–2.0) because the filtered signal spills into the padded border: the cropped and discarded parts must sum to zero together, not separately. The visible consequence is that high-pass images lose all tonal information — dark and light regions both become mid-grey (≈ 0) and only ridge oscillations remain.

**High-frequency emphasis.** $H_{HFE}=k_1+k_2H_{HP}$ (with the GHPF), so $H_{HFE}(\text{DC})=k_1$: $k_1$ sets how much of the original tone (DC and low frequencies) is kept, and $k_1+k_2$ is the gain on ridges. We use **$k_1=1.0$, $k_2=1.5$**. The low frequencies are passed unchanged, so the mean is restored (145.7 vs 142.7; the residual 3.0 = $k_2	imes$ the 2.0 crop offset of the GHPF output above), while the ridge band is amplified 2.5×.

**Table — 2.3c High-frequency emphasis H = k1 + k2 H_GHPF: tonal (mean) content**

| output | mean | std |
|---|---|---|
| original | 142.73 | 40.4272 |
| GHPF | 1.9949 | 30.0908 |
| HFE k1=0.5, k2=0.75 | 72.8603 | 40.2023 |
| HFE k1=0.5, k2=1.5 | 74.3564 | 61.9879 |
| HFE k1=1.0, k2=1.0 | 144.72 | 66.3475 |
| HFE k1=1.0, k2=1.5 | 145.72 | 80.4046 |
| HFE k1=1.0, k2=2.0 | 146.72 | 94.7657 |


![HP](../outputs/P2/2_3c_highpass.png)
*Thumb print: input, IHPF / BHPF (n = 4) / GHPF outputs at a common half-amplitude radius of 50 (each with mean ≈ 0), high-frequency emphasis, and zooms of the binary ridge maps thresholded at 0.*
![HFE](../outputs/P2/2_3c_hfe_zoom.png)
*Zoom: original, GHPF alone (tone lost) and high-frequency emphasis k1 = 1, k2 = 1.5 (tone kept, ridges sharpened).*

**Binary ridge map.** Thresholding the BHPF output at 0 (ridges have positive response, valleys negative) gives a clean binary ridge map (`2_3c_bhpf_binary.png`). Compared with the other two filters:

**Table — 2.3c Binary ridge maps (threshold at 0): cleanliness**

| filter | # white components | # tiny components (< 20 px) | % pixels disagreeing with >= 6 of 8 neighbours (speckle) | % white |
|---|---|---|---|---|
| IHPF | 876 | 809 | 0.4096 | 47.2052 |
| BHPF n=4 | 878 | 797 | 0.3879 | 47.144 |
| GHPF | 1149 | 1051 | 0.5168 | 48.085 |


The **BHPF ($n=4$) gives the cleanest ridges**: the fewest tiny fragments and the least speckle, closely followed by the IHPF, while the GHPF is clearly worst. The reason is the shape of the stop band at the same half-amplitude radius:
* The GHPF rises slowly from DC. At $D=25$ it still passes $1-e^{-\ln 2/4}=16\%$, while the BHPF passes $(0.5)^8/(1+0.5^8)=0.4\%$. Low-frequency smudges, pressure variations and illumination therefore leak through and shift the zero level locally, so ridges fragment where the print is light or blotchy.
* The IHPF removes those low frequencies completely, but its sharp edge rings. Ridge echoes and spurious short segments appear near ridge endings and bifurcations.
* The 4th-order Butterworth removes the low-frequency band almost as completely as the ideal filter, but with a smooth transition that causes negligible ringing — the best of both.


---

# Problem 3 — Homomorphic filtering: illumination and reflectance

Code: [`code/p3.py`](../code/p3.py). Data: `Q3/tunnel_image.jpg` (3000×3644 RGB phone photo looking down a tunnel/pipe). It has a saturated light opening in the centre and deep shadow everywhere else (median grey level 21, 1.2 % of pixels ≥ 250) — strong, smooth, radial vignetting-like illumination. We convert it to luma ($0.299R+0.587G+0.114B$) and take 4×4 block means (911×750). This keeps the 27-setting sweep fast on 2× padded grids and also averages away some sensor noise. All numbers below are on this image.

## 3.1 The multiplicative model

The image-formation model is

$$I(x,y)=L(x,y)\,R(x,y),\qquad \underbrace{L>0}_{\text{illumination, slowly varying}},\qquad \underbrace{0<R\le1}_{\text{reflectance, fine detail}}.$$

**Why the log makes the problem linear-filterable.** The Fourier transform is linear over sums, not products:
$$\mathcal F\{L R\}=\mathcal F\{L\} * \mathcal F\{R\}\quad(\text{a convolution of spectra}).$$
Illumination and reflectance spectra are therefore *smeared into each other*. Every frequency of $I$ contains contributions of both, and no multiplicative mask $H(u,v)$ can act on one without the other. Taking the log turns the product into a sum,
$$z=\ln I=\ln L+\ln R\;\Rightarrow\; Z(u,v)=\mathcal F\{\ln L\}+\mathcal F\{\ln R\},$$
and by linearity a filter acts on each term separately:
$$S=HZ=H\,\mathcal F\{\ln L\}+H\,\mathcal F\{\ln R\}.$$
$\ln L$ is smooth, so its energy is concentrated at low frequencies; $\ln R$ carries the edges and texture at high frequencies. With $H<1$ at low and $H>1$ at high frequencies, the illumination is compressed and the reflectance is amplified, and $\exp(\mathcal F^{-1}\{S\})=L'^{\,}R'$ returns to the intensity domain. A gain $\gamma_L$ on the illumination becomes the power law $L^{\gamma_L}$: dynamic-range compression of the light that is *multiplicatively* correct, so a shadow 25× darker becomes only $25^{\gamma_L}$× darker.

**Why the log must be taken *before* the Fourier transform.** The filter must act on a representation in which $L$ and $R$ are *additively* separated *and* in which each lives in its own band. That is $\mathcal F\{\ln I\}$, not $\ln\mathcal F\{I\}$. "Filtering $I$ in its log-magnitude spectrum", i.e. replacing $|F_I|$ by $\exp(H\cdot\ln|F_I|)$ and keeping the phase, goes wrong in four ways:
1. $\ln|\mathcal F\{LR\}|=\ln|\mathcal F\{L\}*\mathcal F\{R\}|$ does **not** split into $\ln|\mathcal F L|+\ln|\mathcal F R|$, because the log of a convolution is not a sum. The illumination's influence is spread over all frequencies of $\ln|F_I|$, so no frequency mask can isolate it.
2. A multiplicative gain on illumination ($L\to cL$) shifts $\ln I$ by the constant $\ln c$ (pure DC, easily removed by $\gamma_L$). In the spectrum, $\ln|F_I|$ also changes by $\ln c$ at **every** frequency, and a high-emphasis $H$ amplifies that shift at high frequencies instead of suppressing it.
3. $H$ applied to $\ln|F|$ raises every magnitude to a frequency-dependent power, $|F|^{H(u,v)}$. That is a non-linear, signal-dependent magnitude remapping (like "alpha-rooting"), not a convolution. The result has no meaningful spatial interpretation and destroys the global tone.
4. Only the magnitude is modified. The spatial structure that encodes *where* the bright region is lives in the phase (§1.2), so the illumination layout is untouched by design.

The demonstration below uses the same $H$ in three domains. Only the correct one flattens the light *and* keeps a natural look. Filtering $I$ directly (no log) is a plain linear high-emphasis filter: it barely compresses the 25:1 light ratio, and the bright region dominates (21 % of the bright ROI saturated). Filtering the log-magnitude spectrum gives an almost uniform grey image (CV 0.006) containing only edge rings around the opening — all tonal relations are destroyed.

![log order](../outputs/P3/3_1_log_order_demo.png)
*The same H applied in three domains: correct homomorphic filtering of log I, linear filtering of I, and filtering of the log-magnitude spectrum.*

**Table — 3.1 Why log first: same H, different domains**

| variant | CV (flatness) | local std shadow A | % sat. bright ROI | halo rise |
|---|---|---|---|---|
| correct homomorphic | 0.8076 | 4.6099 | 8.2656 | 0.0365 |
| no log (linear filter on I) | 1.0289 | 1.8759 | 5.6445 | 0.0621 |
| filter on log-magnitude spectrum | 0.0057 | 2.453 | 1.1211 | 0.0675 |


## 3.2 Implementation and tuning

$$H(u,v)=(\gamma_H-\gamma_L)\big[1-e^{-c\,D^2(u,v)/D_0^2}\big]+\gamma_L,\quad c=1,$$

applied as: $z=\ln(1+I)$, mirror-pad to $2M\times2N$, centred FFT, multiply by $H$, inverse FFT, real part, crop, and $\hat I=e^{(\cdot)}-1$. The output is mapped linearly to [0, 255] with 0.1 %/99.9 % percentile clipping, and the same mapping is used for every setting. Mirror padding (not zeros) is used because $\ln(1+0)=0$ next to $\ln(1+I)\approx3$ would create an artificial step at the image border, and the high-emphasis filter would turn it into a bright frame.

**Metrics.**
* *Flatness* = coefficient of variation (std/mean) of the output blurred with a σ = 50 px Gaussian, which keeps only the large-scale brightness; lower means flatter illumination.
* *Local contrast* = mean 7×7 local standard deviation in two shadow ROIs and one bright ROI (rectangles in the comparison figure).
* *Blow-out* = % of the bright ROI at ≥ 250.
* *Halo index.* Inside the saturated opening (equivalent radius $R_{sat}=50.3$ px) the input is clipped flat and contains no information, so any structure there is created by the filter. The index is the brightest rim value minus the mean of the inner half of the disc in the radial profile (units of 255). A setting is a halo case if the index exceeds 0.04 (≈ 10 grey levels).

### Parameter sweep: $\gamma_L\in\{0.15,0.35,0.6\}$, $\gamma_H\in\{1.2,1.6,2.2\}$, $D_0\in\{5,15,50\}$ (1822 × 1500 padded grid)

Each figure is a 3×3 grid (rows γ_L, columns γ_H); titles give CV and halo index, and **red titles are halo cases**.

![D0=5](../outputs/P3/3_2_sweep_D0_5.png)
*Homomorphic sweep, D0 = 5: rows γL ∈ {0.15, 0.35, 0.6}, columns γH ∈ {1.2, 1.6, 2.2}; red titles mark halo cases.*
![D0=15](../outputs/P3/3_2_sweep_D0_15.png)
*Homomorphic sweep, D0 = 15 (same layout).*
![D0=50](../outputs/P3/3_2_sweep_D0_50.png)
*Homomorphic sweep, D0 = 50 (same layout).*

**Table — 3.2 Homomorphic sweep (c = 1, padded grid 1822 x 1500, mirror padding). CV = std/mean of the sigma=50 px blurred output (lower = flatter illumination); halo index = (brightest rim) - (mean inner half) of the radial profile inside the saturated, originally flat light opening (R_sat = 50.3 px), in units of 255**

| gamma_L | gamma_H | D0 | CV (flatness) | halo rise | halo > 0.040? | local std shadow A | local std shadow B | local std bright | % sat. bright ROI |
|---|---|---|---|---|---|---|---|---|---|
| input | - | - | 1.4028 | 0 | - | 0.8413 | 0.7235 | 6.3249 | 31.0039 |
| 0.15 | 1.2 | 5 | 0.6418 | 0.0991 | YES | 4.9021 | 3.1945 | 9.3978 | 8.2812 |
| 0.15 | 1.6 | 5 | 0.6849 | 0.1235 | YES | 4.7651 | 2.9809 | 10.6847 | 7.0312 |
| 0.15 | 2.2 | 5 | 0.7808 | 0.1584 | YES | 4.3952 | 2.5497 | 12.3184 | 5.8828 |
| 0.35 | 1.2 | 5 | 0.877 | 0.0726 | YES | 3.1286 | 2.1706 | 8.4758 | 9.9492 |
| 0.35 | 1.6 | 5 | 0.9172 | 0.1005 | YES | 3.146 | 2.0956 | 9.9754 | 8.0195 |
| 0.35 | 2.2 | 5 | 1.0113 | 0.1394 | YES | 2.9751 | 1.8385 | 11.8063 | 6.3633 |
| 0.6 | 1.2 | 5 | 1.115 | 0.0466 | YES | 1.8736 | 1.4021 | 7.7776 | 13.0898 |
| 0.6 | 1.6 | 5 | 1.1658 | 0.0761 | YES | 1.9237 | 1.3828 | 9.36 | 9.2148 |
| 0.6 | 2.2 | 5 | 1.2726 | 0.1176 | YES | 1.8526 | 1.2377 | 11.3066 | 6.9961 |
| 0.15 | 1.2 | 15 | 0.363 | 0.1775 | YES | 9.5914 | 6.7541 | 12.4957 | 0.6289 |
| 0.15 | 1.6 | 15 | 0.3159 | 0.1975 | YES | 10.0472 | 6.9567 | 13.1128 | 0.0547 |
| 0.15 | 2.2 | 15 | 0.2785 | 0.2089 | YES | 10.0506 | 6.7405 | 13.0437 | 0.0039 |
| 0.35 | 1.2 | 15 | 0.6873 | 0.1154 | YES | 5.0751 | 3.744 | 9.9548 | 7.8672 |
| 0.35 | 1.6 | 15 | 0.6212 | 0.1604 | YES | 6.1469 | 4.4465 | 12.0339 | 5.9531 |
| 0.35 | 2.2 | 15 | 0.5601 | 0.217 | YES | 7.4317 | 5.1752 | 14.4282 | 3.3633 |
| 0.6 | 1.2 | 15 | 0.9957 | 0.0684 | YES | 2.5367 | 1.9806 | 8.3485 | 11.3594 |
| 0.6 | 1.6 | 15 | 0.9445 | 0.1126 | YES | 3.1514 | 2.4173 | 10.3894 | 7.8828 |
| 0.6 | 2.2 | 15 | 0.8801 | 0.1731 | YES | 3.9706 | 2.9349 | 12.9694 | 5.7031 |
| 0.15 | 1.2 | 50 | 0.4977 | 0.0657 | YES | 9.1769 | 8.831 | 14.6989 | 0.4961 |
| 0.15 | 1.6 | 50 | 0.3955 | 0.0751 | YES | 9.8284 | 9.5276 | 15.7824 | 0.1758 |
| 0.15 | 2.2 | 50 | 0.2897 | 0.0812 | YES | 10.045 | 9.7917 | 16.0856 | 0.0508 |
| 0.35 | 1.2 | 50 | 0.8076 | 0.0365 | no | 4.6099 | 4.3942 | 10.6216 | 8.2656 |
| 0.35 | 1.6 | 50 | 0.7619 | 0.054 | YES | 5.6502 | 5.5203 | 13.2343 | 4.1484 |
| 0.35 | 2.2 | 50 | 0.6937 | 0.0733 | YES | 6.64 | 6.6014 | 15.8006 | 1.0352 |
| 0.6 | 1.2 | 50 | 1.0436 | 0.0171 | no | 2.2917 | 2.1386 | 8.4283 | 17.3477 |
| 0.6 | 1.6 | 50 | 1.0163 | 0.0321 | no | 2.8257 | 2.755 | 10.7194 | 9.0938 |
| 0.6 | 2.2 | 50 | 0.9785 | 0.0548 | YES | 3.5763 | 3.6071 | 13.8183 | 5.6836 |

Selected (flattest halo-free): gamma_L=0.35, gamma_H=1.2, D0=50. Strongest halo: (0.35, 2.2, 15).


**Settings that flatten illumination while preserving local contrast.**
* A low $\gamma_L$ compresses the illumination: CV drops from 1.40 (input) to 0.28–0.36 at $\gamma_L=0.15$.
* $\gamma_H>1$ restores local contrast. Shadow local std rises from 0.84 to 4.6–10.
* The best compromise without halos is **$\gamma_L=0.35$, $\gamma_H=1.2$, $D_0=50$**: CV 0.81, shadow-A contrast 4.61 (5.5× the input), bright-ROI contrast 10.6 and only 8 % of the bright ROI saturated. $\gamma_L=0.6$, $\gamma_H=1.6$, $D_0=50$ is also halo-free but flattens less (CV 1.02).

**Settings that produce visible halos.**
* *Small to mid $D_0$ (5–15) with a large gain ratio $\gamma_H/\gamma_L$.* The strongest is $(0.35, 2.2, 15)$ with halo 0.217; the most extreme flattening, $(0.15, \cdot, 15)$, has index 0.18–0.21.
* *Mechanism.* The spatial kernel of $H$ is $\gamma_H\delta-(\gamma_H-\gamma_L)\,G_{\sigma}$, with a Gaussian of width $\sigma\propto P/D_0$. When σ is comparable to the bright opening (≈ 100 px diameter), the subtracted blurred copy is largest at the centre of the bright disc and falls off at its rim. The saturated disc becomes a grey "dish" with a bright rim, and a dark ring forms just outside it. That is the classic halo: the log-domain filter enhances the edge *and* subtracts the local mean, so the dynamic range is borrowed from the region next to the strong edge.
* *Large $D_0$ (50).* The subtracted Gaussian is narrow, so it acts mostly on fine detail and the dish is shallow (index ≤ 0.08). The halo then grows with $\gamma_H-\gamma_L$.
* *Very small $D_0$ (5).* Barely anything beyond the global illumination is subtracted. With $\gamma_L$ low the image is nevertheless rescaled non-uniformly at the scale of the whole tunnel, so the disc still dishes (0.05–0.16).

### Comparison with global histogram equalisation

HE is implemented from scratch as a CDF mapping of the 8-bit histogram (the Assignment 1 method).

![comparison](../outputs/P3/3_2_comparison.png)
*Input, global histogram equalisation, the selected homomorphic result and the strongest-halo setting; boxes mark the two shadow ROIs and the bright ROI.*
![crops](../outputs/P3/3_2_crops.png)
*Bright-region and shadow crops for HE, the selected homomorphic setting and the halo case.*
![radial](../outputs/P3/3_2_radial_profiles.png)
*Radial intensity profiles around the light opening. HE saturates the core; the halo case shows the "dished" core with a bright rim.*

**Table — 3.2 Local contrast: homomorphic vs global histogram equalisation (7x7 local std on the 0-255 output)**

| method | local std shadow A | local std shadow B | local std bright ROI | % saturated (>=250) in bright ROI | CV (flatness) | halo rise |
|---|---|---|---|---|---|---|
| input (percentile stretch) | 0.8413 | 0.7235 | 6.3249 | 31.0039 | 1.4028 | 0 |
| global histogram equalisation | 6.7652 | 4.0722 | 0.726 | 58.2812 | 0.4813 | 0 |
| homomorphic (0.35, 1.2, 50) | 4.6099 | 4.3942 | 10.6216 | 8.2656 | 0.8076 | 0.0365 |
| homomorphic (0.35, 2.2, 15) (halo case) | 7.4317 | 5.1752 | 14.4282 | 3.3633 | 0.5601 | 0.217 |

**Table — 3.2 How much of the shadow local std is structure vs amplified sensor noise (local std before/after a sigma=1.5 blur)**

| method | shadow B raw | shadow B after blur | shadow A raw | shadow A after blur |
|---|---|---|---|---|
| HE | 4.0722 | 1.3808 | 6.7652 | 4.6978 |
| homomorphic best | 4.3942 | 1.2862 | 4.6099 | 2.7734 |


**Which recovers shadow detail without blowing out the bright region, and why.**
* *Shadows.* Global HE raises the raw shadow local std more in shadow A (6.77 vs 4.61), and the two are similar in the deep shadow B (4.07 vs 4.39). After a light σ = 1.5 blur, which removes pixel-level noise, the shadow-B numbers become 1.38 vs 1.29: for *both* methods roughly two thirds of the deep-shadow "contrast" is **amplified sensor/JPEG noise**, so neither recovers much real structure there. In shadow A, after the blur, HE keeps 4.70 vs 2.77. HE also posterises the dark tones into visible contour bands (lower-left of the HE panel).
* *Bright region.* HE **blows out** the bright region: 58 % of the bright ROI is saturated and its local std collapses to 0.73 — the inner rings of the tunnel vanish. The homomorphic result keeps them (local std 10.6, 8 % saturated, less than the 31 % of the plain stretched input).
* *Verdict.* Homomorphic filtering is the better method for this image: it recovers shadow detail comparable to HE without destroying the bright region.

**Why.** HE is a single *global, point-wise* monotone mapping driven only by the histogram. 75 % of the pixels are below grey level 32, so the CDF hands almost the whole output range to the dark grey levels and squeezes every bright level into the top few codes. It cannot treat a dark pixel in the shadow differently from an equally dark pixel inside a bright ring, and it has no notion of "illumination". Homomorphic filtering acts on the *spatial-frequency* content of $\ln I$: it compresses only the slowly varying component (illumination) and boosts local variations (reflectance) everywhere. Local contrast is therefore preserved in the bright region and the shadows at the same time, at the cost of a possible halo if $D_0$ and $\gamma_H/\gamma_L$ are chosen aggressively (the halo case in the last panel recovers the most shadow contrast, 7.43, but dishes the opening).


---

# Problem 4 — Edge-preserving smoothing: bilateral vs Kuwahara

Code: [`code/p4.py`](../code/p4.py) (uses `code/common.py`). One run reproduces every number, table and figure below in ≈ 3.5 min on the reference machine. Outputs are in `outputs/P4/` (figures, `tables.md`, `results.json`).

**Section numbering.** Problem 4's text says "noisy input for Sections 2.1 and 2.2" and "Section 2.3". These are read as typos for **4.1/4.2** and **4.3**, the only sub-sections that use these inputs. The bilateral/Kuwahara comparisons (4.1, 4.2) use the noisy ground-truth image; the breakdown sweep (4.3) uses our own synthetic step edges.

**From scratch.** The bilateral filter, Kuwahara (direct sums *and* integral images), soft-Kuwahara, PSNR, SSIM, the masks and every metric are written in NumPy. No `scipy.ndimage`/`scipy.signal`/`cv2`/`skimage` call computes any result. `skimage.metrics.structural_similarity` is called once, only to verify our SSIM: ours 0.1750, skimage 0.1750 on the noisy input, $|\Delta|=1.9\times10^{-15}$. The direct-sum and integral-image Kuwahara agree on 100 % of pixels ($|\Delta|<10^{-9}$).

### Input data and noise

* **Ground truth** $f$ (`data/p4_ground_truth.png`, 512×512):
  * background 60;
  * bright rectangle 200 (rows 80–219, cols 80–419);
  * dark disc 20 (centre ≈ (350, 360), radius ≈ 110);
  * horizontal ramp rectangle 66 → 103, ≈ 0.155 levels/px (rows 300–419, cols 40–279), overlapping the disc's left side.

  Step heights $|\Delta I|$: 140 (rectangle), 40 (disc–background), ≈ 83 (ramp–disc), 6–43 (ramp–background).
* **Noise.** $g=f+n$, $n\sim\mathcal N(0,\sigma^2)$ i.i.d. with **$\sigma=20$ grey levels**, `np.random.default_rng(2026)` (**seed 2026**). The noisy image is filtered **unclipped** (float); outputs are clipped to [0, 255] only for PSNR/SSIM (`data_range = 255`). Noisy input: PSNR 22.27 dB, SSIM 0.1750.
* **Masks** (from the clean image):
  * *Flat mask* (184 944 px): the whole 25×25 neighbourhood is constant. This excludes the ramp; all filters used have radius ≤ 12, so a flat pixel only sees flat data.
  * *Edge band* (18 680 px): within 3 px (Chebyshev) of a true edge (a 4-neighbour jump > 2.5 levels). Sub-bands are also reported for the rectangle ($|\Delta I|=140$) and the disc–background boundary ($|\Delta I|=40$).

---

## 4.1 Implementation and matched-strength comparison

**Bilateral filter** (`C.bilateral`):

$$
\hat f(p)=\frac{\sum_{q\in\mathcal W_r(p)} w_s(p-q)\,w_r(g_p-g_q)\,g_q}{\sum_{q\in\mathcal W_r(p)} w_s(p-q)\,w_r(g_p-g_q)},\qquad
w_s(\mathbf d)=e^{-\|\mathbf d\|^2/2\sigma_s^2},\quad w_r(\Delta)=e^{-\Delta^2/2\sigma_r^2}.
$$

The window radius is $r=\lceil 3\sigma_s\rceil$, with symmetric border padding. The denominator normalises the joint weights, so they sum to 1 at every pixel.

**Classical Kuwahara** (`C.kuwahara`), $N=2a+1$:
1. Use the four overlapping $(a+1)\times(a+1)$ sub-windows NW/NE/SW/SE, each having $p$ as a corner.
2. Compute their means $m_k$ and variances $v_k=\overline{g^2}_k-m_k^2$ from two integral images, at O(1) cost per pixel.
3. Output $\hat f(p)=m_{k^*}$ with $k^*=\arg\min_k v_k$.

### 4.1a Definition of "matched effective smoothing strength"

The bilateral has two parameters $(\sigma_s,\sigma_r)$; Kuwahara has one ($N$). Two conditions are therefore imposed.

**(M1) Equal spatial footprint.** Footprint is measured as the RMS distance of the contributing pixels from $p$ in a flat region,

$$
r_{\rm rms}^2 = \frac{\sum_q \bar w(q)\,\|q-p\|^2}{\sum_q \bar w(q)} .
$$

* *Kuwahara.* Its output is a uniform average over one $(a+1)^2$ sub-window with offsets $d_x,d_y\in\{0..a\}$, so $r_{\rm rms}^2 = 2\cdot\frac{1}{a+1}\sum_{d=0}^{a}d^2=\frac{a(2a+1)}{3}$.
* *Bilateral.* In a flat region $E[w_r]$ is the same for every $q\neq p$, so the spatial profile is $w_s$ and $r_{\rm rms}^2=2\sigma_s^2$.

Equating the two:

$$
\boxed{\sigma_s=\sqrt{a(2a+1)/6}}\qquad (N=5,7,11 \Rightarrow \sigma_s = 1.291,\ 1.871,\ 3.028;\ r=4,6,10).
$$

**(M2) Equal noise-variance reduction in flat regions.**

$$
\mathrm{VRF}(F)=\frac{\sum_{p\in\text{flat}}(F[g](p)-f(p))^2}{\sum_{p\in\text{flat}}(g(p)-f(p))^2},\qquad
\boxed{\mathrm{VRF}(\text{Bilateral}_{\sigma_s,\sigma_r})=\mathrm{VRF}(\text{Kuwahara}_N)}
$$

The VRF is normalised by the realised noise power on the same pixels. $\mathrm{VRF}_B$ falls monotonically as $\sigma_r$ grows: $\sigma_r\to0$ gives the identity (VRF = 1), and $\sigma_r\to\infty$ gives a Gaussian. (M2) is solved by bisection on $\log\sigma_r\in[1,3000]$ (18 steps).

**Justification.**
* (M2) removes the trivial way to "win" at edges. A filter that smooths less (e.g. the identity) always preserves edges better. At equal VRF both filters leave exactly the same residual noise power in flat areas, so any PSNR/SSIM difference comes from edges and the ramp — the question 4.1 asks.
* (M1) fixes the second degree of freedom physically: both filters draw information from the same distance, so they would erase structures of the same scale.
* Rejected alternatives:
  * Matching the window radius ($3\sigma_s=a$) gives the Gaussian a much smaller footprint ($\sigma_s=1$ vs 1.87 at $N=7$).
  * Matching VRF alone leaves a one-parameter family $(\sigma_s,\sigma_r)$ undetermined.

**Theoretical Kuwahara VRF.**
* If the selected sub-window were chosen independently of the data, its mean would have variance $\sigma^2/(a+1)^2$, i.e. $\mathrm{VRF}_K=1/(a+1)^2$.
* For Gaussian noise the sample mean of a window is independent of its *own* sample variance, so selecting on variance alone would not change this.
* Caveat: the four sub-windows **overlap**. All of them contain $p$, and pairs share half of $p$'s row or column. The minimum-variance window tends to be the one whose mean is closest to the shared pixels, so the selected mean is positively correlated with the pixel's own noise.
* We measured $E[(\hat f-f)\,n_p]/E[n_p^2]$ = 0.170, 0.0898, 0.0354, against the fixed-window value $1/(a+1)^2$ = 0.111, 0.0625, 0.0278 ($N=5,7,11$).
* As a result, the measured VRF exceeds $1/(a+1)^2$ by 14 %, 10 % and 5 %. The excess shrinks as the shared fraction $(2a+1)/(a+1)^2$ shrinks.

### 4.1b Results (PSNR / SSIM vs the clean ground truth)

**Table 4.1** Matched-strength comparison, $\sigma=20$ (B = bilateral, K = classical Kuwahara). Noisy input: PSNR 22.27 dB, SSIM 0.1750, edge-band PSNR 22.35 dB.

| $N$ | $\sigma_s$ (r) | matched $\sigma_r$ | VRF$_K$ theory | VRF$_K$ meas. | VRF$_B$ meas. | PSNR B | PSNR K | SSIM B | SSIM K | edge-band PSNR B | edge-band PSNR K | rect edge ($\Delta I$=140) B / K | disc edge ($\Delta I$=40) B / K | Gaussian ($\sigma_r=\infty$) PSNR / edge PSNR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1.291 (4) | 39.06 | 0.1111 | 0.1267 | 0.1267 | 31.00 | **31.02** | 0.6280 | **0.6423** | 29.82 | **30.19** | 30.15 / **31.42** | **29.27** / 28.58 | 32.00 / 23.07 |
| **7** | 1.871 (6) | 42.97 | 0.0625 | 0.0686 | 0.0686 | 33.47 | **33.53** | 0.7611 | **0.7753** | 30.80 | **31.34** | 31.72 / **34.02** | **29.74** / 28.82 | 31.82 / 21.35 |
| 11 | 3.028 (10) | 51.88 | 0.0278 | 0.0292 | 0.0292 | 36.20 | **36.64** | 0.8787 | **0.8910** | 29.95 | **31.53** | 31.15 / **37.50** | **28.79** / 27.71 | 30.39 / 19.24 |

![overview](../outputs/P4/fig41_overview.png)
*Figure 4.1: clean, noisy, matched bilateral ($\sigma_s=1.87$, $\sigma_r=43.0$) and Kuwahara $N=7$, with crop locations A–D.*

![crops](../outputs/P4/fig41_crops.png)
*Figure 4.2: 64×64 crops at $N=7$ (nearest-neighbour zoom): clean / noisy / bilateral / Kuwahara, plus absolute-error maps on a shared 0–40 scale (crop D uses display window 30–110).*

![profiles](../outputs/P4/fig41_profiles.png)
*Figure 4.3: left, profile across the rectangle's left edge (mean of 100 rows); right, one raw row through the ramp into the disc.*

**Discussion.**
* **Matching works by construction.** VRF$_B$ equals VRF$_K$ to four decimals, so the flat-region error is identical.
* **Kuwahara wins overall.** At all three sizes it has slightly higher PSNR (+0.02 / +0.06 / +0.44 dB), clearly higher SSIM and higher edge-band PSNR (+0.37 / +0.54 / +1.58 dB). The gap widens with $N$: more smoothing requires a larger matched $\sigma_r$ (39 → 52), which weakens the bilateral's cross-edge suppression.
* The two filters fail differently at edges:
  * **High-contrast edges** (rectangle, $\Delta I=140\approx3.3\sigma_r$; crop A, Fig. 4.3 left).
    * Both keep the step, but Kuwahara is better (34.02 vs 31.72 dB at $N=7$). Its output at $p$ averages pixels from one side only, so nothing leaks across.
    * The bilateral still gives cross-edge neighbours a small expected weight ratio, $\rho\approx e^{-140^2/2(43^2+2\cdot20^2)}\approx0.03$, which shows as a faint halo in the error map.
    * Both are far better than the linear Gaussian of the same footprint (edge-band PSNR only 21.35 dB).
  * **Low-contrast edges** (disc, $\Delta I=40\approx\sigma_r$; crops B, C). The ranking reverses: bilateral 29.74 vs Kuwahara 28.82 dB.
    * With $\Delta I$ comparable to $\sigma_r$, $\rho\approx0.74$, so the bilateral **blurs** the disc boundary into a uniform band of moderate error (continuous ridge in the error map; crop B RMSE 5.7, max 30).
    * Kuwahara keeps a hard boundary but places it **wrongly** at isolated pixels: a few boundary pixels pick the "wrong-side" sub-window, and their error equals the full step height (crop B RMSE 6.2, max 44). This shows as the speckled ridge in Fig. 4.2 B/C and the jagged staircase along the arc.
    * Squared error penalises these rare large errors more than the bilateral's moderate band.
  * **Junction C** (ramp/disc, $\Delta I\approx83$). The bilateral blurs the ramp's top and right edges (max error 59). Kuwahara keeps them sharp but makes the disc arc jagged (max 47). Both have RMSE 6.4.
  * **Very low-contrast edge** (crop D, ramp start 66 vs 60, $\Delta I=6\ll\sigma$). Neither filter can see it. The bilateral acts almost like a Gaussian there and leaves a smooth mottle. Kuwahara leaves a blocky "painterly" mottle (squares of size ≈ $a+1$) — the artefact studied in 4.2.
* **Gaussian reference.** At $N=5,7$ the Gaussian's *global* PSNR beats both edge-preserving filters (32.00, 31.82 dB). It has the same footprint but far more denoising (VRF ≈ $1/(4\pi\sigma_s^2)$). Edges are only ~7 % of the image, so the 7–10 dB it loses there is outweighed. This is why edge-band PSNR is reported separately.
* **Ramp.** Over one sub-window the ramp changes by only $\approx0.155\,a$ levels, so Kuwahara's ramp "terracing" (≤ 0.5-level jumps at $N=7$) is far below the residual noise at $\sigma=20$. We did *not* observe visible false contours on the ramp at $N=7$ (Fig. 4.3 right).

---

## 4.2 Mitigating Kuwahara blockiness and complexity analysis

### 4.2a Mechanism: why the hard arg-min produces blockiness, not blur or ringing

Classical Kuwahara is a *selection* among four box filters:

$$
\hat f(p)=\sum_{k=1}^4 \mathbb 1[k=k^*(p)]\;m_k(p).
$$

1. **Within a selection region the output is smooth.** If neighbours $p$ and $p+e_x$ choose the same quadrant $k$, their windows differ by one column in and one column out. Hence $\operatorname{Var}[m_k(p+e_x)-m_k(p)]=2\sigma^2/(a+1)^3$ (with $n=(a+1)^2$): the output varies slowly, like a box filter.
2. **At a selection switch the output jumps.** If $p$ chooses NW and $p+e_x$ chooses NE, the two windows overlap in only one column ($a+1$ of $n$ pixels):

$$
\operatorname{Var}[m_{\rm NE}-m_{\rm NW}]=\frac{2\sigma^2 a}{(a+1)^3}
\quad\Rightarrow\quad
\frac{\text{jump at a switch}}{\text{step within a region}}\approx\sqrt{a}
$$

   This predicts 2.24 for $N=11$ and 2.65 for $N=15$; diagonal switches, which share only $p$, jump even more. **Measured** in the flat region, the mean $|\Delta|$ across switch pairs divided by the mean $|\Delta|$ elsewhere (switch-jump ratio $J$) is **2.53** ($N=11$) and **2.88** ($N=15$).
3. **The switch locations form blocks.** $\arg\min$ is a *discontinuous* function of the four variances. In flat regions the variances differ only by sampling noise, so tiny perturbations flip the choice.
   * The labels form random connected patches whose size scales with the window, because the variance fields are box-smoothed over $(a+1)^2$ pixels.
   * The windows are axis-aligned squares, so the patches and their borders follow horizontal and vertical lines.
   * The output is therefore a mosaic of smooth tiles separated by step discontinuities: blockiness (Fig. 4.4). At curved edges the same discrete switching shows as axis-aligned staircases (disc in Fig. 4.5).
4. **Not blur.** Each output is the mean of a sub-window that, near an edge, lies entirely on one side. Kuwahara never averages across the boundary — it *moves* it to the nearest switch location instead of smearing it.
5. **Not ringing.** The output is a convex combination with non-negative weights, so it can never over- or undershoot the local data range. Ringing (Gibbs) needs negative filter lobes or a band-limiting operation, and neither is present.

Larger $N$ means larger tiles ($\propto a$) and a jump-to-texture ratio growing like $\sqrt a$. This is why the blocks become objectionable at $N\ge 11$.

![mechanism](../outputs/P4/fig42_mechanism.png)
*Figure 4.4: flat background (true 60), $N=15$. Left: arg-min label map. Middle: classical vs soft output (display 35–85). Right: one row — the classical output (orange) jumps exactly at the dotted selection switches; the soft output (blue) is continuous.*

### 4.2b Modification: soft-Kuwahara (softmax variance weighting)

The hard arg-min is replaced by a softmax over negative variances (`C.soft_kuwahara`):

$$
\hat f(p)=\sum_{k=1}^4 w_k\,m_k,\qquad w_k=\frac{e^{-(v_k-v_{\min})/\tau}}{\sum_j e^{-(v_j-v_{\min})/\tau}},\qquad \tau=\kappa\,\sigma^2 .
$$

* **Why it removes blocks.** The output is now a *continuous* ($C^\infty$) function of the data, so it cannot jump at a switch. In flat regions the $v_k$ differ only by sampling noise, ≈ $\sigma^2\sqrt{2/n}$ (≈ 94 for $N=11$), which is below $\tau$, so the four windows are blended.
* **Why edges survive.** A window straddling a step with fraction $\phi$ on the far side carries extra variance $\phi(1-\phi)\Delta I^2$. For the rectangle this is up to 4900, giving a weight of $e^{-4900/200}\approx 10^{-11}$, so that window is excluded.
* **Limits.** $\tau\to0$ recovers classical Kuwahara; $\tau\to\infty$ gives the plain average of the four windows (a box filter).
* **Choice of κ.** We swept $\kappa\in\{0.02,0.05,0.1,0.2,0.5,1,2,5\}$ (Fig. 4.6; full table in `tables.md`). The pre-declared rule was: the **largest κ whose edge-band PSNR is not below classical at both $N=11$ and $N=15$**, so that de-blocking is not paid for with edge blur. This gives **κ = 0.5 (τ = 200)**. κ = 1 fails at $N=15$ (30.86 < 31.18 dB).

**Blockiness metrics.** All are computed on neighbour pairs inside the flat mask, so they measure artefacts only.
* $\mathrm{TV}_{\rm flat}$: mean |forward difference|, horizontal and vertical pooled.
* $\mathrm{nTV}=\mathrm{TV}_{\rm flat}/\mathrm{RMS}_{\rm flat}(\hat f-f)$: a scale-free roughness that separates "the residual is organised in jumps" from "there is simply less residual".
* **FED** (false-edge density): the fraction of pairs with $|\Delta|>T_N$, where $T_N = 3\sigma\sqrt2/(a+1)^{3/2}$ is 3× the std of a one-pixel step of a single sub-window mean. Any jump above $T_N$ is therefore produced by selection, not by averaging ($T_{11}=5.77$, $T_{15}=3.75$ levels).
* **$J$**: the switch-jump ratio of 4.2a ($J=1$ means no discontinuity at selection switches).

**Table 4.2** Before / after at identical window sizes (κ = 0.5, τ = 200).

| $N$ | filter | TV$_{\rm flat}$ | nTV | FED (%) | $J$ | PSNR | SSIM | edge-band PSNR | rect edge PSNR ($\Delta I$=140) | disc edge PSNR ($\Delta I$=40) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | classical | 2.229 | 0.653 | 7.35 | 2.53 | 36.64 | 0.8910 | 31.53 | 37.50 | 27.71 |
| 11 | soft | 0.929 | 0.447 | 0.01 | 1.07 | 40.11 | 0.9693 | 33.04 | 39.42 | 29.29 |
| 11 | **change** | **−58.3 %** | **−31.6 %** | **−99.9 %** | 2.53 → 1.07 | +3.47 dB | +0.0783 | +1.51 dB | +1.92 dB | +1.57 dB |
| 15 | classical | 1.497 | 0.589 | 8.37 | 2.88 | 38.30 | 0.9355 | 31.18 | 39.91 | 26.97 |
| 15 | soft | 0.576 | 0.389 | 0.00 | 1.04 | 41.16 | 0.9815 | 32.15 | 41.28 | 28.14 |
| 15 | **change** | **−61.5 %** | **−34.0 %** | **−100 %** | 2.88 → 1.04 | +2.87 dB | +0.0460 | +0.97 dB | +1.37 dB | +1.17 dB |

![before/after](../outputs/P4/fig42_before_after.png)
*Figure 4.5: before (classical) / after (soft, κ = 0.5) at $N=11$ and $N=15$, nearest-neighbour zoom. Row 2 is pure background (display 35–85).*

![kappa sweep](../outputs/P4/fig42_kappa_sweep.png)
*Figure 4.6: κ sweep. TV and FED relative to classical; change in PSNR / edge-band PSNR; $J$. Dotted: chosen κ.*

**Discussion.**
* **Blocks removed.** False edges in flat regions drop from 7–8 % of pairs to essentially zero, $J$ falls to ≈ 1.05, and the visible tiles and staircased disc boundary disappear (Fig. 4.5).
* **Fidelity improves.** Global PSNR rises by 2.9–3.5 dB, SSIM rises, and the edge band also improves (+1.0 to +1.5 dB).
* **Fairness check.** Soft-Kuwahara also denoises more (VRF 0.0108 vs 0.0292 at $N=11$), so part of the TV drop is simply less residual noise. Two results show the de-blocking is real and not just stronger smoothing:
  * nTV, which normalises out the residual amplitude, still drops by ≈ 32–34 %.
  * At roughly equal flat-region VRF, soft $N=11$ with κ = 0.2 (VRF 0.0139) is far less blocky than classical $N=15$ (VRF 0.0162): FED 0.17 % vs 8.37 %, $J$ 1.16 vs 2.88, with a better edge band (33.33 vs 31.18 dB).
* **Limitation.** On the low-contrast disc edge ($\Delta I=40=2\sigma$) a straddling window's extra variance is only ≈ $\Delta I^2/4=400=2\tau$, so it keeps a weight of ≈ $e^{-2}$. The soft output therefore **visibly softens** that boundary over 2–3 px (Fig. 4.5, row 3). Its disc-edge PSNR is still higher than classical (+1.2 to +1.6 dB), because it removes classical's wrong-side pixels. Larger κ makes this worse (edge-band PSNR −5 to −7 dB at κ = 5). τ should scale with $\sigma^2$ and stay well below $\Delta I_{\min}^2/4$.

### 4.2c Per-pixel complexity

Notation: $n=(a+1)^2$ is the sub-window size; $K=(2r+1)^2$ is the bilateral window ($r=\lceil3\sigma_s\rceil$). Counts are per output pixel; additions include subtractions, multiplications include divisions.

| filter | additions | multiplications | exp | comparisons |
|---|---|---|---|---|
| Kuwahara, direct sums | $4(2n-1)$ | $4(n+3)$ | 0 | 3 |
| Kuwahara, integral images | 32 | 13 | 0 | 3 |
| Soft-Kuwahara (integral images) | 42 | 22 | **4** | 3 |
| Bilateral (direct) | $3K$ | $4K+1$ | $K$ | 0 |

Derivations:
* **Direct Kuwahara, per window:** $\sum g$ ($n-1$ adds); $\sum g^2$ ($n$ mults, $n-1$ adds); $m=\Sigma/n$, $\overline{g^2}=\Sigma_2/n$, $m^2$ (3 mults); $v=\overline{g^2}-m^2$ (1 add). Then a 3-comparison arg-min.
* **Integral-image Kuwahara:** $g^2$ (1 mult); two 2-D cumulative sums (2 adds each); per window, two box sums (3 adds each), 3 mults and 1 subtraction. The total is independent of $N$.
* **Soft-Kuwahara**, in addition: $v_{\min}$ (3 comparisons), $v_k-v_{\min}$ (4 adds), ×1/τ (4 mults), 4 exps, $\sum w_km_k$ (4 mults, 3 adds), $\sum w_k$ (3 adds), 1 division.
* **Bilateral, per neighbour:** difference $g_q-g_p$, square, scale by $1/2\sigma_r^2$, **exp**, $w_s\cdot w_r$ ($w_s$ precomputed), $w\cdot g_q$, two accumulations — i.e. 3 adds + 4 mults + 1 exp; plus one final division.

**Table 4.3** Counts for the parameters used here, and measured time (512×512, NumPy, best of 3–5 runs).

| filter | $N$ | additions | multiplications | exp | comparisons | flop-equiv. (exp ≈ 20) | time (ms) | ns / pixel |
|---|---|---|---|---|---|---|---|---|
| Kuwahara, direct sums | 7 | 124 | 76 | 0 | 3 | 203 | 146.8 | 560 |
| Kuwahara, direct sums | 11 | 284 | 156 | 0 | 3 | 443 | 245.2 | 935 |
| Kuwahara, integral images | 7 | 32 | 13 | 0 | 3 | 48 | 79.9 | 305 |
| Kuwahara, integral images | 11 | 32 | 13 | 0 | 3 | 48 | 75.5 | 288 |
| Soft-Kuwahara (κ = 0.5) | 11 | 42 | 22 | 4 | 3 | 147 | 100.4 | 383 |
| Bilateral ($\sigma_s$=1.87, $r$=6, $K$=169) | 7 | 507 | 677 | 169 | 0 | 4564 | 1441.6 | 5499 |
| Bilateral ($\sigma_s$=3.03, $r$=10, $K$=441) | 11 | 1323 | 1765 | 441 | 0 | 11908 | 3566.5 | 13605 |

(Timings vary by about ±15 % between runs on this laptop; the values above come from the run that produced `tables.md`.)

**The bilateral filter is by far the most expensive per pixel.**
* At matched strength it costs $O(\sigma_s^2)$ operations, including **one exponential per neighbour** (169 or 441 per pixel). Kuwahara needs none and soft-Kuwahara needs 4.
* Measured, it is **18× slower** than integral-image Kuwahara at $N=7$ and **47× slower** at $N=11$. Its cost grows with the window, while integral-image Kuwahara stays flat (305 → 288 ns/px) and direct-sum Kuwahara grows with $n$ (560 → 935 ns/px).
* **Root cause:** the range kernel $w_r(g_p-g_q)$ depends on the *centre value* $g_p$. The kernel is different at every pixel, so the filter is neither shift-invariant nor separable, and it cannot use integral images, running sums or the FFT. Kuwahara's statistics (box sums of $g$ and $g^2$) are shift-invariant linear filters, which integral images reduce to O(1).
* Fast bilateral schemes exist (bilateral grid, intensity-quantised piecewise-linear, permutohedral lattice), but all of them approximate the range kernel. A lookup table for $e^{-x}$ would remove the exps, but the input here is unclipped float noise, so the table would need quantisation.
* Soft-Kuwahara adds ≈ 3× the flop-equivalent of classical integral Kuwahara (4 exps), yet in NumPy it is only 1.3× slower: both are dominated by memory passes.

---

## 4.3 Quantitative breakdown analysis of bilateral filtering

### 4.3a Synthetic step-edge generator and protocol

```python
def make_step(H=128, W=128, I1=100.0, dI=50.0, sigma=0.0, seed=None):
    f = np.full((H, W), float(I1)); f[:, W // 2:] += dI          # I1 | I2 = I1 + dI, boundary between cols 63|64
    return f, f + np.random.default_rng(seed).normal(0.0, sigma, (H, W))   # (clean, noisy), not clipped
```

**Sweep.**
* $\Delta I=50$, $I_1=100$, bilateral $\sigma_s=2$ ($r=6$).
* $\mathrm{NCR}=\sigma_{\rm noise}/|\Delta I|$ on **40 log-spaced values from 0.02 to 2** ($\sigma_{\rm noise}=1\ldots100$).
* **8 seeds per NCR**, with a **fresh noisy image for every (NCR, seed)** (seed $=10000+100i+s$). No single noisy image is reused.
* Images are not clipped, so large-σ noise is not distorted.

**Two range-kernel protocols.**
* **P1 (primary):** $\sigma_r = 2\,\sigma_{\rm noise}$, the usual denoising rule of thumb (σr tuned to the noise).
* **P2 (secondary):** $\sigma_r = 25 = 0.5\,\Delta I$, fixed, as if the user had tuned it for the edge.

**Edge-preservation metric.** The row-averaged boundary contrast ($c=W/2$) is

$$
C(\hat f)=\frac1H\sum_{y}\Big[\tfrac12(\hat f_{y,c}+\hat f_{y,c+1})-\tfrac12(\hat f_{y,c-2}+\hat f_{y,c-1})\Big].
$$

Averaging over 128 rows cancels the zero-mean noise, so $C$ measures the *systematic* edge contrast that survives filtering.
* Raw retention is $100\,C/\Delta I$. A perfect step gives $C=\Delta I$; a linear Gaussian with the same $\sigma_s$ and radius gives $C_G=18.79$, i.e. 37.6 %.
* **Normalised retention** puts 100 % at a perfect step and 0 % at linear smoothing across the boundary:

$$
R(\mathrm{NCR})=100\,\frac{C-C_G}{\Delta I-C_G}\ .
$$

* **$\mathrm{NCR}^*$** is defined as the NCR where $R$ crosses **50 %**, midway between the edge-preserving regime and the linear-smoothing regime. It is found by linear interpolation in $\log$ NCR.
* Raw 50 % is not used because it lies only 12 points above the Gaussian floor, and the P1 curve plateaus at ≈ 50–55 % raw. Its raw-50 % crossing (NCR ≈ 1.53) is therefore set by noise, not by the transition.
* **Secondary metric:** edge-band PSNR on the 6 columns at the step. $C$ alone cannot tell whether the filter denoised at all (the unfiltered input has $C\approx\Delta I$).

### 4.3b Results

![NCR curve](../outputs/P4/fig43_ncr_curve.png)
*Figure 4.7: (a) normalised edge retention vs NCR, measured (mean of 8 seeds, ±2 s.e. band) and mean-field theory (dashed), with $\mathrm{NCR}^*$ marked; (b) raw retention with the linear-Gaussian level; (c) edge-band PSNR; (d) predicted range-kernel discrimination $\rho$ (dotted: $\rho=1/2$).*

![examples](../outputs/P4/fig43_examples.png)
*Figure 4.8: P1 examples below, at and above $\mathrm{NCR}^*$, with the row-averaged profile against the clean step and the linear Gaussian.*

**Table 4.4** Selected NCRs (P1: $\sigma_r=2\sigma$; P2: $\sigma_r=25$).

| NCR | $\sigma$ | P1 raw % | P1 $R$ % | P1 $\rho$ | P2 raw % | P2 $R$ % | P2 $\rho$ | edge PSNR input | edge PSNR P1 | edge PSNR P2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.020 | 1.0 | 100.1 | 100.1 | 0.000 | 88.0 | 80.7 | 0.136 | 48.07 | 58.64 | 39.58 |
| 0.118 | 5.9 | 99.6 | 99.3 | 0.002 | 86.3 | 78.0 | 0.165 | 32.70 | 42.99 | 37.00 |
| 0.168 | 8.4 | 96.2 | 94.0 | 0.051 | 85.4 | 76.7 | 0.195 | 29.60 | 37.27 | 34.95 |
| 0.239 | 11.9 | 85.0 | 75.9 | 0.232 | 83.5 | 73.5 | 0.253 | 26.48 | 31.93 | 31.85 |
| 0.340 | 17.0 | 70.3 | 52.5 | 0.487 | 80.2 | 68.4 | 0.354 | 23.45 | 28.46 | 27.97 |
| 0.485 | 24.2 | 63.2 | 41.1 | 0.702 | 84.0 | 74.4 | 0.499 | 20.59 | 26.74 | 24.12 |
| 0.691 | 34.6 | 56.5 | 30.3 | 0.840 | 86.4 | 78.2 | 0.660 | 17.27 | 24.72 | 19.43 |
| 0.985 | 49.2 | 51.9 | 22.9 | 0.918 | 88.5 | 81.6 | 0.796 | 14.30 | 23.11 | 15.54 |
| 2.000 | 100.0 | 49.8 | 19.6 | 0.979 | 92.6 | 88.2 | 0.941 | 8.18 | 18.71 | 8.47 |

**Table 4.5** Critical noise-to-contrast ratio.

| protocol | **measured $\mathrm{NCR}^*$** ($R$=50 %, pooled curve) | per-seed $\mathrm{NCR}^*$ (mean ± sd) | predicted, $\rho=\tfrac12$ (closed form) | predicted, mean-field $R$=50 % |
|---|---|---|---|---|
| **P1** ($\sigma_r=2\sigma$) | **0.380** ($\sigma\approx19$) | 0.367 ± 0.029 (8/8 seeds cross) | **0.347** | 0.303 |
| P2 ($\sigma_r=25$) | no crossing (min $R$ = 68.4 % at NCR 0.34) | only 3/8 seeds cross, spuriously, at NCR ≈ 1.7 | 0.485 | 0.393 |

**Primary protocol (P1).** The behaviour has three regimes:
1. **Perfect preservation** ($R\ge99\%$) up to NCR ≈ 0.12.
2. **A sharp transition**: $R$ = 94 % at 0.17, 76 % at 0.24, 52.5 % at 0.34, crossing 50 % at **$\mathrm{NCR}^*=0.380$** (per seed 0.367 ± 0.029). For $\Delta I=50$ this is $\sigma_{\rm noise}\approx 19$.
3. **Smoothing across the boundary**: $R$ = 23–30 % for NCR 0.7–1, approaching the linear-Gaussian behaviour.

Even far past breakdown the bilateral still denoises: its edge-band PSNR stays 7–10 dB above the input for NCR ≥ 0.7. What it loses is the edge, which is smoothed almost like a Gaussian blur (Fig. 4.8, right).

**Secondary protocol (P2) — an unexpected result.**
* With fixed $\sigma_r=25$, $R$ starts at only 81 %, because $e^{-\Delta I^2/2\sigma_r^2}=e^{-2}$ already leaks weight across the edge.
* $R$ dips to 68 % at NCR ≈ 0.34 and then **rises again towards 90 %**, never crossing 50 %.
* This is *not* better edge preservation. Once $\sigma\gg\sigma_r$, almost every neighbour gets negligible range weight, because same-side differences already have std $\sqrt2\sigma\gg\sigma_r$. The filter returns ≈ the noisy centre pixel, i.e. it stops smoothing altogether. Panel (c) confirms this: the P2 edge-band PSNR collapses onto the noisy input's (8.47 vs 8.18 dB at NCR = 2).
* The failure mode with fixed $\sigma_r$ is therefore "no denoising" rather than "edge blurred". In both protocols the filter can no longer *both* denoise *and* keep the edge once NCR ≳ 0.35–0.5.

### 4.3c Mathematical explanation of the breakdown

The observed range difference between the centre $p$ and a neighbour $q$ is $g_q-g_p = (f_q-f_p)+\varepsilon$, with $\varepsilon=n_q-n_p\sim\mathcal N(0,2\sigma^2)$. Averaging the range kernel over the noise uses the Gaussian identity $E\big[e^{-X^2/2s^2}\big]=\frac{s}{\sqrt{s^2+\tau^2}}e^{-\mu^2/2(s^2+\tau^2)}$ for $X\sim\mathcal N(\mu,\tau^2)$:

$$
\underbrace{E[w_r]_{\text{same side}}}_{f_q=f_p}=\frac{\sigma_r}{\sqrt{\sigma_r^2+2\sigma^2}},\qquad
\underbrace{E[w_r]_{\text{across}}}_{|f_q-f_p|=\Delta I}=\frac{\sigma_r}{\sqrt{\sigma_r^2+2\sigma^2}}\;\exp\!\Big(-\frac{\Delta I^2}{2(\sigma_r^2+2\sigma^2)}\Big).
$$

The range kernel's discrimination between the two sides is therefore

$$
\rho=\frac{E[w_r]_{\rm across}}{E[w_r]_{\rm same}}=\exp\!\Big(-\frac{\Delta I^2}{2(\sigma_r^2+2\sigma^2)}\Big)
\;\overset{\sigma_r=k\sigma}{=}\;\exp\!\Big(-\frac{1}{2(k^2+2)\,\mathrm{NCR}^2}\Big).
$$

* **Noise widens the kernel.** The noise adds $2\sigma^2$ to the kernel's effective width, because the kernel is applied to a *difference of two noisy pixels*. It can separate $\Delta I$ from noise only when $\Delta I^2\gg 2(\sigma_r^2+2\sigma^2)$.
* **Collapse near NCR = 1.** As $\sigma\to\Delta I$ (NCR → 1), $\rho\to e^{-1/12}=0.92$ for $k=2$. Cross-edge neighbours then receive 92 % of the weight of same-side neighbours, and the bilateral collapses into the spatial Gaussian $w_s$, averaging across the edge.
* **NCR is the right control variable.** Under P1, $\rho$ depends **only on NCR**.
* **Predicted threshold.** Setting $\rho=\tfrac12$ (cross-edge pixels count half) gives

$$
\mathrm{NCR}^*_{\rho=1/2}=\frac{1}{\sqrt{2(k^2+2)\ln 2}}=\frac{1}{\sqrt{12\ln2}}=0.347\quad(k=2),
$$

  within 9 % of the measured 0.380. For P2, $\rho=\tfrac12$ gives $\mathrm{NCR}=\sqrt{(1/\ln2-2(\sigma_r/\Delta I)^2)/4}=0.485$.
* **Mean-field model.** Substituting the expected weights (same side $c=\sigma_r/\sqrt{\sigma_r^2+2\sigma^2}$, across $c\rho$, centre 1) into the bilateral sum gives the dashed curves of Fig. 4.7a.
  * It captures the shape and location of the transition (predicted 0.303).
  * It *under-predicts* retention past the transition: slightly for P1, strongly for P2 at high NCR. The reason is that it ignores the weight–value correlation. The range kernel selects neighbours whose *noisy* value is close to the noisy centre $g_p$, so $E[\hat f]$ is pulled towards $g_p$, i.e. towards the centre's own side. This is the same selection effect that raised Kuwahara's VRF in 4.1a.
  * When $\sigma\gg\sigma_r$ (P2) this effect dominates: the output ≈ $g_p$, retention returns towards 100 %, and the filter stops denoising.

**Why no choice of $\sigma_r$ escapes the breakdown.**
* Denoising needs the same-side weight $\sigma_r/\sqrt{\sigma_r^2+2\sigma^2}$ to be sizeable, i.e. $\sigma_r\gtrsim\sqrt2\,\sigma$.
* Edge preservation needs $\rho\ll1$, i.e. $\Delta I^2\gg 2(\sigma_r^2+2\sigma^2)\gtrsim 8\sigma^2$.
* Both hold only if $\Delta I\gg 2\sqrt2\,\sigma$, i.e. NCR ≪ 0.35.
* Beyond that point, the two intensity distributions $\mathcal N(I_1,\sigma^2)$ and $\mathcal N(I_2,\sigma^2)$ overlap so strongly that a single pixel's side cannot be inferred from its value. Even the Bayes classifier misassigns $\Phi(-\Delta I/2\sigma)$ of pixels (31 % at NCR = 1). No kernel of a single pixel difference can tell a true step from noise.
* The filter must then either average across the edge (P1) or stop averaging (P2) — which is the measured transition at $\mathrm{NCR}^*\approx0.35$–$0.38$.


---

# Problem 5 — Denoising and the Wiener filter

Code: [`code/p5.py`](../code/p5.py). Tables: `outputs/P5/tables.md`; all numbers: `outputs/P5/results.json`.

## 5.0 Data, preprocessing and evaluation protocol

**Reference image.** The instructor-provided `Q5,6/reference_image.jpg` (3072 × 2048 RGB; Olympus C70Z, saved by Photoshop CS4) is a Himalayan orchard/valley scene. It is converted to float in $[0,1]$ and reduced by a 2 × 2 block mean (`C.box_downsample(img, 2)`) to a **1024 × 1536 × 3** array; Problem 6 uses the identical preprocessing. Reasons:
* it still satisfies the ≥ 1024 × 1024 requirement;
* averaging 4 pixels reduces the JPEG/sensor noise already present in the "clean" reference by ~2×, making it a better ground truth;
* it keeps the FFT and bilateral sweeps tractable.

**Synthetic noise.**
* Zero-mean white Gaussian noise $n\sim\mathcal N(0,(\sigma/255)^2)$, i.i.d. over pixels and channels, for $\sigma\in\{5,10,20,40\}$ 8-bit levels.
* One fixed realisation per σ, generated with `numpy.random.default_rng(seed).standard_normal`, seeds **5005, 5010, 5020, 5040**. Every method sees the same realisation.
* The noisy image is **not clipped before filtering**: 2.4 / 4.6 / 8.9 / 16.9 % of its values fall outside $[0,1]$. Clipping would bias the noise in the bright sky and the dark foliage.
* Outputs, and the "noisy input" row of the tables, are clipped to $[0,1]$ only for display and metrics.

**Metrics.**
* **PSNR:** $10\log_{10}(1/\mathrm{MSE})$, data range 1, MSE over all pixels and all 3 channels.
* **SSIM:** our NumPy implementation (`C.ssim`, Wang et al. 2004), data range 1. Gaussian window σ = 1.5 truncated at 3.5σ (11 × 11 taps), $K_1=0.01$, $K_2=0.03$, population (biased) local covariances, symmetric boundary, 5-pixel border excluded from the mean; RGB SSIM is the mean over channels.
* **SSIM verified** once against `skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1, channel_axis=2)` on the σ = 20 noisy image: ours 0.3829858200643543, skimage 0.3829858200643497, $|\Delta|=4.6\times10^{-15}$.

**Oracle labels.** Any parameter chosen by comparison with the clean image is marked **\*** ("oracle-tuned"). The row "Wiener (oracle)" uses the clean image's spectrum; it is an upper-bound reference, not a usable method.

**Implementation.** Every implemented operation is NumPy array arithmetic plus `numpy.fft`. The only library calls are skimage (once, to verify SSIM) and `numpy.linalg.pinv` (plane fit in the noise estimator). `code/p5.py` takes 687 s on the AMD Ryzen 5 5600H with NumPy 2.3.3; the parameter sweeps use 6 worker processes.

---

## 5.1 The Wiener filter as an MMSE denoiser

### 5.1.1 Derivation

**Model.** $g(x)=f(x)+n(x)$, $x\in\mathbb Z^2$.
* $f$ and $n$ are zero-mean, jointly wide-sense stationary, with autocorrelations $R_{ff}(\tau)=E[f(x+\tau)f(x)]$, $R_{nn}(\tau)$ and PSDs $S_{ff}=\mathcal F\{R_{ff}\}$, $S_{nn}=\mathcal F\{R_{nn}\}$.
* They are uncorrelated: $E[f(x)n(y)]=0$ for all $x,y$.
* A non-zero image mean appears as an impulse in $S_{ff}$ at DC, where the gain is then ≈ 1.

**Estimator.** We look for the linear shift-invariant estimate $\hat f(x)=\sum_s h(s)\,g(x-s)$ that minimises $\varepsilon=E[(f(x)-\hat f(x))^2]$, which is independent of $x$ by stationarity.

**Orthogonality principle.** $\varepsilon$ is a convex quadratic in the coefficients $h(t)$. Setting each derivative to zero:

$$
\frac{\partial\varepsilon}{\partial h(t)}=-2\,E\Big[\big(f(x)-\textstyle\sum_s h(s)g(x-s)\big)\,g(x-t)\Big]=0\qquad\forall t .
$$

The optimal error $e=f-\hat f$ is therefore orthogonal to (uncorrelated with) every observation. Expanding gives the Wiener–Hopf equations

$$
R_{fg}(t)=\sum_s h(s)\,R_{gg}(t-s)\quad\forall t
\;\;\xrightarrow{\;\mathcal F\;}\;\;
S_{fg}(u,v)=H(u,v)\,S_{gg}(u,v).
$$

**Using uncorrelatedness.** $R_{fg}(t)=E[f(x+t)(f(x)+n(x))]=R_{ff}(t)$, and $R_{gg}=R_{ff}+R_{nn}$ because the cross terms vanish. Hence

$$
\boxed{\hat F(u,v)=W(u,v)\,G(u,v),\qquad W(u,v)=\frac{S_{ff}(u,v)}{S_{ff}(u,v)+S_{nn}(u,v)}}
$$

The problem is convex, so this stationary point is the global minimum over all linear shift-invariant estimators.

**Error spectrum.** For any gain $\tilde W$,

$$S_{ee}(\tilde W)=|1-\tilde W|^2S_{ff}+|\tilde W|^2S_{nn},$$

i.e. signal distortion plus residual noise. It is minimised pointwise by $W$, giving $S_{ee}=S_{ff}S_{nn}/(S_{ff}+S_{nn})$. This decomposition is used in §5.2(a).

**Per-frequency view.** DFT coefficients of a stationary field at different frequencies are asymptotically uncorrelated. Minimising $E|F-WG|^2=S_{ff}-2\,\mathrm{Re}(W^*S_{ff})+|W|^2(S_{ff}+S_{nn})$ over complex $W$ gives the same result: $W$ is real, lies in $[0,1]$ and has zero phase.

**Shrinkage form.** With $\mathrm{SNR}(u,v)=S_{ff}/S_{nn}$:
* $W=\mathrm{SNR}/(1+\mathrm{SNR})$;
* $W\to1$ where the signal dominates and $W\approx\mathrm{SNR}$ where the noise dominates;
* $W=\tfrac12$ exactly where $S_{ff}=S_{nn}$.

**Scope.** This is the MMSE estimator among *linear* estimators using *second-order statistics only*. Only if $f$ and $n$ were jointly Gaussian would it also be the unconditional MMSE estimator, because the conditional mean would then be linear. Natural images are not Gaussian, so a non-linear filter can do better.

### 5.1.2 Implementation and estimation method (non-oracle headline method)

The filter runs per RGB channel on the unclipped noisy image $g\in[0,1]$.

1. **Boundary handling.** The image is mirror-extended to $2M\times2N$ (`C.pad_spectrum(g, 'reflect')`), FFT'd and centred. This is the Problem 2 pipeline with symmetric instead of zero padding. The DFT assumes periodicity, and the mirrored image has no wrap-around jump, so there is no boundary leakage. After filtering: invert, take the real part, crop (`C.apply_centred`).
2. **Noise spectrum $S_{nn}$** from the known injected variance (white, $S_{nn}=\sigma^2$ per pixel). In unnormalised DFT units on the $P\times Q=2M\times2N$ grid, $E|N(u,v)|^2=PQ\sigma^2\,m(u,v)$, where $m$ accounts for the mirror extension:
   * $m=1$ in general;
   * $m=2$ on the zero-frequency lines $u=0$ and $v=0$;
   * $m=0$ on the Nyquist lines $u=M$, $v=N$. A mirrored sequence has no Nyquist component, because $f[2M-1-x]=f[x]$ makes $(-1)^x+(-1)^{2M-1-x}=0$.

   Monte-Carlo check (4000 realisations of 16 × 24 white noise): mean normalised power 0.998 where $m=1$, 1.991 where $m=2$, 4.07 where $m=4$, and ≤ $1.4\times10^{-32}$ where $m=0$.
3. **Signal spectrum $S_{ff}$.** The noise-subtracted periodogram is radially averaged in annuli of the isotropic normalised frequency $\rho=\sqrt{(u/P)^2+(v/Q)^2}$ (cycles/pixel), bin width $\Delta\rho=1/1024$:
   $$\hat S_{ff}(\rho_k)=\max\!\Big(\mathrm{smooth}\big\langle |G|^2-PQ\sigma^2 m\big\rangle_{\rho\in k},\;10^{-3}PQ\sigma^2\Big).$$
   * The radial profile is smoothed with a 9-bin moving average for $\rho\ge 16/1024$; the steep low-frequency part is left unsmoothed.
   * The floor $10^{-3}S_{nn}$ keeps $\hat S_{ff}>0$, so $W\gtrsim10^{-3}$.
   * The 2-D gain is $W(u,v)=\hat S_{ff}(\rho)/(\hat S_{ff}(\rho)+PQ\sigma^2m(u,v))$. On the Nyquist lines numerator and denominator can both be 0 while $G=0$; that division is guarded.
4. **Oracle Wiener:** the same filter with $\hat S_{ff}$ replaced by the radially averaged periodogram of the clean image.

**Assumptions.**
1. Signal and noise are WSS, so one global power spectrum describes the whole image.
2. The spectrum is isotropic, which justifies the radial averaging (checked in Fig. 5.3).
3. The noise is white with known variance.
4. Signal and noise are uncorrelated, and the noise is additive and signal-independent.
5. Channels are independent; inter-channel correlation of the signal is ignored.
6. Ensemble averages can be replaced by radial averages over one image (ergodicity).

The estimate works well. $\hat S_{ff}$ follows the clean spectrum over five decades and only becomes noisy and floored where $S_{ff}\ll S_{nn}$, where $W\approx0$ anyway (Fig. 5.3). The estimated and oracle gains overlap almost perfectly (Fig. 5.4).

**Comparators.**
* **Problem 2 low-pass filters**, on the same mirror-padded pipeline:
  * matched Gaussian $H=\exp(-\rho^2/2\rho_0'^2)$ with $\rho_0'=f_0/1.1774$, so that $H(f_0)=\tfrac12$ (`C.matched_gaussian_D0`, the matched pairing of Problem 2);
  * Butterworth $n=2$, $H=1/(1+(\rho/f_0)^4)$.

  Both are written in normalised frequency $\rho$ rather than index distance because the padded grid (2048 × 3072) is not square. On a square grid this is exactly `C.make_filter(kind, P, D0=f0·P)` (checked: max $|\Delta H| = 0$). The half-amplitude radius $f_0$ is **oracle-tuned** per σ by full-image PSNR over 32 log-spaced values in $[0.03, 0.6]$ c/px (×1.10 steps). Mirror padding is used instead of P2's zero padding: zero padding darkens the border and costs 0.14–0.33 dB at the same $f_0$ (Table 5.4), which would be unfair to the low-pass filters.
* **Problem 4 bilateral** (`C.bilateral`: joint Euclidean RGB range distance, window radius $\lceil3\sigma_s\rceil$, symmetric boundary):
  * **Oracle-tuned:** grid $\sigma_s\in\{0.5,0.75,1,1.5,2,3,4\}$ × $\sigma_r/\sigma\in\{1,1.5,2,3,4,5,6\}$ (49 settings), scored by PSNR on the central 512 × 512 crop (rows 256–767, cols 512–1023), then applied to the full image. Every optimum lies inside the grid.
  * **Non-oracle rule of thumb (RoT):** $\sigma_s=2$, $\sigma_r=2\sigma$.

### 5.1.3 Results

**Table 5.1 — PSNR (dB) / SSIM, 1024 × 1536 RGB reference** (* = oracle-tuned)

| method | PSNR σ=5 | SSIM σ=5 | PSNR σ=10 | SSIM σ=10 | PSNR σ=20 | SSIM σ=20 | PSNR σ=40 | SSIM σ=40 |
|---|---|---|---|---|---|---|---|---|
| Noisy input (clipped) | 34.29 | 0.8637 | 28.41 | 0.6561 | 22.66 | 0.3830 | 17.17 | 0.1716 |
| **Wiener, estimated $S_{ff}$ (non-oracle)** | 36.28 | 0.9199 | 32.37 | 0.8413 | 29.31 | 0.7403 | 27.00 | 0.6415 |
| Wiener, $S_{ff}$ from clean (ORACLE) | 36.28 | 0.9199 | 32.38 | 0.8413 | 29.31 | 0.7405 | 27.00 | 0.6423 |
| Gaussian LPF* | 36.17 | 0.9179 | 32.34 | **0.8429** | 29.27 | 0.7351 | 26.87 | 0.6367 |
| Butterworth n=2 LPF* | 36.25 | 0.9194 | 32.30 | 0.8407 | 29.13 | 0.7316 | 26.75 | 0.6351 |
| Bilateral* | **38.02** | **0.9498** | **33.87** | **0.8775** | **30.27** | **0.7697** | **27.19** | **0.6427** |
| Bilateral RoT (non-oracle) | 37.81 | 0.9483 | 33.75 | 0.8769 | 29.69 | 0.7274 | 25.42 | 0.4911 |

**Table 5.2 — Winners**

| σ | best PSNR (all) | best SSIM (all) | best PSNR (non-oracle) | best SSIM (non-oracle) | Wiener(est) − Bilateral* PSNR | ΔSSIM |
|---|---|---|---|---|---|---|
| 5 | Bilateral* | Bilateral* | Bilateral RoT | Bilateral RoT | −1.74 | −0.0299 |
| 10 | Bilateral* | Bilateral* | Bilateral RoT | Bilateral RoT | −1.50 | −0.0362 |
| 20 | Bilateral* | Bilateral* | Bilateral RoT | Wiener (est.) | −0.97 | −0.0293 |
| 40 | Bilateral* | Bilateral* | Wiener (est.) | Wiener (est.) | −0.20 | −0.0012 |

**Table 5.3 — Filter parameter settings**

| σ (8-bit) | σ in [0,1] | Wiener | Gaussian LPF* half-amplitude $f_0$ | Butterworth n=2* $f_0$ | Bilateral* | Bilateral RoT |
|---|---|---|---|---|---|---|
| 5 | 0.0196 | estimated radial $S_{ff}$, $S_{nn}=\sigma^2$ | 0.4946 c/px ($D_0$=1013 on the 2M grid) | 0.4490 ($D_0$=920) | $\sigma_s$=1, $\sigma_r$=3σ=0.0588 | $\sigma_s$=2, $\sigma_r$=2σ=0.0392 |
| 10 | 0.0392 | same | 0.3050 ($D_0$=625) | 0.3050 ($D_0$=625) | $\sigma_s$=1, $\sigma_r$=3σ=0.1176 | 2, 0.0784 |
| 20 | 0.0784 | same | 0.2073 ($D_0$=424) | 0.2073 ($D_0$=424) | $\sigma_s$=1.5, $\sigma_r$=3σ=0.2353 | 2, 0.1569 |
| 40 | 0.1569 | same | 0.1161 ($D_0$=238) | 0.1161 ($D_0$=238) | $\sigma_s$=2, $\sigma_r$=4σ=0.6275 | 2, 0.3137 |

Notes on the table:
* $D_0=f_0\cdot 2M$ with $2M=2048$; the Gaussian parameter is $\sigma_G=D_0/1.1774$.
* Wiener settings: radial bin $1/1024$ c/px, 9-bin smoothing from $\rho\ge 1/64$, floor $10^{-3}S_{nn}$, mirror padding, per channel.
* Runtime per full RGB image (6 processes in parallel): Wiener ≈ 7.8 s including FFTs; Gaussian/Butterworth ≈ 5.7 s; Bilateral* 13–42 s; Bilateral RoT 41–45 s.

**Table 5.4 — Padding choice for the low-pass comparators (same tuned $f_0$)**

| σ | filter | PSNR mirror | PSNR zero pad (P2 spec) | SSIM mirror | SSIM zero |
|---|---|---|---|---|---|
| 5 | Gaussian | 36.17 | 36.01 | 0.9179 | 0.9179 |
| 5 | Butterworth | 36.25 | 36.11 | 0.9194 | 0.9194 |
| 10 | Gaussian | 32.34 | 32.09 | 0.8429 | 0.8429 |
| 10 | Butterworth | 32.30 | 32.06 | 0.8407 | 0.8407 |
| 20 | Gaussian | 29.27 | 29.00 | 0.7351 | 0.7350 |
| 20 | Butterworth | 29.13 | 28.88 | 0.7316 | 0.7315 |
| 40 | Gaussian | 26.87 | 26.54 | 0.6367 | 0.6365 |
| 40 | Butterworth | 26.75 | 26.45 | 0.6351 | 0.6349 |

![PSNR/SSIM vs σ](../outputs/P5/5_1_metrics_vs_sigma.png)
*Fig. 5.1 — PSNR and SSIM vs noise level.*

![crops σ=20](../outputs/P5/5_1_crops_sigma20.png)
*Fig. 5.2a — 256 × 256 crops (wall, orchard, ridge) at σ = 20; titles give full-image PSNR / SSIM.*

![crops σ=40](../outputs/P5/5_1_crops_sigma40.png)
*Fig. 5.2b — Same at σ = 40.*

![PSD estimation](../outputs/P5/5_1_psd_estimation.png)
*Fig. 5.3 — Radially averaged clean and noisy periodograms, noise level, and estimated $S_{ff}$ (G channel).*

![Shrinkage](../outputs/P5/5_1_shrinkage.png)
*Fig. 5.4 — Wiener gain $W(\rho)$ (estimated, solid; oracle, dashed) for each σ, vs the oracle-tuned Gaussian/Butterworth $|H|$. Grey: estimated SNR(ρ), log scale.*

![Tuning](../outputs/P5/5_1_tuning.png)
*Fig. 5.5 — Oracle tuning curves for the low-pass radius and the bilateral grid.*

### 5.1.4 How Wiener shrinkage changes with frequency and noise power

$W(\rho)=\mathrm{SNR}(\rho)/(1+\mathrm{SNR}(\rho))$ with $\mathrm{SNR}(\rho)=S_{ff}(\rho)/\sigma^2$.
* **With frequency.** The image spectrum falls by roughly five decades from DC to Nyquist (Fig. 5.3), while the noise is flat. So $W\approx1$ at low frequency and decreases smoothly as $S_{ff}$ drops towards and below $\sigma^2$. The transition $W=\tfrac12$ sits exactly where the image spectrum crosses the noise floor, $S_{ff}(\rho_{1/2})=\sigma^2$.
* **With noise power.** Raising σ lifts the floor and moves the crossing to lower frequencies: $\rho_{1/2}\approx0.48,\ 0.36,\ 0.20,\ 0.10$ c/px for σ = 5, 10, 20, 40 (read from Fig. 5.4). Beyond the crossing $W\approx S_{ff}/\sigma^2$, so a 4× increase in noise power cuts the high-frequency gain by ≈ 4×.
* **No hard cutoff.** Every frequency is attenuated in proportion to its own SNR; nothing is kept or removed entirely.

### 5.1.5 How it differs from a fixed-cutoff low-pass filter

1. **Data-driven shape.** A Gaussian or Butterworth has a fixed, one-parameter shape. The Wiener gain follows the image's own spectral decay: it is flatter near DC and has a long, slowly decaying tail. At σ = 40, $W\approx0.1$ at 0.3 c/px, where the tuned Butterworth and Gaussian are already ≈ 0 (Fig. 5.4). Wiener therefore keeps some weak high-frequency texture that a fixed low-pass deletes.
2. **Automatic cutoff.** Wiener needs only σ and the noisy image; the low-pass filters needed the clean image to choose $f_0$ (oracle). Even so, the PSNR-best half-amplitude radii (0.49/0.45, 0.305, 0.207, 0.116 c/px) land almost exactly on Wiener's $W=\tfrac12$ points. The Wiener formula predicts the oracle cutoff without a reference.
3. **Same class, small gap.** The low-pass filters are also linear and shift-invariant, so in the ensemble sense they cannot beat the optimal linear filter on MSE. On this single image Wiener leads the oracle-tuned low-pass filters by only +0.02 to +0.25 dB PSNR. That is not a theorem for one image ($S_{ff}$ here is a radially averaged, isotropic estimate, not the true ensemble spectrum). PSNR-optimal is also not SSIM-optimal: at σ = 10 the Gaussian LPF* has a slightly higher SSIM (0.8429 vs 0.8413).
4. **Estimated vs oracle.** The non-oracle Wiener is within 0.01 dB and 0.001 SSIM of the oracle at every σ. With ~$10^4$ periodogram samples per annulus the radial $S_{ff}$ estimate is essentially exact, so the gap to the bilateral is a limitation of the *model*, not of the estimation.

### 5.1.6 Wiener does not win every comparison

* The oracle-tuned **bilateral beats Wiener at every σ**: by 1.74 / 1.50 / 0.97 / 0.20 dB PSNR, and by ~0.03 SSIM at σ ≤ 20.
* Even the non-oracle rule-of-thumb bilateral beats the non-oracle Wiener in PSNR at σ = 5, 10 and 20.

This does not contradict the derivation. Wiener is optimal among *linear* estimators built from *stationary second-order statistics*. The bilateral is non-linear and locally adaptive: it averages only over neighbours of similar colour. On this edge-rich image (stone wall, branches, ridge line) it removes noise in flat areas without averaging across edges.

The bilateral's advantage shrinks as σ grows:
* Once σ is comparable to the edge contrasts, the range kernel can no longer tell noise from structure; the oracle needs $\sigma_r=4\sigma$, which is almost linear.
* The fixed rule of thumb fails badly at σ = 40 (25.42 dB, SSIM 0.49). With the joint 3-channel range distance, two noisy pixels of the same colour differ by ≈ $\sqrt{6}\,\sigma\approx2.45\sigma$, so $\sigma_r=2\sigma$ suppresses even same-colour neighbours and the filter under-smooths.
* There, Wiener is the best non-oracle method on both metrics.

---

## 5.2 Testing the assumptions

### 5.2(a) Mis-specified noise power (σ = 20)

The non-oracle Wiener filter is re-run on the same noise realisation (seed 5020) with an assumed noise power $\alpha S_{nn}$, $\alpha\in\{0.5,2\}$.
* **Consistent propagation (main case),** as a user with a wrong σ would do: the assumed power is used both in the subtraction $\hat S_{ff}=\langle|G|^2\rangle-\alpha S_{nn}$ and in $W=\hat S_{ff}/(\hat S_{ff}+\alpha S_{nn})$.
* **Diagnostic variant:** $\hat S_{ff}$ is kept at the correct estimate and only the denominator changes.

**Table 5.5 — Mis-specification at σ = 20.** Masks: edge = top 10 %, flat = bottom 50 % of the clean-luminance gradient magnitude after a σ = 1 Gaussian pre-blur.

| assumed noise | how it enters | PSNR (dB) | SSIM | MSE flat (×10⁻⁴) | MSE edge (×10⁻⁴) |
|---|---|---|---|---|---|
| 0.5 $S_{nn}$ | in $\hat S_{ff}$ and in $W$ | 26.44 | 0.5485 | 20.16 | 29.15 |
| **1 $S_{nn}$ (correct)** | in $\hat S_{ff}$ and in $W$ | **29.31** | **0.7403** | 6.67 | 32.03 |
| 2 $S_{nn}$ | in $\hat S_{ff}$ and in $W$ | 27.82 | 0.7007 | 5.62 | 60.58 |
| 0.5 $S_{nn}$ | $\hat S_{ff}$ fixed, denominator only | 29.02 | 0.7049 | 9.08 | 25.73 |
| 2 $S_{nn}$ | $\hat S_{ff}$ fixed, denominator only | 28.95 | 0.7476 | 5.50 | 42.14 |

![misspec crops](../outputs/P5/5_2a_misspec_crops.png)
*Fig. 5.6 — Wall and orchard crops: clean, noisy, 0.5 $S_{nn}$, $S_{nn}$, 2 $S_{nn}$; bottom row: method noise (noisy − estimate).*

![misspec gain](../outputs/P5/5_2a_misspec_gain.png)
*Fig. 5.7 — Left: gains $W(\rho)$. Middle: $\hat S_{ff}$ under each assumption. Right: empirical error-spectrum split, $(1-W)^2|F|^2$ (signal loss) vs $W^2|N|^2$ (residual noise), G channel.*

**Explanation via the Wiener formula.**

**Under-estimate (0.5 $S_{nn}$) → residual noise.**
* Half the true noise power stays inside $\hat S_{ff}$. At high frequencies, where the true $S_{ff}\ll S_{nn}$, $\hat S_{ff}\approx S_{nn}-0.5S_{nn}=0.5S_{nn}$.
* The gain therefore saturates at $W\approx0.5/(0.5+0.5)=0.5$ instead of falling to 0 (Fig. 5.7 left).
* Residual noise power $W^2S_{nn}\approx0.25S_{nn}$ is passed at every high frequency; the dashed red curve in Fig. 5.7 (right) dominates the error from ≈ 0.05 c/px upward.
* The output keeps visible fine grain (Fig. 5.6): flat-region MSE triples (6.67 → 20.16), PSNR drops 2.9 dB and SSIM collapses to 0.55.

**Over-estimate (2 $S_{nn}$) → signal smoothing.**
* $\langle|G|^2\rangle-2S_{nn}<0$ wherever $S_{ff}<S_{nn}$, i.e. beyond ≈ 0.2 c/px at σ = 20. There $\hat S_{ff}$ hits the floor and $W\approx0$.
* The "Wiener" filter degenerates into a hard low-pass with cutoff near 0.2 c/px (Fig. 5.7 left/middle). Below that cutoff, $W=\hat S_{ff}/(\hat S_{ff}+2S_{nn})$ is also too small.
* Real image content between 0.2 and 0.5 c/px is discarded; the signal-loss term $(1-W)^2|F|^2$ (solid blue) is the largest error.
* The mortar lines appear in the method noise (Fig. 5.6, bottom right) and edge MSE nearly doubles (32.0 → 60.6). Flat regions get slightly cleaner (5.62), but PSNR falls 1.5 dB.

**Denominator-only variant.** With only the denominator wrong, $W_\alpha=\mathrm{SNR}/(\mathrm{SNR}+\alpha)$ changes smoothly and the PSNR penalty is small (−0.29 dB for 0.5, −0.36 dB for 2), as expected near the minimum of a quadratic error surface. Most of the damage in the consistent case comes from corrupting $\hat S_{ff}$ itself: the subtraction step amplifies an error in σ.

**PSNR-optimal ≠ SSIM-optimal.** The over-smoothing 2 $S_{nn}$ denominator-only variant has a *higher* SSIM (0.7476) than the MSE-optimal filter (0.7403). Wiener optimises MSE and nothing else.

### 5.2(b) Why a correctly specified Wiener filter still blurs edges

![edge blur](../outputs/P5/5_2b_edge_blur.png)
*Fig. 5.8 — σ = 20. Top: wall crops (clean, noisy, Wiener est., Bilateral\*), with the profile strip in yellow. Bottom: vertical luminance profile across the stone/mortar edges (averaged over 4 columns along the horizontal mortar lines); Wiener on the left, Gaussian LPF\* and Bilateral\* on the right.*

**Table 5.6 — Edge profile of Fig. 5.8 (σ = 20)**

| signal | largest one-pixel step | profile range |
|---|---|---|
| clean | 0.344 | 0.472 |
| Wiener (est.) | 0.135 | 0.318 |
| Wiener (oracle) | 0.135 | 0.318 |
| Gaussian LPF* | 0.144 | 0.341 |
| Butterworth LPF* | 0.153 | 0.363 |
| Bilateral* | 0.301 | 0.381 |
| Bilateral RoT | 0.343 | 0.418 |

**Table 5.7 — Where the squared error lives** (MSE ×10⁻⁴; masks as in Table 5.5)

| σ | method | MSE all | MSE flat 50 % | MSE edge 10 % | % of total SE in edge 10 % |
|---|---|---|---|---|---|
| 20 | noisy | 54.24 | 50.14 | 58.91 | 10.9 |
| 20 | Wiener (est.) | 11.73 | 6.67 | 32.03 | 27.3 |
| 20 | Wiener (oracle) | 11.72 | 6.66 | 32.02 | 27.3 |
| 20 | Gaussian LPF* | 11.82 | 7.16 | 30.43 | 25.8 |
| 20 | Butterworth LPF* | 12.21 | 7.61 | 30.49 | 25.0 |
| 20 | Bilateral* | 9.39 | 5.68 | 19.45 | 20.7 |
| 20 | Bilateral RoT | 10.73 | 7.18 | 20.00 | 18.6 |
| 40 | noisy | 191.71 | 178.80 | 212.06 | 11.1 |
| 40 | Wiener (est.) | 19.97 | 9.88 | 60.06 | 30.1 |
| 40 | Wiener (oracle) | 19.95 | 9.84 | 60.12 | 30.1 |
| 40 | Gaussian LPF* | 20.57 | 10.49 | 60.60 | 29.5 |
| 40 | Butterworth LPF* | 21.13 | 11.06 | 60.91 | 28.8 |
| 40 | Bilateral* | 19.09 | 9.98 | 51.65 | 27.1 |
| 40 | Bilateral RoT | 28.71 | 21.49 | 50.34 | 17.5 |

Even the oracle Wiener filter reduces the sharpest mortar step from 0.344 to 0.135 (−61 %) and flattens the dark mortar dips, whereas the bilateral keeps 0.301 at similar or better MSE. Edge pixels are 10 % of the image but hold 27–30 % of Wiener's squared error, compared with 11 % for the noisy input. Three reasons:

1. **Linear and shift-invariant.** $\hat F=WG$ applies one convolution kernel ($w=\mathcal F^{-1}W$, a smooth low-pass kernel several pixels wide) everywhere. A step edge has energy at *all* frequencies along its normal. The high-frequency components that make it sharp lie in the band where the *average* SNR is low, so $W$ attenuates them; the filter cannot know that the local SNR there is high *at this location*.
2. **Built only from stationary second-order statistics.** $W$ depends only on $S_{ff}$, i.e. on $|F|^2$ averaged over the whole image (and here over orientation). The phase — which encodes *where* edges are and how high-frequency components align to form a step — and all higher-order structure are discarded. Under the WSS model an edge cannot be distinguished from any other arrangement with the same spectrum. Real edges are sparse, localised, non-Gaussian, non-stationary events; the model averages them into a smooth spectrum and treats them as ordinary high-frequency content swamped by noise.
3. **MMSE is an average criterion.** Wiener minimises $E|f-\hat f|^2$ over the ensemble and over all pixels. Flat and textured regions make up most pixels, and there attenuating high frequencies removes a lot of noise at almost no signal cost. The optimum accepts a large error on the few edge pixels in exchange for a small error on the many smooth ones (Table 5.7).

**What MMSE optimality does not guarantee.** It guarantees only the lowest *average* squared error among *linear* estimators. It does **not** guarantee:
* edge sharpness or accurate edge positions;
* low error on any individual pixel or structure;
* perceptual quality or SSIM, which weights local structure and contrast — the bilateral wins SSIM at σ ≤ 20;
* optimality against non-linear estimators, unless the signal is Gaussian, which natural images are not.

Any linear shift-invariant denoiser must trade noise in flat regions against blur at edges with a single kernel. Edge preservation requires locally adaptive or non-linear filtering: bilateral, Kuwahara, or a locally adaptive Wiener filter.

### 5.2(c) Real-noise case study

The white-noise Wiener filter of §5.1 is applied to two real photographs:

* **Photo A — the supplied noisy photo** `data/my_noisy_photo.jpg`: 325 × 325, exactly grey (R = G = B), no EXIF metadata, high-quality JPEG (luma quantisation table starting 2, 1, 1, 2, …, i.e. ≈ q95). Analysed as a single channel on the 320 × 320 block at the origin, so the JPEG 8 × 8 grid stays aligned. Code: [`code/p5_real.py`](../code/p5_real.py).
* **Photo B — a low-light phone JPEG** (`Q3/tunnel_image.jpg`, vivo phone), a full camera pipeline (sensor, demosaicing, denoising, tone curve, 4:2:0 JPEG), analysed at native resolution in [`code/p5.py`](../code/p5.py).

No PSNR or SSIM is reported for either photo, because neither has a clean, registered reference. For photo A we additionally build a **synthetic twin**: a 320 × 320 grey crop of the clean reference image plus white Gaussian noise of the *same* estimated σ. On the twin, PSNR and SSIM are available, so it tells us which no-reference diagnostics can be trusted.

**Table — 5.2(c) supplied noisy photo: provenance**

| item | value |
|---|---|
| file | data/my_noisy_photo.jpg |
| size | 325 x 325 (analysed: 320 x 320 from the origin) |
| EXIF (camera, exposure, ISO) | none present |
| R = G = B exactly | True |
| JPEG luma quantisation table, first row | [2, 1, 1, 2, 2, 4, 5, 6] (very high quality, ~q95) |
| pixels at 0 / at 255 | 3.70 % / 0.022 % |


#### Photo A: estimating the noise power

The noise power is estimated from the finest **diagonal Haar detail**, $HH=(a-b-c+d)/2$ over 2 × 2 blocks. For white noise it has variance $\sigma^2$, and it is almost blind to smooth image content. The robust estimate is $\hat\sigma=\mathrm{median}|HH|/0.6745=$ **20.01** grey levels, and the RMS version gives 20.66. Detrended 32 × 32 block statistics are biased upward by texture: the median is 25.40, because no block of a natural image is perfectly flat. The white-noise Wiener filter therefore uses $S_{nn}=\hat\sigma^2$ with $\hat\sigma = 20.01/255$.

**Table — 5.2(c) noise characterisation: supplied photo vs synthetic twin (clean reference + AWGN of the estimated sigma) vs the low-light phone JPEG (tunnel photo, luma)**

| statistic | supplied photo | synthetic twin (AWGN) | phone JPEG (tunnel) |
|---|---|---|---|
| sigma, Haar-HH MAD (8-bit levels) | 20.0148 | 21.1071 | 0.7413 |
| sigma, Haar-HH RMS | 20.6557 | 21.2046 | 0.7199 |
| sigma, detrended 32x32 blocks, median | 25.4005 | 24.0969 | 1.3616 |
| sigma, blocks, 10th percentile | 17.402 | 20.6661 | 0.6735 |
| lag-1 horizontal autocorrelation (flattest 25 % blocks) | 0.0774 | 0.0407 | 0.6044 |
| lag-1 vertical | 0.0632 | 0.0528 | 0.5897 |
| lag-1 diagonal | 0.0766 | 0.0376 | 0.3963 |
| lag-2 horizontal | 0.0687 | 0.0318 | 0.2753 |
| kurtosis of flat-block residuals (Gaussian = 3) | 3.3341 | 3.0094 | 3.837 |
| 8x8-grid blockiness of the high-pass residual (1 = none) | 1.0001 | 1.0081 | 1.3481 |

The block estimates are inflated by texture (no 32x32 block of a natural image is perfectly flat); the Haar diagonal detail is the robust white-noise estimator and is used as sigma_hat below.


![own noise analysis](../outputs/P5/5_2c_own_noise_analysis.png)
*Fig. 5.12 — Photo A (blue) against its synthetic AWGN twin (orange) and the phone JPEG (green). Left: noise PSD from the flattest blocks, normalised by $\hat\sigma^2$ (white = 1). Second: noise level function. Third: distribution of the HH detail in flat blocks vs N(0,1). Right: Wiener gain for photo A ($W=\tfrac12$ at 0.218 c/px).*

**Table — 5.2(c) supplied photo: noise level function (Haar-HH RMS in 16x16 blocks vs block mean)**

| block mean (8-bit) | # blocks | median noise sigma |
|---|---|---|
| 0-26 | 65 | 16.2596 |
| 26-51 | 41 | 19.0352 |
| 51-76 | 92 | 20.7346 |
| 76-102 | 82 | 20.8171 |
| 102-153 | 106 | 20.7003 |
| 153-255 | 14 | 20.2137 |


#### Photo A: does the noise satisfy the white, stationary, signal-independent model?

* **White.** The lag-1 autocorrelations are 0.06–0.08. The AWGN twin gives 0.04–0.05; the phone JPEG gives 0.40–0.60. Beyond 0.1 c/px the noise PSD is flat to within ±20 %. The excess below 0.1 c/px also appears in the twin, so it is residual image texture, not noise colour.
* **Gaussian.** The kurtosis of the flat-block residuals is 3.33 (twin 3.01), and the HH histogram follows N(0,1) over four decades.
* **Signal-independent (almost).** The noise level function is flat at ≈ 20 for all block means ≥ 50 grey levels, with no shot-noise growth with intensity. It drops to ≈ 16 only in the darkest blocks (mean < 26), where 3.7 % of the pixels are exactly 0. That is the signature of additive noise followed by **clipping to [0, 255]**, which removes the negative half of the noise.
* **No camera-pipeline traces.** The single grey channel means no demosaicing or chroma correlation. The 8 × 8 grid blockiness is 1.000, so JPEG is not shaping the noise. There is no sharpening bump in the PSD.

Photo A's noise is therefore **statistically indistinguishable from additive white Gaussian noise of σ ≈ 20, clipped to [0, 255], added to a clean grey image** — its curves lie on top of the synthetic twin's. It shows none of the departures typical of camera noise (photo B below). This also means the white-noise Wiener filter is correctly specified here, apart from the clipped shadows.

#### Photo A: Wiener filtering and ablations

All parameters below come from $\hat\sigma$ alone (non-oracle):
* white-noise Wiener with assumed noise power $\alpha\hat\sigma^2$, $\alpha\in\{0.5,1,2\}$;
* Wiener with σ from the (biased) block median;
* a **coloured-noise Wiener** whose $S_{nn}(f)$ is the radially averaged periodogram of the flattest blocks;
* the matched Gaussian LPF at Wiener's own $W=\tfrac12$ radius;
* two bilateral settings.

Each method is judged with four **no-reference diagnostics** on the residual $r=g-\hat f$ (the "method noise"):
1. $\mathrm{std}(r)/\hat\sigma$;
2. the lag-1 autocorrelation of $r$;
3. **edge leakage**, the correlation between local residual energy and the gradient magnitude, i.e. how much structure was removed along with the noise;
4. the noise left in the flattest blocks, divided by $\hat\sigma$.

![own denoising](../outputs/P5/5_2c_own_denoising.png)
*Fig. 5.13 — Photo A: full images, face crops and residuals (±3σ) for the white Wiener filter (α = 1, 0.5, 2), the coloured-noise Wiener, the Gaussian LPF at $W=\tfrac12$ and the bilateral filter.*

**Table — 5.2(c) supplied photo: denoising ablation, sigma_hat = 20.01 (Haar-HH MAD). No-reference diagnostics only**

| method | residual std / sigma_hat | residual lag-1 autocorr. | edge leakage corr(\|r\|^2, \|grad\|) | noise left in flat blocks / sigma_hat |
|---|---|---|---|---|
| Wiener white, alpha=0.5 | 0.4403 | -0.1532 | 0.5259 | 0.6322 |
| Wiener white, alpha=1 | 0.8733 | -0.1444 | 0.5101 | 0.4032 |
| Wiener white, alpha=2 | 1.0933 | 0.0487 | 0.5101 | 0.2978 |
| Wiener white, sigma = block median | 1.049 | -0.0031 | 0.5114 | 0.3211 |
| Wiener coloured S_nn(f) | 0.7558 | -0.125 | 0.5419 | 0.4357 |
| Gaussian LPF, f0 = W_half = 0.218 | 0.8961 | -0.1291 | 0.5061 | 0.3926 |
| Bilateral, s_s=1.5, s_r=3 sigma | 0.8534 | -0.0093 | 0.3776 | 0.3142 |
| Bilateral, s_s=2, s_r=2 sigma | 0.742 | 0.0283 | 0.0163 | 0.3301 |

Ideal white-noise removal: residual std / sigma_hat ~ 1, residual autocorrelation ~ 0, edge leakage ~ 0, little noise left. Over-smoothing raises the residual std above sigma and makes the residual correlated and edge-aligned.

**Table — 5.2(c) synthetic twin (clean reference crop + AWGN, sigma = 20.01): same pipeline, PSNR/SSIM available**

| method | PSNR (dB) | SSIM | residual std / sigma_hat | residual lag-1 autocorr. | edge leakage corr(\|r\|^2, \|grad\|) | noise left in flat blocks / sigma_hat |
|---|---|---|---|---|---|---|
| noisy input | 22.4561 | 0.394 | - | - | - | - |
| Wiener white, alpha=0.5 | 26.5006 | 0.5615 | 0.4664 | -0.0957 | 0.4433 | 0.5903 |
| Wiener white, alpha=1 | 28.4711 | 0.6884 | 0.924 | -0.0853 | 0.4237 | 0.2999 |
| Wiener white, alpha=2 | 27.1357 | 0.6061 | 1.0608 | 0.0587 | 0.4431 | 0.2105 |
| Wiener white, sigma = block median | 27.8427 | 0.6522 | 1.0118 | -0.0111 | 0.444 | 0.2528 |
| Wiener coloured S_nn(f) | 28.518 | 0.6895 | 0.875 | -0.0574 | 0.4743 | 0.296 |
| Gaussian LPF, f0 = W_half = 0.155 | 28.303 | 0.6802 | 0.9587 | -0.0732 | 0.4136 | 0.2948 |
| Bilateral, s_s=1.5, s_r=3 sigma | 28.9391 | 0.7052 | 0.8586 | -0.0363 | 0.2449 | 0.2892 |
| Bilateral, s_s=2, s_r=2 sigma | 28.834 | 0.6909 | 0.7662 | 0.0093 | 0.0336 | 0.3083 |

Used only to check which no-reference diagnostic tracks the true quality; see the rank-correlation table.

**Table — 5.2(c) synthetic twin: Spearman rank correlation of each no-reference diagnostic with the true PSNR / SSIM (8 methods)**

| diagnostic | rho with PSNR | rho with SSIM |
|---|---|---|
| residual std / sigma_hat | -0.3095 | -0.3095 |
| residual lag-1 autocorr. | 0.1905 | 0.1905 |
| edge leakage corr(\|r\|^2, \|grad\|) | -0.5238 | -0.5238 |
| noise left in flat blocks / sigma_hat | 0.0714 | 0.0714 |
| \|residual std / sigma - 0.9\| | -0.619 | -0.619 |


**Discussion (photo A).**
* **Correctly specified (α = 1).** The white-noise Wiener filter removes the grain: the noise left in flat blocks falls to 0.40σ̂, and the residual is white-looking with no image content in flat areas. As in §5.2(b), the residual still contains faint edges (edge leakage 0.51): eyes, lips, the leaves of the wreath. That is the edge blur of a linear stationary filter.
* **Mis-specified noise power.** The behaviour reproduces §5.2(a) on real data:
  * Assuming half the noise power (α = 0.5) leaves visible grain (residual std only 0.44σ̂, noise left 0.63σ̂).
  * Assuming twice the power (α = 2) removes *more* than the noise (residual std 1.09σ̂ > 1) and visibly softens the face.
  * Using the texture-inflated block-median σ (+27 %) acts like α ≈ 1.6. On the twin it costs 0.63 dB relative to the Haar-based σ̂, so the noise estimator matters.
* **Coloured vs white $S_{nn}$.** Because the noise *is* white, estimating its PSD changes almost nothing (twin: +0.05 dB). This ablation confirms the whiteness test. On photo B, by contrast, the noise PSD falls by 10× towards high frequencies and a coloured model would matter.
* **Gaussian LPF at Wiener's half-gain radius.** It is close to Wiener (twin −0.17 dB), because at σ = 20 the Wiener gain is itself a smooth low-pass (Fig. 5.12, right).
* **Bilateral.** As in §5.1, the non-linear filter beats Wiener on this edge-rich image. On the twin, (σs = 1.5, σr = 3σ̂) gives 28.94 dB / 0.705 vs 28.47 dB / 0.688. On the real photo it has clearly lower edge leakage (0.38 vs 0.51; 0.02 for σr = 2σ̂, which however denoises less).
* **How far the diagnostics can be trusted.** On the twin, no single no-reference diagnostic ranks the methods reliably. Edge leakage (Spearman ρ = −0.52 with PSNR) and the distance of the residual std from ≈ 0.9σ̂ (ρ = −0.62) are the most informative; the residual autocorrelation and the noise left in flat blocks are not informative on their own. The real-photo conclusions above therefore rest on reading the diagnostics *together* with the crops and residual images, and on the close agreement between photo A and its twin.

#### Photo B: a real camera pipeline (low-light phone JPEG)

**Crop.** Rows 1536–2559, columns 512–1535, at **native resolution**. Resampling would change the noise spectrum and correlation, which is exactly what we want to inspect. The offsets are multiples of 16, so the JPEG 8 × 8 / 16 × 16 grids stay aligned. The crop contains dim and mid-tone tunnel walls with smooth texture plus a rim of the clipped bright opening (0.4 % of pixels have a channel ≥ 0.98). The scene is out of focus, so most of its high-frequency content is noise, which makes it a good subject for noise analysis.

**Noise-power estimation for the white-noise Wiener filter.**
* **σ_flat (used for the Wiener filter).**
  * Divide the crop into 32 × 32 blocks and remove a least-squares plane from each block.
  * Compute the residual std with $n-3$ degrees of freedom, excluding blocks that contain a pixel ≥ 0.98.
  * Take the median over blocks, per channel: **σ_flat = 1.38 / 1.35 / 1.40** grey levels (R/G/B).
  * The Wiener filter uses $S_{nn}=\sigma_{\text{flat}}^2$ (white), per channel, with the same $\hat S_{ff}$ estimate as in §5.1.
* **Haar diagonal-detail cross-check.** $HH=(a-b-c+d)/2$ over 2 × 2 blocks has variance $\sigma^2$ for white noise. MAD gives 0.74 (quantised: median $|HH|$ is a multiple of 0.5 grey level) and RMS gives **0.72**. A second Wiener variant uses the RMS value.
* **What the disagreement means.** For white noise the two estimators agree; on the synthetic σ = 20 data HH gives 20.5–20.7. On photo B $\sigma_{HH}\approx0.53\,\sigma_{\text{flat}}$ — a first sign that the noise is **not white**: most of its power sits at low and mid frequencies.

**Table 5.8 — Noise estimates (8-bit levels)**

| estimator | real R | real G | real B | synth R | synth G | synth B |
|---|---|---|---|---|---|---|
| detrended 32 × 32 blocks, median (σ_flat) | 1.38 | 1.35 | 1.40 | 24.83 | 25.14 | 24.04 |
| detrended blocks, 10th percentile | 0.67 | 0.69 | 0.69 | 21.80 | 21.77 | 21.00 |
| Haar HH, MAD | 0.74 | 0.74 | 0.74 | 20.51 | 20.52 | 20.46 |
| Haar HH, RMS | 0.72 | 0.72 | 0.72 | 20.53 | 20.66 | 20.53 |

The synthetic block estimates are inflated by image texture, because no block of the textured reference is perfectly flat.

**Table 5.9 — Departures from white, stationary, signal-independent noise** (same estimators on both images; synthetic column = noisy image / injected noise alone)

| statistic | photo B (phone JPEG) | synthetic σ = 20 |
|---|---|---|
| lag-1 horizontal autocorrelation (G, flattest 25 % of blocks) | 0.608 | 0.121 / −0.001 |
| lag-1 vertical autocorrelation | 0.595 | 0.121 / −0.004 |
| lag-1 diagonal autocorrelation | 0.403 | 0.087 / −0.002 |
| lag-2 horizontal autocorrelation | 0.282 | 0.069 / −0.004 |
| R–G correlation of block residuals | 0.984 | 0.143 / 0.000 |
| G–B correlation of block residuals | 0.937 | 0.106 / −0.001 |
| R–G correlation of the Wiener residual | 0.990 | 0.119 |
| G power-spectrum ratio, 0.40–0.50 / 0.15–0.25 c/px (white = 1) | 0.090 | 1.002 (noise alone) |
| Y power-spectrum ratio, 0.30–0.45 / 0.10–0.20 | 0.114 | 1 |
| Cb power-spectrum ratio, 0.30–0.45 / 0.10–0.20 | 0.097 | 1 |
| 8 × 8-grid blockiness of the residual luma (1 = none) | 1.443 | 1.000 |
| G noise σ in the darkest 10 % of blocks | 0.23 at mean 13 | 20 at any level |
| G noise σ in the brightest 10 % of unclipped blocks | 0.41 at mean 153 | 20 at any level |
| G noise σ in blocks with clipped pixels | 0.26 | – |

The small non-zero synthetic correlations come from residual image texture; on the injected noise alone they vanish.

![real crops](../outputs/P5/5_2c_real_crops.png)
*Fig. 5.9 — Photo B (phone low-light JPEG) with the crop location. 128 × 128 native-pixel crops A (dim wall) and B (mid-tones): noisy, Wiener(σ_flat), Wiener(σ_HH-RMS), and the residual noisy − Wiener. Bottom row: synthetic σ = 20 under the same display rules. Each row uses one percentile contrast stretch, because the photo is dark.*

![real vs synthetic](../outputs/P5/5_2c_real_vs_synthetic.png)
*Fig. 5.10 — Residual luma, real vs synthetic (each scaled by its own σ); 2-D log spectra of the residuals (Hann window); radially averaged noisy periodograms normalised by the assumed white level; real-photo Y/Cb/Cr spectra.*

![NLF](../outputs/P5/5_2c_noise_level_function.png)
*Fig. 5.11 — Noise level function (block noise σ vs block mean) for photo B, compared with the signal-independent synthetic case.*

**Qualitative comparison with the synthetic case.**
* **Synthetic σ = 20.** The Wiener residual is fine-grained, isotropic and colour-uncorrelated. Its 2-D spectrum is uniform apart from the low-frequency hole where $W\approx1$, and at high frequencies the noisy periodogram sits on the flat white floor (normalised level 1, Fig. 5.10).
* **Photo B.** The white-noise Wiener filter removes only part of the perceived noise:
  * In crop B it removes the finest grain, but the blotchy, mid-frequency **mottle** remains (Fig. 5.9).
  * In crop A (dim wall) the noise has largely been crushed already. What remains, and what the residual shows, are mostly **8 × 8 DCT basis patterns** (isolated blocks of horizontal/vertical stripes): JPEG quantisation artefacts, not sensor noise.
  * The real noisy periodogram, normalised by $\sigma_{\text{flat}}^2$, never reaches a flat floor. It falls steadily to ≈ 0.4 at 0.5 c/px and ≈ 0.1 in the diagonal corners. The white model is therefore too pessimistic at the highest frequencies (where the gain is ≈ 0 anyway) and too optimistic in the 0.05–0.25 c/px band. In that band the mottle has more power than $\sigma^2$, so the filter treats it as signal ($W\approx1$) and passes it through.

**Departures from the white, stationary, signal-independent model.**

1. **Shot noise / signal dependence.** The noise level function (Fig. 5.11) is far from constant:
   * the block noise σ rises from ≈ 0.2 levels at block means of 10–20 to ≈ 1.4 at means of 60–80 — the signature of Poisson (shot) noise, whose variance is proportional to the signal before the tone curve;
   * above ≈ 100 grey levels it falls back to ≈ 0.4, and it is ≈ 0.26 in clipped blocks;
   * the deep shadows are crushed by the camera's noise reduction, black-level clipping and 8-bit quantisation, and the highlights are compressed by the tone curve and saturation.

   One global $S_{nn}$ is therefore too large for shadows and highlights (over-smoothing) and too small for mid-tones (residual noise). The noise is not stationary, and no single σ fits.
2. **Demosaicing and colour processing → correlated noise.** Lag-1 autocorrelation is 0.6 (white: 0). The G band ratio 0.40–0.50 / 0.15–0.25 c/px is 0.09 (white: 1.00), and the R/G/B noise is correlated at 0.94–0.98 (white: 0). The causes:
   * Bayer interpolation spreads each photosite's noise over neighbouring pixels and channels;
   * the phone's denoiser and chroma noise reduction remove high-frequency and chroma noise;
   * 4:2:0 JPEG chroma subsampling halves the chroma bandwidth (the Cb/Cr spectra fall below luma beyond ≈ 0.1 c/px).

   The result is low-pass, almost grey (luma-only) noise, which a per-channel white-noise Wiener filter cannot model: it wrongly assumes independent channels and a flat noise spectrum.
3. **Sharpening.** Phone pipelines usually apply unsharp masking after denoising, which would show up as a mid-frequency bump in the noise spectrum and as halos. We do **not** see a clear bump in photo B (the spectrum falls monotonically), so heavy noise reduction dominates. Sharpening would make the noise even less white by boosting the 0.1–0.3 c/px band — exactly the band the white model under-estimates.
4. **JPEG compression.**
   * The residual luma is 1.44× more discontinuous across the 8-pixel grid than inside blocks (synthetic: 1.00).
   * The real spectra have sharp peaks at $\rho=k/8$ c/px (0.125, 0.375, 0.5), the harmonics of the 8 × 8 block grid (Fig. 5.10).
   * The 2-D residual spectrum is diamond-shaped, not circular: separable DCT quantisation removes high *diagonal* frequencies first, so the noise is anisotropic as well as coloured.
   * Quantisation also makes the "noise" signal-dependent and deterministic given the image, rather than additive and independent.
5. **Quantisation and clipping.** With σ ≈ 1 grey level, 8-bit rounding (uniform error, std $1/\sqrt{12}\approx0.29$ level) is a sizeable part of the noise and makes median-based estimators coarse. Saturated pixels at 255 have zero noise and a biased mean.

**Conclusion of the case study.**
* **Photo A.** Its noise behaves like the synthetic experiments: white, Gaussian, signal-independent apart from clipping at 0. The white-noise Wiener filter with the Haar-estimated $\hat\sigma$ is correctly specified, and it behaves on the real photo exactly as on its synthetic twin. Grain is removed; the remaining limitation is the linear filter's edge blur, where the non-linear bilateral filter does better. Mis-estimating the noise power reproduces §5.2(a): too little leaves grain, too much smooths the face.
* **Photo B.** On a real camera JPEG both model inputs are wrong:
  * **$S_{nn}$ is not flat:** it is coloured, anisotropic, luma-dominated and peaked at multiples of 1/8 c/px.
  * **$S_{nn}$ is not constant over the image:** it depends on intensity, being crushed in the shadows and clipped in the highlights.

  So the filter removes the least visible fine grain and leaves the mid-frequency mottle and the JPEG block patterns. Doing better would need a coloured-noise Wiener filter ($S_{nn}(u,v)$ estimated from the periodogram of flat regions, as in the photo-A ablation), combined with a variance-stabilising transform or a locally adaptive, noise-level-function-driven noise power.
* **What the contrast tells us.** Photo A's near-perfect agreement with additive white Gaussian noise is itself diagnostic. Noise produced by a camera sensor and phone/JPEG pipeline (photo B) is correlated, coloured, intensity-dependent and blocky. Noise that is white, Gaussian, constant across intensity and present identically in R, G and B is what digitally added noise looks like.


---

# Problem 6 — Motion blur: model, inverse filtering, Wiener deconvolution and blind estimation

Code: [`code/p6.py`](../code/p6.py). It uses NumPy and `numpy.fft` only; `scipy.ndimage` is imported once, purely to *check* our circular convolution. Tables are in `outputs/P6/tables.md` and all numbers in `outputs/P6/results.json`. Everything was produced on the AMD Ryzen 5 5600H machine (Python 3.11, NumPy 2.3.3). Base random seed 6: each noise draw uses `default_rng(6 + offset)`, with the offsets in the code. The final run took 2876 s on a shared, contended CPU; an uncontended run of the same pipeline took 475 s.

**Data.** The clean instructor image `Q5,6/reference_image.jpg` (3072 × 2048 RGB) is converted to float in $[0,1]$ and reduced by a $2\times 2$ block mean to $f$ of size $1024\times1536\times3$, the same decision as in Problem 5. This satisfies the $\ge 1024\times1024$ requirement while keeping the many full-image FFTs of the K sweeps affordable. Block averaging is the area-integrating model of a sensor with bigger pixels, so it adds no aliasing. Mean power: $\overline{f^2}=0.25252$.

**Coordinates (used in every formula, figure and estimate).**
* $x$ is the column offset (to the right) and $y$ the row offset measured **upward** (row $= c_y - y$).
* The motion direction $\theta$ is measured counter-clockwise from $+x$ as seen on screen.
* Frequencies $f_x,f_y$ are in cycles/pixel along $x,y$. For DFT indices $(v,u)$ (row, column), $f_x = u/N$ and $f_y=-v/M$, wrapped to $[-\tfrac12,\tfrac12)$.
* Spectra are drawn `fftshift`-ed with $f_y$ increasing upward, so a direction in a spectrum plot is the same direction on screen.

## 6.1 Model and synthesis

**Continuous PSF.** During the exposure $[0,T]$ the scene moves relative to the sensor with constant velocity along the unit vector $\mathbf u=(\cos\theta,\sin\theta)$, covering a total distance $L$. With the path centred, the displacement at time $t$ is $\tau(t)\mathbf u$, where $\tau = (t/T-\tfrac12)L\in[-L/2,L/2]$. The sensor integrates

$$
g(x,y)=\frac1T\int_0^T f\big(x-\tau(t)\cos\theta,\;y-\tau(t)\sin\theta\big)\,dt
      =\frac1L\int_{-L/2}^{L/2} f(x-\tau\cos\theta,\;y-\tau\sin\theta)\,d\tau .
$$

Writing $f(x-a,y-b)=\iint f(x',y')\,\delta(x-x'-a,\,y-y'-b)\,dx'dy'$ shows that $g=f*h$ with

$$
h(x,y)=\frac1L\int_{-L/2}^{L/2}\delta(x-t\cos\theta,\;y-t\sin\theta)\,dt .
$$

So $h$ is a uniform line density on the segment of length $L$ through the origin in direction $\theta$. It is non-negative and point-symmetric ($h(-x,-y)=h(x,y)$), and $\iint h\,dx\,dy=\frac1L\int_{-L/2}^{L/2}dt=1$. The blur therefore preserves mean brightness (DC gain 1).

**Discretisation and normalisation.**
1. Sample the segment at $S=\lceil 50L\rceil$ midpoints $t_k=-L/2+(k+\tfrac12)L/S$, giving sub-pixel positions $(x_k,y_k)=t_k\mathbf u$.
2. Give each sample weight $1/S$ and **bilinearly splat** it onto its 4 neighbouring pixels (row offset $=-y_k$).
3. Write the kernel into an $M\times N$ array with its origin at index $(0,0)$, wrapping negative offsets circularly.
4. Divide by the sum, so that $\sum h=1$ and $H(0,0)=1$.

With the origin at $(0,0)$ and $h$ point-symmetric, $H=\mathrm{DFT}(h)$ has no linear phase and is real up to round-off ($\max|\operatorname{Im}H|=2.7\times10^{-16}$). For $L=21$, $\theta=30^\circ$ the kernel covers 63 pixels (Fig. 6.1a).

**Boundary convention.** In the controlled experiments (6.1–6.3), the forward blur and every deconvolution use **circular convolution**, computed per colour channel as $g=\mathrm{IDFT}(H\cdot\mathrm{DFT}(f))$. This is exactly the model the DFT diagonalises, so inverse and Wiener filtering are consistent with the forward model, and no boundary-affected pixels need to be cropped for evaluation. On a $128\times128$ crop, FFT circular convolution vs. a direct spatial circular convolution: $8.9\times10^{-16}$ max abs. difference; vs. `scipy.ndimage.convolve(mode='wrap')`: $8.9\times10^{-16}$.

**Noise and SNR.** After blurring we add zero-mean white Gaussian noise $n$, i.i.d. per pixel and channel, and define

$$
\mathrm{SNR_{dB}}=10\log_{10}\frac{\sum_{x,y,c} f(x,y,c)^2}{\sum_{x,y,c} n(x,y,c)^2},\qquad
\sigma=\sqrt{\overline{f^2}\,/\,10^{\mathrm{SNR}/10}},
$$

with $f$ the **clean** image. The realised SNRs are within 0.007 dB of the targets (tables). The noisy image $g=h*f+n$ is **not clipped** before filtering; it may leave $[0,1]$.

**Motion OTF.** With $s\equiv f_x\cos\theta+f_y\sin\theta$, the frequency coordinate along the motion direction, the sifting property gives

$$
\begin{aligned}
H(f_x,f_y)&=\iint h\,e^{-j2\pi(f_xx+f_yy)}dx\,dy=\frac1L\int_{-L/2}^{L/2}e^{-j2\pi ts}dt
=\frac{e^{-j\pi Ls}-e^{j\pi Ls}}{-j2\pi Ls}\\
&=\frac{\sin(\pi Ls)}{\pi Ls}=\operatorname{sinc}\!\big(L(f_x\cos\theta+f_y\sin\theta)\big).
\end{aligned}
$$

**Zero lines, spacing and orientation.** $\operatorname{sinc}(z)=0$ exactly for $z\in\mathbb Z\setminus\{0\}$, so

$$
H(f_x,f_y)=0\iff f_x\cos\theta+f_y\sin\theta=\frac mL,\quad m\in\mathbb Z\setminus\{0\}.
$$

* Each zero set is the straight line $\mathbf u\cdot\mathbf f=m/L$ with normal $\mathbf u$. The zero lines are therefore **perpendicular to the motion direction** in the frequency plane.
* Adjacent lines $m$ and $m+1$ are spaced **$1/L$ cycles/pixel along the motion coordinate $s$**. Since $\mathbf u$ is a unit vector, this is also their perpendicular distance.
* More generally, $H$ depends on $\mathbf f$ only through $s$, so it is constant along every line perpendicular to $\mathbf u$.
* For $L=21$, $1/L=0.0476$ cycles/pixel and $|s|\le0.5(|\cos\theta|+|\sin\theta|)=0.683$ inside the Nyquist square, giving 14 zero lines on each side of the origin.

**Discrete vs continuous OTF.** The splatted kernel is the continuous segment convolved with the bilinear (tent) kernel and then sampled. Its DTFT is therefore $\operatorname{sinc}(Ls)\cdot\operatorname{sinc}^2(f_x)\operatorname{sinc}^2(f_y)$ plus alias copies, and it is periodic.
* The tent factor multiplies $H$, so it does not move the zeros. It only attenuates $H$ perpendicular to the motion, because of the finite width of the discrete line (Fig. 6.1d).
* The aliases partly fill the zeros, mostly towards Nyquist.

Measured on the $1024\times1536$ grid ($L=21$, $\theta=30^\circ$):
* Along the motion direction the DTFT matches $\operatorname{sinc}(Ls)$ to $0.0135$ for $|s|\le0.3$ (Fig. 6.1c).
* Over 2-D discs, max $|H-\operatorname{sinc}|$ is $0.008$ for $|\mathbf f|\le0.05$ and $0.032$ for $|\mathbf f|\le0.1$. Over the square $|f_x|,|f_y|\le0.25$ it is $0.24$, driven by the tent factor perpendicular to the motion.
* Including the tent factor reduces the error to $0.0077$ on $|f_x|,|f_y|\le0.25$; it is $0.31$ over the full grid because of aliasing near Nyquist.

The DFT grid samples **near, not exactly on**, the theoretical zeros. On the bins nearest the lines $m=\pm1,\pm2,\pm3$, $\min|H|$ is $5.3\times10^{-6}$, $1.0\times10^{-5}$ and $8.1\times10^{-6}$ (median ≈ 0.003–0.005), against a median $|H|$ of 0.030 over all bins. The smallest $|H|$ on the whole grid is $6.8\times10^{-10}$.

![PSF and OTF](../outputs/P6/6_1_psf_otf.png)
*Fig. 6.1 — (a) Discrete PSF, $L=21$, $\theta=30^\circ$ (arrow = motion direction). (b) $\log_{10}|H|$; red dashed lines (drawn on one half only so the stripes stay visible on the other) are the predicted zero lines $s=m/L$ — they lie on the dark stripes. (c) $|H|$ along the motion direction: continuous sinc, sinc × splat factor, DTFT of the discrete PSF, and the DFT bins on that line; grey = $m/L$. (d) $|H|$ along lines perpendicular to the motion ($s$ = const): the continuous OTF is exactly constant, the discrete one drifts only by the tent factor.*

![synthetic blur](../outputs/P6/6_1_synthetic_blur.png)
*Fig. 6.2 — Clean image, circular motion blur ($L=21$, $\theta=30^\circ$), and blur + noise at 30 dB (clipped for display only), with a 256² crop of the stone house.*

## 6.2 Naive inverse filtering and why it fails

We compute $\hat F=G/H$ for the known synthetic blur. **Numerical floor:** where $|H|<\varepsilon=10^{-6}$, $H$ is replaced by $\varepsilon\,e^{j\angle H}=\varepsilon\,\mathrm{sign}(H)$ ($H$ is real). This affects 34 of 1,572,864 bins on this grid. Noise level: SNR = 40 dB ($\sigma=0.00503$; realised 40.007 dB).

| | PSNR (dB) |
|---|---|
| blurred + noisy input | 24.81 |
| inverse filter, **no noise** | **81.26** (max abs. error $3.5\times10^{-4}$, caused only by the 34 floored bins) |
| inverse filter, SNR 40 dB (clipped to [0,1] for the metric only) | **4.52** (raw values in $[-163.0,\,162.1]$, error std 33.0) |

Without noise the inverse filter is exact up to round-off, apart from the floored bins. With noise of only 1.3 grey levels the result is pure garbage (Fig. 6.4).

![inverse spectra](../outputs/P6/6_2_inverse_spectra.png)
*Fig. 6.3 — (a) $\log_{10}|G|$ (luma, noisy blurred image) with the predicted zero lines (red, one half). (b) $\log_{10}|\hat F|$ of the **raw** inverse estimate over its full range $[-1.1,\,6.8]$, with no display clipping: bright lines appear exactly where $G$ has dark stripes. (c) Zoom: yellow dots = sampled DFT bins nearest the predicted zeros (one half); red dashes = theoretical lines (other half); cyan squares = bins with $|H|<10^{-4}$. (d) Spectra averaged along the stripe direction as functions of $s$: $\log|\hat F|$ spikes at every $s=m/L$ (grey lines spaced $1/L=0.0476$), exactly where $\log|H|$ has its notches and $\log|G|$ falls to the noise floor. (e) $|N/H|$ vs $|H|$ follows $\sqrt{E|N|^2}/|H|$.*

![inverse images](../outputs/P6/6_2_inverse_images.png)
*Fig. 6.4 — Input; noise-free inverse (81.3 dB); noisy inverse (display-clipped, 4.5 dB); error of the noisy inverse on a linear ±3σ scale: a superposition of gratings whose wave vectors point along θ, i.e. whose crests are perpendicular to the motion.*

**Where the noise is amplified.** $\hat F=(HF+N)/H=F+N/H$. White noise has $E|N(u,v)|^2=MN\sigma^2$ in every bin, so the error magnitude is ≈ $\sqrt{MN}\,\sigma/|H(u,v)|$ (Fig. 6.3e).
* On the 17,609 sampled bins nearest the zero lines, the median $|H|$ is 0.005 and the median $|\hat F|$ is 589. Elsewhere the medians are 0.031 and 138, while the true median $|F|$ is ≈ 26 in both sets.
* The error energy is extremely concentrated. Bins with $|H|<10^{-4}$ are **0.20 %** of the spectrum but carry **99.5 %** of $\sum|N/H|^2$; the 34 floored bins alone carry 47.8 %.
* These bins lie along the zero lines (cyan in Fig. 6.3c), immediately next to the "nearest" yellow bins. Some also lie near the Nyquist corners, where aliasing of the discrete PSF creates extra near-zeros (the curved bright arcs in Fig. 6.3b; the floored bins are at $|\mathbf f|\ge0.24$).
* By distance to the theoretical lines: 46 % of the error energy lies within $0.1/L$ of a line (19 % of bins) and 76 % within $0.25/L$.

**Connection to the zero spacing.** The zeros repeat every $1/L$ along the motion coordinate, so the amplified noise is concentrated on parallel lines $s=m/L$, all perpendicular to the motion. In space this is a sum of gratings with wave vector $(m/L)\mathbf u$, i.e. periods $L/m$ pixels along the motion direction — exactly the oriented striping in the error image of Fig. 6.4. A longer blur gives more, denser zero lines (here 28 inside the Nyquist square), so more of the spectrum is close to a zero and the inverse filter degrades faster.

**In one sentence:** because $\hat F-F=N/H$ and the noise $N(u,v)$ is a nonzero random quantity whose size does not depend on $H$, $|N(u,v)|/|H(u,v)|\to\infty$ as $|H(u,v)|\to0$, so any nonzero noise, however small, can become arbitrarily large near the OTF zeros.

## 6.3 Wiener deconvolution

**Derivation.** Per frequency, $G=HF+N$, with $F,N$ zero-mean and uncorrelated, $E|F|^2=S_{ff}$, $E|N|^2=S_{nn}$. We seek the linear estimate $\hat F=WG$ minimising $E|F-WG|^2$:

$$
E|F-WG|^2=S_{ff}-2\,\mathrm{Re}\{WHS_{ff}\}+|W|^2(|H|^2S_{ff}+S_{nn}).
$$

Setting the derivative with respect to $W^*$ to zero (equivalently the orthogonality principle $E[(F-WG)G^*]=0$) gives

$$
W=\frac{H^*S_{ff}}{|H|^2S_{ff}+S_{nn}}=\frac{H^*}{|H|^2+S_{nn}/S_{ff}}.
$$

The spectra are unknown, so their ratio is replaced by a constant $K$:

$$
\hat F(u,v)=\frac{H^*(u,v)\,G(u,v)}{|H(u,v)|^2+K}.
$$

This is also the minimiser of the Tikhonov functional $\|g-h*f\|^2+K\|f\|^2$.
* Where $|H|^2\gg K$ it is the inverse filter $1/H$.
* Where $|H|^2\ll K$ it is $H^*/K\to0$, suppressing the bins where the signal is buried in noise.

So it never divides by a near-zero.

**Image scaling and the meaning of $K$.** Images are scaled to $[0,1]$ and the DFT is unnormalised, so $E|N|^2=MN\sigma^2$ and, by Parseval, $\overline{|F|^2}=MN\,\overline{f^2}$.
* $K$ is therefore a dimensionless **constant noise-to-signal power ratio**, $S_{nn}/S_{ff}$.
* If the image spectrum were white, the matching value would be $K_{\rm white}=\sigma^2/\overline{f^2}=10^{-\mathrm{SNR}/10}$ (with the mean removed: $\sigma^2/\operatorname{var}f$).
* With another intensity scaling (e.g. $[0,255]$), $S_{ff}$ changes and so does the meaning of a given $K$.

**Sweep.** $L=21$, $\theta=30^\circ$, SNR $\in\{50,40,30,20\}$ dB. $K$ takes 43 values `logspace(-7, 0)` (6 per decade), and the optimum is refined by golden-section search in $\log_{10}K$. PSNR is computed against the clean image (data range 1, clipped to $[0,1]$ for the metric only). SSIM is our from-scratch implementation (identical to skimage's Gaussian-weights version).

| SNR (dB) | σ | PSNR in | SSIM in | **K_opt** | **PSNR(K_opt)** | SSIM(K_opt) | $K_{\rm white}=10^{-\rm SNR/10}$ | PSNR($K_{\rm white}$) | $K_{\rm opt}/K_{\rm white}$ |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 0.00159 | 24.84 | 0.616 | **1.31e-3** | **31.09** | 0.816 | 1e-5 | 20.35 | 131 |
| 40 | 0.00503 | 24.81 | 0.606 | **6.80e-3** | **28.40** | 0.713 | 1e-4 | 17.27 | 68 |
| 30 | 0.01589 | 24.53 | 0.533 | **2.59e-2** | **26.05** | 0.578 | 1e-3 | 16.02 | 26 |
| 20 | 0.05025 | 22.49 | 0.278 | **6.59e-2** | **23.11** | 0.386 | 1e-2 | 17.22 | 6.6 |

The optimum is reproducible. Over 3 independent noise draws per level, the std of $\log_{10}K_{\rm opt}$ is < 0.001 and PSNR varies by ≤ 0.01 dB.

![Wiener sweep](../outputs/P6/6_3_wiener_sweep.png)
*Fig. 6.5 — Left: PSNR vs $K$ for the four noise levels (dots = optimum, dotted = $K_{\rm white}$, dashed = blurred input). Every curve falls steeply to the left (inverse-filter failure, down to ≈ 5 dB) and to the right (under-deconvolution). Right: $K_{\rm opt}$ vs SNR, compared with $\sigma^2/\overline{f^2}$ and $\sigma^2/\operatorname{var}f$.*

**How the optimum moves with noise.**
* $K_{\rm opt}$ increases monotonically with the noise level. The fit $\log_{10}K_{\rm opt}=0.036-0.0569\,\mathrm{SNR_{dB}}$ gives a factor **×3.70 per 10 dB**, i.e. $\log_{10}K_{\rm opt}=0.036+0.569\log_{10}K_{\rm white}$. The white-spectrum ratio changes ×10 per 10 dB.
* $K_{\rm opt}$ is much larger than $K_{\rm white}$ (131× at 50 dB, falling to 6.6× at 20 dB), because natural images are far from white. Their power falls roughly as $|\mathbf f|^{-2}$, so at the mid/high frequencies where $|H|$ is small, the actual $S_{nn}/S_{ff}$ is orders of magnitude above the spectrum-averaged value. Plugging in $K_{\rm white}$ under-regularises badly: 16–20 dB, worse than the blurred input.
* **Rough argument for the slope.** A bin is worth inverting when $|H|^2|F|^2\gtrsim MN\sigma^2$. With $|H|^2\sim(\pi Ls)^{-2}$ and $|F|^2\sim s^{-2}$, the crossover frequency is $s_c\propto\sigma^{-1/2}$, and the matching threshold $K\approx|H(s_c)|^2\propto s_c^{-2}\propto\sigma$. That predicts ≈ ×3.2 per 10 dB, close to the measured ×3.7.

![Wiener panels](../outputs/P6/6_3_wiener_panels.png)
*Fig. 6.6 — SNR 30 dB, with a 256² crop.*

| setting (SNR 30 dB) | PSNR | SSIM |
|---|---|---|
| input | 24.53 | 0.533 |
| $K=10^{-7}$ (≈ inverse filter): noise explosion | 5.02 | 0.005 |
| $K=10^{-3}$ (too small): strong amplified noise | 16.02 | 0.117 |
| **$K_{\rm opt}=2.59\times10^{-2}$** | **26.05** | 0.578 |
| $K=0.25$ (too large): residual motion blur | 18.90 | 0.626 |
| $K=1$ (under-deconvolved) | 11.82 | 0.487 |

Two notes on large $K$:
* The scalar filter's DC gain is $1/(1+K)$, so a large $K$ also darkens the image ($K=1$ halves the brightness). This costs PSNR even though some structure is kept.
* SSIM favours smoother results than PSNR does: the over-regularised $K=0.25$ has a higher SSIM than $K_{\rm opt}$.

## 6.4 Estimating the blur, then removing it

### Blind estimator (operates on the image only)

1. **Spectrum.** Convert to grey (luma) and take the log of the Welch-averaged power spectrum: 512² tiles, 2-D Hann window, 50 % overlap (15 tiles for the validation image). The window removes the strong "+" artefact of the non-periodic image borders, and averaging suppresses speckle. The resolution is $1/512$ cycles/pixel, so lengths up to ≈ 80 px can be measured.
2. **Detrending.** Subtract the radially averaged log spectrum. This removes the isotropic $1/|\mathbf f|^\alpha$ fall-off but keeps directional structure. Then clip to the 1–99 % range (removing JPEG block peaks and outliers) and keep the annulus $2/512\le|\mathbf f|\le0.45$.
3. **Direction.** For each candidate motion direction $\varphi\in[0^\circ,180^\circ)$ (0.5° steps, refined to 0.05°), project the processed spectrum along lines $s_\varphi=f_x\cos\varphi+f_y\sin\varphi=\text{const}$. These lines are *parallel to the stripes*, i.e. perpendicular to $\varphi$. The projection is a Radon-type sum built from a coordinate rotation and `np.bincount`. Only at the true direction do all the dark stripes stack up, so the estimate is the $\varphi$ that maximises the count-weighted variance of the projection profile (ignoring $|s|<3/512$ to exclude ridges through the origin).
4. **Length.**
   * Run a coarse comb search on the symmetrised profile $q(s)$ for the $L$ that maximises the mean second difference $\tfrac12[q(\tfrac{m-1/2}{L})+q(\tfrac{m+1/2}{L})]-q(\tfrac mL)$.
   * Locate each minimum (dark stripe) with parabolic sub-bin interpolation, keeping only stripes at least 20 % as deep as the deepest; fainter ones sit in the noise floor.
   * Fit $s_m=m\Delta$ by least squares through the origin, giving $L=1/\Delta$.
5. **Cross-check.** The power cepstrum (IFFT of the log spectrum) has a negative peak at distance $L$ along the motion direction.
6. **Noise level and $K$.**
   * On the dark stripes the blur has removed essentially all signal, so the Welch power there *is* the noise floor: $E|\mathrm{DFT}(n\,w)|^2=\sigma^2\sum w^2$.
   * $\hat\sigma$ is the median power on the bins of the stripes $m=1,2$, per colour channel.
   * $K$ then follows the 6.3 calibration: $\log_{10}K=0.036+0.569\log_{10}(\hat\sigma^2/\overline{g^2})$.
   * The classical Haar-HH MAD estimator fails on JPEG images, which remove the finest-scale noise.
7. **Deconvolution.** Build the PSF from $(\hat\theta,\hat L)$ exactly as in 6.1. Extend the image symmetrically by $\lceil3\hat L\rceil$ pixels, apply Wiener per RGB channel, and crop. Plain circular deconvolution rings at the borders of a non-periodic real photo (shown below).

**Why the dark stripes are perpendicular to the motion.**
* $|G|\approx|H|\,|F|$ (plus noise), and by 6.1 $H$ depends only on $s=\mathbf u\cdot\mathbf f$. It is therefore constant along every line perpendicular to $\mathbf u$, and its zeros are whole lines $s=m/L$ perpendicular to $\mathbf u$.
* Physically, the blur averages only along $\mathbf u$:
  * A grating whose wave vector is perpendicular to $\mathbf u$ is constant along the motion and passes unchanged ($s=0$, gain 1).
  * A grating that completes exactly $m$ periods over the blur length $L$ along $\mathbf u$ averages to zero, whatever its component across the motion.
* Natural images have broadband spectra, so these zero lines show up as dark stripes in $\log|G|$. Their spacing $1/L$, measured *across* the stripes (along $\mathbf u$), gives the blur length.

### Validation of the blind pipeline on a synthetic "photo" (ground truth known)

The test image is built to resemble a real capture and to avoid the "inverse crime":
1. Blur the **full-resolution** reference with $L=34$ px at $\theta=-25^\circ$.
2. Downsample by a 2×2 block mean. The blur is now ≈ 17 px at working resolution, but not an exact copy of the estimator's discrete PSF.
3. Crop 40 px from each side, so the image is not periodic.
4. Add Gaussian noise at SNR 35 dB ($\sigma=0.00883$).
5. Quantise to 8 bits, which clips to $[0,1]$; 8.5 % of pixels saturate, mostly sky.
6. Do a JPEG round trip at quality 90.

None of these parameters are given to the estimator.

| quantity | value |
|---|---|
| true θ / L | −25.0° / 17 px |
| **estimated θ** | **−24.70°** (error 0.30°); direction score peak/median 4.4 |
| **estimated L** (LSQ over 3 clear stripes) | **17.21 px** (error +0.21 px), Δ = 0.05810 cycles/px |
| L from comb search / cepstrum | 17.08 / 17.60 px |
| noise σ: true / stripe floor / Haar MAD | 0.00883 / **0.00799** / 0.00291 |
| **K** (rule) | **9.97e-3** |
| PSNR input → deblurred (estimated PSF, rule K) | 25.67 → **27.72 dB**; SSIM 0.612 → 0.688 |
| best possible K with the estimated PSF / with the true PSF | 1.44e-2 → 27.87 dB / 1.44e-2 → 27.87 dB |
| PSNR for K × {1/100, 1/10, 1, 10, 100} | 14.74, 21.96, **27.72**, 23.97, 11.97 |
| 35-px border band: circular vs symmetric pad | 17.37 vs 26.48 dB |

Additional synthetic cases (same realistic pipeline; estimator only):

| θ true | L true | SNR (dB) | θ est | \|Δθ\| | L est | L err | L comb | L cepstrum |
|---|---|---|---|---|---|---|---|---|
| 0° | 9 | 40 | −0.20° | 0.20° | 9.03 | +0.03 | 8.74 | 8.00 |
| 60° | 25 | 30 | 60.20° | 0.20° | 24.84 | −0.16 | 25.60 | 24.20 |
| −80° | 33 | 35 | −80.25° | 0.25° | 32.30 | −0.70 | 32.58 | 32.50 |
| −45° | 12 | 40 | −44.90° | 0.10° | 12.17 | +0.17 | 12.28 | 12.70 |
| 30° | 21 | 25 | 29.70° | 0.30° | 21.06 | +0.06 | 20.92 | 21.85 |

* Across all six cases the direction is within 0.3° and the length within 0.7 px (≤ 4 %). The PSF-sensitivity numbers below show this is well inside the tolerance of the deconvolution.
* With the estimated PSF the best achievable PSNR equals that of the true PSF (27.87 dB), and the noise-based $K$ rule comes within 0.15 dB of that best.
* The cepstrum is a coarser cross-check: its quefrency grid is integer-spaced and its minimum is broad.

![validation spectrum](../outputs/P6/6_4_validation_spectrum.png)
*Fig. 6.7 — Blind estimation on the validation image. (a) Log Welch spectrum and (b) its detrended version, with the estimated stripes $s=m/\hat L$ (red, one half), the estimated motion direction (cyan arrow, perpendicular to the stripes) and the stripe spacing $\Delta=1/\hat L$ (yellow). (c) Direction score, with a sharp peak at the true direction. (d) Profile across the stripes with the located minima; red = $m/\hat L$, green = $m/L_{\rm true}$. (e) Cepstrum along the motion direction.*

![validation deblur](../outputs/P6/6_4_validation_deblur.png)
*Fig. 6.8 — Blind Wiener result with the estimated PSF and rule K, plus crops for K × {1/100, 1/10, 10, 100}: too small gives amplified noise and ringing along the motion; too large gives residual blur.*

![extra case](../outputs/P6/6_4_extra_case1_spectrum.png)
*Fig. 6.9 — The same analysis for a horizontal blur (θ = 0°, L = 9): vertical stripes, $\hat L=9.03$.*

### The real motion-blurred photo

Code: [`code/p6_real.py`](../code/p6_real.py). It reuses the functions of `p6.py` unchanged, loading their definitions through `p6lib.py` so that none of the controlled experiments are re-run. The photo is `data/my_motion_blur.jpg` (640 × 427 RGB). Its EXIF block contains only a copyright field crediting Harry Fisch, plus Photoshop/Adobe segments; it records no camera make, model or exposure. The scene is a monk in a red robe running across a dim hall, photographed with a slow shutter: the background is smeared horizontally, and the subject moves on her own. Being only 427 px tall, the photo is processed at full resolution, and the Welch tiles are 256 px instead of 512 px. No PSNR or SSIM is possible, so everything below is judged qualitatively, helped by no-reference diagnostics.

**Table — 6.4 real photo: provenance and basic statistics**

| item | value |
|---|---|
| file | data/my_motion_blur.jpg |
| size (W x H) | 640 x 427 |
| EXIF tags present | Copyright: CopyRight por Harry Fisch |
| Photoshop/Adobe segments | yes |
| camera make / model / exposure in EXIF | not present |
| pixels with a channel >= 0.98 (clipped) | 0.000 % |
| pixels with luma <= 0.02 (crushed blacks) | 8.45 % |


#### Step 1 — the validated blind pipeline, unchanged

**Table — 6.4 real photo: blind estimate with the validated pipeline (tile 256)**

| quantity | value |
|---|---|
| theta_est | 2.3 |
| L_est | 6.9654 |
| L_comb | 7.32 |
| L_cepstrum | 42 |
| Delta_est | 0.1436 |
| n_minima | 2 |
| direction_confidence | 3.5724 |
| welch_tile | 256 |
| welch_ntiles | 8 |
| sigma_hat_stripe_floor | 0.0143 |
| stripe_bins | 790 |
| sigma_hat_haarMAD | 0.0029 |
| nsr_hat | 0.0022 |
| K_rule | 0.0331 |
| pad | 21 |
| frac_saturated | 3.659e-06 |
| runtime_s | 4.8544 |
| validation direction-confidence range (6 synthetic cases) | 4.3 - 15.5 |


![real spectrum](../outputs/P6/6_4_real_spectrum.png)
*Fig. 6.12 — Real photo: log Welch spectrum and its detrended version with the estimated stripes $s=m/\hat L$ (red), motion direction (cyan) and stripe spacing (yellow); direction score; profile across the stripes; cepstrum.*

![real deblur](../outputs/P6/6_4_real_deblur.png)
*Fig. 6.13 — Blind Wiener deconvolution with the pipeline's own estimate ($\hat\theta=2.3^\circ$, $\hat L=6.97$ px, $K=K_{\rm rule}=3.3\times10^{-2}$), with crops for $K\times\{1/100,1/10,10,100\}$.*

**Estimates.** $\hat\theta=$ **2.3°** (motion almost horizontal), $\hat L=$ **6.97 px** (from 2 stripes; comb 7.32 px), cepstrum 42 px, $\hat\sigma=0.0143$ from the stripe floor, giving $K_{\rm rule}=$ **3.3 × 10⁻²**.

**Reliability.**
* The direction is trustworthy:
  * it is stable across Welch tile sizes (2.3° / 3.4°);
  * it agrees with the local map below;
  * it agrees with the obvious horizontal streaks.
* The length is **not** trustworthy:
  * The direction-confidence score is 3.57, below the 4.3–15.5 range seen in all six validation cases.
  * Only two weak minima were found, and the projection profile across the motion direction shows **no periodic dark stripes** (Fig. 6.12d).
  * The stripe spacing, the comb and the cepstrum disagree by a factor of 6: 7 px against 42 px.

The spectrum does show strong *anisotropy* — a bright band of low horizontal frequencies, i.e. horizontal blur — but not the evenly spaced zero lines of a uniform box PSF.

**Table — 6.4 real photo: estimator ablation over the Welch tile size**

| tile | # tiles | theta (deg) | L stripes LSQ | L comb | L cepstrum | direction confidence | # stripes used |
|---|---|---|---|---|---|---|---|
| 128 | 45 | 3.4 | 7.68 | 7.68 | 18.05 | 2.8397 | 1 |
| 256 | 8 | 2.3 | 6.9654 | 7.32 | 42 | 3.5724 | 2 |


#### Step 2 — is the blur spatially invariant? Local estimates on 128 × 128 tiles

![blur map](../outputs/P6/6_4_real_blurmap.png)
*Fig. 6.14 — Local blind estimates (128-px tiles, stride 64). Segment = estimated direction, colour = confidence; white contour = the red robe. Right: confidence against direction for background and subject tiles.*

**Table — 6.4 real photo: local blind estimates on 128 x 128 tiles (stride 64)**

| tiles | # | mean theta (deg, axial) | circular spread (deg) | median L (px) | median confidence | # tiles with confidence in the validated range |
|---|---|---|---|---|---|---|
| background tiles (< 5 % robe) | 26 | 1.9024 | 12.8399 | 8.0558 | 2.5188 | 0 |
| subject tiles (> 30 % robe) | 8 | 29.7252 | 50.2266 | 9.4185 | 2.1729 | 0 |
| all tiles | 45 | 2.6226 | 19.8534 | 8.4421 | 2.5636 | 0 |


* **Background tiles** agree on an almost horizontal motion: mean 1.9°, circular spread 12.8°.
* **Subject tiles** scatter over ±90° (spread 50°): the monk moves differently from the camera.
* **No tile** reaches the validated confidence range anywhere in the frame. The missing stripes are therefore not a local effect.

#### Step 3 — independent length evidence: ramps across vertical edges

A horizontal box blur of length $L$ turns a vertical step into a linear ramp whose 10–90 % rise is $0.8L$. The ramps were measured on the white boards of the background, using row-averaged horizontal profiles.

![edges](../outputs/P6/6_4_real_edges.png)
*Fig. 6.15 — Edge windows and their normalised horizontal profiles.*

**Table — 6.4 real photo: 10-90 % rise widths across vertical edges (box blur => width = 0.8 L)**

| edge | rows | columns | contrast | 10-90 % width (px) | implied box L = width/0.8 (px) |
|---|---|---|---|---|---|
| E1 right white board, left edge (smear side) | 108-127 | 530-565 | 0.3028 | 24.7111 | 30.8889 |
| E2 right white board, inner sharp edge | 108-127 | 576-599 | 0.2054 | 11.687 | 14.6088 |
| E3 left board, left edge (smear side) | 88-99 | 96-127 | 0.1648 | 18.6256 | 23.282 |
| E4 left board, right edge (sharp side) | 88-99 | 120-139 | 0.2896 | 2.6977 | 3.3722 |
| E5 middle boards, edge (sharp side) | 96-111 | 470-499 | 0.367 | 3.3632 | 4.2039 |


* **Smear sides.** On the *smear* side of each board the rise takes 18.6–24.7 px, giving $L\approx23$–31 px, mean **$L_{\rm edge}=27.1$ px**.
* **Sharp sides.** The *opposite* sides of the same boards (E4, E5) rise in only **2.7–3.4 px**.
* **What a box blur would do.** Every edge would become a ramp of the same width, so the two sides of an object would look alike.
* **What the data show.** One sharp edge and one long ramp mean the PSF is a **sharp component plus a long smear**, $h=a\,\delta+(1-a)\,\mathrm{box}_L$. The camera (or a flash) held the scene still for part of the exposure, and it moved for the rest: **non-uniform velocity**.

This also explains **why the spectrum has no dark stripes**:

$$H(s)=a+(1-a)\,\mathrm{sinc}(Ls)\;\ge\;a-0.2172\,(1-a)\;>\;0\quad\text{for } a>0.178,$$

so a sharp fraction of just 18 % or more removes **every** zero of the OTF. The zero-spacing estimator then has nothing to measure, and the short $\hat L\approx7$ px it reports is fitted to weak ripples, not to zeros. The cepstrum (42 px) responds to the long smear and the ramps (27 px) measure it directly.

#### Step 4 — deblurring ablations (PSF length, PSF shape, $K$, padding)

All runs use $\hat\theta=2.3^\circ$ and symmetric padding of 64 px. With no reference, each output is scored by four no-reference diagnostics:
1. **Gradient anisotropy** $E|\partial_x I|^2/E|\partial_y I|^2$ on the background (subject box excluded). Horizontal blur suppresses horizontal gradients: the photo has **0.112**, while the unblurred reference scene of Problems 5/6 has **0.837**.
2. **Noise gain**, the Haar-HH σ of the output divided by that of the input.
3. **Overshoot**, the % of pixels pushed outside [0, 1], which measures ringing.
4. **Re-blur RMS** $\|h*\hat f-g\|$, i.e. how well the assumed PSF explains the data.

**Table — 6.4 real photo: deblurring ablation (theta = 2.30 deg, symmetric pad 64 px). No-reference diagnostics: gradient anisotropy E\|dI/dx\|^2 / E\|dI/dy\|^2 on the background (input 0.112; unblurred reference scene 0.837), noise gain = Haar-HH sigma(out)/sigma(in), % pixels pushed outside [0,1] (ringing/overshoot), re-blur RMS \|h\*f - g\|**

| PSF | L (px) | K | gradient anisotropy (background) | noise gain | % out of range | re-blur RMS |
|---|---|---|---|---|---|---|
| box, blind estimate | 7.0 | 3.3e-03 | 1.3717 | 6.6724 | 3.2749 | 0.0049 |
| box, blind estimate | 7.0 | 3.3e-02 | 0.2946 | 1.9287 | 0.9035 | 0.0131 |
| box, blind estimate | 7.0 | 3.3e-01 | 0.0604 | 0.562 | 0.0929 | 0.0781 |
| box, L from edge ramps | 27.1 | 3.3e-03 | 0.3243 | 6.8298 | 11.378 | 0.0177 |
| box, L from edge ramps | 27.1 | 3.3e-02 | 0.0874 | 1.4054 | 3.1241 | 0.0255 |
| box, L from edge ramps | 27.1 | 3.3e-01 | 0.0284 | 0.2508 | 0.0983 | 0.0842 |
| box, L from cepstrum | 42.0 | 3.3e-03 | 0.1758 | 6.3018 | 16.3306 | 0.0234 |
| box, L from cepstrum | 42.0 | 3.3e-02 | 0.0624 | 1.316 | 4.6851 | 0.0324 |
| box, L from cepstrum | 42.0 | 3.3e-01 | 0.0261 | 0.2062 | 0.19 | 0.0889 |
| sharp + smear: 0.2 delta + 0.8 box(L_edge) | 27.1 | 3.3e-03 | 0.3689 | 4.1196 | 8.2464 | 0.0085 |
| sharp + smear: 0.2 delta + 0.8 box(L_edge) | 27.1 | 3.3e-02 | 0.2446 | 2.4544 | 2.5705 | 0.0201 |
| sharp + smear: 0.2 delta + 0.8 box(L_edge) | 27.1 | 3.3e-01 | 0.0642 | 0.5185 | 0.036 | 0.0827 |
| sharp + smear: 0.4 delta + 0.6 box(L_edge) | 27.1 | 3.3e-03 | 0.2466 | 2.2486 | 2.6985 | 0.0013 |
| sharp + smear: 0.4 delta + 0.6 box(L_edge) | 27.1 | 3.3e-02 | 0.2156 | 1.9354 | 1.5071 | 0.0117 |
| sharp + smear: 0.4 delta + 0.6 box(L_edge) | 27.1 | 3.3e-01 | 0.1099 | 0.8027 | 0.0035 | 0.0803 |
| sharp + smear: 0.6 delta + 0.4 box(L_edge) | 27.1 | 3.3e-03 | 0.1753 | 1.5763 | 0.704 | 0.0011 |
| sharp + smear: 0.6 delta + 0.4 box(L_edge) | 27.1 | 3.3e-02 | 0.1672 | 1.4655 | 0.5396 | 0.0103 |
| sharp + smear: 0.6 delta + 0.4 box(L_edge) | 27.1 | 3.3e-01 | 0.1242 | 0.8615 | 0.006 | 0.0785 |


![PSF ablation](../outputs/P6/6_4_real_psf_ablation.png)
*Fig. 6.16 — Wiener deconvolution under different PSF hypotheses ($K=K_{\rm rule}$): input; box with the blind $\hat L=7$; box with $L_{\rm edge}=27.1$; box with the cepstral 42 px; sharp + smear with $a=0.2,0.4,0.6$ — on the background boards, the subject and the left boards.*

![K and padding](../outputs/P6/6_4_real_K_pad.png)
*Fig. 6.17 — Sharp + smear PSF ($a=0.4$, $L=27.1$). Top: $K=K_{\rm rule}\times\{1/10,1,10\}$. Bottom: circular vs symmetric-padded borders, output − input (added detail and ringing), and the subject crop.*

**Table — 6.4 real photo: border handling for the sharp+smear PSF (K = K_rule)**

| variant | % out of range in 40-px border band |
|---|---|
| circular | 2.1374 |
| symmetric pad 64 | 0.8625 |


**Findings.**
* **Box, blind $\hat L=7$.** It sharpens fine horizontal texture and raises the anisotropy from 0.112 to 0.29 at $K_{\rm rule}$, but the long smears are untouched. At $K_{\rm rule}/10$ the anisotropy jumps to 1.37 only because noise is amplified 6.7× — a reminder that a "sharper" no-reference score can just be noise.
* **Box, $L$ = 27 or 42 px (the "right" smear length, wrong shape).** These are the worst: **ghost edges** (double copies of the board edges ≈ $L$ px apart), coloured fringes and ringing. 3.1–4.7 % of the pixels overshoot [0, 1] at $K_{\rm rule}$, and 11–16 % at $K_{\rm rule}/10$. The re-blur residual is the largest of all hypotheses (0.026–0.032), so the box model does not explain the data. A box PSF has zeros at $m/L$ where the data have none: the Wiener filter boosts those frequencies, creating echoes at multiples of $L$ along the motion.
* **Sharp + smear.** It gives the cleanest result and the smallest re-blur residual (0.010–0.020 at $K_{\rm rule}$ for $a=0.6\ldots0.2$, against 0.026–0.032 for the long boxes), and the overshoot drops to 0.5–2.6 %.
  * $a=0.4$ is the best compromise: some smear is compacted and the anisotropy rises to 0.216 with little ringing.
  * $a=0.2$ restores more (0.245) but rings more (2.6 %).
  * $a=0.6$ is safe but weak (0.167).
* **$K$.** $K_{\rm rule}/10$ amplifies noise (noise gain 2.2–6.8). $10K_{\rm rule}$ under-deconvolves, and it even *lowers* the anisotropy below the input's because the regulariser smooths everything.
* **Padding.** Symmetric padding cuts the border overshoot from 1.9 % (circular) to 0.8 %.

**Reported result.** Motion direction $\theta=2.3^\circ$. Final PSF: $0.4\,\delta+0.6\,\mathrm{box}(L=27.1\ \mathrm{px})$ with $K=3.3\times10^{-2}$ (the blind rule). The purely blind box estimate is $\theta=2.3^\circ$, $L=6.97$ px, same $K$. The improvement is **modest**: the gradient anisotropy recovers from 0.112 to 0.22, far from the 0.84 of an unblurred scene, and the subject is not restored at all.

#### Visible artefacts and the model limitations behind them

1. **Ghost edges and halos around the white boards** (box PSFs, Fig. 6.16). The PSF is not a box. With non-uniform velocity (still + moving) the true OTF has no zeros, while the assumed box OTF has zeros every $1/L$. The Wiener filter amplifies exactly those frequencies, which appear as echoes at multiples of $L$.
2. **The monk is not deblurred**, and she gets streaky (Fig. 6.17 bottom right). Her own motion differs from the camera's: the local directions on her tiles scatter over ±90°. A single shift-invariant PSF cannot describe both the panned background and an independently moving subject. **The linear shift-invariant model is violated.**
3. **Residual ripples near the brightest boards and window panels.** Near-saturated, tone-mapped highlights (Photoshop processing) violate linearity, as in the clipped-highlight demonstration of Fig. 6.10.
4. **Border streaks** with circular deconvolution. The scene outside the frame is unknown; symmetric padding helps but does not remove them.

### Model failures (demonstrated on the validation image and the controlled set-up)

![failure modes](../outputs/P6/6_4_failure_modes.png)
*Fig. 6.10 — Top: deconvolution with the true PSF; with $L$ overestimated by 40 %; with $\theta$ off by 10°; and the blind estimate. Bottom: highlights clipped by a saturated sensor violate linearity.*

![validation diagnostics](../outputs/P6/6_4_validation_diagnostics.png)
*Fig. 6.11 — Border handling: circular deconvolution of a non-periodic photo produces strong ringing frames; symmetric padding removes most but not all of it. Also shown: the re-blur residual $|h*\hat f-g|$ and the saturation map.*

1. **Wrong PSF parameters → ringing and residual blur.** With $K$ fixed at the best value for the true PSF, interior PSNR is 27.96 dB with the true PSF (input 25.56 dB). It changes as follows:
   * $L$ error −10 % / +10 %: 27.30 / 27.42 dB; ±20 %: 25.89 / 26.01 dB; +40 %: 23.76 dB.
   * $\theta$ error 2° / 5° / 10°: 27.80 / 27.04 / 25.35 dB.

   A wrong $L$ puts the filter's large gains (near its own zeros $m/\hat L$) at frequencies where the data have no near-zero, which produces echoes and ringing along the motion direction. A wrong $\theta$ leaves blur across the assumed direction and creates oblique streaks. Our blind errors (≤ 0.3°, ≤ 0.7 px) are far inside the flat part of these curves.
2. **Clipped highlights (non-linearity).** Set-up: a ×2 brighter scene, $L=21$, $\theta=30^\circ$, SNR 40 dB, the known PSF and $K=6.8\times10^{-3}$; 26.8 % of the blurred pixels saturate. Clipping makes $g\ne h*f+n$: near saturated areas the data are *missing* energy, so the deconvolution produces dark halos and echoes along the motion direction next to the white roof. In the band within ≈ L px of saturated regions, RMSE rises from 0.101 (unclipped) to 0.167 (clipped), and the most negative value goes from −0.17 to −0.53. This is the typical failure around lamps, specular reflections and sky in real photos.
3. **Boundaries.** The out-of-frame scene contributed to the blurred border pixels but is unknown, and the circular model pretends the image wraps around. In the 35-px border band, circular deconvolution gives 17.4 dB vs 26.5 dB with symmetric padding (interior 27.74 vs 27.92 dB). Mirroring flips an oblique PSF ($-25^\circ\to+25^\circ$), so some streaks remain at the left edge.
4. **Further limitations of a linear, shift-invariant motion model in real photos** (several are observed in the real photo above):
   * camera rotation (roll) makes the blur length and direction vary across the frame;
   * a non-uniform velocity or curved shake path gives a non-box, non-straight PSF whose zeros are not evenly spaced lines;
   * independently moving subjects, occlusion boundaries and depth-dependent parallax break shift invariance;
   * in-camera tone curves, demosaicing and JPEG make the noise non-white and the imaging non-linear.


---

# Problem 7 — Lens distortion (10 marks)

The marks table on page 1 of the assignment PDF lists **Problem 7: Lens distortion (10 marks)**, but the PDF has no statement for it: the document ends with the Problem 6 deliverables on page 10. Without the instructor's specification we have not invented a task. Once the statement is obtained, it will be solved with the same conventions as Problems 1–6 (from-scratch NumPy, every number measured on this machine).


---

# Appendix A — Requirement checklist

Every requirement of the assignment PDF, and where this report answers it. "✓" = answered with code and numbers from this machine.

| # | requirement (assignment text, abridged) | where | status |
|---|---|---|---|
| G1 | State CPU, RAM and NumPy version | front matter, machine table | ✓ |
| G2 | From scratch: no `scipy.ndimage`/`scipy.signal`/`cv2`/`skimage` for implemented operations; libraries only to check | front matter; `code/common.py` | ✓ |
| 1.1 | DFT matrix $W_N$ from scratch, $F=W_NfW_N^T$, max abs error vs `numpy.fft.fft2` (table) | §1.1 | ✓ |
| 1.1a | Derive $F(u,v)=F^*(-u,-v)$; state the redundant region; why viewers show the full spectrum | §1.1a | ✓ |
| 1.1b | Verify the shift and circular-convolution theorems on the test image; quantitative tables | §1.1b | ✓ |
| 1.1c | Synthetic ≥ 3 sinusoids with recorded ground truth; recover $u,v,A,\phi$ from peaks; derive $\Delta f$ and its origin | §1.1c | ✓ |
| 1.2 | Dated analytical prediction (phase of image + magnitude of white noise) before running code | §1.2, `predictions/` | ✓ |
| 1.2a | Flat-magnitude reconstruction; why it isolates phase better than magnitude swapping; reconcile with prediction | §1.2a | ✓ |
| 1.2b | Zero-phase reconstruction; structure explained by symmetry | §1.2b | ✓ |
| 1.3a | Visual evidence of wrap-around; derive minimal padding $(N_{x,pad},N_{y,pad})$ | §1.3 | ✓ |
| 1.3b | Memory factor, runtime increase; relation to `scipy.signal.fftconvolve` padding | §1.3b | ✓ |
| 2 | Synthesised step-edge image $A=50$, $B=200$, side 256; zero-padded $P=2N$ pipeline | §2 intro | ✓ |
| 2.1 | `make_filter(kind,P,D0,n,highpass)`; radial profiles of all six transfer functions | §2.1 | ✓ |
| 2.1a | $H$ at $D=D_0$ analytically and numerically; why same $D_0$ is unfair; matched $D_0'$ derived and used throughout | §2.1a | ✓ |
| 2.1b | Radii for α = 90, 95, 99, 99.5 %; why power concentrates; why high frequencies still matter | §2.1b | ✓ |
| 2.1c | Recover $n$, $D_0$ from two measurements; smallest $n$ with $H(2D_0)\le1\%$; verify with `make_filter` | §2.1c | ✓ |
| 2.2 | Dated ringing prediction: $v=0$ slice argument, Si closed form, overshoot %, first-peak distance vs $D_0$, $P$; Gaussian case | §2.2, `predictions/` | ✓ |
| 2.2a | ILPF $D_0\in\{10,20,40,80\}$: measured vs predicted table; discrete-grid reconciliation; corner profile | §2.2a | ✓ |
| 2.2b | BLPF $n\in\{1,2,3,5,10,20\}$ overshoot table; $\lvert\min h\rvert/\max h$; why $n=1$ has no ringing; non-negative-kernel proof | §2.2b | ✓ |
| 2.2c | ILPF/BLPF(2)/GLPF($D_0'$) grid at the 2.1b radii; ≥ 2 ringing locations marked; sharpness–ringing trade-off | §2.2c | ✓ |
| 2.2d | Derive $\sigma_s$; compare with `scipy.ndimage.gaussian_filter` for $D_0\in\{10,40,160\}$; explain error growth | §2.2d | ✓ |
| 2.3a | σ = 20 noise (seed reported); PSNR vs $D_0$ (5–150) for three families on one plot; optimum table; explanation | §2.3a | ✓ (sweep also extended to 400) |
| 2.3b | Gaussian repair of text gaps; justify $D_0$; ideal filter at the same half-amplitude radius | §2.3b | ✓ |
| 2.3c | IHPF/BHPF(4)/GHPF means and the DC term; high-frequency emphasis; thresholded BHPF ridges | §2.3c | ✓ |
| 3.1 | Multiplicative model; why log turns it additive; why log before FT; what goes wrong in the log-magnitude spectrum | §3.1 | ✓ (with a numerical demo) |
| 3.2 | Homomorphic filter; sweep $\gamma_L,\gamma_H,D_0$ as image grid; flattening settings and halo settings identified | §3.2 | ✓ |
| 3.2 | Compare with global HE: local-contrast table (shadow vs bright region), which is better and why | §3.2 | ✓ |
| 4 | Report the chosen noise σ; synthetic step edges over a controlled NCR range (no single fixed image) | §4 intro, §4.3a | ✓ |
| 4.1 | Bilateral and classical Kuwahara from scratch | §4.1 | ✓ |
| 4.1a | Definition of matched smoothing strength, justified | §4.1a | ✓ |
| 4.1b | PSNR/SSIM vs ground truth; zoomed boundary crops | §4.1b | ✓ |
| 4.2a | Why hard arg-min gives blockiness, not blur/ringing | §4.2a | ✓ |
| 4.2b | One de-blocking modification; before/after crops at identical $N$; quantitative blockiness metric | §4.2b | ✓ (soft-Kuwahara) |
| 4.2c | Per-pixel add/mult/exp counts for classical, modified Kuwahara and bilateral; most expensive and why | §4.2c | ✓ (+ measured timings) |
| 4.3a–c | NCR sweep; edge-preservation curve with NCR* annotated; range-kernel explanation | §4.3 | ✓ |
| 5.1 | MMSE derivation of $W=S_{ff}/(S_{ff}+S_{nn})$; implementation in [0,1]; $S_{nn}$, $S_{ff}$ estimation and assumptions | §5.1.1–5.1.2 | ✓ |
| 5.1 | σ ∈ {5,10,20,40}, same noise for all methods, unclipped input; Wiener vs Gaussian/Butterworth vs bilateral; PSNR/SSIM; data range and SSIM implementation; parameters; oracle labels | §5.1.3 | ✓ |
| 5.1 | Shrinkage vs frequency and noise power; difference from fixed-cutoff LPF; Wiener need not win | §5.1.4–5.1.6 | ✓ |
| 5.2a | σ = 20 with 0.5 $S_{nn}$ and 2 $S_{nn}$: images, explanation, PSNR/SSIM | §5.2(a) | ✓ |
| 5.2b | Why a correct Wiener still blurs edges; what MMSE does not guarantee | §5.2(b) | ✓ |
| 5.2c | Real noisy photo: noise-power estimation, qualitative comparison (crops/residuals/spectra), departures from white/stationary/signal-independent noise; no PSNR/SSIM | §5.2(c) | ✓ (supplied photo + phone JPEG) |
| 6.1 | Continuous PSF derivation; discretisation and normalisation; boundary convention; SNR definition; unclipped noisy image; OTF sinc derivation; zero lines, $1/L$ spacing, perpendicularity | §6.1 | ✓ |
| 6.2 | $\hat F=G/H$ with stated floor; log-spectra of $G$ and inverse estimate with predicted zeros marked; noise amplification; one-sentence statement | §6.2 | ✓ |
| 6.3 | Scalar-$K$ Wiener derivation; scaling and meaning of $K$; log sweep; low-$K$ failure and high-$K$ under-deconvolution; $K_{\rm opt}$ at ≥ 3 noise levels | §6.3 | ✓ (4 levels) |
| 6.4 | Real blurred photo: θ, L from the log spectrum; spectrum with stripe spacing marked; why stripes ⟂ motion; PSF + Wiener; report θ, L, K; visible artefact tied to a model limitation; qualitative only | §6.4 | ✓ |
| 7 | Lens distortion (10 marks) | — | **No problem statement in the PDF** — cannot be answered |
