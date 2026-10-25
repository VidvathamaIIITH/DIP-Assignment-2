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

<!-- TABLE P6 "6.4 real photo: provenance" -->

#### Step 1 — the validated blind pipeline, unchanged

<!-- TABLE P6 "6.4 real photo: blind estimate" -->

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

<!-- TABLE P6 "6.4 real photo: estimator ablation" -->

#### Step 2 — is the blur spatially invariant? Local estimates on 128 × 128 tiles

![blur map](../outputs/P6/6_4_real_blurmap.png)
*Fig. 6.14 — Local blind estimates (128-px tiles, stride 64). Segment = estimated direction, colour = confidence; white contour = the red robe. Right: confidence against direction for background and subject tiles.*

<!-- TABLE P6 "6.4 real photo: local blind" -->

* **Background tiles** agree on an almost horizontal motion: mean 1.9°, circular spread 12.8°.
* **Subject tiles** scatter over ±90° (spread 50°): the monk moves differently from the camera.
* **No tile** reaches the validated confidence range anywhere in the frame. The missing stripes are therefore not a local effect.

#### Step 3 — independent length evidence: ramps across vertical edges

A horizontal box blur of length $L$ turns a vertical step into a linear ramp whose 10–90 % rise is $0.8L$. The ramps were measured on the white boards of the background, using row-averaged horizontal profiles.

![edges](../outputs/P6/6_4_real_edges.png)
*Fig. 6.15 — Edge windows and their normalised horizontal profiles.*

<!-- TABLE P6 "6.4 real photo: 10-90" -->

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

<!-- TABLE P6 "6.4 real photo: deblurring ablation" -->

![PSF ablation](../outputs/P6/6_4_real_psf_ablation.png)
*Fig. 6.16 — Wiener deconvolution under different PSF hypotheses ($K=K_{\rm rule}$): input; box with the blind $\hat L=7$; box with $L_{\rm edge}=27.1$; box with the cepstral 42 px; sharp + smear with $a=0.2,0.4,0.6$ — on the background boards, the subject and the left boards.*

![K and padding](../outputs/P6/6_4_real_K_pad.png)
*Fig. 6.17 — Sharp + smear PSF ($a=0.4$, $L=27.1$). Top: $K=K_{\rm rule}\times\{1/10,1,10\}$. Bottom: circular vs symmetric-padded borders, output − input (added detail and ringing), and the subject crop.*

<!-- TABLE P6 "6.4 real photo: border handling" -->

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
