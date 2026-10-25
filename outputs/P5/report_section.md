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

<!-- TABLE P5 "5.2(c) supplied noisy photo: provenance" -->

#### Photo A: estimating the noise power

The noise power is estimated from the finest **diagonal Haar detail**, $HH=(a-b-c+d)/2$ over 2 × 2 blocks. For white noise it has variance $\sigma^2$, and it is almost blind to smooth image content. The robust estimate is $\hat\sigma=\mathrm{median}|HH|/0.6745=$ **20.01** grey levels, and the RMS version gives 20.66. Detrended 32 × 32 block statistics are biased upward by texture: the median is 25.40, because no block of a natural image is perfectly flat. The white-noise Wiener filter therefore uses $S_{nn}=\hat\sigma^2$ with $\hat\sigma = 20.01/255$.

<!-- TABLE P5 "5.2(c) noise characterisation" -->

![own noise analysis](../outputs/P5/5_2c_own_noise_analysis.png)
*Fig. 5.12 — Photo A (blue) against its synthetic AWGN twin (orange) and the phone JPEG (green). Left: noise PSD from the flattest blocks, normalised by $\hat\sigma^2$ (white = 1). Second: noise level function. Third: distribution of the HH detail in flat blocks vs N(0,1). Right: Wiener gain for photo A ($W=\tfrac12$ at 0.218 c/px).*

<!-- TABLE P5 "5.2(c) supplied photo: noise level function" -->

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

<!-- TABLE P5 "5.2(c) supplied photo: denoising ablation" -->
<!-- TABLE P5 "5.2(c) synthetic twin (clean" -->
<!-- TABLE P5 "5.2(c) synthetic twin: Spearman" -->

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
