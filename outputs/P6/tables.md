Clean reference: Q5,6/reference_image.jpg (2048, 3072, 3) -> float [0,1] -> 2x2 block mean -> (1024, 1536, 3) (same decision as Problem 5). mean(f^2) = 0.25252. Base seed 6.

### 6.1 Discrete PSF / OTF checks (L = 21 px, θ = 30°, grid 1024 x 1536)

| quantity | value |
|---|---|
| psf_sum | 1 |
| psf_nonzero_px | 63 |
| max_imag_H | 2.699e-16 |
| max_err_vs_sinc_all | 0.6852 |
| max_err_vs_sinc_low(\|fx\|,\|fy\|<=0.25) | 0.2409 |
| max_err_vs_sinc_away_from_zeros | 0.6258 |
| max_err_vs_sinc_low_away | 0.2259 |
| max_err_along_motion_dir_\|s\|<=0.3 (DTFT) | 0.0135 |
| max_err_vs_sinc_\|f\|<=0.1 | 0.0318 |
| max_err_vs_sinc_\|f\|<=0.05 | 0.008 |
| max_err_vs_sinc\*splat_all | 0.3069 |
| max_err_vs_sinc\*splat_low | 0.0077 |
| min_absH_grid | 6.805e-10 |
| median_absH_grid | 0.0301 |
| n_nearzero_bins | 17609 |
| conv_fft_vs_direct_maxabs | 8.882e-16 |
| conv_fft_vs_scipy_wrap_maxabs | 8.882e-16 |

"away from zeros": bins with |L s - round(L s)| > 0.25, s = fx cosθ + fy sinθ. splat = sinc²(fx) sinc²(fy), the transfer function of bilinear splatting.

### 6.1 |H| on the sampled DFT bins nearest the predicted zero lines s = m/L

| m | m/L (cyc/px) | # bins | min \|H\| | median \|H\| |
|---|---|---|---|---|
| ±1 | 0.0476 | 2048 | 5.346e-06 | 0.0048 |
| ±2 | 0.0952 | 2048 | 1.042e-05 | 0.004 |
| ±3 | 0.1429 | 2048 | 8.073e-06 | 0.0028 |
| ±5 | 0.2381 | 1822 | 1.446e-04 | 0.0033 |
| ±8 | 0.3810 | 1238 | 0.0059 | 0.0119 |

For comparison: median |H| over all bins = 0.0301; first sidelobe peak |sinc(1.43)| = 0.2172.

### 6.2 Naive inverse filter, L = 21, θ = 30°, SNR = 40 dB (σ = 0.00503)

| quantity | value |
|---|---|
| snr_db_target | 40 |
| sigma | 0.005 |
| snr_db_realised | 40.0067 |
| eps_floor | 1.000e-06 |
| n_bins_floored | 34 |
| min_absH | 6.805e-10 |
| psnr_blurred_noisy | 24.8099 |
| psnr_inverse_noise_free | 81.2619 |
| maxabs_err_inverse_noise_free | 3.459e-04 |
| psnr_inverse_noisy(clipped for metric) | 4.5202 |
| inverse_noisy_range_before_clip | [-163.01, 162.11] |
| inverse_noisy_err_std | 32.9646 |
| floored_bins_max_dist_to_zero_line_(units_1/L) | 0.4525 |
| floored_bins_min_radius_cyc_per_px | 0.2379 |
| frac_err_energy_floored_bins | 0.4782 |
| frac_err_energy_dist<=0.05 | 0.2691 |

Floor: |H| < ε = 1e-06 is replaced by ε·e^(j∠H) = ε·sign(H) (H is real); 34 of 1572864 bins were affected. PSNR uses data_range 1; the noisy inverse is clipped to [0,1] only for the metric.

### 6.2 Noise amplification at the sampled near-zero bins (luma spectra, medians)

| bins | # | \|H\| | \|G\| | \|F̂_inv\| | \|F\| (true) | \|N/H\| |
|---|---|---|---|---|---|---|
| near-zero bins (marked) | 17609 | 0.005 | 3.5385 | 588.72 | 25.7701 | 589.11 |
| all other bins | 1555255 | 0.0305 | 4.2283 | 137.92 | 26.3772 | 108.01 |

### 6.2 Where the inverse-filter error energy Σ|N/H|² is located

| bin set | % of bins | % of error energy |
|---|---|---|
| nearest sampled bins (marked in figure) | 1.12 | 0.41 |
| \|L s - m\| <= 0.02 (m != 0) | 3.78 | 6.35 |
| \|L s - m\| <= 0.05 (m != 0) | 9.46 | 26.91 |
| \|L s - m\| <= 0.1 (m != 0) | 18.91 | 46.47 |
| \|L s - m\| <= 0.25 (m != 0) | 47.27 | 75.52 |
| 0 <= \|H\| < 1e-06 | 0.0022 | 47.82 |
| 1e-06 <= \|H\| < 0.0001 | 0.2001 | 51.72 |
| 0.0001 <= \|H\| < 0.001 | 1.8232 | 0.42 |
| 0.001 <= \|H\| < 0.01 | 18.1385 | 0.04 |
| 0.01 <= \|H\| < 2 | 79.8360 | 0.00 |

s = fx cosθ + fy sinθ; |L s - m| is the distance to the nearest predicted zero line in units of the zero spacing 1/L.

### 6.3 Wiener: PSNR-optimal scalar K at each noise level (seed offset 0; L = 21, θ = 30°)

| SNR target (dB) | SNR realised | σ | PSNR in | SSIM in | K_opt | PSNR(K_opt) | SSIM(K_opt) | K_white = σ²/mean f² | PSNR(K_white) | σ²/var f | K_opt / K_white |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 49.997 | 0.00159 | 24.84 | 0.6156 | 1.308e-03 | 31.09 | 0.8163 | 1.0e-05 | 20.35 | 2.61e-05 | 130.8 |
| 40 | 40.007 | 0.00503 | 24.81 | 0.6063 | 6.798e-03 | 28.40 | 0.7126 | 1.0e-04 | 17.27 | 2.61e-04 | 68.0 |
| 30 | 29.999 | 0.01589 | 24.53 | 0.5334 | 2.593e-02 | 26.05 | 0.5783 | 1.0e-03 | 16.02 | 2.61e-03 | 25.9 |
| 20 | 20.000 | 0.05025 | 22.49 | 0.2782 | 6.586e-02 | 23.11 | 0.3857 | 1.0e-02 | 17.22 | 2.61e-02 | 6.6 |

K grid: 43 values logspace(-7, 0) (6/decade), then golden-section refinement in log10 K. Fit over the four levels: log10 K_opt = 0.036 -0.0569·SNR_dB, i.e. K_opt changes by a factor 10^0.57 = 3.70 per 10 dB (the white-spectrum NSR changes by exactly 10x). log10 K_opt = 0.036 + 0.569·log10 K_white.

### 6.3 Seed robustness of the optimum (3 independent noise draws per level)

| SNR (dB) | log10 K_opt per seed | mean ± std | PSNR(K_opt) per seed |
|---|---|---|---|
| 50 | -2.883, -2.883, -2.883 | -2.883 ± 0.000 | 31.09, 31.10, 31.10 |
| 40 | -2.168, -2.168, -2.168 | -2.168 ± 0.000 | 28.40, 28.40, 28.40 |
| 30 | -1.586, -1.586, -1.586 | -1.586 ± 0.000 | 26.05, 26.05, 26.05 |
| 20 | -1.181, -1.181, -1.181 | -1.181 ± 0.000 | 23.11, 23.10, 23.11 |

### 6.3 Image panels at SNR = 30 dB

| setting | PSNR (dB) | SSIM |
|---|---|---|
| input (SNR 30 dB) | 24.53 | 0.5334 |
| K = 1e-7 (≈ inverse filter) | 5.02 | 0.0047 |
| K = 1e-3 (too small: noise) | 16.02 | 0.1173 |
| K_opt = 2.59e-02 | 26.05 | 0.5783 |
| K = 0.25 (too large: residual blur) | 18.90 | 0.6260 |
| K = 1 (under-deconv., DC gain 0.5) | 11.82 | 0.4874 |

### 6.4 Blind estimator on the synthetic validation photo (parameters unknown to the estimator)

| quantity | value |
|---|---|
| true θ / L | -25.0° / 17.0 px |
| estimated θ (spectrum projection) | -24.70° (error 0.30°) |
| estimated L (LSQ minima spacing) | 17.21 px (error +0.21 px), Δ = 0.05810 cyc/px from 3 minima |
| L from comb search / cepstrum | 17.08 / 17.60 px |
| direction score peak/median | 4.4 |
| σ true / σ̂ stripe floor / σ̂ Haar-HH MAD | 0.00883 / 0.00799 / 0.00291 |
| K_rule (from stripe-floor σ̂, 6.3 calibration) | 9.969e-03 |
| PSNR input / deblurred (K_rule, est. PSF) | 25.67 / 27.72 dB |
| SSIM input / deblurred | 0.6122 / 0.6880 |
| oracle K (est. PSF) / PSNR | 1.444e-02 / 27.87 dB |
| oracle K (TRUE PSF) / PSNR | 1.443e-02 / 27.87 dB |
| PSNR for K_rule x {1/100,1/10,1,10,100} | 14.74, 21.96, 27.72, 23.97, 11.97 |
| border band (35 px) PSNR: circular / sym. pad | 17.37 / 26.48 dB |
| interior PSNR: circular / sym. pad | 27.74 / 27.92 dB |
| runtime (estimate + 5 deconvolutions + oracle search) | 94.0 s |

PSNR/SSIM are possible here only because the validation photo is synthetic (ground truth known). The real self-captured photo has no ground truth and is evaluated qualitatively.

### 6.4 Estimator on additional synthetic cases (full-res blur -> downsample, noise, 8-bit, JPEG q90)

| θ true | L true | SNR | θ est | \|Δθ\| | L est (LSQ) | L err | L comb | L cepstrum | peak/median |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 9 | 40 | -0.20 | 0.20 | 9.03 | +0.03 | 8.74 | 8.00 | 4.3 |
| 60 | 25 | 30 | 60.20 | 0.20 | 24.84 | -0.16 | 25.60 | 24.20 | 10.1 |
| -80 | 33 | 35 | -80.25 | 0.25 | 32.30 | -0.70 | 32.58 | 32.50 | 6.6 |
| -45 | 12 | 40 | -44.90 | 0.10 | 12.17 | +0.17 | 12.28 | 12.70 | 9.5 |
| 30 | 21 | 25 | 29.70 | 0.30 | 21.06 | +0.06 | 20.92 | 21.85 | 15.5 |

### 6.4 Sensitivity to PSF errors (validation image, true PSF L = 17, θ = -25.0°, K = 1.44e-02, interior PSNR)

| L error | θ error | L used | θ used | PSNR (dB) |
|---|---|---|---|---|
| +0 % | +0° | 17.0 | -25.0 | 27.96 |
| -20 % | +0° | 13.6 | -25.0 | 25.89 |
| -10 % | +0° | 15.3 | -25.0 | 27.30 |
| +10 % | +0° | 18.7 | -25.0 | 27.42 |
| +20 % | +0° | 20.4 | -25.0 | 26.01 |
| +40 % | +0° | 23.8 | -25.0 | 23.76 |
| +0 % | +2° | 17.0 | -23.0 | 27.80 |
| +0 % | +5° | 17.0 | -20.0 | 27.04 |
| +0 % | +10° | 17.0 | -15.0 | 25.35 |

Input interior PSNR: 25.56 dB.

### 6.4 Clipped highlights (scene x2, blur L = 21, θ = 30°, SNR 40 dB, known PSF, K = K_opt(40 dB))

| quantity | value |
|---|---|
| gain | 2 |
| frac_blurred_saturated | 0.2682 |
| K | 0.0068 |
| rmse_band_unclipped | 0.1012 |
| rmse_band_clipped | 0.1669 |
| band_px | 117652 |
| min_value_band_clipped | -0.5307 |
| min_value_band_unclipped | -0.1665 |

RMSE against the unclipped scene, measured in the band within ~L px of saturated regions (excluding pixels saturated in the scene itself).

6.4 REAL photo: C:\Users\vidva\OneDrive - International Institute of Information Technology\Desktop\Course_Work_4-1\Digital Image Processing\Assignments\DIP_A2\data\my_motion_blur.jpg not found -> real case study NOT run (place the photo there and re-run).

Total runtime: 2875.9 s on AMD Ryzen 5 5600H with Radeon Graphics, NumPy 2.3.3.

