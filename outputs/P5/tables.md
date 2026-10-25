### 5.2(a) Wiener filter with mis-specified noise power, sigma = 20 (same noise realisation, seed 5020)

| assumed noise power | how it enters | PSNR (dB) | SSIM | MSE flat 50% (x1e-4) | MSE edge 10% (x1e-4) |
|---|---|---|---|---|---|
| 0.5 Snn | assumed noise used in Sff estimate AND in W | 26.44 | 0.5485 | 20.16 | 29.15 |
| 1 Snn | assumed noise used in Sff estimate AND in W | 29.31 | 0.7403 | 6.67 | 32.03 |
| 2 Snn | assumed noise used in Sff estimate AND in W | 27.82 | 0.7007 | 5.62 | 60.58 |
| 0.5 Snn | Sff fixed (correct-noise estimate), only W denominator | 29.02 | 0.7049 | 9.08 | 25.73 |
| 2 Snn | Sff fixed (correct-noise estimate), only W denominator | 28.95 | 0.7476 | 5.50 | 42.14 |

Non-oracle Wiener (radially averaged periodogram minus the assumed noise power). PSNR/SSIM on outputs clipped to [0,1], data range 1. Edge / flat masks: top 10% / bottom 50% of the clean-image luminance gradient magnitude (after a sigma = 1 Gaussian pre-blur).

### 5.1 PSNR (dB) / SSIM on the 1024 x 1536 RGB reference, additive white Gaussian noise

| method | PSNR s=5 | SSIM s=5 | PSNR s=10 | SSIM s=10 | PSNR s=20 | SSIM s=20 | PSNR s=40 | SSIM s=40 |
|---|---|---|---|---|---|---|---|---|
| Noisy input (clipped) | 34.29 | 0.8637 | 28.41 | 0.6561 | 22.66 | 0.3830 | 17.17 | 0.1716 |
| Wiener, estimated Sff (non-oracle) | 36.28 | 0.9199 | 32.37 | 0.8413 | 29.31 | 0.7403 | 27.00 | 0.6415 |
| Wiener, Sff from clean image (ORACLE) | 36.28 | 0.9199 | 32.38 | 0.8413 | 29.31 | 0.7405 | 27.00 | 0.6423 |
| Gaussian LPF (oracle-tuned D0) | 36.17 | 0.9179 | 32.34 | 0.8429 | 29.27 | 0.7351 | 26.87 | 0.6367 |
| Butterworth n=2 LPF (oracle-tuned D0) | 36.25 | 0.9194 | 32.30 | 0.8407 | 29.13 | 0.7316 | 26.75 | 0.6351 |
| Bilateral (oracle-tuned) | 38.02 | 0.9498 | 33.87 | 0.8775 | 30.27 | 0.7697 | 27.19 | 0.6427 |
| Bilateral, rule of thumb (non-oracle) | 37.81 | 0.9483 | 33.75 | 0.8769 | 29.69 | 0.7274 | 25.42 | 0.4911 |

Images in [0,1]; noise sigma/255 added to the unclipped image and the UNCLIPPED noisy image is filtered; outputs (and the noisy input row) are clipped to [0,1] only for metrics. PSNR = 10 log10(1/MSE), data range 1, MSE over all pixels and channels. SSIM: our implementation (Wang et al. 2004; Gaussian window sigma 1.5, 11 x 11; K1 = 0.01, K2 = 0.03; data range 1; mean over R,G,B). Noise seeds sigma=5: 5005, sigma=10: 5010, sigma=20: 5020, sigma=40: 5040 (numpy default_rng, standard_normal). * = oracle-tuned (parameter chosen by PSNR against the clean image). Wiener (est.) uses only the noisy image and the known sigma; Wiener (oracle) takes Sff from the clean image.

### 5.1 Who wins where

| sigma | best PSNR (all) | best SSIM (all) | best PSNR (non-oracle) | best SSIM (non-oracle) | Wiener(est) - Bilateral\* PSNR | Wiener(est) - Bilateral\* SSIM |
|---|---|---|---|---|---|---|
| 5 | Bilateral\* | Bilateral\* | Bilateral (RoT) | Bilateral (RoT) | -1.74 | -0.0299 |
| 10 | Bilateral\* | Bilateral\* | Bilateral (RoT) | Bilateral (RoT) | -1.50 | -0.0362 |
| 20 | Bilateral\* | Bilateral\* | Bilateral (RoT) | Wiener (est.) | -0.97 | -0.0293 |
| 40 | Bilateral\* | Bilateral\* | Wiener (est.) | Wiener (est.) | -0.20 | -0.0012 |

### 5.1 Filter parameter settings

| sigma (8-bit) | sigma in [0,1] | Wiener | Gaussian LPF\* (half-amplitude radius) | Butterworth n=2 LPF\* (half-amplitude radius) | Bilateral\* (joint RGB range) | Bilateral RoT |
|---|---|---|---|---|---|---|
| 5 | 0.0196 | radial PSD est., Snn = sigma^2 known | f0 = 0.4946 c/px (D0 = 1013 on the 2M grid; sigma_G = D0/1.1774) | f0 = 0.4490 c/px (D0 = 920) | sigma_s = 1 px, sigma_r = 3 sigma = 0.0588 | sigma_s = 2, sigma_r = 2 sigma = 0.0392 |
| 10 | 0.0392 | radial PSD est., Snn = sigma^2 known | f0 = 0.3050 c/px (D0 = 625 on the 2M grid; sigma_G = D0/1.1774) | f0 = 0.3050 c/px (D0 = 625) | sigma_s = 1 px, sigma_r = 3 sigma = 0.1176 | sigma_s = 2, sigma_r = 2 sigma = 0.0784 |
| 20 | 0.0784 | radial PSD est., Snn = sigma^2 known | f0 = 0.2073 c/px (D0 = 424 on the 2M grid; sigma_G = D0/1.1774) | f0 = 0.2073 c/px (D0 = 424) | sigma_s = 1.5 px, sigma_r = 3 sigma = 0.2353 | sigma_s = 2, sigma_r = 2 sigma = 0.1569 |
| 40 | 0.1569 | radial PSD est., Snn = sigma^2 known | f0 = 0.1161 c/px (D0 = 238 on the 2M grid; sigma_G = D0/1.1774) | f0 = 0.1161 c/px (D0 = 238) | sigma_s = 2 px, sigma_r = 4 sigma = 0.6275 | sigma_s = 2, sigma_r = 2 sigma = 0.3137 |

LPF radius f0 in cycles/pixel on the isotropic normalised-frequency grid; grid search over 32 log-spaced values in [0.03, 0.60] (step ratio 1.101), full image. D0 = f0 * 2M with 2M = 2048 the padded height. Mirror (symmetric) padding to 2M x 2N. Bilateral grid sigma_s in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], sigma_r/sigma in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0] (49 settings), tuned on the central 512 x 512 crop (rows 256-767, cols 512-1023) and then applied to the full image; window radius ceil(3 sigma_s). Wiener: per channel, radial bin width 0.000977 c/px, Sff floor 0.001 * Snn.

### 5.1 Padding choice for the LPF comparators (same tuned D0)

| sigma | filter | PSNR mirror pad | PSNR zero pad (P2 spec) | SSIM mirror pad | SSIM zero pad |
|---|---|---|---|---|---|
| 5 | gaussian | 36.17 | 36.01 | 0.9179 | 0.9179 |
| 5 | butterworth | 36.25 | 36.11 | 0.9194 | 0.9194 |
| 10 | gaussian | 32.34 | 32.09 | 0.8429 | 0.8429 |
| 10 | butterworth | 32.30 | 32.06 | 0.8407 | 0.8407 |
| 20 | gaussian | 29.27 | 29.00 | 0.7351 | 0.7350 |
| 20 | butterworth | 29.13 | 28.88 | 0.7316 | 0.7315 |
| 40 | gaussian | 26.87 | 26.54 | 0.6367 | 0.6365 |
| 40 | butterworth | 26.75 | 26.45 | 0.6351 | 0.6349 |

Zero padding pulls the border towards 0 (dark frame), which costs PSNR on a natural image; mirror padding is therefore used for all frequency-domain methods (Wiener included) in this problem.

### 5.2(b) Where the squared error lives: MSE in smooth vs edge pixels

| sigma | method | MSE all (x1e-4) | MSE flat 50% (x1e-4) | MSE edge 10% (x1e-4) | % of total SE in edge 10% |
|---|---|---|---|---|---|
| 20 | noisy | 54.24 | 50.14 | 58.91 | 10.9 |
| 20 | Wiener (est.) | 11.73 | 6.67 | 32.03 | 27.3 |
| 20 | Wiener (oracle) | 11.72 | 6.66 | 32.02 | 27.3 |
| 20 | Gaussian LPF\* | 11.82 | 7.16 | 30.43 | 25.8 |
| 20 | Butterworth LPF\* | 12.21 | 7.61 | 30.49 | 25.0 |
| 20 | Bilateral\* | 9.39 | 5.68 | 19.45 | 20.7 |
| 20 | Bilateral (RoT) | 10.73 | 7.18 | 20.00 | 18.6 |
| 40 | noisy | 191.71 | 178.80 | 212.06 | 11.1 |
| 40 | Wiener (est.) | 19.97 | 9.88 | 60.06 | 30.1 |
| 40 | Wiener (oracle) | 19.95 | 9.84 | 60.12 | 30.1 |
| 40 | Gaussian LPF\* | 20.57 | 10.49 | 60.60 | 29.5 |
| 40 | Butterworth LPF\* | 21.13 | 11.06 | 60.91 | 28.8 |
| 40 | Bilateral\* | 19.09 | 9.98 | 51.65 | 27.1 |
| 40 | Bilateral (RoT) | 28.71 | 21.49 | 50.34 | 17.5 |

Masks from the clean luminance gradient magnitude (sigma = 1 pre-blur): edge = top 10%, flat = bottom 50%.

### 5.1 Run time per full-image RGB filtering (s, worker process, 6 processes running concurrently)

| sigma | Wiener est (incl. FFTs) | Gaussian (incl. FFTs) | Butterworth (incl. FFTs) | Bilateral\* | Bilateral RoT |
|---|---|---|---|---|---|
| 5 | 6.66 | 4.91 | 5.54 | 11.70 | 41.94 |
| 10 | 6.82 | 4.91 | 5.45 | 11.70 | 42.29 |
| 20 | 6.64 | 4.92 | 5.37 | 28.33 | 44.21 |
| 40 | 6.51 | 4.84 | 5.24 | 41.42 | 46.37 |

### 5.2(b) Edge profile of Fig. 5_2b (sigma = 20): largest 1-px step and range of the luma profile

| signal | max \|step\| between adjacent rows | profile range (max - min) |
|---|---|---|
| clean | 0.344 | 0.472 |
| Wiener (est.) | 0.135 | 0.318 |
| Wiener (oracle) | 0.135 | 0.318 |
| Gaussian LPF\* | 0.144 | 0.341 |
| Butterworth LPF\* | 0.153 | 0.363 |
| Bilateral\* | 0.301 | 0.381 |
| Bilateral (RoT) | 0.343 | 0.418 |

### 5.2(c) Noise estimates for the real photo (Phone low-light JPEG example: Q3/tunnel_image.jpg, crop rows 1536-2559, cols 512-1535) and for synthetic sigma = 20

| estimator | real R | real G | real B | synth R | synth G | synth B |
|---|---|---|---|---|---|---|
| noise sigma, detrended 32x32 blocks, median (8-bit) | 1.38 | 1.35 | 1.40 | 24.83 | 25.14 | 24.04 |
| noise sigma, detrended blocks, 10th percentile | 0.67 | 0.69 | 0.69 | 21.80 | 21.77 | 21.00 |
| noise sigma, Haar HH MAD (median\|HH\|/0.6745) | 0.74 | 0.74 | 0.74 | 20.51 | 20.52 | 20.46 |
| noise sigma, Haar HH RMS (unclipped 2x2 groups) | 0.72 | 0.72 | 0.72 | 20.53 | 20.66 | 20.53 |

Flat-block estimator: 32 x 32 blocks, least-squares plane removed, std with n-3 dof, blocks containing a pixel >= 0.98 excluded; median over blocks is the sigma used by the Wiener filter (sigma_flat). HH: diagonal Haar detail (a-b-c+d)/2 of 2 x 2 blocks (variance sigma^2 for white noise); MAD = median|HH|/0.6745 (robust), RMS = sqrt(mean HH^2). For white noise all estimators agree; HH < sigma_flat means the noise power sits at low/mid frequencies (spatially correlated noise). On the real photo median|HH| is a multiple of 0.5 grey level (8-bit quantisation), so the MAD value is quantised; the RMS value is used for the second Wiener variant. Synthetic estimates on the textured reference are inflated by image structure (no block is perfectly flat).

### 5.2(c) Departures from white, stationary, signal-independent noise: real photo vs synthetic sigma = 20

| statistic | real photo | synthetic sigma = 20 (noisy image / injected noise alone) |
|---|---|---|
| lag-1 horizontal autocorrelation (G, flattest 25% blocks) | 0.608 | 0.121 / -0.001 |
| lag-1 vertical autocorrelation | 0.595 | 0.121 / -0.004 |
| lag-1 diagonal autocorrelation | 0.403 | 0.087 / -0.002 |
| lag-2 horizontal autocorrelation | 0.282 | 0.069 / -0.004 |
| R-G correlation of block residuals | 0.984 | 0.143 / 0.000 |
| G-B correlation of block residuals | 0.937 | 0.106 / -0.001 |
| R-G correlation of Wiener residual (noisy - output) | 0.990 | 0.119 |
| G-channel PSD ratio, band 0.40-0.50 / band 0.15-0.25 c/px (white noise: 1) | 0.090 | 1.002 (noise alone) |
| Y PSD ratio 0.30-0.45 / 0.10-0.20 | 0.114 | 1 (white) |
| Cb PSD ratio 0.30-0.45 / 0.10-0.20 | 0.097 | 1 (white) |
| 8x8-grid blockiness of Wiener residual luma (1 = none) | 1.443 | 1.000 |
| G noise sigma in darkest 10% of blocks (8-bit), at block mean | 0.23 at 13 | 20 (any level) |
| G noise sigma in brightest 10% of unclipped blocks | 0.41 at 153 | 20 (any level) |
| G noise sigma in blocks with clipped pixels | 0.26 | - |
| fraction of crop pixels with a channel >= 0.98 | 0.004 | - |

The block statistics use the same estimator on both images (detrended 32 x 32 blocks, flattest 25% of unclipped blocks). On the synthetic noisy image the small non-zero correlations come from residual image texture; on the injected noise alone they vanish. No PSNR / SSIM is reported for the real photo: there is no clean, registered reference.

Total runtime of p5.py: 676 s on AMD Ryzen 5 5600H with Radeon Graphics (NumPy 2.3.3), sweeps in 6 worker processes.

