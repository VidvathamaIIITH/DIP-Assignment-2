### 5.2(c) supplied noisy photo: provenance

| item | value |
|---|---|
| file | data/my_noisy_photo.jpg |
| size | 325 x 325 (analysed: 320 x 320 from the origin) |
| EXIF (camera, exposure, ISO) | none present |
| R = G = B exactly | True |
| JPEG luma quantisation table, first row | [2, 1, 1, 2, 2, 4, 5, 6] (very high quality, ~q95) |
| pixels at 0 / at 255 | 3.70 % / 0.022 % |

### 5.2(c) noise characterisation: supplied photo vs synthetic twin (clean reference + AWGN of the estimated sigma) vs the low-light phone JPEG (tunnel photo, luma)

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

### 5.2(c) supplied photo: noise level function (Haar-HH RMS in 16x16 blocks vs block mean)

| block mean (8-bit) | # blocks | median noise sigma |
|---|---|---|
| 0-26 | 65 | 16.2596 |
| 26-51 | 41 | 19.0352 |
| 51-76 | 92 | 20.7346 |
| 76-102 | 82 | 20.8171 |
| 102-153 | 106 | 20.7003 |
| 153-255 | 14 | 20.2137 |

### 5.2(c) supplied photo: denoising ablation, sigma_hat = 20.01 (Haar-HH MAD). No-reference diagnostics only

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

### 5.2(c) synthetic twin (clean reference crop + AWGN, sigma = 20.01): same pipeline, PSNR/SSIM available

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

### 5.2(c) synthetic twin: Spearman rank correlation of each no-reference diagnostic with the true PSNR / SSIM (8 methods)

| diagnostic | rho with PSNR | rho with SSIM |
|---|---|---|
| residual std / sigma_hat | -0.3095 | -0.3095 |
| residual lag-1 autocorr. | 0.1905 | 0.1905 |
| edge leakage corr(\|r\|^2, \|grad\|) | -0.5238 | -0.5238 |
| noise left in flat blocks / sigma_hat | 0.0714 | 0.0714 |
| \|residual std / sigma - 0.9\| | -0.619 | -0.619 |

