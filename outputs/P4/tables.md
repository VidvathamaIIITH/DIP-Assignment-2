**Input.** Ground truth `data/p4_ground_truth.png` (512x512). Noise: zero-mean Gaussian, sigma = 20 grey levels, NumPy `default_rng(2026)`, added in float and not clipped (outputs clipped to [0,255] for PSNR/SSIM, data_range = 255). Noisy input: PSNR = 22.27 dB, SSIM = 0.1750 (skimage cross-check SSIM = 0.1750, |diff| = 1.9e-15). Flat mask: 184944 px; edge band (<= 3 px from a true edge): 18680 px.

Kuwahara selection bias check (flat region): normalised covariance between output residual and the pixel own noise, E[(y-f) n_p]/E[n_p^2] (a fixed (a+1)^2 window containing p gives exactly 1/(a+1)^2): N=5: 0.1702 vs 0.1111, N=7: 0.0898 vs 0.0625, N=11: 0.0354 vs 0.0278

### 4.1 Matched-strength comparison (sigma = 20). B = bilateral, K = classical Kuwahara

| N | sigma_s | radius | sigma_r (matched) | VRF_K theory 1/(a+1)^2 | VRF_K meas. | VRF_B meas. | PSNR B | PSNR K | SSIM B | SSIM K | edge-band PSNR B | edge-band PSNR K | rect edge (dI=140) PSNR B / K | circle edge (dI=40) PSNR B / K | Gaussian (sigma_r=inf) PSNR / edge PSNR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1.291 | 4 | 39.06 | 0.1111 | 0.1267 | 0.1267 | 31.00 | 31.02 | 0.6280 | 0.6423 | 29.82 | 30.19 | 30.15 / 31.42 | 29.27 / 28.58 | 32.00 / 23.07 |
| 7 | 1.871 | 6 | 42.97 | 0.0625 | 0.0686 | 0.0686 | 33.47 | 33.53 | 0.7611 | 0.7753 | 30.80 | 31.34 | 31.72 / 34.02 | 29.74 / 28.82 | 31.82 / 21.35 |
| 11 | 3.028 | 10 | 51.88 | 0.0278 | 0.0292 | 0.0292 | 36.20 | 36.64 | 0.8787 | 0.8910 | 29.95 | 31.53 | 31.15 / 37.50 | 28.79 / 27.71 | 30.39 / 19.24 |

Noisy input: PSNR 22.27 dB, SSIM 0.1750, edge-band PSNR 22.35 dB. VRF = flat-region residual noise power / input noise power.

### 4.2b kappa sweep (tau = kappa sigma^2), flat-region blockiness + fidelity

| N | filter | TV_flat | nTV = TV/RMS | FED_flat (%) | switch-jump ratio J | VRF_flat | PSNR | SSIM | edge-band PSNR |
|---|---|---|---|---|---|---|---|---|---|
| 11 | classical (hard arg-min) | 2.229 | 0.653 | 7.35 | 2.53 | 0.0292 | 36.64 | 0.8910 | 31.53 |
| 11 | soft, kappa = 0.02 | 2.045 | 0.627 | 5.07 | 2.09 | 0.0266 | 37.01 | 0.9030 | 31.83 |
| 11 | soft, kappa = 0.05 | 1.803 | 0.594 | 2.84 | 1.68 | 0.0231 | 37.59 | 0.9188 | 32.26 |
| 11 | soft, kappa = 0.1 | 1.501 | 0.552 | 1.07 | 1.36 | 0.0185 | 38.43 | 0.9383 | 32.80 |
| 11 | soft, kappa = 0.2 | 1.177 | 0.500 | 0.17 | 1.16 | 0.0139 | 39.48 | 0.9577 | 33.33 |
| 11 | soft, kappa = 0.5 | 0.929 | 0.447 | 0.01 | 1.07 | 0.0108 | 40.11 | 0.9693 | 33.04 |
| 11 | soft, kappa = 1 | 0.866 | 0.429 | 0.00 | 1.05 | 0.0102 | 39.86 | 0.9703 | 32.04 |
| 11 | soft, kappa = 2 | 0.846 | 0.423 | 0.00 | 1.04 | 0.0100 | 39.19 | 0.9689 | 30.57 |
| 11 | soft, kappa = 5 | 0.837 | 0.419 | 0.00 | 1.03 | 0.0100 | 36.39 | 0.9630 | 26.24 |
| 15 | classical (hard arg-min) | 1.497 | 0.589 | 8.37 | 2.88 | 0.0162 | 38.30 | 0.9355 | 31.18 |
| 15 | soft, kappa = 0.02 | 1.329 | 0.556 | 5.13 | 2.14 | 0.0143 | 38.77 | 0.9455 | 31.55 |
| 15 | soft, kappa = 0.05 | 1.123 | 0.518 | 2.20 | 1.59 | 0.0118 | 39.46 | 0.9574 | 32.05 |
| 15 | soft, kappa = 0.1 | 0.898 | 0.474 | 0.51 | 1.25 | 0.0090 | 40.37 | 0.9696 | 32.61 |
| 15 | soft, kappa = 0.2 | 0.698 | 0.428 | 0.04 | 1.10 | 0.0067 | 41.21 | 0.9786 | 32.95 |
| 15 | soft, kappa = 0.5 | 0.576 | 0.389 | 0.00 | 1.04 | 0.0055 | 41.16 | 0.9815 | 32.15 |
| 15 | soft, kappa = 1 | 0.549 | 0.378 | 0.00 | 1.03 | 0.0053 | 40.40 | 0.9801 | 30.86 |
| 15 | soft, kappa = 2 | 0.541 | 0.374 | 0.00 | 1.02 | 0.0052 | 39.07 | 0.9775 | 29.00 |
| 15 | soft, kappa = 5 | 0.538 | 0.372 | 0.00 | 1.02 | 0.0052 | 35.12 | 0.9687 | 24.33 |

T_N (FED threshold) = 5.77 (N=11), 3.75 (N=15) grey levels.

### 4.2b Before/after de-blocking at identical window sizes (selected kappa = 0.5, tau = 200)

| N | filter | TV_flat | nTV | FED_flat (%) | J | PSNR | SSIM | edge-band PSNR | rect-edge PSNR (dI=140) | circle-edge PSNR (dI=40) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | classical | 2.229 | 0.653 | 7.35 | 2.53 | 36.64 | 0.8910 | 31.53 | 37.50 | 27.71 |
| 11 | soft (kappa=0.5) | 0.929 | 0.447 | 0.01 | 1.07 | 40.11 | 0.9693 | 33.04 | 39.42 | 29.29 |
| 11 | reduction | 58.3 % | 31.6 % | 99.9 % | 2.53 -> 1.07 | +3.47 dB | +0.0783 | +1.51 dB | +1.92 dB | +1.57 dB |
| 15 | classical | 1.497 | 0.589 | 8.37 | 2.88 | 38.30 | 0.9355 | 31.18 | 39.91 | 26.97 |
| 15 | soft (kappa=0.5) | 0.576 | 0.389 | 0.00 | 1.04 | 41.16 | 0.9815 | 32.15 | 41.28 | 28.14 |
| 15 | reduction | 61.5 % | 34.0 % | 100.0 % | 2.88 -> 1.04 | +2.87 dB | +0.0460 | +0.97 dB | +1.37 dB | +1.17 dB |

### 4.2c Per-pixel operation counts and measured time (512x512, best of 3-5 runs, NumPy, single process)

| filter | N | additions | multiplications (incl. div) | exp | comparisons | flop-equiv. (exp = 20) | time (ms) | ns / pixel |
|---|---|---|---|---|---|---|---|---|
| Classical Kuwahara, direct sums | 7 | 124 | 76 | 0 | 3 | 203 | 146.8 | 560.0 |
| Classical Kuwahara, direct sums | 11 | 284 | 156 | 0 | 3 | 443 | 245.2 | 935.4 |
| Classical Kuwahara, integral images | 7 | 32 | 13 | 0 | 3 | 48 | 79.9 | 304.8 |
| Classical Kuwahara, integral images | 11 | 32 | 13 | 0 | 3 | 48 | 75.5 | 288.1 |
| Soft-Kuwahara (integral images, kappa=0.5) | 11 | 42 | 22 | 4 | 3 | 147 | 100.4 | 382.9 |
| Bilateral (matched to N=7: sigma_s=1.87, r=6) | 7 | 507 | 677 | 169 | 0 | 4564 | 1441.6 | 5499.2 |
| Bilateral (matched to N=11: sigma_s=3.03, r=10) | 11 | 1323 | 1765 | 441 | 0 | 11908 | 3566.5 | 13605.0 |

Direct-sum and integral-image Kuwahara outputs agree on 100.000 % of pixels (|diff| < 1e-9). Machine: AMD Ryzen 5 5600H with Radeon Graphics, NumPy 2.3.3.

### 4.3 Step-edge breakdown sweep (every 3rd NCR shown; 8 seeds each, fresh image per NCR/seed)

| NCR | sigma_noise | P1 raw retention % | P1 norm. retention % | P1 rho | P2 raw % | P2 norm. % | P2 rho | edge PSNR input | edge PSNR P1 | edge PSNR P2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.020 | 1.0 | 100.1 | 100.1 | 0.000 | 88.0 | 80.7 | 0.136 | 48.07 | 58.64 | 39.58 |
| 0.029 | 1.4 | 100.0 | 99.9 | 0.000 | 87.8 | 80.4 | 0.137 | 45.12 | 55.75 | 39.41 |
| 0.041 | 2.0 | 99.9 | 99.9 | 0.000 | 87.7 | 80.3 | 0.139 | 41.88 | 52.35 | 39.23 |
| 0.058 | 2.9 | 100.0 | 100.0 | 0.000 | 87.6 | 80.2 | 0.143 | 38.88 | 49.43 | 38.98 |
| 0.082 | 4.1 | 100.2 | 100.3 | 0.000 | 87.5 | 80.0 | 0.150 | 35.75 | 46.30 | 38.41 |
| 0.118 | 5.9 | 99.6 | 99.3 | 0.002 | 86.3 | 78.0 | 0.165 | 32.70 | 42.99 | 37.00 |
| 0.168 | 8.4 | 96.2 | 94.0 | 0.051 | 85.4 | 76.7 | 0.195 | 29.60 | 37.27 | 34.95 |
| 0.239 | 11.9 | 85.0 | 75.9 | 0.232 | 83.5 | 73.5 | 0.253 | 26.48 | 31.93 | 31.85 |
| 0.340 | 17.0 | 70.3 | 52.5 | 0.487 | 80.2 | 68.4 | 0.354 | 23.45 | 28.46 | 27.97 |
| 0.485 | 24.2 | 63.2 | 41.1 | 0.702 | 84.0 | 74.4 | 0.499 | 20.59 | 26.74 | 24.12 |
| 0.691 | 34.6 | 56.5 | 30.3 | 0.840 | 86.4 | 78.2 | 0.660 | 17.27 | 24.72 | 19.43 |
| 0.985 | 49.2 | 51.9 | 22.9 | 0.918 | 88.5 | 81.6 | 0.796 | 14.30 | 23.11 | 15.54 |
| 1.403 | 70.2 | 55.5 | 28.7 | 0.959 | 95.7 | 93.0 | 0.887 | 11.26 | 21.21 | 11.88 |
| 2.000 | 100.0 | 49.8 | 19.6 | 0.979 | 92.6 | 88.2 | 0.941 | 8.18 | 18.71 | 8.47 |

P1: sigma_r = 2 sigma_noise; P2: sigma_r = 25 fixed. sigma_s = 2, radius 6. Linear Gaussian reference contrast = 18.79 of dI = 50 (37.6 %).

### 4.3 Critical noise-to-contrast ratio NCR*

| protocol | measured (norm. retention = 50 %) | per-seed NCR\* mean +- std (n crossing) | min norm. retention (at NCR) | measured (raw retention = 50 %) | mean-field prediction (norm. 50 %) | rho = 1/2 (numeric) | rho = 1/2 closed form |
|---|---|---|---|---|---|---|---|
| P1 | 0.380 | 0.367 +- 0.029 (8/8) | 16.8 % (1.579) | 1.532 | 0.303 | 0.347 | 0.347 |
| P2 | nan | 1.689 +- 0.211 (3/8) | 68.4 % (0.340) | nan | 0.393 | 0.485 | 0.485 |

Total runtime: 212 s. System: {'numpy': '2.3.3', 'python': '3.11.9', 'os': 'Windows-10-10.0.26200-SP0', 'cpu': 'AMD Ryzen 5 5600H with Radeon Graphics', 'ram_GiB': 15.41, 'logical_cores': 12}

