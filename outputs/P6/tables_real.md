### 6.4 real photo: provenance and basic statistics

| item | value |
|---|---|
| file | data/my_motion_blur.jpg |
| size (W x H) | 640 x 427 |
| EXIF tags present | Copyright: CopyRight por Harry Fisch |
| Photoshop/Adobe segments | yes |
| camera make / model / exposure in EXIF | not present |
| pixels with a channel >= 0.98 (clipped) | 0.000 % |
| pixels with luma <= 0.02 (crushed blacks) | 8.45 % |

### 6.4 real photo: blind estimate with the validated pipeline (tile 256)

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

### 6.4 real photo: estimator ablation over the Welch tile size

| tile | # tiles | theta (deg) | L stripes LSQ | L comb | L cepstrum | direction confidence | # stripes used |
|---|---|---|---|---|---|---|---|
| 128 | 45 | 3.4 | 7.68 | 7.68 | 18.05 | 2.8397 | 1 |
| 256 | 8 | 2.3 | 6.9654 | 7.32 | 42 | 3.5724 | 2 |

### 6.4 real photo: local blind estimates on 128 x 128 tiles (stride 64)

| tiles | # | mean theta (deg, axial) | circular spread (deg) | median L (px) | median confidence | # tiles with confidence in the validated range |
|---|---|---|---|---|---|---|
| background tiles (< 5 % robe) | 26 | 1.9024 | 12.8399 | 8.0558 | 2.5188 | 0 |
| subject tiles (> 30 % robe) | 8 | 29.7252 | 50.2266 | 9.4185 | 2.1729 | 0 |
| all tiles | 45 | 2.6226 | 19.8534 | 8.4421 | 2.5636 | 0 |

### 6.4 real photo: 10-90 % rise widths across vertical edges (box blur => width = 0.8 L)

| edge | rows | columns | contrast | 10-90 % width (px) | implied box L = width/0.8 (px) |
|---|---|---|---|---|---|
| E1 right white board, left edge (smear side) | 108-127 | 530-565 | 0.3028 | 24.7111 | 30.8889 |
| E2 right white board, inner sharp edge | 108-127 | 576-599 | 0.2054 | 11.687 | 14.6088 |
| E3 left board, left edge (smear side) | 88-99 | 96-127 | 0.1648 | 18.6256 | 23.282 |
| E4 left board, right edge (sharp side) | 88-99 | 120-139 | 0.2896 | 2.6977 | 3.3722 |
| E5 middle boards, edge (sharp side) | 96-111 | 470-499 | 0.367 | 3.3632 | 4.2039 |

### 6.4 real photo: deblurring ablation (theta = 2.30 deg, symmetric pad 64 px). No-reference diagnostics: gradient anisotropy E|dI/dx|^2 / E|dI/dy|^2 on the background (input 0.112; unblurred reference scene 0.837), noise gain = Haar-HH sigma(out)/sigma(in), % pixels pushed outside [0,1] (ringing/overshoot), re-blur RMS |h*f - g|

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

### 6.4 real photo: border handling for the sharp+smear PSF (K = K_rule)

| variant | % out of range in 40-px border band |
|---|---|
| circular | 2.1374 |
| symmetric pad 64 | 0.8625 |

