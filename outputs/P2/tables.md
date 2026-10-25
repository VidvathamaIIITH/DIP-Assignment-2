### 2.1a Low-pass transfer functions evaluated at D = D0 (numerical vs analytic)

| D0 | ILPF num | ILPF theory | BLPF n=2 num | BLPF theory | BLPF n=7 num | GLPF(D0) num | GLPF theory e^-1/2 | GLPF(D0'=D0/1.1774) num | matched theory |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |
| 40 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |
| 80 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.6065 | 0.6065 | 0.5 | 0.5 |

Matched pairing used everywhere below: Gaussian parameter D0' = D0 / sqrt(2 ln 2) = 0.8493 D0 (half amplitude at D = D0, same as Butterworth of any order); the ideal filter's discontinuity is also at D0.

### 2.1b Power-retention radii for characters_test_pattern (688x688, padded P = 1376)

| alpha target (%) | smallest radius r (padded grid) | alpha(r) achieved (%) | radius on unpadded 688 grid (reference) |
|---|---|---|---|
| 90 | 15.2971 | 90.0033 | 1.4142 |
| 95 | 45.5412 | 95.0001 | 19.0263 |
| 99 | 409.04 | 99 | 195.88 |
| 99.5 | 558.74 | 99.5 | 274.05 |

DC term alone carries 22.39 % of the padded power.

### 2.1c Inverse design: recovered n, D0 and minimal order for H(2D0) <= 0.01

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

### 2.2a ILPF on the step edge, middle row y=256: predicted vs measured

| D0 | OS pred. single edge (%) | OS pred. continuous, all 4 edges (%) | OS pred. discrete 1-D (%) | OS measured 2-D (%) | d1 pred. P/(2D0) | d1 pred. discrete P/(2D0+1) | d1 discrete 1-D model (sub-px) | d1 measured (integer px) | d1 measured (sub-px) |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 8.949 | 6.6411 | 7.7749 | 3.4399 | 51.2 | 48.7619 | 44.1818 | 50.5 | 50.4504 |
| 20 | 8.949 | 9.2704 | 9.2105 | 11.4468 | 25.6 | 24.9756 | 25.6088 | 26.5 | 26.1965 |
| 40 | 8.949 | 9.8744 | 9.7208 | 8.2688 | 12.8 | 12.642 | 12.8107 | 12.5 | 12.7563 |
| 80 | 8.949 | 9.4141 | 9.4252 | 8.7791 | 6.4 | 6.3602 | 6.4381 | 6.5 | 6.4338 |

Distances are measured from the edge at x = 127.5 to the first local maximum inside the square.

### 2.2 Gaussian LPF on the step edge: predicted vs measured overshoot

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

### 2.2a Reconciliation: overshoot on the middle row as the square is made taller (isotropic ILPF, same cutoff D0/1024 cycles/px)

| D0 | OS discrete 1-D model (%) | OS 2-D, rows identical (infinite height) | OS 2-D, square 256 tall (original) | square 768 tall | square 1792 tall | square 3840 tall |
|---|---|---|---|---|---|---|
| 10 | 7.7749 | 7.7749 | 3.4399 | 6.6243 | 6.7185 | 6.8463 |
| 20 | 9.2105 | 9.2105 | 11.4468 | 9.8032 | 9.4397 | 9.3444 |
| 40 | 9.7208 | 9.7208 | 8.2688 | 9.2858 | 9.4795 | 9.6202 |
| 80 | 9.4252 | 9.4252 | 8.7791 | 9.2286 | 9.3241 | 9.3698 |

The infinite-height 2-D result reproduces the discrete 1-D model to round-off (validating the v = 0 argument); as the square grows taller the measurement converges to it. The 512x512 discrepancy is 2-D ringing from the top/bottom edges 128 px away (ripple period P/D0 = 102 px at D0 = 10).

### 2.2a ILPF D0=40: overshoot measured on rows approaching the top edge / corners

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

### 2.2b Butterworth order sweep at D0 = 40 (P = 1024): overshoot and 1-D kernel ratio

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

### 2.2c Ringing vs sharpness on the characters pattern (background std below the bars = ringing; max |dI/dx| across bars = sharpness)

| D0 | ringing ILPF | ringing BLPF2 | ringing GLPF | sharpness ILPF | sharpness BLPF2 | sharpness GLPF |
|---|---|---|---|---|---|---|
| 15.2971 | 12.6353 | 3.5782 | 2.1882 | 2.2623 | 1.7752 | 1.5105 |
| 45.5412 | 6.8678 | 0.5881 | 0.0822 | 18.9577 | 12.9193 | 12.7133 |
| 409.04 | 1.1884 | 0.004 | 0.0057 | 150.56 | 142.33 | 138.25 |
| 558.74 | 0.9987 | 0.0088 | 0.008 | 193.84 | 178.60 | 169.15 |

### 2.2d Frequency-domain GLPF (P=1024, cameraman) vs scipy.ndimage.gaussian_filter(sigma = P/(2 pi D0), mode=constant)

| D0 | sigma_s (px) | max\|g_freq - g_spatial\| truncate=4 | max diff truncate=10 | max diff, 20-px border excluded | H at Nyquist (u = P/2) |
|---|---|---|---|---|---|
| 10 | 16.2975 | 0.0155 | 1.705e-13 | 1.705e-13 | 0 |
| 40 | 4.0744 | 0.0128 | 1.421e-13 | 1.421e-13 | 2.646e-36 |
| 160 | 1.0186 | 0.0965 | 0.0962 | 0.0962 | 0.006 |

### 2.3a Optimal D0 (half-amplitude radius, P = 1024) for cameraman + N(0, 20^2) noise, seed 2026; noisy PSNR = 22.42 dB

| family | optimal D0 (sweep 5..400) | peak PSNR (dB) | best D0 within mandated 5..150 | PSNR at that D0 (dB) | equiv. spatial sigma_s (px) |
|---|---|---|---|---|---|
| ILPF | 223 | 26.425 | 150 | 25.6745 | - |
| BLPF n=2 | 240 | 27.5776 | 150 | 26.6114 | - |
| GLPF (D0'=D0/1.1774) | 252 | 27.6431 | 150 | 26.5095 | 0.7615 |

### 2.3b text_gaps: glyph integrity after GLPF + Otsu threshold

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

### 2.3c High-pass outputs on thumb_print (half-amplitude radius 50, P x Q = (1924, 2052)); input mean = 142.728

| filter | H_HP(P/2,Q/2) | mean of full padded output | mean of cropped output | min | max |
|---|---|---|---|---|---|
| IHPF | 0 | 0 | 1.3771 | -119.01 | 161.73 |
| BHPF n=4 | 0 | 1.179e-16 | 1.4101 | -111.86 | 161.20 |
| GHPF | 0 | 0 | 1.9949 | -98.1158 | 160.59 |

### 2.3c High-frequency emphasis H = k1 + k2 H_GHPF: tonal (mean) content

| output | mean | std |
|---|---|---|
| original | 142.73 | 40.4272 |
| GHPF | 1.9949 | 30.0908 |
| HFE k1=0.5, k2=0.75 | 72.8603 | 40.2023 |
| HFE k1=0.5, k2=1.5 | 74.3564 | 61.9879 |
| HFE k1=1.0, k2=1.0 | 144.72 | 66.3475 |
| HFE k1=1.0, k2=1.5 | 145.72 | 80.4046 |
| HFE k1=1.0, k2=2.0 | 146.72 | 94.7657 |

### 2.3c Binary ridge maps (threshold at 0): cleanliness

| filter | # white components | # tiny components (< 20 px) | % pixels disagreeing with >= 6 of 8 neighbours (speckle) | % white |
|---|---|---|---|---|
| IHPF | 876 | 809 | 0.4096 | 47.2052 |
| BHPF n=4 | 878 | 797 | 0.3879 | 47.144 |
| GHPF | 1149 | 1051 | 0.5168 | 48.085 |

