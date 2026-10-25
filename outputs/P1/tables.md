System: {'numpy': '2.3.3', 'python': '3.11.9', 'os': 'Windows-10-10.0.26200-SP0', 'cpu': 'AMD Ryzen 5 5600H with Radeon Graphics', 'ram_GiB': 15.41, 'logical_cores': 12}

### 1.1 Custom DFT (W_M f W_N^T) vs numpy.fft.fft2

| image | max abs err | max err / max\|F\| | mean abs err | round-trip max\|idft(dft f)-f\| | custom time (ms) | numpy time (ms) |
|---|---|---|---|---|---|---|
| cameraman 512x512 | 5.599e-09 | 1.655e-16 | 2.079e-11 | 6.379e-12 | 89.3348 | 31.747 |
| synthetic sinusoids 512x512 | 7.407e-09 | 2.208e-16 | 1.926e-11 | 4.221e-12 | 89.0153 | 22.7853 |
| random 256x384 (non-square) | 2.074e-09 | 1.655e-16 | 2.738e-11 | 5.997e-12 | 36.0531 | 6.181 |
| random 1024x1024 | 2.980e-08 | 2.229e-16 | 7.996e-11 | 1.032e-11 | 548.48 | 115.42 |

### 1.1a Conjugate symmetry F(u,v) = F*(-u,-v) on the cameraman (custom DFT)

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

### 1.1b Shift theorem: DFT{f(x-x0,y-y0)} vs F(u,v) exp(-j2pi(u x0 + v y0)/N)

| shift (x0,y0) | max \|measured - predicted\| | relative to max\|F\| | max \|\|F_s\| - \|F\|\| (magnitude invariance) |
|---|---|---|---|
| (10,0) | 9.639e-09 | 2.849e-16 | 3.460e-09 |
| (0,25) | 6.473e-08 | 1.913e-15 | 3.725e-09 |
| (37,-81) | 8.693e-08 | 2.569e-15 | 4.657e-09 |
| (256,256) | 1.652e-06 | 4.884e-14 | 4.889e-09 |
| (100,200) | 4.973e-07 | 1.470e-14 | 4.307e-09 |
| (-5,3) | 9.059e-09 | 2.678e-16 | 6.519e-09 |

### 1.1b Shift theorem, per-frequency phase check for (x0,y0) = (37,-81)

| (u,v) | \|F\| | \|F_shift\| | measured phase change (rad) | theory -2pi(u x0+v y0)/N (rad) | \|diff\| |
|---|---|---|---|---|---|
| (1,0) | 6.393e+06 | 6.393e+06 | -0.4541 | -0.4541 | 0 |
| (0,1) | 6.379e+06 | 6.379e+06 | 0.994 | 0.994 | 0 |
| (3,7) | 722773.33 | 722773.33 | -0.6872 | -0.6872 | 1.776e-15 |
| (10,-20) | 34534.63 | 34534.63 | 0.7118 | 0.7118 | 4.441e-16 |
| (100,50) | 4918.73 | 4918.73 | -1.988 | -1.988 | 2.665e-15 |
| (255,255) | 1029.67 | 1029.67 | -0.54 | -0.54 | 1.910e-14 |
| (-60,31) | 10369.88 | 10369.88 | 1.5094 | 1.5094 | 7.105e-15 |

### 1.1b Circular convolution theorem: spatial f (*) h vs IDFT{F H} (custom DFT)

| kernel | max \|g\| | max \|g_spatial - g_freq\| | relative | max \|DFT{f\*h} - F H\| / max\|DFT{f\*h}\| |
|---|---|---|---|---|
| 5x5 Gaussian (sigma=1) | 254.74 | 2.814e-12 | 1.105e-14 | 1.758e-16 |
| 3x3 Sobel-x | 860.00 | 1.751e-11 | 2.036e-14 | 1.859e-14 |
| 5x5 Laplacian | 1851.00 | 6.446e-11 | 3.482e-14 | 5.641e-14 |
| 7x7 random | 4462.77 | 2.956e-11 | 6.623e-15 | 2.118e-16 |

### 1.1b Convolution theorem per frequency (7x7 random kernel)

| (u,v) | measured DFT{f (\*) h}(u,v) | predicted F(u,v) H(u,v) | \|diff\| |
|---|---|---|---|
| (0,0) | -562740322.3612+0.0000j | -562740322.3612+0.0000j | 1.192e-07 |
| (1,2) | 38766335.6128+2602.3238j | 38766335.6128+2602.3238j | 2.268e-08 |
| (17,40) | -7450.2126-94943.8578j | -7450.2126-94943.8578j | 8.188e-10 |
| (128,300) | -3617.0967-3164.6886j | -3617.0967-3164.6886j | 3.949e-11 |
| (511,3) | 3029023.1075+1567553.0326j | 3029023.1075+1567553.0326j | 2.068e-08 |

### 1.1c Recovered sinusoid parameters from spectral peaks (A = 2|F|/N^2, phi = angle F); DC recovered = 128.000000 (true 128.0)

| peak (u,v) | true (u,v) | A recovered | A true | phi recovered | phi true | \|dA\| | \|dphi\| |
|---|---|---|---|---|---|---|---|
| (8,3) | (8,3) | 50 | 50 | 0.7854 | 0.7854 | 7.105e-15 | 2.220e-15 |
| (20,-45) | (20,-45) | 30 | 30 | -1.2 | -1.2 | 3.553e-15 | 5.773e-15 |
| (60,100) | (60,100) | 20 | 20 | 2 | 2 | 1.421e-14 | 1.998e-14 |
| (0,150) | (0,150) | 10 | 10 | -2.5 | -2.5 | 3.553e-15 | 1.910e-14 |

Peak detector: 8-neighbour local maxima of |F| (DC excluded) above 1e-3 * max; 8 peaks found (= 2 x 4 conjugate pairs).

### 1.1c Resolution check (N = 512): number of distinct maxima in the densely sampled DTFT

| separation (cycles/image) | # maxima | verdict |
|---|---|---|
| 0.5 | 1 | NOT resolved |
| 1 | 2 | resolved |
| 1.5 | 2 | resolved |
| 2 | 2 | resolved |

Delta f = 1 cycle/image = 1/N cycles/pixel; zero-padding interpolates the spectrum but cannot separate tones closer than ~1 cycle/image.

### 1.1c Off-grid tone u = 20.5 cycles/image (A = 60): leakage

| bin u | 2\|F(u,0)\|/N^2 |
|---|---|
| 18 | 7.1712 |
| 19 | 12.2748 |
| 20 | 37.7498 |
| 21 | 38.6348 |
| 22 | 13.1607 |
| 23 | 8.0588 |

An off-grid tone is not represented by a single bin: its energy leaks (Dirichlet kernel), peak amplitude drops to ~2/pi of A (scalloping loss).

### 1.2 Phase/magnitude reconstructions - quantitative checks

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

### 1.3a 5x5 Laplacian, N = 512, M = 5: DFT size P vs exactness of linear convolution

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

### 1.3a Where does the unpadded circular result differ from linear convolution?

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

### 1.3b Cost of zero padding: one P x P complex FFT (numpy.fft.fft2), median of 15 runs

| P | memory factor (P/N)^2 | theoretical time factor (P^2 log P^2)/(N^2 log N^2) | measured time (ms) | measured factor |
|---|---|---|---|---|
| 512 | 1 | 1 | 13.9314 | 1 |
| 516 | 1.0157 | 1.017 | 30.5183 | 2.1906 |
| 518 | 1.0236 | 1.0255 | 30.16 | 2.1649 |
| 520 | 1.0315 | 1.0341 | 20.6643 | 1.4833 |
| 540 | 1.1124 | 1.1219 | 16.3107 | 1.1708 |
| 1024 | 4 | 4.4444 | 109.91 | 7.8896 |

516 = 2^2*3*43 and 518 = 2*7*37 contain large primes; 520 = 2^3*5*13, 540 = 2^2*3^3*5 are smooth.

### 1.3b Convolution routes for a 512x512 image and 5x5 kernel

| route | time (ms) |
|---|---|
| direct spatial (25 shifted adds, from scratch) | 7.3052 |
| our FFT route, P = 516 | 93.5548 |
| scipy.signal.fftconvolve (pads to next_fast_len) | 16.5883 |
| scipy.fft.next_fast_len(516, real=True) | 540 |

