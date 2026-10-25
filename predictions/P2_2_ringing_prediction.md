# Pre-implementation prediction — Problem 2.2 (ringing of the step-edge image)

**Date written:** 2026-10-08 (written before `code/p2.py` was created or run; file timestamp is the record).

## Set-up
s(x,y): 512 x 512, square of B = 200, side 256, centred (rows/cols 128..383) on background A = 50.
Pipeline: zero-pad to P = 1024, centre, multiply by H, invert, crop. Profile: the middle row y = 256,
which crosses the left edge at x_e = 127.5 (between pixels 127 and 128) and the right edge at x_e = 383.5.

## Step 1 — reduce to one dimension
Along the middle row, far from the corners, s depends (locally) only on x: s(x,y) = s1(x).
Its 2-D DFT is S(u,v) = S1(u) * N delta(v): it lives entirely on the line v = 0.
Then G(u,v) = H(u,v) S(u,v) = H(u,0) S1(u) delta(v), so only the 1-D slice H(u,0) of a radially symmetric
filter matters. For the ILPF, H(u,0) = 1 for |u| <= D0, else 0: a 1-D ideal low-pass with cutoff
f_c = D0/P cycles/pixel.

## Step 2 — closed-form edge response (continuous approximation)
1-D ideal LPF impulse response: h(x) = 2 f_c sinc(2 f_c x) = sin(2 pi f_c x)/(pi x).
Unit step u(x): (h * u)(x) = integral_{-inf}^{x} h = 1/2 + (1/pi) Si(2 pi f_c x),  Si(z) = int_0^z sin(t)/t dt.
For an edge from A (outside) to B (inside) at x_e:
   g(x) = A + (B - A) [ 1/2 + (1/pi) Si( 2 pi (D0/P) (x - x_e) ) ]      (x increasing into the square)
(for the opposite edge the argument changes sign; the two edges are 256 px apart, their ripples superpose).

## Step 3 — predicted numbers
(i) Overshoot. Extrema where g' = h = 0: sin(2 pi f_c x) = 0 => x_k = k/(2 f_c). The first (largest)
maximum is at k = 1: Si(pi) = 1.851937.  max g = A + (B-A)(1/2 + Si(pi)/pi) = A + 1.08949 (B-A).
   OS = 100 (max g - B)/(B - A) = 100 (Si(pi)/pi - 1/2) = **8.95 %**, independent of D0 (Gibbs).
   With B - A = 150: max g = 213.4.
(ii) Distance from the edge to the first overshoot peak: **d1 = 1/(2 f_c) = P/(2 D0)** pixels.
   P = 1024:  D0 = 10 -> 51.2 px,  D0 = 20 -> 25.6 px,  D0 = 40 -> 12.8 px,  D0 = 80 -> 6.4 px.
   Ripple period beyond: P/D0 px.  Ripple decays like 1/x (Si tail ~ pi/2 - cos z / z).

Expected discrepancies (stated in advance):
- Discrete grid: the ILPF passes integer u with |u| <= D0, i.e. 2D0+1 samples, so the effective cutoff is
  closer to (D0 + 1/2)/P; the discrete kernel is a Dirichlet kernel, not a sinc => peak at ~ P/(2D0+1)
  (48.8, 24.98, 12.6, 6.36 px). The peak is measured on integer pixels from a half-integer edge => +-0.5 px.
- Overshoot of the discrete Gibbs phenomenon is still ~ 9 %, but at D0 = 10 the ripple from the opposite
  edge (256 px away, i.e. 2.5 ripple periods) and from the top/bottom edges of the finite square
  (the image is NOT purely x-varying: square height is finite) will perturb the value by up to ~ +-1-2 %.
- The zero-padded border (background 50 -> 0 at the image boundary) adds a third edge 128 px away.

## Gaussian low-pass
H(u,0) = exp(-u^2 / (2 D0^2)) => spatial kernel h(x) = Gaussian with sigma_s = P/(2 pi D0) > 0 everywhere.
Edge response: g(x) = A + (B - A) Phi((x - x_e)/sigma_s), Phi = standard normal CDF: monotone.
Predicted overshoot: **0 %** (a non-negative kernel summing to 1 is a convex average of values in [A,B]).
Only the 10-90 % edge width changes: 2.563 sigma_s = 2.563 P/(2 pi D0).

## Butterworth (for 2.2b, prediction only)
n = 1: the 1-D slice 1/(1+(u/D0)^2) is a Lorentzian whose inverse FT is a two-sided exponential (positive) => no overshoot.
n >= 2: kernel acquires negative lobes => overshoot grows with n and tends to the ideal 8.95 % as n -> infinity.
