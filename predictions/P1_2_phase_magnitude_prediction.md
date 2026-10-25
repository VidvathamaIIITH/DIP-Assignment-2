# Pre-implementation prediction — Problem 1.2 (phase of test image + magnitude of uniform white noise)

**Date written:** 2026-10-08 (written before `code/p1.py` was created or run; file timestamp is the record).

## Set-up
Test image f (512 x 512, cameraman), DFT F = |F| e^{j phi_F}.
Noise image w(x,y) ~ U(0,1) i.i.d., DFT W = |W| e^{j phi_W}.
Hybrid: G(u,v) = |W(u,v)| e^{j phi_F(u,v)},  g = IDFT{G}.

## Step 1 — the hybrid is real
f real  =>  phi_F(-u,-v) = -phi_F(u,v).  w real  =>  |W(-u,-v)| = |W(u,v)|.
So G(-u,-v) = G*(u,v), and g is real (imaginary part only round-off ~1e-13).

## Step 2 — write the hybrid as a filtered version of f (superposition)
G = |W| e^{j phi_F} = F * (|W| / |F|).  So  g = f (*) h,  with  H = |W|/|F|  (zero-phase, real, even).
Split |W| into its mean and fluctuation: |W(u,v)| = mu_W + e(u,v)  (for u,v != 0).
For i.i.d. noise of variance s^2 = 1/12, W(u,v) (u,v != 0) is approx. complex Gaussian with E|W|^2 = N^2 s^2,
so |W| is Rayleigh distributed: mu_W = sqrt(pi)/2 * N s ~ 0.886*512*0.2887 ~ 131, std(|W|) = sqrt(1 - pi/4) N s ~ 68.
At DC: W(0,0) = sum w = N^2 * 0.5 = 131072  (1000x larger than any other coefficient).
Hence by linearity
   g = mu_W * IDFT{ e^{j phi_F} }  +  IDFT{ e(u,v) e^{j phi_F} }  +  (DC term: a constant offset of 131072/N^2 = 0.5).
Term 1 is the **whitened image** f_w = IDFT{F/|F|}: every frequency has unit weight, only the phase survives.
Term 2 is a random "speckle" field: a spatially-incoherent mixture with the same phases but random
(zero-mean) amplitude weights; its energy is comparable to term 1 (std(|W|)/mu_W ~ 0.52, so the
signal-to-speckle energy ratio is about (0.886/0.463)^2 ~ 3.7, i.e. ~5.6 dB).

## Step 3 — what the whitened image looks like (shift theorem argument)
Shift theorem: an impulse at (x0,y0) has DFT e^{-j2pi(ux0+vy0)/N}: unit magnitude, linear phase.
So if f were a sum of impulses, f_w would reproduce them **exactly** (flat magnitude, same linear phases).
A step edge at x0 has DFT proportional to e^{-j2pi u x0/N}/(j2pi u/N): its phase is linear (position) plus
a constant +-pi/2 (the edge "type"); whitening removes the 1/u envelope and leaves a pure linear phase
plus the quadrature shift, i.e. an odd, impulse-like response (a thin bright/dark doublet) **located at
the edge**. A flat region contributes almost nothing besides DC.
Natural images have |F| ~ 1/f^alpha (alpha ~ 1), so whitening is a high-frequency boost of ~f^alpha:
   f_w ~ (fractional derivative of order ~1 of f).

## Prediction (what I expect to see)
1. A mostly mid-grey (zero-mean) image with thin, high-contrast line structures at all **edges / contours**
   of the cameraman, tripod legs, coat outline, camera, building on the horizon. Positions will be
   **exactly** where they are in f (phase carries position).
2. Flat regions (sky, coat interior) will be nearly uniform; the grass texture will appear as fine noise-like texture.
3. Region intensities (dark coat vs bright sky) will **not** be recovered: low-frequency magnitude carried that,
   and it is now flat. No global tonal ordering, only edges.
4. With the **noise magnitude** (instead of flat): the same edge skeleton, but superimposed with a
   granular speckle of comparable strength (~5-6 dB below the edge structure), plus a huge DC offset
   (the 0.5 mean of U(0,1)) which a display stretch will remove. The image will look like a noisy line drawing.
5. Flat magnitude (part a) should therefore give a cleaner version of (4): correlation between the two
   reconstructions should be high but clearly < 1 (predicted ~ sqrt(3.7/4.7) ~ 0.89).
6. Zero phase (part b): IDFT{|F|} is real and **even** (symmetric about the origin, g(x,y) = g(-x,-y)),
   with all cosines in phase at the origin, so a single bright peak at (0,0) (at the corners before fftshift)
   that decays rapidly; any residual structure is a symmetric "cross" along the axes due to the strong
   horizontal/vertical edges and the image-border discontinuity. No recognisable cameraman.
