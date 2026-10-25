# Appendix A — Requirement checklist

Every requirement of the assignment PDF, and where this report answers it. "✓" = answered with code and numbers from this machine.

| # | requirement (assignment text, abridged) | where | status |
|---|---|---|---|
| G1 | State CPU, RAM and NumPy version | front matter, machine table | ✓ |
| G2 | From scratch: no `scipy.ndimage`/`scipy.signal`/`cv2`/`skimage` for implemented operations; libraries only to check | front matter; `code/common.py` | ✓ |
| 1.1 | DFT matrix $W_N$ from scratch, $F=W_NfW_N^T$, max abs error vs `numpy.fft.fft2` (table) | §1.1 | ✓ |
| 1.1a | Derive $F(u,v)=F^*(-u,-v)$; state the redundant region; why viewers show the full spectrum | §1.1a | ✓ |
| 1.1b | Verify the shift and circular-convolution theorems on the test image; quantitative tables | §1.1b | ✓ |
| 1.1c | Synthetic ≥ 3 sinusoids with recorded ground truth; recover $u,v,A,\phi$ from peaks; derive $\Delta f$ and its origin | §1.1c | ✓ |
| 1.2 | Dated analytical prediction (phase of image + magnitude of white noise) before running code | §1.2, `predictions/` | ✓ |
| 1.2a | Flat-magnitude reconstruction; why it isolates phase better than magnitude swapping; reconcile with prediction | §1.2a | ✓ |
| 1.2b | Zero-phase reconstruction; structure explained by symmetry | §1.2b | ✓ |
| 1.3a | Visual evidence of wrap-around; derive minimal padding $(N_{x,pad},N_{y,pad})$ | §1.3 | ✓ |
| 1.3b | Memory factor, runtime increase; relation to `scipy.signal.fftconvolve` padding | §1.3b | ✓ |
| 2 | Synthesised step-edge image $A=50$, $B=200$, side 256; zero-padded $P=2N$ pipeline | §2 intro | ✓ |
| 2.1 | `make_filter(kind,P,D0,n,highpass)`; radial profiles of all six transfer functions | §2.1 | ✓ |
| 2.1a | $H$ at $D=D_0$ analytically and numerically; why same $D_0$ is unfair; matched $D_0'$ derived and used throughout | §2.1a | ✓ |
| 2.1b | Radii for α = 90, 95, 99, 99.5 %; why power concentrates; why high frequencies still matter | §2.1b | ✓ |
| 2.1c | Recover $n$, $D_0$ from two measurements; smallest $n$ with $H(2D_0)\le1\%$; verify with `make_filter` | §2.1c | ✓ |
| 2.2 | Dated ringing prediction: $v=0$ slice argument, Si closed form, overshoot %, first-peak distance vs $D_0$, $P$; Gaussian case | §2.2, `predictions/` | ✓ |
| 2.2a | ILPF $D_0\in\{10,20,40,80\}$: measured vs predicted table; discrete-grid reconciliation; corner profile | §2.2a | ✓ |
| 2.2b | BLPF $n\in\{1,2,3,5,10,20\}$ overshoot table; $\lvert\min h\rvert/\max h$; why $n=1$ has no ringing; non-negative-kernel proof | §2.2b | ✓ |
| 2.2c | ILPF/BLPF(2)/GLPF($D_0'$) grid at the 2.1b radii; ≥ 2 ringing locations marked; sharpness–ringing trade-off | §2.2c | ✓ |
| 2.2d | Derive $\sigma_s$; compare with `scipy.ndimage.gaussian_filter` for $D_0\in\{10,40,160\}$; explain error growth | §2.2d | ✓ |
| 2.3a | σ = 20 noise (seed reported); PSNR vs $D_0$ (5–150) for three families on one plot; optimum table; explanation | §2.3a | ✓ (sweep also extended to 400) |
| 2.3b | Gaussian repair of text gaps; justify $D_0$; ideal filter at the same half-amplitude radius | §2.3b | ✓ |
| 2.3c | IHPF/BHPF(4)/GHPF means and the DC term; high-frequency emphasis; thresholded BHPF ridges | §2.3c | ✓ |
| 3.1 | Multiplicative model; why log turns it additive; why log before FT; what goes wrong in the log-magnitude spectrum | §3.1 | ✓ (with a numerical demo) |
| 3.2 | Homomorphic filter; sweep $\gamma_L,\gamma_H,D_0$ as image grid; flattening settings and halo settings identified | §3.2 | ✓ |
| 3.2 | Compare with global HE: local-contrast table (shadow vs bright region), which is better and why | §3.2 | ✓ |
| 4 | Report the chosen noise σ; synthetic step edges over a controlled NCR range (no single fixed image) | §4 intro, §4.3a | ✓ |
| 4.1 | Bilateral and classical Kuwahara from scratch | §4.1 | ✓ |
| 4.1a | Definition of matched smoothing strength, justified | §4.1a | ✓ |
| 4.1b | PSNR/SSIM vs ground truth; zoomed boundary crops | §4.1b | ✓ |
| 4.2a | Why hard arg-min gives blockiness, not blur/ringing | §4.2a | ✓ |
| 4.2b | One de-blocking modification; before/after crops at identical $N$; quantitative blockiness metric | §4.2b | ✓ (soft-Kuwahara) |
| 4.2c | Per-pixel add/mult/exp counts for classical, modified Kuwahara and bilateral; most expensive and why | §4.2c | ✓ (+ measured timings) |
| 4.3a–c | NCR sweep; edge-preservation curve with NCR* annotated; range-kernel explanation | §4.3 | ✓ |
| 5.1 | MMSE derivation of $W=S_{ff}/(S_{ff}+S_{nn})$; implementation in [0,1]; $S_{nn}$, $S_{ff}$ estimation and assumptions | §5.1.1–5.1.2 | ✓ |
| 5.1 | σ ∈ {5,10,20,40}, same noise for all methods, unclipped input; Wiener vs Gaussian/Butterworth vs bilateral; PSNR/SSIM; data range and SSIM implementation; parameters; oracle labels | §5.1.3 | ✓ |
| 5.1 | Shrinkage vs frequency and noise power; difference from fixed-cutoff LPF; Wiener need not win | §5.1.4–5.1.6 | ✓ |
| 5.2a | σ = 20 with 0.5 $S_{nn}$ and 2 $S_{nn}$: images, explanation, PSNR/SSIM | §5.2(a) | ✓ |
| 5.2b | Why a correct Wiener still blurs edges; what MMSE does not guarantee | §5.2(b) | ✓ |
| 5.2c | Real noisy photo: noise-power estimation, qualitative comparison (crops/residuals/spectra), departures from white/stationary/signal-independent noise; no PSNR/SSIM | §5.2(c) | ✓ (supplied photo + phone JPEG) |
| 6.1 | Continuous PSF derivation; discretisation and normalisation; boundary convention; SNR definition; unclipped noisy image; OTF sinc derivation; zero lines, $1/L$ spacing, perpendicularity | §6.1 | ✓ |
| 6.2 | $\hat F=G/H$ with stated floor; log-spectra of $G$ and inverse estimate with predicted zeros marked; noise amplification; one-sentence statement | §6.2 | ✓ |
| 6.3 | Scalar-$K$ Wiener derivation; scaling and meaning of $K$; log sweep; low-$K$ failure and high-$K$ under-deconvolution; $K_{\rm opt}$ at ≥ 3 noise levels | §6.3 | ✓ (4 levels) |
| 6.4 | Real blurred photo: θ, L from the log spectrum; spectrum with stripe spacing marked; why stripes ⟂ motion; PSF + Wiener; report θ, L, K; visible artefact tied to a model limitation; qualitative only | §6.4 | ✓ |
| 7 | Lens distortion (10 marks) | — | **No problem statement in the PDF** — cannot be answered |
