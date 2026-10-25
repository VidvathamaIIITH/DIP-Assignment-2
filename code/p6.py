"""Problem 6 - Motion blur: PSF/OTF model, naive inverse filtering, Wiener deconvolution, and blind
estimation of a linear motion blur from the log-magnitude spectrum.

Coordinate conventions (used everywhere in this file, in the figures and in the report)
  * spatial:   x = column offset (to the right), y = row offset measured UPWARD (row = cy - y).
               The motion direction theta is measured counter-clockwise from +x as seen on screen.
  * frequency: fx = cycles/pixel along x (columns), fy = cycles/pixel along y (upward), so for the
               DFT index (v = row, u = column):  fx = fftfreq(N)[u],  fy = -fftfreq(M)[v].
               Spectra are displayed fftshift-ed with fy increasing upward (imshow origin='upper' +
               an explicit extent), so a direction in the spectrum plot is the same direction on screen.
  * boundary:  circular convolution (numpy.fft per channel) for BOTH forward blur and deconvolution in
               the controlled experiments 6.1-6.3, so the model is exact and no border crop is needed.
Everything that the problem asks us to implement (PSF, convolution, inverse/Wiener filters, Radon-type
projection, cepstrum, noise estimate) is NumPy (+ numpy.fft). scipy.ndimage is used ONLY to check our
circular convolution.
"""
import io
import sys
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

import common as C

sys.stdout.reconfigure(encoding="utf-8")
T0 = time.perf_counter()
D = C.out_dir('P6')
T = C.Tables(D)
R = {'system': C.system_info()}
SEED = 6                                     # base seed; every noise draw uses default_rng(SEED + offset)
REAL_PATH = os.path.join(C.DATA, 'my_motion_blur.jpg')
LUMA = np.array([0.299, 0.587, 0.114])
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'figure.dpi': 110})


# ============================================================================================
# basic building blocks
# ============================================================================================
def freq_grids(shape):
    """fx (1 x N) and fy (M x 1) in cycles/pixel for the UNshifted DFT grid (fy points upward)."""
    M, N = shape
    return np.fft.fftfreq(N)[None, :], -np.fft.fftfreq(M)[:, None]


def shifted_extent(shape):
    """imshow extent for an fftshift-ed spectrum with origin='upper' (fy increases upward)."""
    M, N = shape
    fx = np.fft.fftshift(np.fft.fftfreq(N))
    fy = -np.fft.fftshift(np.fft.fftfreq(M))          # top row first: +0.5 ... -0.5 + 1/M
    return [fx[0] - 0.5 / N, fx[-1] + 0.5 / N, fy[-1] - 0.5 / M, fy[0] + 0.5 / M]


def motion_psf(L, theta_deg, shape, spp=50):
    """Discrete PSF of uniform linear motion, origin at index (0,0) (circularly wrapped).
    The segment t in [-L/2, L/2] is sampled with S = ceil(spp*L) midpoint samples (x = t cos th,
    y = t sin th), each sample carries weight 1/S and is bilinearly splatted onto the 4 nearest pixels;
    the kernel is finally normalised to sum 1 (DC gain H(0,0) = 1)."""
    M, N = shape
    S = max(int(np.ceil(spp * L)), 2)
    t = (np.arange(S) + 0.5) / S * L - L / 2
    th = np.deg2rad(theta_deg)
    x = t * np.cos(th)                                  # column offset
    r = -t * np.sin(th)                                 # row offset (y up => rows down)
    c0, r0 = np.floor(x), np.floor(r)
    wx, wr = x - c0, r - r0
    h = np.zeros(M * N)
    for dr, dc, w in ((0, 0, (1 - wr) * (1 - wx)), (0, 1, (1 - wr) * wx),
                      (1, 0, wr * (1 - wx)), (1, 1, wr * wx)):
        idx = ((r0 + dr).astype(np.int64) % M) * N + ((c0 + dc).astype(np.int64) % N)
        h += np.bincount(idx, w / S, minlength=M * N)
    h = h.reshape(M, N)
    return h / h.sum()


def motion_otf(L, theta_deg, shape):
    """H = fft2(psf). The PSF is point-symmetric about the origin, so H is real up to round-off."""
    H = np.fft.fft2(motion_psf(L, theta_deg, shape))
    return H


def sinc_otf(L, theta_deg, shape):
    fx, fy = freq_grids(shape)
    th = np.deg2rad(theta_deg)
    return np.sinc(L * (fx * np.cos(th) + fy * np.sin(th)))


def dtft_psf(h, fx, fy):
    """DTFT of a (wrapped, origin at (0,0)) discrete PSF at arbitrary frequencies (fx, fy) (1-D arrays)."""
    M, N = h.shape
    rr, cc = np.nonzero(h)
    w = h[rr, cc]
    rr = np.where(rr > M // 2, rr - M, rr)
    cc = np.where(cc > N // 2, cc - N, cc)
    y = -rr
    return np.exp(-2j * np.pi * (np.outer(fx, cc) + np.outer(fy, y))) @ w


def fft2c(a):
    return np.fft.fft2(a, axes=(0, 1))


def ifft2r(A):
    return np.real(np.fft.ifft2(A, axes=(0, 1)))


def circ_blur(f, H):
    """Circular convolution of an (M,N) or (M,N,3) image with the PSF whose DFT is H."""
    return ifft2r(fft2c(f) * (H[..., None] if f.ndim == 3 else H))


def wiener_from_spec(G, H, K):
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return ifft2r(G * (W[..., None] if G.ndim == 3 else W))


def rfft2c(a):
    return np.fft.rfft2(a, axes=(0, 1))


def wiener_from_rspec(Gr, Hr, K, shape):
    """Same Wiener filter on the half (rfft) spectrum of a real image (Hermitian symmetry; ~2x faster)."""
    W = np.conj(Hr) / (np.abs(Hr) ** 2 + K)
    return np.fft.irfft2(Gr * (W[..., None] if Gr.ndim == 3 else W), s=shape, axes=(0, 1))


def psnr1(ref, x):
    return C.psnr(ref, np.clip(x, 0, 1), 1.0)


def ssim1(ref, x):
    return C.ssim(np.clip(x, 0, 1), ref, 1.0)


def noise_for_snr(f_clean, snr_db, rng, shape=None):
    """Zero-mean white Gaussian noise with sigma = sqrt(mean(f^2) / 10^(SNR/10)), i.e.
    SNR_dB = 10 log10( sum f^2 / sum n^2 ) in expectation, f = CLEAN image. Returns (n, sigma, realised SNR)."""
    sigma = np.sqrt(np.mean(f_clean ** 2) / 10 ** (snr_db / 10))
    n = rng.normal(0.0, sigma, f_clean.shape if shape is None else shape)
    snr_real = 10 * np.log10(np.sum(f_clean ** 2) / np.sum(n ** 2))
    return n, sigma, snr_real


def zero_line_mask(shape, L, theta_deg):
    """Sampled DFT bins nearest to the predicted OTF zero lines fx cos th + fy sin th = m/L (m != 0):
    bins whose distance |s - m/L| to the nearest line is <= half of the larger one-step change of
    s = fx cos th + fy sin th (=> ~1 bin per grid row or column along every line)."""
    M, N = shape
    fx, fy = freq_grids(shape)
    th = np.deg2rad(theta_deg)
    s = fx * np.cos(th) + fy * np.sin(th)
    m = np.round(s * L)
    thr = 0.5 * max(abs(np.cos(th)) / N, abs(np.sin(th)) / M)
    return (m != 0) & (np.abs(s - m / L) <= thr), s, m


def draw_zero_lines(ax, L, theta_deg, mmax, lim=0.5, half=False, **kw):
    """Lines s = m/L; half=True draws only the half-lines on one side of the s-axis so that the
    underlying stripes stay visible on the other side for comparison."""
    th = np.deg2rad(theta_deg)
    n = np.array([np.cos(th), np.sin(th)])
    p = np.array([-np.sin(th), np.cos(th)])
    tau = np.linspace(0 if half else -1.5, 1.5, 2)
    for m in range(-mmax, mmax + 1):
        if m == 0:
            continue
        P = (m / L) * n[:, None] + tau[None, :] * p[:, None]
        ax.plot(P[0], P[1], **kw)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)


def show_spec(ax, A, title, cmap='gray', vmin=None, vmax=None, lim=0.5):
    im = ax.imshow(np.fft.fftshift(A), cmap=cmap, extent=shifted_extent(A.shape), origin='upper',
                   vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('$f_x$ (cycles/pixel)')
    ax.set_ylabel('$f_y$ (cycles/pixel, up)')
    ax.set_title(title)
    return im


def luma(a):
    return a @ LUMA if a.ndim == 3 else a


def show(ax, a, title):
    ax.imshow(np.clip(a, 0, 1), cmap=None if a.ndim == 3 else 'gray', vmin=0, vmax=1, interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')


# ============================================================================================
# data
# ============================================================================================
FULL = C.imread_rgb(f'{C.ROOT}/Q5,6/reference_image.jpg') / 255.0       # 2048 x 3072 x 3
f = C.box_downsample(FULL, 2)                                             # 1024 x 1536 x 3, float [0,1]
M, N = f.shape[:2]
CROP = (slice(460, 716), slice(1100, 1356))                               # 256 x 256 (stone house)
T.text(f'Clean reference: Q5,6/reference_image.jpg {FULL.shape} -> float [0,1] -> 2x2 block mean -> '
       f'{f.shape} (same decision as Problem 5). mean(f^2) = {np.mean(f ** 2):.5f}. Base seed {SEED}.')
R['image'] = {'shape': f.shape, 'mean_f2': float(np.mean(f ** 2)), 'var_f': float(np.var(f))}
F = fft2c(f)                                                              # clean spectrum, per channel

# ============================================================================================
# 6.1  PSF / OTF model and synthesis
# ============================================================================================
L0, TH0 = 21.0, 30.0
h0 = motion_psf(L0, TH0, (M, N))
H0c = np.fft.fft2(h0)
H0 = H0c.real
Hs = sinc_otf(L0, TH0, (M, N))
fxg, fyg = freq_grids((M, N))
splat = np.sinc(fxg) ** 2 * np.sinc(fyg) ** 2                             # transfer fn of bilinear splat
Zmask, S0, Mline = zero_line_mask((M, N), L0, TH0)
rad = np.hypot(fxg, fyg)
lowf = (np.abs(fxg) <= 0.25) & (np.abs(fyg) <= 0.25)
far = np.abs(S0 * L0 - np.round(S0 * L0)) > 0.25                         # away from the zero lines
per_line = []
for m in (1, 2, 3, 5, 8):
    sel = Zmask & (np.abs(Mline) == m)
    per_line.append([f'±{m}', f'{m / L0:.4f}', int(sel.sum()), float(np.abs(H0[sel]).min()),
                     float(np.median(np.abs(H0[sel])))])
chk = {
    'psf_sum': float(h0.sum()), 'psf_nonzero_px': int(np.sum(h0 > 0)),
    'max_imag_H': float(np.abs(H0c.imag).max()),
    'max_err_vs_sinc_all': float(np.abs(H0 - Hs).max()),
    'max_err_vs_sinc_low(|fx|,|fy|<=0.25)': float(np.abs(H0 - Hs)[lowf].max()),
    'max_err_vs_sinc_away_from_zeros': float(np.abs(H0 - Hs)[far].max()),
    'max_err_vs_sinc_low_away': float(np.abs(H0 - Hs)[far & lowf].max()),
    'max_err_along_motion_dir_|s|<=0.3 (DTFT)': float(np.abs(
        dtft_psf(h0, np.linspace(-.3, .3, 1201) * np.cos(np.deg2rad(TH0)), np.linspace(-.3, .3, 1201)
                 * np.sin(np.deg2rad(TH0))).real - np.sinc(L0 * np.linspace(-.3, .3, 1201))).max()),
    'max_err_vs_sinc_|f|<=0.1': float(np.abs(H0 - Hs)[rad <= 0.1].max()),
    'max_err_vs_sinc_|f|<=0.05': float(np.abs(H0 - Hs)[rad <= 0.05].max()),
    'max_err_vs_sinc*splat_all': float(np.abs(H0 - Hs * splat).max()),
    'max_err_vs_sinc*splat_low': float(np.abs(H0 - Hs * splat)[lowf].max()),
    'min_absH_grid': float(np.abs(H0).min()),
    'median_absH_grid': float(np.median(np.abs(H0))),
    'n_nearzero_bins': int(Zmask.sum()),
}
# convolution check on a 128 x 128 crop: FFT circular conv == spatial circular conv == scipy (wrap)
fs = luma(f[300:428, 600:728])
hs = motion_psf(L0, TH0, fs.shape)
g_fft = circ_blur(fs, np.fft.fft2(hs))
g_dir = C.conv2_circular_direct(fs, hs)
from scipy import ndimage                                                 # library CHECK only
kk = np.fft.fftshift(hs)[64 - 15:64 + 16, 64 - 15:64 + 16]               # 31 x 31 centred kernel
g_sp = ndimage.convolve(fs, kk, mode='wrap')
chk['conv_fft_vs_direct_maxabs'] = float(np.abs(g_fft - g_dir).max())
chk['conv_fft_vs_scipy_wrap_maxabs'] = float(np.abs(g_fft - g_sp).max())
R['6.1'] = {'L': L0, 'theta_deg': TH0, 'spp': 50, 'checks': chk}
T.add('6.1 Discrete PSF / OTF checks (L = 21 px, θ = 30°, grid 1024 x 1536)', ['quantity', 'value'],
      [[k, v] for k, v in chk.items()],
      note='"away from zeros": bins with |L s - round(L s)| > 0.25, s = fx cosθ + fy sinθ. '
           'splat = sinc²(fx) sinc²(fy), the transfer function of bilinear splatting.')
T.add('6.1 |H| on the sampled DFT bins nearest the predicted zero lines s = m/L', ['m', 'm/L (cyc/px)', '# bins',
      'min |H|', 'median |H|'], per_line,
      note=f'For comparison: median |H| over all bins = {chk["median_absH_grid"]:.4f}; '
           f'first sidelobe peak |sinc(1.43)| = {abs(np.sinc(1.4303)):.4f}.')

# --- figure: PSF and OTF
fig, ax = plt.subplots(2, 2, figsize=(10.5, 9))
r = 14
pz = np.fft.fftshift(h0)[M // 2 - r:M // 2 + r + 1, N // 2 - r:N // 2 + r + 1]
im = ax[0, 0].imshow(pz, cmap='magma', extent=[-r - .5, r + .5, -r - .5, r + .5], interpolation='nearest')
th = np.deg2rad(TH0)
ax[0, 0].annotate('', xy=(12 * np.cos(th), 12 * np.sin(th)), xytext=(0, 0),
                  arrowprops=dict(color='cyan', arrowstyle='->', lw=1.5))
ax[0, 0].set_title(f'(a) discrete PSF, L = {L0:.0f} px, θ = {TH0:.0f}° (sum = 1)\n'
                   f'x = column offset, y = row offset upward')
ax[0, 0].set_xlabel('x (px)')
ax[0, 0].set_ylabel('y (px)')
plt.colorbar(im, ax=ax[0, 0], fraction=0.046)
im = show_spec(ax[0, 1], np.log10(np.abs(H0) + 1e-6), '(b) log10|H| of the DFT of the PSF; red dashed (one half only):\n'
               r'predicted zero lines $f_x\cos\theta+f_y\sin\theta=m/L$, $m=\pm1..\pm4$', cmap='viridis', lim=0.2,
               vmin=-3.5, vmax=0)
draw_zero_lines(ax[0, 1], L0, TH0, 4, lim=0.2, half=True, color='r', ls='--', lw=1.0)
plt.colorbar(im, ax=ax[0, 1], fraction=0.046)
# along the motion direction
smax = 0.5 / max(abs(np.cos(th)), abs(np.sin(th)))
sl = np.linspace(-smax, smax, 4001)
Hd = dtft_psf(h0, sl * np.cos(th), sl * np.sin(th)).real
a = ax[1, 0]
a.semilogy(sl, np.abs(np.sinc(L0 * sl)), 'k-', lw=1, label=r'continuous $|\mathrm{sinc}(Ls)|$')
a.semilogy(sl, np.abs(np.sinc(L0 * sl) * np.sinc(sl * np.cos(th)) ** 2 * np.sinc(sl * np.sin(th)) ** 2), 'g:',
           lw=1, label=r'sinc $\times$ splat transfer fn')
a.semilogy(sl, np.abs(Hd), 'r-', lw=0.8, alpha=0.8, label='DTFT of discrete PSF')
near_axis = np.abs(-fxg * np.sin(th) + fyg * np.cos(th)) < 0.5 / min(M, N)
a.semilogy(S0[near_axis], np.abs(H0[near_axis]), 'b.', ms=2.5, label='DFT bins on this line (±½ bin)')
for m in range(1, 13):
    a.axvline(m / L0, color='0.6', lw=0.5, ls='--')
    a.axvline(-m / L0, color='0.6', lw=0.5, ls='--')
a.set_ylim(1e-5, 1.5)
a.set_xlim(-0.3, 0.3)
a.set_xlabel(r'$s=f_x\cos\theta+f_y\sin\theta$ (cycles/pixel) along the motion direction')
a.set_title(f'(c) |H| along the motion direction; grey dashed: zeros at m/L (spacing 1/L = {1 / L0:.4f})')
a.legend(fontsize=7, loc='lower center')
# perpendicular to the motion direction: H constant along lines s = const
a = ax[1, 1]
tp = np.linspace(-0.4, 0.4, 801)
for s_c, col in ((0.0, 'k'), (0.5 / L0, 'b'), (1.5 / L0, 'g'), (1.0 / L0, 'r')):
    fxl = s_c * np.cos(th) - tp * np.sin(th)
    fyl = s_c * np.sin(th) + tp * np.cos(th)
    a.semilogy(tp, np.abs(dtft_psf(h0, fxl, fyl).real) + 1e-7, color=col, lw=1, label=f's = {s_c * L0:.1f}/L')
    a.axhline(abs(np.sinc(L0 * s_c)) + 1e-7, color=col, ls=':', lw=0.8)
a.set_ylim(1e-5, 1.5)
a.set_xlabel('position along the line (perpendicular to motion), cycles/pixel')
a.set_title('(d) |H| along lines PERPENDICULAR to the motion (s = const):\n'
            'solid = discrete PSF, dotted = continuous sinc (exactly constant)')
a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{D}/6_1_psf_otf.png', dpi=130)
plt.close(fig)

# --- synthetic blur + noise (displayed at SNR = 30 dB)
g0 = circ_blur(f, H0)                                                     # noise-free blurred
n30, sig30, snr30 = noise_for_snr(f, 30, np.random.default_rng(SEED + 30))
fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
for j, (img, ttl) in enumerate([(f, 'clean f'), (g0, f'blurred h*f (L={L0:.0f}, θ={TH0:.0f}°, circular)'),
                                (g0 + n30, f'blurred + noise, SNR = 30 dB (σ = {sig30:.4f})\n(clipped for display only)')]):
    show(ax[0, j], img, ttl)
    ax[0, j].add_patch(Rectangle((CROP[1].start, CROP[0].start), 256, 256, fill=False, ec='y', lw=1))
    show(ax[1, j], img[CROP], 'crop')
fig.tight_layout()
fig.savefig(f'{D}/6_1_synthetic_blur.png', dpi=110)
plt.close(fig)
print(f'6.1 done  {time.perf_counter() - T0:.1f}s')

# ============================================================================================
# 6.2  naive inverse filter
# ============================================================================================
EPS = 1e-6
SNR_INV = 40
n40, sig40, snr40 = noise_for_snr(f, SNR_INV, np.random.default_rng(SEED + SNR_INV))
G0 = F * H0[..., None]                                                     # noise-free
Gn = fft2c(g0 + n40)                                                       # noisy (NOT clipped)
Hf = np.where(np.abs(H0) < EPS, EPS * np.where(H0 < 0, -1.0, 1.0), H0)    # floor: eps * e^{j angle H}
n_floor = int(np.sum(np.abs(H0) < EPS))
Finv0 = G0 / Hf[..., None]
Finv = Gn / Hf[..., None]
finv0 = ifft2r(Finv0)
finv = ifft2r(Finv)
Nn = fft2c(n40)
E = Finv - F                                                               # = N/H exactly
err_tot = np.sum(np.abs(E) ** 2)
inv = {
    'snr_db_target': SNR_INV, 'sigma': sig40, 'snr_db_realised': snr40, 'eps_floor': EPS,
    'n_bins_floored': n_floor, 'min_absH': float(np.abs(H0).min()),
    'psnr_blurred_noisy': psnr1(f, g0 + n40),
    'psnr_inverse_noise_free': C.psnr(f, finv0, 1.0),
    'maxabs_err_inverse_noise_free': float(np.abs(finv0 - f).max()),
    'psnr_inverse_noisy(clipped for metric)': psnr1(f, finv),
    'inverse_noisy_range_before_clip': [float(finv.min()), float(finv.max())],
    'inverse_noisy_err_std': float(np.std(finv - f)),
}
# where does the error energy |N/H|^2 sit?  (a) by distance to the predicted zero lines, (b) by |H|
dz = np.abs(S0 * L0 - np.round(S0 * L0))                                   # distance to nearest line, units of 1/L
nz = np.round(S0 * L0) != 0
e2 = np.sum(np.abs(E) ** 2, axis=2)
loc_rows = [['nearest sampled bins (marked in figure)', f'{100 * Zmask.mean():.2f}',
             f'{100 * e2[Zmask].sum() / err_tot:.2f}']]
for tol in (0.02, 0.05, 0.10, 0.25):
    sel = nz & (dz <= tol)
    loc_rows.append([f'|L s - m| <= {tol} (m != 0)', f'{100 * sel.mean():.2f}', f'{100 * e2[sel].sum() / err_tot:.2f}'])
for lo_, hi_ in ((0, 1e-6), (1e-6, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 2)):
    sel = (np.abs(H0) >= lo_) & (np.abs(H0) < hi_)
    loc_rows.append([f'{lo_:g} <= |H| < {hi_:g}', f'{100 * sel.mean():.4f}', f'{100 * e2[sel].sum() / err_tot:.2f}'])
fl = np.abs(H0) < EPS
inv['floored_bins_max_dist_to_zero_line_(units_1/L)'] = float(dz[fl].max()) if n_floor else None
inv['floored_bins_min_radius_cyc_per_px'] = float(rad[fl].min()) if n_floor else None
inv['frac_err_energy_floored_bins'] = float(e2[fl].sum() / err_tot)
inv['frac_err_energy_dist<=0.05'] = float(e2[nz & (dz <= 0.05)].sum() / err_tot)
GY, FinvY, FY, NY = luma(Gn), luma(Finv), luma(F), luma(Nn)
amp_rows = []
for name, sel in (('near-zero bins (marked)', Zmask), ('all other bins', ~Zmask)):
    amp_rows.append([name, int(sel.sum()), float(np.median(np.abs(H0[sel]))), float(np.median(np.abs(GY[sel]))),
                     float(np.median(np.abs(FinvY[sel]))), float(np.median(np.abs(FY[sel]))),
                     float(np.median(np.abs(NY[sel] / Hf[sel])))])
R['6.2'] = dict(inv, amplification=amp_rows, error_location=loc_rows)
T.add(f'6.2 Naive inverse filter, L = {L0:.0f}, θ = {TH0:.0f}°, SNR = {SNR_INV} dB (σ = {sig40:.5f})',
      ['quantity', 'value'], [[k, v if not isinstance(v, list) else f'[{v[0]:.2f}, {v[1]:.2f}]'] for k, v in inv.items()],
      note=f'Floor: |H| < ε = {EPS:g} is replaced by ε·e^(j∠H) = ε·sign(H) (H is real); {n_floor} of {M * N} bins '
           f'were affected. PSNR uses data_range 1; the noisy inverse is clipped to [0,1] only for the metric.')
T.add('6.2 Noise amplification at the sampled near-zero bins (luma spectra, medians)',
      ['bins', '#', '|H|', '|G|', '|F̂_inv|', '|F| (true)', '|N/H|'], amp_rows)
T.add('6.2 Where the inverse-filter error energy Σ|N/H|² is located', ['bin set', '% of bins', '% of error energy'],
      loc_rows, note='s = fx cosθ + fy sinθ; |L s - m| is the distance to the nearest predicted zero line in units of '
                     'the zero spacing 1/L.')

# --- spectra figure
lG = np.log10(np.abs(GY) + 1e-12)
lI = np.log10(np.abs(FinvY) + 1e-12)
fig = plt.figure(figsize=(13, 9.6))
gs = fig.add_gridspec(2, 3)
a = fig.add_subplot(gs[0, 0])
im = show_spec(a, lG, f'(a) log10|G| (luma), noisy blurred, SNR {SNR_INV} dB\nred (one half): predicted zero lines m/L')
draw_zero_lines(a, L0, TH0, 14, half=True, color='r', lw=0.5, alpha=0.8)
plt.colorbar(im, ax=a, fraction=0.046)
a = fig.add_subplot(gs[0, 1])
im = show_spec(a, lI, f'(b) log10|F̂| raw inverse G/H, full range (no clipping)\n'
               f'[{lI.min():.1f}, {lI.max():.1f}]; red (one half): zero lines')
draw_zero_lines(a, L0, TH0, 14, half=True, color='r', lw=0.5, alpha=0.8)
plt.colorbar(im, ax=a, fraction=0.046)
a = fig.add_subplot(gs[0, 2])
lim = 0.1
im = show_spec(a, lI, f'(c) zoom of (b): yellow dots = sampled bins\nnearest the predicted zeros (one half);\nred dashed: theory (other half); cyan: |H| < 1e-4', lim=lim)
zs = np.fft.fftshift(Zmask)
ext = shifted_extent(Zmask.shape)
fxs = np.fft.fftshift(np.fft.fftfreq(N))
fys = -np.fft.fftshift(np.fft.fftfreq(M))
yy, xx = np.nonzero(zs)
keep = (np.abs(fxs[xx]) < lim) & (np.abs(fys[yy]) < lim) & (-fxs[xx] * np.sin(th) + fys[yy] * np.cos(th) < 0)
a.plot(fxs[xx[keep]], fys[yy[keep]], '.', color='yellow', ms=1.2)
yy2, xx2 = np.nonzero(np.fft.fftshift(np.abs(H0) < 1e-4))
k2 = (np.abs(fxs[xx2]) < lim) & (np.abs(fys[yy2]) < lim)
a.plot(fxs[xx2[k2]], fys[yy2[k2]], 's', mfc='none', mec='cyan', ms=3, mew=0.6, label='|H| < 1e-4')
a.legend(fontsize=7, loc='lower left')
draw_zero_lines(a, L0, TH0, 4, lim=lim, half=True, color='r', lw=0.8, ls='--')
plt.colorbar(im, ax=a, fraction=0.046)
# profile along the motion direction: average over a band |perp| <= 0.1 at each s (bincount)
a = fig.add_subplot(gs[1, :2])
perp = -fxg * np.sin(th) + fyg * np.cos(th)
band = (np.abs(perp) <= 0.1) & (np.abs(S0) < 0.35)
sb = np.round(S0[band] * 2000).astype(int)
sb -= sb.min()
cnt = np.bincount(sb)
ok = cnt > 0
sax = (np.arange(len(cnt)) + np.round(S0[band] * 2000).min()) / 2000
for arr, lab, col in ((np.log10(np.abs(H0) + 1e-12), 'log10|H|', 'k'), (lG, 'log10|G|', 'b'),
                      (lI, 'log10|F̂ inverse|', 'r'), (np.log10(np.abs(FY) + 1e-12), 'log10|F| (clean)', 'g')):
    pr = np.bincount(sb, arr[band]) / np.maximum(cnt, 1)
    a.plot(sax[ok], pr[ok], color=col, lw=0.8, label=lab)
for m in range(1, 8):
    a.axvline(m / L0, color='0.5', lw=0.6, ls='--')
    a.axvline(-m / L0, color='0.5', lw=0.6, ls='--')
a.set_xlabel(r'$s=f_x\cos\theta+f_y\sin\theta$ (cycles/pixel); grey dashed = $m/L$, spacing $1/L$ = '
             f'{1 / L0:.4f}')
a.set_title('(d) spectra averaged along the stripe direction (|perpendicular coord| ≤ 0.1): the inverse estimate '
            'spikes exactly at the zeros of H')
a.legend(fontsize=7, ncol=4)
a.set_xlim(-0.35, 0.35)
a = fig.add_subplot(gs[1, 2])
habs = np.abs(H0).ravel()
nh = np.abs(NY / Hf).ravel()
idx = np.random.default_rng(0).choice(habs.size, 60000, replace=False)
a.loglog(habs[idx], nh[idx], ',', alpha=0.4, color='r')
hh = np.logspace(-5, 0, 50)
a.loglog(hh, np.sqrt(M * N * sig40 ** 2 * np.sum(LUMA ** 2)) / hh, 'k--', lw=1, label=r'$\sqrt{E|N|^2}/|H|$')
a.set_xlabel('|H(u,v)|')
a.set_ylabel('|N/H| (luma)')
a.set_title('(e) error term N/H vs |H| (60k random bins)')
a.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{D}/6_2_inverse_spectra.png', dpi=120)
plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(16, 6.5))
for j, (img, ttl) in enumerate([
        (g0 + n40, f'input: blurred + noise (SNR {SNR_INV} dB)\nPSNR {inv["psnr_blurred_noisy"]:.2f} dB'),
        (finv0, f'inverse filter, NO noise\nPSNR {inv["psnr_inverse_noise_free"]:.1f} dB'),
        (finv, f'inverse filter, SNR {SNR_INV} dB (display-clipped)\nPSNR {inv["psnr_inverse_noisy(clipped for metric)"]:.2f} dB, '
               f'raw range [{finv.min():.1f}, {finv.max():.1f}]')]):
    show(ax[0, j], img, ttl)
    show(ax[1, j], img[CROP], 'crop')
ey = luma(finv - f)
sd = ey.std()
for j, (img, ttl) in enumerate([(ey, f'error of noisy inverse (luma), linear ±3σ\n(σ = {sd:.1f}): gratings, wave vector along θ'),
                                (ey[CROP], 'crop of the error')]):
    ax[j, 3].imshow(img, cmap='gray', vmin=-3 * sd, vmax=3 * sd, interpolation='nearest')
    ax[j, 3].set_title(ttl)
    ax[j, 3].axis('off')
fig.tight_layout()
fig.savefig(f'{D}/6_2_inverse_images.png', dpi=110)
plt.close(fig)
del Finv0, Finv, E, G0
print(f'6.2 done  {time.perf_counter() - T0:.1f}s')

# ============================================================================================
# 6.3  Wiener deconvolution, K sweeps at several noise levels
# ============================================================================================
SNRS = [50, 40, 30, 20]
KS = np.logspace(-7, 0, 43)                                                 # 6 values per decade
W_SEEDS = [0, 1, 2]


def golden_logK(fun, a, b, it=18):
    """Maximise fun(10**x) on [a, b] by golden-section search in x = log10 K."""
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = fun(10 ** c), fun(10 ** d)
    for _ in range(it):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = fun(10 ** c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = fun(10 ** d)
    x = (a + b) / 2
    return 10 ** x, fun(10 ** x)


sweep = {}
opt_rows = []
seed_rows = []
HR0 = H0[:, :N // 2 + 1]                                                    # half spectrum (rfft)
for snr in SNRS:
    res_seeds = []
    for sd in W_SEEDS:
        n, sig, snr_r = noise_for_snr(f, snr, np.random.default_rng(SEED + 1000 * sd + snr))
        G = rfft2c(g0 + n)
        fun = lambda K: psnr1(f, wiener_from_rspec(G, HR0, K, (M, N)))
        if sd == 0:
            curve = np.array([fun(K) for K in KS])
            k0 = np.log10(KS[np.argmax(curve)])
            g_in = g0 + n
        else:
            k0 = np.log10(res_seeds[0][0])
        Kopt, Popt = golden_logK(fun, k0 - 0.25, k0 + 0.25, it=12 if sd == 0 else 9)
        res_seeds.append((Kopt, Popt, sig, snr_r))
        if sd == 0:
            fopt = wiener_from_rspec(G, HR0, Kopt, (M, N))
            K_white = sig ** 2 / np.mean(f ** 2)
            K_var = sig ** 2 / np.var(f)
            sweep[snr] = dict(curve=curve, Kopt=Kopt, Popt=Popt, sigma=sig, snr_real=snr_r,
                              K_white=K_white, K_var=K_var,
                              psnr_in=psnr1(f, g_in), ssim_in=ssim1(f, g_in), ssim_opt=ssim1(f, fopt),
                              psnr_Kwhite=fun(K_white), psnr_Kvar=fun(K_var))
            if snr == 30:
                G30 = G.copy()
    ks = np.log10([r_[0] for r_ in res_seeds])
    ps = [r_[1] for r_ in res_seeds]
    s0 = sweep[snr]
    opt_rows.append([snr, f'{s0["snr_real"]:.3f}', f'{s0["sigma"]:.5f}', f'{s0["psnr_in"]:.2f}', f'{s0["ssim_in"]:.4f}',
                     f'{s0["Kopt"]:.3e}', f'{s0["Popt"]:.2f}', f'{s0["ssim_opt"]:.4f}',
                     f'{s0["K_white"]:.1e}', f'{s0["psnr_Kwhite"]:.2f}', f'{s0["K_var"]:.2e}',
                     f'{s0["Kopt"] / s0["K_white"]:.1f}'])
    seed_rows.append([snr, ', '.join(f'{k:.3f}' for k in ks), f'{np.mean(ks):.3f} ± {np.std(ks):.3f}',
                      ', '.join(f'{p:.2f}' for p in ps)])
    print(f'  6.3 SNR {snr}: Kopt {s0["Kopt"]:.3e} PSNR {s0["Popt"]:.2f}  {time.perf_counter() - T0:.1f}s')

snr_arr = np.array(SNRS, float)
lk = np.log10([sweep[s]['Kopt'] for s in SNRS])
slope, icpt = np.polyfit(snr_arr, lk, 1)
lw_ = np.log10([sweep[s]['K_white'] for s in SNRS])
b_fit, a_fit = np.polyfit(lw_, lk, 1)                                       # log Kopt = a + b log K_white
R['6.3'] = {'K_grid': KS, 'snrs': SNRS, 'seeds': W_SEEDS,
            'per_snr': {str(s): {k: v for k, v in sweep[s].items()} for s in SNRS},
            'fit_log10Kopt_vs_SNR_slope_per_dB': slope, 'decades_per_10dB': -10 * slope,
            'fit_log10Kopt_vs_log10Kwhite': {'a': a_fit, 'b': b_fit}}
T.add('6.3 Wiener: PSNR-optimal scalar K at each noise level (seed offset 0; L = 21, θ = 30°)',
      ['SNR target (dB)', 'SNR realised', 'σ', 'PSNR in', 'SSIM in', 'K_opt', 'PSNR(K_opt)', 'SSIM(K_opt)',
       'K_white = σ²/mean f²', 'PSNR(K_white)', 'σ²/var f', 'K_opt / K_white'], opt_rows,
      note=f'K grid: 43 values logspace(-7, 0) (6/decade), then golden-section refinement in log10 K. '
           f'Fit over the four levels: log10 K_opt = {icpt:.3f} {slope:+.4f}·SNR_dB, i.e. K_opt changes by a factor '
           f'10^{-10 * slope:.2f} = {10 ** (-10 * slope):.2f} per 10 dB (the white-spectrum NSR changes by exactly 10x). '
           f'log10 K_opt = {a_fit:.3f} + {b_fit:.3f}·log10 K_white.')
T.add('6.3 Seed robustness of the optimum (3 independent noise draws per level)',
      ['SNR (dB)', 'log10 K_opt per seed', 'mean ± std', 'PSNR(K_opt) per seed'], seed_rows)

# --- sweep figure
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cols = plt.cm.viridis(np.linspace(0, 0.85, len(SNRS)))
for c_, snr in zip(cols, SNRS):
    s0 = sweep[snr]
    ax[0].semilogx(KS, s0['curve'], '-', color=c_, lw=1.3, label=f'SNR {snr} dB')
    ax[0].plot(s0['Kopt'], s0['Popt'], 'o', color=c_, mec='k')
    ax[0].axvline(s0['K_white'], color=c_, ls=':', lw=0.8)
    ax[0].axhline(s0['psnr_in'], color=c_, ls='--', lw=0.6)
ax[0].set_xlabel('K')
ax[0].set_ylabel('PSNR vs clean (dB)')
ax[0].set_title('Wiener K sweep (dots = optimum, dotted = σ²/mean f², dashed = blurred input)\n'
                'left: inverse-filter failure (noise amplification); right: under-deconvolution')
ax[0].legend(fontsize=8)
ax[0].set_ylim(0, None)
ax[1].semilogy(SNRS, [sweep[s]['Kopt'] for s in SNRS], 'ko-', label='K_opt (PSNR)')
ax[1].semilogy(SNRS, [sweep[s]['K_white'] for s in SNRS], 'b^--', label=r'$\sigma^2/\overline{f^2}=10^{-SNR/10}$')
ax[1].semilogy(SNRS, [sweep[s]['K_var'] for s in SNRS], 'gs:', label=r'$\sigma^2/\mathrm{var}(f)$')
ax[1].semilogy(snr_arr, 10 ** (icpt + slope * snr_arr), 'r-', lw=0.8,
               label=f'fit: x{10 ** (-10 * slope):.2f} per -10 dB')
ax[1].set_xlabel('SNR (dB)')
ax[1].set_ylabel('K')
ax[1].set_title('optimum K vs noise level')
ax[1].legend(fontsize=8)
ax[1].invert_xaxis()
fig.tight_layout()
fig.savefig(f'{D}/6_3_wiener_sweep.png', dpi=130)
plt.close(fig)

# --- low / optimal / high K panels at SNR 30 dB
s30 = sweep[30]
panel = [(None, 'input (SNR 30 dB)'), (1e-7, 'K = 1e-7 (≈ inverse filter)'), (1e-3, 'K = 1e-3 (too small: noise)'),
         (s30['Kopt'], f'K_opt = {s30["Kopt"]:.2e}'), (0.25, 'K = 0.25 (too large: residual blur)'), (1.0, 'K = 1 (under-deconv., DC gain 0.5)')]
fig, ax = plt.subplots(2, 6, figsize=(18, 6.4))
panel_rows = []
for j, (K, ttl) in enumerate(panel):
    img = np.fft.irfft2(G30, s=(M, N), axes=(0, 1)) if K is None else wiener_from_rspec(G30, HR0, K, (M, N))
    p_, s_ = psnr1(f, img), ssim1(f, img)
    panel_rows.append([ttl, f'{p_:.2f}', f'{s_:.4f}'])
    show(ax[0, j], img, f'{ttl}\nPSNR {p_:.2f} dB, SSIM {s_:.3f}')
    show(ax[1, j], img[CROP], 'crop')
fig.tight_layout()
fig.savefig(f'{D}/6_3_wiener_panels.png', dpi=100)
plt.close(fig)
T.add('6.3 Image panels at SNR = 30 dB', ['setting', 'PSNR (dB)', 'SSIM'], panel_rows)
del G30
print(f'6.3 done  {time.perf_counter() - T0:.1f}s')


# ============================================================================================
# 6.4  blind estimation of (theta, L) from the log-magnitude spectrum, then Wiener
# ============================================================================================
def hann2(n):
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
    return np.outer(w, w)


def welch_logpower(g, tile=512):
    """log of the Welch-averaged power spectrum: Hann-windowed tile x tile patches with 50 % overlap
    (the window removes the strong '+' cross produced by the image borders); returned UNshifted."""
    Mg, Ng = g.shape
    w = hann2(tile)
    step = tile // 2
    P = np.zeros((tile, tile))
    k = 0
    for r0 in range(0, Mg - tile + 1, step):
        for c0 in range(0, Ng - tile + 1, step):
            p = g[r0:r0 + tile, c0:c0 + tile]
            P += np.abs(np.fft.fft2((p - p.mean()) * w)) ** 2
            k += 1
    return np.log(P / k + 1e-20), k


def radial_detrend(Z, fx, fy, nb):
    r = np.round(np.hypot(fx, fy) * nb).astype(int)
    prof = np.bincount(r.ravel(), Z.ravel()) / np.bincount(r.ravel())
    return Z - prof[r]


def project(Zv, fxv, fyv, phi_deg, tile):
    """Radon-type projection of the (masked, flattened) log spectrum along the lines
    s = fx cos(phi) + fy sin(phi) = const, i.e. along lines PERPENDICULAR to the candidate motion
    direction phi. Coordinate rotation + np.bincount; bins of width 1/tile. Returns s, mean, count."""
    ph = np.deg2rad(phi_deg)
    s = fxv * np.cos(ph) + fyv * np.sin(ph)
    k = np.round(s * tile).astype(np.int64) + tile
    cnt = np.bincount(k, minlength=2 * tile + 1)
    num = np.bincount(k, Zv, minlength=2 * tile + 1)
    return (np.arange(2 * tile + 1) - tile) / tile, num / np.maximum(cnt, 1), cnt


def mad_sigma(img):
    """Noise estimate sigma = median|HH| / 0.6745 from the finest diagonal Haar detail (Donoho)."""
    a = img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]
    d = (a[0::2, 0::2] - a[0::2, 1::2] - a[1::2, 0::2] + a[1::2, 1::2]) / 2
    return float(np.median(np.abs(d)) / 0.6745)


def estimate_motion(g, tile=512, s_lo=None, s_hi=0.40, L_range=(3.0, 80.0)):
    """Blind (theta, L) estimate from the log-magnitude spectrum of a grey image g (float).
    1. Welch log-power (Hann tiles) -> 2. remove the isotropic radial trend -> clip outliers to the
    1..99 % range -> 3. for every candidate angle phi project along the lines perpendicular to phi
    (parallel to the dark stripes) and score the count-weighted variance of the projection; the stripes
    line up only for phi = motion direction -> 4. profile q(s) (symmetrised) at the best phi; L from the
    spacing of its minima: coarse comb search (second difference q((m+-1/2)/L) - q(m/L)), then
    least-squares fit s_m = m * Delta through the located minima, L = 1/Delta -> 5. cepstrum cross-check."""
    tile = min(tile, 1 << int(np.floor(np.log2(min(g.shape)))))
    s_lo = 3.0 / tile if s_lo is None else s_lo
    Z, ntiles = welch_logpower(g, tile)
    fx, fy = freq_grids((tile, tile))
    fx = np.broadcast_to(fx, Z.shape)
    fy = np.broadcast_to(fy, Z.shape)
    Zd = radial_detrend(Z, fx, fy, tile)
    rr = np.hypot(fx, fy)
    msk = (rr >= 2.0 / tile) & (rr <= s_hi + 0.05)
    lo, hi = np.percentile(Zd[msk], [1, 99])
    Zc = np.clip(Zd, lo, hi)
    Zv, fxv, fyv = Zc[msk], fx[msk], fy[msk]
    Zv = Zv - Zv.mean()

    def score(phi):
        s, p, cnt = project(Zv, fxv, fyv, phi, tile)
        use = (np.abs(s) >= s_lo) & (np.abs(s) <= s_hi) & (cnt > 0)
        pm = np.sum(cnt[use] * p[use]) / np.sum(cnt[use])
        return np.sum(cnt[use] * (p[use] - pm) ** 2) / np.sum(cnt[use])

    phis = np.arange(0, 180, 0.5)
    sc = np.array([score(p) for p in phis])
    p0 = phis[np.argmax(sc)]
    fine = np.arange(p0 - 1, p0 + 1.001, 0.05)
    scf = np.array([score(p) for p in fine])
    phi = float(fine[np.argmax(scf)] % 180)
    conf = float(sc.max() / np.median(sc))
    # profile and length
    s, p, cnt = project(Zv, fxv, fyv, phi, tile)
    kpos = np.arange(0, tile + 1)
    q = (p[tile + kpos] * cnt[tile + kpos] + p[tile - kpos] * cnt[tile - kpos]) / \
        np.maximum(cnt[tile + kpos] + cnt[tile - kpos], 1)
    sq = kpos / tile
    good = (sq >= s_lo) & (sq <= s_hi)
    Ls = np.arange(L_range[0], min(L_range[1], tile / 6) + 1e-9, 0.02)

    def comb(L):
        m = np.arange(max(1, int(np.ceil(s_lo * L + 0.5))), int(np.floor(s_hi * L - 0.5)) + 1)
        if len(m) < 2:
            return -np.inf
        qi = lambda x: np.interp(x, sq[good], q[good])
        return float(np.mean(0.5 * (qi((m - 0.5) / L) + qi((m + 0.5) / L)) - qi(m / L)))

    cs = np.array([comb(L) for L in Ls])
    L_comb = float(Ls[np.argmax(cs)])
    # minima localisation and LSQ spacing
    ms, sm, proms = [], [], []
    for m in range(1, int(np.floor(s_hi * L_comb - 0.3)) + 1):
        c = m / L_comb
        if c < s_lo:
            continue
        w_ = (sq >= c - 0.3 / L_comb) & (sq <= c + 0.3 / L_comb)
        ii = np.nonzero(w_)[0]
        if len(ii) < 3:
            continue
        j = ii[np.argmin(q[ii])]
        if j in (ii[0], ii[-1]) or j <= 0 or j >= len(q) - 1:
            continue                                                       # minimum not interior: unreliable
        den = q[j - 1] - 2 * q[j] + q[j + 1]
        off = 0.5 * (q[j - 1] - q[j + 1]) / den if den > 0 else 0.0
        qi = lambda x: np.interp(x, sq[good], q[good])
        prom = 0.5 * (qi((m - 0.5) / L_comb) + qi((m + 0.5) / L_comb)) - q[j]   # depth of the dark stripe
        ms.append(m)
        sm.append((j + off) / tile)
        proms.append(prom)
    ms, sm, proms = np.array(ms, float), np.array(sm), np.array(proms)
    # keep only clearly visible stripes (depth >= 20 % of the deepest); faint ones sit at the noise floor
    keep = proms >= 0.2 * proms.max() if len(proms) else proms.astype(bool)
    if keep.sum() >= 2:
        ms, sm, proms = ms[keep], sm[keep], proms[keep]
    if len(ms) >= 2:
        Delta = float(np.sum(ms * sm) / np.sum(ms * ms))
        L_reg = 1.0 / Delta
    else:
        Delta, L_reg = 1.0 / L_comb, L_comb
    # cepstrum cross-check: negative peak of the power cepstrum at distance L along the motion direction
    cep = np.real(np.fft.ifft2(Z - Z.mean()))
    ds = np.arange(2.0, tile / 4, 0.05)
    ph = np.deg2rad(phi)
    cx, cy = ds * np.cos(ph), -ds * np.sin(ph)                           # (column, row) quefrency offsets
    x0, y0 = np.floor(cx).astype(int), np.floor(cy).astype(int)
    ax_, ay_ = cx - x0, cy - y0
    cv = sum(wt * cep[(y0 + dy) % tile, (x0 + dx) % tile]
             for dy, dx, wt in ((0, 0, (1 - ay_) * (1 - ax_)), (0, 1, (1 - ay_) * ax_),
                                (1, 0, ay_ * (1 - ax_)), (1, 1, ay_ * ax_)))
    L_cep = float(ds[np.argmin(cv)])
    theta = phi if phi <= 90 else phi - 180                                # report in (-90, 90]
    return dict(theta=float(theta), phi=phi, L=float(L_reg), L_comb=L_comb, L_cep=L_cep, Delta=Delta,
                minima_m=ms, minima_s=sm, conf=conf, tile=tile, ntiles=ntiles,
                Z=Z, Zc=Zc, phis=phis, scores=sc, sq=sq, q=q, s_lo=s_lo, s_hi=s_hi, Ls=Ls, comb=cs,
                cep_d=ds, cep_v=cv)


def wiener_rgb(g, L, theta, K, pad):
    """Wiener deconvolution per channel with the motion PSF (L, theta). pad > 0: symmetric extension by
    `pad` pixels before the (circular) FFT deconvolution, cropped afterwards; pad = 0: plain circular."""
    gp = np.pad(g, ((pad, pad), (pad, pad), (0, 0)), mode='symmetric') if pad else g
    H = motion_otf(L, theta, gp.shape[:2])
    out = wiener_from_spec(fft2c(gp), H, K)
    return out[pad:-pad, pad:-pad] if pad else out


def stripe_noise_sigma(g, est, mlist=(1, 2)):
    """Noise estimate from the spectrum itself: on the dark stripes s = m/L the blur has removed (almost)
    all signal, so the Welch power there is the noise floor:  E|DFT(n w)|^2 = sigma^2 sum(w^2).
    Median of the Welch power over the bins within half a bin of the stripes m = 1, 2 (0.02 < |f| < 0.45),
    per colour channel; returns the mean of the three channel sigmas."""
    tile, L, ph = est['tile'], est['L'], np.deg2rad(est['phi'])
    fx, fy = freq_grids((tile, tile))
    sv = fx * np.cos(ph) + fy * np.sin(ph)
    r = np.hypot(fx, fy)
    sel = np.zeros((tile, tile), bool)
    for m in mlist:
        sel |= np.abs(np.abs(sv) - m / L) <= 0.5 / tile
    sel &= (r > 0.02) & (r < 0.45)
    w2 = np.sum(hann2(tile) ** 2)
    sig = [np.sqrt(np.median(np.exp(welch_logpower(g[..., c], tile)[0][sel])) / w2) for c in range(g.shape[2])]
    return float(np.mean(sig)), int(sel.sum())


def K_rule(g, est):
    """K from the estimated noise level, calibrated on the controlled sweep of 6.3:
    log10 K = a + b log10(sigma_hat^2 / mean(g^2))  (least-squares fit of log10 K_opt on log10 K_white),
    sigma_hat = stripe-floor estimate (stripe_noise_sigma)."""
    sig, nb = stripe_noise_sigma(g, est)
    nsr = sig ** 2 / np.mean(g ** 2)
    return float(10 ** (a_fit + b_fit * np.log10(nsr))), sig, float(nsr), nb


def plot_estimate(est, name, title, true=None):
    tile = est['tile']
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3)
    L, phi = est['L'], est['phi']
    ph = np.deg2rad(phi)
    for k, (arr, ttl) in enumerate(((est['Z'], 'log Welch power spectrum (log|G|², Hann tiles)'),
                                    (est['Zc'], 'radially detrended + clipped (input to projection)'))):
        a = fig.add_subplot(gs[0, k])
        show_spec(a, arr, f'({"ab"[k]}) {ttl}\nred: estimated stripes s = m/L, m = ±1..±5', lim=0.35)
        draw_zero_lines(a, L, phi, 5, lim=0.35, half=True, color='r', lw=0.7, ls='--')
        a.annotate('', xy=(0.25 * np.cos(ph), 0.25 * np.sin(ph)), xytext=(0, 0),
                   arrowprops=dict(color='cyan', arrowstyle='->', lw=1.5))
        a.annotate('', xy=(2 / L * np.cos(ph), 2 / L * np.sin(ph)), xytext=(1 / L * np.cos(ph), 1 / L * np.sin(ph)),
                   arrowprops=dict(color='yellow', arrowstyle='<->', lw=1.2))
        a.text(0.02, 0.97, f'cyan: est. motion direction θ = {est["theta"]:.1f}°\nyellow: stripe spacing '
               f'Δ = 1/L = {est["Delta"]:.4f} cyc/px', transform=a.transAxes, color='w', va='top', fontsize=7,
               bbox=dict(fc='k', alpha=0.5))
    a = fig.add_subplot(gs[0, 2])
    a.plot(est['phis'], est['scores'] / est['scores'].max(), 'k-', lw=1)
    a.axvline(est['phi'], color='r', ls='--', lw=0.8, label=f'estimate φ = {est["phi"]:.2f}°')
    if true is not None:
        a.axvline(true[1] % 180, color='g', ls=':', lw=1.5, label=f'true {true[1] % 180:.1f}°')
    a.set_xlabel('candidate motion direction φ (deg, mod 180)')
    a.set_ylabel('variance of projection (normalised)')
    a.set_title(f'(c) direction score; peak/median = {est["conf"]:.1f}')
    a.legend(fontsize=7)
    a = fig.add_subplot(gs[1, :2])
    good = (est['sq'] >= est['s_lo']) & (est['sq'] <= est['s_hi'])
    a.plot(est['sq'][good], est['q'][good], 'k-', lw=1, label='projection profile q(s) (symmetrised)')
    a.plot(est['minima_s'], np.interp(est['minima_s'], est['sq'], est['q']), 'rv', ms=6,
           label='located minima (dark stripes)')
    for m in range(1, int(est['s_hi'] * L) + 1):
        a.axvline(m / L, color='r', lw=0.5, ls='--')
    if true is not None:
        for m in range(1, int(est['s_hi'] * true[0]) + 1):
            a.axvline(m / true[0], color='g', lw=0.5, ls=':')
    a.set_xlabel('s = distance along the motion direction (cycles/pixel)')
    a.set_title(f'(d) profile across the stripes: LSQ fit s_m = mΔ over {len(est["minima_m"])} minima -> '
                f'Δ = {est["Delta"]:.5f}, L = 1/Δ = {L:.2f} px  (red dashed: m/L_est'
                + (f', green dotted: m/L_true, L_true = {true[0]:g}' if true is not None else '') + ')')
    a.legend(fontsize=7)
    a = fig.add_subplot(gs[1, 2])
    a.plot(est['cep_d'], est['cep_v'], 'k-', lw=0.8)
    a.axvline(est['L_cep'], color='r', ls='--', lw=0.8, label=f'cepstrum min: {est["L_cep"]:.2f} px')
    a.axvline(L, color='b', ls=':', lw=1, label=f'spectral L: {L:.2f} px')
    a.set_xlim(0, min(80, est['cep_d'][-1]))
    a.set_xlabel('quefrency along the motion direction (px)')
    a.set_title('(e) power cepstrum cross-check')
    a.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f'{D}/6_4_{name}_spectrum.png', dpi=110)
    plt.close(fig)


def case_study(g, name, title, truth=None, true=None):
    """Full blind pipeline on an RGB image g in [0,1]: estimate (theta, L) on luma, choose K, deblur."""
    t0 = time.perf_counter()
    est = estimate_motion(luma(g))
    L, th_ = est['L'], est['theta']
    K, sig_hat, nsr, nb = K_rule(g, est)
    sig_mad = float(np.mean([mad_sigma(g[..., c]) for c in range(g.shape[2])]))
    pad = int(np.ceil(3 * L))
    plot_estimate(est, name, title, true)
    out = {'theta_est': th_, 'L_est': L, 'L_comb': est['L_comb'], 'L_cepstrum': est['L_cep'],
           'Delta_est': est['Delta'], 'n_minima': len(est['minima_m']), 'direction_confidence': est['conf'],
           'welch_tile': est['tile'], 'welch_ntiles': est['ntiles'],
           'sigma_hat_stripe_floor': sig_hat, 'stripe_bins': nb, 'sigma_hat_haarMAD': sig_mad, 'nsr_hat': nsr, 'K_rule': K, 'pad': pad}
    Kset = [K / 100, K / 10, K, K * 10, K * 100]
    imgs = [wiener_rgb(g, L, th_, k, pad) for k in Kset]
    circ = wiener_rgb(g, L, th_, K, 0)
    fr = imgs[2]
    reblur = circ_blur(np.pad(fr, ((pad, pad), (pad, pad), (0, 0)), mode='symmetric'),
                       motion_otf(L, th_, (g.shape[0] + 2 * pad, g.shape[1] + 2 * pad)))[pad:-pad, pad:-pad]
    resid = luma(np.abs(reblur - g))
    sat = np.any(g >= 0.98, axis=2)
    out['frac_saturated'] = float(sat.mean())
    if truth is not None:
        b = int(np.ceil(2 * L))
        inner = (slice(b, -b), slice(b, -b))
        out['psnr_input'] = psnr1(truth, g)
        out['ssim_input'] = ssim1(truth, g)
        out['psnr_K'] = [psnr1(truth, x) for x in imgs]
        out['psnr_K_interior'] = [psnr1(truth[inner], x[inner]) for x in imgs]
        out['ssim_K_rule'] = ssim1(truth, fr)
        out['psnr_circular_full'] = psnr1(truth, circ)
        out['psnr_circular_interior'] = psnr1(truth[inner], circ[inner])
        bandm = np.ones(g.shape[:2], bool)
        bandm[inner] = False
        out['psnr_border_band_padded'] = C.psnr(truth[bandm], np.clip(fr[bandm], 0, 1), 1.0)
        out['psnr_border_band_circular'] = C.psnr(truth[bandm], np.clip(circ[bandm], 0, 1), 1.0)
        out['border_band_px'] = b
        # oracle K (ground truth known only for the synthetic validation)
        gp = np.pad(g, ((pad, pad), (pad, pad), (0, 0)), mode='symmetric')
        Gp = rfft2c(gp)
        sh = gp.shape[:2]
        He = motion_otf(L, th_, sh)[:, :sh[1] // 2 + 1]
        fun = lambda k: psnr1(truth, wiener_from_rspec(Gp, He, k, sh)[pad:-pad, pad:-pad])
        Kg = np.logspace(-6, 0, 19)
        cur = [fun(k) for k in Kg]
        k0 = np.log10(Kg[int(np.argmax(cur))])
        Ko, Po = golden_logK(fun, k0 - 0.35, k0 + 0.35, it=12)
        out['K_oracle'] = Ko
        out['psnr_K_oracle'] = Po
        if true is not None:
            Ht = motion_otf(true[0], true[1], sh)[:, :sh[1] // 2 + 1]
            funt = lambda k: psnr1(truth, wiener_from_rspec(Gp, Ht, k, sh)[pad:-pad, pad:-pad])
            Kt, Pt = golden_logK(funt, k0 - 0.6, k0 + 0.6, it=12)
            out['K_oracle_truePSF'] = Kt
            out['psnr_K_oracle_truePSF'] = Pt
    # deblur figure: input, K panel crops
    M_, N_ = g.shape[:2]
    cr = (slice(M_ // 2 - 128, M_ // 2 + 128), slice(N_ // 2 - 128, N_ // 2 + 128)) if name != 'validation' else \
        (slice(CROP[0].start - 40, CROP[0].stop - 40), slice(CROP[1].start - 40, CROP[1].stop - 40))
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
    show(ax[0, 0], g, 'input (blurred)')
    ax[0, 0].add_patch(Rectangle((cr[1].start, cr[0].start), 256, 256, fill=False, ec='y', lw=1))
    t_ = f'Wiener, est. PSF (θ={th_:.1f}°, L={L:.2f}), K={K:.2e}'
    if truth is not None:
        t_ += f'\nPSNR {out["psnr_K"][2]:.2f} dB (input {out["psnr_input"]:.2f})'
    show(ax[0, 1], fr, t_)
    show(ax[0, 2], g[cr], 'input crop')
    show(ax[0, 3], fr[cr], f'deblurred crop (K = K_rule)')
    for j, (k, x) in enumerate(zip(Kset[:2] + Kset[3:], imgs[:2] + imgs[3:])):
        lab = f'K = {k:.1e}' + (f'  PSNR {psnr1(truth, x):.2f}' if truth is not None else '')
        show(ax[1, j], x[cr], lab)
    fig.suptitle(f'{title}: blind Wiener deconvolution (symmetric pad {pad} px). Bottom: K sweep '
                 f'K_rule x {{1/100, 1/10, 10, 100}}')
    fig.tight_layout()
    fig.savefig(f'{D}/6_4_{name}_deblur.png', dpi=100)
    plt.close(fig)
    # diagnostics figure: circular vs padded borders, re-blur residual, saturation
    bc = (slice(0, 200), slice(0, 300))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
    show(ax[0], circ[bc], 'top-left corner, circular Wiener (no pad)')
    show(ax[1], fr[bc], f'top-left corner, symmetric pad {pad} px')
    im = ax[2].imshow(resid, cmap='magma', vmin=0, vmax=np.percentile(resid, 99.5))
    ax[2].set_title('|re-blurred estimate - input| (luma):\nwhere the LSI model does not explain the data')
    ax[2].axis('off')
    plt.colorbar(im, ax=ax[2], fraction=0.03)
    ax[3].imshow(sat, cmap='gray')
    ax[3].set_title(f'saturated pixels (any channel >= 0.98): {100 * sat.mean():.2f} %')
    ax[3].axis('off')
    fig.tight_layout()
    fig.savefig(f'{D}/6_4_{name}_diagnostics.png', dpi=100)
    plt.close(fig)
    C.imsave(f'{D}/6_4_{name}_input.png', g, 0, 1)
    C.imsave(f'{D}/6_4_{name}_deblurred.png', np.clip(fr, 0, 1), 0, 1)
    out['runtime_s'] = time.perf_counter() - t0
    return out, est, fr


def synth_realistic(Lw, th_deg, snr, seed, q=90, margin=40):
    """Realistic synthetic blurred 'photo' for validating the blind estimator: motion blur of length 2*Lw
    applied to the FULL-resolution reference (2048 x 3072), then 2x2 block-mean downsampling (=> blur of
    ~Lw px at working resolution, not an exact copy of the estimator's discrete PSF), a 40 px border crop
    (removes all wrap-around, so the image borders are NOT periodic), Gaussian noise at the given SNR,
    8-bit quantisation (clips to [0,1]) and a JPEG round trip (PIL, quality q)."""
    b = C.box_downsample(circ_blur(FULL, motion_otf(2 * Lw, th_deg, FULL.shape[:2])), 2)
    ref = f[margin:-margin, margin:-margin]
    b = b[margin:-margin, margin:-margin]
    n, sig, _ = noise_for_snr(ref, snr, np.random.default_rng(seed))
    b8 = np.clip(np.round((b + n) * 255), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(b8).save(buf, format='JPEG', quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB')).astype(np.float64) / 255.0, ref, sig


def angdiff(a, b):
    d = (a - b) % 180
    return min(d, 180 - d)


# ---------------- 6.4 (A) synthetic validation of the blind pipeline ----------------
VAL = dict(L=17.0, theta=-25.0, snr=35.0, seed=SEED + 640, q=90)
gv, refv, sigv = synth_realistic(VAL['L'], VAL['theta'], VAL['snr'], VAL['seed'], VAL['q'])
val, est_v, frv = case_study(gv, 'validation', f'Synthetic validation (true θ = {VAL["theta"]}°, L = {VAL["L"]:g} px, '
                             f'SNR {VAL["snr"]:g} dB, 8-bit, JPEG q{VAL["q"]})',
                             truth=refv, true=(VAL['L'], VAL['theta']))
val.update({'true': VAL, 'sigma_true': sigv, 'theta_err_deg': angdiff(val['theta_est'], VAL['theta']),
            'L_err_px': val['L_est'] - VAL['L']})
R['6.4_validation'] = val
print(f'6.4 validation done  {time.perf_counter() - T0:.1f}s', val['theta_est'], val['L_est'])
T.add('6.4 Blind estimator on the synthetic validation photo (parameters unknown to the estimator)',
      ['quantity', 'value'],
      [['true θ / L', f'{VAL["theta"]}° / {VAL["L"]} px'],
       ['estimated θ (spectrum projection)', f'{val["theta_est"]:.2f}° (error {val["theta_err_deg"]:.2f}°)'],
       ['estimated L (LSQ minima spacing)', f'{val["L_est"]:.2f} px (error {val["L_err_px"]:+.2f} px), '
                                            f'Δ = {val["Delta_est"]:.5f} cyc/px from {val["n_minima"]} minima'],
       ['L from comb search / cepstrum', f'{val["L_comb"]:.2f} / {val["L_cepstrum"]:.2f} px'],
       ['direction score peak/median', f'{val["direction_confidence"]:.1f}'],
       ['σ true / σ̂ stripe floor / σ̂ Haar-HH MAD', f'{sigv:.5f} / {val["sigma_hat_stripe_floor"]:.5f} / '
                                                   f'{val["sigma_hat_haarMAD"]:.5f}'],
       ['K_rule (from stripe-floor σ̂, 6.3 calibration)', f'{val["K_rule"]:.3e}'],
       ['PSNR input / deblurred (K_rule, est. PSF)', f'{val["psnr_input"]:.2f} / {val["psnr_K"][2]:.2f} dB'],
       ['SSIM input / deblurred', f'{val["ssim_input"]:.4f} / {val["ssim_K_rule"]:.4f}'],
       ['oracle K (est. PSF) / PSNR', f'{val["K_oracle"]:.3e} / {val["psnr_K_oracle"]:.2f} dB'],
       ['oracle K (TRUE PSF) / PSNR', f'{val["K_oracle_truePSF"]:.3e} / {val["psnr_K_oracle_truePSF"]:.2f} dB'],
       ['PSNR for K_rule x {1/100,1/10,1,10,100}', ', '.join(f'{p:.2f}' for p in val['psnr_K'])],
       [f'border band ({val["border_band_px"]} px) PSNR: circular / sym. pad',
        f'{val["psnr_border_band_circular"]:.2f} / {val["psnr_border_band_padded"]:.2f} dB'],
       ['interior PSNR: circular / sym. pad', f'{val["psnr_circular_interior"]:.2f} / {val["psnr_K_interior"][2]:.2f} dB'],
       ['runtime (estimate + 5 deconvolutions + oracle search)', f'{val["runtime_s"]:.1f} s']],
      note='PSNR/SSIM are possible here only because the validation photo is synthetic (ground truth known). '
           'The real self-captured photo has no ground truth and is evaluated qualitatively.')

# extra validation cases (estimator only)
extra = [(9.0, 0.0, 40.0), (25.0, 60.0, 30.0), (33.0, 100.0, 35.0), (12.0, 135.0, 40.0), (21.0, 30.0, 25.0)]
ex_rows = []
for i, (Lt, tht, snr) in enumerate(extra):
    ge, _, _ = synth_realistic(Lt, tht, snr, SEED + 650 + i)
    e = estimate_motion(luma(ge))
    thr = tht if tht <= 90 else tht - 180
    ex_rows.append([f'{thr:g}', f'{Lt:g}', f'{snr:g}', f'{e["theta"]:.2f}', f'{angdiff(e["theta"], tht):.2f}',
                    f'{e["L"]:.2f}', f'{e["L"] - Lt:+.2f}', f'{e["L_comb"]:.2f}', f'{e["L_cep"]:.2f}',
                    f'{e["conf"]:.1f}'])
    if i == 0:
        plot_estimate(e, 'extra_case1', f'extra validation: true θ = {thr:g}°, L = {Lt:g}', (Lt, tht))
R['6.4_extra_validation'] = ex_rows
T.add('6.4 Estimator on additional synthetic cases (full-res blur -> downsample, noise, 8-bit, JPEG q90)',
      ['θ true', 'L true', 'SNR', 'θ est', '|Δθ|', 'L est (LSQ)', 'L err', 'L comb', 'L cepstrum', 'peak/median'],
      ex_rows)
print(f'6.4 extra done  {time.perf_counter() - T0:.1f}s')

# ---------------- 6.4 (B) model-failure demonstrations on the validation image ----------------
fail = {}
# (i) parameter errors -> ringing
padv = int(np.ceil(3 * VAL['L']))
gp = np.pad(gv, ((padv, padv), (padv, padv), (0, 0)), mode='symmetric')
Gp = fft2c(gp)
Kf = val['K_oracle_truePSF']
b_ = int(2 * VAL['L'])
inner = (slice(b_, -b_), slice(b_, -b_))
sens = []
for dL, dth in [(0, 0), (-0.2, 0), (-0.1, 0), (0.1, 0), (0.2, 0), (0.4, 0), (0, 2), (0, 5), (0, 10)]:
    Lx, thx = VAL['L'] * (1 + dL), VAL['theta'] + dth
    x = wiener_from_spec(Gp, motion_otf(Lx, thx, gp.shape[:2]), Kf)[padv:-padv, padv:-padv]
    sens.append([f'{100 * dL:+.0f} %', f'{dth:+g}°', f'{Lx:.1f}', f'{thx:.1f}', f'{psnr1(refv[inner], x[inner]):.2f}'])
    if (dL, dth) == (0.4, 0):
        x_wrongL = x
    if (dL, dth) == (0, 0):
        x_right = x
    if (dL, dth) == (0, 10):
        x_wrongth = x
fail['param_sensitivity'] = sens
T.add(f'6.4 Sensitivity to PSF errors (validation image, true PSF L = {VAL["L"]:g}, θ = {VAL["theta"]}°, '
      f'K = {Kf:.2e}, interior PSNR)', ['L error', 'θ error', 'L used', 'θ used', 'PSNR (dB)'], sens,
      note=f'Input interior PSNR: {psnr1(refv[inner], gv[inner]):.2f} dB.')
# (ii) clipped highlights: scene brighter than the sensor range -> saturation after blurring
gain = 2.0
scene = gain * f
bl = circ_blur(scene, H0)                                                   # L = 21, theta = 30 (known PSF)
nh, sgh, _ = noise_for_snr(np.minimum(scene, 1), 40, np.random.default_rng(SEED + 660))
g_unclip = bl + nh
g_clip = np.minimum(bl, 1.0) + nh
truth_c = scene                                                            # what an ideal deblur would give
Kc = sweep[40]['Kopt']
d_unclip = wiener_from_spec(fft2c(g_unclip), H0, Kc)
d_clip = wiener_from_spec(fft2c(g_clip), H0, Kc)
satm = bl >= 1.0
sat_any = np.any(satm, axis=2)
# band of pixels within L of a saturated region (but not saturated in the scene itself)
near = sat_any.copy()
for _ in range(int(L0)):                                                   # dilation by L px (4-neighbour, NumPy)
    near = near | np.roll(near, 1, 0) | np.roll(near, -1, 0) | np.roll(near, 1, 1) | np.roll(near, -1, 1)
band_s = near & ~np.any(scene >= 1.0, axis=2)
fail['highlights'] = {'gain': gain, 'frac_blurred_saturated': float(sat_any.mean()), 'K': Kc,
                      'rmse_band_unclipped': float(np.sqrt(np.mean((d_unclip - truth_c)[band_s] ** 2))),
                      'rmse_band_clipped': float(np.sqrt(np.mean((d_clip - truth_c)[band_s] ** 2))),
                      'band_px': int(band_s.sum()),
                      'min_value_band_clipped': float(d_clip[band_s].min()),
                      'min_value_band_unclipped': float(d_unclip[band_s].min())}
R['6.4_failure_demos'] = fail
T.add(f'6.4 Clipped highlights (scene x{gain:g}, blur L = 21, θ = 30°, SNR 40 dB, known PSF, K = K_opt(40 dB))',
      ['quantity', 'value'], [[k, v] for k, v in fail['highlights'].items()],
      note='RMSE against the unclipped scene, measured in the band within ~L px of saturated regions '
           '(excluding pixels saturated in the scene itself).')
HC = (slice(395, 545), slice(1040, 1340))                                  # white (saturating) roof edge
VC = (slice(CROP[0].start - 40, CROP[0].stop - 40), slice(CROP[1].start - 40, CROP[1].stop - 40))
fig, ax = plt.subplots(2, 4, figsize=(16, 9))
show(ax[0, 0], x_right[VC], f'true PSF (L={VAL["L"]:g}, θ={VAL["theta"]:g}°)')
show(ax[0, 1], x_wrongL[VC], f'L overestimated by 40 % (L = {1.4 * VAL["L"]:.1f}): ringing\n'
                             f'(spurious sinc zeros => echoes along the motion)')
show(ax[0, 2], x_wrongth[VC], 'θ off by 10°: residual blur + ringing')
show(ax[0, 3], frv[VC], 'blind estimate (est. θ, L, K_rule)')
show(ax[1, 0], g_clip[HC], f'scene x{gain:g}, blurred (L=21, θ=30°), CLIPPED at 1\n'
                          f'({100 * sat_any.mean():.0f} % of pixels saturated)')
show(ax[1, 1], d_unclip[HC], 'Wiener of the UNclipped blur\n(linear model holds)')
show(ax[1, 2], d_clip[HC], 'Wiener of the CLIPPED blur:\nhalos / ringing next to highlights')
dd = luma(d_clip - d_unclip)[HC]
im = ax[1, 3].imshow(dd, cmap='RdBu_r', vmin=-0.4, vmax=0.4)
ax[1, 3].set_title('difference (clipped - unclipped), luma:\nartefact echoes along the motion')
ax[1, 3].axis('off')
plt.colorbar(im, ax=ax[1, 3], fraction=0.046)
fig.suptitle('Model failures: wrong PSF parameters (top) and clipped highlights (bottom; violates linearity)')
fig.tight_layout()
fig.savefig(f'{D}/6_4_failure_modes.png', dpi=100)
plt.close(fig)
print(f'6.4 failure demos done  {time.perf_counter() - T0:.1f}s')

# ---------------- 6.4 (C) the real motion-blurred photo ----------------
# The real-photo case study (blind estimate + all ablations) lives in p6_real.py, which reuses the
# functions above via p6lib.py and writes outputs/P6/6_4_real_* and outputs/P6/tables_real.md.
R['6.4_real'] = 'see p6_real.py / outputs/P6/results_real.json'
T.text('6.4 REAL photo: analysed by code/p6_real.py (outputs/P6/tables_real.md).')

R['runtime_s'] = time.perf_counter() - T0
T.text(f'Total runtime: {R["runtime_s"]:.1f} s on {R["system"].get("cpu", "?")}, NumPy {np.__version__}.')
T.save()
C.save_json(f'{D}/results.json', R)
print(f'done in {R["runtime_s"]:.1f}s')
