"""Problem 5.2(c) on the supplied noisy photo data/my_noisy_photo.jpg: noise characterisation (level,
whiteness, Gaussianity, signal dependence, JPEG structure), white-noise Wiener filtering with the estimated
noise power, and ablations (noise-power estimator, assumed noise power x{0.5,1,2}, coloured-noise Wiener,
Gaussian LPF, bilateral) evaluated with NO-REFERENCE diagnostics. The same pipeline is run on a
'synthetic twin' (clean reference crop + white Gaussian noise of the same sigma), where PSNR/SSIM are
available, to show that the no-reference diagnostics rank the methods correctly. No PSNR/SSIM is reported
for the real photo (no clean, registered reference)."""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import common as C
import p5

D = C.out_dir('P5')
T = C.Tables(D)
T.path = os.path.join(D, 'tables_real.md')
t0 = time.perf_counter()
PATH = os.path.join(C.DATA, 'my_noisy_photo.jpg')

rgb = C.imread_rgb(PATH) / 255.0
gray_exact = bool(np.all(rgb[..., 0] == rgb[..., 1]) and np.all(rgb[..., 1] == rgb[..., 2]))
X = rgb[..., 0][:320, :320]                        # 320 x 320 from the origin: JPEG 8x8 grid stays aligned
im = Image.open(PATH)
q0 = list(im.quantization[0])[:8]
T.add('5.2(c) supplied noisy photo: provenance', ['item', 'value'],
      [['file', 'data/my_noisy_photo.jpg'], ['size', f'{rgb.shape[1]} x {rgb.shape[0]} (analysed: 320 x 320 from the origin)'],
       ['EXIF (camera, exposure, ISO)', 'none present'], ['R = G = B exactly', str(gray_exact)],
       ['JPEG luma quantisation table, first row', str(q0) + ' (very high quality, ~q95)'],
       ['pixels at 0 / at 255', f'{100 * np.mean(rgb[..., 0] <= 0):.2f} % / {100 * np.mean(rgb[..., 0] >= 1):.3f} %']])


# ------------------------------------------------------------------------------------------------
# noise characterisation
# ------------------------------------------------------------------------------------------------
def lag(a, b):
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def characterise(x):
    h = p5.haar_hh(x)
    res, means = p5.detrended_blocks(x, 32)
    sd = np.sqrt((res ** 2).sum((1, 2)) / (32 * 32 - 3))
    sel = sd <= np.percentile(sd, 25)
    r = res[sel]
    rr = r.ravel()
    Pb = np.zeros((32, 32))
    for b in r:
        Pb += np.abs(np.fft.fft2(b)) ** 2
    Pb /= len(r) * 32 * 32
    fr = np.sqrt(np.fft.fftfreq(32)[:, None] ** 2 + np.fft.fftfreq(32)[None, :] ** 2)
    hb = h.reshape(x.shape[0] // 16, 8, x.shape[1] // 16, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mb = x.reshape(x.shape[0] // 16, 16, x.shape[1] // 16, 16).mean((1, 3)).ravel()
    return dict(hh_mad=float(np.median(np.abs(h)) / 0.6745), hh_rms=float(np.sqrt(np.mean(h ** 2))),
                blk_med=float(np.median(sd)), blk_p10=float(np.percentile(sd, 10)),
                rho_h1=lag(r[:, :, :-1], r[:, :, 1:]), rho_v1=lag(r[:, :-1], r[:, 1:]),
                rho_h2=lag(r[:, :, :-2], r[:, :, 2:]), rho_d1=lag(r[:, :-1, :-1], r[:, 1:, 1:]),
                kurt=float(((rr - rr.mean()) ** 4).mean() / rr.var() ** 2),
                blockiness=float(p5.blockiness(x - C.gaussian_blur(x, 1.0))),
                psd=(fr, Pb), nlf=(mb, np.sqrt((hb ** 2).mean(1))), sel_blocks=sel)


# synthetic twin: grey crop of the clean reference (4x4 block mean, 768 x 512) + AWGN of the same sigma
ref_g = p5.load_clean() @ p5.LUMA
ref_g = C.box_downsample(ref_g, 2)[96:416, 224:544]                # 320 x 320 (stone house + orchard)
st = characterise(X)
SIG = st['hh_mad']                                                  # robust white-noise sigma estimate
twin_n = ref_g + np.random.default_rng(5520).standard_normal(ref_g.shape) * SIG
st_t = characterise(twin_n)
tun = C.imread_rgb(os.path.join(C.ROOT, 'Q3', 'tunnel_image.jpg'))[1536:2560, 512:1536] / 255.0 @ p5.LUMA
st_u = characterise(tun)
rows = []
for k, lab in (('hh_mad', 'sigma, Haar-HH MAD (8-bit levels)'), ('hh_rms', 'sigma, Haar-HH RMS'),
               ('blk_med', 'sigma, detrended 32x32 blocks, median'), ('blk_p10', 'sigma, blocks, 10th percentile'),
               ('rho_h1', 'lag-1 horizontal autocorrelation (flattest 25 % blocks)'), ('rho_v1', 'lag-1 vertical'),
               ('rho_d1', 'lag-1 diagonal'), ('rho_h2', 'lag-2 horizontal'), ('kurt', 'kurtosis of flat-block residuals (Gaussian = 3)'),
               ('blockiness', '8x8-grid blockiness of the high-pass residual (1 = none)')):
    sc = 255 if k.startswith(('hh', 'blk_m', 'blk_p')) else 1
    rows.append([lab, st[k] * sc, st_t[k] * sc, st_u[k] * sc])
T.add('5.2(c) noise characterisation: supplied photo vs synthetic twin (clean reference + AWGN of the estimated sigma) '
      'vs the low-light phone JPEG (tunnel photo, luma)', ['statistic', 'supplied photo', 'synthetic twin (AWGN)', 'phone JPEG (tunnel)'], rows,
      note='The block estimates are inflated by texture (no 32x32 block of a natural image is perfectly flat); the Haar '
           'diagonal detail is the robust white-noise estimator and is used as sigma_hat below.')
mb, sb = st['nlf']
rows = []
for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .6), (.6, 1.01)):
    q = (mb >= lo) & (mb < hi)
    rows.append([f'{255 * lo:.0f}-{min(255, 255 * hi):.0f}', int(q.sum()), float(np.median(sb[q]) * 255) if q.any() else '-'])
T.add('5.2(c) supplied photo: noise level function (Haar-HH RMS in 16x16 blocks vs block mean)',
      ['block mean (8-bit)', '# blocks', 'median noise sigma'], rows)


# ------------------------------------------------------------------------------------------------
# denoisers (all non-oracle: parameters come from sigma_hat only)
# ------------------------------------------------------------------------------------------------
def coloured_wiener(x, sel_blocks, R):
    """Wiener with a NON-white noise PSD estimated from the periodograms of the flattest detrended 32x32
    blocks (radially averaged), instead of the flat sigma^2."""
    res, _ = p5.detrended_blocks(x, 32)
    Pb = np.zeros((32, 32))
    for b in res[sel_blocks]:
        Pb += np.abs(np.fft.fft2(b)) ** 2
    Pb /= sel_blocks.sum() * 32 * 32                                # per-pixel PSD estimate S_nn(f)
    fr = np.sqrt(np.fft.fftfreq(32)[:, None] ** 2 + np.fft.fftfreq(32)[None, :] ** 2)
    kb = np.round(fr * 32).astype(int)
    prof = np.bincount(kb.ravel(), Pb.ravel()) / np.bincount(kb.ravel())
    prof[0] = prof[1]                                                # plane removal kills the lowest bin
    Snn_rho = np.interp(R.rho, np.arange(len(prof)) / 32, prof)
    Fc = C.pad_spectrum(x, 'reflect')
    Snn = R.P * R.Q * Snn_rho * R.mult
    Sff_r = np.maximum(p5.smooth_radial(R.mean(np.abs(Fc) ** 2 - Snn)), 1e-3 * R.P * R.Q * prof.mean())
    W = Sff_r[R.k] / np.maximum(Sff_r[R.k] + Snn, 1e-300)
    return C.apply_centred(Fc, W, x.shape), (np.arange(len(prof)) / 32, prof)


def run_methods(x, sig, sel_blocks, sig_block):
    R = p5.Radial(2 * x.shape[0], 2 * x.shape[1])
    Fc = [C.pad_spectrum(x, 'reflect')]
    out = {}
    for a in (0.5, 1.0, 2.0):
        o, sff, W = p5.wiener_rgb(Fc, sig ** 2, R, x.shape, alpha=a)
        out[f'Wiener white, alpha={a:g}'] = o[..., 0]
        if a == 1.0:
            Wr = W[0]
    o, _, _ = p5.wiener_rgb(Fc, sig_block ** 2, R, x.shape)
    out['Wiener white, sigma = block median'] = o[..., 0]
    out['Wiener coloured S_nn(f)'], psd_prof = coloured_wiener(x, sel_blocks, R)
    k = int(np.argmax(Wr <= 0.5))
    f_half = float(R.centres[k])
    out[f'Gaussian LPF, f0 = W_half = {f_half:.3f}'] = C.apply_centred(Fc[0], p5.lpf_H('gaussian', R.rho, f_half), x.shape)
    out['Bilateral, s_s=1.5, s_r=3 sigma'] = C.bilateral(x, 1.5, 3 * sig)
    out['Bilateral, s_s=2, s_r=2 sigma'] = C.bilateral(x, 2.0, 2 * sig)
    return out, (R.centres, Wr), f_half, psd_prof


def diagnostics(x, o, sig, sel_blocks):
    """No-reference diagnostics: residual r = x - o (the 'method noise')."""
    r = x - o
    res_o, _ = p5.detrended_blocks(o, 32)
    left = np.sqrt((res_o[sel_blocks] ** 2).mean())                 # noise left in the flattest blocks
    gy, gx = np.gradient(C.gaussian_blur(o, 1.0))
    gm = np.hypot(gx, gy)
    e = C.gaussian_blur(r ** 2, 2.0)
    leak = float(np.corrcoef(e.ravel(), gm.ravel())[0, 1])         # residual energy concentrated on edges
    return [float(r.std() / sig), lag(r[:, :-1], r[:, 1:]), leak, float(left / sig)]


DIAG = ['residual std / sigma_hat', 'residual lag-1 autocorr.', 'edge leakage corr(|r|^2, |grad|)',
        'noise left in flat blocks / sigma_hat']
outs, Wcurve, f_half, psd_prof = run_methods(X, SIG, st['sel_blocks'], st['blk_med'])
rows = [[k] + diagnostics(X, o, SIG, st['sel_blocks']) for k, o in outs.items()]
T.add(f'5.2(c) supplied photo: denoising ablation, sigma_hat = {255 * SIG:.2f} (Haar-HH MAD). No-reference diagnostics only',
      ['method'] + DIAG, rows,
      note='Ideal white-noise removal: residual std / sigma_hat ~ 1, residual autocorrelation ~ 0, edge leakage ~ 0, '
           'little noise left. Over-smoothing raises the residual std above sigma and makes the residual correlated and edge-aligned.')
outs_t, _, fh_t, _ = run_methods(twin_n, st_t['hh_mad'], st_t['sel_blocks'], st_t['blk_med'])
rows = []
for k, o in outs_t.items():
    rows.append([k, C.psnr(ref_g, np.clip(o, 0, 1), 1.0), C.ssim(np.clip(o, 0, 1), ref_g, 1.0)]
                + diagnostics(twin_n, o, st_t['hh_mad'], st_t['sel_blocks']))
rows.insert(0, ['noisy input', C.psnr(ref_g, np.clip(twin_n, 0, 1), 1.0), C.ssim(np.clip(twin_n, 0, 1), ref_g, 1.0), '-', '-', '-', '-'])
T.add(f'5.2(c) synthetic twin (clean reference crop + AWGN, sigma = {255 * SIG:.2f}): same pipeline, PSNR/SSIM available',
      ['method', 'PSNR (dB)', 'SSIM'] + DIAG, rows,
      note='Used only to check which no-reference diagnostic tracks the true quality; see the rank-correlation table.')


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


arr = np.array([r[1:] for r in rows[1:]], float)
srows = [[DIAG[j], spearman(arr[:, 2 + j], arr[:, 0]), spearman(arr[:, 2 + j], arr[:, 1])] for j in range(4)]
srows.append(['|residual std / sigma - 0.9|', spearman(np.abs(arr[:, 2] - 0.9), arr[:, 0]), spearman(np.abs(arr[:, 2] - 0.9), arr[:, 1])])
T.add('5.2(c) synthetic twin: Spearman rank correlation of each no-reference diagnostic with the true PSNR / SSIM (8 methods)',
      ['diagnostic', 'rho with PSNR', 'rho with SSIM'], srows)

# ------------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------------
keys = ['Wiener white, alpha=1', 'Wiener white, alpha=0.5', 'Wiener white, alpha=2', 'Wiener coloured S_nn(f)',
        [k for k in outs if k.startswith('Gaussian')][0], 'Bilateral, s_s=1.5, s_r=3 sigma']
cr = (slice(40, 200), slice(60, 220))                                # face
fig, ax = plt.subplots(3, 7, figsize=(24, 10.5))
ax[0, 0].imshow(X, cmap='gray', vmin=0, vmax=1); ax[0, 0].set_title('supplied noisy photo (320x320)')
ax[1, 0].imshow(X[cr], cmap='gray', vmin=0, vmax=1, interpolation='nearest'); ax[1, 0].set_title('crop (face)')
ax[2, 0].axis('off')
for j, k in enumerate(keys):
    ax[0, j + 1].imshow(np.clip(outs[k], 0, 1), cmap='gray', vmin=0, vmax=1); ax[0, j + 1].set_title(k, fontsize=9)
    ax[1, j + 1].imshow(np.clip(outs[k][cr], 0, 1), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    ax[2, j + 1].imshow((X - outs[k]), cmap='gray', vmin=-3 * SIG, vmax=3 * SIG)
    ax[2, j + 1].set_title('residual (method noise), ±3σ', fontsize=9)
for a in ax.ravel():
    a.axis('off')
fig.tight_layout(); fig.savefig(f'{D}/5_2c_own_denoising.png', dpi=80); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
for s_, lab, c in ((st, 'supplied photo', 'C0'), (st_t, 'synthetic twin (AWGN)', 'C1'), (st_u, 'phone JPEG (tunnel)', 'C2')):
    fr, Pb = s_['psd']
    kb = np.round(fr * 32).astype(int)
    prof = np.bincount(kb.ravel(), Pb.ravel()) / np.bincount(kb.ravel())
    sig2 = s_['hh_mad'] ** 2
    ax[0].plot(np.arange(len(prof))[1:] / 32, prof[1:] / sig2, 'o-', color=c, label=lab)
    m_, s__ = s_['nlf']
    ax[1].scatter(255 * m_, 255 * s__ / (255 * s_['hh_mad']), s=6, color=c, alpha=0.5, label=lab)
ax[0].axhline(1, color='k', lw=0.6); ax[0].set_xlabel('radial frequency (cycles/px)'); ax[0].set_yscale('log')
ax[0].set_title('noise PSD from the flattest blocks / sigma_hat² (white = 1)'); ax[0].legend(fontsize=8)
ax[1].axhline(1, color='k', lw=0.6); ax[1].set_xlabel('block mean (8-bit)'); ax[1].set_ylabel('block noise sigma / sigma_hat')
ax[1].set_title('noise level function (signal dependence)'); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 3)
h = p5.haar_hh(X)[st['sel_blocks'].reshape(10, 10).repeat(16, 0).repeat(16, 1)] / SIG
ax[2].hist(h, bins=80, density=True, alpha=0.6, label='supplied photo: HH detail / sigma_hat (flat blocks)')
zz = np.linspace(-5, 5, 400); ax[2].plot(zz, np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi), 'k', label='N(0,1)')
ax[2].set_yscale('log'); ax[2].set_ylim(1e-4, 1); ax[2].legend(fontsize=8); ax[2].set_title('noise distribution')
ax[3].plot(*Wcurve, label='Wiener W(ρ), white S_nn'); ax[3].axvline(f_half, color='k', ls=':', label=f'W = 1/2 at {f_half:.3f} c/px')
ax[3].set_xlabel('ρ (cycles/px)'); ax[3].legend(fontsize=8); ax[3].set_title('Wiener gain for the supplied photo'); ax[3].set_xlim(0, 0.7)
fig.tight_layout(); fig.savefig(f'{D}/5_2c_own_noise_analysis.png', dpi=90); plt.close(fig)
C.save_json(f'{D}/results_real.json', {'sigma_hat': SIG * 255, 'f_half': f_half, 'gray_exact': gray_exact,
                                       'stats': {k: v for k, v in st.items() if k not in ('psd', 'nlf', 'sel_blocks')},
                                       'runtime_s': time.perf_counter() - t0})
T.save()
print('done', time.perf_counter() - t0)
