"""Problem 5 - The Wiener filter as an MMSE denoiser, and tests of its assumptions.

Everything the problem asks us to implement (Wiener filter, PSD estimation, low-pass filters, bilateral
filter, PSNR/SSIM, noise estimation) is NumPy array arithmetic + numpy.fft. skimage is called exactly once,
through C.check_ssim, to verify our SSIM. Run:  python p5.py   (deterministic; ~10 min on a Ryzen 5 5600H,
the parameter sweeps run in 6 worker processes).
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np

import common as C

OUTD = C.out_dir('P5')
REF = os.path.join(C.ROOT, 'Q5,6', 'reference_image.jpg')
OWN_PHOTO = os.path.join(C.ROOT, 'data', 'my_noisy_photo.jpg')
STANDIN = os.path.join(C.ROOT, 'Q3', 'tunnel_image.jpg')

SIGMAS = [5, 10, 20, 40]                      # 8-bit intensity levels
SEEDS = {5: 5005, 10: 5010, 20: 5020, 40: 5040}  # one fixed realisation per sigma, shared by every method
DRHO = 1.0 / 1024                              # radial bin width (cycles / pixel) for PSD averaging
EPS_FLOOR = 1e-3                               # Sff floor = EPS_FLOOR * (assumed noise power)
SMOOTH_FROM, SMOOTH_W = 16, 9                  # radial Sff estimate: 9-bin moving average for rho >= 16/1024
F0_GRID = np.geomspace(0.03, 0.6, 32)          # LPF half-amplitude radius grid (cycles/pixel), ratio 1.10
BIL_SS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]           # bilateral spatial sigma grid (pixels)
BIL_K = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]            # bilateral range sigma grid, in multiples of the noise sigma
BIL_TUNE = (slice(256, 768), slice(512, 1024))  # central 512 x 512 crop used to tune the bilateral filter
BIL_ROT = (2.0, 2.0)                           # rule-of-thumb (non-oracle) bilateral: sigma_s = 2, sigma_r = 2 sigma
NWORK = 6
if os.environ.get('P5_QUICK'):                 # smoke-test mode (not used for reported numbers)
    F0_GRID = np.geomspace(0.05, 0.4, 4); BIL_SS = [1.0]; BIL_K = [2.0, 3.0]

# display / analysis windows on the 1024 x 1536 reference
WIN = {'wall': (slice(420, 676), slice(1100, 1356)),       # stone wall + beam (edges, texture)
       'orchard': (slice(560, 816), slice(640, 896)),      # apples and leaves (fine texture)
       'ridge': (slice(180, 436), slice(160, 416))}        # mountain ridge against cloudy sky (smooth + edge)
PROF_ROWS, PROF_COLS = slice(470, 590), slice(1200, 1204)  # vertical profile across mortar lines of the wall
EDGE_WIN = (slice(440, 620), slice(1110, 1290))

METHODS = ['noisy', 'wiener_est', 'wiener_oracle', 'gaussian', 'butterworth', 'bilateral', 'bilateral_rot']
LABEL = {'noisy': 'Noisy input (clipped)', 'wiener_est': 'Wiener, estimated Sff (non-oracle)',
         'wiener_oracle': 'Wiener, Sff from clean image (ORACLE)', 'gaussian': 'Gaussian LPF (oracle-tuned D0)',
         'butterworth': 'Butterworth n=2 LPF (oracle-tuned D0)', 'bilateral': 'Bilateral (oracle-tuned)',
         'bilateral_rot': 'Bilateral, rule of thumb (non-oracle)'}
SHORT = {'noisy': 'noisy', 'wiener_est': 'Wiener (est.)', 'wiener_oracle': 'Wiener (oracle)',
         'gaussian': 'Gaussian LPF*', 'butterworth': 'Butterworth LPF*', 'bilateral': 'Bilateral*',
         'bilateral_rot': 'Bilateral (RoT)'}
COL = {'noisy': '0.6', 'wiener_est': 'C0', 'wiener_oracle': 'navy', 'gaussian': 'C2', 'butterworth': 'C1',
       'bilateral': 'C3', 'bilateral_rot': 'C6'}
LUMA = np.array([0.299, 0.587, 0.114])


# ============================================================================================
# data
# ============================================================================================
def load_clean():
    """Reference RGB -> float [0,1] -> 2 x 2 block mean -> 1024 x 1536 x 3."""
    return C.box_downsample(C.imread_rgb(REF) / 255.0, 2)


def noise_field(shape, s):
    return np.random.default_rng(SEEDS[s]).standard_normal(shape) * (s / 255.0)


# ============================================================================================
# frequency grids, radial averaging, mirror-padding noise power
# ============================================================================================
class Radial:
    """Centred (fftshift) frequency grid of a padded P x Q spectrum with isotropic normalised radius
    rho = sqrt((u/P)^2 + (v/Q)^2) in cycles/pixel and annular bins of width DRHO."""
    def __init__(self, P, Q):
        fu = (np.arange(P) - P // 2) / P
        fv = (np.arange(Q) - Q // 2) / Q
        self.P, self.Q = P, Q
        self.rho = np.sqrt(fu[:, None] ** 2 + fv[None, :] ** 2)
        self.k = (self.rho / DRHO).astype(np.int64)
        self.nb = int(self.k.max()) + 1
        self.cnt = np.bincount(self.k.ravel(), minlength=self.nb)
        self.centres = (np.arange(self.nb) + 0.5) * DRHO
        # E|N(u,v)|^2 / (PQ sigma^2) for white noise after symmetric (mirror) extension to 2M x 2N:
        # 1 everywhere except the zero-frequency lines u = 0, v = 0 (factor 2 each) and the Nyquist lines
        # u = M, v = N (factor 0: a mirror-extended sequence has no Nyquist component); see report.
        # After fftshift, u = 0 sits at row P/2 and u = M (= -M) at row 0.
        m = np.ones((P, Q))
        m[P // 2, :] *= 2.0
        m[:, Q // 2] *= 2.0
        m[0, :] = 0.0
        m[:, 0] = 0.0
        self.mult = m

    def mean(self, a):
        return np.bincount(self.k.ravel(), weights=np.asarray(a).ravel(), minlength=self.nb) / np.maximum(self.cnt, 1)


def spectra(img):
    """Per-channel centred spectra of the mirror-extended (2M x 2N) image (the Problem 2 pipeline, pad='reflect')."""
    return [C.pad_spectrum(img[..., c], 'reflect') for c in range(img.shape[2])]


def lpf_H(kind, rho, f0):
    """Problem 2 low-pass formulas on the isotropic grid; f0 = half-amplitude radius in cycles/pixel.
    For a square P x P grid this is exactly C.make_filter(kind, P, D0 = f0 * P) (checked in main)."""
    if kind == 'gaussian':
        return np.exp(-rho ** 2 / (2.0 * (C.matched_gaussian_D0(f0)) ** 2))
    return 1.0 / (1.0 + (rho / f0) ** 4)        # Butterworth, n = 2


# ============================================================================================
# Wiener filter
# ============================================================================================
def smooth_radial(p, k0=SMOOTH_FROM, w=SMOOTH_W):
    """Centred moving average of a radial profile over w bins, applied only from bin k0 on (the steep
    low-frequency part, where the spectrum changes by decades per bin, is left unsmoothed)."""
    out = p.copy()
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(p)])
    for i in range(k0, len(p)):
        lo, hi = max(i - h, 0), min(i + h + 1, len(p))
        out[i] = (c[hi] - c[lo]) / (hi - lo)
    return out


def wiener_W(Fc, s2, R, alpha=1.0, Sff_r=None, Sff_fix=None):
    """W = Sff / (Sff + alpha * Snn) for one channel.
    Snn(u,v) = P Q s2 * mult(u,v) (white noise of variance s2, mirror extension), in unnormalised DFT units.
    Sff (radial) = radial mean of (|G|^2 - alpha * Snn), floored at EPS_FLOOR * alpha * P Q s2  [estimated]
    or a supplied radial profile Sff_r [oracle], or Sff_fix (estimate held fixed while alpha varies)."""
    P, Q = Fc.shape
    Snn = (P * Q * s2) * R.mult
    if Sff_r is None:
        if Sff_fix is not None:
            Sff_r = Sff_fix
        else:
            Sff_r = np.maximum(smooth_radial(R.mean(np.abs(Fc) ** 2 - alpha * Snn)), EPS_FLOOR * alpha * P * Q * s2)
    Sff = Sff_r[R.k]
    return Sff / np.maximum(Sff + alpha * Snn, 1e-300), Sff_r   # 0/0 only on Nyquist lines, where G = 0


def wiener_rgb(Fcs, s2, R, shape, alpha=1.0, oracle_r=None, fix_r=None):
    """Apply the Wiener filter per channel. s2 may be a scalar or a per-channel list.
    Returns output (unclipped), radial Sff per channel, radial W per channel."""
    out, sffs, ws = [], [], []
    for c, Fc in enumerate(Fcs):
        sc = s2[c] if np.ndim(s2) else s2
        W, Sr = wiener_W(Fc, sc, R, alpha, None if oracle_r is None else oracle_r[c],
                         None if fix_r is None else fix_r[c])
        out.append(C.apply_centred(Fc, W, shape))
        sffs.append(Sr)
        ws.append(Sr / (Sr + alpha * R.P * R.Q * sc))
    return np.stack(out, -1), sffs, ws


def lpf_rgb(Fcs, H, shape):
    return np.stack([C.apply_centred(Fc, H, shape) for Fc in Fcs], -1)


# ============================================================================================
# metrics and helpers
# ============================================================================================
def metrics(clean, x, ssim=True):
    xc = np.clip(x, 0, 1)
    return {'psnr': C.psnr(clean, xc, 1.0), 'ssim': C.ssim(clean, xc, 1.0) if ssim else None}


def edge_masks(clean):
    y = C.gaussian_blur(clean @ LUMA, 1.0)
    gx = np.zeros_like(y); gy = np.zeros_like(y)
    gx[:, 1:-1] = (y[:, 2:] - y[:, :-2]) / 2
    gy[1:-1, :] = (y[2:, :] - y[:-2, :]) / 2
    g = np.hypot(gx, gy)
    return g >= np.percentile(g, 90), g <= np.percentile(g, 50)


def region_err(clean, x, masks):
    e2 = ((np.clip(x, 0, 1) - clean) ** 2).sum(-1)
    edge, flat = masks
    return {'mse_all': e2.mean() / 3, 'mse_edge': e2[edge].mean() / 3, 'mse_flat': e2[flat].mean() / 3,
            'share_edge': e2[edge].sum() / e2.sum()}


# ============================================================================================
# worker jobs (run in separate processes)
# ============================================================================================
_CACHE = {}


def _ctx():
    if 'clean' not in _CACHE:
        clean = load_clean()
        _CACHE['clean'] = clean
        M, N = clean.shape[:2]
        _CACHE['R'] = Radial(2 * M, 2 * N)
    return _CACHE['clean'], _CACHE['R']


def job_lpf(args):
    s, kind, f0s = args
    clean, R = _ctx()
    Fcs = spectra(clean + noise_field(clean.shape, s))
    return [(f0, C.psnr(clean, np.clip(lpf_rgb(Fcs, lpf_H(kind, R.rho, f0), clean.shape[:2]), 0, 1), 1.0))
            for f0 in f0s]


def job_bil(args):
    s, ss, k = args
    clean, _ = _ctx()
    noisy = clean + noise_field(clean.shape, s)
    t0 = time.perf_counter()
    out = C.bilateral(noisy[BIL_TUNE], ss, k * s / 255.0)
    return s, ss, k, C.psnr(clean[BIL_TUNE], np.clip(out, 0, 1), 1.0), time.perf_counter() - t0


def job_final(args):
    s, prm = args
    clean, R = _ctx()
    shape = clean.shape[:2]
    noise = noise_field(clean.shape, s)
    noisy = clean + noise
    masks = edge_masks(clean)
    outs, tim = {}, {}
    t = time.perf_counter()
    Fcs = spectra(noisy)
    tim['fft'] = time.perf_counter() - t
    s2 = (s / 255.0) ** 2
    t = time.perf_counter()
    outs['wiener_est'], sff_est, w_est = wiener_rgb(Fcs, s2, R, shape)
    tim['wiener_est'] = time.perf_counter() - t + tim['fft']
    Fclean = spectra(clean)
    sff_or = [R.mean(np.abs(F) ** 2) for F in Fclean]
    pg_noisy = [R.mean(np.abs(F) ** 2) for F in Fcs]
    pg_clean = sff_or
    del Fclean
    outs['wiener_oracle'], _, w_or = wiener_rgb(Fcs, s2, R, shape, oracle_r=sff_or)
    for kind in ('gaussian', 'butterworth'):
        t = time.perf_counter()
        outs[kind] = lpf_rgb(Fcs, lpf_H(kind, R.rho, prm[kind]), shape)
        tim[kind] = time.perf_counter() - t + tim['fft']
    # zero-padded Problem 2 pipeline at the same tuned D0 (to justify the mirror padding choice)
    zp = {}
    for kind in ('gaussian', 'butterworth'):
        H = lpf_H(kind, R.rho, prm[kind])
        xz = np.stack([C.apply_centred(C.pad_spectrum(noisy[..., c], 'zero'), H, shape) for c in range(3)], -1)
        zp[kind] = metrics(clean, xz)
    del Fcs
    t = time.perf_counter()
    outs['bilateral'] = C.bilateral(noisy, prm['bil_ss'], prm['bil_k'] * s / 255.0)
    tim['bilateral'] = time.perf_counter() - t
    t = time.perf_counter()
    outs['bilateral_rot'] = C.bilateral(noisy, BIL_ROT[0], BIL_ROT[1] * s / 255.0)
    tim['bilateral_rot'] = time.perf_counter() - t
    outs['noisy'] = noisy
    met = {m: metrics(clean, outs[m]) for m in METHODS}
    reg = {m: region_err(clean, outs[m], masks) for m in METHODS}
    crops = {m: {w: np.clip(outs[m][WIN[w]], 0, 1) for w in WIN} for m in METHODS}
    edgec = {m: np.clip(outs[m][EDGE_WIN], 0, 1) for m in METHODS}
    prof = {m: (np.clip(outs[m][PROF_ROWS, PROF_COLS], 0, 1) @ LUMA).mean(1) for m in METHODS}
    ret = dict(sigma=s, metrics=met, region=reg, crops=crops, edgec=edgec, prof=prof, zeropad=zp, time=tim,
               sff_est=sff_est, w_est=w_est, w_or=w_or, pg_noisy=pg_noisy, pg_clean=pg_clean,
               unclipped_frac=float(np.mean((noisy < 0) | (noisy > 1))))
    if s == 20:
        ret['full'] = {m: outs[m] for m in ('wiener_est', 'bilateral')}
    return ret


# ============================================================================================
# real-noise helpers
# ============================================================================================
def haar_hh(x):
    """Diagonal Haar detail of 2 x 2 blocks, (a - b - c + d) / 2: variance sigma^2 for white noise."""
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return (a - b - c + d) / 2.0


def detrended_blocks(x, B=32):
    """Split a 2-D array into B x B blocks and remove the least-squares plane a + b*x + c*y from each.
    Returns residuals (nblocks, B, B), block means and the block index grid shape."""
    H, W = x.shape[0] // B * B, x.shape[1] // B * B
    blk = x[:H, :W].reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(-1, B * B)
    yy, xx = np.mgrid[0:B, 0:B]
    X = np.stack([np.ones(B * B), xx.ravel(), yy.ravel()], 1)
    proj = np.eye(B * B) - X @ np.linalg.pinv(X)
    res = blk @ proj.T
    return res.reshape(-1, B, B), blk.mean(1)


def ycbcr(x):
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([0.299 * R + 0.587 * G + 0.114 * B, -0.168736 * R - 0.331264 * G + 0.5 * B,
                     0.5 * R - 0.418688 * G - 0.081312 * B], -1)


def log_spec2d(r):
    """log10 periodogram of a (Hann-windowed) 2-D array, centred."""
    M, N = r.shape
    w = np.outer(np.hanning(M), np.hanning(N))
    F = np.fft.fftshift(np.fft.fft2((r - r.mean()) * w))
    return np.log10(np.abs(F) ** 2 + 1e-30)


def blockiness(r, B=8):
    """Mean |horizontal + vertical first difference| across 8-px grid lines / elsewhere (1 for no grid)."""
    dh = np.abs(np.diff(r, axis=1)); dv = np.abs(np.diff(r, axis=0))
    jh = (np.arange(1, r.shape[1]) % B) == 0
    jv = (np.arange(1, r.shape[0]) % B) == 0
    on = np.concatenate([dh[:, jh].ravel(), dv[jv, :].ravel()]).mean()
    off = np.concatenate([dh[:, ~jh].ravel(), dv[~jv, :].ravel()]).mean()
    return on / off


def noise_stats(x, sat_hi=0.98, B=32, frac=0.25):
    """Noise statistics from flat blocks: detrended block std per channel, lag-1 autocorrelations
    and inter-channel correlation from the `frac` lowest-std unsaturated blocks."""
    res, means, ok = [], [], None
    for c in range(3):
        r, m = detrended_blocks(x[..., c], B)
        res.append(r); means.append(m)
        mx = x[..., c][:x.shape[0] // B * B, :x.shape[1] // B * B].reshape(
            x.shape[0] // B, B, x.shape[1] // B, B).max(axis=(1, 3)).ravel()
        okc = mx < sat_hi
        ok = okc if ok is None else ok & okc
    res = np.array(res)                                    # (3, nblk, B, B)
    std = np.sqrt((res ** 2).sum(axis=(2, 3)) / (B * B - 3))   # (3, nblk)
    lum = std.mean(0)
    sel = ok & (lum <= np.percentile(lum[ok], 100 * frac))
    r = res[:, sel]
    v = (r ** 2).mean(axis=(1, 2, 3))
    lag = lambda a, b: (a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean())
    G = r[1]
    out = {'sigma_med': np.median(std[:, ok], axis=1), 'sigma_p10': np.percentile(std[:, ok], 10, axis=1),
           'n_blocks_ok': int(ok.sum()), 'n_blocks_sel': int(sel.sum()),
           'rho_h1': lag(G[:, :, :-1], G[:, :, 1:]), 'rho_v1': lag(G[:, :-1, :], G[:, 1:, :]),
           'rho_h2': lag(G[:, :, :-2], G[:, :, 2:]), 'rho_d1': lag(G[:, :-1, :-1], G[:, 1:, 1:]),
           'corr_RG': lag(r[0], r[1]), 'corr_GB': lag(r[1], r[2]), 'corr_RB': lag(r[0], r[2]),
           'var_sel': v}
    return out


# ============================================================================================
# main
# ============================================================================================
def main():
    T0 = time.perf_counter()
    T = C.Tables(OUTD)
    res = {'system': C.system_info(), 'seeds': SEEDS, 'drho': DRHO, 'eps_floor': EPS_FLOOR}
    clean = load_clean()
    M, N = clean.shape[:2]
    res['clean_shape'] = clean.shape
    print('clean', clean.shape, time.perf_counter() - T0)

    pool = ProcessPoolExecutor(max_workers=NWORK)
    half = len(F0_GRID) // 2
    fut_lpf = [pool.submit(job_lpf, (s, kind, F0_GRID[i:i + half]))
               for s in SIGMAS for kind in ('gaussian', 'butterworth') for i in (0, half)]
    fut_bil = [pool.submit(job_bil, (s, ss, k)) for ss in BIL_SS[::-1] for s in SIGMAS for k in BIL_K]

    # ---------------- sanity checks (main process, overlaps with the sweeps) ----------------
    R = Radial(2 * M, 2 * N)
    Psq = 64
    Rsq = Radial(Psq, Psq)
    chk = {}
    for kind, n in (('gaussian', None), ('butterworth', 2)):
        f0 = 0.17
        D0 = f0 * Psq
        Href = C.make_filter(kind, Psq, C.matched_gaussian_D0(D0) if kind == 'gaussian' else D0, n)
        chk[kind] = float(np.abs(lpf_H(kind, Rsq.rho, f0) - Href).max())
    # Monte-Carlo check of the mirror-extension noise power map
    rng = np.random.default_rng(1)
    m0, n0, K = 16, 24, 4000
    acc = np.zeros((2 * m0, 2 * n0))
    for _ in range(K):
        acc += np.abs(C.pad_spectrum(rng.standard_normal((m0, n0)), 'reflect')) ** 2
    acc /= K * (4 * m0 * n0)
    mc_map = Radial(2 * m0, 2 * n0).mult
    chk['mirror_noise_map_max_abs_err'] = float(np.abs(acc - mc_map).max())
    chk['mirror_noise_map_mean_where_1'] = float(acc[mc_map == 1].mean())
    chk['mirror_noise_map_mean_where_2'] = float(acc[mc_map == 2].mean())
    chk['mirror_noise_map_mean_where_4'] = float(acc[mc_map == 4].mean())
    chk['mirror_noise_map_max_where_0'] = float(acc[mc_map == 0].max())
    chk['mirror_noise_map_MC_realisations'] = K
    # SSIM vs skimage (once)
    nz20 = clean + noise_field(clean.shape, 20)
    ours = C.ssim(clean, np.clip(nz20, 0, 1), 1.0)
    sk = C.check_ssim(clean, np.clip(nz20, 0, 1), 1.0)
    chk['ssim_ours'] = ours
    chk['ssim_skimage'] = float(sk)
    chk['ssim_absdiff'] = abs(ours - float(sk))
    res['checks'] = chk
    print('checks', chk)

    # ---------------- 5.2 (a) noise-power mis-specification at sigma = 20 (main process) ----------------
    s = 20
    s2 = (s / 255.0) ** 2
    noise = noise_field(clean.shape, s)
    noisy = clean + noise
    Fcs = spectra(noisy)
    Fcl = spectra(clean)
    _, sff1, _ = wiener_rgb(Fcs, s2, R, (M, N))
    mis = {}
    mis_out = {}
    masks = edge_masks(clean)
    for variant in ('consistent', 'fixedSff'):
        for a in (0.5, 1.0, 2.0):
            if variant == 'fixedSff' and a == 1.0:
                continue
            x, sffs, ws = wiener_rgb(Fcs, s2, R, (M, N), alpha=a, fix_r=sff1 if variant == 'fixedSff' else None)
            key = f'{variant}_{a}'
            mis[key] = dict(metrics(clean, x), alpha=a, variant=variant, W=ws, Sff=sffs)
            mis[key]['region'] = region_err(clean, x, masks)
            if variant == 'consistent':
                mis_out[a] = x
            # error decomposition on the G channel: (1-W)^2 |F|^2 (signal loss) and W^2 |N|^2 (residual noise)
            Wmap, _ = wiener_W(Fcs[1], s2, R, a, None, None if variant == 'consistent' else sff1[1])
            Fn = Fcs[1] - Fcl[1]
            mis[key]['err_sig'] = R.mean((1 - Wmap) ** 2 * np.abs(Fcl[1]) ** 2) / (R.P * R.Q)
            mis[key]['err_noise'] = R.mean(Wmap ** 2 * np.abs(Fn) ** 2) / (R.P * R.Q)
            print('misspec', key, mis[key]['psnr'], mis[key]['ssim'])
    del Fcl
    rows = []
    for key in ('consistent_0.5', 'consistent_1.0', 'consistent_2.0', 'fixedSff_0.5', 'fixedSff_2.0'):
        d = mis[key]
        lab = {'consistent': 'assumed noise used in Sff estimate AND in W', 'fixedSff': 'Sff fixed (correct-noise estimate), only W denominator'}[d['variant']]
        rows.append([f"{d['alpha']:g} Snn", lab, f"{d['psnr']:.2f}", f"{d['ssim']:.4f}",
                     f"{d['region']['mse_flat'] * 1e4:.2f}", f"{d['region']['mse_edge'] * 1e4:.2f}"])
    T.add('5.2(a) Wiener filter with mis-specified noise power, sigma = 20 (same noise realisation, seed 5020)',
          ['assumed noise power', 'how it enters', 'PSNR (dB)', 'SSIM', 'MSE flat 50% (x1e-4)', 'MSE edge 10% (x1e-4)'], rows,
          note='Non-oracle Wiener (radially averaged periodogram minus the assumed noise power). '
               'PSNR/SSIM on outputs clipped to [0,1], data range 1. Edge / flat masks: top 10% / bottom 50% of the clean-image '
               'luminance gradient magnitude (after a sigma = 1 Gaussian pre-blur).')

    # figure: mis-specification crops
    fig, axs = plt.subplots(3, 5, figsize=(17, 10.6))
    win = WIN['wall']; win2 = WIN['orchard']
    cols = [('clean', clean), ('noisy, sigma=20 (clipped)', noisy)] + \
           [(f'Wiener, assumed {a:g} Snn\nPSNR {mis[f"consistent_{a}"]["psnr"]:.2f} dB, SSIM {mis[f"consistent_{a}"]["ssim"]:.3f}',
             mis_out[a]) for a in (0.5, 1.0, 2.0)]
    for j, (t, im) in enumerate(cols):
        axs[0, j].imshow(np.clip(im[win], 0, 1)); axs[0, j].set_title(t, fontsize=9)
        axs[1, j].imshow(np.clip(im[win2], 0, 1))
    axs[2, 0].imshow(np.clip(0.5 + 2 * noise[win] @ LUMA, 0, 1), cmap='gray', vmin=0, vmax=1)
    axs[2, 0].set_title('true noise n (luma), x2 + 0.5', fontsize=9)
    axs[2, 1].axis('off')
    axs[2, 1].text(0.0, 0.5, 'Bottom row: method noise\n(noisy - estimate), luma,\nx2 + 0.5 grey.\n\n'
                   'Under-estimate (0.5 Snn): less\nis removed -> residual grain\nstays in the output.\n\n'
                   'Over-estimate (2 Snn): more is\nremoved -> stone/mortar edges\nappear in the method noise\n(signal was smoothed away).',
                   fontsize=9, va='center')
    for j, a in enumerate((0.5, 1.0, 2.0)):
        axs[2, j + 2].imshow(np.clip(0.5 + 2 * (noisy - mis_out[a])[win] @ LUMA, 0, 1), cmap='gray', vmin=0, vmax=1)
        axs[2, j + 2].set_title(f'method noise, {a:g} Snn', fontsize=9)
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel('wall crop'); axs[1, 0].set_ylabel('orchard crop')
    plt.suptitle('5.2(a) Noise-power mis-specification at sigma = 20: assumed 0.5 Snn, Snn (correct), 2 Snn '
                 '(256 x 256 crops, no resampling)', fontsize=11)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2a_misspec_crops.png', dpi=110); plt.close()

    # figure: mis-specification gains and error decomposition
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    rc = R.centres
    nyq = rc <= 0.5 * np.sqrt(2)
    for a, c in ((0.5, 'C3'), (1.0, 'k'), (2.0, 'C0')):
        axs[0].plot(rc, mis[f'consistent_{a}']['W'][1], color=c, lw=1.8, label=f'assumed {a:g} Snn (consistent)')
        if a != 1.0:
            axs[0].plot(rc, mis[f'fixedSff_{a}']['W'][1], color=c, lw=1.2, ls='--', label=f'assumed {a:g} Snn, Sff fixed')
    axs[0].set_xlabel('radial frequency rho (cycles/pixel)'); axs[0].set_ylabel('W(rho), G channel')
    axs[0].set_title('Wiener gain'); axs[0].legend(fontsize=8); axs[0].set_xlim(0, 0.5); axs[0].grid(alpha=.3)
    for a, c in ((0.5, 'C3'), (1.0, 'k'), (2.0, 'C0')):
        axs[1].semilogy(rc, mis[f'consistent_{a}']['Sff'][1] / (R.P * R.Q), color=c, label=f'Sff estimate, {a:g} Snn')
    axs[1].semilogy(rc, R.mean(np.abs(Fcs[1]) ** 2) / (R.P * R.Q), color='0.6', lw=1, label='noisy periodogram |G|^2')
    for a, c in ((0.5, 'C3'), (1.0, 'k'), (2.0, 'C0')):
        axs[1].axhline(a * s2, color=c, ls=':', lw=1)
    axs[1].set_xlim(0, 0.5); axs[1].set_ylim(1e-7, 1e1)
    axs[1].set_xlabel('rho (cycles/pixel)'); axs[1].set_ylabel('power / (PQ)  [variance units]')
    axs[1].set_title('Sff = <|G|^2> - assumed Snn (dotted: assumed Snn)'); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
    for a, c in ((0.5, 'C3'), (1.0, 'k'), (2.0, 'C0')):
        axs[2].semilogy(rc, mis[f'consistent_{a}']['err_noise'], color=c, ls='--', label=f'{a:g} Snn: W^2|N|^2 (residual noise)')
        axs[2].semilogy(rc, mis[f'consistent_{a}']['err_sig'], color=c, ls='-', label=f'{a:g} Snn: (1-W)^2|F|^2 (signal loss)')
    axs[2].set_xlim(0, 0.5); axs[2].set_ylim(1e-7, 1e-2)
    axs[2].set_xlabel('rho (cycles/pixel)'); axs[2].set_ylabel('radially averaged error power / (PQ)')
    axs[2].set_title('Error spectrum split: E|F^ - F|^2 = (1-W)^2 Sff + W^2 Snn'); axs[2].legend(fontsize=7); axs[2].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2a_misspec_gain.png', dpi=120); plt.close()
    res['misspec'] = {k: {kk: vv for kk, vv in v.items() if kk not in ('W', 'Sff', 'err_sig', 'err_noise')} for k, v in mis.items()}
    del Fcs

    # ---------------- 5.2 (c) real noisy photo (main process) ----------------
    real = run_real(T, res, clean)
    print('real done', time.perf_counter() - T0)

    # ---------------- collect the sweeps ----------------
    lpf_curve = {(s, k): [] for s in SIGMAS for k in ('gaussian', 'butterworth')}
    i = 0
    for s in SIGMAS:
        for kind in ('gaussian', 'butterworth'):
            for _ in (0, half):
                lpf_curve[(s, kind)] += fut_lpf[i].result(); i += 1
    bil = {}
    for f in fut_bil:
        s, ss, k, p, dt = f.result()
        bil[(s, ss, k)] = (p, dt)
    print('sweeps done', time.perf_counter() - T0)
    prm = {}
    for s in SIGMAS:
        prm[s] = {}
        for kind in ('gaussian', 'butterworth'):
            f0, p = max(lpf_curve[(s, kind)], key=lambda t: t[1])
            prm[s][kind] = f0
        best = max(((ss, k) for ss in BIL_SS for k in BIL_K), key=lambda t: bil[(s, t[0], t[1])][0])
        prm[s]['bil_ss'], prm[s]['bil_k'] = best
    res['lpf_sweep'] = {f'{s}_{k}': v for (s, k), v in lpf_curve.items()}
    res['bil_sweep'] = {f'{s}_{ss}_{k}': v for (s, ss, k), v in bil.items()}
    res['params'] = prm

    fut_fin = [pool.submit(job_final, (s, prm[s])) for s in SIGMAS]
    fin = {f.result()['sigma']: f.result() for f in fut_fin}
    pool.shutdown()
    print('finals done', time.perf_counter() - T0)

    report_51(T, res, clean, fin, prm, lpf_curve, bil, R)
    edge_fig(T, res, clean, fin)
    real_vs_synth_fig(res, real, fin, clean)
    add_real_tables(T, res)
    res.pop('_real_rows', None)

    res['runtime_s'] = time.perf_counter() - T0
    T.text(f"Total runtime of p5.py: {res['runtime_s']:.0f} s on {res['system'].get('cpu', '?')} "
           f"(NumPy {res['system']['numpy']}), sweeps in {NWORK} worker processes.")
    T.save()
    C.save_json(f'{OUTD}/results.json', res)


# ============================================================================================
# 5.1 tables and figures
# ============================================================================================
def report_51(T, res, clean, fin, prm, lpf_curve, bil, R):
    # main table
    rows = []
    for m in METHODS:
        r = [LABEL[m]]
        for s in SIGMAS:
            d = fin[s]['metrics'][m]
            r += [f"{d['psnr']:.2f}", f"{d['ssim']:.4f}"]
        rows.append(r)
    hdr = ['method'] + [x for s in SIGMAS for x in (f'PSNR s={s}', f'SSIM s={s}')]
    T.add('5.1 PSNR (dB) / SSIM on the 1024 x 1536 RGB reference, additive white Gaussian noise', hdr, rows,
          note='Images in [0,1]; noise sigma/255 added to the unclipped image and the UNCLIPPED noisy image is filtered; '
               'outputs (and the noisy input row) are clipped to [0,1] only for metrics. PSNR = 10 log10(1/MSE), data range 1, '
               'MSE over all pixels and channels. SSIM: our implementation (Wang et al. 2004; Gaussian window sigma 1.5, '
               '11 x 11; K1 = 0.01, K2 = 0.03; data range 1; mean over R,G,B). Noise seeds '
               + ', '.join(f'sigma={s}: {SEEDS[s]}' for s in SIGMAS) +
               ' (numpy default_rng, standard_normal). * = oracle-tuned (parameter chosen by PSNR against the clean image). '
               'Wiener (est.) uses only the noisy image and the known sigma; Wiener (oracle) takes Sff from the clean image.')
    res['table_51'] = {s: fin[s]['metrics'] for s in SIGMAS}
    # winners
    win_rows = []
    for s in SIGMAS:
        cand = [m for m in METHODS if m != 'noisy']
        bp = max(cand, key=lambda m: fin[s]['metrics'][m]['psnr'])
        bs = max(cand, key=lambda m: fin[s]['metrics'][m]['ssim'])
        nonor = ['wiener_est', 'bilateral_rot']
        bpn = max(nonor, key=lambda m: fin[s]['metrics'][m]['psnr'])
        bsn = max(nonor, key=lambda m: fin[s]['metrics'][m]['ssim'])
        win_rows.append([s, SHORT[bp], SHORT[bs], SHORT[bpn], SHORT[bsn],
                         f"{fin[s]['metrics']['wiener_est']['psnr'] - fin[s]['metrics']['bilateral']['psnr']:+.2f}",
                         f"{fin[s]['metrics']['wiener_est']['ssim'] - fin[s]['metrics']['bilateral']['ssim']:+.4f}"])
    T.add('5.1 Who wins where', ['sigma', 'best PSNR (all)', 'best SSIM (all)', 'best PSNR (non-oracle)', 'best SSIM (non-oracle)',
                                 'Wiener(est) - Bilateral* PSNR', 'Wiener(est) - Bilateral* SSIM'], win_rows)
    # parameter table
    prow = []
    for s in SIGMAS:
        p = prm[s]
        bs = (p['bil_ss'], p['bil_k'])
        edge = ' (grid edge)' if bs[0] in (BIL_SS[0], BIL_SS[-1]) or bs[1] in (BIL_K[0], BIL_K[-1]) else ''
        prow.append([s, f'{s / 255:.4f}',
                     'radial PSD est., Snn = sigma^2 known',
                     f"f0 = {p['gaussian']:.4f} c/px (D0 = {p['gaussian'] * 2 * clean.shape[0]:.0f} on the 2M grid; sigma_G = D0/1.1774)",
                     f"f0 = {p['butterworth']:.4f} c/px (D0 = {p['butterworth'] * 2 * clean.shape[0]:.0f})",
                     f"sigma_s = {bs[0]:g} px, sigma_r = {bs[1]:g} sigma = {bs[1] * s / 255:.4f}{edge}",
                     f"sigma_s = {BIL_ROT[0]:g}, sigma_r = {BIL_ROT[1]:g} sigma = {BIL_ROT[1] * s / 255:.4f}"])
    T.add('5.1 Filter parameter settings', ['sigma (8-bit)', 'sigma in [0,1]', 'Wiener', 'Gaussian LPF* (half-amplitude radius)',
                                           'Butterworth n=2 LPF* (half-amplitude radius)', 'Bilateral* (joint RGB range)', 'Bilateral RoT'], prow,
          note=f'LPF radius f0 in cycles/pixel on the isotropic normalised-frequency grid; grid search over {len(F0_GRID)} '
               f'log-spaced values in [{F0_GRID[0]:.2f}, {F0_GRID[-1]:.2f}] (step ratio {F0_GRID[1] / F0_GRID[0]:.3f}), full image. '
               f'D0 = f0 * 2M with 2M = {2 * clean.shape[0]} the padded height. Mirror (symmetric) padding to 2M x 2N. '
               f'Bilateral grid sigma_s in {BIL_SS}, sigma_r/sigma in {BIL_K} '
               f'({len(BIL_SS) * len(BIL_K)} settings), tuned on the central 512 x 512 crop (rows 256-767, cols 512-1023) and then applied to the full image; '
               f'window radius ceil(3 sigma_s). Wiener: per channel, radial bin width {DRHO:.6f} c/px, Sff floor {EPS_FLOOR:g} * Snn.')
    # padding comparison
    zr = []
    for s in SIGMAS:
        for kind in ('gaussian', 'butterworth'):
            zr.append([s, kind, f"{fin[s]['metrics'][kind]['psnr']:.2f}", f"{fin[s]['zeropad'][kind]['psnr']:.2f}",
                       f"{fin[s]['metrics'][kind]['ssim']:.4f}", f"{fin[s]['zeropad'][kind]['ssim']:.4f}"])
    T.add('5.1 Padding choice for the LPF comparators (same tuned D0)', ['sigma', 'filter', 'PSNR mirror pad', 'PSNR zero pad (P2 spec)',
                                                                         'SSIM mirror pad', 'SSIM zero pad'], zr,
          note='Zero padding pulls the border towards 0 (dark frame), which costs PSNR on a natural image; mirror padding is '
               'therefore used for all frequency-domain methods (Wiener included) in this problem.')
    # region table
    rr = []
    for s in (20, 40):
        for m in METHODS:
            g = fin[s]['region'][m]
            rr.append([s, SHORT[m], f"{g['mse_all'] * 1e4:.2f}", f"{g['mse_flat'] * 1e4:.2f}", f"{g['mse_edge'] * 1e4:.2f}",
                       f"{100 * g['share_edge']:.1f}"])
    T.add('5.2(b) Where the squared error lives: MSE in smooth vs edge pixels', ['sigma', 'method', 'MSE all (x1e-4)',
                                                                                 'MSE flat 50% (x1e-4)', 'MSE edge 10% (x1e-4)',
                                                                                 '% of total SE in edge 10%'], rr,
          note='Masks from the clean luminance gradient magnitude (sigma = 1 pre-blur): edge = top 10%, flat = bottom 50%.')
    tr = []
    for s in SIGMAS:
        t = fin[s]['time']
        tr.append([s] + [f"{t[k]:.2f}" for k in ('wiener_est', 'gaussian', 'butterworth', 'bilateral', 'bilateral_rot')])
    T.add('5.1 Run time per full-image RGB filtering (s, worker process, 6 processes running concurrently)',
          ['sigma', 'Wiener est (incl. FFTs)', 'Gaussian (incl. FFTs)', 'Butterworth (incl. FFTs)', 'Bilateral*', 'Bilateral RoT'], tr)
    res['region'] = {s: fin[s]['region'] for s in SIGMAS}
    res['zeropad'] = {s: fin[s]['zeropad'] for s in SIGMAS}
    res['timing'] = {s: fin[s]['time'] for s in SIGMAS}
    res['unclipped_frac'] = {s: fin[s]['unclipped_frac'] for s in SIGMAS}

    # metrics vs sigma
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for m in METHODS:
        ls = '--' if m in ('wiener_oracle', 'bilateral_rot') else '-'
        for j, key in enumerate(('psnr', 'ssim')):
            axs[j].plot(SIGMAS, [fin[s]['metrics'][m][key] for s in SIGMAS], 'o' + ls, color=COL[m], label=SHORT[m], lw=1.6, ms=4)
    for j, t in enumerate(('PSNR (dB)', 'SSIM')):
        axs[j].set_xscale('log', base=2); axs[j].set_xticks(SIGMAS); axs[j].set_xticklabels(SIGMAS)
        axs[j].set_xlabel('noise sigma (8-bit levels)'); axs[j].set_ylabel(t); axs[j].grid(alpha=.3)
    axs[0].legend(fontsize=8); axs[0].set_title('PSNR vs noise level (* = oracle-tuned)'); axs[1].set_title('SSIM vs noise level')
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_1_metrics_vs_sigma.png', dpi=120); plt.close()

    # crops
    for s in (20, 40):
        fig, axs = plt.subplots(3, 7, figsize=(21, 9.6))
        for i, w in enumerate(('wall', 'orchard', 'ridge')):
            axs[i, 0].imshow(clean[WIN[w]])
            if i == 0:
                axs[i, 0].set_title('clean', fontsize=10)
            for j, m in enumerate(METHODS[:6]):
                axs[i, j + 1].imshow(fin[s]['crops'][m][w])
                if i == 0:
                    d = fin[s]['metrics'][m]
                    axs[i, j + 1].set_title(f"{SHORT[m]}\n{d['psnr']:.2f} dB / {d['ssim']:.3f}", fontsize=10)
        for a in axs.ravel():
            a.set_xticks([]); a.set_yticks([])
        for i, w in enumerate(('wall', 'orchard', 'ridge')):
            axs[i, 0].set_ylabel(w)
        plt.suptitle(f'5.1 Denoising at sigma = {s} (256 x 256 crops of the 1024 x 1536 image; full-image PSNR / SSIM in titles; '
                     f'* = oracle-tuned)', fontsize=12)
        plt.tight_layout(); plt.savefig(f'{OUTD}/5_1_crops_sigma{s}.png', dpi=100); plt.close()

    # PSD estimation figure (G channel)
    rc = R.centres
    PQ = R.P * R.Q
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    s = 20
    axs[0].semilogy(rc, fin[s]['pg_clean'][1] / PQ, 'k', lw=1.5, label='clean |F|^2 (oracle Sff)')
    axs[0].semilogy(rc, fin[s]['pg_noisy'][1] / PQ, color='0.55', lw=1.2, label='noisy periodogram |G|^2')
    axs[0].semilogy(rc, fin[s]['sff_est'][1] / PQ, 'C0', lw=1.5, label='estimated Sff = <|G|^2> - Snn (floored)')
    axs[0].axhline((s / 255) ** 2, color='C3', ls=':', label='Snn = sigma^2 (white)')
    axs[0].set_title('sigma = 20, G channel: radially averaged power (bin width 1/1024 c/px)')
    cs = {5: 'C0', 10: 'C2', 20: 'C1', 40: 'C3'}
    for s in SIGMAS:
        axs[1].semilogy(rc, fin[s]['sff_est'][1] / PQ, color=cs[s], lw=1.2, label=f'Sff estimate, sigma={s}')
        axs[1].axhline((s / 255) ** 2, color=cs[s], ls=':', lw=1)
    axs[1].semilogy(rc, fin[20]['pg_clean'][1] / PQ, 'k', lw=1.3, label='clean |F|^2 (oracle)')
    axs[1].set_title('Estimated Sff for all sigma (dotted: noise level)')
    for a in axs:
        a.set_xlim(0, 0.7); a.set_ylim(1e-8, 1e2); a.set_xlabel('radial frequency rho (cycles/pixel)')
        a.set_ylabel('power / (PQ)  [variance per frequency sample]'); a.grid(alpha=.3); a.legend(fontsize=8)
        a.axvline(0.5, color='k', lw=.5)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_1_psd_estimation.png', dpi=120); plt.close()

    # shrinkage figure
    fig = plt.figure(figsize=(16, 8.2))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    for s in SIGMAS:
        ax.plot(rc, fin[s]['w_est'][1], color=cs[s], lw=1.8, label=f'W est., sigma={s}')
        ax.plot(rc, fin[s]['w_or'][1], color=cs[s], lw=1, ls='--')
    ax.plot([], [], 'k--', lw=1, label='W oracle (dashed)')
    ax.set_xlim(0, 0.5); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=.3)
    ax.set_xlabel('radial frequency rho (cycles/pixel)'); ax.set_ylabel('W(rho) = SNR/(1+SNR), G channel')
    ax.set_title('Wiener shrinkage moves to lower rho as sigma grows'); ax.legend(fontsize=9)
    for i, s in enumerate(SIGMAS):
        a = fig.add_subplot(gs[i // 2, 1 + i % 2])
        a.plot(rc, fin[s]['w_est'][1], 'C0', lw=1.8, label='Wiener est.')
        a.plot(rc, fin[s]['w_or'][1], color='navy', ls='--', lw=1.2, label='Wiener oracle')
        a.plot(rc, lpf_H('gaussian', rc, prm[s]['gaussian']), 'C2', lw=1.4, label=f"Gaussian*, f0={prm[s]['gaussian']:.3f}")
        a.plot(rc, lpf_H('butterworth', rc, prm[s]['butterworth']), 'C1', lw=1.4, label=f"Butterworth*, f0={prm[s]['butterworth']:.3f}")
        snr = fin[s]['sff_est'][1] / (PQ * (s / 255) ** 2)
        a2 = a.twinx()
        a2.semilogy(rc, snr, color='0.6', lw=.8)
        a2.set_ylim(1e-3, 1e5)
        if i % 2 == 1:
            a2.set_ylabel('estimated SNR(rho) (grey, log)', color='0.4', fontsize=8)
        else:
            a2.set_yticklabels([])
        a.set_xlim(0, 0.5); a.set_ylim(-0.02, 1.02); a.grid(alpha=.3)
        a.set_title(f'sigma = {s}', fontsize=10); a.legend(fontsize=7, loc='upper right')
        if i >= 2:
            a.set_xlabel('rho (cycles/pixel)')
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_1_shrinkage.png', dpi=120); plt.close()

    # tuning curves
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
    for s in SIGMAS:
        for kind, ls in (('gaussian', '-'), ('butterworth', '--')):
            c = sorted(lpf_curve[(s, kind)])
            axs[0].semilogx([t[0] for t in c], [t[1] for t in c], ls, color=cs[s], label=f'{kind}, sigma={s}')
    axs[0].set_xlabel('half-amplitude radius f0 (cycles/pixel)'); axs[0].set_ylabel('PSNR (dB), full image')
    axs[0].set_title('LPF oracle tuning (solid Gaussian, dashed Butterworth n=2)'); axs[0].legend(fontsize=7, ncol=2); axs[0].grid(alpha=.3)
    for s in SIGMAS:
        for ss, mk in zip(BIL_SS, 'xpos^vD'):
            axs[1].plot(BIL_K, [bil[(s, ss, k)][0] for k in BIL_K], '-' + mk, color=cs[s], ms=4, lw=1,
                        label=f'sigma_s={ss:g}' if s == 20 else None)
    axs[1].set_xlabel('sigma_r / sigma'); axs[1].set_ylabel('PSNR (dB), central 512 x 512 crop')
    axs[1].set_title('Bilateral oracle tuning (colours = noise sigma as left; markers = sigma_s)')
    axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_1_tuning.png', dpi=120); plt.close()


def edge_fig(T, res, clean, fin):
    s = 20
    f = fin[s]
    fig = plt.figure(figsize=(17, 9.5))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.05])
    for j, (m, t) in enumerate((('clean', 'clean'), ('noisy', 'noisy sigma = 20'), ('wiener_est', 'Wiener (est.)'),
                                ('bilateral', 'Bilateral*'))):
        a = fig.add_subplot(gs[0, j])
        im = clean[EDGE_WIN] if m == 'clean' else f['edgec'][m]
        a.imshow(im)
        r0, c0 = EDGE_WIN[0].start, EDGE_WIN[1].start
        a.add_patch(Rectangle((PROF_COLS.start - c0 - .5, PROF_ROWS.start - r0 - .5), PROF_COLS.stop - PROF_COLS.start,
                              PROF_ROWS.stop - PROF_ROWS.start, fill=False, ec='yellow', lw=1.2))
        a.set_title(t + (f"\n{f['metrics'][m]['psnr']:.2f} dB" if m != 'clean' else '\n(yellow: profile strip)'), fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    rows = np.arange(PROF_ROWS.start, PROF_ROWS.stop)
    cl_ = (clean[PROF_ROWS, PROF_COLS] @ LUMA).mean(1)
    for j, ms in enumerate((('wiener_est', 'wiener_oracle'), ('gaussian', 'bilateral'))):
        a = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        a.plot(rows, f['prof']['noisy'], color='0.75', lw=1, label='noisy sigma=20')
        a.plot(rows, cl_, 'k', lw=2.2, label='clean')
        for m in ms:
            a.plot(rows, f['prof'][m], color=COL[m], lw=1.8, ls='--' if m == 'wiener_oracle' else '-', label=SHORT[m])
        a.set_xlabel('image row (luma averaged over columns 1200-1203, i.e. along the horizontal mortar lines)')
        a.set_ylabel('luma'); a.grid(alpha=.3); a.legend(fontsize=9, ncol=2, loc='lower left')
        a.set_title(['Wiener (estimated and oracle) vs clean', 'Gaussian LPF* and bilateral* vs clean'][j], fontsize=10)
        a.set_ylim(0, 0.6)
    plt.suptitle('5.2(b) Edge blurring at sigma = 20: vertical luma profile across the stone/mortar edges of the wall', fontsize=11)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2b_edge_blur.png', dpi=115); plt.close()
    # edge sharpness: contrast of the mortar dips relative to clean
    cl = (clean[PROF_ROWS, PROF_COLS] @ LUMA).mean(1)
    gr = lambda p: np.abs(np.diff(p)).max()
    res['edge_profile'] = {m: {'max_step': float(gr(f['prof'][m])), 'range': float(np.ptp(f['prof'][m]))}
                           for m in METHODS}
    res['edge_profile']['clean'] = {'max_step': float(gr(cl)), 'range': float(np.ptp(cl))}
    rows_ = [['clean', f'{gr(cl):.3f}', f'{np.ptp(cl):.3f}']] + \
            [[SHORT[m], f"{gr(f['prof'][m]):.3f}", f"{np.ptp(f['prof'][m]):.3f}"] for m in METHODS if m != 'noisy']
    T.add('5.2(b) Edge profile of Fig. 5_2b (sigma = 20): largest 1-px step and range of the luma profile',
          ['signal', 'max |step| between adjacent rows', 'profile range (max - min)'], rows_)


# ============================================================================================
# 5.2 (c) real noisy photo
# ============================================================================================
def run_real(T, res, clean):
    own = False      # the supplied photo is analysed in p5_real.py; here: the phone low-light JPEG example
    path = OWN_PHOTO if own else STANDIN
    full = C.imread_rgb(path) / 255.0
    if own:
        H, W = full.shape[:2]
        n = min(1024, H // 16 * 16, W // 16 * 16)
        r0 = (H - n) // 2 // 16 * 16
        c0 = (W - n) // 2 // 16 * 16
        rs, cs_ = slice(r0, r0 + n), slice(c0, c0 + n)
    else:
        rs, cs_ = slice(1536, 2560), slice(512, 1536)
    x = full[rs, cs_]
    Mx, Nx = x.shape[:2]
    info = {'path': os.path.relpath(path, C.ROOT), 'own_photo': own, 'full_shape': full.shape,
            'crop_rows': [rs.start, rs.stop], 'crop_cols': [cs_.start, cs_.stop]}
    try:
        from PIL import Image
        im = Image.open(path)
        ex = im.getexif()
        info['exif_make_model_software'] = [str(ex.get(271)), str(ex.get(272)), str(ex.get(305))]
        info['jpeg_subsampling_layers'] = getattr(im, 'layer', None)
    except Exception:
        pass
    sat = (x >= 0.98).any(-1)
    info['saturated_frac'] = float(sat.mean())
    # noise estimates
    st = noise_stats(x)
    hh, hr = [], []
    for c in range(3):
        h = haar_hh(x[..., c])
        okm = ~(sat[0::2, 0::2] | sat[0::2, 1::2] | sat[1::2, 0::2] | sat[1::2, 1::2])
        hh.append(np.median(np.abs(h[okm])) / 0.6745)
        hr.append(np.sqrt(np.mean(h[okm] ** 2)))
    st['sigma_hh_mad'] = np.array(hh)
    st['sigma_hh_rms'] = np.array(hr)
    info['noise'] = st
    s2_flat = st['sigma_med'] ** 2
    s2_hh = st['sigma_hh_rms'] ** 2
    Rr = Radial(2 * Mx, 2 * Nx)
    Fx = spectra(x)
    w_flat, sff_flat, W_flat = wiener_rgb(Fx, list(s2_flat), Rr, (Mx, Nx))
    w_hh, _, W_hh = wiener_rgb(Fx, list(s2_hh), Rr, (Mx, Nx))
    pg_real = [Rr.mean(np.abs(F) ** 2) / (Rr.P * Rr.Q) for F in Fx]
    Fy = spectra(ycbcr(x))
    pg_real_ycc = [Rr.mean(np.abs(F) ** 2) / (Rr.P * Rr.Q) for F in Fy]
    del Fx, Fy
    resid = x - w_flat
    info['resid_blockiness_luma'] = blockiness(resid @ LUMA)
    info['resid_corr_RG'] = float(np.corrcoef(resid[..., 0][~sat], resid[..., 1][~sat])[0, 1])
    info['resid_corr_GB'] = float(np.corrcoef(resid[..., 1][~sat], resid[..., 2][~sat])[0, 1])
    # block noise-level function (16 x 16 blocks, HH MAD)
    B = 16
    nlf = []
    for c in range(3):
        h = haar_hh(x[..., c])                         # (Mx/2, Nx/2)
        hb = h.reshape(Mx // B, B // 2, Nx // B, B // 2).transpose(0, 2, 1, 3).reshape(-1, (B // 2) ** 2)
        mb = x[..., c].reshape(Mx // B, B, Nx // B, B).mean(axis=(1, 3)).ravel()
        mx = x[..., c].reshape(Mx // B, B, Nx // B, B).max(axis=(1, 3)).ravel()
        sb = np.sqrt(np.mean(hb ** 2, 1))            # block RMS of the HH detail (continuous; MAD is quantised here)
        nlf.append((mb, sb, mx))
    # store
    return dict(x=x, info=info, w_flat=w_flat, w_hh=w_hh, W_flat=W_flat, sff_flat=sff_flat, Rr=Rr, pg=pg_real,
                pg_ycc=pg_real_ycc, resid=resid, nlf=nlf, sat=sat, full=full, rs=rs, cs=cs_, s2_flat=s2_flat, s2_hh=s2_hh)


def real_vs_synth_fig(res, real, fin, clean):
    x, info = real['x'], real['info']
    st = info['noise']
    tag = 'own photo' if info['own_photo'] else 'phone low-light JPEG (Q3/tunnel_image.jpg)'
    g = 2.5          # display gain for the dark real photo (all real-photo panels)
    # synthetic counterpart at sigma = 20 (same estimator pipeline)
    s = 20
    noise = noise_field(clean.shape, s)
    noisy = clean + noise
    syn_w = fin[s]['full']['wiener_est']
    syn_res = noisy - syn_w
    syn_st = noise_stats(noisy)
    syn_hh = [np.median(np.abs(haar_hh(noisy[..., c]))) / 0.6745 for c in range(3)]
    syn_hr = []
    for c in range(3):
        syn_hr.append(np.sqrt(np.mean(haar_hh(noisy[..., c]) ** 2)))
    info['synthetic20_noise'] = dict(syn_st, sigma_hh_mad=np.array(syn_hh), sigma_hh_rms=np.array(syn_hr), true_sigma=s / 255)
    info['synthetic20_noise_alone'] = noise_stats(noise + 0.5)
    info['synthetic20_resid_corr_RG'] = float(np.corrcoef(syn_res[..., 0].ravel(), syn_res[..., 1].ravel())[0, 1])
    info['synthetic20_resid_blockiness_luma'] = blockiness(syn_res @ LUMA)
    R = Radial(2 * clean.shape[0], 2 * clean.shape[1])
    Fn = spectra(noisy)
    pg_syn = [R.mean(np.abs(F) ** 2) / (R.P * R.Q) for F in Fn]
    del Fn
    Fnz = spectra(noise)
    pg_noise = [R.mean(np.abs(F) ** 2) / (R.P * R.Q) for F in Fnz]
    del Fnz

    # ---- overview + crops (128 x 128 native-pixel crops, enlarged by the display)
    zA = (slice(704, 832), slice(160, 288))     # dim wall (lower left)
    zB = (slice(448, 576), slice(608, 736))     # mid tones next to the bright opening
    zS = (slice(250, 378), slice(200, 328))     # synthetic: ridge / sky (smooth + edge)
    def stretch(ref):
        lo, hi = np.percentile(ref, [0.5, 99.5])
        return lambda im: np.clip((im - lo) / (hi - lo), 0, 1)
    fig = plt.figure(figsize=(19, 13))
    gs = GridSpec(3, 5, figure=fig, width_ratios=[1.15, 1, 1, 1, 1])
    a = fig.add_subplot(gs[0:2, 0])
    full = real['full']
    k = 4
    a.imshow(np.clip(C.box_downsample(full, k) * g, 0, 1))
    r0, c0 = real['rs'].start, real['cs'].start
    a.add_patch(Rectangle((c0 / k, r0 / k), (real['cs'].stop - c0) / k, (real['rs'].stop - r0) / k,
                          fill=False, ec='yellow', lw=1.5))
    for z, nm in ((zA, 'A'), (zB, 'B')):
        a.add_patch(Rectangle(((c0 + z[1].start) / k, (r0 + z[0].start) / k), 128 / k, 128 / k, fill=False, ec='cyan', lw=1.2))
        a.text((c0 + z[1].start) / k, (r0 + z[0].start) / k - 4, nm, color='cyan', fontsize=10)
    a.set_title(f'{tag}\nwhole photo (x{g} gain, 4x reduced); yellow = 1024 x 1024 crop,\ncyan = zoom crops A, B', fontsize=9)
    a.set_xticks([]); a.set_yticks([])
    s_flat = np.sqrt(real['s2_flat']) * 255; s_hh = np.sqrt(real['s2_hh']) * 255
    for i, z in enumerate((zA, zB)):
        st_ = stretch(x[z])
        panels = [(st_(x[z]), 'noisy (contrast-stretched)'),
                  (st_(real['w_flat'][z]), f'Wiener, sigma_flat = {s_flat[1]:.2f} (G, 8-bit)'),
                  (st_(real['w_hh'][z]), f'Wiener, sigma_HH-RMS = {s_hh[1]:.2f} (G)'),
                  (np.clip(0.5 + (real['resid'][z] @ LUMA) / (6 * np.sqrt(real['s2_flat'][1])), 0, 1),
                   'residual noisy - Wiener(sigma_flat), luma,\n0.5 + r / (6 sigma_flat)')]
        for j, (im, t) in enumerate(panels):
            a = fig.add_subplot(gs[i, j + 1])
            a.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=1, interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            a.set_title(t, fontsize=9)
            if j == 0:
                a.set_ylabel(f'real, crop {"AB"[i]} (128 x 128)')
    st_ = stretch(noisy[zS])
    spanels = [(st_(clean[zS]), 'synthetic: clean'), (st_(noisy[zS]), 'synthetic sigma=20: noisy'),
               (st_(syn_w[zS]), 'synthetic: Wiener (est.)'),
               (np.clip(0.5 + (syn_res[zS] @ LUMA) / (6 * s / 255), 0, 1), 'synthetic residual, luma,\n0.5 + r / (6 sigma)')]
    a = fig.add_subplot(gs[2, 0]); a.axis('off')
    a.text(0.02, 0.5, 'Bottom row: synthetic sigma = 20 on the\nreference (ridge/sky, 128 x 128) with the\nsame '
           'display rules. Its residual is\nfine-grained and isotropic (independent\nR, G, B); the real residual is blotchy\n'
           '(R, G, B move together) and shows\n8 x 8 DCT patterns.', fontsize=10, va='center')
    for j, (im, t) in enumerate(spanels):
        a = fig.add_subplot(gs[2, j + 1])
        a.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=1, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=9)
    plt.suptitle(f'5.2(c) White-noise Wiener filter on a real noisy photo ({tag})\n'
                 f'each row uses one linear stretch (0.5-99.5 percentile of its noisy crop) for all colour panels', fontsize=11)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2c_real_crops.png', dpi=100); plt.close()

    # ---- residual and spectra comparison
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 4, figure=fig)
    zA = (slice(640, 896), slice(96, 352)); zS = (slice(600, 856), slice(560, 816))
    sr = real['resid'] @ LUMA
    ss_ = syn_res @ LUMA
    a = fig.add_subplot(gs[0, 0]); a.imshow(np.clip(0.5 + sr[zA] / (6 * np.sqrt(real['s2_flat'][1])), 0, 1), cmap='gray')
    a.set_title('real: residual luma (noisy - Wiener)\nscaled by its own sigma', fontsize=9); a.set_xticks([]); a.set_yticks([])
    a = fig.add_subplot(gs[0, 1]); a.imshow(np.clip(0.5 + ss_[zS] / (6 * s / 255), 0, 1), cmap='gray')
    a.set_title('synthetic sigma=20: residual luma\nscaled by sigma', fontsize=9); a.set_xticks([]); a.set_yticks([])
    # 2-D spectra of residual (Hann window, 1024 x 1024)
    L = log_spec2d(sr)
    a = fig.add_subplot(gs[0, 2]); a.imshow(L, cmap='magma', vmin=np.percentile(L, 5), vmax=np.percentile(L, 99.9),
                                            extent=[-.5, .5, .5, -.5])
    a.set_title('real: log |FFT|^2 of residual luma\n(Hann window; JPEG grid -> peaks at multiples of 1/8)', fontsize=9)
    a.set_xlabel('v (c/px)'); a.set_ylabel('u (c/px)')
    L2 = log_spec2d(ss_[:, 256:1280])
    a = fig.add_subplot(gs[0, 3]); a.imshow(L2, cmap='magma', vmin=np.percentile(L2, 5), vmax=np.percentile(L2, 99.9),
                                            extent=[-.5, .5, .5, -.5])
    a.set_title('synthetic sigma=20: log |FFT|^2 of residual luma\n(1024 x 1024 central crop)', fontsize=9)
    a.set_xlabel('v (c/px)')
    # radial PSDs normalised to the white level of each case
    Rr = real['Rr']
    a = fig.add_subplot(gs[1, 0:2])
    for c, cl in enumerate(('C3', 'C2', 'C0')):
        a.semilogy(Rr.centres, real['pg'][c] / real['s2_flat'][c], color=cl, lw=1.4, label=f'real noisy, {"RGB"[c]} / sigma_flat^2')
    a.semilogy(R.centres, pg_syn[1] / (s / 255) ** 2, 'k', lw=1.2, label='synthetic sigma=20 noisy, G / sigma^2')
    a.semilogy(R.centres, pg_noise[1] / (s / 255) ** 2, color='0.6', lw=1, label='synthetic noise alone (white = 1)')
    a.axhline(1, color='k', ls=':', lw=.8)
    a.set_xlim(0, 0.7); a.set_ylim(1e-2, 1e5); a.grid(alpha=.3); a.axvline(0.5, color='k', lw=.5)
    a.set_xlabel('rho (cycles/pixel)'); a.set_ylabel('radial periodogram / (PQ sigma^2)')
    a.set_title('Noisy-image periodograms normalised by the assumed white level: a white floor would sit at 1', fontsize=10)
    a.legend(fontsize=8)
    a = fig.add_subplot(gs[1, 2:4])
    for c, (cl, nm) in enumerate((('k', 'Y'), ('C0', 'Cb'), ('C3', 'Cr'))):
        a.semilogy(Rr.centres, real['pg_ycc'][c] / real['pg_ycc'][c][(Rr.centres > 0.08) & (Rr.centres < 0.1)].mean(),
                   color=cl, lw=1.4, label=f'real {nm}')
    a.axvline(0.25, color='C0', ls=':', lw=1); a.text(0.255, 2, '4:2:0 chroma\nNyquist (0.25)', fontsize=8, color='C0')
    a.set_xlim(0, 0.7); a.set_ylim(1e-3, 1e2); a.grid(alpha=.3); a.axvline(0.5, color='k', lw=.5)
    a.set_xlabel('rho (cycles/pixel)'); a.set_ylabel('radial periodogram, normalised at rho = 0.08-0.10')
    a.set_title('Real photo in YCbCr: luma vs chroma noise spectra (white noise would be flat)', fontsize=10)
    a.legend(fontsize=8)
    plt.suptitle(f'5.2(c) Real vs synthetic noise: residuals and spectra ({tag})', fontsize=11)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2c_real_vs_synthetic.png', dpi=105); plt.close()

    # ---- noise level function
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for c, cl in enumerate(('C3', 'C2', 'C0')):
        mb, sb, mx = real['nlf'][c]
        ok = mx < 0.98
        axs[0].scatter(mb[ok] * 255, sb[ok] * 255, s=3, color=cl, alpha=.25)
        bins = np.linspace(0, 255, 26)
        idx = np.digitize(mb[ok] * 255, bins)
        bx = [(bins[i - 1] + bins[i]) / 2 for i in range(1, len(bins)) if (idx == i).sum() >= 10]
        by = [np.median(sb[ok][idx == i] * 255) for i in range(1, len(bins)) if (idx == i).sum() >= 10]
        axs[0].plot(bx, by, '-o', color=cl, ms=4, lw=1.8, label=f'{"RGB"[c]}: binned median')
        axs[0].axhline(np.sqrt(real['s2_flat'][c]) * 255, color=cl, ls=':', lw=1)
        sat_ = mx >= 0.98
        if c == 1:
            axs[0].scatter(mb[sat_] * 255, sb[sat_] * 255, s=3, color='k', alpha=.3, label='blocks with clipped pixels')
    axs[0].set_xlabel('16 x 16 block mean (8-bit levels)'); axs[0].set_ylabel('block noise sigma (RMS of Haar HH, 8-bit levels)')
    axs[0].set_title('Real photo: noise level function (dotted: single sigma_flat used by Wiener)', fontsize=10)
    axs[0].legend(fontsize=8); axs[0].grid(alpha=.3); axs[0].set_ylim(0, None)
    # synthetic: same estimator on noisy - clean is flat by construction; show estimator on smooth synthetic blocks
    nl = []
    for c in range(3):
        h = haar_hh(noise[..., c])
        Mx, Nx = noise.shape[:2]
        hb = h.reshape(Mx // 16, 8, Nx // 16, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        mb = clean[..., c].reshape(Mx // 16, 16, Nx // 16, 16).mean(axis=(1, 3)).ravel()
        nl.append((mb, np.sqrt(np.mean(hb ** 2, 1))))
    for c, cl in enumerate(('C3', 'C2', 'C0')):
        axs[1].scatter(nl[c][0] * 255, nl[c][1] * 255, s=2, color=cl, alpha=.15)
    axs[1].axhline(20, color='k', ls=':', lw=1)
    axs[1].set_xlabel('16 x 16 block mean of the clean image'); axs[1].set_ylabel('block sigma of the injected noise (RMS of HH)')
    axs[1].set_title('Synthetic sigma = 20: signal-independent by construction', fontsize=10); axs[1].grid(alpha=.3)
    axs[1].set_ylim(0, None)
    plt.tight_layout(); plt.savefig(f'{OUTD}/5_2c_noise_level_function.png', dpi=115); plt.close()
    # NLF slope summary: binned medians at low/high means for G
    mb, sb, mx = real['nlf'][1]
    ok = mx < 0.98
    q = np.percentile(mb[ok], [10, 90])
    info['nlf_G_sigma_dark10pct_blocks'] = float(np.median(sb[ok][mb[ok] <= q[0]]) * 255)
    info['nlf_G_sigma_bright10pct_blocks'] = float(np.median(sb[ok][mb[ok] >= q[1]]) * 255)
    info['nlf_G_mean_dark10pct'] = float(np.median(mb[ok][mb[ok] <= q[0]]) * 255)
    info['nlf_G_mean_bright10pct'] = float(np.median(mb[ok][mb[ok] >= q[1]]) * 255)
    info['nlf_sat_blocks_sigma_G'] = float(np.median(sb[mx >= 0.98]) * 255) if (mx >= 0.98).any() else None
    # high- vs mid-band noise power ratio (white -> 1)
    Rr = real['Rr']
    band = lambda Rx, p, lo, hi: p[(Rx.centres >= lo) & (Rx.centres < hi)].mean()
    info['psd_ratio_G_0.40-0.50_over_0.15-0.25'] = float(band(Rr, real['pg'][1], .40, .50) / band(Rr, real['pg'][1], .15, .25))
    info['psd_ratio_syn_G_0.40-0.50_over_0.15-0.25'] = float(band(R, pg_noise[1], .40, .50) / band(R, pg_noise[1], .15, .25))
    info['psd_ratio_Cb_0.30-0.45_over_0.10-0.20'] = float(band(Rr, real['pg_ycc'][1], .30, .45) / band(Rr, real['pg_ycc'][1], .10, .20))
    info['psd_ratio_Y_0.30-0.45_over_0.10-0.20'] = float(band(Rr, real['pg_ycc'][0], .30, .45) / band(Rr, real['pg_ycc'][0], .10, .20))
    # tables
    rws = [['noise sigma, detrended 32x32 blocks, median (8-bit)'] + [f'{v * 255:.2f}' for v in st['sigma_med']] +
           [f'{v * 255:.2f}' for v in info['synthetic20_noise']['sigma_med']],
           ['noise sigma, detrended blocks, 10th percentile'] + [f'{v * 255:.2f}' for v in st['sigma_p10']] +
           [f'{v * 255:.2f}' for v in info['synthetic20_noise']['sigma_p10']],
           ['noise sigma, Haar HH MAD (median|HH|/0.6745)'] + [f'{v * 255:.2f}' for v in st['sigma_hh_mad']] +
           [f'{v * 255:.2f}' for v in info['synthetic20_noise']['sigma_hh_mad']],
           ['noise sigma, Haar HH RMS (unclipped 2x2 groups)'] + [f'{v * 255:.2f}' for v in st['sigma_hh_rms']] +
           [f'{v * 255:.2f}' for v in info['synthetic20_noise']['sigma_hh_rms']]]
    res['_real_rows'] = rws
    res['real'] = info
    return info


def add_real_tables(T, res):
    info = res['real']
    syn = info['synthetic20_noise']
    T.add('5.2(c) Noise estimates for the real photo (' + ('own photo' if info['own_photo'] else
          'Phone low-light JPEG example: Q3/tunnel_image.jpg, crop rows %d-%d, cols %d-%d' % (info['crop_rows'][0], info['crop_rows'][1] - 1,
                                                                          info['crop_cols'][0], info['crop_cols'][1] - 1)) +
          ') and for synthetic sigma = 20', ['estimator', 'real R', 'real G', 'real B', 'synth R', 'synth G', 'synth B'],
          res['_real_rows'],
          note='Flat-block estimator: 32 x 32 blocks, least-squares plane removed, std with n-3 dof, blocks containing a pixel '
               '>= 0.98 excluded; median over blocks is the sigma used by the Wiener filter (sigma_flat). HH: diagonal Haar '
               'detail (a-b-c+d)/2 of 2 x 2 blocks (variance sigma^2 for white noise); MAD = median|HH|/0.6745 (robust), '
               'RMS = sqrt(mean HH^2). For white noise all estimators agree; HH < sigma_flat means the noise power sits at '
               'low/mid frequencies (spatially correlated noise). On the real photo median|HH| is a multiple of 0.5 grey level '
               '(8-bit quantisation), so the MAD value is quantised; the RMS value is used for the second Wiener variant. '
               'Synthetic estimates on the textured reference are inflated by image structure (no block is perfectly flat).')
    na = info['synthetic20_noise_alone']
    rows = [['lag-1 horizontal autocorrelation (G, flattest 25% blocks)', f"{info['noise']['rho_h1']:.3f}", f"{syn['rho_h1']:.3f} / {na['rho_h1']:.3f}"],
            ['lag-1 vertical autocorrelation', f"{info['noise']['rho_v1']:.3f}", f"{syn['rho_v1']:.3f} / {na['rho_v1']:.3f}"],
            ['lag-1 diagonal autocorrelation', f"{info['noise']['rho_d1']:.3f}", f"{syn['rho_d1']:.3f} / {na['rho_d1']:.3f}"],
            ['lag-2 horizontal autocorrelation', f"{info['noise']['rho_h2']:.3f}", f"{syn['rho_h2']:.3f} / {na['rho_h2']:.3f}"],
            ['R-G correlation of block residuals', f"{info['noise']['corr_RG']:.3f}", f"{syn['corr_RG']:.3f} / {na['corr_RG']:.3f}"],
            ['G-B correlation of block residuals', f"{info['noise']['corr_GB']:.3f}", f"{syn['corr_GB']:.3f} / {na['corr_GB']:.3f}"],
            ['R-G correlation of Wiener residual (noisy - output)', f"{info['resid_corr_RG']:.3f}", f"{info['synthetic20_resid_corr_RG']:.3f}"],
            ['G-channel PSD ratio, band 0.40-0.50 / band 0.15-0.25 c/px (white noise: 1)',
             f"{info['psd_ratio_G_0.40-0.50_over_0.15-0.25']:.3f}", f"{info['psd_ratio_syn_G_0.40-0.50_over_0.15-0.25']:.3f} (noise alone)"],
            ['Y PSD ratio 0.30-0.45 / 0.10-0.20', f"{info['psd_ratio_Y_0.30-0.45_over_0.10-0.20']:.3f}", '1 (white)'],
            ['Cb PSD ratio 0.30-0.45 / 0.10-0.20', f"{info['psd_ratio_Cb_0.30-0.45_over_0.10-0.20']:.3f}", '1 (white)'],
            ['8x8-grid blockiness of Wiener residual luma (1 = none)', f"{info['resid_blockiness_luma']:.3f}",
             f"{info['synthetic20_resid_blockiness_luma']:.3f}"],
            ['G noise sigma in darkest 10% of blocks (8-bit), at block mean', f"{info['nlf_G_sigma_dark10pct_blocks']:.2f} at {info['nlf_G_mean_dark10pct']:.0f}", '20 (any level)'],
            ['G noise sigma in brightest 10% of unclipped blocks', f"{info['nlf_G_sigma_bright10pct_blocks']:.2f} at {info['nlf_G_mean_bright10pct']:.0f}", '20 (any level)'],
            ['G noise sigma in blocks with clipped pixels', 'n/a' if info['nlf_sat_blocks_sigma_G'] is None else f"{info['nlf_sat_blocks_sigma_G']:.2f}", '-'],
            ['fraction of crop pixels with a channel >= 0.98', f"{info['saturated_frac']:.3f}", '-']]
    T.add('5.2(c) Departures from white, stationary, signal-independent noise: real photo vs synthetic sigma = 20',
          ['statistic', 'real photo', 'synthetic sigma = 20 (noisy image / injected noise alone)'], rows,
          note='The block statistics use the same estimator on both images (detrended 32 x 32 blocks, flattest 25% of unclipped '
               'blocks). On the synthetic noisy image the small non-zero correlations come from residual image texture; on the '
               'injected noise alone they vanish. No PSNR / SSIM is reported for the real photo: there is no clean, registered reference.')


if __name__ == '__main__':
    main()
