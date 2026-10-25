"""Problem 4 - Edge-preserving smoothing: bilateral vs Kuwahara, de-blocking, and bilateral breakdown.

Everything the problem asks us to implement (bilateral, Kuwahara, soft-Kuwahara, PSNR, SSIM, the step-edge
generator, all metrics) is NumPy array arithmetic (see common.py and below). skimage is used once, only to
cross-check our SSIM.
Run:  python p4.py      (deterministic; ~2-3 min on a Ryzen 5 5600H)
"""
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import common as C

T0 = time.perf_counter()
D = C.out_dir('P4')
T = C.Tables(D)
RES = {'system': C.system_info()}

BLUE, ORANGE, AQUA, YELLOW, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#7f7f7f'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
                     'lines.linewidth': 1.6, 'savefig.dpi': 150, 'savefig.bbox': 'tight'})

# ============================================================================================
# Data: clean ground truth + additive Gaussian noise (sigma = 20, seed 2026)
# ============================================================================================
SIGMA, SEED = 20.0, 2026
clean = C.imread_gray(f'{C.DATA}/p4_ground_truth.png')
H, W = clean.shape
noisy = clean + np.random.default_rng(SEED).normal(0.0, SIGMA, clean.shape)    # NOT clipped: filters see it raw
clip = lambda x: np.clip(x, 0, 255)
C.imsave(f'{D}/clean.png', clean)
C.imsave(f'{D}/noisy_sigma20.png', noisy)


def dilate(b, r):
    """Binary dilation by a (2r+1)^2 square (Chebyshev distance <= r), by shifted ORs."""
    p = np.pad(b, r, constant_values=False)
    out = np.zeros_like(b)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + b.shape[0], dx:dx + b.shape[1]]
    return out


# true-edge pixels: a 4-neighbour differs by more than 2.5 grey levels (the ramp's internal steps are 1 level)
edge = np.zeros(clean.shape, bool)
dv = np.abs(np.diff(clean, axis=0)) > 2.5
dh = np.abs(np.diff(clean, axis=1)) > 2.5
edge[:-1] |= dv; edge[1:] |= dv; edge[:, :-1] |= dh; edge[:, 1:] |= dh
EDGE_BAND = dilate(edge, 3)                                   # pixels within 3 px of a true edge
FLAT = C.local_std(clean, 12) < 1e-9                          # whole 25x25 neighbourhood constant (excludes ramp)
RAMP = (clean > 60) & (clean < 200)
BAND_RECT = EDGE_BAND & dilate(clean == 200, 4)                                  # step 60 -> 200 (dI = 140)
BAND_CIRC = EDGE_BAND & dilate(clean == 20, 4) & ~dilate(RAMP, 4)               # step 60 -> 20 (dI = 40)
RES['masks'] = {'band_rect_px': int(BAND_RECT.sum()), 'band_circ_px': int(BAND_CIRC.sum()), 'edge_band_px': int(EDGE_BAND.sum()), 'flat_px': int(FLAT.sum())}
NOISE_POW_FLAT = np.mean((noisy - clean)[FLAT] ** 2)


def vrf(y):
    """Flat-region variance-reduction factor: residual noise power / input noise power (same pixels)."""
    return float(np.mean((y - clean)[FLAT] ** 2) / NOISE_POW_FLAT)


def scores(y):
    yc = clip(y)
    return {'psnr': C.psnr(clean, yc), 'ssim': C.ssim(clean, yc),
            'psnr_edge': C.psnr(clean[EDGE_BAND], yc[EDGE_BAND]), 'vrf': vrf(y),
            'psnr_rect': C.psnr(clean[BAND_RECT], yc[BAND_RECT]), 'psnr_circ': C.psnr(clean[BAND_CIRC], yc[BAND_CIRC])}


s_noisy = scores(noisy)
RES['noisy'] = s_noisy
ssim_lib = C.check_ssim(clean, clip(noisy))
T.text(f'**Input.** Ground truth `data/p4_ground_truth.png` (512x512). Noise: zero-mean Gaussian, '
       f'sigma = {SIGMA:g} grey levels, NumPy `default_rng({SEED})`, added in float and not clipped '
       f'(outputs clipped to [0,255] for PSNR/SSIM, data_range = 255). Noisy input: PSNR = {s_noisy["psnr"]:.2f} dB, '
       f'SSIM = {s_noisy["ssim"]:.4f} (skimage cross-check SSIM = {ssim_lib:.4f}, |diff| = '
       f'{abs(ssim_lib - s_noisy["ssim"]):.1e}). Flat mask: {FLAT.sum()} px; edge band (<= 3 px from a true edge): '
       f'{EDGE_BAND.sum()} px.')

# ============================================================================================
# 4.1  Matched effective smoothing strength
# ============================================================================================


def sigma_s_matched(N):
    """Equal RMS radius: Kuwahara sub-window offsets d in {0..a}^2 -> r_rms^2 = 2 mean(d^2) = a(2a+1)/3;
    Gaussian spatial kernel -> r_rms^2 = 2 sigma_s^2  =>  sigma_s^2 = a(2a+1)/6."""
    a = (N - 1) // 2
    return float(np.sqrt(a * (2 * a + 1) / 6.0))


def match_sigma_r(ss, target, iters=18):
    """Bisection on log(sigma_r): VRF_bilateral(sigma_r) decreases monotonically with sigma_r."""
    lo, hi = np.log(1.0), np.log(3000.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if vrf(C.bilateral(noisy, ss, np.exp(mid))) > target:
            lo = mid            # too little smoothing -> need larger sigma_r
        else:
            hi = mid
    sr = float(np.exp(0.5 * (lo + hi)))
    return sr, C.bilateral(noisy, ss, sr)


rows, OUT41 = [], {}
RES['4.1'] = {}
for N in (5, 7, 11):
    a = (N - 1) // 2
    yk = C.kuwahara(noisy, N)
    sk = scores(yk)
    nz = (noisy - clean)[FLAT]
    sk['cov_centre'] = float(np.mean((yk - clean)[FLAT] * nz) / np.mean(nz ** 2))   # = 1/(a+1)^2 for a fixed window
    ss = sigma_s_matched(N)
    sr, yb = match_sigma_r(ss, sk['vrf'])
    sb = scores(yb)
    yg = C.bilateral(noisy, ss, 1e9)                    # sigma_r -> inf: plain Gaussian of the same footprint
    sg = scores(yg)
    OUT41[N] = (yb, yk, yg)
    RES['4.1'][N] = {'a': a, 'sigma_s': ss, 'radius': int(np.ceil(3 * ss)), 'sigma_r': sr,
                     'vrf_theory_kuwahara': 1 / (a + 1) ** 2, 'kuwahara': sk, 'bilateral': sb, 'gaussian': sg}
    rows.append([N, f'{ss:.3f}', int(np.ceil(3 * ss)), f'{sr:.2f}', f'{1 / (a + 1) ** 2:.4f}', f'{sk["vrf"]:.4f}',
                 f'{sb["vrf"]:.4f}', f'{sb["psnr"]:.2f}', f'{sk["psnr"]:.2f}', f'{sb["ssim"]:.4f}', f'{sk["ssim"]:.4f}',
                 f'{sb["psnr_edge"]:.2f}', f'{sk["psnr_edge"]:.2f}', f'{sb["psnr_rect"]:.2f} / {sk["psnr_rect"]:.2f}',
                 f'{sb["psnr_circ"]:.2f} / {sk["psnr_circ"]:.2f}', f'{sg["psnr"]:.2f} / {sg["psnr_edge"]:.2f}'])
    print(f'N={N} done ({time.perf_counter() - T0:.0f}s)')
T.text('Kuwahara selection bias check (flat region): normalised covariance between output residual and the pixel own '
       'noise, E[(y-f) n_p]/E[n_p^2] (a fixed (a+1)^2 window containing p gives exactly 1/(a+1)^2): ' +
       ', '.join(f'N={N}: {RES["4.1"][N]["kuwahara"]["cov_centre"]:.4f} vs {RES["4.1"][N]["vrf_theory_kuwahara"]:.4f}'
                 for N in (5, 7, 11)))
T.add('4.1 Matched-strength comparison (sigma = 20). B = bilateral, K = classical Kuwahara',
      ['N', 'sigma_s', 'radius', 'sigma_r (matched)', 'VRF_K theory 1/(a+1)^2', 'VRF_K meas.', 'VRF_B meas.',
       'PSNR B', 'PSNR K', 'SSIM B', 'SSIM K', 'edge-band PSNR B', 'edge-band PSNR K',
       'rect edge (dI=140) PSNR B / K', 'circle edge (dI=40) PSNR B / K',
       'Gaussian (sigma_r=inf) PSNR / edge PSNR'], rows,
      note=f'Noisy input: PSNR {s_noisy["psnr"]:.2f} dB, SSIM {s_noisy["ssim"]:.4f}, edge-band PSNR '
           f'{s_noisy["psnr_edge"]:.2f} dB. VRF = flat-region residual noise power / input noise power.')

# ---- 4.1 figures -------------------------------------------------------------------------------
NH = 7
yb7, yk7, _ = OUT41[NH]
C.imsave(f'{D}/bilateral_N7_matched.png', clip(yb7))
C.imsave(f'{D}/kuwahara_N7.png', clip(yk7))
CROPS = {   # name: (row0, col0, size, display lo, hi)
    'A: rectangle corner': (56, 56, 64, 0, 255),
    'B: circle arc (45 deg)': (236, 404, 64, 0, 255),
    'C: ramp / circle / background junction': (262, 236, 64, 0, 255),
    'D: low-contrast ramp end (66 vs 60)': (284, 18, 64, 30, 110),
}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.9))
for a_, (im, t) in zip(ax, [(clean, 'clean ground truth'), (noisy, f'noisy, sigma={SIGMA:g}'),
                            (yb7, f'bilateral sigma_s={sigma_s_matched(NH):.2f}, sigma_r={RES["4.1"][NH]["sigma_r"]:.1f}'),
                            (yk7, f'Kuwahara N={NH}')]):
    a_.imshow(clip(im), cmap='gray', vmin=0, vmax=255)
    a_.set_title(t); a_.axis('off')
    for k, (r0, c0, s, lo, hi) in CROPS.items():
        a_.add_patch(Rectangle((c0 - .5, r0 - .5), s, s, fill=False, ec=ORANGE, lw=1.2))
        a_.text(c0 + 2, r0 - 4, k[0], color=ORANGE, fontsize=9, weight='bold')
fig.suptitle('4.1 Matched-strength outputs (N = 7) with crop locations', fontsize=10)
fig.savefig(f'{D}/fig41_overview.png'); plt.close(fig)

err_max = 40
fig = plt.figure(figsize=(15, 2.7 * len(CROPS)))
gs = fig.add_gridspec(len(CROPS), 7, width_ratios=[1] * 6 + [0.06], wspace=0.08, hspace=0.32)
for i, (k, (r0, c0, s, lo, hi)) in enumerate(CROPS.items()):
    sl = (slice(r0, r0 + s), slice(c0, c0 + s))
    panels = [(clean, f'clean [display {lo}-{hi}]'), (noisy, 'noisy'), (yb7, 'bilateral'), (yk7, f'Kuwahara N={NH}')]
    for j, (im, t) in enumerate(panels):
        a_ = fig.add_subplot(gs[i, j])
        a_.imshow(clip(im[sl]), cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        a_.set_title(t); a_.set_xticks([]); a_.set_yticks([])
        if j == 0:
            a_.set_ylabel(k.replace(': ', '\n').replace(' / ', '/\n').replace(' (', '\n('), fontsize=8.5)
    for j, (im, t) in enumerate([(yb7, '|bilateral - clean|'), (yk7, '|Kuwahara - clean|')]):
        e = np.abs(clip(im) - clean)[sl]
        a_ = fig.add_subplot(gs[i, 4 + j])
        hdl = a_.imshow(e, cmap='magma', vmin=0, vmax=err_max, interpolation='nearest')
        a_.set_title(f'{t}\nRMSE {np.sqrt(np.mean(e ** 2)):.1f}, max {e.max():.0f}', fontsize=8.5)
        a_.set_xticks([]); a_.set_yticks([])
    fig.colorbar(hdl, cax=fig.add_subplot(gs[i, 6]), label='|error|')
fig.suptitle(f'4.1b Zoomed 64x64 crops, matched strength N = {NH} (sigma_s = {sigma_s_matched(NH):.2f}, '
             f'sigma_r = {RES["4.1"][NH]["sigma_r"]:.1f})', fontsize=10, y=0.995)
fig.savefig(f'{D}/fig41_crops.png'); plt.close(fig)

# profiles: row-averaged step across the rectangle's left edge and one raw row through ramp -> circle
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
cols = np.arange(66, 96)
for im, lab, col, ls in [(clean, 'clean', 'k', '-'), (noisy, 'noisy', GREY, ':'), (yb7, 'bilateral', BLUE, '-'),
                         (yk7, f'Kuwahara N={NH}', ORANGE, '-'), (OUT41[NH][2], 'Gaussian (same sigma_s)', AQUA, '--')]:
    ax[0].plot(cols, im[100:200, cols].mean(0), ls, color=col, label=lab, marker='o' if lab != 'noisy' else None, ms=3)
ax[0].set_title('rectangle left edge (col 80): mean of rows 100-199'); ax[0].set_xlabel('column'); ax[0].set_ylabel('grey level')
ax[0].legend(frameon=False)
cols = np.arange(200, 300); r = 330
for im, lab, col in [(clean, 'clean', 'k'), (yb7, 'bilateral', BLUE), (yk7, f'Kuwahara N={NH}', ORANGE)]:
    ax[1].plot(cols, clip(im[r, cols]), color=col, label=lab, lw=1.2)
ax[1].set_title(f'single row {r}: ramp (~95-103) -> circle (20)'); ax[1].set_xlabel('column')
ax[1].legend(frameon=False)
fig.savefig(f'{D}/fig41_profiles.png'); plt.close(fig)

# ============================================================================================
# 4.2  Kuwahara blockiness: soft-Kuwahara (softmax over -var/tau, tau = kappa sigma^2)
# ============================================================================================


def kuwahara_labels(img, N):
    return np.argmin(C.kuwahara_stats(img, N)[1], axis=0)


def blockiness(y, lab, N):
    """Flat-region blockiness metrics on neighbour pairs whose both pixels are in FLAT.
    TV: mean |forward difference| (h and v pooled).
    FED (false-edge density): fraction of pairs with |diff| > T_N, T_N = 3 x std of a 1-px forward difference of
        an (a+1)x(a+1) box mean of pure noise = 3 sigma sqrt(2(a+1))/(a+1)^2 (the smoothest a single sub-window
        average can be, so larger jumps are produced by the selection, not by the averaging).
    nTV: TV / RMS flat residual (scale-free roughness: is the residual organised in jumps or smooth?).
    J (switch-jump ratio): mean |diff| across pairs whose arg-min sub-window differs / mean |diff| elsewhere."""
    a = (N - 1) // 2
    Tn = 3 * SIGMA * np.sqrt(2 * (a + 1)) / (a + 1) ** 2
    d, sw = [], []
    for ax_ in (0, 1):
        dd = np.abs(np.diff(y, axis=ax_))
        m = FLAT[1:] & FLAT[:-1] if ax_ == 0 else FLAT[:, 1:] & FLAT[:, :-1]
        s = (np.diff(lab, axis=ax_) != 0)
        d.append(dd[m]); sw.append(s[m])
    d, sw = np.concatenate(d), np.concatenate(sw)
    rms = np.sqrt(np.mean((y - clean)[FLAT] ** 2))
    return {'TV': float(d.mean()), 'nTV': float(d.mean() / rms), 'FED': float(np.mean(d > Tn)), 'T_N': float(Tn),
            'J': float(d[sw].mean() / d[~sw].mean()), 'switch_rate': float(sw.mean())}


KAPPAS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
RES['4.2'] = {'kappas': KAPPAS}
sweep = {}
rows = []
for N in (11, 15):
    lab = kuwahara_labels(noisy, N)
    yk = C.kuwahara(noisy, N)
    sweep[N] = {'classical': {**scores(yk), **blockiness(yk, lab, N)}, 'soft': {}}
    c = sweep[N]['classical']
    rows.append([N, 'classical (hard arg-min)', f'{c["TV"]:.3f}', f'{c["nTV"]:.3f}', f'{100 * c["FED"]:.2f}', f'{c["J"]:.2f}',
                 f'{c["vrf"]:.4f}', f'{c["psnr"]:.2f}', f'{c["ssim"]:.4f}', f'{c["psnr_edge"]:.2f}'])
    for kp in KAPPAS:
        ys = C.soft_kuwahara(noisy, N, kp * SIGMA ** 2)
        s = {**scores(ys), **blockiness(ys, lab, N)}
        sweep[N]['soft'][kp] = s
        rows.append([N, f'soft, kappa = {kp:g}', f'{s["TV"]:.3f}', f'{s["nTV"]:.3f}', f'{100 * s["FED"]:.2f}', f'{s["J"]:.2f}',
                     f'{s["vrf"]:.4f}', f'{s["psnr"]:.2f}', f'{s["ssim"]:.4f}', f'{s["psnr_edge"]:.2f}'])
RES['4.2']['sweep'] = sweep
T.add('4.2b kappa sweep (tau = kappa sigma^2), flat-region blockiness + fidelity',
      ['N', 'filter', 'TV_flat', 'nTV = TV/RMS', 'FED_flat (%)', 'switch-jump ratio J', 'VRF_flat', 'PSNR', 'SSIM', 'edge-band PSNR'],
      rows, note=f'T_N (FED threshold) = {sweep[11]["classical"]["T_N"]:.2f} (N=11), '
                 f'{sweep[15]["classical"]["T_N"]:.2f} (N=15) grey levels.')

# kappa selection rule: the largest kappa whose edge-band PSNR is not below the classical Kuwahara's at BOTH
# window sizes (de-blocking must not be bought with edge blur).
ok = [kp for kp in KAPPAS if all(sweep[N]['soft'][kp]['psnr_edge'] >= sweep[N]['classical']['psnr_edge'] for N in (11, 15))]
KAPPA = max(ok) if ok else 0.5
RES['4.2']['kappa_selected'] = KAPPA
rows = []
for N in (11, 15):
    c, s = sweep[N]['classical'], sweep[N]['soft'][KAPPA]
    for nm, v in (('classical', c), (f'soft (kappa={KAPPA:g})', s)):
        rows.append([N, nm, f'{v["TV"]:.3f}', f'{v["nTV"]:.3f}', f'{100 * v["FED"]:.2f}', f'{v["J"]:.2f}', f'{v["psnr"]:.2f}',
                     f'{v["ssim"]:.4f}', f'{v["psnr_edge"]:.2f}', f'{v["psnr_rect"]:.2f}', f'{v["psnr_circ"]:.2f}'])
    rows.append([N, 'reduction', f'{100 * (1 - s["TV"] / c["TV"]):.1f} %', f'{100 * (1 - s["nTV"] / c["nTV"]):.1f} %', f'{100 * (1 - s["FED"] / c["FED"]):.1f} %',
                 f'{c["J"]:.2f} -> {s["J"]:.2f}', f'{s["psnr"] - c["psnr"]:+.2f} dB', f'{s["ssim"] - c["ssim"]:+.4f}',
                 f'{s["psnr_edge"] - c["psnr_edge"]:+.2f} dB', f'{s["psnr_rect"] - c["psnr_rect"]:+.2f} dB',
                 f'{s["psnr_circ"] - c["psnr_circ"]:+.2f} dB'])
T.add(f'4.2b Before/after de-blocking at identical window sizes (selected kappa = {KAPPA:g}, tau = {KAPPA * SIGMA ** 2:g})',
      ['N', 'filter', 'TV_flat', 'nTV', 'FED_flat (%)', 'J', 'PSNR', 'SSIM', 'edge-band PSNR', 'rect-edge PSNR (dI=140)',
       'circle-edge PSNR (dI=40)'], rows)

# --- 4.2 figures
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for N, ls in ((11, '-'), (15, '--')):
    c = sweep[N]['classical']; sv = sweep[N]['soft']
    ax[0].plot(KAPPAS, [sv[k]['TV'] / c['TV'] for k in KAPPAS], ls, color=BLUE, marker='o', ms=4, label=f'TV, N={N}')
    ax[0].plot(KAPPAS, [sv[k]['FED'] / c['FED'] for k in KAPPAS], ls, color=ORANGE, marker='s', ms=4, label=f'FED, N={N}')
    ax[1].plot(KAPPAS, [sv[k]['psnr_edge'] - c['psnr_edge'] for k in KAPPAS], ls, color=BLUE, marker='o', ms=4, label=f'edge-band PSNR, N={N}')
    ax[1].plot(KAPPAS, [sv[k]['psnr'] - c['psnr'] for k in KAPPAS], ls, color=AQUA, marker='^', ms=4, label=f'global PSNR, N={N}')
    ax[2].plot(KAPPAS, [sv[k]['J'] for k in KAPPAS], ls, color=BLUE, marker='o', ms=4, label=f'soft, N={N}')
    ax[2].axhline(c['J'], ls=ls, color=ORANGE, lw=1.2, label=f'classical, N={N}')
for a_ in ax:
    a_.set_xscale('log'); a_.set_xlabel('kappa  (tau = kappa sigma^2)')
    a_.axvline(KAPPA, color=GREY, lw=1, ls=':')
ax[0].set_ylabel('soft / classical'); ax[0].set_title('flat-region blockiness, relative to classical')
ax[1].set_ylabel('dB (soft - classical)'); ax[1].set_title('fidelity change'); ax[1].axhline(0, color='k', lw=.8)
ax[2].set_ylabel('J'); ax[2].set_title('switch-jump ratio J (1 = no jump at selection switches)')
for a_ in ax:
    a_.legend(frameon=False, fontsize=7)
fig.suptitle(f'4.2b Soft-Kuwahara temperature sweep (dotted line: selected kappa = {KAPPA:g})', fontsize=10)
fig.savefig(f'{D}/fig42_kappa_sweep.png'); plt.close(fig)

BCROPS = {'flat background + rectangle corner': (20, 20, 96, 0, 255),
          'flat background only (display 35-85)': (2, 224, 64, 35, 85),
          'circle arc': (236, 404, 64, 0, 255)}
outs42 = {}
for N in (11, 15):
    outs42[N] = (C.kuwahara(noisy, N), C.soft_kuwahara(noisy, N, KAPPA * SIGMA ** 2))
    C.imsave(f'{D}/kuwahara_N{N}.png', clip(outs42[N][0]))
    C.imsave(f'{D}/soft_kuwahara_N{N}.png', clip(outs42[N][1]))
fig, ax = plt.subplots(len(BCROPS), 5, figsize=(14, 2.9 * len(BCROPS)))
for i, (k, (r0, c0, s, lo, hi)) in enumerate(BCROPS.items()):
    sl = (slice(r0, r0 + s), slice(c0, c0 + s))
    panels = [(noisy, 'noisy')]
    for N in (11, 15):
        panels += [(outs42[N][0], f'classical N={N}'), (outs42[N][1], f'soft N={N}, kappa={KAPPA:g}')]
    for j, (im, t) in enumerate(panels):
        ax[i, j].imshow(clip(im[sl]), cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        ax[i, j].set_title(t); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[i, 0].set_ylabel(k, fontsize=8)
fig.suptitle('4.2b Before (classical) / after (soft) at identical window sizes', fontsize=10)
fig.savefig(f'{D}/fig42_before_after.png'); plt.close(fig)

# mechanism figure: selection label map + output + horizontal profile, N = 15
N = 15
lab = kuwahara_labels(noisy, N)
r0, c0, s = 2, 224, 64
sl = (slice(r0, r0 + s), slice(c0, c0 + s))
fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
ax[0].imshow(lab[sl], cmap=matplotlib.colors.ListedColormap([BLUE, ORANGE, AQUA, YELLOW]), vmin=-.5, vmax=3.5,
             interpolation='nearest')
ax[0].set_title('arg-min sub-window label')
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=c_, label=l_) for c_, l_ in zip([BLUE, ORANGE, AQUA, YELLOW], ['NW', 'NE', 'SW', 'SE'])],
             loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=8)
ax[1].imshow(outs42[N][0][sl], cmap='gray', vmin=35, vmax=85, interpolation='nearest'); ax[1].set_title('classical N=15 [35-85]')
ax[2].imshow(outs42[N][1][sl], cmap='gray', vmin=35, vmax=85, interpolation='nearest'); ax[2].set_title(f'soft N=15, kappa={KAPPA:g} [35-85]')
for a_ in ax[:3]:
    a_.set_xticks([]); a_.set_yticks([]); a_.axhline(32, color='r', lw=.8, ls='--')
rr = r0 + 32
xs = np.arange(c0, c0 + s)
ax[3].plot(xs, outs42[N][0][rr, xs], color=ORANGE, label='classical', drawstyle='steps-mid')
ax[3].plot(xs, outs42[N][1][rr, xs], color=BLUE, label='soft')
sw = np.nonzero(np.diff(lab[rr, xs]))[0]
for x in sw:
    ax[3].axvline(xs[x] + .5, color=GREY, lw=.6, ls=':')
ax[3].axhline(60, color='k', lw=.8)
ax[3].set_title(f'row {rr} (dashed line); dotted = selection switches'); ax[3].set_xlabel('column'); ax[3].legend(frameon=False)
fig.suptitle('4.2a Mechanism: classical output jumps exactly where the arg-min label changes (flat region, true value 60)', fontsize=10)
fig.savefig(f'{D}/fig42_mechanism.png'); plt.close(fig)

# ============================================================================================
# 4.2c  Per-pixel operation counts + measured wall-clock
# ============================================================================================


def kuwahara_naive(img, N):
    """Direct Kuwahara (no integral images): every sub-window sum and sum of squares accumulated explicitly."""
    a = (N - 1) // 2
    s = a + 1
    Hh, Ww = img.shape
    p = np.pad(img, a, mode='symmetric')
    means, vars_ = [], []
    for r0_, c0_ in ((0, 0), (0, a), (a, 0), (a, a)):          # NW, NE, SW, SE (same order as common.py)
        S1 = np.zeros((Hh, Ww)); S2 = np.zeros((Hh, Ww))
        for dy in range(s):
            for dx in range(s):
                q = p[r0_ + dy:r0_ + dy + Hh, c0_ + dx:c0_ + dx + Ww]
                S1 += q; S2 += q * q
        m = S1 / s ** 2
        means.append(m); vars_.append(np.maximum(S2 / s ** 2 - m * m, 0))
    k = np.argmin(np.array(vars_), axis=0)
    return np.take_along_axis(np.array(means), k[None], 0)[0]


def best_time(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)


def ops(kind, N=None, r=None):
    """(additions/subtractions, multiplications/divisions, exponentials, comparisons) per output pixel."""
    if kind == 'kuw_naive':        # 4 windows x [sum: n-1 add; sumsq: n mul + n-1 add; mean, E[x^2], m^2: 3 mul; var: 1 sub]
        n = ((N + 1) // 2) ** 2
        return 4 * (2 * n - 1), 4 * (n + 3), 0, 3
    if kind == 'kuw_int':          # x^2: 1 mul; 2 integral images (row+col cumsum): 4 add;
        return 4 + 4 * (6 + 1), 1 + 4 * 3, 0, 3     # per window: 2 box sums (3 add each), 3 mul, 1 sub; argmin: 3 cmp
    if kind == 'soft':             # integral Kuwahara + min(3 cmp) + 4 sub (v - vmin) + 4 mul (x 1/tau) + 4 exp
        a_, m_, e_, c_ = ops('kuw_int')               # + weighted sum (4 mul + 3 add) + weight sum (3 add) + 1 div
        return a_ + 4 + 3 + 3, m_ + 4 + 4 + 1, 4, c_
    if kind == 'bilateral':        # per neighbour: diff 1 add, square 1 mul, x 1/(2 sr^2) 1 mul, exp, ws*wr 1 mul,
        K = (2 * r + 1) ** 2       # w*I_q 1 mul, num += 1 add, den += 1 add; + 1 final division
        return 3 * K, 4 * K + 1, K, 0


x7 = noisy
ss7, sr7 = sigma_s_matched(7), RES['4.1'][7]['sigma_r']
ss11, sr11 = sigma_s_matched(11), RES['4.1'][11]['sigma_r']
chk = kuwahara_naive(noisy, 11)
agree = float(np.mean(np.abs(chk - C.kuwahara(noisy, 11)) < 1e-9))
cases = [('Classical Kuwahara, direct sums', 'kuw_naive', 7, None, lambda: kuwahara_naive(x7, 7)),
         ('Classical Kuwahara, direct sums', 'kuw_naive', 11, None, lambda: kuwahara_naive(x7, 11)),
         ('Classical Kuwahara, integral images', 'kuw_int', 7, None, lambda: C.kuwahara(x7, 7)),
         ('Classical Kuwahara, integral images', 'kuw_int', 11, None, lambda: C.kuwahara(x7, 11)),
         (f'Soft-Kuwahara (integral images, kappa={KAPPA:g})', 'soft', 11, None, lambda: C.soft_kuwahara(x7, 11, KAPPA * SIGMA ** 2)),
         (f'Bilateral (matched to N=7: sigma_s={ss7:.2f}, r=6)', 'bilateral', 7, int(np.ceil(3 * ss7)), lambda: C.bilateral(x7, ss7, sr7)),
         (f'Bilateral (matched to N=11: sigma_s={ss11:.2f}, r=10)', 'bilateral', 11, int(np.ceil(3 * ss11)), lambda: C.bilateral(x7, ss11, sr11))]
rows = []
RES['4.2c'] = []
for name, kind, N, r, f in cases:
    ad, mu, ex, cm = ops(kind, N, r)
    t = best_time(f, reps=3 if kind == 'bilateral' else 5)
    ns = t / (H * W) * 1e9
    flops = ad + mu + 20 * ex + cm
    RES['4.2c'].append({'filter': name, 'N': N, 'adds': ad, 'mults': mu, 'exps': ex, 'cmps': cm, 'time_s': t, 'ns_per_px': ns})
    rows.append([name, N, ad, mu, ex, cm, flops, f'{t * 1e3:.1f}', f'{ns:.1f}'])
T.add('4.2c Per-pixel operation counts and measured time (512x512, best of 3-5 runs, NumPy, single process)',
      ['filter', 'N', 'additions', 'multiplications (incl. div)', 'exp', 'comparisons', 'flop-equiv. (exp = 20)',
       'time (ms)', 'ns / pixel'], rows,
      note=f'Direct-sum and integral-image Kuwahara outputs agree on {100 * agree:.3f} % of pixels (|diff| < 1e-9). '
           f'Machine: {RES["system"].get("cpu", "")}, NumPy {np.__version__}.')
RES['4.2c_agree'] = agree

# ============================================================================================
# 4.3  Bilateral breakdown on synthetic step edges
# ============================================================================================


def make_step(H=128, W=128, I1=100.0, dI=50.0, sigma=0.0, seed=None):
    """2-D step edge: left half I1, right half I1 + dI (vertical boundary between columns W/2-1 and W/2),
    plus i.i.d. N(0, sigma^2) noise from default_rng(seed). Returns (clean, noisy) float64, NOT clipped."""
    f = np.full((H, W), float(I1))
    f[:, W // 2:] += dI
    return f, f + np.random.default_rng(seed).normal(0.0, sigma, (H, W))


def step_contrast(y, W):
    """Row-averaged contrast across the boundary: mean of the 2 columns right of it minus the 2 columns left."""
    c = W // 2
    return float(y[:, c:c + 2].mean() - y[:, c - 2:c].mean())


SS3, R3 = 2.0, 6
HS, WS, I1, DI = 128, 128, 100.0, 50.0
K_RULE = 2.0                     # protocol P1: sigma_r = 2 sigma_noise
SR_FIXED = 0.5 * DI              # protocol P2: sigma_r = 25 (fixed)
NCRS = np.geomspace(0.02, 2.0, 40)
SEEDS = 8
f0, _ = make_step(HS, WS, I1, DI, 0.0, 0)
D_GAUSS = step_contrast(C.bilateral(f0, SS3, 1e9, R3), WS)    # linear Gaussian (same sigma_s, radius) of the clean step
band = np.zeros((HS, WS), bool); band[:, WS // 2 - 3:WS // 2 + 3] = True


def norm_ret(Dc):
    return 100 * (Dc - D_GAUSS) / (DI - D_GAUSS)


curves = {'P1': [], 'P2': []}
per_seed = {'P1': np.zeros((len(NCRS), SEEDS)), 'P2': np.zeros((len(NCRS), SEEDS))}
ebp = {'P1': [], 'P2': [], 'input': []}
for i, ncr in enumerate(NCRS):
    sig = ncr * DI
    acc = {'P1': [], 'P2': []}; eacc = {'P1': [], 'P2': [], 'input': []}
    for s in range(SEEDS):
        f, g = make_step(HS, WS, I1, DI, sig, seed=10_000 + 100 * i + s)       # fresh image per (NCR, seed)
        eacc['input'].append(np.mean((g - f)[band] ** 2))
        for P, sr in (('P1', K_RULE * sig), ('P2', SR_FIXED)):
            y = C.bilateral(g, SS3, sr, R3)
            acc[P].append(step_contrast(y, WS))
            per_seed[P][i, s] = acc[P][-1]
            eacc[P].append(np.mean((y - f)[band] ** 2))
    for P in acc:
        curves[P].append((np.mean(acc[P]), np.std(acc[P]) / np.sqrt(SEEDS)))
    for P in eacc:
        ebp[P].append(10 * np.log10(255 ** 2 / np.mean(eacc[P])))
print(f'4.3 sweep done ({time.perf_counter() - T0:.0f}s)')


def crossing(x, y, level):
    """First downward crossing of `level` by y(x), linearly interpolated in log(x)."""
    for j in range(len(x) - 1):
        if y[j] >= level > y[j + 1]:
            t = (y[j] - level) / (y[j] - y[j + 1])
            return float(np.exp(np.log(x[j]) + t * (np.log(x[j + 1]) - np.log(x[j]))))
    return float('nan')


def rho(ncr, P):
    sig = ncr * DI
    sr = K_RULE * sig if P == 'P1' else SR_FIXED
    return np.exp(-DI ** 2 / (2 * (sr ** 2 + 2 * sig ** 2)))


def meanfield_contrast(ncr, P):
    """Expected-weight prediction: replace each range weight by its expectation over the noise.
    same side (q != p): c = sr / sqrt(sr^2 + 2 sigma^2); cross-edge: c * rho; centre pixel: 1."""
    sig = ncr * DI
    sr = K_RULE * sig if P == 'P1' else SR_FIXED
    cs = sr / np.sqrt(sr ** 2 + 2 * sig ** 2)
    rh = rho(ncr, P)
    dy, dx = np.mgrid[-R3:R3 + 1, -R3:R3 + 1]
    ws = np.exp(-(dx ** 2 + dy ** 2) / (2 * SS3 ** 2))
    v = []
    for x in (-2, -1, 0, 1):                        # columns c-2, c-1 (I1) and c, c+1 (I1+dI), relative to c = W/2
        same = (x + dx >= 0) == (x >= 0)
        w = ws * np.where(same, cs, cs * rh); w[R3, R3] = ws[R3, R3]
        v.append(np.sum(w * DI * (x + dx >= 0)) / w.sum())
    return (v[2] + v[3] - v[0] - v[1]) / 2


fine = np.geomspace(0.01, 3, 2000)
NCR_STAR = {}
pred = {}
for P in ('P1', 'P2'):
    m = np.array([c[0] for c in curves[P]])
    nr = norm_ret(m)
    mf = norm_ret(np.array([meanfield_contrast(n, P) for n in fine]))
    pred[P] = mf
    NCR_STAR[P] = {'measured_norm50': crossing(NCRS, nr, 50.0),
                   'measured_raw50': crossing(NCRS, 100 * m / DI, 50.0),
                   'meanfield_norm50': crossing(fine, mf, 50.0),
                   'rho_half': crossing(fine, -rho(fine, P), -0.5)}
    ps = np.array([crossing(NCRS, norm_ret(per_seed[P][:, s]), 50.0) for s in range(SEEDS)])
    NCR_STAR[P]['per_seed_mean'] = float(np.nanmean(ps)) if np.isfinite(ps).any() else float('nan')
    NCR_STAR[P]['per_seed_std'] = float(np.nanstd(ps)) if np.isfinite(ps).any() else float('nan')
    NCR_STAR[P]['per_seed_n_crossing'] = int(np.isfinite(ps).sum())
    NCR_STAR[P]['min_norm_retention'] = float(nr.min())
    NCR_STAR[P]['ncr_at_min'] = float(NCRS[np.argmin(nr)])
# closed form for rho = 1/2
NCR_STAR['P1']['rho_half_closed'] = 1 / np.sqrt(2 * (K_RULE ** 2 + 2) * np.log(2))
NCR_STAR['P2']['rho_half_closed'] = float(np.sqrt((1 / np.log(2) - 2 * (SR_FIXED / DI) ** 2) / 4)) if 1 / np.log(2) > 2 * (SR_FIXED / DI) ** 2 else float('nan')
RES['4.3'] = {'sigma_s': SS3, 'radius': R3, 'H': HS, 'W': WS, 'I1': I1, 'dI': DI, 'k': K_RULE, 'sr_fixed': SR_FIXED,
              'seeds': SEEDS, 'D_gauss': D_GAUSS, 'ncr': NCRS, 'NCR_star': NCR_STAR,
              'contrast': {P: [c[0] for c in curves[P]] for P in curves},
              'contrast_sem': {P: [c[1] for c in curves[P]] for P in curves}, 'edge_psnr': ebp}

rows = []
for j in range(0, len(NCRS), 3):
    rows.append([f'{NCRS[j]:.3f}', f'{NCRS[j] * DI:.1f}',
                 f'{100 * curves["P1"][j][0] / DI:.1f}', f'{norm_ret(curves["P1"][j][0]):.1f}', f'{rho(NCRS[j], "P1"):.3f}',
                 f'{100 * curves["P2"][j][0] / DI:.1f}', f'{norm_ret(curves["P2"][j][0]):.1f}', f'{rho(NCRS[j], "P2"):.3f}',
                 f'{ebp["input"][j]:.2f}', f'{ebp["P1"][j]:.2f}', f'{ebp["P2"][j]:.2f}'])
T.add('4.3 Step-edge breakdown sweep (every 3rd NCR shown; 8 seeds each, fresh image per NCR/seed)',
      ['NCR', 'sigma_noise', 'P1 raw retention %', 'P1 norm. retention %', 'P1 rho', 'P2 raw %', 'P2 norm. %', 'P2 rho',
       'edge PSNR input', 'edge PSNR P1', 'edge PSNR P2'], rows,
      note=f'P1: sigma_r = {K_RULE:g} sigma_noise; P2: sigma_r = {SR_FIXED:g} fixed. sigma_s = {SS3:g}, radius {R3}. '
           f'Linear Gaussian reference contrast = {D_GAUSS:.2f} of dI = {DI:g} ({100 * D_GAUSS / DI:.1f} %).')
T.add('4.3 Critical noise-to-contrast ratio NCR*',
      ['protocol', 'measured (norm. retention = 50 %)', 'per-seed NCR* mean +- std (n crossing)', 'min norm. retention (at NCR)', 'measured (raw retention = 50 %)',
       'mean-field prediction (norm. 50 %)', 'rho = 1/2 (numeric)', 'rho = 1/2 closed form'],
      [[P, f'{v["measured_norm50"]:.3f}', f'{v["per_seed_mean"]:.3f} +- {v["per_seed_std"]:.3f} ({v["per_seed_n_crossing"]}/{SEEDS})',
        f'{v["min_norm_retention"]:.1f} % ({v["ncr_at_min"]:.3f})', f'{v["measured_raw50"]:.3f}', f'{v["meanfield_norm50"]:.3f}',
        f'{v["rho_half"]:.3f}', f'{v["rho_half_closed"]:.3f}'] for P, v in NCR_STAR.items()])

# --- 4.3 figures
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for P, col, lab in (('P1', BLUE, f'P1: sigma_r = {K_RULE:g} sigma_noise'), ('P2', ORANGE, f'P2: sigma_r = {SR_FIXED:g} (fixed)')):
    m = np.array([c[0] for c in curves[P]]); se = np.array([c[1] for c in curves[P]])
    nr = norm_ret(m); nse = 100 * se / (DI - D_GAUSS)
    ax[0, 0].fill_between(NCRS, nr - 2 * nse, nr + 2 * nse, color=col, alpha=.2, lw=0)
    ax[0, 0].plot(NCRS, nr, 'o-', color=col, ms=3.5, label=f'{lab} (measured)')
    ax[0, 0].plot(fine, pred[P], '--', color=col, lw=1.1, label=f'{lab} (mean-field theory)')
    ns = NCR_STAR[P]['measured_norm50']
    if np.isfinite(ns):
        ax[0, 0].axvline(ns, color=col, lw=.9, ls=':')
        ax[0, 0].annotate(f'NCR* = {ns:.3f}\n(per-seed {NCR_STAR[P]["per_seed_mean"]:.3f} +- {NCR_STAR[P]["per_seed_std"]:.3f})',
                          xy=(ns, 50), xytext=(0.62, 54), color=col, fontsize=9, weight='bold',
                          arrowprops=dict(arrowstyle='->', color=col))
        ax[0, 0].plot([ns], [50], 'D', color=col, ms=7, mec='k')
    else:
        ax[0, 0].text(0.025, 60, f'P2: no 50 % crossing\n(min {NCR_STAR[P]["min_norm_retention"]:.0f} % at NCR {NCR_STAR[P]["ncr_at_min"]:.2f})',
                      color=col, fontsize=8.5, weight='bold')
    ax[0, 1].plot(NCRS, 100 * m / DI, 'o-', color=col, ms=3.5, label=lab)
    ax[1, 0].plot(NCRS, ebp[P], 'o-', color=col, ms=3.5, label=lab)
    ax[1, 1].plot(fine, rho(fine, P), color=col, label=lab)
    ax[1, 1].axvline(NCR_STAR[P]['rho_half'], color=col, lw=.9, ls=':')
ax[0, 0].axhline(50, color='k', lw=.8)
ax[0, 0].set_ylabel('normalised edge retention (%)\n100 = perfect step, 0 = linear Gaussian blur')
ax[0, 0].set_title('(a) edge retention vs NCR, NCR* = 50 % crossing')
ax[0, 1].axhline(100 * D_GAUSS / DI, color=AQUA, lw=1.2, ls='--', label=f'linear Gaussian sigma_s={SS3:g} ({100 * D_GAUSS / DI:.1f} %)')
ax[0, 1].axhline(100, color='k', lw=.8)
ax[0, 1].set_ylabel('% of step contrast retained'); ax[0, 1].set_title('(b) raw boundary-contrast retention')
ax[1, 0].plot(NCRS, ebp['input'], 'o-', color=GREY, ms=3, label='noisy input')
ax[1, 0].set_ylabel('edge-band PSNR (dB, 6 columns at the step)'); ax[1, 0].set_title('(c) secondary metric: edge-band PSNR')
ax[1, 1].axhline(.5, color='k', lw=.8)
ax[1, 1].set_ylabel('rho = E[w_r cross] / E[w_r same]'); ax[1, 1].set_title('(d) predicted range-kernel discrimination rho (dotted: rho = 1/2)')
for a_ in ax.ravel():
    a_.set_xscale('log'); a_.set_xlabel('NCR = sigma_noise / |dI|'); a_.legend(frameon=False, fontsize=7.5)
fig.suptitle(f'4.3 Bilateral breakdown on synthetic step edges (dI = {DI:g}, sigma_s = {SS3:g}, {SEEDS} seeds per NCR)', fontsize=10)
fig.tight_layout()
fig.savefig(f'{D}/fig43_ncr_curve.png'); plt.close(fig)

ex = [0.1, 0.25, NCR_STAR['P1']['measured_norm50'], 0.6, 1.2]
fig, ax = plt.subplots(3, len(ex), figsize=(14, 7.6))
for j, ncr in enumerate(ex):
    f, g = make_step(HS, WS, I1, DI, ncr * DI, seed=999)
    y = C.bilateral(g, SS3, K_RULE * ncr * DI, R3)
    lo, hi = I1 - 30, I1 + DI + 30
    ax[0, j].imshow(g[:, 32:96], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest'); ax[0, j].set_title(f'noisy, NCR = {ncr:.3f}')
    ax[1, j].imshow(y[:, 32:96], cmap='gray', vmin=lo, vmax=hi, interpolation='nearest'); ax[1, j].set_title(f'bilateral (P1), retention {norm_ret(step_contrast(y, WS)):.0f} %')
    for a_ in ax[:2, j]:
        a_.set_xticks([]); a_.set_yticks([])
    xs = np.arange(48, 80)
    ax[2, j].plot(xs, f[:, xs].mean(0), 'k-', label='clean')
    ax[2, j].plot(xs, y[:, xs].mean(0), 'o-', color=BLUE, ms=3, label='bilateral')
    ax[2, j].plot(xs, C.bilateral(f, SS3, 1e9, R3)[:, xs].mean(0), '--', color=AQUA, label='linear Gaussian')
    ax[2, j].set_xlabel('column'); ax[2, j].set_title('row-averaged profile')
ax[2, 0].legend(frameon=False, fontsize=7)
fig.suptitle(f'4.3 Example step edges below / at / above NCR* (P1, sigma_r = 2 sigma_noise; middle column at NCR*)', fontsize=10)
fig.savefig(f'{D}/fig43_examples.png'); plt.close(fig)

RES['runtime_s'] = time.perf_counter() - T0
T.text(f'Total runtime: {RES["runtime_s"]:.0f} s. System: {RES["system"]}')
T.save()
C.save_json(f'{D}/results.json', RES)
print(f'done in {RES["runtime_s"]:.0f}s')
