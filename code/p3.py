"""Problem 3 - Homomorphic filtering: illumination and reflectance."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import common as C

D = C.out_dir('P3')
T = C.Tables(D)
DS = 4
full = C.imread_gray(f'{C.ROOT}/Q3/tunnel_image.jpg')            # 3644 x 3000, luma
I = C.box_downsample(full, DS)                                      # 911 x 750 (4x4 block mean)
M, N = I.shape
T.text(f'Input: Q3/tunnel_image.jpg {full.shape} -> luma -> {DS}x{DS} block mean -> {I.shape}; '
       f'median {np.median(I):.1f}, {100 * np.mean(I >= 250):.2f} % pixels >= 250.')
C.imsave(f'{D}/input_gray.png', I)

CENTER = (339, 368)                                                 # centroid of the saturated light opening
ROIS = {'shadow A (outer wall, lower-left)': (slice(550, 700), slice(150, 350)),
        'shadow B (deep shadow, top-left)': (slice(50, 200), slice(50, 250)),
        'bright (opening + inner rings)': (slice(260, 420), slice(290, 450))}


def homomorphic(img, gL, gH, D0, c=1.0, pad='reflect'):
    """z = ln(1+I); pad to 2M x 2N (mirror); Z_c = centred FFT; multiply by
    H = (gH - gL)[1 - exp(-c D^2/D0^2)] + gL; invert; exp(.) - 1."""
    z = np.log1p(img)
    Zc = C.pad_spectrum(z, pad)
    Dg = C.dist_grid(Zc.shape)
    H = (gH - gL) * (1 - np.exp(-c * Dg ** 2 / D0 ** 2)) + gL
    return np.expm1(C.apply_centred(Zc, H, img.shape))


def to8(a, lo=0.1, hi=99.9):
    """Linear display/measurement mapping to [0,255] with percentile clipping (0.1 % each side)."""
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / (h - l) * 255, 0, 255)


yy, xx = np.indices(I.shape)
RR = np.hypot(yy - CENTER[0], xx - CENTER[1]).astype(int)


def radial_profile(a):
    return np.bincount(RR.ravel(), a.ravel()) / np.bincount(RR.ravel())


R_SAT = float(np.sqrt(np.sum(I >= 250) / np.pi))      # equivalent radius of the saturated (information-free, flat) opening
r_core = int(round(R_SAT))


def metrics(o8):
    big = C.gaussian_blur(o8, 50.0)                                 # large-scale brightness ("illumination")
    cv = big.std() / big.mean()
    ls = C.local_std(o8, 3)                                         # 7x7 local standard deviation
    p = radial_profile(o8)[:420] / 255
    # halo index: the input is clipped flat inside the opening (r < R_SAT), so any rim-above-centre structure
    # there is created by the filter: halo = (brightest rim value) - (mean of the inner half of the disc)
    rise = float(p[:r_core + 4].max() - p[:r_core // 2].mean())
    out = {'CV_large_scale': cv, 'halo_rise': rise}
    for k, (sy, sx) in ROIS.items():
        out['ls ' + k] = ls[sy, sx].mean()
        out['sat ' + k] = 100 * np.mean(o8[sy, sx] >= 250)
    return out


base8 = to8(I)
mb = metrics(base8)

# ---- the parameter sweep
gLs, gHs, D0s = (0.15, 0.35, 0.6), (1.2, 1.6, 2.2), (5, 15, 50)
outs, met = {}, {}
for D0 in D0s:
    for gL in gLs:
        for gH in gHs:
            o = to8(homomorphic(I, gL, gH, D0))
            outs[(gL, gH, D0)] = o
            met[(gL, gH, D0)] = metrics(o)
HALO_T = 0.04                     # 10 grey levels of filter-made rim-over-centre structure is clearly visible
for D0 in D0s:
    fig, ax = plt.subplots(3, 3, figsize=(14, 17))
    for i, gL in enumerate(gLs):
        for j, gH in enumerate(gHs):
            m = met[(gL, gH, D0)]
            a = ax[i, j]
            a.imshow(outs[(gL, gH, D0)], cmap='gray', vmin=0, vmax=255)
            halo = m['halo_rise'] > HALO_T
            a.set_title(f'gL={gL}, gH={gH}, D0={D0}\nCV={m["CV_large_scale"]:.3f}  halo={m["halo_rise"]:.3f}'
                        + ('  HALO' if halo else ''), color='r' if halo else 'k', fontsize=10)
            a.axis('off')
    plt.tight_layout(); plt.savefig(f'{D}/3_2_sweep_D0_{D0}.png', dpi=60); plt.close()
rows = []
for (gL, gH, D0), m in met.items():
    rows.append([gL, gH, D0, m['CV_large_scale'], m['halo_rise'], 'YES' if m['halo_rise'] > HALO_T else 'no',
                 m['ls shadow A (outer wall, lower-left)'], m['ls shadow B (deep shadow, top-left)'], m['ls bright (opening + inner rings)'],
                 m['sat bright (opening + inner rings)']])
rows.insert(0, ['input', '-', '-', mb['CV_large_scale'], mb['halo_rise'], '-', mb['ls shadow A (outer wall, lower-left)'],
                mb['ls shadow B (deep shadow, top-left)'], mb['ls bright (opening + inner rings)'], mb['sat bright (opening + inner rings)']])
T.add('3.2 Homomorphic sweep (c = 1, padded grid 1822 x 1500, mirror padding). CV = std/mean of the sigma=50 px blurred output '
      '(lower = flatter illumination); halo index = (brightest rim) - (mean inner half) of the radial profile inside the saturated, '
      'originally flat light opening (R_sat = %.1f px), in units of 255' % R_SAT,
      ['gamma_L', 'gamma_H', 'D0', 'CV (flatness)', 'halo rise', f'halo > {HALO_T:.3f}?', 'local std shadow A', 'local std shadow B',
       'local std bright', '% sat. bright ROI'], rows)

# choose: flattest illumination among halo-free settings that keep the bright ROI unsaturated (< 5 %)
ok = [k for k in met if met[k]['halo_rise'] <= HALO_T and met[k]['sat bright (opening + inner rings)'] < 15]
best = min(ok, key=lambda k: met[k]['CV_large_scale'])
worst_halo = max(met, key=lambda k: met[k]['halo_rise'])
T.text(f'Selected (flattest halo-free): gamma_L={best[0]}, gamma_H={best[1]}, D0={best[2]}. Strongest halo: {worst_halo}.')

# ---- comparison with global histogram equalisation
he = C.hist_equalize(I)
mh = metrics(he)
hm = outs[best]
mm = met[best]
rows = []
for nm, m in (('input (percentile stretch)', mb), ('global histogram equalisation', mh),
              (f'homomorphic {best}', mm), (f'homomorphic {worst_halo} (halo case)', met[worst_halo])):
    rows.append([nm, m['ls shadow A (outer wall, lower-left)'], m['ls shadow B (deep shadow, top-left)'],
                 m['ls bright (opening + inner rings)'], m['sat bright (opening + inner rings)'], m['CV_large_scale'], m['halo_rise']])
T.add('3.2 Local contrast: homomorphic vs global histogram equalisation (7x7 local std on the 0-255 output)',
      ['method', 'local std shadow A', 'local std shadow B', 'local std bright ROI', '% saturated (>=250) in bright ROI',
       'CV (flatness)', 'halo rise'], rows)

# noise share of the shadow "contrast": compare with a lightly smoothed version
rows = []
for nm, o in (('HE', he), ('homomorphic best', hm)):
    sm = C.gaussian_blur(o, 1.5)
    rows.append([nm, C.local_std(o, 3)[ROIS['shadow B (deep shadow, top-left)']].mean(),
                 C.local_std(sm, 3)[ROIS['shadow B (deep shadow, top-left)']].mean(),
                 C.local_std(o, 3)[ROIS['shadow A (outer wall, lower-left)']].mean(),
                 C.local_std(sm, 3)[ROIS['shadow A (outer wall, lower-left)']].mean()])
T.add('3.2 How much of the shadow local std is structure vs amplified sensor noise (local std before/after a sigma=1.5 blur)',
      ['method', 'shadow B raw', 'shadow B after blur', 'shadow A raw', 'shadow A after blur'], rows)

fig, ax = plt.subplots(1, 4, figsize=(22, 7.5))
for a, (im, t) in zip(ax, [(base8, 'input (display stretch)'), (he, 'global histogram equalisation'),
                           (hm, f'homomorphic gL={best[0]}, gH={best[1]}, D0={best[2]}'),
                           (outs[worst_halo], f'halo case {worst_halo}')]):
    a.imshow(im, cmap='gray', vmin=0, vmax=255); a.set_title(t); a.axis('off')
for (sy, sx), c in zip(ROIS.values(), ('c', 'y', 'm')):
    for a in ax:
        a.add_patch(Rectangle((sx.start, sy.start), sx.stop - sx.start, sy.stop - sy.start, fill=False, ec=c, lw=1.5))
plt.tight_layout(); plt.savefig(f'{D}/3_2_comparison.png', dpi=75); plt.close()
fig, ax = plt.subplots(2, 3, figsize=(18, 11))
for j, (im, t) in enumerate([(he, 'HE'), (hm, 'homomorphic (selected)'), (outs[worst_halo], 'homomorphic halo case')]):
    ax[0, j].imshow(im[ROIS['bright (opening + inner rings)']], cmap='gray', vmin=0, vmax=255); ax[0, j].set_title(t + ': bright ROI')
    ax[1, j].imshow(im[ROIS['shadow A (outer wall, lower-left)']], cmap='gray', vmin=0, vmax=255); ax[1, j].set_title(t + ': shadow A')
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/3_2_crops.png', dpi=80); plt.close()
fig, ax = plt.subplots(figsize=(9, 4.5))
for nm, o in (('input', base8), ('HE', he), ('homomorphic selected', hm), ('halo case', outs[worst_halo])):
    ax.plot(radial_profile(o)[:420], label=nm)
ax.axvline(R_SAT, c='k', ls=':', label='saturated-opening radius')
ax.set_xlabel('distance from light centre (px)'); ax.set_ylabel('mean output'); ax.legend(); ax.set_title('radial profiles')
plt.tight_layout(); plt.savefig(f'{D}/3_2_radial_profiles.png', dpi=120); plt.close()
for nm, o in (('he', he), ('homomorphic_best', hm), ('homomorphic_halo', outs[worst_halo])):
    C.imsave(f'{D}/{nm}.png', o)

# ---- 3.1 demonstration: filtering log|F{I}| instead of F{log I}
Fi = C.pad_spectrum(I)
Dg = C.dist_grid(Fi.shape)
gL, gH, D0 = best
H = (gH - gL) * (1 - np.exp(-Dg ** 2 / D0 ** 2)) + gL
Lm = np.log1p(np.abs(Fi))
wrong = np.real(np.fft.ifft2(np.fft.ifftshift(np.expm1(H * Lm) * np.exp(1j * np.angle(Fi)))))[:M, :N]
direct = C.apply_centred(Fi, H, I.shape)                           # same H applied to I itself (no log)
fig, ax = plt.subplots(1, 4, figsize=(22, 7.5))
for a, (im, t) in zip(ax, [(base8, 'input'), (hm, 'correct: H applied to F{log I}, then exp'),
                           (to8(direct), 'H applied to F{I} (no log)'), (to8(wrong), 'H applied to log|F{I}| (log-magnitude spectrum)')]):
    a.imshow(im, cmap='gray', vmin=0, vmax=255); a.set_title(t); a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/3_1_log_order_demo.png', dpi=75); plt.close()
rows = []
for nm, o in (('correct homomorphic', hm), ('no log (linear filter on I)', to8(direct)), ('filter on log-magnitude spectrum', to8(wrong))):
    m = metrics(o)
    rows.append([nm, m['CV_large_scale'], m['ls shadow A (outer wall, lower-left)'], m['sat bright (opening + inner rings)'], m['halo_rise']])
T.add('3.1 Why log first: same H, different domains', ['variant', 'CV (flatness)', 'local std shadow A', '% sat. bright ROI', 'halo rise'], rows)
C.save_json(f'{D}/results.json', {'best': best, 'worst_halo': worst_halo, 'halo_threshold': HALO_T, 'r_core': r_core})
T.save()
