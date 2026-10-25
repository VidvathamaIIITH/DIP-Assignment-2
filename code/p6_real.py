"""Problem 6.4 on the real motion-blurred photo data/my_motion_blur.jpg: the validated blind pipeline of
p6.py plus ablations (Welch tile size, local blur map, independent length estimates, PSF length / PSF
shape / K / padding) with no-reference diagnostics. No PSNR/SSIM: there is no sharp reference.
Reuses the p6.py functions through p6lib.py (no experiment of p6.py is re-run)."""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ExifTags

import common as C
import p6lib

P = p6lib.load()
D = P['D']
T = C.Tables(D)
T.path = os.path.join(D, 'tables_real.md')
t0 = time.perf_counter()
PATH = os.path.join(C.DATA, 'my_motion_blur.jpg')
LUMA = P['LUMA']
luma, show, motion_otf, wiener_from_spec, fft2c = P['luma'], P['show'], P['motion_otf'], P['wiener_from_spec'], P['fft2c']

g = C.imread_rgb(PATH) / 255.0
y = luma(g)
M, N = y.shape
im = Image.open(PATH)
ex = im.getexif()
tags = {ExifTags.TAGS.get(k, k): str(v) for k, v in ex.items()}
raw = open(PATH, 'rb').read()
prov = [['file', 'data/my_motion_blur.jpg'], ['size (W x H)', f'{N} x {M}'],
        ['EXIF tags present', ', '.join(f'{k}: {v}' for k, v in tags.items()) or 'none'],
        ['Photoshop/Adobe segments', 'yes' if (b'Photoshop' in raw or b'Adobe' in raw) else 'no'],
        ['camera make / model / exposure in EXIF', 'not present'],
        ['pixels with a channel >= 0.98 (clipped)', f'{100 * np.mean(np.any(g >= 0.98, axis=2)):.3f} %'],
        ['pixels with luma <= 0.02 (crushed blacks)', f'{100 * np.mean(y <= 0.02):.2f} %']]
T.add('6.4 real photo: provenance and basic statistics', ['item', 'value'], prov)

# ---------------------------------------------------------------------------------------------------
# A. the validated blind pipeline, unchanged (Welch tile = 256 because the image is only 427 px tall)
# ---------------------------------------------------------------------------------------------------
res, est, fr = P['case_study'](g, 'real', f'Real motion-blurred photo (data/my_motion_blur.jpg, {N}x{M})')
VAL_CONF = (4.3, 15.5)                                     # direction-confidence range of the 6 validation cases
rows = [[k, v] for k, v in res.items() if not isinstance(v, (list, tuple, dict))]
rows.append(['validation direction-confidence range (6 synthetic cases)', f'{VAL_CONF[0]} - {VAL_CONF[1]}'])
T.add('6.4 real photo: blind estimate with the validated pipeline (tile 256)', ['quantity', 'value'], rows)

# ---------------------------------------------------------------------------------------------------
# B. estimator ablation: Welch tile size
# ---------------------------------------------------------------------------------------------------
rows = []
for tile in (128, 256):
    e = P['estimate_motion'](y, tile=tile)
    rows.append([tile, e['ntiles'], e['theta'], e['L'], e['L_comb'], e['L_cep'], e['conf'], len(e['minima_m'])])
T.add('6.4 real photo: estimator ablation over the Welch tile size',
      ['tile', '# tiles', 'theta (deg)', 'L stripes LSQ', 'L comb', 'L cepstrum', 'direction confidence', '# stripes used'], rows)

# ---------------------------------------------------------------------------------------------------
# C. local blur map (128 x 128 tiles, stride 64): is the blur spatially invariant?
# ---------------------------------------------------------------------------------------------------
red = (g[..., 0] > 0.30) & (g[..., 0] > 1.7 * g[..., 1]) & (g[..., 0] > 1.7 * g[..., 2])      # the moving subject's robe
loc = []
B, S = 128, 64
for r0 in range(0, M - B + 1, S):
    for c0 in range(0, N - B + 1, S):
        e = P['estimate_motion'](y[r0:r0 + B, c0:c0 + B], tile=128, L_range=(3.0, 40.0))
        loc.append(dict(r0=r0, c0=c0, theta=e['theta'], L=e['L'], Lc=e['L_cep'], conf=e['conf'],
                        subj=float(red[r0:r0 + B, c0:c0 + B].mean())))
th = np.array([d['theta'] for d in loc])
cf = np.array([d['conf'] for d in loc])
sj = np.array([d['subj'] for d in loc])
Ll = np.array([d['L'] for d in loc])
bg, su = sj < 0.05, sj > 0.30


def circ_stats(a):                                          # axial (mod 180) mean and spread of directions
    z = np.exp(2j * np.deg2rad(a))
    m = np.angle(z.mean()) / 2
    return np.rad2deg(m), np.rad2deg(np.sqrt(-2 * np.log(np.abs(z.mean()) + 1e-12)) / 2)


rows = []
for nm, msk in (('background tiles (< 5 % robe)', bg), ('subject tiles (> 30 % robe)', su), ('all tiles', np.ones_like(bg))):
    m_, s_ = circ_stats(th[msk])
    hc = msk & (cf >= VAL_CONF[0])
    rows.append([nm, int(msk.sum()), m_, s_, float(np.median(Ll[msk])), float(np.median(cf[msk])),
                 int(hc.sum())])
T.add('6.4 real photo: local blind estimates on 128 x 128 tiles (stride 64)',
      ['tiles', '#', 'mean theta (deg, axial)', 'circular spread (deg)', 'median L (px)', 'median confidence',
       '# tiles with confidence in the validated range'], rows)
fig, ax = plt.subplots(1, 2, figsize=(16, 5.6))
show(ax[0], g, 'local direction estimates (128 px tiles): segment = estimated motion direction,\n'
               'colour = confidence (green >= 4.3, the validated range; red < 3), length ∝ L')
for d in loc:
    cy, cx = d['r0'] + B / 2, d['c0'] + B / 2
    ph = np.deg2rad(d['theta'])
    ln = 1.2 * d['L']
    col = 'lime' if d['conf'] >= VAL_CONF[0] else ('yellow' if d['conf'] >= 3 else 'red')
    ax[0].plot([cx - ln * np.cos(ph), cx + ln * np.cos(ph)], [cy + ln * np.sin(ph), cy - ln * np.sin(ph)], '-', color=col, lw=2)
ax[0].contour(red, levels=[0.5], colors='w', linewidths=0.6)
a = ax[1]
a.scatter(th[bg], cf[bg], c='C0', label='background tiles')
a.scatter(th[su], cf[su], c='C3', label='subject (robe) tiles')
a.scatter(th[~bg & ~su], cf[~bg & ~su], c='0.6', label='mixed')
a.axhspan(VAL_CONF[0], VAL_CONF[1], color='g', alpha=0.08, label='validated confidence range')
a.set_xlabel('estimated theta (deg)'); a.set_ylabel('direction confidence (peak/median)'); a.legend(fontsize=8)
a.set_title('local estimates: background is consistently ~horizontal; subject tiles scatter (different motion)')
fig.tight_layout(); fig.savefig(f'{D}/6_4_real_blurmap.png', dpi=100); plt.close(fig)

# ---------------------------------------------------------------------------------------------------
# D. independent length evidence: ramp widths across vertical edges (horizontal box blur of length L
#    turns a step into a linear ramp; its 10-90 % rise is 0.8 L) and the cepstrum
# ---------------------------------------------------------------------------------------------------
EDGES = [  # (rows, columns window containing ONE rising/falling transition, label)
    (slice(108, 128), slice(530, 566), 'E1 right white board, left edge (smear side)'),
    (slice(108, 128), slice(576, 600), 'E2 right white board, inner sharp edge'),
    (slice(88, 100), slice(96, 128), 'E3 left board, left edge (smear side)'),
    (slice(88, 100), slice(120, 140), 'E4 left board, right edge (sharp side)'),
    (slice(96, 112), slice(470, 500), 'E5 middle boards, edge (sharp side)'),
]


def rise_width(p):
    lo, hi = p.min(), p.max()
    if p[-1] < p[0]:
        p = p[::-1]
    t10, t90 = lo + 0.1 * (hi - lo), lo + 0.9 * (hi - lo)
    x = np.arange(len(p), dtype=float)
    x10 = np.interp(t10, np.maximum.accumulate(p), x)
    x90 = np.interp(t90, np.maximum.accumulate(p), x)
    return x90 - x10, hi - lo


rows, profs = [], []
for rs, cs, lab in EDGES:
    p = y[rs, cs].mean(0)
    w, c = rise_width(p)
    profs.append((rs, cs, lab, p, w))
    rows.append([lab, f'{rs.start}-{rs.stop - 1}', f'{cs.start}-{cs.stop - 1}', c, w, w / 0.8])
T.add('6.4 real photo: 10-90 % rise widths across vertical edges (box blur => width = 0.8 L)',
      ['edge', 'rows', 'columns', 'contrast', '10-90 % width (px)', 'implied box L = width/0.8 (px)'], rows)
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
show(ax[0], g, 'edge windows used for the ramp-width measurement')
for k, (rs, cs, lab, p, w) in enumerate(profs):
    ax[0].add_patch(Rectangle((cs.start, rs.start), cs.stop - cs.start, rs.stop - rs.start, fill=False, ec=f'C{k}', lw=1.5))
    ax[0].text(cs.start, rs.start - 3, lab.split()[0], color=f'C{k}', fontsize=8)
    ax[1].plot(np.arange(len(p)), (p - p.min()) / (p.max() - p.min()), f'C{k}', label=f'{lab}: 10-90 % = {w:.1f} px')
ax[1].set_xlabel('column offset in window (px)'); ax[1].set_ylabel('normalised luma'); ax[1].legend(fontsize=7)
ax[1].set_title('horizontal profiles (row-averaged): smear ramps of 15-25 px next to near-sharp steps')
fig.tight_layout(); fig.savefig(f'{D}/6_4_real_edges.png', dpi=100); plt.close(fig)

# ---------------------------------------------------------------------------------------------------
# E. deblurring ablations with no-reference diagnostics
# ---------------------------------------------------------------------------------------------------
theta = est['theta']
pad = 64
gp = np.pad(g, ((pad, pad), (pad, pad), (0, 0)), mode='symmetric')
Gp = fft2c(gp)
shp = gp.shape[:2]
ref = C.box_downsample(C.imread_rgb(os.path.join(C.ROOT, 'Q5,6', 'reference_image.jpg')) / 255.0, 4)


def grad_aniso(img, msk=None):
    yy = luma(img)
    gx = np.diff(yy, axis=1)[:-1, :] ** 2
    gy = np.diff(yy, axis=0)[:, :-1] ** 2
    if msk is not None:
        m = msk[:-1, :-1]
        gx, gy = gx[m], gy[m]
    return float(np.mean(gx) / np.mean(gy))


def hh_sigma(img):
    return float(np.mean([P['mad_sigma'](img[..., c]) for c in range(3)]))


bgmask = np.ones((M, N), bool)
bgmask[100:400, 220:460] = False                          # exclude the subject's bounding box
A_ref = grad_aniso(ref)
A_in = grad_aniso(g, bgmask)
s_in = hh_sigma(g)
L_edge = float(np.mean([rows[0][-1], rows[2][-1]]))                          # smear-side edges E1, E3
PSFS = [('box, blind estimate', 'box', est['L'], 0.0),
        ('box, L from edge ramps', 'box', L_edge, 0.0),
        ('box, L from cepstrum', 'box', est['L_cep'], 0.0),
        ('sharp + smear: 0.2 delta + 0.8 box(L_edge)', 'mix', L_edge, 0.2),
        ('sharp + smear: 0.4 delta + 0.6 box(L_edge)', 'mix', L_edge, 0.4),
        ('sharp + smear: 0.6 delta + 0.4 box(L_edge)', 'mix', L_edge, 0.6)]
K0 = res['K_rule']
Ks = [K0 / 10, K0, K0 * 10]


def otf(kind, L, a):
    H = motion_otf(L, theta, shp)
    return a + (1 - a) * H if kind == 'mix' else H


outs, rows = {}, []
for nm, kind, L, a in PSFS:
    H = otf(kind, L, a)
    for K in Ks:
        o = wiener_from_spec(Gp, H, K)[pad:-pad, pad:-pad]
        outs[(nm, K)] = o
        rb = np.real(np.fft.ifft2(fft2c(np.pad(o, ((pad, pad), (pad, pad), (0, 0)), mode='symmetric')) * H[..., None],
                                  axes=(0, 1)))[pad:-pad, pad:-pad]
        rows.append([nm, f'{L:.1f}', f'{K:.1e}', grad_aniso(o, bgmask), hh_sigma(o) / s_in,
                     100 * np.mean((o < -0.02) | (o > 1.02)), float(np.sqrt(np.mean((rb - g) ** 2)))])
T.add(f'6.4 real photo: deblurring ablation (theta = {theta:.2f} deg, symmetric pad {pad} px). No-reference diagnostics: '
      f'gradient anisotropy E|dI/dx|^2 / E|dI/dy|^2 on the background (input {A_in:.3f}; unblurred reference scene {A_ref:.3f}), '
      f'noise gain = Haar-HH sigma(out)/sigma(in), % pixels pushed outside [0,1] (ringing/overshoot), re-blur RMS |h*f - g|',
      ['PSF', 'L (px)', 'K', 'gradient anisotropy (background)', 'noise gain', '% out of range', 're-blur RMS'], rows)

CR = [(slice(70, 200), slice(440, 640), 'boards (background)'), (slice(150, 400), slice(250, 460), 'subject'),
      (slice(80, 180), slice(60, 260), 'left boards')]
fig, ax = plt.subplots(len(PSFS) + 1, 3, figsize=(15, 3.1 * (len(PSFS) + 1)))
for j, (rs, cs, lab) in enumerate(CR):
    show(ax[0, j], g[rs, cs], f'input: {lab}')
for i, (nm, kind, L, a) in enumerate(PSFS):
    for j, (rs, cs, lab) in enumerate(CR):
        show(ax[i + 1, j], outs[(nm, K0)][rs, cs], f'{nm}, L={L:.1f}, K={K0:.1e}')
fig.suptitle(f'6.4 real photo: Wiener deconvolution with different PSF hypotheses (theta = {theta:.1f} deg, K = K_rule)')
fig.tight_layout(); fig.savefig(f'{D}/6_4_real_psf_ablation.png', dpi=90); plt.close(fig)

# K ablation for the chosen hypothesis (sharp + smear) and padding ablation
CH = PSFS[4]
fig, ax = plt.subplots(2, 4, figsize=(18, 7.4))
show(ax[0, 0], g[CR[0][0], CR[0][1]], 'input')
for j, K in enumerate(Ks):
    show(ax[0, j + 1], outs[(CH[0], K)][CR[0][0], CR[0][1]], f'{CH[0]}\nK = {K:.1e}')
Hc = motion_otf(CH[2], theta, g.shape[:2])
Hc = CH[3] + (1 - CH[3]) * Hc
circ = wiener_from_spec(fft2c(g), Hc, K0)
show(ax[1, 0], circ[:150, :260], 'circular (no pad): top-left corner')
show(ax[1, 1], outs[(CH[0], K0)][:150, :260], f'symmetric pad {pad}: top-left corner')
d_ = luma(outs[(CH[0], K0)] - g)
im_ = ax[1, 2].imshow(d_, cmap='RdBu_r', vmin=-0.15, vmax=0.15); ax[1, 2].axis('off')
ax[1, 2].set_title('output - input (luma): added detail and ringing'); plt.colorbar(im_, ax=ax[1, 2], fraction=0.03)
show(ax[1, 3], outs[(CH[0], K0)][CR[1][0], CR[1][1]], 'subject: not restored (moves differently)')
fig.tight_layout(); fig.savefig(f'{D}/6_4_real_K_pad.png', dpi=90); plt.close(fig)
T.add('6.4 real photo: border handling for the sharp+smear PSF (K = K_rule)', ['variant', '% out of range in 40-px border band'],
      [[nm, 100 * np.mean(((o < -0.02) | (o > 1.02))[np.pad(np.zeros((M - 80, N - 80), bool), 40, constant_values=True)])]
       for nm, o in (('circular', circ), (f'symmetric pad {pad}', outs[(CH[0], K0)]))])
C.imsave(f'{D}/6_4_real_final.png', np.clip(outs[(CH[0], K0)], 0, 1), 0, 1)
C.save_json(f'{D}/results_real.json', {'blind': res, 'theta': theta, 'L_edge': L_edge, 'A_ref': A_ref, 'A_in': A_in,
                                       'local': loc, 'K_rule': K0, 'runtime_s': time.perf_counter() - t0})
T.save()
print('done', time.perf_counter() - t0)
