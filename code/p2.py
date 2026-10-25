"""Problem 2 - Frequency-domain filtering: ideal, Butterworth, Gaussian."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.special import sici          # sine integral Si(.) only (special function, not an image operation)

import common as C
from common import make_filter, matched_gaussian_D0, GAUSS_HALF

D = C.out_dir('P2')
T = C.Tables(D)
res = {}

chars = C.imread_gray(f'{C.DATA}/characters_test_pattern.tif')
text = C.imread_gray(f'{C.DATA}/text_gaps.tif')
thumb = C.imread_gray(f'{C.DATA}/thumb_print.tif')
cam = C.imread_gray(f'{C.DATA}/cameraman.tif')
A_, B_ = 50.0, 200.0
s = np.full((512, 512), A_)
s[128:384, 128:384] = B_
C.imsave(f'{D}/step_edge_image.png', s)

# ============================================================================================
# 2.1 filters
# ============================================================================================
P = 1024
D0 = 40
r = np.arange(0, 241)
prof = lambda H: H[P // 2, P // 2 + r]                 # radial profile along +v from the centre
fig, ax = plt.subplots(figsize=(9, 5))
for kind, n, d0, lab, c in [('ideal', None, D0, 'ILPF', 'C0'), ('butterworth', 2, D0, 'BLPF n=2', 'C1'),
                            ('gaussian', None, matched_gaussian_D0(D0), "GLPF (matched D0'=D0/1.1774)", 'C2')]:
    ax.plot(r, prof(make_filter(kind, P, d0, n)), c, lw=2, label=lab)
    ax.plot(r, prof(make_filter(kind, P, d0, n, highpass=True)), c, ls='--', lw=2, label=lab.replace('LPF', 'HPF'))
ax.plot(r, prof(make_filter('gaussian', P, D0)), 'C2', ls=':', label='GLPF with the SAME D0=40 (not matched)')
ax.axvline(D0, color='k', lw=.6); ax.axhline(.5, color='k', lw=.6)
ax.set_xlabel('D (distance from centre of the P x P grid)'); ax.set_ylabel('H'); ax.set_title(f'Radial profiles, D0 = {D0}, P = {P}')
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{D}/2_1_radial_profiles.png', dpi=130); plt.close()

# 2.1a cutoff semantics: evaluate at a grid point with D exactly D0
rows = []
for d0 in (10, 40, 80):
    pt = (P // 2, P // 2 + d0)
    rows.append([d0, make_filter('ideal', P, d0)[pt], 1.0, make_filter('butterworth', P, d0, 2)[pt], 0.5,
                 make_filter('butterworth', P, d0, 7)[pt], make_filter('gaussian', P, d0)[pt], np.exp(-0.5),
                 make_filter('gaussian', P, matched_gaussian_D0(d0))[pt], 0.5])
T.add('2.1a Low-pass transfer functions evaluated at D = D0 (numerical vs analytic)',
      ['D0', 'ILPF num', 'ILPF theory', 'BLPF n=2 num', 'BLPF theory', 'BLPF n=7 num', 'GLPF(D0) num', 'GLPF theory e^-1/2',
       "GLPF(D0'=D0/1.1774) num", 'matched theory'], rows,
      note="Matched pairing used everywhere below: Gaussian parameter D0' = D0 / sqrt(2 ln 2) = 0.8493 D0 "
           "(half amplitude at D = D0, same as Butterworth of any order); the ideal filter's discontinuity is also at D0.")

# 2.1b energy-based cutoff selection (padded characters spectrum)
Pc = 2 * chars.shape[0]
Fc = C.pad_spectrum(chars)
pw = np.abs(Fc) ** 2
Dg = C.dist_grid(Pc).ravel()
order = np.argsort(Dg)
cum = np.cumsum(pw.ravel()[order]) / pw.sum() * 100
Ds = Dg[order]
rows, radii = [], []
for a in (90, 95, 99, 99.5):
    i = np.searchsorted(cum, a)
    rad = Ds[i]
    radii.append(rad)
    rows.append([a, rad, cum[i]])
# also unpadded for reference
Fu = np.fft.fftshift(np.fft.fft2(chars)); pu = np.abs(Fu) ** 2
Du = C.dist_grid(chars.shape[0]).ravel(); ou = np.argsort(Du); cu = np.cumsum(pu.ravel()[ou]) / pu.sum() * 100
for row, a in zip(rows, (90, 95, 99, 99.5)):
    row.append(Du[ou][np.searchsorted(cu, a)])
T.add('2.1b Power-retention radii for characters_test_pattern (688x688, padded P = 1376)',
      ['alpha target (%)', 'smallest radius r (padded grid)', 'alpha(r) achieved (%)', 'radius on unpadded 688 grid (reference)'],
      rows, note=f'DC term alone carries {100 * pw[Pc // 2, Pc // 2] / pw.sum():.2f} % of the padded power.')
res['radii'] = radii
rr = np.linspace(0, 200, 401)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(Ds[::50], cum[::50]); ax.set_xlim(0, 300); ax.set_ylim(80, 100.2)
for a, rd in zip((90, 95, 99, 99.5), radii):
    ax.axvline(rd, ls=':', c='gray'); ax.text(rd, 80.5 + (a - 90) / 2, f'{a}% @ r={rd:.1f}', fontsize=8)
ax.set_xlabel('r'); ax.set_ylabel('alpha(r) (%)'); ax.set_title('Enclosed spectral power, characters test pattern')
plt.tight_layout(); plt.savefig(f'{D}/2_1b_alpha_curve.png', dpi=130); plt.close()

# 2.1c inverse design verification
n_s = np.log(256) / (2 * np.log(4))
D0_s = 10 * 16 ** (1 / (2 * n_s))
Pv = 256
Hb = make_filter('butterworth', Pv, 20, 2)
H3 = make_filter('butterworth', Pv, 20, 3)
H4 = make_filter('butterworth', Pv, 20, 4)
c0 = Pv // 2
rows = [['n from ratio  (40/10)^(2n) = 256', n_s], ['D0 from (10/D0)^(2n) = 1/16', D0_s],
        ['make_filter(n=2, D0=20) at D=10', Hb[c0, c0 + 10]], ['target 16/17', 16 / 17],
        ['make_filter(n=2, D0=20) at D=40', Hb[c0, c0 + 40]], ['target 1/17', 1 / 17],
        ['continuous min order: log(99)/log(4)', np.log(99) / np.log(4)],
        ['make_filter(n=3, D0=20) at D=2D0=40', H3[c0, c0 + 40]], ['make_filter(n=4, D0=20) at D=2D0=40', H4[c0, c0 + 40]],
        ['n=4 also at a diagonal grid point D=sqrt(24^2+32^2)=40', H4[c0 + 24, c0 + 32]]]
T.add('2.1c Inverse design: recovered n, D0 and minimal order for H(2D0) <= 0.01', ['quantity', 'value'], rows)

# ============================================================================================
# 2.2 ringing
# ============================================================================================
Ps = 1024
Fs_ = C.pad_spectrum(s)
row = 256
xe = 127.5                    # left edge position (between pixels 127 and 128)
Si_pi = sici(np.pi)[0]


def first_peak(g, start=128):
    """First local maximum of the profile at or after `start`; returns (integer index, sub-pixel index)."""
    for i in range(start, len(g) - 1):
        if g[i] >= g[i - 1] and g[i] > g[i + 1]:
            y0, y1, y2 = g[i - 1], g[i], g[i + 1]
            den = y0 - 2 * y1 + y2
            return i, i + (0.5 * (y0 - y2) / den if den != 0 else 0)
    return None, None


def discrete_1d(prof_row, H1):
    """Discrete 1-D prediction: zero-pad the row to Ps, apply the 1-D slice H(u,0), invert."""
    p = np.zeros(Ps); p[:len(prof_row)] = prof_row
    G = np.fft.fftshift(np.fft.fft(p)) * H1
    return np.real(np.fft.ifft(np.fft.ifftshift(G)))[:len(prof_row)]


def cont_pred(x, fc):
    """Continuous prediction including all four edges on the row (zero border, square edges)."""
    edges = [(-0.5, A_), (127.5, B_ - A_), (383.5, -(B_ - A_)), (511.5, -A_)]
    return sum(j * (0.5 + sici(2 * np.pi * fc * (x - e))[0] / np.pi) for e, j in edges)


xs = np.arange(512)
rows = []
outs = {}
for d0 in (10, 20, 40, 80):
    g = C.apply_centred(Fs_, make_filter('ideal', Ps, d0), s.shape)
    outs[d0] = g
    gr = g[row]
    os_m = 100 * (gr.max() - B_) / (B_ - A_)
    i, isub = first_peak(gr)
    H1 = (np.abs(np.arange(Ps) - Ps / 2) <= d0).astype(float)
    gd = discrete_1d(s[row], H1)
    os_d = 100 * (gd.max() - B_) / (B_ - A_)
    idd, idsub = first_peak(gd)
    gc = cont_pred(xs.astype(float), d0 / Ps)
    os_c4 = 100 * (gc.max() - B_) / (B_ - A_)
    rows.append([d0, 100 * (Si_pi / np.pi - 0.5), os_c4, os_d, os_m, Ps / (2 * d0), Ps / (2 * d0 + 1), idsub - xe, i - xe, isub - xe])
T.add('2.2a ILPF on the step edge, middle row y=256: predicted vs measured',
      ['D0', 'OS pred. single edge (%)', 'OS pred. continuous, all 4 edges (%)', 'OS pred. discrete 1-D (%)', 'OS measured 2-D (%)',
       'd1 pred. P/(2D0)', 'd1 pred. discrete P/(2D0+1)', 'd1 discrete 1-D model (sub-px)', 'd1 measured (integer px)', 'd1 measured (sub-px)'],
      rows, note='Distances are measured from the edge at x = 127.5 to the first local maximum inside the square.')
res['ilpf_table'] = rows

# Gaussian prediction vs measurement
rows = []
for d0 in (10, 20, 40, 80):
    for lab, dd in (('same D0', d0), ("matched D0'", matched_gaussian_D0(d0))):
        g = C.apply_centred(Fs_, make_filter('gaussian', Ps, dd), s.shape)[row]
        sig = Ps / (2 * np.pi * dd)
        rows.append([d0, lab, round(dd, 3), 0.0, 100 * (g.max() - B_) / (B_ - A_), sig,
                     'yes' if np.all(np.diff(g[60:256]) >= -1e-6) else 'no'])
T.add('2.2 Gaussian LPF on the step edge: predicted vs measured overshoot',
      ['D0', 'variant', 'Gaussian parameter', 'OS predicted (%)', 'OS measured (%)', 'sigma_s = P/(2 pi D0) (px)',
       'profile monotone on rising side (x = 60..256)?'], rows)

fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for a, d0 in zip(ax.ravel(), (10, 20, 40, 80)):
    gr = outs[d0][row]
    a.plot(xs, gr, label='measured (2-D ILPF)', lw=1.5)
    a.plot(xs, cont_pred(xs.astype(float), d0 / Ps), '--', label='continuous Si prediction', lw=1)
    H1 = (np.abs(np.arange(Ps) - Ps / 2) <= d0).astype(float)
    a.plot(xs, discrete_1d(s[row], H1), ':', label='discrete 1-D prediction', lw=1.5)
    a.plot(xs, C.apply_centred(Fs_, make_filter('gaussian', Ps, d0), s.shape)[row], label='GLPF same D0', lw=1)
    a.axhline(B_ * 1 + 0.0895 * 150, color='gray', ls=':', lw=.8); a.axvline(xe, color='k', lw=.5)
    a.axvline(xe + Ps / (2 * d0), color='m', lw=.8, ls='--')
    a.set_xlim(60, 270); a.set_title(f'D0 = {d0}: row 256 (magenta: predicted first peak P/(2D0))')
ax[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{D}/2_2a_profiles.png', dpi=120); plt.close()

# reconciliation: same row profile, square made progressively taller (isotropic ILPF in cycles/pixel)
def ilpf_iso(shape, d0, ref=1024):
    """Ideal LPF with the same cutoff d0/ref cycles/pixel along both axes on a non-square padded grid."""
    Pr, Pc_ = shape
    uu = (np.arange(Pr)[:, None] - Pr / 2) * ref / Pr
    vv = (np.arange(Pc_)[None, :] - Pc_ / 2) * ref / Pc_
    return (np.sqrt(uu ** 2 + vv ** 2) <= d0).astype(float)


rows = []
for d0 in (10, 20, 40, 80):
    H1 = (np.abs(np.arange(Ps) - Ps / 2) <= d0).astype(float)
    gd = discrete_1d(s[row], H1)
    rr_ = [d0, 100 * (gd.max() - B_) / (B_ - A_)]
    # (i) infinitely tall: every row identical, zero padding only along x (vertical period = constant image)
    inf_img = np.zeros((64, Ps)); inf_img[:, :512] = s[row]
    Gi = np.fft.fftshift(np.fft.fft2(inf_img)) * ilpf_iso((64, Ps), d0, ref=Ps)
    gi = np.real(np.fft.ifft2(np.fft.ifftshift(Gi)))[32, :512]
    rr_.append(100 * (gi.max() - B_) / (B_ - A_))
    for hsq in (256, 768, 1792, 3840):
        Hh = hsq + 256
        tall = np.full((Hh, 512), A_); tall[128:128 + hsq, 128:384] = B_
        Ftl = C.pad_spectrum(tall)
        gt_ = C.apply_centred(Ftl, ilpf_iso(Ftl.shape, d0), tall.shape)[Hh // 2]
        rr_.append(100 * (gt_.max() - B_) / (B_ - A_))
    rows.append(rr_)
T.add('2.2a Reconciliation: overshoot on the middle row as the square is made taller (isotropic ILPF, same cutoff D0/1024 cycles/px)',
      ['D0', 'OS discrete 1-D model (%)', 'OS 2-D, rows identical (infinite height)', 'OS 2-D, square 256 tall (original)',
       'square 768 tall', 'square 1792 tall', 'square 3840 tall'], rows,
      note='The infinite-height 2-D result reproduces the discrete 1-D model to round-off (validating the v = 0 argument); as the square grows taller '
           'the measurement converges to it. The 512x512 discrepancy is 2-D ringing from the top/bottom edges 128 px away (ripple period P/D0 = 102 px at D0 = 10).')

# corner analysis (D0 = 40)
g40 = outs[40]
rows = []
for yy in (256, 200, 160, 140, 132, 128, 127):
    gr = g40[yy]
    rows.append([yy, yy - 127.5, gr.max(), 100 * (gr.max() - B_) / (B_ - A_), int(np.argmax(gr))])
mx = np.unravel_index(np.argmax(g40), g40.shape)
T.add('2.2a ILPF D0=40: overshoot measured on rows approaching the top edge / corners',
      ['row y', 'distance to top edge (px)', 'max g on row', 'OS (%)', 'argmax x'], rows,
      note=f'Global 2-D maximum of g: {g40.max():.2f} at (row, col) = {tuple(int(i) for i in mx)} '
           f'(OS = {100 * (g40.max() - B_) / (B_ - A_):.2f} %); a 1-D Gibbs argument cannot predict this value.')
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].imshow(g40, cmap='gray'); ax[0].set_title('ILPF D0=40 output'); ax[0].axhline(256, c='C0'); ax[0].axhline(132, c='C1')
ax[0].axhline(128, c='C2')
ax[1].imshow(g40[100:200, 100:200], cmap='gray', vmin=40, vmax=215, extent=[100, 200, 200, 100]); ax[1].set_title('zoom on top-left corner')
for yy, c in ((256, 'C0'), (132, 'C1'), (128, 'C2')):
    ax[2].plot(xs, g40[yy], c, label=f'row {yy}')
ax[2].set_xlim(90, 260); ax[2].legend(); ax[2].set_title('row profiles: mid-row vs near the corner')
plt.tight_layout(); plt.savefig(f'{D}/2_2a_corner.png', dpi=120); plt.close()

# 2.2b Butterworth sweep
rows = []
kern = {}
u1 = np.arange(Ps) - Ps / 2
for n in (1, 2, 3, 5, 10, 20):
    g = C.apply_centred(Fs_, make_filter('butterworth', Ps, 40, n), s.shape)[row]
    H1 = 1 / (1 + (np.abs(u1) / 40) ** (2 * n))
    h = np.fft.fftshift(np.real(np.fft.ifft(np.fft.ifftshift(H1))))
    kern[n] = h
    rows.append([n, 100 * (g.max() - B_) / (B_ - A_), abs(h.min()) / h.max(), h.min(), h.sum()])
gI = outs[40][row]
H1 = (np.abs(u1) <= 40).astype(float)
hI = np.fft.fftshift(np.real(np.fft.ifft(np.fft.ifftshift(H1))))
rows.append(['ideal (n -> inf)', 100 * (gI.max() - B_) / (B_ - A_), abs(hI.min()) / hI.max(), hI.min(), hI.sum()])
rows.append(['continuous Gibbs limit', 100 * (Si_pi / np.pi - 0.5), 0.2172, '-', 1])
T.add('2.2b Butterworth order sweep at D0 = 40 (P = 1024): overshoot and 1-D kernel ratio',
      ['n', 'OS measured (%)', '|min h| / max h', 'min h', 'sum h'], rows,
      note='Continuous sinc: |min| / max = |sin(4.4934)/4.4934| = 0.2172 (first side-lobe).')
res['butter_table'] = rows
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
xk = np.arange(Ps) - Ps // 2
for n, h in kern.items():
    ax[0].plot(xk, h / h.max(), label=f'n={n}')
ax[0].plot(xk, hI / hI.max(), 'k:', label='ideal')
ax[0].set_xlim(-60, 60); ax[0].axhline(0, c='k', lw=.5); ax[0].legend(fontsize=8); ax[0].set_title('h(x) = IDFT{H(u,0)}, D0=40 (normalised to max)')
for n in (1, 2, 5, 20):
    ax[1].plot(xs, C.apply_centred(Fs_, make_filter('butterworth', Ps, 40, n), s.shape)[row], label=f'BLPF n={n}')
ax[1].plot(xs, gI, 'k:', label='ILPF'); ax[1].set_xlim(90, 200); ax[1].legend(fontsize=8); ax[1].set_title('row-256 profiles at D0=40')
plt.tight_layout(); plt.savefig(f'{D}/2_2b_butterworth.png', dpi=120); plt.close()

# 2.2c visual comparison grid on the characters pattern at the 2.1b radii
Fch = Fc
fams = [('ILPF', lambda d: make_filter('ideal', Pc, d)), ('BLPF n=2', lambda d: make_filter('butterworth', Pc, d, 2)),
        ("GLPF (D0'=D0/1.1774)", lambda d: make_filter('gaussian', Pc, matched_gaussian_D0(d)))]
fig, ax = plt.subplots(3, 4, figsize=(20, 15.5))
grid = {}
for i, (nm, mk) in enumerate(fams):
    for j, rad in enumerate(radii):
        g = C.apply_centred(Fch, mk(rad), chars.shape)
        grid[(i, j)] = g
        ax[i, j].imshow(g, cmap='gray', vmin=0, vmax=255)
        ax[i, j].set_title(f'{nm}, D0 = {rad:.1f} ({(90, 95, 99, 99.5)[j]}% power)', fontsize=11)
        ax[i, j].axis('off')
        if i == 0:
            ax[i, j].add_patch(Rectangle((40, 380), 210, 170, fill=False, ec='r', lw=1.5))
            ax[i, j].add_patch(Rectangle((430, 60), 210, 110, fill=False, ec='c', lw=1.5))
            ax[i, j].annotate('', xy=(150, 560), xytext=(150, 650), arrowprops=dict(color='r', arrowstyle='->', lw=2))
            ax[i, j].annotate('', xy=(530, 175), xytext=(530, 260), arrowprops=dict(color='c', arrowstyle='->', lw=2))
plt.tight_layout(); plt.savefig(f'{D}/2_2c_grid.png', dpi=80); plt.close()
j = 1
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
for i, (nm, _) in enumerate(fams):
    ax[0, i].imshow(grid[(i, j)][380:550, 40:250], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    ax[0, i].set_title(f'{nm}, D0={radii[j]:.1f}: bars (red box)')
    ax[1, i].imshow(grid[(i, j)][60:170, 430:640], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    ax[1, i].set_title(f'{nm}: large squares (cyan box)')
    for a in ax[:, i]:
        a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_2c_zoom.png', dpi=100); plt.close()
# quantify ringing in a flat background strip between bars: std in a background patch next to the bars
rows = []
for j, rad in enumerate(radii):
    rr_ = [rad]
    for i in range(3):
        g = grid[(i, j)]
        rr_.append(g[560:600, 40:250].std())               # flat background just below the bars
    for i in range(3):
        g = grid[(i, j)]
        gx = np.abs(np.diff(g[465, 40:250]))
        rr_.append(gx.max())                                  # sharpness: max gradient across a bar edge
    rows.append(rr_)
T.add('2.2c Ringing vs sharpness on the characters pattern (background std below the bars = ringing; max |dI/dx| across bars = sharpness)',
      ['D0', 'ringing ILPF', 'ringing BLPF2', 'ringing GLPF', 'sharpness ILPF', 'sharpness BLPF2', 'sharpness GLPF'], rows)

# 2.2d Gaussian equivalence
from scipy import ndimage
rows = []
for d0 in (10, 40, 160):
    sig = Ps / (2 * np.pi * d0)
    gf = C.freq_filter(cam, make_filter('gaussian', Ps, d0))
    gs4 = ndimage.gaussian_filter(cam, sig, mode='constant', cval=0.0, truncate=4.0)
    gs8 = ndimage.gaussian_filter(cam, sig, mode='constant', cval=0.0, truncate=10.0)
    # an "exact-alias" spatial kernel: sampled spatial Gaussian whose DTFT is periodised = DFT-domain Gaussian
    Hn = np.fft.ifftshift(make_filter('gaussian', Ps, d0))
    tail = make_filter('gaussian', Ps, d0)[Ps // 2, 0]
    rows.append([d0, sig, np.abs(gf - gs4).max(), np.abs(gf - gs8).max(), np.abs(gf - gs8)[20:-20, 20:-20].max(), tail])
T.add('2.2d Frequency-domain GLPF (P=1024, cameraman) vs scipy.ndimage.gaussian_filter(sigma = P/(2 pi D0), mode=constant)',
      ['D0', 'sigma_s (px)', 'max|g_freq - g_spatial| truncate=4', 'max diff truncate=10', 'max diff, 20-px border excluded', 'H at Nyquist (u = P/2)'], rows)

# ============================================================================================
# 2.3a noise-blur trade-off
# ============================================================================================
SEED = 2026
noisy = cam + np.random.default_rng(SEED).normal(0, 20, cam.shape)
Fn = C.pad_spectrum(noisy)
d0s = np.arange(5, 401)          # mandated range 5..150, extended to 400 to locate the true peak
curves = {}
for nm, mk in [('ILPF', lambda d: make_filter('ideal', 1024, d)), ('BLPF n=2', lambda d: make_filter('butterworth', 1024, d, 2)),
               ("GLPF (D0'=D0/1.1774)", lambda d: make_filter('gaussian', 1024, matched_gaussian_D0(d)))]:
    curves[nm] = np.array([C.psnr(cam, np.clip(C.apply_centred(Fn, mk(d), cam.shape), 0, 255)) for d in d0s])
p_noisy = C.psnr(cam, np.clip(noisy, 0, 255))
rows = []
inr = d0s <= 150
for nm, cv in curves.items():
    k = int(np.argmax(cv))
    k1 = int(np.argmax(np.where(inr, cv, -np.inf)))
    rows.append([nm, int(d0s[k]), cv[k], int(d0s[k1]), cv[k1], Ps / (2 * np.pi * matched_gaussian_D0(d0s[k])) if 'GLPF' in nm else '-'])
T.add(f'2.3a Optimal D0 (half-amplitude radius, P = 1024) for cameraman + N(0, 20^2) noise, seed {SEED}; noisy PSNR = {p_noisy:.2f} dB',
      ['family', 'optimal D0 (sweep 5..400)', 'peak PSNR (dB)', 'best D0 within mandated 5..150', 'PSNR at that D0 (dB)',
       'equiv. spatial sigma_s (px)'], rows)
res['psnr_opt'] = rows
fig, ax = plt.subplots(figsize=(8, 5))
for nm, cv in curves.items():
    ax.plot(d0s, cv, label=nm); k = int(np.argmax(cv)); ax.plot(d0s[k], cv[k], 'o')
ax.axhline(p_noisy, ls=':', c='gray', label='noisy input'); ax.axvspan(150, 400, color='k', alpha=.06, label='extension beyond mandated 150')
ax.set_xlabel('D0 (half-amplitude radius on the 1024 x 1024 padded grid)'); ax.set_ylabel('PSNR (dB)'); ax.legend()
ax.set_title('PSNR vs cutoff, cameraman, sigma = 20')
plt.tight_layout(); plt.savefig(f'{D}/2_3a_psnr_sweep.png', dpi=130); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
ax[0].imshow(np.clip(noisy, 0, 255), cmap='gray'); ax[0].set_title(f'noisy, PSNR {p_noisy:.2f}')
for a, (nm, mk), rw in zip(ax[1:], [('ILPF', lambda d: make_filter('ideal', 1024, d)), ('BLPF n=2', lambda d: make_filter('butterworth', 1024, d, 2)),
                                    ('GLPF', lambda d: make_filter('gaussian', 1024, matched_gaussian_D0(d)))], rows):
    a.imshow(np.clip(C.apply_centred(Fn, mk(rw[1]), cam.shape), 0, 255), cmap='gray'); a.set_title(f'{nm} D0={rw[1]}: {rw[2]:.2f} dB')
for a in ax:
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_3a_best_outputs.png', dpi=100); plt.close()

# ============================================================================================
# 2.3b character repair
# ============================================================================================
Ft = C.pad_spectrum(text)
Pt = (2 * text.shape[0], 2 * text.shape[1])


def otsu(g):
    """Otsu threshold (from scratch) on the 0..255 histogram."""
    a_ = np.clip(np.round(g), 0, 255).astype(int)
    h = np.bincount(a_.ravel(), minlength=256) / a_.size
    w = np.cumsum(h); m = np.cumsum(h * np.arange(256))
    return int(np.argmax((m[-1] * w - m) ** 2 / (w * (1 - w) + 1e-12)))


ink0 = text < 128
pk_ = np.pad(ink0, 1)
dil = np.zeros_like(ink0)
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        dil |= pk_[1 + dy:1 + dy + ink0.shape[0], 1 + dx:1 + dx + ink0.shape[1]]
ref_lab, n_ref = C.label_components(dil)            # reference "glyphs": fragments closer than 2 px are one glyph
ref_ink = np.where(ink0, ref_lab, 0)


def breaks_merges(binary):
    lab, n_ = C.label_components(binary)
    pr = np.unique(np.stack([ref_ink[ink0], lab[ink0]]), axis=1)
    pr = pr[:, pr[1] > 0]
    return n_, int(np.sum(np.bincount(pr[0]) > 1)), int(np.sum(np.bincount(pr[1]) > 1))


n0, b0, m0 = breaks_merges(ink0)
rows = [['original (threshold 128)', '-', '-', '-', n0, b0, m0]]
outs_t = {}
for dg in (40, 60, 70, 80, 90, 100, 120, 160, 240):
    g = C.apply_centred(Ft, make_filter('gaussian', Pt, dg), text.shape)
    outs_t[dg] = g
    th = otsu(g)
    rows.append(['GLPF', dg, round(dg * GAUSS_HALF, 1), th] + list(breaks_merges(g < th)))
T.add('2.3b text_gaps: glyph integrity after GLPF + Otsu threshold',
      ['filter', 'Gaussian D0', 'half-amplitude radius', 'Otsu threshold', '# dark components', '# broken glyphs', '# merged glyphs'], rows,
      note=f'Reference glyphs = 8-connected components of the original ink dilated by one pixel ({n_ref} glyphs; the gaps in this image are '
           '1-2 px). A glyph is "broken" if its ink falls into >1 output components, two glyphs are "merged" if one output component '
           'covers ink of >1 reference glyph. The floor of ~11 "broken" glyphs is an artefact of the reference (i/j dots and quote '
           'marks fused to neighbouring strokes by the dilation, but legitimately separate).')
D0_text = 90
g_text = outs_t[D0_text]
g_text_I = C.apply_centred(Ft, make_filter('ideal', Pt, D0_text * GAUSS_HALF), text.shape)
fig, ax = plt.subplots(2, 3, figsize=(19, 11))
ax[0, 0].imshow(text, cmap='gray'); ax[0, 0].set_title('original text_gaps')
ax[0, 1].imshow(g_text, cmap='gray'); ax[0, 1].set_title(f'GLPF D0 = {D0_text} (half-amp. {D0_text * GAUSS_HALF:.1f})')
ax[0, 2].imshow(g_text_I, cmap='gray'); ax[0, 2].set_title(f'ILPF at the same half-amplitude radius {D0_text * GAUSS_HALF:.1f}')
cr = (slice(70, 150), slice(20, 260))
ax[1, 0].imshow(text[cr], cmap='gray', interpolation='nearest'); ax[1, 0].set_title('zoom original (broken strokes)')
ax[1, 1].imshow(g_text[cr], cmap='gray', interpolation='nearest'); ax[1, 1].set_title(f'zoom GLPF D0={D0_text} (gaps joined)')
ax[1, 2].imshow(g_text_I[cr], cmap='gray', interpolation='nearest'); ax[1, 2].set_title('zoom ILPF (ringing ghosts around strokes)')
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_3b_text_repair.png', dpi=90); plt.close()
fig, ax = plt.subplots(1, 5, figsize=(22, 4.5))
for a, dg in zip(ax, (40, 70, 90, 160, 240)):
    a.imshow(outs_t[dg][60:200, 20:300], cmap='gray'); a.set_title(f'GLPF D0={dg}'); a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_3b_text_sweep.png', dpi=90); plt.close()
nI, bI, mI = breaks_merges(g_text_I < otsu(g_text_I))
res['text'] = {'D0': D0_text, 'n_ideal': nI}
T.text(f'2.3b ILPF at the same half-amplitude radius ({D0_text * GAUSS_HALF:.1f}): # components = {nI}, broken = {bI}, merged = {mI}; '
       f'background std (rows 400-440 blank strip) GLPF = {g_text[405:440, 20:480].std():.3f}, ILPF = {g_text_I[405:440, 20:480].std():.3f}')

# ============================================================================================
# 2.3c high-pass, DC term, HFE, thresholding
# ============================================================================================
Pth = (2 * thumb.shape[0], 2 * thumb.shape[1])
Fth = C.pad_spectrum(thumb)
R = 50
hps = {'IHPF': make_filter('ideal', Pth, R, highpass=True), 'BHPF n=4': make_filter('butterworth', Pth, R, 4, highpass=True),
       'GHPF': make_filter('gaussian', Pth, matched_gaussian_D0(R), highpass=True)}
rows, hp_out = [], {}
for nm, H in hps.items():
    gfull = np.real(np.fft.ifft2(np.fft.ifftshift(Fth * H)))
    g = gfull[:thumb.shape[0], :thumb.shape[1]]
    hp_out[nm] = g
    rows.append([nm, H[Pth[0] // 2, Pth[1] // 2], gfull.mean(), g.mean(), g.min(), g.max()])
T.add(f'2.3c High-pass outputs on thumb_print (half-amplitude radius {R}, P x Q = {Pth}); input mean = {thumb.mean():.3f}',
      ['filter', 'H_HP(P/2,Q/2)', 'mean of full padded output', 'mean of cropped output', 'min', 'max'], rows)
k1, k2 = 1.0, 1.5
Hh = k1 + k2 * hps['GHPF']
g_hfe = C.apply_centred(Fth, Hh, thumb.shape)
rows = [['original', thumb.mean(), thumb.std()], ['GHPF', hp_out['GHPF'].mean(), hp_out['GHPF'].std()]]
for kk1, kk2 in ((0.5, 0.75), (0.5, 1.5), (1.0, 1.0), (1.0, 1.5), (1.0, 2.0)):
    g_ = C.apply_centred(Fth, kk1 + kk2 * hps['GHPF'], thumb.shape)
    rows.append([f'HFE k1={kk1}, k2={kk2}', g_.mean(), g_.std()])
T.add('2.3c High-frequency emphasis H = k1 + k2 H_GHPF: tonal (mean) content', ['output', 'mean', 'std'], rows)
bins = {}
rows = []
for nm, g in hp_out.items():
    b = g > 0
    bins[nm] = b
    lab, n_ = C.label_components(b)
    sizes = np.bincount(lab.ravel())[1:]
    nb = np.pad(b, 1, mode='edge')
    same = sum((nb[1 + dy:1 + dy + b.shape[0], 1 + dx:1 + dx + b.shape[1]] == b)
               for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    rows.append([nm, n_, int(np.sum(sizes < 20)), 100 * np.mean(same <= 2), b.mean() * 100])
T.add('2.3c Binary ridge maps (threshold at 0): cleanliness', ['filter', '# white components', '# tiny components (< 20 px)',
                                                                '% pixels disagreeing with >= 6 of 8 neighbours (speckle)', '% white'], rows)
fig, ax = plt.subplots(2, 4, figsize=(22, 11))
ax[0, 0].imshow(thumb, cmap='gray'); ax[0, 0].set_title('thumb_print')
for a, (nm, g) in zip(ax[0, 1:], hp_out.items()):
    a.imshow(g, cmap='gray', vmin=-80, vmax=80); a.set_title(f'{nm} (D_half={R}), mean {g.mean():.2f}')
ax[1, 0].imshow(np.clip(g_hfe, 0, 255), cmap='gray'); ax[1, 0].set_title(f'HFE k1={k1}, k2={k2} (GHPF), mean {g_hfe.mean():.1f}')
for a, (nm, b) in zip(ax[1, 1:], bins.items()):
    a.imshow(b[300:600, 300:650], cmap='gray', interpolation='nearest'); a.set_title(f'threshold {nm} > 0 (zoom)')
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_3c_highpass.png', dpi=80); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(thumb[300:600, 300:650], cmap='gray'); ax[0].set_title('original (zoom)')
ax[1].imshow(hp_out['GHPF'][300:600, 300:650], cmap='gray'); ax[1].set_title('GHPF only (tone lost, mean ~ 0)')
ax[2].imshow(np.clip(g_hfe, 0, 255)[300:600, 300:650], cmap='gray'); ax[2].set_title(f'HFE k1={k1}, k2={k2}')
for a in ax:
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/2_3c_hfe_zoom.png', dpi=90); plt.close()
C.imsave(f'{D}/2_3c_bhpf_binary.png', bins['BHPF n=4'] * 255.0)
C.save_json(f'{D}/results.json', res)
T.save()
