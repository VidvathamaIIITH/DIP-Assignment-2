"""Problem 1 - DFT and the machinery of frequency."""
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

D = C.out_dir('P1')
T = C.Tables(D)
f = C.imread_gray(f'{C.DATA}/test_image_512.png')          # 512 x 512 cameraman (Figure 1)
N = f.shape[0]
res = {'system': C.system_info()}
T.text(f"System: {res['system']}")


def logspec(F):
    return np.log1p(np.abs(np.fft.fftshift(F)))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ============================================================================================
# 1.1 custom DFT vs numpy.fft.fft2
# ============================================================================================
# synthetic sinusoid image (ground truth). x = row index, y = column index (Gonzalez convention)
GT = [  # (u, v, A, phi)
    (8, 3, 50.0, np.pi / 4),
    (20, -45, 30.0, -1.2),
    (60, 100, 20.0, 2.0),
    (0, 150, 10.0, -2.5),
]
DC = 128.0
x = np.arange(N)[:, None]
y = np.arange(N)[None, :]
synth = DC + sum(A * np.cos(2 * np.pi * (u * x + v * y) / N + p) for u, v, A, p in GT)
C.imsave(f'{D}/synthetic_sinusoids.png', synth, synth.min(), synth.max())

rng = np.random.default_rng(1)
cases = [('cameraman 512x512', f), ('synthetic sinusoids 512x512', synth),
         ('random 256x384 (non-square)', rng.random((256, 384)) * 255),
         ('random 1024x1024', rng.random((1024, 1024)) * 255)]
rows = []
for name, img in cases:
    t0 = time.perf_counter(); Fc = C.dft2(img); tc = time.perf_counter() - t0
    t0 = time.perf_counter(); Fn = np.fft.fft2(img); tn = time.perf_counter() - t0
    err = np.abs(Fc - Fn)
    inv = np.abs(C.idft2(Fc) - img).max()
    rows.append([name, err.max(), err.max() / np.abs(Fn).max(), err.mean(), inv, tc * 1e3, tn * 1e3])
T.add('1.1 Custom DFT (W_M f W_N^T) vs numpy.fft.fft2',
      ['image', 'max abs err', 'max err / max|F|', 'mean abs err', 'round-trip max|idft(dft f)-f|',
       'custom time (ms)', 'numpy time (ms)'], rows)
res['dft_validation'] = rows

F = C.dft2(f)
Fs = C.dft2(synth)

# ---- 1.1a conjugate symmetry numerically
neg = lambda A: np.roll(np.flip(A, (0, 1)), 1, axis=(0, 1))        # A(-u,-v) with indices mod N
cs = np.abs(F - np.conj(neg(F))).max()
selfconj = [(0, 0), (0, N // 2), (N // 2, 0), (N // 2, N // 2)]
T.add('1.1a Conjugate symmetry F(u,v) = F*(-u,-v) on the cameraman (custom DFT)',
      ['quantity', 'value'],
      [['max |F(u,v) - F*(-u,-v)|', cs], ['max |F| (scale)', np.abs(F).max()],
       ['relative', cs / np.abs(F).max()]] +
      [[f'Im F{p} (self-conjugate point, must be real)', F[p].imag] for p in selfconj] +
      [['independent real numbers in the spectrum', 'N^2 = %d (N^2/2+2 complex non-redundant samples)' % (N * N)]])
res['conj_sym_err'] = cs

# ---- 1.1b shift theorem
shifts = [(10, 0), (0, 25), (37, -81), (256, 256), (100, 200), (-5, 3)]
u = np.arange(N)[:, None]
v = np.arange(N)[None, :]
rows = []
for x0, y0 in shifts:
    fs = np.roll(f, (x0, y0), axis=(0, 1))                       # f(x - x0, y - y0), circular
    Fsh = C.dft2(fs)
    pred = F * np.exp(-2j * np.pi * (u * x0 + v * y0) / N)
    e = np.abs(Fsh - pred)
    mag = np.abs(np.abs(Fsh) - np.abs(F)).max()
    rows.append([f'({x0},{y0})', e.max(), e.max() / np.abs(F).max(), mag])
T.add('1.1b Shift theorem: DFT{f(x-x0,y-y0)} vs F(u,v) exp(-j2pi(u x0 + v y0)/N)',
      ['shift (x0,y0)', 'max |measured - predicted|', 'relative to max|F|', 'max ||F_s| - |F|| (magnitude invariance)'],
      rows)
res['shift_table'] = rows

x0, y0 = 37, -81
Fsh = C.dft2(np.roll(f, (x0, y0), axis=(0, 1)))
rows = []
for uu, vv in [(1, 0), (0, 1), (3, 7), (10, -20), (100, 50), (255, 255), (-60, 31)]:
    a, b = uu % N, vv % N
    meas = wrap(np.angle(Fsh[a, b]) - np.angle(F[a, b]))
    th = wrap(-2 * np.pi * (uu * x0 + vv * y0) / N)
    rows.append([f'({uu},{vv})', abs(F[a, b]), abs(Fsh[a, b]), meas, th, abs(wrap(meas - th))])
T.add(f'1.1b Shift theorem, per-frequency phase check for (x0,y0) = ({x0},{y0})',
      ['(u,v)', '|F|', '|F_shift|', 'measured phase change (rad)', 'theory -2pi(u x0+v y0)/N (rad)', '|diff|'], rows)
res['shift_phase_table'] = rows

# convolution theorem
gk = np.exp(-((np.arange(5) - 2)[:, None] ** 2 + (np.arange(5) - 2)[None, :] ** 2) / 2.0)
kernels = {
    '5x5 Gaussian (sigma=1)': gk / gk.sum(),
    '3x3 Sobel-x': np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    '5x5 Laplacian': np.array([[0, 0, -1, 0, 0], [0, -1, -2, -1, 0], [-1, -2, 16, -2, -1],
                               [0, -1, -2, -1, 0], [0, 0, -1, 0, 0]], float),
    '7x7 random': np.random.default_rng(7).normal(size=(7, 7)),
}
rows, rows2 = [], []
for name, h in kernels.items():
    hp = np.zeros((N, N)); hp[:h.shape[0], :h.shape[1]] = h
    g_sp = C.conv2_circular_direct(f, h)                           # spatial circular convolution
    g_fr = np.real(C.idft2(F * C.dft2(hp)))                       # IDFT{F H}
    G_sp = C.dft2(g_sp)
    e = np.abs(g_sp - g_fr)
    eF = np.abs(G_sp - F * C.dft2(hp))
    rows.append([name, np.abs(g_sp).max(), e.max(), e.max() / np.abs(g_sp).max(), eF.max() / np.abs(G_sp).max()])
    if name == '7x7 random':
        Hh = C.dft2(hp)
        for uu, vv in [(0, 0), (1, 2), (17, 40), (128, 300), (511, 3)]:
            rows2.append([f'({uu},{vv})', G_sp[uu, vv], F[uu, vv] * Hh[uu, vv], abs(G_sp[uu, vv] - F[uu, vv] * Hh[uu, vv])])
T.add('1.1b Circular convolution theorem: spatial f (*) h vs IDFT{F H} (custom DFT)',
      ['kernel', 'max |g|', 'max |g_spatial - g_freq|', 'relative', 'max |DFT{f*h} - F H| / max|DFT{f*h}|'], rows)
T.add('1.1b Convolution theorem per frequency (7x7 random kernel)',
      ['(u,v)', 'measured DFT{f (*) h}(u,v)', 'predicted F(u,v) H(u,v)', '|diff|'],
      [[r[0], f'{r[1].real:.4f}{r[1].imag:+.4f}j', f'{r[2].real:.4f}{r[2].imag:+.4f}j', r[3]] for r in rows2])
res['conv_table'] = rows

# ---- 1.1c sinusoid parameter recovery from spectral peaks
mag = np.abs(Fs)
mag0 = mag.copy(); mag0[0, 0] = 0
thr = 1e-3 * mag0.max()
p = np.pad(mag0, 1, mode='wrap')
locmax = np.ones_like(mag0, bool)
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        if dy or dx:
            locmax &= mag0 >= p[1 + dy:1 + dy + N, 1 + dx:1 + dx + N]
pk = np.argwhere(locmax & (mag0 > thr))
signed = lambda k: k - N if k > N // 2 else k
found = []
for a, b in pk:
    uu, vv = signed(a), signed(b)
    if uu > 0 or (uu == 0 and vv > 0):                         # keep one of each conjugate pair
        found.append((uu, vv, 2 * mag[a, b] / N ** 2, np.angle(Fs[a, b])))
found.sort(key=lambda t: -t[2])
rows = []
for uu, vv, A, ph in found:
    gt = [g for g in GT if (g[0], g[1]) == (uu, vv) or (-g[0], -g[1]) == (uu, vv)]
    if gt:
        g = gt[0]
        gph = g[3] if (g[0], g[1]) == (uu, vv) else -g[3]
        rows.append([f'({uu},{vv})', f'({g[0]},{g[1]})', A, g[2], ph, gph, abs(A - g[2]), abs(wrap(ph - gph))])
    else:
        rows.append([f'({uu},{vv})', 'none', A, '-', ph, '-', '-', '-'])
T.add('1.1c Recovered sinusoid parameters from spectral peaks (A = 2|F|/N^2, phi = angle F); DC recovered = %.6f (true %.1f)'
      % (Fs[0, 0].real / N ** 2, DC),
      ['peak (u,v)', 'true (u,v)', 'A recovered', 'A true', 'phi recovered', 'phi true', '|dA|', '|dphi|'], rows,
      note=f'Peak detector: 8-neighbour local maxima of |F| (DC excluded) above 1e-3 * max; {len(pk)} peaks found '
           f'(= 2 x {len(found)} conjugate pairs).')
res['recovery'] = rows

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].imshow(synth, cmap='gray'); ax[0].set_title('Synthetic image (4 sinusoids + DC)')
ext = [-N / 2, N / 2 - 1, N / 2 - 1, -N / 2]
ax[1].imshow(logspec(Fs), cmap='magma', extent=[ext[2] * 0 - N / 2, N / 2 - 1, N / 2 - 1, -N / 2])
for uu, vv, A, ph in found:
    for s in (1, -1):
        ax[1].plot(s * vv, s * uu, 'o', mfc='none', mec='cyan', ms=10)
        ax[1].annotate(f'({s*uu},{s*vv})', (s * vv, s * uu), color='w', fontsize=7, xytext=(5, 5), textcoords='offset points')
ax[1].set_xlabel('v (cycles/image)'); ax[1].set_ylabel('u (cycles/image)')
ax[1].set_title('log(1+|F|), centred; detected peaks circled')
plt.tight_layout(); plt.savefig(f'{D}/1_1c_sinusoid_spectrum.png', dpi=130); plt.close()

# resolution limit demonstration (1-D slices; separation in cycles/image)
n1 = np.arange(N)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
rows = []
for i, sep in enumerate([0.5, 1.0, 1.5, 2.0]):
    f1 = 40.0
    sig = np.cos(2 * np.pi * f1 * n1 / N) + np.cos(2 * np.pi * (f1 + sep) * n1 / N)
    S = np.abs(np.fft.fft(sig)) / (N / 2)
    Z = 16
    Sz = np.abs(np.fft.fft(sig, Z * N)) / (N / 2)            # zero padded = dense DTFT samples
    fz = np.arange(Z * N) / Z
    sel = (fz > 34) & (fz < 48)
    ax[i].plot(fz[sel], Sz[sel], label='DTFT (16x zero-pad)')
    k = np.arange(N); s2 = (k > 34) & (k < 48)
    ax[i].stem(k[s2], S[s2], linefmt='C1-', markerfmt='C1o', basefmt=' ', label='N-point DFT')
    ax[i].axvline(f1, color='g', ls=':'); ax[i].axvline(f1 + sep, color='g', ls=':')
    ax[i].set_title(f'two cosines {sep} cycle/image apart'); ax[i].set_xlabel('frequency (cycles/image)')
    seg = Sz[sel]
    pks = np.sum((seg[1:-1] > seg[:-2]) & (seg[1:-1] > seg[2:]) & (seg[1:-1] > 0.5 * seg.max()))
    rows.append([sep, int(pks), 'resolved' if pks >= 2 else 'NOT resolved'])
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{D}/1_1c_resolution_limit.png', dpi=130); plt.close()
T.add('1.1c Resolution check (N = 512): number of distinct maxima in the densely sampled DTFT',
      ['separation (cycles/image)', '# maxima', 'verdict'], rows,
      note='Delta f = 1 cycle/image = 1/N cycles/pixel; zero-padding interpolates the spectrum but cannot separate tones closer than ~1 cycle/image.')

# off-grid tone: leakage
sig = 60 * np.cos(2 * np.pi * 20.5 * x / N + 0.3) + 0 * y
Fo = np.fft.fft2(sig)
T.add('1.1c Off-grid tone u = 20.5 cycles/image (A = 60): leakage',
      ['bin u', '2|F(u,0)|/N^2'], [[k, 2 * abs(Fo[k, 0]) / N ** 2] for k in range(18, 24)],
      note='An off-grid tone is not represented by a single bin: its energy leaks (Dirichlet kernel), peak amplitude drops to ~2/pi of A (scalloping loss).')

# ============================================================================================
# 1.2 phase vs magnitude
# ============================================================================================
phF = np.angle(F)
rng = np.random.default_rng(2026)
w = rng.uniform(0, 1, (N, N))
W = C.dft2(w)
g_flat_c = C.idft2(np.exp(1j * phF))
g_noise_c = C.idft2(np.abs(W) * np.exp(1j * phF))
g_zero_c = C.idft2(np.abs(F))
g_flat, g_noise, g_zero = np.real(g_flat_c), np.real(g_noise_c), np.real(g_zero_c)

# a natural second image for the magnitude-swap comparison
ref = C.imread_gray(f'{C.ROOT}/Q5,6/reference_image.jpg')
ref = C.box_downsample(ref, 4)[:N, 64:64 + N]
Fr = C.dft2(ref)
g_swap = np.real(C.idft2(np.abs(Fr) * np.exp(1j * phF)))     # |ref| with cameraman phase
g_swap2 = np.real(C.idft2(np.abs(F) * np.exp(1j * np.angle(Fr))))  # |cameraman| with ref phase


def zc(a):
    a = a - a.mean()
    return a / np.linalg.norm(a)


grad = np.hypot(*np.gradient(f))
whiten_pred = g_flat
noise_ac = g_noise - g_noise.mean()
rows = [
    ['max |Im| of flat-magnitude reconstruction', np.abs(g_flat_c.imag).max()],
    ['max |Im| of noise-magnitude reconstruction', np.abs(g_noise_c.imag).max()],
    ['mean of noise-magnitude reconstruction (pred. 0.5 = DC of U(0,1))', g_noise.mean()],
    ['mean |W(u,v)|, (u,v)!=0 (pred. 0.886 N s = 131.0)', np.abs(W).ravel()[1:].mean()],
    ['std |W(u,v)|  (pred. 0.463 N s = 68.5)', np.abs(W).ravel()[1:].std()],
    ['corr(noise-mag recon, flat-mag recon) (pred. ~0.89)', float(np.sum(zc(g_noise) * zc(g_flat)))],
    ['corr(|flat-mag recon| blurred, |grad f|)', float(np.sum(zc(C.gaussian_blur(np.abs(g_flat), 1.5)) * zc(grad)))],
    ['corr(|noise-mag recon| blurred, |grad f|)', float(np.sum(zc(C.gaussian_blur(np.abs(noise_ac), 1.5)) * zc(grad)))],
    ['corr(swap recon [|ref|, phase cam], cameraman)', float(np.sum(zc(g_swap) * zc(f)))],
    ['corr(swap recon [|ref|, phase cam], ref)', float(np.sum(zc(g_swap) * zc(ref)))],
    ['corr(swap recon [|cam|, phase ref], ref)', float(np.sum(zc(g_swap2) * zc(ref)))],
    ['corr(flat-mag recon, cameraman)', float(np.sum(zc(g_flat) * zc(f)))],
    ['zero-phase recon: max |g(x,y) - g(-x,-y)| (evenness)', np.abs(g_zero - neg(g_zero)).max()],
    ['zero-phase recon: max |Im|', np.abs(g_zero_c.imag).max()],
    ['zero-phase recon: argmax location', str(tuple(int(i) for i in np.unravel_index(np.argmax(g_zero), g_zero.shape)))],
    ['zero-phase recon: g(0,0) / sum|F|/N^2 (all cosines in phase at origin)', g_zero[0, 0] / (np.abs(F).sum() / N ** 2)],
    ['zero-phase recon: fraction of energy within radius 5 of origin',
     float(np.sum((np.fft.fftshift(g_zero) ** 2)[N // 2 - 5:N // 2 + 6, N // 2 - 5:N // 2 + 6]) / np.sum(g_zero ** 2))],
]
T.add('1.2 Phase/magnitude reconstructions - quantitative checks', ['quantity', 'value'], rows)
res['phase_mag'] = rows


def stretch(a, p=0.5):
    lo, hi = np.percentile(a, [p, 100 - p])
    return np.clip((a - lo) / (hi - lo), 0, 1)


fig, ax = plt.subplots(2, 4, figsize=(18, 9.2))
ims = [(f, 'test image f'), (stretch(g_flat), '(a) phase of f + FLAT magnitude'),
       (stretch(g_noise), 'phase of f + |DFT(uniform noise)| (predicted case)'),
       (stretch(np.fft.fftshift(g_zero), 0.05), '(b) |F| with zero phase (fftshift, origin centred)'),
       (ref, 'second natural image r'), (stretch(g_swap), 'swap: |R| with phase of f'),
       (stretch(g_swap2), 'swap: |F| with phase of r'),
       (np.log1p(np.abs(np.fft.fftshift(g_zero))), '(b) zero phase, log scale (centred)')]
for a, (im, t) in zip(ax.ravel(), ims):
    a.imshow(im, cmap='gray'); a.set_title(t, fontsize=10); a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/1_2_phase_magnitude.png', dpi=110); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
cr = (slice(60, 260), slice(180, 380))
for a, (im, t) in zip(ax, [(f[cr], 'f (crop)'), (stretch(g_flat)[cr], 'flat magnitude (crop)'),
                           (stretch(g_noise)[cr], 'noise magnitude (crop)')]):
    a.imshow(im, cmap='gray'); a.set_title(t); a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/1_2_crops.png', dpi=110); plt.close()
C.imsave(f'{D}/1_2a_flat_magnitude.png', stretch(g_flat), 0, 1)
C.imsave(f'{D}/1_2_noise_magnitude.png', stretch(g_noise), 0, 1)
C.imsave(f'{D}/1_2b_zero_phase_centered.png', stretch(np.fft.fftshift(g_zero), 0.05), 0, 1)

# ============================================================================================
# 1.3 padding, wrap-around and cost
# ============================================================================================
def fft_conv(img, h, P):
    """Multiply P x P DFTs of zero-padded image and kernel; return the P x P circular result."""
    fp = np.zeros((P, P)); fp[:img.shape[0], :img.shape[1]] = img
    hp = np.zeros((P, P)); hp[:h.shape[0], :h.shape[1]] = h
    return np.real(np.fft.ifft2(np.fft.fft2(fp) * np.fft.fft2(hp)))


def circ_same(img, h):
    """Unpadded circular convolution with the kernel centred at the origin ('same'-size output)."""
    M = h.shape[0]
    hp = np.zeros_like(img); hp[:M, :M] = h
    hp = np.roll(hp, (-(M // 2), -(M // 2)), axis=(0, 1))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.fft.fft2(hp)))


lap = kernels['5x5 Laplacian']
M = 5
lin_full = C.conv2_linear_direct(f, lap)                         # ground truth linear (N+M-1)^2
lin_same = lin_full[M // 2:M // 2 + N, M // 2:M // 2 + N]
circ = circ_same(f, lap)
pad_full = fft_conv(f, lap, N + M - 1)
pad_same = pad_full[M // 2:M // 2 + N, M // 2:M // 2 + N]
diff = np.abs(circ - lin_same)
rows = []
for P in [512, 513, 514, 515, 516, 517, 520, 1024]:
    g = fft_conv(f, lap, P)
    full_err = np.abs(g[:N + M - 1, :N + M - 1] - lin_full).max() if P >= N + M - 1 else \
        np.abs(np.pad(g, ((0, N + M - 1 - P),) * 2) - lin_full).max()
    same = g[M // 2:M // 2 + N, M // 2:M // 2 + N] if P >= N + M // 2 else None
    same_err = np.abs(same - lin_same).max() if same is not None else np.nan
    rows.append([P, 'yes' if P >= N + M - 1 else 'no', full_err, same_err])
T.add('1.3a 5x5 Laplacian, N = 512, M = 5: DFT size P vs exactness of linear convolution',
      ['P', 'P >= N+M-1 ?', 'max err vs FULL linear conv', "max err vs 'same' crop"], rows,
      note='Full linear convolution is exact iff P >= N+M-1 = 516. The centred same-size crop alone only needs P >= N+(M-1)/2 = 514.')
mask = diff > 1e-6
T.add('1.3a Where does the unpadded circular result differ from linear convolution?',
      ['quantity', 'value'],
      [['corrupted pixels (|circ - lin| > 1e-6)', int(mask.sum())],
       ['pixels in the (M-1)/2 = 2-px border band', int(N * N - (N - 4) ** 2)],
       ['corrupted pixels OUTSIDE the 2-px band', int(mask[2:-2, 2:-2].sum())],
       ['corrupted rows fully inside image interior columns', str(np.unique(np.where(mask[:, 2:-2].any(1))[0]).tolist())],
       ['corrupted cols fully inside image interior rows', str(np.unique(np.where(mask[2:-2, :].any(0))[0]).tolist())],
       ['max |circular - linear|', diff.max()], ['max |padded - linear| (P=516)', np.abs(pad_same - lin_same).max()],
       ['check vs scipy.signal.fftconvolve (same)', float(np.abs(pad_same - __import__('scipy.signal', fromlist=['x']).fftconvolve(f, lap, 'same')).max())]])

# strong visual: 31x31 box blur
bx = np.ones((31, 31)) / 31 ** 2
circ_b = circ_same(f, bx)
lin_b = fft_conv(f, bx, N + 30)[15:15 + N, 15:15 + N]
fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))
ax[0, 0].imshow(lin_same, cmap='gray', vmin=-150, vmax=150); ax[0, 0].set_title('Laplacian 5x5, zero-padded (P=516) = linear')
ax[0, 1].imshow(circ, cmap='gray', vmin=-150, vmax=150); ax[0, 1].set_title('Laplacian 5x5, unpadded circular (P=512)')
ax[0, 2].imshow(diff, cmap='hot'); ax[0, 2].set_title('|circular - linear| (corruption only in 2-px border)')
ax[0, 3].imshow(diff[:24, :24], cmap='hot', interpolation='nearest'); ax[0, 3].set_title('zoom: top-left 24x24 of difference')
ax[1, 0].imshow(lin_b, cmap='gray', vmin=0, vmax=255); ax[1, 0].set_title('31x31 box, zero-padded (P=542) = linear')
ax[1, 1].imshow(circ_b, cmap='gray', vmin=0, vmax=255); ax[1, 1].set_title('31x31 box, unpadded circular')
ax[1, 2].imshow(np.abs(circ_b - lin_b), cmap='hot'); ax[1, 2].set_title('|circular - linear| (15-px wrap band)')
ax[1, 3].plot(lin_b[:, 100], label='linear (padded)'); ax[1, 3].plot(circ_b[:, 100], label='circular')
ax[1, 3].plot(f[:, 100], alpha=.4, label='original'); ax[1, 3].legend(); ax[1, 3].set_title('column 100: bottom (grass) leaks into the top (sky)')
ax[1, 3].set_xlabel('row')
for a in ax.ravel()[:-1]:
    a.axis('off')
plt.tight_layout(); plt.savefig(f'{D}/1_3a_wraparound.png', dpi=105); plt.close()
res['box_wrap_max'] = float(np.abs(circ_b - lin_b).max())

# ---- 1.3b cost
import scipy.fft as sfft
import scipy.signal as ssig


def tmed(fn, rep=15):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return np.median(ts)


rows = []
base = None
for P in [512, 516, 518, 520, 540, 1024]:
    a = np.random.default_rng(0).random((P, P))
    t = tmed(lambda: np.fft.fft2(a))
    if base is None:
        base = t
    theo = (P / 512) ** 2 * np.log2(P * P) / np.log2(512 * 512)
    rows.append([P, (P / 512) ** 2, theo, t * 1e3, t / base])
T.add('1.3b Cost of zero padding: one P x P complex FFT (numpy.fft.fft2), median of 15 runs',
      ['P', 'memory factor (P/N)^2', 'theoretical time factor (P^2 log P^2)/(N^2 log N^2)', 'measured time (ms)', 'measured factor'], rows,
      note='516 = 2^2*3*43 and 518 = 2*7*37 contain large primes; 520 = 2^3*5*13, 540 = 2^2*3^3*5 are smooth.')
fast = sfft.next_fast_len(N + M - 1, real=True)
t_dir = tmed(lambda: C.conv2_linear_direct(f, lap), 5)
t_fft = tmed(lambda: fft_conv(f, lap, N + M - 1), 5)
t_sc = tmed(lambda: ssig.fftconvolve(f, lap, 'full'), 5)
T.add('1.3b Convolution routes for a 512x512 image and 5x5 kernel', ['route', 'time (ms)'],
      [['direct spatial (25 shifted adds, from scratch)', t_dir * 1e3], ['our FFT route, P = 516', t_fft * 1e3],
       ['scipy.signal.fftconvolve (pads to next_fast_len)', t_sc * 1e3],
       [f'scipy.fft.next_fast_len({N + M - 1}, real=True)', fast]])
res['fast_len'] = fast
C.save_json(f'{D}/results.json', res)
T.save()
