"""Shared, from-scratch building blocks for DIP Assignment 2.

Only NumPy array arithmetic is used for every operation the assignment asks us to implement.
numpy.fft is used where the assignment explicitly allows it. scipy / skimage are imported ONLY
inside the `check_*` helpers that compare our results against the libraries.
"""
import json
import os
import platform
import time

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'outputs')


# --------------------------------------------------------------------------------------------
# I/O and bookkeeping
# --------------------------------------------------------------------------------------------
def out_dir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def imread_gray(path):
    """Read an image as float64 grey levels in [0,255] (luma = 0.299R + 0.587G + 0.114B)."""
    im = Image.open(path)
    a = np.asarray(im).astype(np.float64)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114])
    return a


def imread_rgb(path):
    im = Image.open(path).convert('RGB')
    return np.asarray(im).astype(np.float64)


def imsave(path, a, lo=None, hi=None):
    """Save float image; values are linearly mapped [lo,hi] -> [0,255] (defaults: 0..255) and clipped."""
    a = np.asarray(a, dtype=np.float64)
    if lo is None and hi is None:
        lo, hi = 0.0, 255.0
    a = (a - lo) / (hi - lo + 1e-300) * 255.0
    Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8)).save(path)


def box_downsample(a, k):
    """Downsample by an integer factor k with k x k block averaging (crops the remainder)."""
    H, W = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:H, :W]
    sh = (H // k, k, W // k, k) + a.shape[2:]
    return a.reshape(sh).mean(axis=(1, 3))


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, default=conv)


def system_info():
    info = {'numpy': np.__version__, 'python': platform.python_version(), 'os': platform.platform()}
    try:
        import subprocess
        cpu = subprocess.run(['powershell', '-NoProfile', '-Command',
                              '(Get-CimInstance Win32_Processor).Name'],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        info['cpu'] = cpu or platform.processor()
    except Exception:
        info['cpu'] = platform.processor()
    try:
        import psutil
        info['ram_GiB'] = round(psutil.virtual_memory().total / 2 ** 30, 2)
        info['logical_cores'] = psutil.cpu_count()
    except Exception:
        pass
    return info


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


# --------------------------------------------------------------------------------------------
# Problem 1: DFT from scratch
# --------------------------------------------------------------------------------------------
def dft_matrix(N):
    """W_N[k, n] = exp(-j 2 pi k n / N). The product k*n is reduced mod N first (exact in integers)
    so that the argument of exp stays in [0, 2pi) and the twiddles are accurate to ~1 ulp."""
    n = np.arange(N)
    kn = np.outer(n, n) % N
    return np.exp(-2j * np.pi * kn / N)


def dft2(f):
    """2-D DFT by row-column separability: F = W_M f W_N^T."""
    M, N = f.shape
    return dft_matrix(M) @ f @ dft_matrix(N).T


def idft2(F):
    """Inverse 2-D DFT: f = (1/MN) W_M^* F W_N^{*T}."""
    M, N = F.shape
    return np.conj(dft_matrix(M)) @ F @ np.conj(dft_matrix(N)).T / (M * N)


def conv2_circular_direct(f, h):
    """Circular convolution g[x,y] = sum_{m,n} h[m,n] f[(x-m) mod M, (y-n) mod N] (spatial, from scratch).
    h is given with its origin at index [0,0] (any size <= f.shape)."""
    g = np.zeros_like(f, dtype=np.result_type(f, h, np.float64))
    for m in range(h.shape[0]):
        for n in range(h.shape[1]):
            if h[m, n] != 0:
                g += h[m, n] * np.roll(f, (m, n), axis=(0, 1))
    return g


def conv2_linear_direct(f, h):
    """Full linear convolution (size (M+K-1) x (N+L-1)), spatial, from scratch."""
    M, N = f.shape
    K, L = h.shape
    g = np.zeros((M + K - 1, N + L - 1), dtype=np.result_type(f, h, np.float64))
    for m in range(K):
        for n in range(L):
            if h[m, n] != 0:
                g[m:m + M, n:n + N] += h[m, n] * f
    return g


# --------------------------------------------------------------------------------------------
# Problem 2: frequency-domain filters (built from their formulas)
# --------------------------------------------------------------------------------------------
def _shape2(P):
    return (P, P) if np.isscalar(P) else tuple(P)


def dist_grid(P):
    """D(u,v) = sqrt((u-P/2)^2 + (v-Q/2)^2) on a P x Q grid (P may be an int or a (P,Q) tuple)."""
    P, Q = _shape2(P)
    u = np.arange(P)[:, None] - P / 2
    v = np.arange(Q)[None, :] - Q / 2
    return np.sqrt(u ** 2 + v ** 2)


def make_filter(kind, P, D0, n=None, highpass=False):
    """Centred P x P (or P x Q) real, zero-phase transfer function.
    kind in {'ideal','butterworth','gaussian'}; high-pass = 1 - low-pass."""
    D = dist_grid(P)
    kind = kind.lower()
    if kind in ('ideal', 'ilpf', 'i'):
        H = (D <= D0).astype(np.float64)
    elif kind in ('butterworth', 'blpf', 'b'):
        if n is None:
            raise ValueError('Butterworth needs an order n')
        H = 1.0 / (1.0 + (D / D0) ** (2 * n))
    elif kind in ('gaussian', 'glpf', 'g'):
        H = np.exp(-D ** 2 / (2.0 * D0 ** 2))
    else:
        raise ValueError(kind)
    return 1.0 - H if highpass else H


GAUSS_HALF = np.sqrt(2.0 * np.log(2.0))   # 1.17741: Gaussian H = 0.5 at D = D0' * sqrt(2 ln 2)


def matched_gaussian_D0(D0_half):
    """Gaussian parameter D0' whose half-amplitude radius equals D0_half (the Butterworth/ideal cutoff)."""
    return D0_half / GAUSS_HALF


def pad_spectrum(f, pad='zero'):
    """Pad M x N image to 2M x 2N (image in the top-left corner) and return the centred spectrum."""
    M, N = f.shape
    if pad == 'zero':
        fp = np.zeros((2 * M, 2 * N))
        fp[:M, :N] = f
    elif pad == 'reflect':
        fp = np.pad(f, ((0, M), (0, N)), mode='symmetric')
    else:
        raise ValueError(pad)
    return np.fft.fftshift(np.fft.fft2(fp))


def apply_centred(Fc, H, shape):
    """Multiply a centred padded spectrum by H, invert, take the real part and crop to `shape`."""
    g = np.fft.ifft2(np.fft.ifftshift(Fc * H))
    return np.real(g)[:shape[0], :shape[1]]


def freq_filter(f, H=None, kind=None, D0=None, n=None, highpass=False, pad='zero'):
    """The zero-padded pipeline of Section 1.3 / 2: pad to P = 2N, centre, multiply, invert, real, crop."""
    if f.ndim == 3:
        return np.stack([freq_filter(f[..., c], H, kind, D0, n, highpass, pad)
                         for c in range(f.shape[2])], axis=-1)
    M, N = f.shape
    if H is None:
        H = make_filter(kind, (2 * M, 2 * N), D0, n, highpass)
    return apply_centred(pad_spectrum(f, pad), H, (M, N))


# --------------------------------------------------------------------------------------------
# Metrics: PSNR, SSIM (from scratch, Wang et al. 2004, Gaussian window sigma 1.5, 11 taps)
# --------------------------------------------------------------------------------------------
def psnr(ref, x, data_range=255.0):
    mse = np.mean((np.asarray(ref, np.float64) - np.asarray(x, np.float64)) ** 2)
    return 10 * np.log10(data_range ** 2 / mse) if mse > 0 else np.inf


def gauss_kernel1d(sigma, radius=None, truncate=4.0):
    if radius is None:
        radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def conv1d_axis(a, k, axis, mode='symmetric'):
    """Correlate along one axis with an odd-length 1-D kernel, padding with numpy mode `mode`."""
    r = len(k) // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode=mode)
    out = np.zeros_like(a, dtype=np.float64)
    L = a.shape[axis]
    for i, w in enumerate(k):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + L)
        out += w * ap[tuple(sl)]
    return out


def gaussian_blur(a, sigma, truncate=4.0, mode='symmetric'):
    k = gauss_kernel1d(sigma, truncate=truncate)
    return conv1d_axis(conv1d_axis(a, k, 0, mode), k, 1, mode)


def ssim(x, y, data_range=255.0, sigma=1.5, K1=0.01, K2=0.03):
    """Mean SSIM. Gaussian-weighted statistics (sigma = 1.5, truncate 3.5 -> 11 x 11 window),
    population covariances, 'symmetric' boundary, 5-pixel border excluded from the mean.
    Identical conventions to skimage.metrics.structural_similarity(gaussian_weights=True,
    use_sample_covariance=False). Colour: mean over channels."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if x.ndim == 3:
        return float(np.mean([ssim(x[..., c], y[..., c], data_range, sigma, K1, K2)
                              for c in range(x.shape[2])]))
    k = gauss_kernel1d(sigma, truncate=3.5)
    f = lambda a: conv1d_axis(conv1d_axis(a, k, 0), k, 1)
    C1, C2 = (K1 * data_range) ** 2, (K2 * data_range) ** 2
    mx, my = f(x), f(y)
    vx = f(x * x) - mx * mx
    vy = f(y * y) - my * my
    cxy = f(x * y) - mx * my
    S = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (vx + vy + C2))
    r = len(k) // 2
    return float(S[r:-r, r:-r].mean())


def check_ssim(x, y, data_range=255.0):
    """Library cross-check of our SSIM (allowed: used only to verify)."""
    from skimage.metrics import structural_similarity
    kw = dict(data_range=data_range, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    if np.asarray(x).ndim == 3:
        kw['channel_axis'] = 2
    return structural_similarity(x, y, **kw)


# --------------------------------------------------------------------------------------------
# Problem 4: bilateral and Kuwahara (from scratch)
# --------------------------------------------------------------------------------------------
def bilateral(img, sigma_s, sigma_r, radius=None):
    """Bilateral filter. Grey (H,W) or colour (H,W,C); for colour the range distance is the Euclidean
    distance in colour space (joint range kernel, no per-channel colour fringing).
    out(p) = sum_q ws(p-q) wr(I_p - I_q) I_q / sum_q ws(p-q) wr(I_p - I_q)."""
    img = np.asarray(img, np.float64)
    colour = img.ndim == 3
    a = img if colour else img[..., None]
    if radius is None:
        radius = int(np.ceil(3 * sigma_s))
    H, W, C = a.shape
    ap = np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode='symmetric')
    num = np.zeros_like(a)
    den = np.zeros((H, W))
    inv2r = 1.0 / (2.0 * sigma_r ** 2)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s ** 2))
            q = ap[radius + dy:radius + dy + H, radius + dx:radius + dx + W]
            d2 = np.sum((q - a) ** 2, axis=2)
            w = ws * np.exp(-d2 * inv2r)
            num += w[..., None] * q
            den += w
    out = num / den[..., None]
    return out if colour else out[..., 0]


def _integral(a):
    S = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    S[1:, 1:] = a.cumsum(0).cumsum(1)
    return S


def kuwahara_stats(img, N):
    """Means and variances of the four (a+1)x(a+1) overlapping sub-windows of an N x N window
    (N = 2a+1), via integral images. Returns (means, vars), each of shape (4, H, W)."""
    a = (N - 1) // 2
    H, W = img.shape
    p = np.pad(img, a, mode='symmetric')
    S1, S2 = _integral(p), _integral(p * p)
    s = a + 1
    means, vars_ = [], []
    for dr, dc in ((-a, -a), (-a, 0), (0, -a), (0, 0)):   # NW, NE, SW, SE
        r0, c0 = a + dr, a + dc
        def box(S):
            return (S[r0 + s:r0 + s + H, c0 + s:c0 + s + W] - S[r0:r0 + H, c0 + s:c0 + s + W]
                    - S[r0 + s:r0 + s + H, c0:c0 + W] + S[r0:r0 + H, c0:c0 + W])
        m = box(S1) / s ** 2
        v = box(S2) / s ** 2 - m * m
        means.append(m)
        vars_.append(np.maximum(v, 0))
    return np.array(means), np.array(vars_)


def kuwahara(img, N):
    """Classical Kuwahara: output the mean of the sub-window with minimal variance (hard arg-min)."""
    if img.ndim == 3:
        return np.stack([kuwahara(img[..., c], N) for c in range(img.shape[2])], -1)
    m, v = kuwahara_stats(img, N)
    k = np.argmin(v, axis=0)
    return np.take_along_axis(m, k[None], 0)[0]


def soft_kuwahara(img, N, tau):
    """Soft Kuwahara: softmax over negative sub-window variances,
    w_k = exp(-(var_k - var_min)/tau) / sum_j exp(-(var_j - var_min)/tau). tau -> 0 recovers Kuwahara,
    tau -> inf gives the plain average of the four sub-windows (a smooth, block-free box filter)."""
    m, v = kuwahara_stats(img, N)
    w = np.exp(-(v - v.min(axis=0, keepdims=True)) / tau)
    return (w * m).sum(0) / w.sum(0)


# --------------------------------------------------------------------------------------------
# misc
# --------------------------------------------------------------------------------------------
def md_table(headers, rows):
    """Markdown table; floats are formatted with up to 4 significant decimals unless pre-formatted."""
    esc = lambda t: t.replace('|', '\\|').replace('*', '\\*')
    headers = [esc(h) for h in headers]

    def fmt(x):
        if isinstance(x, str):
            return esc(x)
        if isinstance(x, (int, np.integer)):
            return str(x)
        x = float(x)
        if x == 0:
            return '0'
        if abs(x) < 1e-3 or abs(x) >= 1e6:
            return f'{x:.3e}'
        return f'{x:.4f}'.rstrip('0').rstrip('.') if abs(x) < 100 else f'{x:.2f}'
    s = '| ' + ' | '.join(headers) + ' |\n|' + '---|' * len(headers) + '\n'
    for r in rows:
        s += '| ' + ' | '.join(fmt(x) for x in r) + ' |\n'
    return s


class Tables:
    """Collects markdown tables of a problem into outputs/<P>/tables.md."""
    def __init__(self, d):
        self.path = os.path.join(d, 'tables.md')
        self.parts = []

    def add(self, title, headers, rows, note=None):
        t = f'### {title}\n\n' + md_table(headers, rows) + (f'\n{note}\n' if note else '') + '\n'
        self.parts.append(t)
        print(t)

    def text(self, s):
        self.parts.append(s + '\n\n')
        print(s)

    def save(self):
        with open(self.path, 'w', encoding='utf-8') as fh:
            fh.write(''.join(self.parts))


def local_std(a, r):
    """Local standard deviation in a (2r+1)^2 box (integral images)."""
    p = np.pad(a, r, mode='symmetric')
    S1, S2 = _integral(p), _integral(p * p)
    s = 2 * r + 1
    H, W = a.shape
    box = lambda S: S[s:s + H, s:s + W] - S[0:H, s:s + W] - S[s:s + H, 0:W] + S[0:H, 0:W]
    m = box(S1) / s ** 2
    return np.sqrt(np.maximum(box(S2) / s ** 2 - m * m, 0))


def hist_equalize(img):
    """Global histogram equalisation of an 8-bit grey image (array in [0,255]) via the CDF."""
    a = np.clip(np.round(img), 0, 255).astype(np.int64)
    hist = np.bincount(a.ravel(), minlength=256)
    cdf = np.cumsum(hist) / a.size
    cdf_min = cdf[hist > 0][0]
    lut = np.round((cdf - cdf_min) / (1 - cdf_min) * 255)
    return lut[a]


def label_components(binary, connectivity=8):
    """Connected-component labelling from scratch: every foreground pixel starts with its own
    linear index as label; labels are repeatedly replaced by the minimum over the neighbourhood
    (vectorised) and accelerated with pointer jumping (label <- label of the pixel it points to)
    until nothing changes. Returns (labels 1..n, n). Used only for measurements."""
    b = np.asarray(binary, bool)
    H, W = b.shape
    big = H * W + 10
    lab = np.where(b, np.arange(H * W).reshape(H, W), big)
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while True:
        p = np.pad(lab, 1, constant_values=big)
        m = lab.copy()
        for dy, dx in offs:
            m = np.minimum(m, p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W])
        m = np.where(b, m, big)
        flat = m.ravel()
        fg = flat < big
        for _ in range(8):                      # pointer jumping
            flat[fg] = flat[flat[fg]]
        m = flat.reshape(H, W)
        if np.array_equal(m, lab):
            break
        lab = m
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(H, W) + 1
    inv[~b] = 0
    return inv, int(np.sum(u < big))
