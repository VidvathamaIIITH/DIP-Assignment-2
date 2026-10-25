# Problem 4 — Edge-preserving smoothing: bilateral vs Kuwahara

Code: [`code/p4.py`](../code/p4.py) (uses `code/common.py`). One run reproduces every number, table and figure below in ≈ 3.5 min on the reference machine. Outputs are in `outputs/P4/` (figures, `tables.md`, `results.json`).

**Section numbering.** Problem 4's text says "noisy input for Sections 2.1 and 2.2" and "Section 2.3". These are read as typos for **4.1/4.2** and **4.3**, the only sub-sections that use these inputs. The bilateral/Kuwahara comparisons (4.1, 4.2) use the noisy ground-truth image; the breakdown sweep (4.3) uses our own synthetic step edges.

**From scratch.** The bilateral filter, Kuwahara (direct sums *and* integral images), soft-Kuwahara, PSNR, SSIM, the masks and every metric are written in NumPy. No `scipy.ndimage`/`scipy.signal`/`cv2`/`skimage` call computes any result. `skimage.metrics.structural_similarity` is called once, only to verify our SSIM: ours 0.1750, skimage 0.1750 on the noisy input, $|\Delta|=1.9\times10^{-15}$. The direct-sum and integral-image Kuwahara agree on 100 % of pixels ($|\Delta|<10^{-9}$).

### Input data and noise

* **Ground truth** $f$ (`data/p4_ground_truth.png`, 512×512):
  * background 60;
  * bright rectangle 200 (rows 80–219, cols 80–419);
  * dark disc 20 (centre ≈ (350, 360), radius ≈ 110);
  * horizontal ramp rectangle 66 → 103, ≈ 0.155 levels/px (rows 300–419, cols 40–279), overlapping the disc's left side.

  Step heights $|\Delta I|$: 140 (rectangle), 40 (disc–background), ≈ 83 (ramp–disc), 6–43 (ramp–background).
* **Noise.** $g=f+n$, $n\sim\mathcal N(0,\sigma^2)$ i.i.d. with **$\sigma=20$ grey levels**, `np.random.default_rng(2026)` (**seed 2026**). The noisy image is filtered **unclipped** (float); outputs are clipped to [0, 255] only for PSNR/SSIM (`data_range = 255`). Noisy input: PSNR 22.27 dB, SSIM 0.1750.
* **Masks** (from the clean image):
  * *Flat mask* (184 944 px): the whole 25×25 neighbourhood is constant. This excludes the ramp; all filters used have radius ≤ 12, so a flat pixel only sees flat data.
  * *Edge band* (18 680 px): within 3 px (Chebyshev) of a true edge (a 4-neighbour jump > 2.5 levels). Sub-bands are also reported for the rectangle ($|\Delta I|=140$) and the disc–background boundary ($|\Delta I|=40$).

---

## 4.1 Implementation and matched-strength comparison

**Bilateral filter** (`C.bilateral`):

$$
\hat f(p)=\frac{\sum_{q\in\mathcal W_r(p)} w_s(p-q)\,w_r(g_p-g_q)\,g_q}{\sum_{q\in\mathcal W_r(p)} w_s(p-q)\,w_r(g_p-g_q)},\qquad
w_s(\mathbf d)=e^{-\|\mathbf d\|^2/2\sigma_s^2},\quad w_r(\Delta)=e^{-\Delta^2/2\sigma_r^2}.
$$

The window radius is $r=\lceil 3\sigma_s\rceil$, with symmetric border padding. The denominator normalises the joint weights, so they sum to 1 at every pixel.

**Classical Kuwahara** (`C.kuwahara`), $N=2a+1$:
1. Use the four overlapping $(a+1)\times(a+1)$ sub-windows NW/NE/SW/SE, each having $p$ as a corner.
2. Compute their means $m_k$ and variances $v_k=\overline{g^2}_k-m_k^2$ from two integral images, at O(1) cost per pixel.
3. Output $\hat f(p)=m_{k^*}$ with $k^*=\arg\min_k v_k$.

### 4.1a Definition of "matched effective smoothing strength"

The bilateral has two parameters $(\sigma_s,\sigma_r)$; Kuwahara has one ($N$). Two conditions are therefore imposed.

**(M1) Equal spatial footprint.** Footprint is measured as the RMS distance of the contributing pixels from $p$ in a flat region,

$$
r_{\rm rms}^2 = \frac{\sum_q \bar w(q)\,\|q-p\|^2}{\sum_q \bar w(q)} .
$$

* *Kuwahara.* Its output is a uniform average over one $(a+1)^2$ sub-window with offsets $d_x,d_y\in\{0..a\}$, so $r_{\rm rms}^2 = 2\cdot\frac{1}{a+1}\sum_{d=0}^{a}d^2=\frac{a(2a+1)}{3}$.
* *Bilateral.* In a flat region $E[w_r]$ is the same for every $q\neq p$, so the spatial profile is $w_s$ and $r_{\rm rms}^2=2\sigma_s^2$.

Equating the two:

$$
\boxed{\sigma_s=\sqrt{a(2a+1)/6}}\qquad (N=5,7,11 \Rightarrow \sigma_s = 1.291,\ 1.871,\ 3.028;\ r=4,6,10).
$$

**(M2) Equal noise-variance reduction in flat regions.**

$$
\mathrm{VRF}(F)=\frac{\sum_{p\in\text{flat}}(F[g](p)-f(p))^2}{\sum_{p\in\text{flat}}(g(p)-f(p))^2},\qquad
\boxed{\mathrm{VRF}(\text{Bilateral}_{\sigma_s,\sigma_r})=\mathrm{VRF}(\text{Kuwahara}_N)}
$$

The VRF is normalised by the realised noise power on the same pixels. $\mathrm{VRF}_B$ falls monotonically as $\sigma_r$ grows: $\sigma_r\to0$ gives the identity (VRF = 1), and $\sigma_r\to\infty$ gives a Gaussian. (M2) is solved by bisection on $\log\sigma_r\in[1,3000]$ (18 steps).

**Justification.**
* (M2) removes the trivial way to "win" at edges. A filter that smooths less (e.g. the identity) always preserves edges better. At equal VRF both filters leave exactly the same residual noise power in flat areas, so any PSNR/SSIM difference comes from edges and the ramp — the question 4.1 asks.
* (M1) fixes the second degree of freedom physically: both filters draw information from the same distance, so they would erase structures of the same scale.
* Rejected alternatives:
  * Matching the window radius ($3\sigma_s=a$) gives the Gaussian a much smaller footprint ($\sigma_s=1$ vs 1.87 at $N=7$).
  * Matching VRF alone leaves a one-parameter family $(\sigma_s,\sigma_r)$ undetermined.

**Theoretical Kuwahara VRF.**
* If the selected sub-window were chosen independently of the data, its mean would have variance $\sigma^2/(a+1)^2$, i.e. $\mathrm{VRF}_K=1/(a+1)^2$.
* For Gaussian noise the sample mean of a window is independent of its *own* sample variance, so selecting on variance alone would not change this.
* Caveat: the four sub-windows **overlap**. All of them contain $p$, and pairs share half of $p$'s row or column. The minimum-variance window tends to be the one whose mean is closest to the shared pixels, so the selected mean is positively correlated with the pixel's own noise.
* We measured $E[(\hat f-f)\,n_p]/E[n_p^2]$ = 0.170, 0.0898, 0.0354, against the fixed-window value $1/(a+1)^2$ = 0.111, 0.0625, 0.0278 ($N=5,7,11$).
* As a result, the measured VRF exceeds $1/(a+1)^2$ by 14 %, 10 % and 5 %. The excess shrinks as the shared fraction $(2a+1)/(a+1)^2$ shrinks.

### 4.1b Results (PSNR / SSIM vs the clean ground truth)

**Table 4.1** Matched-strength comparison, $\sigma=20$ (B = bilateral, K = classical Kuwahara). Noisy input: PSNR 22.27 dB, SSIM 0.1750, edge-band PSNR 22.35 dB.

| $N$ | $\sigma_s$ (r) | matched $\sigma_r$ | VRF$_K$ theory | VRF$_K$ meas. | VRF$_B$ meas. | PSNR B | PSNR K | SSIM B | SSIM K | edge-band PSNR B | edge-band PSNR K | rect edge ($\Delta I$=140) B / K | disc edge ($\Delta I$=40) B / K | Gaussian ($\sigma_r=\infty$) PSNR / edge PSNR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1.291 (4) | 39.06 | 0.1111 | 0.1267 | 0.1267 | 31.00 | **31.02** | 0.6280 | **0.6423** | 29.82 | **30.19** | 30.15 / **31.42** | **29.27** / 28.58 | 32.00 / 23.07 |
| **7** | 1.871 (6) | 42.97 | 0.0625 | 0.0686 | 0.0686 | 33.47 | **33.53** | 0.7611 | **0.7753** | 30.80 | **31.34** | 31.72 / **34.02** | **29.74** / 28.82 | 31.82 / 21.35 |
| 11 | 3.028 (10) | 51.88 | 0.0278 | 0.0292 | 0.0292 | 36.20 | **36.64** | 0.8787 | **0.8910** | 29.95 | **31.53** | 31.15 / **37.50** | **28.79** / 27.71 | 30.39 / 19.24 |

![overview](../outputs/P4/fig41_overview.png)
*Figure 4.1: clean, noisy, matched bilateral ($\sigma_s=1.87$, $\sigma_r=43.0$) and Kuwahara $N=7$, with crop locations A–D.*

![crops](../outputs/P4/fig41_crops.png)
*Figure 4.2: 64×64 crops at $N=7$ (nearest-neighbour zoom): clean / noisy / bilateral / Kuwahara, plus absolute-error maps on a shared 0–40 scale (crop D uses display window 30–110).*

![profiles](../outputs/P4/fig41_profiles.png)
*Figure 4.3: left, profile across the rectangle's left edge (mean of 100 rows); right, one raw row through the ramp into the disc.*

**Discussion.**
* **Matching works by construction.** VRF$_B$ equals VRF$_K$ to four decimals, so the flat-region error is identical.
* **Kuwahara wins overall.** At all three sizes it has slightly higher PSNR (+0.02 / +0.06 / +0.44 dB), clearly higher SSIM and higher edge-band PSNR (+0.37 / +0.54 / +1.58 dB). The gap widens with $N$: more smoothing requires a larger matched $\sigma_r$ (39 → 52), which weakens the bilateral's cross-edge suppression.
* The two filters fail differently at edges:
  * **High-contrast edges** (rectangle, $\Delta I=140\approx3.3\sigma_r$; crop A, Fig. 4.3 left).
    * Both keep the step, but Kuwahara is better (34.02 vs 31.72 dB at $N=7$). Its output at $p$ averages pixels from one side only, so nothing leaks across.
    * The bilateral still gives cross-edge neighbours a small expected weight ratio, $\rho\approx e^{-140^2/2(43^2+2\cdot20^2)}\approx0.03$, which shows as a faint halo in the error map.
    * Both are far better than the linear Gaussian of the same footprint (edge-band PSNR only 21.35 dB).
  * **Low-contrast edges** (disc, $\Delta I=40\approx\sigma_r$; crops B, C). The ranking reverses: bilateral 29.74 vs Kuwahara 28.82 dB.
    * With $\Delta I$ comparable to $\sigma_r$, $\rho\approx0.74$, so the bilateral **blurs** the disc boundary into a uniform band of moderate error (continuous ridge in the error map; crop B RMSE 5.7, max 30).
    * Kuwahara keeps a hard boundary but places it **wrongly** at isolated pixels: a few boundary pixels pick the "wrong-side" sub-window, and their error equals the full step height (crop B RMSE 6.2, max 44). This shows as the speckled ridge in Fig. 4.2 B/C and the jagged staircase along the arc.
    * Squared error penalises these rare large errors more than the bilateral's moderate band.
  * **Junction C** (ramp/disc, $\Delta I\approx83$). The bilateral blurs the ramp's top and right edges (max error 59). Kuwahara keeps them sharp but makes the disc arc jagged (max 47). Both have RMSE 6.4.
  * **Very low-contrast edge** (crop D, ramp start 66 vs 60, $\Delta I=6\ll\sigma$). Neither filter can see it. The bilateral acts almost like a Gaussian there and leaves a smooth mottle. Kuwahara leaves a blocky "painterly" mottle (squares of size ≈ $a+1$) — the artefact studied in 4.2.
* **Gaussian reference.** At $N=5,7$ the Gaussian's *global* PSNR beats both edge-preserving filters (32.00, 31.82 dB). It has the same footprint but far more denoising (VRF ≈ $1/(4\pi\sigma_s^2)$). Edges are only ~7 % of the image, so the 7–10 dB it loses there is outweighed. This is why edge-band PSNR is reported separately.
* **Ramp.** Over one sub-window the ramp changes by only $\approx0.155\,a$ levels, so Kuwahara's ramp "terracing" (≤ 0.5-level jumps at $N=7$) is far below the residual noise at $\sigma=20$. We did *not* observe visible false contours on the ramp at $N=7$ (Fig. 4.3 right).

---

## 4.2 Mitigating Kuwahara blockiness and complexity analysis

### 4.2a Mechanism: why the hard arg-min produces blockiness, not blur or ringing

Classical Kuwahara is a *selection* among four box filters:

$$
\hat f(p)=\sum_{k=1}^4 \mathbb 1[k=k^*(p)]\;m_k(p).
$$

1. **Within a selection region the output is smooth.** If neighbours $p$ and $p+e_x$ choose the same quadrant $k$, their windows differ by one column in and one column out. Hence $\operatorname{Var}[m_k(p+e_x)-m_k(p)]=2\sigma^2/(a+1)^3$ (with $n=(a+1)^2$): the output varies slowly, like a box filter.
2. **At a selection switch the output jumps.** If $p$ chooses NW and $p+e_x$ chooses NE, the two windows overlap in only one column ($a+1$ of $n$ pixels):

$$
\operatorname{Var}[m_{\rm NE}-m_{\rm NW}]=\frac{2\sigma^2 a}{(a+1)^3}
\quad\Rightarrow\quad
\frac{\text{jump at a switch}}{\text{step within a region}}\approx\sqrt{a}
$$

   This predicts 2.24 for $N=11$ and 2.65 for $N=15$; diagonal switches, which share only $p$, jump even more. **Measured** in the flat region, the mean $|\Delta|$ across switch pairs divided by the mean $|\Delta|$ elsewhere (switch-jump ratio $J$) is **2.53** ($N=11$) and **2.88** ($N=15$).
3. **The switch locations form blocks.** $\arg\min$ is a *discontinuous* function of the four variances. In flat regions the variances differ only by sampling noise, so tiny perturbations flip the choice.
   * The labels form random connected patches whose size scales with the window, because the variance fields are box-smoothed over $(a+1)^2$ pixels.
   * The windows are axis-aligned squares, so the patches and their borders follow horizontal and vertical lines.
   * The output is therefore a mosaic of smooth tiles separated by step discontinuities: blockiness (Fig. 4.4). At curved edges the same discrete switching shows as axis-aligned staircases (disc in Fig. 4.5).
4. **Not blur.** Each output is the mean of a sub-window that, near an edge, lies entirely on one side. Kuwahara never averages across the boundary — it *moves* it to the nearest switch location instead of smearing it.
5. **Not ringing.** The output is a convex combination with non-negative weights, so it can never over- or undershoot the local data range. Ringing (Gibbs) needs negative filter lobes or a band-limiting operation, and neither is present.

Larger $N$ means larger tiles ($\propto a$) and a jump-to-texture ratio growing like $\sqrt a$. This is why the blocks become objectionable at $N\ge 11$.

![mechanism](../outputs/P4/fig42_mechanism.png)
*Figure 4.4: flat background (true 60), $N=15$. Left: arg-min label map. Middle: classical vs soft output (display 35–85). Right: one row — the classical output (orange) jumps exactly at the dotted selection switches; the soft output (blue) is continuous.*

### 4.2b Modification: soft-Kuwahara (softmax variance weighting)

The hard arg-min is replaced by a softmax over negative variances (`C.soft_kuwahara`):

$$
\hat f(p)=\sum_{k=1}^4 w_k\,m_k,\qquad w_k=\frac{e^{-(v_k-v_{\min})/\tau}}{\sum_j e^{-(v_j-v_{\min})/\tau}},\qquad \tau=\kappa\,\sigma^2 .
$$

* **Why it removes blocks.** The output is now a *continuous* ($C^\infty$) function of the data, so it cannot jump at a switch. In flat regions the $v_k$ differ only by sampling noise, ≈ $\sigma^2\sqrt{2/n}$ (≈ 94 for $N=11$), which is below $\tau$, so the four windows are blended.
* **Why edges survive.** A window straddling a step with fraction $\phi$ on the far side carries extra variance $\phi(1-\phi)\Delta I^2$. For the rectangle this is up to 4900, giving a weight of $e^{-4900/200}\approx 10^{-11}$, so that window is excluded.
* **Limits.** $\tau\to0$ recovers classical Kuwahara; $\tau\to\infty$ gives the plain average of the four windows (a box filter).
* **Choice of κ.** We swept $\kappa\in\{0.02,0.05,0.1,0.2,0.5,1,2,5\}$ (Fig. 4.6; full table in `tables.md`). The pre-declared rule was: the **largest κ whose edge-band PSNR is not below classical at both $N=11$ and $N=15$**, so that de-blocking is not paid for with edge blur. This gives **κ = 0.5 (τ = 200)**. κ = 1 fails at $N=15$ (30.86 < 31.18 dB).

**Blockiness metrics.** All are computed on neighbour pairs inside the flat mask, so they measure artefacts only.
* $\mathrm{TV}_{\rm flat}$: mean |forward difference|, horizontal and vertical pooled.
* $\mathrm{nTV}=\mathrm{TV}_{\rm flat}/\mathrm{RMS}_{\rm flat}(\hat f-f)$: a scale-free roughness that separates "the residual is organised in jumps" from "there is simply less residual".
* **FED** (false-edge density): the fraction of pairs with $|\Delta|>T_N$, where $T_N = 3\sigma\sqrt2/(a+1)^{3/2}$ is 3× the std of a one-pixel step of a single sub-window mean. Any jump above $T_N$ is therefore produced by selection, not by averaging ($T_{11}=5.77$, $T_{15}=3.75$ levels).
* **$J$**: the switch-jump ratio of 4.2a ($J=1$ means no discontinuity at selection switches).

**Table 4.2** Before / after at identical window sizes (κ = 0.5, τ = 200).

| $N$ | filter | TV$_{\rm flat}$ | nTV | FED (%) | $J$ | PSNR | SSIM | edge-band PSNR | rect edge PSNR ($\Delta I$=140) | disc edge PSNR ($\Delta I$=40) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | classical | 2.229 | 0.653 | 7.35 | 2.53 | 36.64 | 0.8910 | 31.53 | 37.50 | 27.71 |
| 11 | soft | 0.929 | 0.447 | 0.01 | 1.07 | 40.11 | 0.9693 | 33.04 | 39.42 | 29.29 |
| 11 | **change** | **−58.3 %** | **−31.6 %** | **−99.9 %** | 2.53 → 1.07 | +3.47 dB | +0.0783 | +1.51 dB | +1.92 dB | +1.57 dB |
| 15 | classical | 1.497 | 0.589 | 8.37 | 2.88 | 38.30 | 0.9355 | 31.18 | 39.91 | 26.97 |
| 15 | soft | 0.576 | 0.389 | 0.00 | 1.04 | 41.16 | 0.9815 | 32.15 | 41.28 | 28.14 |
| 15 | **change** | **−61.5 %** | **−34.0 %** | **−100 %** | 2.88 → 1.04 | +2.87 dB | +0.0460 | +0.97 dB | +1.37 dB | +1.17 dB |

![before/after](../outputs/P4/fig42_before_after.png)
*Figure 4.5: before (classical) / after (soft, κ = 0.5) at $N=11$ and $N=15$, nearest-neighbour zoom. Row 2 is pure background (display 35–85).*

![kappa sweep](../outputs/P4/fig42_kappa_sweep.png)
*Figure 4.6: κ sweep. TV and FED relative to classical; change in PSNR / edge-band PSNR; $J$. Dotted: chosen κ.*

**Discussion.**
* **Blocks removed.** False edges in flat regions drop from 7–8 % of pairs to essentially zero, $J$ falls to ≈ 1.05, and the visible tiles and staircased disc boundary disappear (Fig. 4.5).
* **Fidelity improves.** Global PSNR rises by 2.9–3.5 dB, SSIM rises, and the edge band also improves (+1.0 to +1.5 dB).
* **Fairness check.** Soft-Kuwahara also denoises more (VRF 0.0108 vs 0.0292 at $N=11$), so part of the TV drop is simply less residual noise. Two results show the de-blocking is real and not just stronger smoothing:
  * nTV, which normalises out the residual amplitude, still drops by ≈ 32–34 %.
  * At roughly equal flat-region VRF, soft $N=11$ with κ = 0.2 (VRF 0.0139) is far less blocky than classical $N=15$ (VRF 0.0162): FED 0.17 % vs 8.37 %, $J$ 1.16 vs 2.88, with a better edge band (33.33 vs 31.18 dB).
* **Limitation.** On the low-contrast disc edge ($\Delta I=40=2\sigma$) a straddling window's extra variance is only ≈ $\Delta I^2/4=400=2\tau$, so it keeps a weight of ≈ $e^{-2}$. The soft output therefore **visibly softens** that boundary over 2–3 px (Fig. 4.5, row 3). Its disc-edge PSNR is still higher than classical (+1.2 to +1.6 dB), because it removes classical's wrong-side pixels. Larger κ makes this worse (edge-band PSNR −5 to −7 dB at κ = 5). τ should scale with $\sigma^2$ and stay well below $\Delta I_{\min}^2/4$.

### 4.2c Per-pixel complexity

Notation: $n=(a+1)^2$ is the sub-window size; $K=(2r+1)^2$ is the bilateral window ($r=\lceil3\sigma_s\rceil$). Counts are per output pixel; additions include subtractions, multiplications include divisions.

| filter | additions | multiplications | exp | comparisons |
|---|---|---|---|---|
| Kuwahara, direct sums | $4(2n-1)$ | $4(n+3)$ | 0 | 3 |
| Kuwahara, integral images | 32 | 13 | 0 | 3 |
| Soft-Kuwahara (integral images) | 42 | 22 | **4** | 3 |
| Bilateral (direct) | $3K$ | $4K+1$ | $K$ | 0 |

Derivations:
* **Direct Kuwahara, per window:** $\sum g$ ($n-1$ adds); $\sum g^2$ ($n$ mults, $n-1$ adds); $m=\Sigma/n$, $\overline{g^2}=\Sigma_2/n$, $m^2$ (3 mults); $v=\overline{g^2}-m^2$ (1 add). Then a 3-comparison arg-min.
* **Integral-image Kuwahara:** $g^2$ (1 mult); two 2-D cumulative sums (2 adds each); per window, two box sums (3 adds each), 3 mults and 1 subtraction. The total is independent of $N$.
* **Soft-Kuwahara**, in addition: $v_{\min}$ (3 comparisons), $v_k-v_{\min}$ (4 adds), ×1/τ (4 mults), 4 exps, $\sum w_km_k$ (4 mults, 3 adds), $\sum w_k$ (3 adds), 1 division.
* **Bilateral, per neighbour:** difference $g_q-g_p$, square, scale by $1/2\sigma_r^2$, **exp**, $w_s\cdot w_r$ ($w_s$ precomputed), $w\cdot g_q$, two accumulations — i.e. 3 adds + 4 mults + 1 exp; plus one final division.

**Table 4.3** Counts for the parameters used here, and measured time (512×512, NumPy, best of 3–5 runs).

| filter | $N$ | additions | multiplications | exp | comparisons | flop-equiv. (exp ≈ 20) | time (ms) | ns / pixel |
|---|---|---|---|---|---|---|---|---|
| Kuwahara, direct sums | 7 | 124 | 76 | 0 | 3 | 203 | 146.8 | 560 |
| Kuwahara, direct sums | 11 | 284 | 156 | 0 | 3 | 443 | 245.2 | 935 |
| Kuwahara, integral images | 7 | 32 | 13 | 0 | 3 | 48 | 79.9 | 305 |
| Kuwahara, integral images | 11 | 32 | 13 | 0 | 3 | 48 | 75.5 | 288 |
| Soft-Kuwahara (κ = 0.5) | 11 | 42 | 22 | 4 | 3 | 147 | 100.4 | 383 |
| Bilateral ($\sigma_s$=1.87, $r$=6, $K$=169) | 7 | 507 | 677 | 169 | 0 | 4564 | 1441.6 | 5499 |
| Bilateral ($\sigma_s$=3.03, $r$=10, $K$=441) | 11 | 1323 | 1765 | 441 | 0 | 11908 | 3566.5 | 13605 |

(Timings vary by about ±15 % between runs on this laptop; the values above come from the run that produced `tables.md`.)

**The bilateral filter is by far the most expensive per pixel.**
* At matched strength it costs $O(\sigma_s^2)$ operations, including **one exponential per neighbour** (169 or 441 per pixel). Kuwahara needs none and soft-Kuwahara needs 4.
* Measured, it is **18× slower** than integral-image Kuwahara at $N=7$ and **47× slower** at $N=11$. Its cost grows with the window, while integral-image Kuwahara stays flat (305 → 288 ns/px) and direct-sum Kuwahara grows with $n$ (560 → 935 ns/px).
* **Root cause:** the range kernel $w_r(g_p-g_q)$ depends on the *centre value* $g_p$. The kernel is different at every pixel, so the filter is neither shift-invariant nor separable, and it cannot use integral images, running sums or the FFT. Kuwahara's statistics (box sums of $g$ and $g^2$) are shift-invariant linear filters, which integral images reduce to O(1).
* Fast bilateral schemes exist (bilateral grid, intensity-quantised piecewise-linear, permutohedral lattice), but all of them approximate the range kernel. A lookup table for $e^{-x}$ would remove the exps, but the input here is unclipped float noise, so the table would need quantisation.
* Soft-Kuwahara adds ≈ 3× the flop-equivalent of classical integral Kuwahara (4 exps), yet in NumPy it is only 1.3× slower: both are dominated by memory passes.

---

## 4.3 Quantitative breakdown analysis of bilateral filtering

### 4.3a Synthetic step-edge generator and protocol

```python
def make_step(H=128, W=128, I1=100.0, dI=50.0, sigma=0.0, seed=None):
    f = np.full((H, W), float(I1)); f[:, W // 2:] += dI          # I1 | I2 = I1 + dI, boundary between cols 63|64
    return f, f + np.random.default_rng(seed).normal(0.0, sigma, (H, W))   # (clean, noisy), not clipped
```

**Sweep.**
* $\Delta I=50$, $I_1=100$, bilateral $\sigma_s=2$ ($r=6$).
* $\mathrm{NCR}=\sigma_{\rm noise}/|\Delta I|$ on **40 log-spaced values from 0.02 to 2** ($\sigma_{\rm noise}=1\ldots100$).
* **8 seeds per NCR**, with a **fresh noisy image for every (NCR, seed)** (seed $=10000+100i+s$). No single noisy image is reused.
* Images are not clipped, so large-σ noise is not distorted.

**Two range-kernel protocols.**
* **P1 (primary):** $\sigma_r = 2\,\sigma_{\rm noise}$, the usual denoising rule of thumb (σr tuned to the noise).
* **P2 (secondary):** $\sigma_r = 25 = 0.5\,\Delta I$, fixed, as if the user had tuned it for the edge.

**Edge-preservation metric.** The row-averaged boundary contrast ($c=W/2$) is

$$
C(\hat f)=\frac1H\sum_{y}\Big[\tfrac12(\hat f_{y,c}+\hat f_{y,c+1})-\tfrac12(\hat f_{y,c-2}+\hat f_{y,c-1})\Big].
$$

Averaging over 128 rows cancels the zero-mean noise, so $C$ measures the *systematic* edge contrast that survives filtering.
* Raw retention is $100\,C/\Delta I$. A perfect step gives $C=\Delta I$; a linear Gaussian with the same $\sigma_s$ and radius gives $C_G=18.79$, i.e. 37.6 %.
* **Normalised retention** puts 100 % at a perfect step and 0 % at linear smoothing across the boundary:

$$
R(\mathrm{NCR})=100\,\frac{C-C_G}{\Delta I-C_G}\ .
$$

* **$\mathrm{NCR}^*$** is defined as the NCR where $R$ crosses **50 %**, midway between the edge-preserving regime and the linear-smoothing regime. It is found by linear interpolation in $\log$ NCR.
* Raw 50 % is not used because it lies only 12 points above the Gaussian floor, and the P1 curve plateaus at ≈ 50–55 % raw. Its raw-50 % crossing (NCR ≈ 1.53) is therefore set by noise, not by the transition.
* **Secondary metric:** edge-band PSNR on the 6 columns at the step. $C$ alone cannot tell whether the filter denoised at all (the unfiltered input has $C\approx\Delta I$).

### 4.3b Results

![NCR curve](../outputs/P4/fig43_ncr_curve.png)
*Figure 4.7: (a) normalised edge retention vs NCR, measured (mean of 8 seeds, ±2 s.e. band) and mean-field theory (dashed), with $\mathrm{NCR}^*$ marked; (b) raw retention with the linear-Gaussian level; (c) edge-band PSNR; (d) predicted range-kernel discrimination $\rho$ (dotted: $\rho=1/2$).*

![examples](../outputs/P4/fig43_examples.png)
*Figure 4.8: P1 examples below, at and above $\mathrm{NCR}^*$, with the row-averaged profile against the clean step and the linear Gaussian.*

**Table 4.4** Selected NCRs (P1: $\sigma_r=2\sigma$; P2: $\sigma_r=25$).

| NCR | $\sigma$ | P1 raw % | P1 $R$ % | P1 $\rho$ | P2 raw % | P2 $R$ % | P2 $\rho$ | edge PSNR input | edge PSNR P1 | edge PSNR P2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.020 | 1.0 | 100.1 | 100.1 | 0.000 | 88.0 | 80.7 | 0.136 | 48.07 | 58.64 | 39.58 |
| 0.118 | 5.9 | 99.6 | 99.3 | 0.002 | 86.3 | 78.0 | 0.165 | 32.70 | 42.99 | 37.00 |
| 0.168 | 8.4 | 96.2 | 94.0 | 0.051 | 85.4 | 76.7 | 0.195 | 29.60 | 37.27 | 34.95 |
| 0.239 | 11.9 | 85.0 | 75.9 | 0.232 | 83.5 | 73.5 | 0.253 | 26.48 | 31.93 | 31.85 |
| 0.340 | 17.0 | 70.3 | 52.5 | 0.487 | 80.2 | 68.4 | 0.354 | 23.45 | 28.46 | 27.97 |
| 0.485 | 24.2 | 63.2 | 41.1 | 0.702 | 84.0 | 74.4 | 0.499 | 20.59 | 26.74 | 24.12 |
| 0.691 | 34.6 | 56.5 | 30.3 | 0.840 | 86.4 | 78.2 | 0.660 | 17.27 | 24.72 | 19.43 |
| 0.985 | 49.2 | 51.9 | 22.9 | 0.918 | 88.5 | 81.6 | 0.796 | 14.30 | 23.11 | 15.54 |
| 2.000 | 100.0 | 49.8 | 19.6 | 0.979 | 92.6 | 88.2 | 0.941 | 8.18 | 18.71 | 8.47 |

**Table 4.5** Critical noise-to-contrast ratio.

| protocol | **measured $\mathrm{NCR}^*$** ($R$=50 %, pooled curve) | per-seed $\mathrm{NCR}^*$ (mean ± sd) | predicted, $\rho=\tfrac12$ (closed form) | predicted, mean-field $R$=50 % |
|---|---|---|---|---|
| **P1** ($\sigma_r=2\sigma$) | **0.380** ($\sigma\approx19$) | 0.367 ± 0.029 (8/8 seeds cross) | **0.347** | 0.303 |
| P2 ($\sigma_r=25$) | no crossing (min $R$ = 68.4 % at NCR 0.34) | only 3/8 seeds cross, spuriously, at NCR ≈ 1.7 | 0.485 | 0.393 |

**Primary protocol (P1).** The behaviour has three regimes:
1. **Perfect preservation** ($R\ge99\%$) up to NCR ≈ 0.12.
2. **A sharp transition**: $R$ = 94 % at 0.17, 76 % at 0.24, 52.5 % at 0.34, crossing 50 % at **$\mathrm{NCR}^*=0.380$** (per seed 0.367 ± 0.029). For $\Delta I=50$ this is $\sigma_{\rm noise}\approx 19$.
3. **Smoothing across the boundary**: $R$ = 23–30 % for NCR 0.7–1, approaching the linear-Gaussian behaviour.

Even far past breakdown the bilateral still denoises: its edge-band PSNR stays 7–10 dB above the input for NCR ≥ 0.7. What it loses is the edge, which is smoothed almost like a Gaussian blur (Fig. 4.8, right).

**Secondary protocol (P2) — an unexpected result.**
* With fixed $\sigma_r=25$, $R$ starts at only 81 %, because $e^{-\Delta I^2/2\sigma_r^2}=e^{-2}$ already leaks weight across the edge.
* $R$ dips to 68 % at NCR ≈ 0.34 and then **rises again towards 90 %**, never crossing 50 %.
* This is *not* better edge preservation. Once $\sigma\gg\sigma_r$, almost every neighbour gets negligible range weight, because same-side differences already have std $\sqrt2\sigma\gg\sigma_r$. The filter returns ≈ the noisy centre pixel, i.e. it stops smoothing altogether. Panel (c) confirms this: the P2 edge-band PSNR collapses onto the noisy input's (8.47 vs 8.18 dB at NCR = 2).
* The failure mode with fixed $\sigma_r$ is therefore "no denoising" rather than "edge blurred". In both protocols the filter can no longer *both* denoise *and* keep the edge once NCR ≳ 0.35–0.5.

### 4.3c Mathematical explanation of the breakdown

The observed range difference between the centre $p$ and a neighbour $q$ is $g_q-g_p = (f_q-f_p)+\varepsilon$, with $\varepsilon=n_q-n_p\sim\mathcal N(0,2\sigma^2)$. Averaging the range kernel over the noise uses the Gaussian identity $E\big[e^{-X^2/2s^2}\big]=\frac{s}{\sqrt{s^2+\tau^2}}e^{-\mu^2/2(s^2+\tau^2)}$ for $X\sim\mathcal N(\mu,\tau^2)$:

$$
\underbrace{E[w_r]_{\text{same side}}}_{f_q=f_p}=\frac{\sigma_r}{\sqrt{\sigma_r^2+2\sigma^2}},\qquad
\underbrace{E[w_r]_{\text{across}}}_{|f_q-f_p|=\Delta I}=\frac{\sigma_r}{\sqrt{\sigma_r^2+2\sigma^2}}\;\exp\!\Big(-\frac{\Delta I^2}{2(\sigma_r^2+2\sigma^2)}\Big).
$$

The range kernel's discrimination between the two sides is therefore

$$
\rho=\frac{E[w_r]_{\rm across}}{E[w_r]_{\rm same}}=\exp\!\Big(-\frac{\Delta I^2}{2(\sigma_r^2+2\sigma^2)}\Big)
\;\overset{\sigma_r=k\sigma}{=}\;\exp\!\Big(-\frac{1}{2(k^2+2)\,\mathrm{NCR}^2}\Big).
$$

* **Noise widens the kernel.** The noise adds $2\sigma^2$ to the kernel's effective width, because the kernel is applied to a *difference of two noisy pixels*. It can separate $\Delta I$ from noise only when $\Delta I^2\gg 2(\sigma_r^2+2\sigma^2)$.
* **Collapse near NCR = 1.** As $\sigma\to\Delta I$ (NCR → 1), $\rho\to e^{-1/12}=0.92$ for $k=2$. Cross-edge neighbours then receive 92 % of the weight of same-side neighbours, and the bilateral collapses into the spatial Gaussian $w_s$, averaging across the edge.
* **NCR is the right control variable.** Under P1, $\rho$ depends **only on NCR**.
* **Predicted threshold.** Setting $\rho=\tfrac12$ (cross-edge pixels count half) gives

$$
\mathrm{NCR}^*_{\rho=1/2}=\frac{1}{\sqrt{2(k^2+2)\ln 2}}=\frac{1}{\sqrt{12\ln2}}=0.347\quad(k=2),
$$

  within 9 % of the measured 0.380. For P2, $\rho=\tfrac12$ gives $\mathrm{NCR}=\sqrt{(1/\ln2-2(\sigma_r/\Delta I)^2)/4}=0.485$.
* **Mean-field model.** Substituting the expected weights (same side $c=\sigma_r/\sqrt{\sigma_r^2+2\sigma^2}$, across $c\rho$, centre 1) into the bilateral sum gives the dashed curves of Fig. 4.7a.
  * It captures the shape and location of the transition (predicted 0.303).
  * It *under-predicts* retention past the transition: slightly for P1, strongly for P2 at high NCR. The reason is that it ignores the weight–value correlation. The range kernel selects neighbours whose *noisy* value is close to the noisy centre $g_p$, so $E[\hat f]$ is pulled towards $g_p$, i.e. towards the centre's own side. This is the same selection effect that raised Kuwahara's VRF in 4.1a.
  * When $\sigma\gg\sigma_r$ (P2) this effect dominates: the output ≈ $g_p$, retention returns towards 100 %, and the filter stops denoising.

**Why no choice of $\sigma_r$ escapes the breakdown.**
* Denoising needs the same-side weight $\sigma_r/\sqrt{\sigma_r^2+2\sigma^2}$ to be sizeable, i.e. $\sigma_r\gtrsim\sqrt2\,\sigma$.
* Edge preservation needs $\rho\ll1$, i.e. $\Delta I^2\gg 2(\sigma_r^2+2\sigma^2)\gtrsim 8\sigma^2$.
* Both hold only if $\Delta I\gg 2\sqrt2\,\sigma$, i.e. NCR ≪ 0.35.
* Beyond that point, the two intensity distributions $\mathcal N(I_1,\sigma^2)$ and $\mathcal N(I_2,\sigma^2)$ overlap so strongly that a single pixel's side cannot be inferred from its value. Even the Bayes classifier misassigns $\Phi(-\Delta I/2\sigma)$ of pixels (31 % at NCR = 1). No kernel of a single pixel difference can tell a true step from noise.
* The filter must then either average across the edge (P1) or stop averaging (P2) — which is the measured transition at $\mathrm{NCR}^*\approx0.35$–$0.38$.
