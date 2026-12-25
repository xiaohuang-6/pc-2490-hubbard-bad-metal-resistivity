# PC-002490: Exact Kubo Sum Rules, Annealed-Twist Kohn Identity, Full-vs.-Bubble Vertex Decomposition, and Forensic Audit of a Finite-Cluster TPQ Optical-Conductivity Dataset (Partial Result)

## Scope and Honest Claim Boundary

This document establishes a **rigorous partial result** and **complete forensic audit** for **PC-002490** (*Vertex-corrected resistivity of the 2D Hubbard model in the intermediate-temperature bad-metal regime*, `condensed_matter`, `research_frontier`). It does **not** solve the infinite-lattice ($L \to \infty$) thermodynamic-limit open problem across all $(U/t, T, n)$, nor does it extract an uncontrolled bulk $\rho_{\mathrm{dc}}(T)$ by taking $\eta \to 0^+$ on finite-cluster data dominated by a ballistic Drude weight.

Instead, we prove and verify:
1. **Theorem 1** — Exact finite-cluster Kubo formula, $f$-sum rule, infinite-temperature rational moments $(M_0, M_2)$, exact **annealed-twist Kohn–$f$-sum–plateau identity** ($\overline{\beta C_\infty}_Z = 2\overline{D_c}_Z = L^{-1}\overline{\langle -K_x\rangle}_Z - \overline{f_{\mathrm{reg}}}_Z$), quenched counterpart with persistent flux-current term $L^{-1}\beta\overline{\langle J_x\rangle^2}_q$, and exact $U=0$ vertex-vanishing theorem.
2. **Theorem 2** — Exact full-vs.-single-particle-bubble decomposition and quantitative **vertex corrections** $\Delta\sigma_{xx}(\omega, T) = \sigma^{\mathrm{full}}_{xx} - \sigma^{\mathrm{bubble}}_{xx}$ in the **same grand-canonical ensemble** across both the **`4x2` open-$y$ ladder** ($U \in \{0,4,8\}$, $n \in \{1.00, 0.75\}$, $\beta \in \{0.5,1,2,4\}$, 8-point midpoint twist average, `src/run_4x2_gc.py`) and the **`3x3` periodic 2D torus** (all 100 Fock sectors / $262{,}144$ states at $(\pi/6, \pi/6)$, $U \in \{0,4,8\}$, $n \in \{1.000, 8/9, 7/9\}$, $\beta \in \{0.5,1,2,4\}$, `src/run_3x3_gc.py`), both verified at $U=0$ (`ratio = 1.000000`). We also report the canonical `3x3` `s4`–`s7` diagnostics separately (`src/compute_3x3_ed.py`) with their exact $U=0$ mixed-ensemble control, showing why pairing canonical full states with GC Fermi functions must **not** be interpreted as pure vertex corrections.
3. **Theorem 3** — Real-time Fourier windowing, positivity, aliasing, and short-time curvature bounds for $M=80, \Delta t=0.25, T_{\max}=20, \omega_N = 4\pi$: Fejér–Korovkin (Jackson) positivity vs. Hann sidelobes (`-0.026707`), TPQ cross-term negativity inside the `U=8` Mott gap, Nyquist aliasing (`0.012%–0.078%` at $U=4$ vs. **`0.74%–2.14%`** at $U=8$), and $\Delta t = 0.25$ truncation bias on $M_2$ (up to `-32.4%` FD4 bias at $U=8, \beta=4$).
4. **Theorem 4** — Complete forensic audit of the original solver `data/solve.py.gz` and all 8 archived HPC shards (`data/results_0.json.gz`–`data/results_7.json.gz`, `2,048` samples, `8,218,897` raw bytes, `3,258,614` gzip bytes): bit-exact replay (`0.00e+00`), Peierls finite-difference and open-$y$ gauge checks, `expm_multiply` accuracy (`8.84e-14`), exact `16/16` `4x2` HPC-vs.-ED agreement (`|z| <= 1.90`), discovery and exact ED explanation of Shard 4 (`3x3, U=4, (4,4), \beta=4`) `ESS = 11.39/64` collapse (`2.11992 t` interacting swing, `483.8x` exact $Z(\boldsymbol{\alpha})$ ratio), and enhanced replacement solver `data/solve_fixed.py.gz`.

Units throughout: $t = 1$, $a = 1$, $\hbar = e = 1$, $k_B = 1$, $\beta = 1/T$. Note that in these units the Mott–Ioffe–Regel scale is $\rho_{\mathrm{MIR}} \sim \mathcal{O}(1)$–$2\pi$ (cf. Vučičević et al. PRL 123, 036601, 2019 note $\rho_{\mathrm{MIR}} \sim 3$ in units $D=4t, \hbar=e=a=1$).

---

## 1. Model and Original Solver Audit

The archived solver `data/solve.py.gz` simulates the single-band repulsive Hubbard model ($t=1, t'=0, V=0$) on finite clusters of size $L = X \times Y$ with twisted Peierls phase $\boldsymbol{\alpha} = (a_x, a_y)$ drawn uniformly from $[-\pi/X, \pi/X] \times [-\pi/Y, \pi/Y]$ per sample:
$$H(\boldsymbol{\alpha}) = -t \sum_{\mathbf{r},\sigma} \left(e^{ia_x} c^\dagger_{\mathbf{r}+\hat{x},\sigma} c_{\mathbf{r},\sigma} + \text{h.c.}\right) - t \sum_{\langle \mathbf{r},\mathbf{r}+\hat{y}\rangle,\sigma} \left(e^{ia_y} c^\dagger_{\mathbf{r}+\hat{y},\sigma} c_{\mathbf{r},\sigma} + \text{h.c.}\right) + U \sum_{\mathbf{r}} n_{\mathbf{r}\uparrow} n_{\mathbf{r}\downarrow}.$$

Crucial geometry and sector details of the 8 shards:
| Shards | Cluster | $y$-BC | $U$ | $(N_\uparrow, N_\downarrow)$ | Filling $n$ | $S_z$ | Dim $N$ |
|---|---|---|---:|---|---:|---:|---:|
| `0` | `4x2` | **open** | 4 | `(4, 4)` | `1.000` | `0` | `4,900` |
| `1` | `4x2` | **open** | 4 | `(3, 3)` | `0.750` | `0` | `3,136` |
| `2` | `4x2` | **open** | 8 | `(4, 4)` | `1.000` | `0` | `4,900` |
| `3` | `4x2` | **open** | 8 | `(3, 3)` | `0.750` | `0` | `3,136` |
| `4` | `3x3` | periodic | 4 | `(4, 4)` | `0.889` | `0` | `15,876` |
| `5` | `3x3` | periodic | 4 | `(4, 3)` | `0.778` | **`+1/2`** | `10,584` |
| `6` | `3x3` | periodic | 8 | `(4, 4)` | `0.889` | `0` | `15,876` |
| `7` | `3x3` | periodic | 8 | `(4, 3)` | `0.778` | **`+1/2`** | `10,584` |

Each shard draws `256` independent samples (`64` per $\beta \in \{0.5, 1.0, 2.0, 4.0\}$) using `default_rng([2490, task, j])`, constructs a normalized random-state thermal vector $|\psi_j\rangle = e^{-\beta H/2}|v_j\rangle / \|e^{-\beta H/2}|v_j\rangle\|$ with `logweight` $= \log\langle v_j | e^{-\beta H} | v_j\rangle$, and propagates $C_j(t_k) = \langle \psi_j | J_x(t_k) J_x(0) | \psi_j\rangle / L$ at $t_k = 0.25 k$ ($k=0,\dots,80$, $T_{\max}=20$).

**Line-by-line operator and propagation verification:**
- **Peierls derivative & diamagnetic term:** Central finite differences at $\epsilon = 10^{-4}$ on `4x2 (3,3) U=8` yield $\|\partial_{a_x} H - J_x\|_F = 2.73\times 10^{-7}$ and $\|\partial_{a_x}^2 H + K_x\|_F = 1.32\times 10^{-6}$ (matching $\mathcal{O}(\epsilon^2)\|H\|_F$ truncation and roundoff).
- **Open-$y$ gauge invariance on `4x2`:** Under $G = \exp(i a_y \sum_i y_i n_i)$, $\|G H(a_x,0) G^\dagger - H(a_x, 1.23)\|_F = 5.11\times 10^{-14}$ and $\|G J_x(a_x,0) G^\dagger - J_x(a_x, 1.23)\|_F = 1.53\times 10^{-14}$, proving $a_y$ is pure gauge on all `4x2` shards.
- **Bit-exact replay:** Re-running sample `j=0` on Shards 0, 1, 2, 3, and 4 reproduces `ax`, `logweight`, and all `81` complex values of $C(t_k)$ with error `0.00e+00`.
- **Matrix-exponential accuracy:** Comparing `scipy.sparse.linalg.expm_multiply` against symmetry-blocked `eigh` on `4x2 (3,3) U=8, \beta=4, a_x=0.23` gives imaginary-time relative error `1.74e-14`, real-time $\max_{t\in[0,20]} |\Delta C(t)| = 8.84\times 10^{-14}$, and $\max_t |\|\psi(t)\|-1| = 1.59\times 10^{-14}$.
- **Scientific omissions relative to PC-002490 (remedied separately by `data/solve_fixed.py.gz` and `src/*.py`):** `solve.py` has **no operator, fermion-sign, or propagation bug**, but omits (i) $\langle K_x\rangle/L$ (f-sum rule), (ii) $\langle J_x\rangle/L$ (connected vs. raw Drude separation), (iii) any single-particle Green's function or current bubble (cannot isolate vertex corrections), (iv) Drude-vs.-regular separation, (v) deterministic twist quadrature (leading to random-twist `ESS` collapse on Shard 4), (vi) fine $\Delta t$ (causing `1%–2%` Nyquist aliasing and `23%–32%` $M_2$ FD4 bias at $U=8$), and (vii) spin-balance warnings on odd-$L$ `(4,3)` shards. The archived TPQ script `data/solve_fixed.py.gz` remedies (i), (ii), (v), (vi), and (vii); it does **not** compute the single-particle current bubble or implement any `--exact-bubble` flag. Exact full-vs.-bubble vertex decompositions are implemented separately in `src/run_4x2_gc.py` and `src/run_3x3_gc.py`.

---

## 2. Theorem 1: Exact Kubo Formula, Sum Rules, Rational Moments, and Annealed-Twist Kohn Identity

### Statement and Proof

Let $H(a_x)$ be smooth and periodic in $a_x$ with period $2\pi/X$, $J_x = \partial_{a_x} H$, $K_x = -\partial_{a_x}^2 H$ (exact for nearest-neighbor hopping with $a \in \{0,1\}$), and let $\{|n\rangle, E_n\}$ be an eigenbasis of $H(a_x)$ with Boltzmann probabilities $p_n = e^{-\beta E_n}/Z(a_x)$.

1. **Kubo formula and KMS identity.** For $C_{\mathrm{raw}}(t) = L^{-1}\langle J_x(t) J_x(0)\rangle = C_\infty + C_{\mathrm{reg}}(t)$, where $C_\infty = L^{-1}\sum_{E_n = E_m} p_n |J_{nm}|^2$ is the degenerate (diagonal) long-time plateau, the spectral function $S(\omega) = \int_{-\infty}^\infty dt\, e^{i\omega t} C(t)$ obeys KMS detailed balance $S(-\omega) = e^{-\beta\omega} S(\omega)$, and (matching Eqs. (5)–(6) of Pham & Khatami, `arXiv:2602.03771v1`):
   $$\mathrm{Re}\,\sigma_{xx}(\omega) = 2\pi D_{\mathrm{iso}} \delta(\omega) + \mathrm{Re}\,\sigma_{\mathrm{reg}}(\omega), \qquad D_{\mathrm{iso}} = \frac{\beta}{2} C_\infty,$$
   $$\mathrm{Re}\,\sigma_{\mathrm{reg}}(\omega) = \frac{1 - e^{-\beta\omega}}{2\omega} S_{\mathrm{reg}}(\omega) = \frac{2\tanh(\beta\omega/2)}{\omega} \int_0^\infty dt\,\cos(\omega t)\,\mathrm{Re}\,C_{\mathrm{reg}}(t) = \frac{\pi}{L} \sum_{E_n \neq E_m} \frac{p_n - p_m}{E_m - E_n} |J_{nm}|^2 \delta(\omega - (E_m - E_n)).$$
   Defining the dimensionless $f$-sum weights $f_{\mathrm{reg}} = L^{-1}\sum_{E_n \neq E_m} \frac{p_n - p_m}{E_m - E_n} |J_{nm}|^2$ and $D_{\mathrm{raw}} = \beta C_\infty = 2 D_{\mathrm{iso}}$, we have $\pi^{-1}\int_{-\infty}^\infty \mathrm{Re}\,\sigma_{\mathrm{raw}}(\omega)\,d\omega = D_{\mathrm{raw}} + f_{\mathrm{reg}}$.

2. **Exact single-twist vs. annealed-twist Kohn–$f$-sum–plateau identity.** Differentiating $Z(a_x) = \sum_n e^{-\beta E_n(a_x)}$ twice gives
   $$Z'(a_x) = -\beta Z \langle J_x\rangle, \qquad Z''(a_x) = \sum_n e^{-\beta E_n}\left[-\beta E_n''(a_x) + \beta^2 (E_n'(a_x))^2\right].$$
   By Hellmann–Feynman perturbation theory, $E_n''(a_x) = \langle n|-K_x|n\rangle - 2\sum_{E_m \neq E_n} |J_{nm}|^2 / (E_m - E_n)$, so averaging against $p_n$ yields
   $$\frac{1}{L}\langle E_n''\rangle = \frac{1}{L}\langle -K_x\rangle - f_{\mathrm{reg}} = 2 D_{\mathrm{Drude}}(a_x)$$
   (the isolated/adiabatic charge stiffness of Scalapino, White, & Zhang, *Phys. Rev. B* **47**, 7995 (1993)). At a **single** twist, $D_{\mathrm{raw}}(a_x) - 2 D_{\mathrm{Drude}}(a_x) = (\beta L)^{-1} Z''(a_x)/Z(a_x) \neq 0$ in general. However, since $Z(a_x)$ is strictly periodic with period $2\pi/X$, $\int_{-\pi/X}^{\pi/X} Z''(a_x)\,da_x = 0$. Therefore, under the **annealed ($Z$-weighted) twist average** $\overline{O}_Z = \frac{\int Z(\boldsymbol{\alpha}) O(\boldsymbol{\alpha})\,d\boldsymbol{\alpha}}{\int Z(\boldsymbol{\alpha})\,d\boldsymbol{\alpha}}$ — which is **precisely** what `solve.py` estimates by weighting random-vector samples with `exp(logweight - max logweight)` because $\mathbb{E}_{|v\rangle}[\langle v|e^{-\beta H}|v\rangle \langle \psi|O|\psi\rangle] = N^{-1}\mathrm{Tr}[e^{-\beta H} O]$ — we obtain the **exact identity**
   $$\overline{\beta C_\infty}_Z = 2\overline{D_{\mathrm{Drude}}}_Z = \frac{1}{L}\overline{\langle -K_x\rangle}_Z - \overline{f_{\mathrm{reg}}}_Z.$$
   By contrast, integrating $\partial_{a_x}^2 F = -L^{-1}\beta^{-1}\partial_{a_x}^2 \log Z = 0$ yields the **quenched** identity
   $$\overline{\beta C_\infty}_q = \frac{1}{L}\overline{\langle -K_x\rangle}_q - \overline{f_{\mathrm{reg}}}_q + \frac{\beta}{L}\overline{\langle J_x\rangle^2}_q,$$
   retaining a non-negative persistent equilibrium-current contribution $\frac{\beta}{L}\overline{\langle J_x\rangle^2}_q \ge 0$. $\square$

3. **Exact infinite-temperature rational moments.** In any fixed $(N_\uparrow, N_\downarrow)$ sector with $L = X Y$ ($X \ge 3$, open or periodic $y$), all $L$ oriented $x$-bonds are distinct and $[J_x, K] = 0$ (uniform nearest-neighbor hopping on periodic $x$ with identical $x$-bonds across rows). Tracing uniformly over the $\binom{L}{N_\uparrow}\binom{L}{N_\downarrow}$ basis states gives the hypergeometric correlations $\langle n_{i\sigma}(1-n_{k\sigma})\rangle_0 = \frac{N_\sigma(L-N_\sigma)}{L(L-1)}$, whence:
   $$M_{0,\beta=0} = C(0)\big|_{\beta=0} = \frac{2 t^2}{L(L-1)}\left[N_\uparrow(L-N_\uparrow) + N_\downarrow(L-N_\downarrow)\right], \qquad M_{2,\beta=0} = -\ddot{C}(0)\big|_{\beta=0} = \frac{8 U^2 t^2 N_\uparrow(L-N_\uparrow) N_\downarrow(L-N_\downarrow)}{L^2(L-1)^2}.$$
   Evaluating in exact rational arithmetic gives:
   - `4x2 (4,4)`: $M_0 = 8/7 \approx 1.142857$, $M_2/U^2 = 32/49$ (`10.448980` at $U=4$; direct Frobenius check error `0.0`).
   - `4x2 (3,3)`: $M_0 = 15/14 \approx 1.071429$, $M_2/U^2 = 225/392$ (`36.734694` at $U=8$; direct Frobenius check error `7.11e-15`).
   - `3x3 (4,4)`: $M_0 = 10/9 \approx 1.111111$, $M_2/U^2 = 50/81$.
   - `3x3 (4,3)`: $M_0 = 19/18 \approx 1.055556$, $M_2/U^2 = 5/9$.
   Notice the exact canonical finite-size enhancement $L/(L-1)$ relative to grand-canonical $M_0^{\mathrm{GC}} = 2t^2[n_\uparrow(1-n_\uparrow)+n_\downarrow(1-n_\downarrow)]$ (`+14.3%` on $L=8$, `+12.5%` on $L=9$).

4. **Exact $U=0$ vertex-vanishing theorem.** For non-interacting fermions in the grand-canonical ensemble at any finite cluster, twist $\boldsymbol{\alpha}$, chemical potential $\mu$, and $\beta$, $J_x = \sum_{\mathbf{k},\sigma} v_{x,\mathbf{k}}(\boldsymbol{\alpha}) n_{\mathbf{k}\sigma}$ commutes with $H$, $A_{\mathbf{k}\sigma}(\nu) = \delta(\nu - \xi_{\mathbf{k}}(\boldsymbol{\alpha}))$, and the connected linear-response Drude weight equals the bubble identically:
   $$D_{\mathrm{conn}}(\boldsymbol{\alpha}) = \beta(C_\infty - L^{-1}\langle J_x\rangle^2) = \frac{\beta}{L}\sum_{\mathbf{k},\sigma} v_{x,\mathbf{k}}^2 f(\xi_{\mathbf{k}})(1 - f(\xi_{\mathbf{k}})) = D_{\mathrm{bubble}}(\boldsymbol{\alpha}), \qquad \sigma_{\mathrm{reg}}^{\mathrm{full}} \equiv \sigma_{\mathrm{reg}}^{\mathrm{bubble}} \equiv 0.$$

### Verification of Theorem 1 (`4x2` Canonical ED, 16-pt Midpoint Twist Rule)

| Shard | $U$ | $(N_\uparrow,N_\downarrow)$ | $\beta$ | $\langle -K_x\rangle_Z/L$ | $\beta C_{\infty,Z}$ (Drude %) | $f_{\mathrm{reg},Z}$ | $|Z''\text{ err}|$ | Alias $>4\pi$ | Exact $M_{2,Z}$ | $\beta\overline{\langle J_x\rangle^2}_q/L$ | $z_{C(0)}$ | $z_{\sigma(0.3)}$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s0` | 4 | `(4,4)` | 0.5 | `0.440545` | `0.043284` (9.8%) | `0.397261` | `1.25e-16` | `0.013%` | `13.00` | `0.00014` | `+0.80` | `-0.84` |
| `s0` | 4 | `(4,4)` | 1.0 | `0.607468` | `0.065834` (10.8%) | `0.541635` | `4.72e-16` | `0.015%` | `17.11` | `0.00129` | `+0.18` | `-1.09` |
| `s0` | 4 | `(4,4)` | 2.0 | `0.752334` | `0.074850` (9.9%) | `0.677484` | `3.05e-16` | `0.014%` | `22.92` | `0.00425` | `-0.81` | `-1.90` |
| `s0` | 4 | `(4,4)` | 4.0 | `0.844567` | `0.086133` (10.2%) | `0.758433` | `3.08e-15` | `0.012%` | `27.08` | `0.04228` | `-0.16` | `-0.78` |
| `s1` | 4 | `(3,3)` | 0.5 | `0.423086` | `0.092037` (21.8%) | `0.331049` | `1.39e-16` | `0.012%` | `9.74` | `0.00010` | `-0.14` | `+1.84` |
| `s1` | 4 | `(3,3)` | 1.0 | `0.608579` | `0.228889` (37.6%) | `0.379690` | `2.78e-17` | `0.014%` | `10.49` | `0.00195` | `+0.84` | `+0.67` |
| `s1` | 4 | `(3,3)` | 2.0 | `0.757750` | `0.428030` (56.5%) | `0.329720` | `3.89e-16` | `0.014%` | `11.16` | `0.01215` | `+0.70` | `+1.54` |
| `s1` | 4 | `(3,3)` | 4.0 | `0.868186` | `0.610184` (70.3%) | `0.258002` | `0.00e+00` | `0.013%` | `11.65` | `0.08255` | `-0.99` | `-0.69` |
| `s2` | 8 | `(4,4)` | 0.5 | `0.311124` | `0.007083` (2.3%) | `0.304041` | `3.28e-16` | `1.093%` | `68.00` | `0.00003` | `+0.49` | `+0.56` |
| `s2` | 8 | `(4,4)` | 1.0 | `0.347704` | `0.002769` (0.8%) | `0.344935` | `3.76e-16` | `1.356%` | `85.47` | `0.00018` | `-0.12` | `-0.03` |
| `s2` | 8 | `(4,4)` | 2.0 | `0.423673` | `0.004946` (1.2%) | `0.418727` | `5.90e-17` | `1.665%` | `107.41` | `0.00135` | `-1.19` | `-0.48` |
| `s2` | 8 | `(4,4)` | 4.0 | `0.528238` | `0.010401` (2.0%) | `0.517837` | `1.13e-15` | `2.036%` | `137.71` | `0.00788` | `-0.09` | `-1.70` |
| `s3` | 8 | `(3,3)` | 0.5 | `0.350173` | `0.065084` (18.6%) | `0.285090` | `2.78e-17` | `0.737%` | `41.07` | `0.00004` | `+0.84` | `+0.24` |
| `s3` | 8 | `(3,3)` | 1.0 | `0.484865` | `0.136354` (28.1%) | `0.348511` | `2.78e-17` | `0.825%` | `42.39` | `0.00062` | `-0.75` | `-0.56` |
| `s3` | 8 | `(3,3)` | 2.0 | `0.598878` | `0.242126` (40.4%) | `0.356751` | `7.22e-16` | `0.946%` | `44.36` | `0.00235` | `+1.18` | `+0.70` |
| `s3` | 8 | `(3,3)` | 4.0 | `0.685279` | `0.354829` (51.8%) | `0.330450` | `2.16e-15` | `1.005%` | `47.93` | `0.00856` | `-1.53` | `-1.49` |

Key physical findings:
- **16/16 HPC-vs.-ED agreement:** Every single `4x2` ensemble agrees with exact ED within $|z_{C(0)}| \le 1.53$ and $|z_{\sigma_{\mathrm{dc}}(0.3)}| \le 1.90$.
- **Why naive $\eta \to 0^+$ fails on doped finite clusters:** At $\beta=4$, **70.3%** (`s1`) and **51.8%** (`s3`) of the entire $f$-sum rule resides in the ballistic Drude delta peak $\beta C_{\infty,Z}$, causing $\sigma_{\mathrm{dc}}(\eta) \sim D/\eta$ to diverge as $\eta \to 0^+$. Conversely, on half-filled Mott-insulating `s2` (`U=8, (4,4)`), the Drude fraction collapses to `0.8%–2.3%`, while $C(0)$ **increases monotonically** with $\beta$ (`1.12749 -> 1.26669 -> 1.54685 -> 1.92103`) as antiferromagnetic spin correlations enhance doublon-holon virtual-hopping matrix elements of $J_x$.
- **$U=0$ infinite-lattice thermodynamic limit (`256x256` BZ):** Exact $D_c = \langle -K_x\rangle/L$ holds to $\le 2.22\times 10^{-16}$ across all 16 $(n,\beta)$ points (e.g., at $n=1.0, \beta=4.0$: `0.791684`; at $n=0.75, \beta=0.5$: `0.400989`).

---

## 3. Theorem 2: Exact Full-vs.-Bubble Decomposition and Vertex Corrections

Using the exact interacting single-particle spectral function $A_{\mathbf{k}\sigma}(\nu) = -\pi^{-1}\mathrm{Im}\,G^R_{\mathbf{k}\sigma}(\nu)$, the connected single-particle current bubble is
$$\mathrm{Re}\,\sigma^{\mathrm{bubble}}_{xx}(\omega, T; \boldsymbol{\alpha}) = \frac{\pi}{L}\sum_{\mathbf{k},\sigma} v_{x,\mathbf{k}}(\boldsymbol{\alpha})^2 \int_{-\infty}^\infty d\nu\, A_{\mathbf{k}\sigma}(\nu) A_{\mathbf{k}\sigma}(\nu+\omega) \frac{f(\nu) - f(\nu+\omega)}{\omega},$$
with $\omega \to 0$ limit $\beta f(\nu)(1 - f(\nu))$ yielding $D_{\mathrm{bubble}}$. For Lorentzian broadening $\eta \in \{0.1, 0.2, 0.3, 0.5, 1.0, 2.0\}$, we compare the connected full conductivity $\sigma^{\mathrm{full}}_{\mathrm{conn}}(\eta)$ against $\sigma^{\mathrm{bubble}}(\eta)$.

**Pole-binning note (revised in rev 2):** Summing squared spectral weight inside a finite histogram bin $\Delta\omega = 0.02$ conflates nearby distinct poles with true degeneracies and therefore overestimates $D_{\mathrm{bubble}}$, even though the total bubble $f$-sum weight $f_{\mathrm{tot,bub}} = D_{\mathrm{bub}} + f_{\mathrm{reg,bub}}$ and broadened $\sigma_{\mathrm{bub}}(\eta \ge 0.1)$ are insensitive to the binning. Explicitly, rerunning the `4x2` GC code at the first twist ($a_x = \pi/32$) for $U=8, n=0.75, \beta=0.5$ ($\mu = 0.72816956$) yields:
- Histogram bin width $\Delta\omega = 0.04$: $D_{\mathrm{bub}} = 0.003595$, $f_{\mathrm{tot,bub}} = 0.321946$, $\sigma_{\mathrm{bub}}(0.1) = 0.177971$, $\sigma_{\mathrm{bub}}(0.5) = 0.136269$.
- Histogram bin width $\Delta\omega = 0.02$: $D_{\mathrm{bub}} = 0.002457$, $f_{\mathrm{tot,bub}} = 0.321945$, $\sigma_{\mathrm{bub}}(0.1) = 0.177891$, $\sigma_{\mathrm{bub}}(0.5) = 0.136263$.
- Histogram bin width $\Delta\omega = 0.01$: $D_{\mathrm{bub}} = 0.001923$, $f_{\mathrm{tot,bub}} = 0.321945$, $\sigma_{\mathrm{bub}}(0.1) = 0.177879$, $\sigma_{\mathrm{bub}}(0.5) = 0.136262$.
- **Exact zero-bin-width merge** (merging only truly degenerate poles, $|\Delta\omega| \le \tau$): $D_{\mathrm{bub}} = \mathbf{0.00136805}$ identically to 8 decimal places across $\tau \in \{10^{-13}, 10^{-12}, 10^{-11}, 10^{-10}, 10^{-9}, 10^{-8}\}$.

Accordingly, **Section 3A** (`4x2` GC) now tabulates the **exact zero-bin-width** $D_{\mathrm{bub},Z}$ (merging only $|\Delta\omega| \le 10^{-10}$, verified against $10^{-12}$ to $\le 2.49\times 10^{-12}$ across all 24 ensembles), while the smooth finite-frequency integral $\sigma_{\mathrm{bub}}(\eta \ge 0.1)$ and $f_{\mathrm{tot,bub}}$ use the fixed $\Delta\omega = 0.02$ grid (verified insensitive to $\sim 10^{-6}$ in $f_{\mathrm{tot,bub}}$ and $\sim 10^{-5}$ in $\sigma_{\mathrm{bub}}(0.1)$). In **Sections 3B and 3C** (`3x3` GC and canonical `s4`–`s7`), where raw `beta=0.5` pole counts exceed $10^8$ per momentum point, the bin-width-sensitive $D_{\mathrm{bub}}$ column is removed for $U > 0$ (retaining exact single-pole $D_{\mathrm{bub}}$ at $U=0$ and binning-insensitive $f_{\mathrm{tot,bub}}$ and $\sigma_{\mathrm{bub}}(\eta)$), and the explanation of the $\eta$ dependence rests strictly on the **binning-independent** $D_{\mathrm{conn}}/\eta$ term.

### 3A. Exact Grand-Canonical `4x2` Open-$y$ Ladder (8-pt Midpoint Twist Average)

- **`U=0` exact check (8/8 ensembles):** $D_{\mathrm{conn}} = D_{\mathrm{bubble}}$ to $\le 1.63\times 10^{-8}$, $f_{\mathrm{reg}} = f_{\mathrm{reg}}^{\mathrm{bubble}} = 0$, and $\sigma^{\mathrm{full}}/\sigma^{\mathrm{bubble}} = 1.000000$ at every $\eta$, $n \in \{1.00, 0.75\}$, and $\beta \in \{0.5,1,2,4\}$. (At $U=0, n=1.00, \beta=4.0$, removing the ballistic persistent flux current $\beta\overline{\langle J_x\rangle^2}_Z/L = 0.22986$ reduces `D_raw = 1.01012` to `D_conn = D_bubble = 0.78023`.)
- **Interacting `U=4, 8` (16/16 ensembles, exact annealed Kohn $f$-sum error $\le 2.50\times 10^{-6}$; exact zero-bin-width $D_{\mathrm{bub},Z}$ with $\max|D_{\mathrm{bub}}(10^{-10}) - D_{\mathrm{bub}}(10^{-12})| = 2.49\times 10^{-12}$):**

| $U$ | $n$ | $\beta$ | $\mu$ | $\langle -K_x\rangle_Z/L$ | $D_{\mathrm{conn},Z}$ | $D_{\mathrm{bub},Z}$ (exact) | $f_{\mathrm{tot,bub},Z}$ ($\Delta\%$ vs. $-K_x$) | $\sigma_{\mathrm{full}}(0.5)$ | $\sigma_{\mathrm{bub}}(0.5)$ | Ratio $\eta=0.1/0.3/0.5/1.0$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1.00 | 0.5 | `+2.0000` | `0.40003` | `0.07205` | `0.00013` | `0.39900` (`-0.26%`) | `0.2589` | `0.1692` | `4.142 / 1.963 / 1.530 / 1.207` |
| 4 | 1.00 | 1.0 | `+2.0000` | `0.57163` | `0.13045` | `0.00116` | `0.55778` (`-2.42%`) | `0.3731` | `0.2516` | `4.465 / 1.966 / 1.483 / 1.148` |
| 4 | 1.00 | 2.0 | `+2.0000` | `0.71480` | `0.16791` | `0.01140` | `0.61897` (`-13.41%`) | `0.4218` | `0.3126` | `3.531 / 1.750 / 1.349 / 1.091` |
| 4 | 1.00 | 4.0 | `+2.0000` | `0.82296` | `0.11089` | `0.02712` | `0.45553` (`-44.65%`) | `0.3008` | `0.1621` | `2.839 / 2.128 / 1.856 / 1.677` |
| 4 | 0.75 | 0.5 | `+0.0659` | `0.38107` | `0.10629` | `0.00106` | `0.38061` (`-0.12%`) | `0.3261` | `0.2071` | `4.318 / 2.036 / 1.574 / 1.229` |
| 4 | 0.75 | 1.0 | `+0.3369` | `0.56181` | `0.22461` | `0.00203` | `0.55814` (`-0.65%`) | `0.5780` | `0.3756` | `4.522 / 2.024 / 1.539 / 1.196` |
| 4 | 0.75 | 2.0 | `+0.4508` | `0.71394` | `0.40476` | `0.01829` | `0.70010` (`-1.94%`) | `0.9049` | `0.6525` | `3.776 / 1.788 / 1.387 / 1.120` |
| 4 | 0.75 | 4.0 | `+0.5439` | `0.82031` | `0.57194` | `0.08996` | `0.79771` (`-2.75%`) | `1.1910` | `0.9804` | `2.684 / 1.489 / 1.215 / 1.039` |
| 8 | 1.00 | 0.5 | `+4.0000` | `0.29887` | `0.03165` | `0.00015` | `0.29556` (`-1.11%`) | `0.1102` | `0.0672` | `4.354 / 2.071 / 1.641 / 1.313` |
| 8 | 1.00 | 1.0 | `+4.0000` | `0.33862` | `0.02250` | `0.00032` | `0.30819` (`-8.99%`) | `0.0716` | `0.0472` | `4.037 / 1.920 / 1.515 / 1.217` |
| 8 | 1.00 | 2.0 | `+4.0000` | `0.39457` | `0.00775` | `0.00027` | `0.27388` (`-30.59%`) | `0.0259` | `0.0144` | `4.554 / 2.242 / 1.798 / 1.484` |
| 8 | 1.00 | 4.0 | `+4.0000` | `0.49876` | `0.00343` | `0.00002` | `0.24187` (`-51.51%`) | `0.0173` | `0.0033` | `35.255 / 8.785 / 5.302 / 3.234` |
| 8 | 0.75 | 0.5 | `+0.7282` | `0.31434` | `0.07776` | `0.00132` | `0.31387` (`-0.15%`) | `0.2314` | `0.1327` | `4.752 / 2.250 / 1.744 / 1.357` |
| 8 | 0.75 | 1.0 | `+0.7228` | `0.44071` | `0.14576` | `0.00162` | `0.44234` (`+0.37%`) | `0.3983` | `0.2338` | `4.936 / 2.231 / 1.704 / 1.316` |
| 8 | 0.75 | 2.0 | `+0.8327` | `0.55727` | `0.24085` | `0.00723` | `0.56336` (`+1.09%`) | `0.5893` | `0.3769` | `4.434 / 2.049 / 1.564 / 1.222` |
| 8 | 0.75 | 4.0 | `+0.9740` | `0.64710` | `0.35775` | `0.03471` | `0.62946` (`-2.73%`) | `0.7882` | `0.5225` | `3.721 / 1.955 / 1.509 / 1.196` |

(More digits on the smallest entry: `U=8, n=1.00, beta=4.0` has exact $D_{\mathrm{bub},Z} = 2.122\times 10^{-5}$ vs. the earlier $\Delta\omega = 0.02$ binned `2.200e-5`.) Notice the dramatic **bubble $f$-sum violation** caused by the strongly momentum-dependent self-energy $\Sigma(\mathbf{k},\omega)$ at half-filling: **`-44.65%`** at $U=4, \beta=4$ and **`-51.51%`** at $U=8, \beta=4$. At doped $n=0.75$, the bubble $f$-sum stays within `±2.8%` of $\langle -K_x\rangle/L$, yet vertex corrections still enhance $\sigma(0)$ by **`1.22×–1.74×`** at $\eta=0.5$ (`1.49×–2.25×` at $\eta=0.3$), driven largely by a huge enhancement of the coherent Drude weight ($D_{\mathrm{conn}} \gg D_{\mathrm{bub}}$).

### 3B. Exact Grand-Canonical `3x3` Periodic 2D Torus at $(\pi/6, \pi/6)$ (All 100 Fock Sectors)

Implemented in `src/run_3x3_gc.py`: covers all $10 \times 10 = 100$ $(N_\uparrow, N_\downarrow)$ Fock sectors ($4^9 = 262{,}144$ states, reduced via exact spin-swap symmetry to the $55$ sectors with $N_\uparrow \ge N_\downarrow$ and $\mathbb{Z}_3 \times \mathbb{Z}_3$ translation-blocked into all $9$ $(k_x, k_y)$ momentum blocks), symmetrized over $x$ and $y$ directions, with spin-unpolarized $\mu_\uparrow = \mu_\downarrow = \mu$ bisected to target filling $n \in \{1.000, 8/9, 7/9\}$. Note that at $\boldsymbol{\alpha} = (\pi/6, \pi/6)$, the shifted single-particle momenta $\{\pi/6, 5\pi/6, -\pi/2\}$ satisfy exact particle-hole symmetry $-\varepsilon_{\mathbf{k}} \equiv \varepsilon_{\mathbf{k}'}$, so $\mu = U/2$ holds identically at half-filling $n = 1.000$. Both $\sigma^{\mathrm{full}}_{\mathrm{conn}}$ and $\sigma^{\mathrm{bubble}}$ are evaluated in the **exact same grand-canonical ensemble** (fixed-grid $\Delta\omega = 0.02$ pole binning centered at $\omega = 0$ is used for the binning-insensitive $f_{\mathrm{tot,bub}}$ and $\sigma_{\mathrm{bub}}(\eta \ge 0.1)$; the bin-width-sensitive $D_{\mathrm{bub}}$ column is omitted for $U > 0$ in rev 2, while `src/run_3x3_gc.py --exact-dbub` supports slab-guarded zero-bin-width evaluation). Because this is a single twist point, $D_{\mathrm{raw}} + f_{\mathrm{reg}}$ need not equal $\langle -K\rangle/L$ individually.

- **`U=0` exact check (12/12 ensembles, all 100 Fock sectors, cross-checked live in pure stdlib by `verify.py`):** single-pole exact $D_{\mathrm{conn}} = D_{\mathrm{bubble}}$ to $\le 4.45 \times 10^{-8}$ (from the $p_n > 10^{-13}$ / $W > 10^{-14}$ cutoff; live analytic mismatch $\le 4.70 \times 10^{-8}$), $f_{\mathrm{reg}} \le 4.17 \times 10^{-29}$, $f_{\mathrm{reg}}^{\mathrm{bub}} = 0$, and $\sigma_{\mathrm{full}}/\sigma_{\mathrm{bub}} = 1.000000$ (within $6.0 \times 10^{-8}$) at every $(n, \beta, \eta)$.
- **Interacting `U=4, 8` (24/24 ensembles, exact same GC ensemble; `D_bub` column removed for $U > 0$ in rev 2):**

| $U$ | $n$ | $\beta$ | $\mu$ | $\langle -K\rangle/L$ | $D_{\mathrm{conn}}$ | $f_{\mathrm{tot,bub}}$ ($\Delta\%$ vs. $-K$) | $\sigma_{\mathrm{full}}(0.5)$ | $\sigma_{\mathrm{bub}}(0.5)$ | Ratio $\eta=0.1/0.3/0.5/1.0$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | `1.000` | 0.5 | `+2.0000` | `0.38559` | `0.02377` | `0.38522` (`-0.10%`) | `0.1979` | `0.1715` | `1.949 / 1.285 / 1.154 / 1.057` |
| 4 | `1.000` | 1.0 | `+2.0000` | `0.53149` | `0.05391` | `0.52549` (`-1.13%`) | `0.2816` | `0.2590` | `2.115 / 1.238 / 1.087 / 0.999` |
| 4 | `1.000` | 2.0 | `+2.0000` | `0.62758` | `0.11725` | `0.59740` (`-4.81%`) | `0.3722` | `0.3693` | `2.115 / 1.169 / 1.008 / 0.937` |
| 4 | `1.000` | 4.0 | `+2.0000` | `0.67352` | `0.10972` | `0.55889` (`-17.02%`) | `0.3127` | `0.3179` | `1.760 / 1.097 / 0.984 / 0.965` |
| 4 | `8/9` | 0.5 | `+1.1186` | `0.38224` | `0.02807` | `0.38195` (`-0.08%`) | `0.2110` | `0.1797` | `2.039 / 1.316 / 1.174 / 1.068` |
| 4 | `8/9` | 1.0 | `+1.2196` | `0.53057` | `0.06422` | `0.52612` (`-0.84%`) | `0.3224` | `0.2868` | `2.187 / 1.279 / 1.124 / 1.027` |
| 4 | `8/9` | 2.0 | `+1.2443` | `0.63054` | `0.17726` | `0.61634` (`-2.25%`) | `0.5274` | `0.4756` | `2.318 / 1.285 / 1.109 / 1.013` |
| 4 | `8/9` | 4.0 | `+1.2388` | `0.67656` | `0.45930` | `0.73970` (`+9.33%`) | `1.0127` | `0.8580` | `2.245 / 1.336 / 1.180 / 1.093` |
| 4 | `7/9` | 0.5 | `+0.2466` | `0.37170` | `0.04048` | `0.37158` (`-0.03%`) | `0.2446` | `0.2008` | `2.240 / 1.385 / 1.218 / 1.091` |
| 4 | `7/9` | 1.0 | `+0.4904` | `0.52461` | `0.08443` | `0.52304` (`-0.30%`) | `0.4037` | `0.3413` | `2.296 / 1.344 / 1.183 / 1.073` |
| 4 | `7/9` | 2.0 | `+0.6135` | `0.63309` | `0.20291` | `0.61364` (`-3.07%`) | `0.6390` | `0.5485` | `2.334 / 1.336 / 1.165 / 1.069` |
| 4 | `7/9` | 4.0 | `+0.8022` | `0.68817` | `0.46051` | `0.64410` (`-6.40%`) | `1.0117` | `0.8750` | `1.879 / 1.273 / 1.156 / 1.087` |
| 8 | `1.000` | 0.5 | `+4.0000` | `0.29483` | `0.01677` | `0.29230` (`-0.86%`) | `0.0896` | `0.0627` | `3.020 / 1.694 / 1.430 / 1.212` |
| 8 | `1.000` | 1.0 | `+4.0000` | `0.33607` | `0.01670` | `0.31454` (`-6.41%`) | `0.0697` | `0.0519` | `2.944 / 1.600 / 1.344 / 1.135` |
| 8 | `1.000` | 2.0 | `+4.0000` | `0.37123` | `0.00814` | `0.29043` (`-21.77%`) | `0.0295` | `0.0256` | `2.540 / 1.366 / 1.152 / 1.004` |
| 8 | `1.000` | 4.0 | `+4.0000` | `0.41699` | `0.00077` | `0.26269` (`-37.00%`) | `0.0066` | `0.0064` | `2.268 / 1.165 / 1.034 / 0.997` |
| 8 | `8/9` | 0.5 | `+2.3866` | `0.29983` | `0.02316` | `0.29808` (`-0.58%`) | `0.1151` | `0.0791` | `3.143 / 1.734 / 1.456 / 1.229` |
| 8 | `8/9` | 1.0 | `+2.0757` | `0.37319` | `0.04106` | `0.36472` (`-2.27%`) | `0.1694` | `0.1182` | `3.211 / 1.715 / 1.433 / 1.210` |
| 8 | `8/9` | 2.0 | `+1.9396` | `0.44304` | `0.09122` | `0.42848` (`-3.29%`) | `0.3007` | `0.1985` | `3.545 / 1.844 / 1.515 / 1.270` |
| 8 | `8/9` | 4.0 | `+1.9593` | `0.49191` | `0.22006` | `0.47324` (`-3.79%`) | `0.5524` | `0.2726` | `5.406 / 2.612 / 2.026 / 1.612` |
| 8 | `7/9` | 0.5 | `+1.0356` | `0.30660` | `0.03855` | `0.30606` (`-0.18%`) | `0.1697` | `0.1144` | `3.282 / 1.782 / 1.483 / 1.245` |
| 8 | `7/9` | 1.0 | `+1.0091` | `0.41193` | `0.06832` | `0.41157` (`-0.09%`) | `0.2804` | `0.1926` | `3.268 / 1.738 / 1.455 / 1.241` |
| 8 | `7/9` | 2.0 | `+1.1176` | `0.49990` | `0.12679` | `0.49439` (`-1.10%`) | `0.4324` | `0.2893` | `3.394 / 1.798 / 1.495 / 1.283` |
| 8 | `7/9` | 4.0 | `+1.3113` | `0.55319` | `0.24330` | `0.52142` (`-5.74%`) | `0.6290` | `0.3950` | `3.357 / 1.936 / 1.593 / 1.349` |

Full $\eta$-sweep at $U=8, n=8/9, \beta=0.5$ ($T=2t$): $\sigma_{\mathrm{full}}/\sigma_{\mathrm{bub}} = 3.143$ ($\eta=0.1$), $2.080$ ($\eta=0.2$), $1.734$ ($\eta=0.3$), $1.456$ ($\eta=0.5$), $1.229$ ($\eta=1.0$), $1.092$ ($\eta=2.0$). The strong $\eta$ dependence is explained directly by the **binning-independent** finite-size Drude term $D_{\mathrm{conn}}/\eta$ ($D_{\mathrm{conn}} = 0.02316$): as $\eta$ grows from `0.1` to `1.0`, $D_{\mathrm{conn}}/\eta$ drops `10×` (`0.23156 -> 0.02316`, accounting for `77.3%` of $\sigma_{\mathrm{full}}(0.1) = 0.29943$ vs. `28.0%` of $\sigma_{\mathrm{full}}(1.0) = 0.08283$), while the full regular part stays near `0.068 -> 0.060` and $\sigma_{\mathrm{bub}}(\eta)$ varies only modestly (`0.09528 -> 0.06742`). (At $\eta = 2.0$, $D_{\mathrm{conn}}/\eta = 0.01158$, $\sigma_{\mathrm{full}} = 0.05872$, $\sigma_{\mathrm{bub}} = 0.05376$.) Half-filling ($n=1.000, \beta=4.0$) again exhibits a large bubble $f$-sum deficit: **`-17.02%`** ($U=4$) and **`-37.00%`** ($U=8$).

### 3C. Canonical `3x3` Diagnostics (`s4`–`s7`) and Mixed-Ensemble $U=0$ Control

Implemented in `src/compute_3x3_ed.py` (symmetrized over $x$ and $y$ at $(\pi/6, \pi/6)$). **Important ensemble caveat:** in the table below, the full conductivity is **canonical** (fixed $(N_\uparrow, N_\downarrow)$, matching shards `s4`–`s7`), whereas the single-particle bubble uses **grand-canonical Fermi functions** $f(\nu - \mu_\sigma)$ matched to $\langle n_\sigma\rangle = N_\sigma/9$. Because fixing particle number induces a nonzero covariance $\langle n_{\mathbf{k}\sigma} n_{\mathbf{k}'\sigma}\rangle_{\mathrm{can}} - \langle n_{\mathbf{k}\sigma}\rangle_{\mathrm{can}}\langle n_{\mathbf{k}'\sigma}\rangle_{\mathrm{can}} \neq 0$, this **mixed-ensemble ratio differs from $1$ even at $U=0$**, where true vertex corrections vanish identically. Exact $U=0$ mixed-ensemble control (`src/compute_3x3_ed.py`, recomputed live in pure stdlib by `verify.py` to `4.22e-15`):

| $U=0$ Sector | $\beta=0.5$ | $\beta=1.0$ | $\beta=2.0$ | $\beta=4.0$ |
|---|---:|---:|---:|---:|
| `(4,4)` ($D_{\mathrm{can,full}}/D_{\mathrm{GC,Fermi}}$) | `1.0858` | `1.0639` | `1.2639` | `1.4882` |
| `(4,3)` ($D_{\mathrm{can,full}}/D_{\mathrm{GC,Fermi}}$) | `1.0896` | `1.0264` | `0.9242` | `1.2155` |

Accordingly, the `ratio` column below is retained **solely as a mixed-ensemble diagnostic**, **not** as a pure vertex-correction factor; pure same-ensemble vertex corrections on `3x3` are reported in Section 3B above. As in Section 3B, the bin-width-sensitive $D_{\mathrm{bub}}$ column is omitted in rev 2 (retaining binning-insensitive $f_{\mathrm{tot,bub}}$ and $\sigma_{\mathrm{bub}}(\eta)$).

| Shard | $U$ | $(N_\uparrow,N_\downarrow)$ | $\beta$ | $\langle -K\rangle/L$ | $D_{\mathrm{full}}$ | $f_{\mathrm{tot,bub}}$ ($\Delta\%$ vs. $-K$) | Alias $>4\pi$ | $\sigma_{\mathrm{full}}(0.5)$ | $\sigma_{\mathrm{bub}}(0.5)$ | Mixed ratio $\eta=0.1/0.3/0.5/1.0$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s4` | 4 | `(4,4)` | 0.5 | `0.41364` | `0.02290` | `0.38206` (`-7.63%`) | `0.063%` | `0.1891` | `0.1877` | `1.650 / 1.097 / 1.007 / 0.968` |
| `s4` | 4 | `(4,4)` | 1.0 | `0.55574` | `0.08085` | `0.52675` (`-5.22%`) | `0.074%` | `0.3301` | `0.3208` | `2.134 / 1.186 / 1.029 / 0.950` |
| `s4` | 4 | `(4,4)` | 2.0 | `0.64197` | `0.24798` | `0.61531` (`-4.15%`) | `0.078%` | `0.6508` | `0.5305` | `2.630 / 1.437 / 1.227 / 1.114` |
| `s4` | 4 | `(4,4)` | 4.0 | `0.67625` | `0.60257` | `0.72610` (`+7.37%`) | `0.078%` | `1.3236` | `0.8514` | `3.010 / 1.769 / 1.555 / 1.443` |
| `s5` | 4 | `(4,3)` | 0.5 | `0.39971` | `0.02872` | `0.36752` (`-8.05%`) | `0.059%` | `0.2347` | `0.2100` | `1.738 / 1.211 / 1.118 / 1.057` |
| `s5` | 4 | `(4,3)` | 1.0 | `0.55012` | `0.08146` | `0.52011` (`-5.45%`) | `0.069%` | `0.4185` | `0.3851` | `1.814 / 1.188 / 1.087 / 1.028` |
| `s5` | 4 | `(4,3)` | 2.0 | `0.64858` | `0.24855` | `0.61906` (`-4.55%`) | `0.075%` | `0.7360` | `0.6608` | `1.837 / 1.239 / 1.114 / 1.032` |
| `s5` | 4 | `(4,3)` | 4.0 | `0.69043` | `0.63487` | `0.68461` (`-0.84%`) | `0.076%` | `1.3518` | `1.0482` | `1.843 / 1.385 / 1.290 / 1.219` |
| `s6` | 8 | `(4,4)` | 0.5 | `0.32123` | `0.02160` | `0.29864` (`-7.03%`) | `1.609%` | `0.1031` | `0.0803` | `2.834 / 1.526 / 1.284 / 1.105` |
| `s6` | 8 | `(4,4)` | 1.0 | `0.39903` | `0.04948` | `0.36952` (`-7.39%`) | `1.797%` | `0.1901` | `0.1321` | `3.305 / 1.729 / 1.439 / 1.223` |
| `s6` | 8 | `(4,4)` | 2.0 | `0.46473` | `0.11311` | `0.43550` (`-6.29%`) | `2.017%` | `0.3510` | `0.2208` | `3.847 / 1.941 / 1.590 / 1.348` |
| `s6` | 8 | `(4,4)` | 4.0 | `0.50349` | `0.23014` | `0.45772` (`-9.09%`) | `2.144%` | `0.5810` | `0.2558` | `6.072 / 2.921 / 2.271 / 1.828` |
| `s7` | 8 | `(4,3)` | 0.5 | `0.33100` | `0.02708` | `0.30403` (`-8.15%`) | `1.273%` | `0.1606` | `0.1167` | `2.566 / 1.565 / 1.376 / 1.226` |
| `s7` | 8 | `(4,3)` | 1.0 | `0.43943` | `0.05891` | `0.41352` (`-5.90%`) | `1.412%` | `0.2860` | `0.2141` | `2.509 / 1.513 / 1.336 / 1.205` |
| `s7` | 8 | `(4,3)` | 2.0 | `0.51780` | `0.13558` | `0.49811` (`-3.80%`) | `1.663%` | `0.4854` | `0.3347` | `2.773 / 1.679 / 1.450 / 1.272` |
| `s7` | 8 | `(4,3)` | 4.0 | `0.55890` | `0.32099` | `0.52598` (`-5.89%`) | `1.900%` | `0.8131` | `0.4569` | `3.229 / 2.100 / 1.780 / 1.520` |

(Note: Shards `s5` and `s7` are spin-polarized $S_z = +1/2$, not paramagnetic.)

---

## 4. Theorem 3: Windowing Positivity, TPQ Cross-Term Negativity, Aliasing, and $M_2$ Resolution

Using `python-flint` at 50-digit precision for $M=80, \Delta t=0.25, T_{\max}=20, \omega_N = \pi/\Delta t = 4\pi \approx 12.56637$:
- **Fejér–Korovkin (Jackson) kernel:** $g_0 = 1$, $g_1 \in [0.99926618105081002039 \pm 3.23\times 10^{-21}]$, strictly non-negative (`min_rel = -4.44e-16` IEEE roundoff), `HWHM = 0.18225`, max sidelobe ($\theta > 0.25$) = **`2.670e-4`** (`31.4×` lower than Fejér's `8.391e-3`).
- **Fejér kernel:** strictly non-negative (`min_rel = +6.21e-12`), `HWHM = 0.13745`, max sidelobe `8.391e-3`.
- **Hann kernel:** `HWHM = pi/20 = 0.15708`, negative sidelobe minimum **`-0.026707`**.

Consequences verified directly on the 8 raw HPC shards:
1. **Drude-peak Hann ringing:** On doped `s4` (`3x3, U=4, (4,4), \beta=4`), the large Drude plateau `beta * C_late = 0.5502` drives Hann negative to **`-0.1070`** while strictly positive FK stays **`+1.537e-3`**. Similarly `s1 b=4`: Hann `-0.0593` vs. FK `+4.69e-4`; `s5 b=4`: Hann `-0.0627` vs. FK `+1.73e-3`.
2. **Pure-state TPQ non-positivity inside the Mott gap:** Because $|\psi_j\rangle\langle\psi_j|$ carries off-diagonal energy coherences unlike $e^{-\beta H}/Z$, even the strictly positive FK kernel gives negative single-sample spectra (`57–61/64` samples on `s2 b=1,2,4`). On `s2 b=4` (`4x2, U=8, (4,4)`), the 64-sample ensemble average itself reaches **`FK_min = -9.90e-4`** while Fejér masks it at `+1.36e-3`.
3. **Nyquist aliasing at $\omega_N = 4\pi$:** Negligible at $U=4$ (`0.012%–0.015%` on `4x2`, `0.059%–0.078%` on `3x3`), but **`0.74%–2.04%`** on `4x2` $U=8$ and **`1.27%–2.14%`** on `3x3` $U=8$.
4. **Coarse $\Delta t = 0.25$ curvature bias:** At $U=8, \beta=4$, $U\Delta t = 2.0$ rad, causing FD4/FD2 estimates of $M_2 = -\ddot{C}(0)$ to underestimate exact ED by **`-23.2% / -38.7%`** on `s2` (`105.7 / 84.4` vs. `137.71`) and **`-32.4% / -47.4%`** on `s3` (`32.4 / 25.2` vs. `47.93`).

---

## 5. Theorem 4: Forensic Audit of `3x3` Shard 4 `ESS` Collapse

Bare ($U=0$) ground-state twist swings across $[-\pi/X,\pi/X]\times[-\pi/Y,\pi/Y]$:
- `3x3 (4,4)`: **`4.0000 t`** (`-16.0` to `-12.0`)
- `3x3 (4,3)`: `2.4222 t` (`-14.4222` to `-12.0`)
- `4x2 (4,4)`: `1.0718 t` (`-12.0` to `-10.9282`)
- `4x2 (3,3)`: `0.9441 t` (`-10.9441` to `-10.0`)

Exact `3x3` `(k_x, k_y)`-blocked ED on the 5 extreme-`logweight` twists of Shard 4 (`U=4, (4,4), \beta=4`):
| $a_x$ | $a_y$ | Exact $E_0$ | Exact $\log(Z/N)$ | HPC `logweight` | $\Delta\mathrm{lw}$ |
|---:|---:|---:|---:|---:|---:|
| `+0.0015` | `+0.9647` | `-8.11257` | `25.0815` | `24.7883` | `-0.2932` |
| `+0.1378` | `-0.9759` | `-8.25933` | `25.2633` | `25.1704` | `-0.0929` |
| `-0.4722` | `+0.3071` | `-9.07242` | `27.8534` | `27.6433` | `-0.2101` |
| `-0.8572` | `+0.7401` | `-9.86378` | `29.8242` | `30.7624` | `+0.9382` |
| `-1.0011` | `+0.9235` | `-10.23249` | `31.2632` | `31.5395` | `+0.2763` |

Even at $U=4$, the interacting ground-state energy swings by **`2.11992 t`**, producing an exact partition-function ratio $\exp(6.1816) = \mathbf{483.8\times}$ (amplified by single-Haar-vector fluctuations to `exp(6.75) = 855×`). This directly explains Shard 4 $\beta=4$'s Kish collapse to **`ESS = 11.39/64` (`w_max = 0.227`)**.

---

## 6. Literature Comparison (Verified Opened Sources Only)

1. **Qin, Schäfer, Andergassen, Corboz, and Gull**, *The Hubbard model: A computational perspective*, *Annu. Rev. Condens. Matter Phys.* **13**, 275–302 (2022), `arXiv:2104.00064` (opened HTML, Secs. 5.4 & 6.2): notes that real-frequency single-site DMFT neglects vertex corrections, Matsubara analytic continuation introduces systematic $T$-dependent uncertainty, and in-plane 2D conductivity requires vertex corrections beyond the bubble.
2. **Vučičević, Kokalj, Žitko, Wentzell, Tanasković, and Mravlje**, *Conductivity in the square lattice Hubbard model at high temperatures: importance of vertex corrections*, *Phys. Rev. Lett.* **123**, 036601 (2019), `arXiv:1811.08343` (opened LaTeX source `cluster_cond.tex` and `Fig4.pdf`): in the **introduction** (`cluster_cond.tex`, lines 104–107), the authors cite Brown et al. (Ref. [brown18], `arXiv:1802.09456`) as reporting that FTLM and DMFT conductivities differ by **"up to a factor $\frac{3}{2}$"**; that factor is **not** stated as a specific value at $U=10t, p=0.1, T=2t$. Separately, `Fig. 4b` of `arXiv:1811.08343` plots $\sigma(\omega)$ at $U=2.5D=10t, p=0.10, T=0.50D=2t$, where the FTLM `4x4` curve exceeds DMFT/DMFT `4x4` at $\omega = 0$ (visually $\approx 0.11$ vs. $\approx 0.064\text{--}0.065$). In our finite `3x3` periodic torus at $U=8t, n=8/9$ ($p=0.111$), $T=2t$ ($\beta=0.5$), the **same-ensemble GC** ratio $\sigma_{\mathrm{full}}/\sigma_{\mathrm{bub}}$ (Section 3B) spans **`3.143 -> 1.229`** as $\eta$ goes from `0.1` to `1.0` (`1.092` at $\eta=2.0$), and the earlier **mixed-ensemble** `s6 b=0.5` ratio (Section 3C) spanned **`2.834 -> 1.105`** for $\eta = 0.1 \to 1.0$ (`1.020` at $\eta=2.0$). Because of both the strong $\eta$ dependence driven by the finite-size Drude peak and the different parameters/boundary/cluster size, our `3x3` ratios demonstrate the **same qualitative sign** (vertex corrections enhance $\sigma_{\mathrm{dc}}$ over the bubble at high $T$) and the hazard of small-$\eta$ extrapolation, but are **not** claimed to directly match or confirm the cited `3/2` factor.
3. **Pham and Khatami**, *Spin and Charge Conductivity in the Square Lattice Fermi-Hubbard Model*, `arXiv:2602.03771v1` (2026) (opened HTML, Eqs. (5)–(6), Sec. IV.5): uses real-time NLCE current-current correlators with the exact same Kubo formulas (5)–(6), notes finite Drude weights in the doped regime (`n=0.75`, $U=8$), linear-in-$T$ charge resistivity at $n=0.82$, and the Mott-insulator upturn below $T/t = 2$ at half-filling (matching our `s2` collapse of $D_{\mathrm{iso}}$ to `0.8%–2.3%` and growing $C(0)$).
4. **Brown et al.**, *Science* **363**, 379–382 (2019), `arXiv:1802.09456` (opened abstract): cold-atom $^6$Li Fermi-Hubbard bad-metallic transport baseline.
5. **Huang, Sheppard, Moritz, and Devereaux**, *Science* **366**, 987–990 (2019), `arXiv:1806.08346` (opened abstract): DQMC strange-metallic $T$-linear resistivity violating Mott–Ioffe–Regel in the doped 2D Hubbard model.
6. **Kokalj**, *Phys. Rev. B* **95**, 041110 (2017), `arXiv:1512.00875` (opened abstract): Nernst–Einstein decomposition $\sigma = e^2 \chi_c D$ showing high-$T$ bad-metallic behavior driven by charge compressibility $\chi_c$.
7. **Scalapino, White, and Zhang**, *Phys. Rev. B* **47**, 7995 (1993): formal Drude-stiffness and superfluid-weight linear-response criteria (cited for context).

## 7. What Remains Open

Resolving full **PC-002490** still requires controlled finite-size scaling to $L \to \infty$ (beyond `4x2` open-$y$ and `3x3` periodic clusters, eliminating the ballistic finite-size Drude plateau), spin-unpolarized calculations at odd fillings, smaller $\Delta t$ (e.g., `0.125`, implemented in `data/solve_fixed.py.gz`), longer times $T_{\max}$ to resolve the coherence crossover below $T = 0.25t$, and thermodynamic-limit separation of $\sigma^{\mathrm{full}}(\omega,T)$ and $\sigma^{\mathrm{bubble}}(\omega,T)$ to establish $\rho_{\mathrm{dc}}(T)$ and vertex-correction magnitudes in the bulk.
