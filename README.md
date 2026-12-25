# PC-002490: Exact Kubo Sum Rules, Vertex-Correction Decomposition, and Forensic Audit of a Finite-Cluster 2D Hubbard Optical-Conductivity Dataset (Partial Result)

This self-contained repository presents a **rigorous partial result** and **complete forensic audit** for **PC-002490** (*Vertex-corrected resistivity of the 2D Hubbard model in the intermediate-temperature bad-metal regime*, `condensed_matter`, `research_frontier`). It does **not** claim to solve the thermodynamic-limit ($L \to \infty$) open problem across all $(U/t, T, n)$.

## Overlap Check

Checked on `2026-12-25` via the GitHub API on `OpenRSI-Foundation/physics-commons`:
- `search/issues?q=repo:OpenRSI-Foundation/physics-commons+PC-2490` returned `3` issues (`#2517`, `#2679`, `#2699`), all for unrelated `PC-90240`.
- Zero existing submissions for `PC-2490` / `PC-002490`.

## Key Results Summary (see [proof.md](proof.md))

1. **Exact solver audit (`data/solve.py.gz`) & enhanced solver (`data/solve_fixed.py.gz`):**
   - `solve.py` has **no operator, fermion-sign, or propagation bug**: bit-exact replay (`0.00e+00`) on shards 0–4; Peierls finite-difference check $\|\partial_{a_x} H - J_x\|_F = 2.73\times 10^{-7}$ and $\|\partial_{a_x}^2 H + K_x\|_F = 1.32\times 10^{-6}$ ($\epsilon=10^{-4}$); open-$y$ `4x2` gauge invariance `5.11e-14` (`H`) and `1.53e-14` (`J_x`); `expm_multiply` vs. exact `eigh` error `1.74e-14` (imaginary time) and `8.84e-14` (real time, $t\in[0,20]$ at `U=8, beta=4`).
   - All `8` raw HPC shards (`2,048` samples, `0` NaN/Inf, `t=0` Hermiticity `< 1e-15`) are archived verbatim in `data/results_0..7.json.gz` (`3.26 MB` compressed, `8.22 MB` raw).
   - Scientific omissions of `solve.py` relative to `PC-2490` (`<K_x>/L`, `<J_x>/L`, single-particle bubble, Drude separation, grid twists, $\Delta t=0.125$ Nyquist headroom, spin-polarization metadata) are documented and remedied in `data/solve_fixed.py.gz` (backward-compatible at `0.0` diff under `--twist-mode random --dt 0.25`).
2. **Theorem 1 — Exact annealed-twist Kohn–$f$-sum–plateau identity & rational $\beta=0$ moments:**
   - Proves $\overline{\beta C_\infty}_Z = 2\overline{D_{\mathrm{Drude}}}_Z = L^{-1}\overline{\langle -K_x\rangle}_Z - \overline{f_{\mathrm{reg}}}_Z$ (exact cancellation of $Z''(a_x)$ under `solve.py`'s `exp(logweight)` weighting!), verified to `<= 3.08e-15` (down to `0.00e+00`) across all 16 `4x2` canonical ensembles, with exact `16/16` HPC-vs.-ED agreement (`|z_{C(0)}| <= 1.53`, `|z_{\sigma(0.3)}| <= 1.90`).
   - Proves exact canonical $\beta=0$ moments $M_0 = 8/7, 15/14, 10/9, 19/18$ and $M_2/U^2 = 32/49, 225/392, 50/81, 5/9$ across all 4 sectors (verified with `fractions.Fraction` and Frobenius checks to `<= 7.11e-15`).
   - Shows doped clusters put `51.8%–70.3%` of the $f$-sum rule into the ballistic Drude plateau at $\beta=4$ (causing naive $\sigma_{\mathrm{dc}}(\eta)\sim D/\eta$ divergence), whereas half-filled `U=8` Mott-insulating `s2` suppresses the Drude fraction to `0.8%–2.3%`.
3. **Theorem 2 — Exact full-vs.-bubble vertex corrections (`4x2` GC + `3x3` periodic torus):**
   - Exact `U=0` vertex vanishing across all `8` `4x2` GC ensembles (`|D_conn - D_bub| <= 1.63e-8`, `ratio = 1.000000`) and `U=0` 2D thermodynamic-limit `256x256` benchmark (`fsum_err <= 2.22e-16`).
   - Interacting `4x2` GC (`U=4,8`, `n=0.75`): bubble $f$-sum within `±2.8%` of $\langle -K_x\rangle/L$, yet vertex enhancement $\sigma_{\mathrm{full}}/\sigma_{\mathrm{bub}}$ reaches `1.22×–1.74×` at $\eta=0.5$ (`1.49×–2.25×` at $\eta=0.3$). At half-filling (`n=1.00, beta=4.0`), nonlocal self-energy effects cause the bubble to violate the $f$-sum rule by **`-44.65%`** (`U=4`) and **`-51.51%`** (`U=8`).
   - Periodic 2D `3x3` torus at $(\pi/6, \pi/6)$: at $U=8, n=8/9$ (`p=0.111`), $T=2t$ (`s6 b=0.5`), $\sigma_{\mathrm{full}}/\sigma_{\mathrm{bub}} = \mathbf{1.284}$ ($\eta=0.5$) and **$\mathbf{1.526}$** ($\eta=0.3$), directly consistent with Vučičević et al. (*PRL* **123**, 036601, 2019, `arXiv:1811.08343`) who report up to `3/2 = 1.50` enhancement at $U=10t, p=0.1, T=2t$.
4. **Theorem 3 — Windowing, TPQ non-positivity, aliasing, and $\Delta t$ bias:**
   - Strictly positive Fejér–Korovkin (Jackson) kernel (`min_rel = -4.24e-16`, sidelobe `2.67e-4`) eliminates the `-0.1070` Hann sidelobe negativity on `s4 b=4.0` (`FK_min = +1.54e-3`), while uncovering pure-state TPQ cross-term negativity inside the `U=8` Mott gap (`s2 b=4.0`: `FK_min = -9.90e-4`, `58/64` negative samples).
   - At $U=8$, `0.74%–2.14%` of the $f$-sum rule exceeds the Nyquist frequency $\omega_N = 4\pi \approx 12.566$ (`25×–160×` above $U=4$), and $\Delta t = 0.25$ causes `-23.2%` (`s2`) to `-32.4%` (`s3`) FD4 bias on $M_2$ at $\beta=4$.
5. **Theorem 4 — Exact `3x3` Shard 4 `ESS` collapse audit:**
   - Bare $U=0$ twist swing is `4.000 t` on `3x3 (4,4)` (vs. `0.944–1.072 t` on `4x2`). Exact ED on the 5 extreme twists of `s4 b=4.0` reveals a **`2.11992 t`** interacting $E_0$ swing and **`483.8x`** exact $Z(\boldsymbol{\alpha})$ ratio, directly explaining `ESS = 11.39/64` (`w_max = 0.227`).

## Contents and Data Manifest

All `.gz` archives are deterministic (`gzip -9 -n`, `mtime=0`, empty filename header); exact SHA-256 digests and raw sizes are recorded in [data/manifest.json](data/manifest.json).

- `proof.md` — full proofs, tables, audit, and verified literature citations.
- `summary.json` — structured machine-readable summary.
- `log.md` — chronological research and verification log.
- `verify.py` — pure-stdlib deterministic verifier (manifest, raw 8-shard re-aggregation, rational moments, kernel bounds, `4x2` canonical/GC and `3x3` torus checks, and **8 non-tautological fail-closed tamper tests**).
- `verify.sh` — deterministic single-threaded runner (`LC_ALL=C PYTHONHASHSEED=0 python3 -B verify.py`).
- `check_output.txt` — recorded stdout of `sh verify.sh` (verified byte-identical across two runs).
- `data/results_0.json.gz`–`data/results_7.json.gz` — all 8 verbatim raw HPC shards (`3,258,614` bytes total compressed).
- `data/solve.py.gz` — verbatim original HPC solver (`4,886` bytes raw).
- `data/solve_fixed.py.gz` — enhanced solver (`7,396` bytes raw).
- `data/analysis_bundle.json.gz` — certified audit, kernel constants, `4x2` canonical/GC ED, `U=0` thermo, and `3x3` torus ED (`188,546` bytes compressed).

## Reproduction

Requires Python 3 standard library only:

```sh
sh verify.sh
```

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
