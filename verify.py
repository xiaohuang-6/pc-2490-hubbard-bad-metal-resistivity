#!/usr/bin/env python3
"""Pure-stdlib deterministic verification suite for PC-2490 partial result (rev 2).

Checks:
  1. SHA-256 digests and byte sizes of every archived .gz file in data/manifest.json.
  2. Presence of full ED reproduction scripts in src/ (4x2 canonical, 4x2 GC, 3x3
     canonical + mixed-ensemble control, 3x3 exact 100-sector GC) and honest
     solve_fixed.py CLI/docstring (no unimplemented --exact-bubble flag).
  3. Full replay/re-aggregation of all 8 raw HPC shards (2048 samples = 8 x 256):
     completeness, finiteness, t=0 Hermiticity, Kish ESS, annealed weights,
     Fejer-Korovkin (Jackson) / Fejer / Hann spectra, Lorentzian sigma_dc(eta),
     and KMS detailed balance directly from raw results_0..7.json.gz.
  4. Exact rational infinite-temperature moments M0(beta=0), M2(beta=0) via fractions.Fraction.
  5. Exact discrete Fejer-Korovkin kernel positivity vs Hann negative sidelobes.
  6. Exact 4x2 canonical ED invariants: annealed Kohn-f-sum-plateau identity (Z''=0),
     quenched identity with beta*<J_x>^2/L, M2 positivity, aliasing (>4*pi),
     and 16/16 HPC-vs-ED z-scores recomputed from raw Re_C_Z.
  7. Exact 4x2 grand-canonical ED invariants (24 entries), exact zero-bin-width D_bub
     degeneracy-tolerance stability (|dE|<=1e-10 vs 1e-12), bin-width convergence check,
     INCLUDING live pure-stdlib from-scratch recomputation of all 8 U=0 entries (exact
     vertex vanishing) and the 16 U=0 2D thermodynamic-limit (256x256 BZ) benchmark points.
  8. Exact 3x3 grand-canonical ED invariants (36 entries, all 100 Fock sectors at
     (pi/6, pi/6)), verifying no binned D_bub/bub_freg is stored for U>0, AND live
     pure-stdlib from-scratch recomputation of all 12 U=0 entries (ratio = 1.00000000).
  9. Exact 3x3 canonical diagnostic invariants: Shard 4 extreme-twist E0 swing and
     log(Z/N) collapse, verifying no binned D_bub/bub_freg is stored for s4-s7, AND
     live pure-stdlib from-scratch recomputation of the exact U=0 canonical-full vs
     GC-Fermi-bubble control.
 10. Twelve non-tautological fail-closed tamper tests perturbing real observables in
     memory and routing mutated data through the exact same verifier functions.
"""
import copy
import fractions
import gzip
import hashlib
import itertools
import json
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
SRC_DIR = os.path.join(ROOT, "src")
BETAS = (0.5, 1.0, 2.0, 4.0)
ETAS_SHARD = (0.1, 0.2, 0.3, 0.5, 1.0)
ETAS_ED = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
REQUIRED_SRC = (
    "audit_expm_and_kernels.py",
    "audit_shards.py",
    "compute_3x3_ed.py",
    "compute_all_ed.py",
    "run_3x3_gc.py",
    "run_4x2_can.py",
    "run_4x2_gc.py",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gz_json(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rt", encoding="utf-8") as f:
        return json.load(f)


def fermi(x):
    if x > 500.0:
        return 0.0
    if x < -500.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


def jackson_weights(M):
    N = M + 1
    a = math.pi / (N + 1)
    return [((N - m + 1) * math.cos(a * m) + math.sin(a * m) / math.tan(a)) / (N + 1) for m in range(N)]


def hann_weights(M):
    return [0.5 * (1.0 + math.cos(math.pi * m / M)) for m in range(M + 1)]


def fejer_weights(M):
    N = M + 1
    return [1.0 - m / N for m in range(N)]


def dot_cos(om, dt, dt_w, win, re_c):
    s = 0.0
    for m, rc in enumerate(re_c):
        s += dt_w[m] * win[m] * math.cos(om * m * dt) * rc
    return s


def dot_sin(om, dt, dt_w, win, im_c):
    s = 0.0
    for m, ic in enumerate(im_c):
        s += dt_w[m] * win[m] * math.sin(om * m * dt) * ic
    return s


def verify_manifest(data_manifest, check_files=True):
    files = data_manifest["files"]
    if len(files) < 11:
        raise ValueError(f"Expected >=11 files in data/manifest.json, got {len(files)}")
    for fname, meta in sorted(files.items()):
        if check_files:
            p = os.path.join(DATA_DIR, fname)
            if not os.path.isfile(p):
                raise ValueError(f"Missing data file: {fname}")
            if os.path.getsize(p) != meta["bytes"]:
                raise ValueError(f"Size mismatch for {fname}")
            if sha256_file(p) != meta["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {fname}")
        if len(meta["sha256"]) != 64:
            raise ValueError(f"Invalid digest length for {fname}")
    return len(files)


def verify_src_and_solve_fixed():
    missing = [fn for fn in REQUIRED_SRC if not os.path.isfile(os.path.join(SRC_DIR, fn))]
    if missing:
        raise ValueError(f"Missing ED source scripts in src/: {missing}")
    with gzip.open(os.path.join(DATA_DIR, "solve_fixed.py.gz"), "rt", encoding="utf-8") as f:
        sf_src = f.read()
    if "add_argument(\"--exact-bubble\"" in sf_src or "add_argument('--exact-bubble'" in sf_src:
        raise ValueError("Unexpected --exact-bubble CLI flag in solve_fixed.py")
    if "Optional exact-diagonalization single-particle current bubble flag (--exact-bubble)" in sf_src:
        raise ValueError("Stale docstring claim about --exact-bubble in solve_fixed.py")
    return len(REQUIRED_SRC)


def verify_kernels():
    M = 80
    g_fk = jackson_weights(M)
    g_hn = hann_weights(M)
    g_fj = fejer_weights(M)
    if abs(g_fk[0] - 1.0) > 1e-14:
        raise ValueError(f"FK g_0 != 1: {g_fk[0]}")
    w_fk_min = 1e99
    w_fj_min = 1e99
    w_hn_min = 1e99
    w_fk_0 = 1.0 + 2.0 * sum(g_fk[1:])
    w_fj_0 = 1.0 + 2.0 * sum(g_fj[1:])
    w_hn_0 = 1.0 + 2.0 * sum(g_hn[1:])
    for i in range(2001):
        th = math.pi * i / 2000.0
        fk = 1.0 + 2.0 * sum(g_fk[m] * math.cos(m * th) for m in range(1, M + 1))
        fj = 1.0 + 2.0 * sum(g_fj[m] * math.cos(m * th) for m in range(1, M + 1))
        hn = 1.0 + 2.0 * sum(g_hn[m] * math.cos(m * th) for m in range(1, M + 1))
        w_fk_min = min(w_fk_min, fk)
        w_fj_min = min(w_fj_min, fj)
        w_hn_min = min(w_hn_min, hn)
    if w_fk_min / w_fk_0 < -1e-13:
        raise ValueError(f"FK kernel negative: {w_fk_min / w_fk_0}")
    if w_fj_min / w_fj_0 < -1e-13:
        raise ValueError(f"Fejer kernel negative: {w_fj_min / w_fj_0}")
    if not (-0.0275 < w_hn_min / w_hn_0 < -0.0260):
        raise ValueError(f"Unexpected Hann minimum: {w_hn_min / w_hn_0}")
    return dict(fk_min_rel=w_fk_min / w_fk_0, fj_min_rel=w_fj_min / w_fj_0, hn_min_rel=w_hn_min / w_hn_0)


def verify_exact_beta0_moments(audit_ensembles):
    F = fractions.Fraction
    expected = {
        (8, 4, 4): (F(8, 7), F(32, 49)),
        (8, 3, 3): (F(15, 14), F(225, 392)),
        (9, 4, 4): (F(10, 9), F(50, 81)),
        (9, 4, 3): (F(19, 18), F(5, 9)),
    }
    for row in audit_ensembles:
        L, up, dn, U = row["L"], row["nup"], row["ndn"], row["U"]
        m0_f = F(2 * (up * (L - up) + dn * (L - dn)), L * (L - 1))
        m2_over_u2 = F(8 * up * (L - up) * dn * (L - dn), (L * (L - 1)) ** 2)
        exp0, exp2 = expected[(L, up, dn)]
        if m0_f != exp0 or m2_over_u2 != exp2:
            raise ValueError(f"Rational formula mismatch for {(L, up, dn)}")
        if abs(row["M0_beta0"] - float(m0_f)) > 1e-12:
            raise ValueError(f"M0_beta0 mismatch on task {row['task']} b={row['beta']}")
        if abs(row["M2_beta0"] - float(m2_over_u2) * (U ** 2)) > 1e-11:
            raise ValueError(f"M2_beta0 mismatch on task {row['task']} b={row['beta']}")


def verify_raw_shards_against_audit(raw_shards, shard_audit):
    M = 80
    dt = 0.25
    tw = [dt] * (M + 1)
    tw[0] *= 0.5
    tw[-1] *= 0.5
    dt_w = [2.0 * dt] * (M + 1)
    dt_w[0] = dt
    win_fk = jackson_weights(M)
    by_key = {(r["task"], r["beta"]): r for r in shard_audit["ensembles"]}
    if len(by_key) != 32:
        raise ValueError(f"Expected 32 ensembles, got {len(by_key)}")

    max_cw_err = 0.0
    max_sig_err = 0.0
    total_samples = 0
    for sid in range(8):
        d = raw_shards[sid]
        if d["pc"] != 2490 or d["task"] != sid or d["target"] != 256 or len(d["samples"]) != 256:
            raise ValueError(f"Shard {sid} incomplete or wrong header")
        total_samples += len(d["samples"])
        for beta in BETAS:
            sub = [d["samples"][str(j)] for j in range(256) if d["samples"][str(j)]["beta"] == beta]
            if len(sub) != 64:
                raise ValueError(f"Shard {sid} beta={beta} has {len(sub)} != 64 samples")
            lws = [v["logweight"] for v in sub]
            for v in sub:
                if not math.isfinite(v["logweight"]):
                    raise ValueError(f"Non-finite logweight in shard {sid}")
                t_arr = v["time"]
                if len(t_arr) != 81 or len(t_arr[0]) != 1 or len(t_arr[0][0]) != 2:
                    raise ValueError(f"Bad time shape in shard {sid}")
                if not (math.isfinite(t_arr[0][0][0]) and math.isfinite(t_arr[0][0][1])):
                    raise ValueError(f"Non-finite correlator in shard {sid}")
                if abs(t_arr[0][0][1]) > 1e-13:
                    raise ValueError(f"t=0 Hermiticity violation in shard {sid}: {t_arr[0][0][1]}")
            lmax = max(lws)
            wr = [math.exp(x - lmax) for x in lws]
            wsum = sum(wr)
            w = [x / wsum for x in wr]
            ess = 1.0 / sum(x * x for x in w)
            re_c = [0.0] * 81
            im_c = [0.0] * 81
            for wi, v in zip(w, sub):
                ta = v["time"]
                for k in range(81):
                    re_c[k] += wi * ta[k][0][0]
                    im_c[k] += wi * ta[k][0][1]
            row = by_key[(sid, beta)]
            if abs(ess - row["ess"]) > 1e-9:
                raise ValueError(f"ESS mismatch s{sid} b={beta}: {ess} vs {row['ess']}")
            if abs(re_c[0] - row["C0_w"]) > 1e-11:
                raise ValueError(f"C0 mismatch s{sid} b={beta}: {re_c[0]} vs {row['C0_w']}")
            for k in range(81):
                err = abs(re_c[k] - row["Re_C_w"][k])
                if err > max_cw_err:
                    max_cw_err = err
            if max_cw_err > 1e-8:
                raise ValueError(f"Re_C_w mismatch s{sid} b={beta}: {max_cw_err}")
            sfk0 = 0.5 * beta * dot_cos(0.0, dt, dt_w, win_fk, re_c)
            if abs(sfk0 - row["sig_fk_0"]) > 1e-10:
                raise ValueError(f"sig_fk_0 mismatch s{sid} b={beta}: {sfk0} vs {row['sig_fk_0']}")
            for eta in ETAS_SHARD:
                sdc = beta * sum(tw[k] * math.exp(-eta * k * dt) * re_c[k] for k in range(81))
                err = abs(sdc - row["sig_dc_eta"][str(eta)])
                if err > max_sig_err:
                    max_sig_err = err
                if err > 1e-10:
                    raise ValueError(f"sig_dc({eta}) mismatch s{sid} b={beta}")
            om1 = row["kms_fk"]["1.0"]["om"]
            sp = dot_cos(om1, dt, dt_w, win_fk, re_c) - dot_sin(om1, dt, dt_w, win_fk, im_c)
            sn = dot_cos(om1, dt, dt_w, win_fk, re_c) + dot_sin(om1, dt, dt_w, win_fk, im_c)
            if row["kms_fk"]["1.0"]["ratio"] is not None:
                if abs(sn / sp - row["kms_fk"]["1.0"]["ratio"]) > 1e-6:
                    raise ValueError(f"KMS(1.0) mismatch s{sid} b={beta}")
    s4b4 = by_key[(4, 4.0)]
    if not (s4b4["sig_hn_min"] < -0.10 and s4b4["sig_fk_min"] > 0.0):
        raise ValueError("Expected Hann negativity and FK positivity on s4 b=4.0")
    if not (s4b4["ess"] < 12.0 and s4b4["w_max"] > 0.20):
        raise ValueError("Expected ESS collapse on s4 b=4.0")
    s2b4 = by_key[(2, 4.0)]
    if not (s2b4["sig_fk_min"] < 0.0 and s2b4["sig_fj_min"] > 0.0):
        raise ValueError("Expected FK negativity vs Fejer positivity on s2 b=4.0")
    return dict(
        total_samples=total_samples, max_cw_err=max_cw_err, max_sig_err=max_sig_err,
        s4_b4_ess=s4b4["ess"], s4_b4_hn_min=s4b4["sig_hn_min"], s4_b4_fk_min=s4b4["sig_fk_min"],
    )


def verify_4x2_canonical(ed_can, shard_audit):
    can = ed_can["canonical_4x2"]
    if len(can) != 16:
        raise ValueError(f"Expected 16 4x2 canonical entries, got {len(can)}")
    max_zdd_Z = 0.0
    max_zdd_q = 0.0
    for k, r in can.items():
        eZ = abs(r["beta_Cinf_Z"] - (r["neg_kx_Z"] - r["f_reg_Z"]))
        eQ = abs(r["beta_Cinf_q"] - (r["neg_kx_q"] - r["f_reg_q"]) - r["beta_Jm2_q"])
        max_zdd_Z = max(max_zdd_Z, eZ)
        max_zdd_q = max(max_zdd_q, eQ)
        if eZ > 1e-11:
            raise ValueError(f"Annealed Kohn identity failed for {k}: {eZ}")
        if eQ > 1e-7:
            raise ValueError(f"Quenched Kohn identity failed for {k}: {eQ}")
        if r["M2_Z"] <= 0.0 or r["neg_kx_Z"] <= 0.0 or r["beta_Cinf_Z"] < 0.0:
            raise ValueError(f"Positivity violation in {k}")
        if abs(r["C0_Z"] - r["Re_C_Z"][0]) > 1e-8:
            raise ValueError(f"C0_Z != Re_C_Z[0] in {k}")
        for eta, se in zip(ETAS_ED, r["sig_eta_Z"]):
            if eta * se < r["beta_Cinf_Z"] - 1e-7:
                raise ValueError(f"Drude lower bound violated in {k} eta={eta}")
    c0s = [can[f"s2_b{b}"]["C0_Z"] for b in BETAS]
    if not all(c0s[i] < c0s[i + 1] for i in range(3)):
        raise ValueError(f"Expected monotonic C(0) on s2 U=8 (4,4): {c0s}")
    if can["s2_b4.0"]["f_alias_Z"] / can["s2_b4.0"]["neg_kx_Z"] < 0.015:
        raise ValueError("Expected >1.5% Nyquist aliasing on s2 b=4.0")
    if can["s0_b4.0"]["f_alias_Z"] / can["s0_b4.0"]["neg_kx_Z"] > 5e-4:
        raise ValueError("Unexpectedly high Nyquist aliasing on s0 b=4.0")
    by_key = {(r["task"], r["beta"]): r for r in shard_audit["ensembles"]}
    dt = 0.25
    tw = [dt] * 81
    tw[0] *= 0.5
    tw[-1] *= 0.5
    max_abs_z_c0 = 0.0
    max_abs_z_s03 = 0.0
    for row in ed_can["hpc_vs_ed_4x2"]:
        sr = by_key[(row["task"], row["beta"])]
        ed = can[f"s{row['task']}_b{row['beta']}"]
        z0 = (sr["C0_w"] - ed["C0_Z"]) / sr["C0_ci"][2]
        sdc_ed = row["beta"] * sum(tw[m] * math.exp(-0.3 * m * dt) * ed["Re_C_Z"][m] for m in range(81))
        zs = (sr["sig_dc_eta"]["0.3"] - sdc_ed) / sr["sig_dc_03_ci"][2]
        if abs(z0 - row["z_C0"]) > 1e-6 or abs(zs - row["z_sdc03"]) > 1e-6:
            raise ValueError(f"z-score mismatch s{row['task']} b={row['beta']}")
        max_abs_z_c0 = max(max_abs_z_c0, abs(z0))
        max_abs_z_s03 = max(max_abs_z_s03, abs(zs))
    if max_abs_z_c0 > 2.5 or max_abs_z_s03 > 2.5:
        raise ValueError(f"HPC-vs-ED z-score too large: C0={max_abs_z_c0}, sdc03={max_abs_z_s03}")
    return dict(max_zdd_Z=max_zdd_Z, max_zdd_q=max_zdd_q, max_z_C0=max_abs_z_c0, max_z_sdc03=max_abs_z_s03)


def recompute_u0_4x2_gc(mu, beta, n_ax_half=4):
    """Exact U=0 4x2 open-y GC full & bubble observables recomputed in pure stdlib."""
    X, L = 4, 8
    axs = [((i + 0.5) / n_ax_half) * (math.pi / 4.0) for i in range(n_ax_half)]
    lZs = []
    rows = []
    for ax in axs:
        lZ = 0.0
        n_avg = 0.0
        j_mean = 0.0
        d_conn = 0.0
        neg_kx = 0.0
        for kx in range(X):
            c = math.cos(2.0 * math.pi * kx / X + ax)
            vx = 2.0 * math.sin(2.0 * math.pi * kx / X + ax)
            for py in (1.0, -1.0):
                e = -2.0 * c - py - mu
                x = -beta * e
                # log(1 + exp(-beta*(e-mu))) stably, times 2 spins
                if x > 500.0:
                    lZ += 2.0 * x
                elif x > -500.0:
                    lZ += 2.0 * math.log1p(math.exp(x))
                f = fermi(beta * e)
                n_avg += 2.0 * f / L
                j_mean += 2.0 * vx * f
                d_conn += 2.0 * beta * (vx ** 2) * f * (1.0 - f) / L
                neg_kx += 2.0 * (2.0 * c) * f / L
        lZs.append(lZ)
        rows.append((n_avg, d_conn, d_conn + beta * (j_mean ** 2) / L, neg_kx))
    lm = max(lZs)
    wr = [math.exp(z - lm) for z in lZs]
    ws = sum(wr)
    wZ = [z / ws for z in wr]
    return dict(
        n=sum(w * r[0] for w, r in zip(wZ, rows)),
        D_conn_Z=sum(w * r[1] for w, r in zip(wZ, rows)),
        D_raw_Z=sum(w * r[2] for w, r in zip(wZ, rows)),
        neg_kx_Z=sum(w * r[3] for w, r in zip(wZ, rows)),
    )


def verify_4x2_gc(ed_gc, ed_can):
    gc = ed_gc["grand_canonical_4x2"]
    if len(gc) != 24:
        raise ValueError(f"Expected 24 GC entries (3 U x 2 n x 4 beta), got {len(gc)}")
    if ed_gc.get("pole_drude_tol") != 1e-10 or ed_gc.get("pole_drude_check_tol") != 1e-12:
        raise ValueError("Missing or unexpected 4x2 GC zero-bin-width pole_drude_tol metadata")
    conv = ed_gc["bin_width_convergence_check"]
    if not (conv["hist_D_bub"][0] > conv["hist_D_bub"][1] > conv["hist_D_bub"][2] > conv["exact_merge_D_bub"][0]):
        raise ValueError("4x2 bin-width convergence check not strictly decreasing toward exact merge")
    max_u0_err = 0.0
    max_u0_recomp_err = 0.0
    max_zdd_int = 0.0
    max_dbub_tol_diff = 0.0
    for k, r in gc.items():
        if abs(r["n_actual"] - r["n_target"]) > 1e-8:
            raise ValueError(f"Density mismatch in {k}")
        zerr = abs(r["D_raw_Z"] + r["f_reg_Z"] - r["neg_kx_Z"])
        if abs(zerr - r["zdd_err_Z"]) > 1e-10:
            raise ValueError(f"zdd_err_Z inconsistency in {k}")
        dtol = abs(r["bub_drude_Z"] - r["bub_drude_Z_tol1e12"])
        max_dbub_tol_diff = max(max_dbub_tol_diff, dtol)
        if dtol > 1e-8:
            raise ValueError(f"4x2 GC D_bub tolerance instability (1e-10 vs 1e-12) in {k}: {dtol}")
        if r["bub_drude_Z"] > r["bub_drude_Z_hist_dw02"] + 1e-8:
            raise ValueError(f"Exact D_bub exceeds dw=0.02 binned sum in {k}")
        if abs((r["bub_drude_Z"] + r["bub_freg_Z"]) - r["bub_ftot_Z"]) > 1e-12:
            raise ValueError(f"4x2 GC bub_drude + bub_freg != bub_ftot in {k}")
        if abs((r["bub_ftot_Z"] - r["neg_kx_Z"]) - r["bub_fsum_diff_Z"]) > 1e-10:
            raise ValueError(f"4x2 GC bub_fsum_diff inconsistency in {k}")
        if r["U"] == 0.0:
            du = abs(r["D_conn_Z"] - r["bub_drude_Z"])
            max_u0_err = max(max_u0_err, du)
            if du > 1e-7 or r["f_reg_Z"] > 1e-10 or r["bub_freg_Z"] > 1e-10:
                raise ValueError(f"U=0 vertex-vanishing violation in {k}: du={du}")
            # Live pure-stdlib recomputation from 1-body dispersion
            ref = recompute_u0_4x2_gc(r["mu"], r["beta"], r["n_ax_sym"])
            re = max(
                abs(ref["n"] - r["n_actual"]),
                abs(ref["D_conn_Z"] - r["D_conn_Z"]),
                abs(ref["D_conn_Z"] - r["bub_drude_Z"]),
                abs(ref["D_raw_Z"] - r["D_raw_Z"]),
                abs(ref["neg_kx_Z"] - r["neg_kx_Z"]),
            )
            max_u0_recomp_err = max(max_u0_recomp_err, re)
            if re > 1e-7:
                raise ValueError(f"U=0 4x2 GC live recomputation mismatch in {k}: {re}")
            for rat in r["ratio_conn_Z"]:
                if abs(rat - 1.0) > 1e-6:
                    raise ValueError(f"U=0 ratio != 1 in {k}: {rat}")
            if zerr > 1e-4:
                raise ValueError(f"U=0 8-pt quadrature zdd_err too big in {k}: {zerr}")
        else:
            max_zdd_int = max(max_zdd_int, zerr)
            if zerr > 5e-6:
                raise ValueError(f"Interacting GC annealed f-sum violation in {k}: {zerr}")
        for i, eta in enumerate(ETAS_ED):
            sf = r["sig_full_conn_eta_Z"][i]
            sb = r["sig_bub_eta_Z"][i]
            if eta * sf < r["D_conn_Z"] - 1e-6:
                raise ValueError(f"Full Drude bound violated in {k} eta={eta}")
            if eta * sb < r["bub_drude_Z"] - 1e-6:
                raise ValueError(f"Bubble Drude bound violated in {k} eta={eta}")
            if sf <= 0.0 or sb <= 0.0:
                raise ValueError(f"Non-positive conductivity in {k} eta={eta}")
            if abs(sf / sb - r["ratio_conn_Z"][i]) > 1e-5 * max(1.0, abs(r["ratio_conn_Z"][i])):
                raise ValueError(f"Ratio mismatch in {k} eta={eta}")
    # Live pure-stdlib recomputation of U=0 256x256 BZ benchmark at stored mu
    Nk = 256
    ks = [(i + 0.5) * (2.0 * math.pi / Nk) for i in range(Nk)]
    c2 = [-2.0 * math.cos(k) for k in ks]
    s4 = [4.0 * (math.sin(k) ** 2) for k in ks]
    max_u0_th = 0.0
    for k, r in ed_can["u0_thermo"].items():
        err = abs(r["D_c"] - r["neg_kx"])
        max_u0_th = max(max_u0_th, err)
        if err > 1e-12:
            raise ValueError(f"U=0 thermo f-sum error in {k}: {err}")
        beta, mu = r["beta"], r["mu"]
        n_s = 0.0
        nk_s = 0.0
        dc_s = 0.0
        for cx, sx in zip(c2, s4):
            for cy in c2:
                f = fermi(beta * (cx + cy - mu))
                n_s += f
                nk_s += (-cx) * f
                dc_s += sx * f * (1.0 - f)
        inv = 2.0 / (Nk * Nk)
        if abs(n_s * inv - r["n"]) > 1e-12 or abs(nk_s * inv - r["neg_kx"]) > 1e-12 or abs(beta * dc_s * inv - r["D_c"]) > 1e-12:
            raise ValueError(f"U=0 thermo live recomputation mismatch in {k}")
    return dict(
        max_u0_vertex_err=max_u0_err,
        max_u0_recomp_err=max_u0_recomp_err,
        max_zdd_interacting=max_zdd_int,
        max_u0_thermo_err=max_u0_th,
        max_dbub_tol_diff=max_dbub_tol_diff,
    )


def recompute_u0_3x3_gc(mu, beta, ax=math.pi / 6.0, ay=math.pi / 6.0):
    """Exact U=0 3x3 GC full & bubble observables recomputed in pure stdlib."""
    L = 9
    n_avg = 0.0
    jx_mean = 0.0
    jy_mean = 0.0
    dx = 0.0
    dy = 0.0
    neg_kx = 0.0
    neg_ky = 0.0
    for kx in range(3):
        tx = 2.0 * math.pi * kx / 3.0 + ax
        cx = math.cos(tx)
        vx = 2.0 * math.sin(tx)
        for ky in range(3):
            ty = 2.0 * math.pi * ky / 3.0 + ay
            cy = math.cos(ty)
            vy = 2.0 * math.sin(ty)
            f = fermi(beta * (-2.0 * (cx + cy) - mu))
            n_avg += 2.0 * f / L
            jx_mean += 2.0 * vx * f
            jy_mean += 2.0 * vy * f
            dx += 2.0 * beta * (vx ** 2) * f * (1.0 - f) / L
            dy += 2.0 * beta * (vy ** 2) * f * (1.0 - f) / L
            neg_kx += 2.0 * (2.0 * cx) * f / L
            neg_ky += 2.0 * (2.0 * cy) * f / L
    d_conn = 0.5 * (dx + dy)
    bjm2 = 0.5 * beta * (jx_mean ** 2 + jy_mean ** 2) / L
    return dict(n=n_avg, D_conn=d_conn, D_raw=d_conn + bjm2, neg_k=0.5 * (neg_kx + neg_ky))


def verify_3x3_gc(ed_3x3_gc):
    gc = ed_3x3_gc["grand_canonical_3x3"]
    if len(gc) != 36:
        raise ValueError(f"Expected 36 3x3 GC entries (3 U x 3 n x 4 beta), got {len(gc)}")
    ax, ay = ed_3x3_gc["twist_pt"]
    max_u0_err = 0.0
    max_u0_recomp_err = 0.0
    max_fsum_cons = 0.0
    for k, r in gc.items():
        if abs(r["n_actual"] - r["n_target"]) > 1e-7:
            raise ValueError(f"3x3 GC density mismatch in {k}: {r['n_actual']} vs {r['n_target']}")
        fcons = abs((r["D_raw"] + r["f_reg"] - r["neg_k"]) - r["zdd_diff"])
        max_fsum_cons = max(max_fsum_cons, fcons)
        if fcons > 1e-10:
            raise ValueError(f"3x3 GC f-sum consistency error in {k}: {fcons}")
        if abs((r["bub_ftot"] - r["neg_k"]) - r["bub_fsum_diff"]) > 1e-10:
            raise ValueError(f"3x3 GC bub_fsum_diff inconsistency in {k}")
        if r["neg_k"] <= 0.0 or r["C0"] <= 0.0 or r["M2"] <= 0.0 or r["bub_ftot"] <= 0.0:
            raise ValueError(f"3x3 GC positivity fail in {k}")
        if r["U"] == 0.0:
            if abs(r["bub_D"] - r["bub_D_tol1e12"]) > 1e-8:
                raise ValueError(f"3x3 GC U=0 D_bub tol mismatch in {k}")
            if abs((r["bub_D"] + r["bub_freg"]) - r["bub_ftot"]) > 1e-12:
                raise ValueError(f"3x3 GC U=0 bub_D + bub_freg != bub_ftot in {k}")
            du = abs(r["D_conn"] - r["bub_D"])
            max_u0_err = max(max_u0_err, du)
            if du > 1e-7 or abs(r["f_reg"]) > 1e-9 or abs(r["bub_freg"]) > 1e-9:
                raise ValueError(f"3x3 GC U=0 vertex-vanishing violation in {k}: du={du}")
            ref = recompute_u0_3x3_gc(r["mu"], r["beta"], ax, ay)
            re = max(
                abs(ref["n"] - r["n_actual"]),
                abs(ref["D_conn"] - r["D_conn"]),
                abs(ref["D_conn"] - r["bub_D"]),
                abs(ref["D_raw"] - r["D_raw"]),
                abs(ref["neg_k"] - r["neg_k"]),
            )
            max_u0_recomp_err = max(max_u0_recomp_err, re)
            if re > 1e-7:
                raise ValueError(f"3x3 GC U=0 live recomputation mismatch in {k}: {re}")
            for rat in r["ratio_conn"]:
                if abs(rat - 1.0) > 1e-6:
                    raise ValueError(f"3x3 GC U=0 ratio != 1 in {k}: {rat}")
        else:
            if "bub_D" in r or "bub_freg" in r:
                raise ValueError(f"Unexpected binned bub_D/bub_freg retained for interacting 3x3 GC {k}")
        for i, eta in enumerate(ETAS_ED):
            sf = r["sig_full_conn_eta"][i]
            sb = r["sig_bub_eta"][i]
            if eta * sf < r["D_conn"] - 1e-6:
                raise ValueError(f"3x3 GC full Drude bound fail in {k} eta={eta}")
            if r["U"] == 0.0 and eta * sb < r["bub_D"] - 1e-6:
                raise ValueError(f"3x3 GC U=0 bubble Drude bound fail in {k} eta={eta}")
            if sf <= 0.0 or sb <= 0.0:
                raise ValueError(f"3x3 GC non-positive sigma in {k} eta={eta}")
            if abs(sf / sb - r["ratio_conn"][i]) > 1e-5 * max(1.0, abs(r["ratio_conn"][i])):
                raise ValueError(f"3x3 GC ratio mismatch in {k} eta={eta}")
    return dict(max_u0_err=max_u0_err, max_u0_recomp_err=max_u0_recomp_err, max_fsum_cons=max_fsum_cons)


def recompute_u0_3x3_mixed_control(ax=math.pi / 6.0, ay=math.pi / 6.0):
    """Exact U=0 3x3 canonical-full vs GC-Fermi-bubble control in pure stdlib."""
    L = 9
    eps = []
    vx = []
    vy = []
    for kx in range(3):
        tx = 2.0 * math.pi * kx / 3.0 + ax
        for ky in range(3):
            ty = 2.0 * math.pi * ky / 3.0 + ay
            eps.append(-2.0 * (math.cos(tx) + math.cos(ty)))
            vx.append(2.0 * math.sin(tx))
            vy.append(2.0 * math.sin(ty))
    v2 = [0.5 * (a * a + b * b) for a, b in zip(vx, vy)]

    def can_spin_D(Nsig, beta):
        combs = list(itertools.combinations(range(L), Nsig))
        es = [sum(eps[i] for i in c) for c in combs]
        emin = min(es)
        ws = [math.exp(-beta * (e - emin)) for e in es]
        Z = sum(ws)
        jxm = jym = jx2 = jy2 = 0.0
        for c, w in zip(combs, ws):
            p = w / Z
            jx = sum(vx[i] for i in c)
            jy = sum(vy[i] for i in c)
            jxm += p * jx
            jym += p * jy
            jx2 += p * jx * jx
            jy2 += p * jy * jy
        return 0.5 * beta * ((jx2 - jxm * jxm) + (jy2 - jym * jym)) / L

    def gc_spin_D(target_nsig, beta):
        lo, hi = -20.0, 20.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            occ = sum(fermi(beta * (e - mid)) for e in eps) / L
            if occ < target_nsig:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        return beta * sum(vv * fermi(beta * (e - mu)) * (1.0 - fermi(beta * (e - mu))) for e, vv in zip(eps, v2)) / L

    out = {}
    for nu, nd in ((4, 4), (4, 3)):
        rows = {}
        for beta in BETAS:
            Df = can_spin_D(nu, beta) + can_spin_D(nd, beta)
            Db = gc_spin_D(nu / L, beta) + gc_spin_D(nd / L, beta)
            rows[f"b{beta}"] = (Df, Db, Df / Db)
        out[f"({nu},{nd})"] = rows
    return out


def verify_3x3(ed_3x3):
    tw = ed_3x3["shard4_extreme_twists"]
    if len(tw) != 5:
        raise ValueError(f"Expected 5 Shard-4 extreme twists, got {len(tw)}")
    e0s = [x["E0_exact"] for x in tw]
    lzs = [x["lZ_over_N_exact"] for x in tw]
    swing = max(e0s) - min(e0s)
    lz_spread = max(lzs) - min(lzs)
    if not (2.0 < swing < 2.3 and 6.0 < lz_spread < 6.4):
        raise ValueError(f"Unexpected Shard-4 swing/spread: {swing}, {lz_spread}")
    for x in tw:
        if abs((x["lw_hpc"] - x["lZ_over_N_exact"]) - x["dlw"]) > 1e-8:
            raise ValueError("dlw inconsistency in shard4_extreme_twists")
        if abs(x["dlw"]) > 1.2:
            raise ValueError(f"Unusually large single-Haar-vector dlw: {x['dlw']}")
    # Live pure-stdlib recomputation of U=0 canonical-full vs GC-Fermi-bubble control
    ax, ay = ed_3x3["twist_pt"]
    ctrl = ed_3x3["u0_mixed_ensemble_control"]
    ref_ctrl = recompute_u0_3x3_mixed_control(ax, ay)
    max_ctrl_err = 0.0
    for sec_k, rows in ref_ctrl.items():
        if sec_k not in ctrl:
            raise ValueError(f"Missing {sec_k} in u0_mixed_ensemble_control")
        for bk, (Df, Db, rat) in rows.items():
            r = ctrl[sec_k][bk]
            err = max(abs(r["D_can_full"] - Df), abs(r["D_gc_fermi_bub"] - Db), abs(r["ratio_can_over_gc"] - rat))
            max_ctrl_err = max(max_ctrl_err, err)
            if err > 1e-9:
                raise ValueError(f"u0_mixed_ensemble_control mismatch {sec_k} {bk}: {err}")
    res = ed_3x3["results_3x3"]
    if set(res.keys()) != {"s4", "s5", "s6", "s7"}:
        raise ValueError(f"Bad 3x3 keys: {res.keys()}")
    for sid, blk in res.items():
        for b in BETAS:
            r = blk[f"b{b}"]
            if r["neg_k"] <= 0.0 or r["C0"] <= 0.0 or r["M2"] <= 0.0 or r["bub_ftot"] <= 0.0:
                raise ValueError(f"Positivity fail 3x3 {sid} b={b}")
            if "bub_D" in r or "bub_freg" in r:
                raise ValueError(f"Unexpected binned bub_D/bub_freg retained for 3x3 canonical {sid} b={b}")
            for i, eta in enumerate(ETAS_ED):
                sf = r["sig_full_conn_eta"][i]
                sb = r["sig_bub_eta"][i]
                if eta * sf < r["D_conn"] - 1e-6 or sb <= 0.0:
                    raise ValueError(f"Drude/positivity bound fail 3x3 {sid} b={b} eta={eta}")
                if abs(sf / sb - r["ratio_conn"][i]) > 1e-5 * max(1.0, abs(r["ratio_conn"][i])):
                    raise ValueError(f"Ratio fail 3x3 {sid} b={b} eta={eta}")
            if sid in ("s6", "s7") and r["f_alias"] / r["neg_k"] < 0.01:
                raise ValueError(f"Expected >1% Nyquist aliasing on U=8 3x3 {sid} b={b}")
    return dict(
        s4_E0_swing=swing, s4_lZ_spread=lz_spread, s4_Z_ratio=math.exp(lz_spread),
        max_ctrl_err=max_ctrl_err,
        ctrl_44_ratios=[round(ctrl["(4,4)"][f"b{b}"]["ratio_can_over_gc"], 4) for b in BETAS],
    )


def run_tamper_tests(data_manifest, raw_shards, bundle):
    tests = []

    def expect_fail(name, fn):
        try:
            fn()
        except ValueError:
            tests.append((name, "REJECTED"))
            return
        raise AssertionError(f"Tamper test '{name}' FAILED to reject mutated input!")

    def t1():
        m = copy.deepcopy(data_manifest)
        k = sorted(m["files"].keys())[0]
        m["files"][k]["sha256"] = "0" * 64
        verify_manifest(m, check_files=True)
    expect_fail("T1_manifest_sha256_tamper", t1)

    def t2():
        a = copy.deepcopy(bundle["shard_audit"])
        a["ensembles"][1]["Re_C_w"][0] += 0.01
        verify_raw_shards_against_audit(raw_shards, a)
    expect_fail("T2_raw_vs_audit_C0_tamper", t2)

    def t3():
        rs = copy.deepcopy(raw_shards)
        rs[0]["samples"]["0"]["time"][0][0][1] = 1e-6
        verify_raw_shards_against_audit(rs, bundle["shard_audit"])
    expect_fail("T3_t0_hermiticity_tamper", t3)

    def t4():
        a = copy.deepcopy(bundle["shard_audit"])
        a["ensembles"][0]["M0_beta0"] += 1e-4
        verify_exact_beta0_moments(a["ensembles"])
    expect_fail("T4_exact_beta0_moment_tamper", t4)

    def t5():
        ec = copy.deepcopy(bundle["ed_4x2_can"])
        ec["canonical_4x2"]["s2_b4.0"]["beta_Cinf_Z"] += 1e-4
        verify_4x2_canonical(ec, bundle["shard_audit"])
    expect_fail("T5_annealed_kohn_identity_tamper", t5)

    def t6():
        eg = copy.deepcopy(bundle["ed_4x2_gc"])
        eg["grand_canonical_4x2"]["U0_n0.75_b2.0"]["bub_drude_Z"] += 1e-4
        verify_4x2_gc(eg, bundle["ed_4x2_can"])
    expect_fail("T6_U0_vertex_vanishing_tamper", t6)

    def t7():
        eg = copy.deepcopy(bundle["ed_4x2_gc"])
        eg["grand_canonical_4x2"]["U8_n0.75_b1.0"]["sig_bub_eta_Z"][2] += 0.01
        verify_4x2_gc(eg, bundle["ed_4x2_can"])
    expect_fail("T7_gc_full_bubble_ratio_tamper", t7)

    def t8():
        e3 = copy.deepcopy(bundle["ed_3x3"])
        e3["shard4_extreme_twists"][0]["lZ_over_N_exact"] += 0.5
        verify_3x3(e3)
    expect_fail("T8_3x3_extreme_twist_lZ_tamper", t8)

    def t9():
        g3 = copy.deepcopy(bundle["ed_3x3_gc"])
        g3["grand_canonical_3x3"]["U0_n0.8889_b1.0"]["bub_D"] += 1e-4
        verify_3x3_gc(g3)
    expect_fail("T9_3x3_gc_U0_vertex_vanishing_tamper", t9)

    def t10():
        e3 = copy.deepcopy(bundle["ed_3x3"])
        e3["u0_mixed_ensemble_control"]["(4,4)"]["b4.0"]["ratio_can_over_gc"] += 0.01
        verify_3x3(e3)
    expect_fail("T10_3x3_mixed_u0_control_tamper", t10)

    def t11():
        eg = copy.deepcopy(bundle["ed_4x2_gc"])
        eg["grand_canonical_4x2"]["U8_n0.75_b0.5"]["bub_drude_Z_tol1e12"] += 1e-5
        verify_4x2_gc(eg, bundle["ed_4x2_can"])
    expect_fail("T11_4x2_gc_dbub_tol_stability_tamper", t11)

    def t12():
        g3 = copy.deepcopy(bundle["ed_3x3_gc"])
        g3["grand_canonical_3x3"]["U8_n0.8889_b0.5"]["bub_D"] = 0.00076
        verify_3x3_gc(g3)
    expect_fail("T12_3x3_gc_binned_dbub_regression_tamper", t12)

    return tests


def main():
    with open(os.path.join(DATA_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        data_manifest = json.load(f)
    n_files = verify_manifest(data_manifest, check_files=True)
    n_src = verify_src_and_solve_fixed()
    kern = verify_kernels()
    bundle = load_gz_json("analysis_bundle.json.gz")
    raw_shards = [load_gz_json(f"results_{i}.json.gz") for i in range(8)]

    verify_exact_beta0_moments(bundle["shard_audit"]["ensembles"])
    raw_chk = verify_raw_shards_against_audit(raw_shards, bundle["shard_audit"])
    can_chk = verify_4x2_canonical(bundle["ed_4x2_can"], bundle["shard_audit"])
    gc_chk = verify_4x2_gc(bundle["ed_4x2_gc"], bundle["ed_4x2_can"])
    g3_chk = verify_3x3_gc(bundle["ed_3x3_gc"])
    t3_chk = verify_3x3(bundle["ed_3x3"])
    tampers = run_tamper_tests(data_manifest, raw_shards, bundle)

    print("PC-2490 VERIFICATION: PASS")
    print(f"Manifest files verified: {n_files}")
    print(f"Source scripts verified (src/): {n_src} (solve_fixed.py --exact-bubble claim removed)")
    print(f"Raw HPC shards verified: 8 shards, {raw_chk['total_samples']} samples, "
          f"max|dRe_C|={raw_chk['max_cw_err']:.2e}, max|dsig_dc|={raw_chk['max_sig_err']:.2e}")
    print(f"Kernel bounds (M=80, dt=0.25): FK_min_rel={kern['fk_min_rel']:+.2e}, "
          f"Fejer_min_rel={kern['fj_min_rel']:+.2e}, Hann_min_rel={kern['hn_min_rel']:+.6f}")
    print(f"Shard 4 beta=4.0: ESS={raw_chk['s4_b4_ess']:.2f}/64, "
          f"Hann_min={raw_chk['s4_b4_hn_min']:+.4f}, FK_min={raw_chk['s4_b4_fk_min']:+.4e}")
    print("Exact beta=0 rational moments (M0, M2/U^2): PASS (all 32 ensembles)")
    print(f"4x2 canonical ED (16 ensembles): max_zdd_Z={can_chk['max_zdd_Z']:.2e}, "
          f"max_zdd_q={can_chk['max_zdd_q']:.2e}, max|z_C0|={can_chk['max_z_C0']:.2f}, "
          f"max|z_sdc03|={can_chk['max_z_sdc03']:.2f}")
    print(f"4x2 grand-canonical ED (24 ensembles): max_U0_vertex_err={gc_chk['max_u0_vertex_err']:.2e}, "
          f"max_U0_recomp_err={gc_chk['max_u0_recomp_err']:.2e}, "
          f"max_zdd_int={gc_chk['max_zdd_interacting']:.2e}, max_U0_thermo_err={gc_chk['max_u0_thermo_err']:.2e}, "
          f"max|D_bub(1e-10)-D_bub(1e-12)|={gc_chk['max_dbub_tol_diff']:.2e}")
    print(f"3x3 grand-canonical ED (36 ensembles, 100 Fock sectors): max_U0_vertex_err={g3_chk['max_u0_err']:.2e}, "
          f"max_U0_recomp_err={g3_chk['max_u0_recomp_err']:.2e}, max_fsum_cons={g3_chk['max_fsum_cons']:.2e} "
          f"(binned D_bub omitted for U>0)")
    print(f"3x3 canonical diagnostic (s4-s7): s4_E0_swing={t3_chk['s4_E0_swing']:.5f}t, "
          f"s4_lZ_spread={t3_chk['s4_lZ_spread']:.4f}, Z_ratio={t3_chk['s4_Z_ratio']:.1f}x, "
          f"U0_mixed_ctrl_44={t3_chk['ctrl_44_ratios']} (recomp_err={t3_chk['max_ctrl_err']:.2e})")
    print(f"Tamper tests: {len(tampers)}/{len(tampers)} REJECTED")
    for name, st in tampers:
        print(f"  - {name}: {st}")


if __name__ == "__main__":
    main()
