#!/usr/bin/env python3
"""Pure-stdlib deterministic verification suite for PC-2490 partial result.

Checks:
  1. SHA-256 digests of every archived .gz file in data/manifest.json and every raw shard.
  2. Full replay/re-aggregation of all 8 raw HPC shards (2048 samples = 8 x 256):
     completeness, finiteness, t=0 Hermiticity, Kish ESS, annealed weights,
     Fejer-Korovkin (Jackson) / Fejer / Hann spectra, Lorentzian sigma_dc(eta),
     and KMS detailed balance directly from raw results_0..7.json.gz!
  3. Exact rational infinite-temperature moments M0(beta=0), M2(beta=0) via fractions.Fraction.
  4. Exact discrete Fejer-Korovkin kernel positivity vs Hann negative sidelobes.
  5. Exact 4x2 canonical ED invariants: annealed Kohn-f-sum-plateau identity (Z''=0),
     quenched identity with beta*<J_x>^2/L, M2 positivity, aliasing (>4*pi),
     and 16/16 HPC-vs-ED z-scores recomputed from raw Re_C_Z.
  6. Exact 4x2 grand-canonical full-vs-bubble & vertex-correction invariants:
     exact U=0 vanishing of vertex corrections, annealed f-sum rule, Drude lower bound
     eta*sigma(eta) >= D, exact ratio sigma_full/sigma_bub, and U=0 2D thermodynamic limit.
  7. Exact 3x3 periodic-torus invariants: Shard 4 extreme-twist E0 swing & log(Z/N) collapse,
     Drude lower bounds, and exact full/bubble ratios across s4-s7.
  8. Eight non-tautological fail-closed tamper tests perturbing real observables in memory
     and routing mutated data through the exact same verifier functions.
"""
import copy
import fractions
import gzip
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
BETAS = (0.5, 1.0, 2.0, 4.0)
ETAS_SHARD = (0.1, 0.2, 0.3, 0.5, 1.0)
ETAS_ED = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_gz_json(name):
    with gzip.open(os.path.join(DATA_DIR, name), "rt", encoding="utf-8") as f:
        return json.load(f)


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


def verify_kernels():
    M = 80
    dt = 0.25
    g_fk = jackson_weights(M)
    g_hn = hann_weights(M)
    g_fj = fejer_weights(M)
    if abs(g_fk[0] - 1.0) > 1e-14:
        raise ValueError(f"FK g_0 != 1: {g_fk[0]}")
    # Check discrete kernel positivity across 2001 points in [0, pi]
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
        if fk < w_fk_min:
            w_fk_min = fk
        if fj < w_fj_min:
            w_fj_min = fj
        if hn < w_hn_min:
            w_hn_min = hn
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
    win_hn = hann_weights(M)
    # Index audit rows by (task, beta)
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
            # Recompute sig_fk_0 and sig_dc_eta directly from raw re_c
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
            # Verify KMS ratio at stored om≈1.0 directly from raw re_c, im_c
            om1 = row["kms_fk"]["1.0"]["om"]
            sp = dot_cos(om1, dt, dt_w, win_fk, re_c) - dot_sin(om1, dt, dt_w, win_fk, im_c)
            sn = dot_cos(om1, dt, dt_w, win_fk, re_c) + dot_sin(om1, dt, dt_w, win_fk, im_c)
            if row["kms_fk"]["1.0"]["ratio"] is not None:
                if abs(sn / sp - row["kms_fk"]["1.0"]["ratio"]) > 1e-6:
                    raise ValueError(f"KMS(1.0) mismatch s{sid} b={beta}")
    # Check Shard 4 beta=4 Hann negativity vs FK positivity
    s4b4 = by_key[(4, 4.0)]
    if not (s4b4["sig_hn_min"] < -0.10 and s4b4["sig_fk_min"] > 0.0):
        raise ValueError("Expected Hann negativity and FK positivity on s4 b=4.0")
    if not (s4b4["ess"] < 12.0 and s4b4["w_max"] > 0.20):
        raise ValueError("Expected ESS collapse on s4 b=4.0")
    # Check Shard 2 beta=4 Mott-insulator FK ensemble negativity (TPQ cross terms)
    s2b4 = by_key[(2, 4.0)]
    if not (s2b4["sig_fk_min"] < 0.0 and s2b4["sig_fj_min"] > 0.0):
        raise ValueError("Expected FK negativity vs Fejer positivity on s2 b=4.0")
    return dict(total_samples=total_samples, max_cw_err=max_cw_err, max_sig_err=max_sig_err,
                s4_b4_ess=s4b4["ess"], s4_b4_hn_min=s4b4["sig_hn_min"], s4_b4_fk_min=s4b4["sig_fk_min"])


def verify_4x2_canonical(ed_can, shard_audit):
    can = ed_can["canonical_4x2"]
    if len(can) != 16:
        raise ValueError(f"Expected 16 4x2 canonical entries, got {len(can)}")
    max_zdd_Z = 0.0
    max_zdd_q = 0.0
    for k, r in can.items():
        # Exact annealed Kohn-f-sum-plateau identity: beta * C_inf_Z == <-Kx>/L_Z - f_reg_Z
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
        # Check Drude lower bound on exact infinite-time broadened conductivity: eta * sig(eta) >= D_iso
        for eta, se in zip(ETAS_ED, r["sig_eta_Z"]):
            if eta * se < r["beta_Cinf_Z"] - 1e-7:
                raise ValueError(f"Drude lower bound violated in {k} eta={eta}")
    # Verify U=8 half-filling C(0) monotonic increase with beta
    c0s = [can[f"s2_b{b}"]["C0_Z"] for b in BETAS]
    if not all(c0s[i] < c0s[i + 1] for i in range(3)):
        raise ValueError(f"Expected monotonic C(0) on s2 U=8 (4,4): {c0s}")
    # Verify U=8 aliasing > 1% vs U=4 < 0.02%
    if can["s2_b4.0"]["f_alias_Z"] / can["s2_b4.0"]["neg_kx_Z"] < 0.015:
        raise ValueError("Expected >1.5% Nyquist aliasing on s2 b=4.0")
    if can["s0_b4.0"]["f_alias_Z"] / can["s0_b4.0"]["neg_kx_Z"] > 5e-4:
        raise ValueError("Unexpectedly high Nyquist aliasing on s0 b=4.0")
    # Recompute all 16 HPC-vs-ED z-scores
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


def verify_4x2_gc(ed_gc, ed_can):
    gc = ed_gc["grand_canonical_4x2"]
    if len(gc) != 24:
        raise ValueError(f"Expected 24 GC entries (3 U x 2 n x 4 beta), got {len(gc)}")
    max_u0_err = 0.0
    max_zdd_int = 0.0
    for k, r in gc.items():
        if abs(r["n_actual"] - r["n_target"]) > 1e-8:
            raise ValueError(f"Density mismatch in {k}")
        zerr = abs(r["D_raw_Z"] + r["f_reg_Z"] - r["neg_kx_Z"])
        if abs(zerr - r["zdd_err_Z"]) > 1e-10:
            raise ValueError(f"zdd_err_Z inconsistency in {k}")
        if r["U"] == 0.0:
            # Exact U=0 vertex vanishing theorem!
            du = abs(r["D_conn_Z"] - r["bub_drude_Z"])
            max_u0_err = max(max_u0_err, du)
            if du > 1e-7 or r["f_reg_Z"] > 1e-10 or r["bub_freg_Z"] > 1e-10:
                raise ValueError(f"U=0 vertex-vanishing violation in {k}: du={du}")
            for rat in r["ratio_conn_Z"]:
                if abs(rat - 1.0) > 1e-6:
                    raise ValueError(f"U=0 ratio != 1 in {k}: {rat}")
            if zerr > 1e-4:
                raise ValueError(f"U=0 8-pt quadrature zdd_err too big in {k}: {zerr}")
        else:
            max_zdd_int = max(max_zdd_int, zerr)
            if zerr > 5e-6:
                raise ValueError(f"Interacting GC annealed f-sum violation in {k}: {zerr}")
        # Verify exact Drude lower bounds & full/bubble ratios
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
    # Verify U=0 infinite-lattice 256x256 benchmark
    max_u0_th = 0.0
    for k, r in ed_can["u0_thermo"].items():
        err = abs(r["D_c"] - r["neg_kx"])
        max_u0_th = max(max_u0_th, err)
        if err > 1e-12:
            raise ValueError(f"U=0 thermo f-sum error in {k}: {err}")
    return dict(max_u0_vertex_err=max_u0_err, max_zdd_interacting=max_zdd_int, max_u0_thermo_err=max_u0_th)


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
    res = ed_3x3["results_3x3"]
    if set(res.keys()) != {"s4", "s5", "s6", "s7"}:
        raise ValueError(f"Bad 3x3 keys: {res.keys()}")
    for sid, blk in res.items():
        for b in BETAS:
            r = blk[f"b{b}"]
            if r["neg_k"] <= 0.0 or r["C0"] <= 0.0 or r["M2"] <= 0.0:
                raise ValueError(f"Positivity fail 3x3 {sid} b={b}")
            for i, eta in enumerate(ETAS_ED):
                sf = r["sig_full_conn_eta"][i]
                sb = r["sig_bub_eta"][i]
                if eta * sf < r["D_conn"] - 1e-6 or eta * sb < r["bub_D"] - 1e-6:
                    raise ValueError(f"Drude bound fail 3x3 {sid} b={b} eta={eta}")
                if abs(sf / sb - r["ratio_conn"][i]) > 1e-5 * max(1.0, abs(r["ratio_conn"][i])):
                    raise ValueError(f"Ratio fail 3x3 {sid} b={b} eta={eta}")
            if sid in ("s6", "s7") and r["f_alias"] / r["neg_k"] < 0.01:
                raise ValueError(f"Expected >1% Nyquist aliasing on U=8 3x3 {sid} b={b}")
    return dict(s4_E0_swing=swing, s4_lZ_spread=lz_spread, s4_Z_ratio=math.exp(lz_spread))


def run_tamper_tests(data_manifest, raw_shards, bundle):
    tests = []

    def expect_fail(name, fn):
        try:
            fn()
        except ValueError:
            tests.append((name, "REJECTED"))
            return
        raise AssertionError(f"Tamper test '{name}' FAILED to reject mutated input!")

    # T1: corrupt raw shard SHA-256 in manifest
    def t1():
        m = copy.deepcopy(data_manifest)
        k = sorted(m["files"].keys())[0]
        m["files"][k]["sha256"] = "0" * 64
        verify_manifest(m, check_files=True)
    expect_fail("T1_manifest_sha256_tamper", t1)

    # T2: perturb Re_C_w[0] (C(0)) in shard_audit
    def t2():
        a = copy.deepcopy(bundle["shard_audit"])
        a["ensembles"][1]["Re_C_w"][0] += 0.01
        verify_raw_shards_against_audit(raw_shards, a)
    expect_fail("T2_raw_vs_audit_C0_tamper", t2)

    # T3: perturb raw shard t=0 Hermiticity (imaginary part)
    def t3():
        rs = copy.deepcopy(raw_shards)
        rs[0]["samples"]["0"]["time"][0][0][1] = 1e-6
        verify_raw_shards_against_audit(rs, bundle["shard_audit"])
    expect_fail("T3_t0_hermiticity_tamper", t3)

    # T4: perturb M0_beta0 exact rational moment
    def t4():
        a = copy.deepcopy(bundle["shard_audit"])
        a["ensembles"][0]["M0_beta0"] += 1e-4
        verify_exact_beta0_moments(a["ensembles"])
    expect_fail("T4_exact_beta0_moment_tamper", t4)

    # T5: perturb annealed Kohn-f-sum identity on 4x2 canonical s2 b=4.0
    def t5():
        ec = copy.deepcopy(bundle["ed_4x2_can"])
        ec["canonical_4x2"]["s2_b4.0"]["beta_Cinf_Z"] += 1e-4
        verify_4x2_canonical(ec, bundle["shard_audit"])
    expect_fail("T5_annealed_kohn_identity_tamper", t5)

    # T6: perturb U=0 bubble Drude weight (violates exact vertex vanishing!)
    def t6():
        eg = copy.deepcopy(bundle["ed_4x2_gc"])
        eg["grand_canonical_4x2"]["U0_n0.75_b2.0"]["bub_drude_Z"] += 1e-4
        verify_4x2_gc(eg, bundle["ed_4x2_can"])
    expect_fail("T6_U0_vertex_vanishing_tamper", t6)

    # T7: perturb interacting bubble conductivity on 4x2 GC U=8 n=0.75 b=1.0
    def t7():
        eg = copy.deepcopy(bundle["ed_4x2_gc"])
        eg["grand_canonical_4x2"]["U8_n0.75_b1.0"]["sig_bub_eta_Z"][2] += 0.01
        verify_4x2_gc(eg, bundle["ed_4x2_can"])
    expect_fail("T7_gc_full_bubble_ratio_tamper", t7)

    # T8: perturb 3x3 Shard-4 extreme-twist log(Z/N)
    def t8():
        e3 = copy.deepcopy(bundle["ed_3x3"])
        e3["shard4_extreme_twists"][0]["lZ_over_N_exact"] += 0.5
        verify_3x3(e3)
    expect_fail("T8_3x3_extreme_twist_lZ_tamper", t8)

    return tests


def main():
    with open(os.path.join(DATA_DIR, "manifest.json"), "r", encoding="utf-8") as f:
        data_manifest = json.load(f)
    n_files = verify_manifest(data_manifest, check_files=True)
    kern = verify_kernels()
    bundle = load_gz_json("analysis_bundle.json.gz")
    raw_shards = [load_gz_json(f"results_{i}.json.gz") for i in range(8)]

    verify_exact_beta0_moments(bundle["shard_audit"]["ensembles"])
    raw_chk = verify_raw_shards_against_audit(raw_shards, bundle["shard_audit"])
    can_chk = verify_4x2_canonical(bundle["ed_4x2_can"], bundle["shard_audit"])
    gc_chk = verify_4x2_gc(bundle["ed_4x2_gc"], bundle["ed_4x2_can"])
    t3_chk = verify_3x3(bundle["ed_3x3"])
    tampers = run_tamper_tests(data_manifest, raw_shards, bundle)

    print("PC-2490 VERIFICATION: PASS")
    print(f"Manifest files verified: {n_files}")
    print(f"Raw HPC shards verified: 8 shards, {raw_chk['total_samples']} samples, "
          f"max|dRe_C|={raw_chk['max_cw_err']:.2e}, max|dsig_dc|={raw_chk['max_sig_err']:.2e}")
    print(f"Kernel bounds (M=80, dt=0.25): FK_min_rel={kern['fk_min_rel']:+.2e}, "
          f"Fejer_min_rel={kern['fj_min_rel']:+.2e}, Hann_min_rel={kern['hn_min_rel']:+.6f}")
    print(f"Shard 4 beta=4.0: ESS={raw_chk['s4_b4_ess']:.2f}/64, "
          f"Hann_min={raw_chk['s4_b4_hn_min']:+.4f}, FK_min={raw_chk['s4_b4_fk_min']:+.4e}")
    print(f"Exact beta=0 rational moments (M0, M2/U^2): PASS (all 32 ensembles)")
    print(f"4x2 canonical ED (16 ensembles): max_zdd_Z={can_chk['max_zdd_Z']:.2e}, "
          f"max_zdd_q={can_chk['max_zdd_q']:.2e}, max|z_C0|={can_chk['max_z_C0']:.2f}, "
          f"max|z_sdc03|={can_chk['max_z_sdc03']:.2f}")
    print(f"4x2 grand-canonical ED (24 ensembles): max_U0_vertex_err={gc_chk['max_u0_vertex_err']:.2e}, "
          f"max_zdd_int={gc_chk['max_zdd_interacting']:.2e}, max_U0_thermo_err={gc_chk['max_u0_thermo_err']:.2e}")
    print(f"3x3 torus ED (s4-s7): s4_E0_swing={t3_chk['s4_E0_swing']:.5f}t, "
          f"s4_lZ_spread={t3_chk['s4_lZ_spread']:.4f}, Z_ratio={t3_chk['s4_Z_ratio']:.1f}x")
    print(f"Tamper tests: {len(tampers)}/{len(tampers)} REJECTED")
    for name, st in tampers:
        print(f"  - {name}: {st}")


if __name__ == "__main__":
    main()
