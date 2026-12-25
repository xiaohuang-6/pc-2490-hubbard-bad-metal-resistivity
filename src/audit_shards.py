#!/usr/bin/env python3
"""Raw 8-shard forensic audit for PC-2490 (reads data/results_0..7.json.gz)."""
import argparse
import gzip
import hashlib
import json
import math
import os
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jackson_kernel(M):
    N = M + 1
    m = np.arange(N, dtype=float)
    a = np.pi / (N + 1)
    return ((N - m + 1) * np.cos(a * m) + np.sin(a * m) / np.tan(a)) / (N + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data"))
    ap.add_argument("--output", default="shard_audit.json")
    args = ap.parse_args()

    manifest = {}
    for fn in [f"results_{i}.json.gz" for i in range(8)] + ["solve.py.gz", "solve_fixed.py.gz"]:
        p = os.path.join(args.data_dir, fn)
        manifest[fn] = dict(bytes=os.path.getsize(p), sha256=sha256_file(p))

    M = 80
    dt = 0.25
    t = np.arange(M + 1) * dt
    T_max = t[-1]
    tw = np.full(M + 1, dt)
    tw[0] *= 0.5
    tw[-1] *= 0.5
    win_fk = jackson_kernel(M)
    win_fejer = 1.0 - np.arange(M + 1) / (M + 1)
    win_hann = 0.5 * (1.0 + np.cos(np.pi * t / T_max))
    om_grid = np.linspace(0.0, 4.0 * np.pi, 257)
    cos_mat = np.cos(np.outer(om_grid, t))
    sin_mat = np.sin(np.outer(om_grid, t))
    dt_w = np.full(M + 1, 2.0 * dt)
    dt_w[0] = dt

    etas = [0.1, 0.2, 0.3, 0.5, 1.0]
    exp_etas = {e: tw * np.exp(-e * t) for e in etas}
    rng = np.random.default_rng(20261225)
    n_boot = 2000

    ensembles = []
    for sid in range(8):
        with gzip.open(os.path.join(args.data_dir, f"results_{sid}.json.gz"), "rt", encoding="utf-8") as f:
            d = json.load(f)
        assert d["pc"] == 2490 and d["task"] == sid and d["target"] == 256 and len(d["samples"]) == 256
        s0 = d["samples"]["0"]
        X, Y, U, up, dn, N_dim = s0["X"], s0["Y"], s0["U"], s0["nup"], s0["ndn"], s0["N"]
        L = X * Y
        M0_b0 = 2.0 * (up * (L - up) + dn * (L - dn)) / (L * (L - 1))
        M2_b0 = 8.0 * (U ** 2) * up * (L - up) * dn * (L - dn) / ((L * (L - 1)) ** 2)

        for beta in [0.5, 1.0, 2.0, 4.0]:
            sub = [d["samples"][str(j)] for j in range(256) if d["samples"][str(j)]["beta"] == beta]
            assert len(sub) == 64
            lw = np.array([v["logweight"] for v in sub], float)
            w_raw = np.exp(lw - lw.max())
            w = w_raw / w_raw.sum()
            ess = float(1.0 / np.sum(w ** 2))
            w_max = float(w.max())
            C = np.array([[x[0][0] + 1j * x[0][1] for x in v["time"]] for v in sub])
            assert np.isfinite(C).all() and np.isfinite(lw).all()
            Cw = (w[:, None] * C).sum(axis=0)
            Cu = C.mean(axis=0)
            im0_max = float(np.max(np.abs(C[:, 0].imag)))
            late_re = float(np.mean(Cw.real[40:]))
            late_std = float(np.std(Cw.real[40:]))
            late15_re = float(np.mean(Cw.real[60:]))
            fac_sym = np.where(om_grid > 0, np.tanh(0.5 * beta * om_grid) / np.where(om_grid > 0, om_grid, 1.0), 0.5 * beta)
            S_fk = cos_mat @ (dt_w * win_fk * Cw.real)
            S_fj = cos_mat @ (dt_w * win_fejer * Cw.real)
            S_hn = cos_mat @ (dt_w * win_hann * Cw.real)
            sig_fk = fac_sym * S_fk
            sig_fj = fac_sym * S_fj
            sig_hn = fac_sym * S_hn
            S_pos_fk = cos_mat @ (dt_w * win_fk * Cw.real) - sin_mat @ (dt_w * win_fk * Cw.imag)
            S_neg_fk = cos_mat @ (dt_w * win_fk * Cw.real) + sin_mat @ (dt_w * win_fk * Cw.imag)
            kms = {}
            for om_t in [0.5, 1.0, 2.0]:
                idx = int(round(om_t / (om_grid[1] - om_grid[0])))
                kms[str(om_t)] = dict(
                    om=float(om_grid[idx]),
                    ratio=float(S_neg_fk[idx] / S_pos_fk[idx]) if abs(S_pos_fk[idx]) > 1e-12 else None,
                    exact=float(math.exp(-beta * om_grid[idx])),
                )
            sig_dc = {str(e): float(beta * np.sum(exp_etas[e] * Cw.real)) for e in etas}
            neg_kx_fk = float(2.0 / np.pi * np.trapezoid(sig_fk, om_grid))
            idx_b = rng.integers(0, 64, size=(n_boot, 64))
            wb_raw = w_raw[idx_b]
            wb = wb_raw / wb_raw.sum(axis=1, keepdims=True)
            c0_s = C[:, 0].real
            cl_s = C[:, 40:].real.mean(axis=1)
            sfk0_s = (0.5 * beta) * (dt_w * win_fk) @ C.real.T
            sdc_03_s = beta * exp_etas[0.3] @ C.real.T

            def ci(arr):
                bs = np.sum(wb * arr[idx_b], axis=1)
                return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(np.std(bs))]

            def loo(arr):
                pt = float(np.sum(w * arr))
                mx = 0.0
                for k in range(64):
                    wk = np.delete(w_raw, k)
                    wk /= wk.sum()
                    ak = np.delete(arr, k)
                    mx = max(mx, abs(float(np.sum(wk * ak)) - pt))
                return float(mx)

            S_fk_samp = (C.real * (dt_w * win_fk)[None, :]) @ cos_mat.T
            n_neg_fk = int(np.sum(np.min(S_fk_samp, axis=1) < -1e-10))
            M2_fd2 = float(2.0 * (Cw[0].real - Cw[1].real) / (dt ** 2))
            M2_fd4 = float((2.5 * Cw[0].real - (8.0 / 3.0) * Cw[1].real + (1.0 / 6.0) * Cw[2].real) / (dt ** 2))
            ensembles.append(dict(
                task=sid, X=X, Y=Y, L=L, U=U, nup=up, ndn=dn, N_dim=N_dim,
                n_fill=round((up + dn) / L, 6), Sz=0.5 * (up - dn),
                beta=beta, T=1.0 / beta, n_samples=64,
                lw_min=float(lw.min()), lw_max=float(lw.max()), lw_spread=float(lw.max() - lw.min()),
                ess=ess, w_max=w_max, im0_max=im0_max,
                M0_beta0=M0_b0, M2_beta0=M2_b0, M2_fd2=M2_fd2, M2_fd4=M2_fd4,
                C0_w=float(Cw[0].real), C0_u=float(Cu[0].real), C0_ci=ci(c0_s), C0_loo=loo(c0_s),
                C_late10_20=late_re, C_late10_20_std=late_std, C_late10_20_ci=ci(cl_s), C_late10_20_loo=loo(cl_s),
                C_late15_20=late15_re, beta_C_late10_20=beta * late_re,
                sig_fk_0=float(sig_fk[0]), sig_fk_0_ci=ci(sfk0_s), sig_fk_0_loo=loo(sfk0_s),
                sig_fk_min=float(sig_fk.min()), sig_fj_min=float(sig_fj.min()), sig_hn_min=float(sig_hn.min()),
                n_neg_fk_samples=n_neg_fk, sig_dc_eta=sig_dc, sig_dc_03_ci=ci(sdc_03_s),
                neg_kx_fk=neg_kx_fk, kms_fk=kms,
                Re_C_w=[round(float(x), 10) for x in Cw.real],
                Im_C_w=[round(float(x), 10) for x in Cw.imag],
                sig_fk_grid=[round(float(x), 10) for x in sig_fk[::4]],
                sig_hn_grid=[round(float(x), 10) for x in sig_hn[::4]],
            ))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dict(
            manifest=manifest,
            om_grid_sub=[round(float(x), 10) for x in om_grid[::4]],
            t_grid=[round(float(x), 4) for x in t],
            ensembles=ensembles,
        ), f, indent=1)
    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes)")


if __name__ == "__main__":
    main()
