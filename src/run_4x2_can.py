#!/usr/bin/env python3
"""Exact 4x2 canonical ED (16-pt midpoint twist rule, 8 by Px) + U=0 thermo + HPC comparison.

Reproduces ed_4x2_can stored in data/analysis_bundle.json.gz.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, THIS_DIR)
from compute_all_ed import (
    BETAS, OM_GRID, T_GRID,
    build_4x2_sector_ops, diag_sector,
    eval_canonical_from_sdata, run_u0_thermo,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default=os.path.join(REPO_ROOT, "data", "analysis_bundle.json.gz"))
    ap.add_argument("--output", default="ed_4x2_can.json")
    args = ap.parse_args()

    t0 = time.time()
    sec_fd = build_4x2_sector_ops(0.23, 0.0)
    su = sec_fd[3]
    K_sp = sp.kronsum(su["K"], su["K"], format="csr")
    J_sp = sp.kronsum(su["J"], su["J"], format="csr")
    Kx_sp = sp.kronsum(su["Kx"], su["Kx"], format="csr")
    dbl = (su["occ"] @ su["occ"].T).ravel().astype(float)
    H_sp = K_sp + sp.diags(8.0 * dbl, format="csr")
    ep = 1e-4
    sec_p = build_4x2_sector_ops(0.23 + ep, 0.0)
    sec_m = build_4x2_sector_ops(0.23 - ep, 0.0)
    Hp = sp.kronsum(sec_p[3]["K"], sec_p[3]["K"], format="csr") + sp.diags(8.0 * dbl, format="csr")
    Hm = sp.kronsum(sec_m[3]["K"], sec_m[3]["K"], format="csr") + sp.diags(8.0 * dbl, format="csr")
    fd_j = float(sla.norm((Hp - Hm) / (2 * ep) - J_sp))
    fd_k = float(sla.norm((Hp - 2 * H_sp + Hm) / (ep ** 2) + Kx_sp))
    sec_ay = build_4x2_sector_ops(0.23, 1.23)
    Hay = sp.kronsum(sec_ay[3]["K"], sec_ay[3]["K"], format="csr") + sp.diags(8.0 * dbl, format="csr")
    Jay = sp.kronsum(sec_ay[3]["J"], sec_ay[3]["J"], format="csr")
    y_up = (su["occ"] * (np.arange(8) // 4)).sum(axis=1)
    G = sp.diags(np.exp(1j * 1.23 * (y_up[:, None] + y_up[None, :]).ravel()), format="csr")
    gauge_H = float(sla.norm(G @ H_sp @ G.conj().T - Hay))
    gauge_J = float(sla.norm(G @ J_sp @ G.conj().T - Jay))
    print(f"Checks: FD_J={fd_j:.2e} FD_Kx={fd_k:.2e} gauge_H={gauge_H:.2e} gauge_J={gauge_J:.2e}", flush=True)

    # 8 positive twists = 16-pt midpoint rule on [-pi/4, pi/4]
    n_ax_half = 8
    axs = ((np.arange(n_ax_half) + 0.5) / n_ax_half) * (math.pi / 4.0)
    projs_cache = {}
    can_out = {}
    for U, n_p, sid in [(4.0, 4, 0), (4.0, 3, 1), (8.0, 4, 2), (8.0, 3, 3)]:
        ts = time.time()
        per_ax = []
        for ax in axs:
            sec = build_4x2_sector_ops(float(ax), 0.0)
            sdata = diag_sector(sec, projs_cache, n_p, n_p, U)
            per_ax.append(eval_canonical_from_sdata(sdata, BETAS))
        for beta in BETAS:
            lZ = np.array([r[beta]["lZ"] for r in per_ax])
            wZ = np.exp(lZ - lZ.max())
            wZ /= wZ.sum()
            wq = np.full(n_ax_half, 1.0 / n_ax_half)

            def avg(k, w):
                return float(np.sum(w * np.array([r[beta][k] for r in per_ax])))

            def avg_a(k, w):
                return np.sum(w[:, None] * np.array([r[beta][k] for r in per_ax]), axis=0)

            nK_Z = avg("neg_kx", wZ)
            bC_Z = avg("beta_Cinf", wZ)
            fR_Z = avg("f_reg", wZ)
            nK_q = avg("neg_kx", wq)
            bC_q = avg("beta_Cinf", wq)
            fR_q = avg("f_reg", wq)
            Jm2_q = beta * float(np.mean([(r[beta]["Jmean"] ** 2) / 8.0 for r in per_ax]))
            Jm2_Z = beta * float(np.sum(wZ * np.array([(r[beta]["Jmean"] ** 2) / 8.0 for r in per_ax])))
            Ct_Z = avg_a("C_t", wZ)
            Ct_q = avg_a("C_t", wq)
            can_out[f"s{sid}_b{beta}"] = dict(
                task=sid, U=U, nup=n_p, ndn=n_p, beta=beta, n_ax_sym=n_ax_half,
                lZ_span=float(lZ.max() - lZ.min()),
                ESS_twist_frac=float(1.0 / (n_ax_half * np.sum(wZ ** 2))),
                E_per_site_Z=avg("E_per_site", wZ), dbl_Z=avg("dbl", wZ),
                neg_kx_Z=nK_Z, beta_Cinf_Z=bC_Z, f_reg_Z=fR_Z, f_alias_Z=avg("f_alias", wZ),
                zdd_err_Z=abs(bC_Z - (nK_Z - fR_Z)),
                C0_Z=avg("C0", wZ), M2_Z=avg("M2", wZ), beta_Jm2_Z=Jm2_Z,
                neg_kx_q=nK_q, beta_Cinf_q=bC_q, f_reg_q=fR_q, f_alias_q=avg("f_alias", wq),
                C0_q=avg("C0", wq), M2_q=avg("M2", wq), beta_Jm2_q=Jm2_q,
                zdd_err_q=abs(bC_q - (nK_q - fR_q) - Jm2_q),
                sig_eta_Z=[round(float(x), 8) for x in avg_a("sig_eta", wZ)],
                sig_eta_q=[round(float(x), 8) for x in avg_a("sig_eta", wq)],
                sig_om_03_Z=[round(float(x), 8) for x in avg_a("sig_om_03", wZ)],
                sig_om_05_Z=[round(float(x), 8) for x in avg_a("sig_om_05", wZ)],
                Re_C_Z=[round(float(x), 10) for x in Ct_Z.real],
                Im_C_Z=[round(float(x), 10) for x in Ct_Z.imag],
                Re_C_q=[round(float(x), 10) for x in Ct_q.real],
            )
            r = can_out[f"s{sid}_b{beta}"]
            print(f"[CAN] s{sid} U={U:.0f} ({n_p},{n_p}) b={beta}: <-Kx>/L={nK_Z:.6f} "
                  f"D_iso_Z={bC_Z:.6f} fR_Z={fR_Z:.6f} zdd_err={r['zdd_err_Z']:.2e}", flush=True)
        print(f"  (s{sid} done in {time.time() - ts:.1f}s)", flush=True)

    u0_out = run_u0_thermo()
    with gzip.open(args.bundle, "rt", encoding="utf-8") as f:
        sa = json.load(f)["shard_audit"]
    hpc_cmp = []
    tw = np.full(81, 0.25)
    tw[0] *= 0.5
    tw[-1] *= 0.5
    for row in sa["ensembles"]:
        if row["X"] != 4:
            continue
        ed = can_out[f"s{row['task']}_b{row['beta']}"]
        c0_se = row["C0_ci"][2]
        s03_se = row["sig_dc_03_ci"][2]
        sdc03_ed_trunc = row["beta"] * float(np.sum(tw * np.exp(-0.3 * T_GRID) * np.array(ed["Re_C_Z"])))
        z_c0 = (row["C0_w"] - ed["C0_Z"]) / c0_se if c0_se > 0 else 0.0
        z_s03 = (row["sig_dc_eta"]["0.3"] - sdc03_ed_trunc) / s03_se if s03_se > 0 else 0.0
        hpc_cmp.append(dict(
            task=row["task"], beta=row["beta"],
            C0_hpc=row["C0_w"], C0_ed=ed["C0_Z"], C0_se=c0_se, z_C0=z_c0,
            sdc03_hpc=row["sig_dc_eta"]["0.3"], sdc03_ed_trunc=sdc03_ed_trunc,
            sdc03_se=s03_se, z_sdc03=z_s03,
        ))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dict(
            checks=dict(fd_J_eps1e4=fd_j, fd_Kx_eps1e4=fd_k, gauge_H=gauge_H, gauge_J=gauge_J),
            om_grid=[round(float(x), 4) for x in OM_GRID],
            t_grid=[round(float(x), 4) for x in T_GRID],
            canonical_4x2=can_out, u0_thermo=u0_out, hpc_vs_ed_4x2=hpc_cmp,
        ), f, indent=1)
    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
