#!/usr/bin/env python3
"""Exact grand-canonical 4x2 open-y Hubbard ED (8-pt midpoint twist avg, 4 by Px).

Computes both the connected full Kubo conductivity and the exact single-particle
current bubble across all 81 (N_up, N_dn) Fock sectors in the same grand-canonical
ensemble for U in {0, 4, 8}, n in {1.00, 0.75}, beta in {0.5, 1.0, 2.0, 4.0}.

Exact zero-bin-width bubble Drude weight D_bub is computed by sorting all raw
single-particle poles and merging only truly degenerate poles (|dE| < 1e-10,
cross-checked against |dE| < 1e-12). The smooth finite-frequency regular integral
and f-sum total (D_bub + f_reg_bub, converged to ~1e-6) use fixed-grid dw=0.02
histogram binning, setting f_reg_bub = f_tot_bub - D_bub_exact.

Reproduces ed_4x2_gc stored in data/analysis_bundle.json.gz.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from compute_all_ed import (
    BETAS, ETAS, OM_GRID, N_BINS, add_to_hist, hist_to_lorentz,
    build_4x2_sector_ops, diag_sector,
)


def bin_poles_hist(oa, wa, dw=0.02):
    lo = math.floor(float(oa.min()) / dw) * dw
    idx = np.floor((oa - lo) / dw).astype(int)
    n_b = int(idx.max()) + 1
    wsum = np.bincount(idx, weights=wa, minlength=n_b)
    nz = np.flatnonzero(wsum > 1e-14)
    w_nz = wsum[nz]
    osum = np.bincount(idx, weights=oa * wa, minlength=n_b)[nz] / w_nz
    return osum, w_nz


def exact_bub_drude_sorted(os_, ws_, beta, pref, tol):
    """Exact zero-bin-width Drude weight from sorted poles, merging gaps <= tol."""
    if len(os_) == 0:
        return 0.0, 0.0
    brk = np.empty(len(os_), dtype=bool)
    brk[0] = True
    brk[1:] = np.diff(os_) > tol
    grp = np.cumsum(brk) - 1
    n_g = int(grp[-1]) + 1
    wsum = np.bincount(grp, weights=ws_, minlength=n_g)
    nz = np.flatnonzero(wsum > 1e-14)
    wm = wsum[nz]
    om = np.bincount(grp, weights=os_ * ws_, minlength=n_g)[nz] / wm
    fa = 1.0 / (1.0 + np.exp(np.clip(beta * om, -500, 500)))
    return pref * float(np.sum((wm ** 2) * beta * fa * (1.0 - fa))), float(wm.sum())


def _diag_sector_gc(sec, projs_cache, nu, nd, U):
    """Streamlined sector diag for GC conductivity + bubble (skips unused D_b)."""
    from compute_all_ed import build_sym_projectors
    su, sd = sec[nu], sec[nd]
    K_sp = sp.kronsum(sd["K"], su["K"], format="csr")
    J_sp = sp.kronsum(sd["J"], su["J"], format="csr")
    Kx_sp = sp.kronsum(sd["Kx"], su["Kx"], format="csr")
    dbl = (su["occ"] @ sd["occ"].T).ravel()
    H_sp = K_sp + sp.diags(U * dbl, format="csr")
    key_s = (nu, nd)
    if key_s not in projs_cache:
        projs_cache[key_s] = build_sym_projectors(sec, nu, nd)
    sdata = {}
    for key, P in projs_cache[key_s].items():
        Hb = (P.conj().T @ (H_sp @ P)).toarray()
        Hb = 0.5 * (Hb + Hb.conj().T)
        ev, ec = la.eigh(Hb)
        Jb = (P.conj().T @ (J_sp @ P)).toarray()
        Jb = 0.5 * (Jb + Jb.conj().T)
        Kxb = (P.conj().T @ (Kx_sp @ P)).toarray()
        Kxb = 0.5 * (Kxb + Kxb.conj().T)
        Je = ec.conj().T @ Jb @ ec
        Kxe_diag = np.einsum("ij,ik,kj->j", ec.conj(), Kxb, ec).real
        sdata[key] = (P, ev, ec, Je, Kxe_diag, None)
    return sdata


def _worker_diag_twist(task):
    ti, ax, U, tmp_dir = task
    X, Y, L = 4, 2, 8
    t0 = time.time()
    sec = build_4x2_sector_ops(float(ax), 0.0)
    projs_cache = {}
    all_sec = {}
    ev_summary = []
    for nu in range(L + 1):
        for nd in range(L + 1):
            sd = _diag_sector_gc(sec, projs_cache, nu, nd, U)
            all_sec[(nu, nd)] = sd
            ev_summary.append((nu, nd, [v[1] for v in sd.values()]))
    c_ops = {}
    for n in range(L):
        sn, sn1 = sec[n], sec[n + 1]
        ops_i = []
        for i in range(L):
            ii = np.flatnonzero(sn["occ"][:, i] == 0)
            jj = sn1["inv"][sn["masks"][ii] ^ (1 << i)]
            sgn = (-1.0) ** sn["occ"][ii, :i].sum(axis=1)
            ops_i.append(sp.csr_matrix((sgn, (jj, ii)), shape=(len(sn1["masks"]), len(sn["masks"]))))
        c_ops[n] = ops_i
    modes = []
    for kx in range(X):
        for py_i, py in enumerate((1, -1)):
            amp = np.array([
                np.exp(-1j * 2 * np.pi * kx * (i % X) / X) * (py ** (i // X)) / math.sqrt(L)
                for i in range(L)
            ], dtype=complex)
            eps = -2.0 * math.cos(2 * np.pi * kx / X + float(ax)) - py
            vx = 2.0 * math.sin(2 * np.pi * kx / X + float(ax))
            modes.append((kx, py_i, amp, eps, vx))
    p_path = os.path.join(tmp_dir, f"tw_{int(U)}_{ti}.pkl")
    with open(p_path, "wb") as f:
        pickle.dump((float(ax), sec, all_sec, c_ops, modes), f, protocol=pickle.HIGHEST_PROTOCOL)
    return (ti, ev_summary, time.time() - t0)


def _worker_eval_twist(task):
    ti, U, tmp_dir, combos = task
    X, L = 4, 8
    p_path = os.path.join(tmp_dir, f"tw_{int(U)}_{ti}.pkl")
    with open(p_path, "rb") as f:
        ax, sec, all_sec, c_ops, modes = pickle.load(f)
    tt = time.time()
    meta = []
    for target_n, beta, mu, _ in combos:
        emin = min(
            float(ev[0] - mu * (nu + nd))
            for (nu, nd), sd in all_sec.items() for _, ev, _, _, _, _ in sd.values()
        )
        Zs = sum(
            float(np.exp(-beta * (ev - mu * (nu + nd) - emin)).sum())
            for (nu, nd), sd in all_sec.items() for _, ev, _, _, _, _ in sd.values()
        )
        lZ = -beta * emin + math.log(Zs)
        p_map = {}
        sec_wt = {}
        neg_kx = 0.0
        Jmean = 0.0
        C0_raw = 0.0
        C_inf_raw = 0.0
        f_reg = 0.0
        f_alias = 0.0
        sig_full_eta = np.zeros(len(ETAS))
        full_hist = np.zeros(N_BINS)
        for (nu, nd), sd in all_sec.items():
            sw = 0.0
            pm_s = {}
            for sk, (_, ev, _, Je, Kxe_d, _) in sd.items():
                p = np.exp(-beta * (ev - mu * (nu + nd) - emin)) / Zs
                pm_s[sk] = p
                sw += float(p.sum())
                act_m = p > 1e-13
                act = np.flatnonzero(act_m)
                if len(act) == 0:
                    continue
                neg_kx -= float(np.sum(p * Kxe_d)) / L
                Jmean += float(np.sum(p * np.diag(Je).real))
                pa = p[act]
                ea = ev[act]
                absJ2 = np.abs(Je[act, :]) ** 2
                dE = ev[None, :] - ea[:, None]
                wp = (pa[:, None] * absJ2) / L
                C0_raw += float(np.sum(wp))
                md = np.abs(dE) < 1e-10
                C_inf_raw += float(np.sum(wp[md]))
                mr = ~md
                if np.any(mr):
                    dp = pa[:, None] - p[None, :]
                    wr = np.zeros_like(dE)
                    wr[mr] = (dp[mr] / dE[mr]) * absJ2[mr] / L
                    inact = ~act_m
                    mult = np.broadcast_to(np.where(inact[None, :], 2.0, 1.0), dE.shape)
                    f_reg += float(np.sum(wr * mult))
                    f_alias += float(np.sum((wr * mult)[np.abs(dE) > 4.0 * math.pi]))
                    keep = mr & (np.abs(wr) > 1e-14)
                    if np.any(keep):
                        ok = dE[keep]
                        wk = wr[keep]
                        mk = mult[keep]
                        for ie, eta in enumerate(ETAS):
                            sig_full_eta[ie] += float(np.sum(mk * wk * eta / (ok ** 2 + eta ** 2)))
                        add_to_hist(full_hist, ok, wk)
                        ki = mk > 1.5
                        if np.any(ki):
                            add_to_hist(full_hist, -ok[ki], wk[ki])
            p_map[(nu, nd)] = pm_s
            sec_wt[(nu, nd)] = sw
        D_raw = beta * C_inf_raw
        D_conn = beta * (C_inf_raw - (Jmean ** 2) / L)
        meta.append(dict(
            lZ=lZ, neg_kx=neg_kx, D_raw=D_raw, D_conn=D_conn, f_reg=f_reg, f_alias=f_alias,
            bJm2=beta * (Jmean ** 2) / L, p_map=p_map, sec_wt=sec_wt,
            sig_full_eta=sig_full_eta,
            sig_full_conn_eta=sig_full_eta + D_conn / np.array(ETAS),
            sig_full_raw_eta=sig_full_eta + D_raw / np.array(ETAS),
            sig_full_conn_om03=hist_to_lorentz(full_hist, 0.3) + D_conn * 0.3 / (OM_GRID ** 2 + 0.09),
            sig_full_conn_om05=hist_to_lorentz(full_hist, 0.5) + D_conn * 0.5 / (OM_GRID ** 2 + 0.25),
            bub_drude=0.0, bub_drude_tol1e12=0.0, bub_drude_hist_dw02=0.0,
            bub_freg=0.0, bub_ftot=0.0, bub_falias=0.0,
            sig_bub_eta=np.zeros(len(ETAS)), bub_hist=np.zeros(N_BINS),
        ))

    for kx, py_i, amp, eps, vx in modes:
        pref = (2.0 / L) * (vx ** 2)
        for ci, (target_n, beta, mu, _) in enumerate(combos):
            ol = []
            wl = []
            for nu in range(L):
                Cm = sum(amp[i] * c_ops[nu][i] for i in range(L))
                for nd in range(L + 1):
                    if meta[ci]["sec_wt"][(nu, nd)] < 1e-11 and meta[ci]["sec_wt"][(nu + 1, nd)] < 1e-11:
                        continue
                    s0 = all_sec[(nu, nd)]
                    s1 = all_sec[(nu + 1, nd)]
                    C_full = sp.kron(Cm, sp.eye(len(sec[nd]["masks"]), format="csr"), format="csr")
                    for (kx0, p0), (P0, ev0, ec0, _, _, _) in s0.items():
                        k1 = (kx0 + kx) % X
                        p1 = p0 ^ py_i
                        if (k1, p1) not in s1:
                            continue
                        p_n = meta[ci]["p_map"][(nu, nd)][(kx0, p0)]
                        p_m = meta[ci]["p_map"][(nu + 1, nd)][(k1, p1)]
                        if p_n.max() < 1e-12 and p_m.max() < 1e-12:
                            continue
                        P1, ev1, ec1, _, _, _ = s1[(k1, p1)]
                        M = ec1.conj().T @ (P1.conj().T @ (C_full @ P0)) @ ec0
                        absM2 = np.abs(M) ** 2
                        dE0 = ev1[:, None] - ev0[None, :]
                        W = (p_n[None, :] + p_m[:, None]) * absM2
                        keep = W > 1e-13
                        if np.any(keep):
                            ol.append(dE0[keep] - mu)
                            wl.append(W[keep])
            oa = np.concatenate(ol)
            wa = np.concatenate(wl)
            del ol, wl
            # Exact zero-bin-width Drude weight (merging only degenerate poles)
            if abs(vx) > 1e-15:
                order = np.argsort(oa)
                os_ = oa[order]
                ws_ = wa[order]
                del order
                bD_10, wnorm_10 = exact_bub_drude_sorted(os_, ws_, beta, pref, 1e-10)
                bD_12, _ = exact_bub_drude_sorted(os_, ws_, beta, pref, 1e-12)
                del os_, ws_
                assert abs(wnorm_10 - 1.0) < 1e-5, f"Exact A norm err U={U} c={ci}: {wnorm_10}"
            else:
                bD_10 = bD_12 = 0.0
            meta[ci]["bub_drude"] += bD_10
            meta[ci]["bub_drude_tol1e12"] += bD_12

            # Fixed-grid dw=0.02 histogram strictly for the smooth regular integral and f_tot
            oms, wts = bin_poles_hist(oa, wa, dw=0.02)
            del oa, wa
            assert abs(wts.sum() - 1.0) < 1e-5, f"A norm err U={U} c={ci}: {wts.sum()}"
            if U == 0.0:
                assert len(oms) == 1 and abs(oms[0] - (eps - mu)) < 1e-8
            fa = 1.0 / (1.0 + np.exp(np.clip(beta * oms, -500, 500)))
            dO = oms[None, :] - oms[:, None]
            Wab = pref * (wts[:, None] * wts[None, :])
            md = np.abs(dO) < 1e-9
            bD_hist = float(np.sum((Wab * (beta * fa * (1.0 - fa))[:, None])[md]))
            meta[ci]["bub_drude_hist_dw02"] += bD_hist
            bfr_hist = 0.0
            mr = ~md
            if np.any(mr):
                df = fa[:, None] - fa[None, :]
                Km = np.zeros_like(dO)
                Km[mr] = (df[mr] / dO[mr]) * Wab[mr]
                bfr_hist = float(np.sum(Km))
                meta[ci]["bub_falias"] += float(np.sum(Km[np.abs(dO) > 4.0 * math.pi]))
                kb = mr & (Km > 1e-13)
                if np.any(kb):
                    ob = dO[kb]
                    wb = Km[kb]
                    for ie, eta in enumerate(ETAS):
                        meta[ci]["sig_bub_eta"][ie] += float(np.sum(wb * eta / (ob ** 2 + eta ** 2)))
                    add_to_hist(meta[ci]["bub_hist"], ob, wb)
            meta[ci]["bub_ftot"] += bD_hist + bfr_hist

    for m in meta:
        m["bub_freg"] = m["bub_ftot"] - m["bub_drude"]
        m["sig_bub_eta"] += m["bub_drude_hist_dw02"] / np.array(ETAS)
        m["sig_bub_om03"] = hist_to_lorentz(m["bub_hist"], 0.3) + m["bub_drude_hist_dw02"] * 0.3 / (OM_GRID ** 2 + 0.09)
        m["sig_bub_om05"] = hist_to_lorentz(m["bub_hist"], 0.5) + m["bub_drude_hist_dw02"] * 0.5 / (OM_GRID ** 2 + 0.25)
        del m["p_map"], m["sec_wt"], m["bub_hist"]
    print(f"  U={U:.0f} twist {ti + 1}/4 (ax={ax:.4f}) done in {time.time() - tt:.1f}s", flush=True)
    return ti, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="ed_4x2_gc.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--u-values", type=float, nargs="+", default=[0.0, 4.0, 8.0])
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    t0 = time.time()
    L = 8
    n_ax_half = 4  # 8-pt midpoint rule on [-pi/4, pi/4]
    axs = ((np.arange(n_ax_half) + 0.5) / n_ax_half) * (math.pi / 4.0)
    out = {}

    tmp_ctx = tempfile.TemporaryDirectory(prefix="pc2490_4x2gc_", dir=args.cache_dir)
    with tmp_ctx as tmp_dir:
        for U in args.u_values:
            tu = time.time()
            diag_tasks = [(ti, float(ax), float(U), tmp_dir) for ti, ax in enumerate(axs)]
            if args.workers > 1:
                with mp.get_context("spawn").Pool(min(args.workers, len(axs))) as pool:
                    tw_res = list(pool.map(_worker_diag_twist, diag_tasks))
            else:
                tw_res = [_worker_diag_twist(t) for t in diag_tasks]
            tw_res.sort(key=lambda x: x[0])
            ev_summaries = [r[1] for r in tw_res]
            print(f"Diagonalized U={U:.0f} ({len(axs)} sym twists x 81 sectors) in {time.time() - tu:.1f}s", flush=True)

            combos = []
            for target_n in [1.0, 0.75]:
                for beta in BETAS:
                    def eval_density(mu):
                        lZs, ns = [], []
                        for evs in ev_summaries:
                            emin = min(
                                float(ev[0] - mu * (nu + nd))
                                for nu, nd, ev_list in evs for ev in ev_list
                            )
                            Zs = 0.0
                            Navg = 0.0
                            for nu, nd, ev_list in evs:
                                for ev in ev_list:
                                    w = np.exp(-beta * (ev - mu * (nu + nd) - emin))
                                    ws = float(w.sum())
                                    Zs += ws
                                    Navg += ws * (nu + nd)
                            lZs.append(-beta * emin + math.log(Zs))
                            ns.append(Navg / (Zs * L))
                        lZa = np.array(lZs)
                        wZ = np.exp(lZa - lZa.max())
                        wZ /= wZ.sum()
                        return float(np.sum(wZ * np.array(ns)))

                    if abs(target_n - 1.0) < 1e-12:
                        mu = 0.5 * U
                        n_chk = eval_density(mu)
                        assert abs(n_chk - 1.0) < 1e-12
                    else:
                        lo, hi = -6.0, U + 2.0
                        for _ in range(70):
                            mid = 0.5 * (lo + hi)
                            if eval_density(mid) < target_n:
                                lo = mid
                            else:
                                hi = mid
                        mu = 0.5 * (lo + hi)
                        n_chk = eval_density(mu)
                        assert abs(n_chk - target_n) < 1e-9
                    combos.append((target_n, beta, mu, n_chk))

            eval_tasks = [(ti, float(U), tmp_dir, combos) for ti in range(len(axs))]
            if args.workers > 1:
                with mp.get_context("spawn").Pool(min(args.workers, len(axs))) as pool:
                    ev_res = list(pool.map(_worker_eval_twist, eval_tasks))
            else:
                ev_res = [_worker_eval_twist(t) for t in eval_tasks]
            for ti in range(len(axs)):
                os.remove(os.path.join(tmp_dir, f"tw_{int(U)}_{ti}.pkl"))
            ev_res.sort(key=lambda x: x[0])
            per_tw_all = [[ev_res[ti][1][ci] for ti in range(len(axs))] for ci in range(len(combos))]

            for ci, (target_n, beta, mu, n_chk) in enumerate(combos):
                per_tw = per_tw_all[ci]
                lZ = np.array([r["lZ"] for r in per_tw])
                wZ = np.exp(lZ - lZ.max())
                wZ /= wZ.sum()

                def az(k):
                    return float(np.sum(wZ * np.array([r[k] for r in per_tw])))

                def az_a(k):
                    return np.sum(wZ[:, None] * np.array([r[k] for r in per_tw]), axis=0)

                sf_e = az_a("sig_full_conn_eta")
                sb_e = az_a("sig_bub_eta")
                sf_q = np.mean([r["sig_full_conn_eta"] for r in per_tw], axis=0)
                sb_q = np.mean([r["sig_bub_eta"] for r in per_tw], axis=0)
                nK_Z = az("neg_kx")
                D_raw_Z = az("D_raw")
                D_conn_Z = az("D_conn")
                fR_Z = az("f_reg")
                bD_Z = az("bub_drude")
                bD12_Z = az("bub_drude_tol1e12")
                bD_hist_Z = az("bub_drude_hist_dw02")
                bft_Z = az("bub_ftot")
                bfR_Z = bft_Z - bD_Z
                assert abs(bD_Z - bD12_Z) < 1e-8, f"D_bub tol instability U={U} n={target_n} b={beta}: {bD_Z} vs {bD12_Z}"
                key = f"U{int(U)}_n{target_n:.2f}_b{beta}"
                out[key] = dict(
                    U=U, n_target=target_n, n_actual=n_chk, mu=mu, beta=beta, n_ax_sym=n_ax_half,
                    lZ_span=float(lZ.max() - lZ.min()),
                    neg_kx_Z=nK_Z, D_raw_Z=D_raw_Z, D_conn_Z=D_conn_Z, f_reg_Z=fR_Z,
                    f_tot_raw_Z=D_raw_Z + fR_Z, zdd_err_Z=abs(D_raw_Z + fR_Z - nK_Z),
                    bJm2_Z=az("bJm2"), f_alias_Z=az("f_alias"),
                    bub_drude_Z=bD_Z, bub_drude_Z_tol1e12=bD12_Z, bub_drude_Z_hist_dw02=bD_hist_Z,
                    bub_freg_Z=bfR_Z, bub_ftot_Z=bft_Z,
                    bub_fsum_diff_Z=bft_Z - nK_Z,
                    bub_falias_Z=az("bub_falias"),
                    etas=ETAS,
                    sig_full_conn_eta_Z=[round(float(x), 8) for x in sf_e],
                    sig_full_raw_eta_Z=[round(float(x), 8) for x in az_a("sig_full_raw_eta")],
                    sig_bub_eta_Z=[round(float(x), 8) for x in sb_e],
                    ratio_conn_Z=[round(float(a / b), 8) for a, b in zip(sf_e, sb_e)],
                    ratio_conn_q=[round(float(a / b), 8) for a, b in zip(sf_q, sb_q)],
                    sig_full_conn_om03_Z=[round(float(x), 8) for x in az_a("sig_full_conn_om03")],
                    sig_bub_om03_Z=[round(float(x), 8) for x in az_a("sig_bub_om03")],
                    sig_full_conn_om05_Z=[round(float(x), 8) for x in az_a("sig_full_conn_om05")],
                    sig_bub_om05_Z=[round(float(x), 8) for x in az_a("sig_bub_om05")],
                )
                print(f"[GC ] {key}: mu={mu:.4f} <-Kx>/L={nK_Z:.6f} D_c={D_conn_Z:.5f} "
                      f"D_b={bD_Z:.6f} (tol12={bD12_Z:.6f}, dw02={bD_hist_Z:.5f}) "
                      f"ratio={[round(float(a / b), 3) for a, b in zip(sf_e, sb_e)]}", flush=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dict(
            pole_drude_method="exact zero-bin-width degenerate-pole merge (|dE| <= 1e-10, checked vs 1e-12)",
            pole_drude_tol=1e-10,
            pole_drude_check_tol=1e-12,
            regular_part_pole_bin_dw=0.02,
            om_grid=[round(float(x), 4) for x in OM_GRID],
            grand_canonical_4x2=out,
        ), f, indent=1)
    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
