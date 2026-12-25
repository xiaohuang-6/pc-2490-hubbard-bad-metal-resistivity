#!/usr/bin/env python3
"""Exact (kx, ky) translation-symmetry-blocked canonical ED for 3x3 periodic Hubbard torus.

Computes:
  1. Extreme-twist E_0(ax, ay) and log(Z/N) for Shard 4 (U=4, (4,4), beta=4),
     explaining Kish ESS = 11.39/64 collapse.
  2. Canonical s4-s7 observables (<-K>/L, D_conn, f_reg, f_alias, C0, M2) at
     (pi/6, pi/6), together with the mixed-ensemble bubble diagnostic (which uses
     grand-canonical Fermi functions and therefore is NOT a pure vertex correction).
  3. Exact U=0 mixed-ensemble control demonstrating that canonical-full / GC-Fermi-bubble
     deviates from 1 even at U=0 (where vertex corrections vanish).

For pure same-ensemble vertex corrections on the 3x3 torus, see src/run_3x3_gc.py.
"""
import argparse
import gzip
import itertools
import json
import math
import multiprocessing as mp
import os
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
BETAS = [0.5, 1.0, 2.0, 4.0]
ETAS = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
OM_GRID = np.linspace(0.0, 12.0, 121)
BIN_MIN, BIN_MAX, BIN_DW = -35.0, 35.0, 0.01
N_BINS = int(round((BIN_MAX - BIN_MIN) / BIN_DW))
BIN_CENTERS = BIN_MIN + (np.arange(N_BINS) + 0.5) * BIN_DW


def add_to_hist(hist, ok, wk):
    idx = np.floor((ok - BIN_MIN) / BIN_DW).astype(int)
    m = (idx >= 0) & (idx < N_BINS)
    if np.any(m):
        hist += np.bincount(idx[m], weights=wk[m], minlength=N_BINS)


def hist_to_lorentz(hist, eta):
    nz = np.flatnonzero(np.abs(hist) > 1e-18)
    if len(nz) == 0:
        return np.zeros(len(OM_GRID))
    ok = BIN_CENTERS[nz]
    wk = hist[nz]
    diff = OM_GRID[:, None] - ok[None, :]
    return np.sum(wk[None, :] * eta / (diff ** 2 + eta ** 2), axis=1)


def compute_u0_mixed_ensemble_control(ax=math.pi / 6.0, ay=math.pi / 6.0):
    """Exact U=0 3x3 canonical-full vs GC-Fermi-bubble control."""
    L = 9
    eps = np.array([
        -2.0 * (math.cos(2 * math.pi * kx / 3.0 + ax) + math.cos(2 * math.pi * ky / 3.0 + ay))
        for kx in range(3) for ky in range(3)
    ])
    vx = np.array([2.0 * math.sin(2 * math.pi * kx / 3.0 + ax) for kx in range(3) for ky in range(3)])
    vy = np.array([2.0 * math.sin(2 * math.pi * ky / 3.0 + ay) for kx in range(3) for ky in range(3)])
    v2 = 0.5 * (vx ** 2 + vy ** 2)

    def can_spin_D(Nsig, beta):
        combs = list(itertools.combinations(range(L), Nsig))
        occ = np.zeros((len(combs), L))
        for r, c in enumerate(combs):
            occ[r, list(c)] = 1.0
        E = occ @ eps
        E -= E.min()
        p = np.exp(-beta * E)
        p /= p.sum()
        Jx = occ @ vx
        Jy = occ @ vy
        Dx = beta * (np.sum(p * Jx ** 2) - (np.sum(p * Jx)) ** 2) / L
        Dy = beta * (np.sum(p * Jy ** 2) - (np.sum(p * Jy)) ** 2) / L
        return float(0.5 * (Dx + Dy))

    def gc_spin_D(target_nsig, beta):
        lo, hi = -20.0, 20.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mid), -500, 500)))
            if f.mean() < target_nsig:
                lo = mid
            else:
                hi = mid
        mu = 0.5 * (lo + hi)
        f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mu), -500, 500)))
        return float(beta * np.sum(v2 * f * (1.0 - f)) / L), float(mu)

    ctrl = {}
    for nu, nd in [(4, 4), (4, 3)]:
        rows = {}
        for beta in BETAS:
            Df = can_spin_D(nu, beta) + can_spin_D(nd, beta)
            Du, mu_u = gc_spin_D(nu / L, beta)
            Dd, mu_d = gc_spin_D(nd / L, beta)
            Db = Du + Dd
            rows[f"b{beta}"] = dict(
                D_can_full=Df, D_gc_fermi_bub=Db,
                ratio_can_over_gc=Df / Db,
                mu_up=mu_u, mu_dn=mu_d,
            )
        ctrl[f"({nu},{nd})"] = rows
    return ctrl


def build_3x3_sector(n, ax, ay):
    X, Y, L = 3, 3, 9
    bonds = []
    for i in range(L):
        x, y = i % X, i // X
        for a, b, t in [(1, 0, 1.0), (0, 1, 1.0)]:
            k = (x + a) % X + X * ((y + b) % Y)
            A = -t * np.exp(1j * (ax * a + ay * b))
            bonds.append((i, k, A, a, b))
    c = np.array(list(itertools.combinations(range(L), n)), dtype=int)
    masks = (1 << c).sum(axis=1)
    m = len(masks)
    inv = np.full(1 << L, -1, dtype=int)
    inv[masks] = np.arange(m)
    occ = ((masks[:, None] >> np.arange(L)) & 1).astype(int)
    dst, src, vK, vJx, vJy, vKx, vKy = [], [], [], [], [], [], []
    for i, k, A, a, b in bonds:
        ii = np.flatnonzero(occ[:, i] * (1 - occ[:, k]))
        if len(ii) == 0:
            continue
        jj = inv[masks[ii] ^ (1 << i) ^ (1 << k)]
        sgn = (-1.0) ** occ[ii, min(i, k) + 1 : max(i, k)].sum(axis=1)
        val = sgn * A
        dst.extend(jj)
        src.extend(ii)
        vK.extend(val)
        vJx.extend(1j * a * val)
        vJy.extend(1j * b * val)
        vKx.extend(val if a != 0 else np.zeros_like(val))
        vKy.extend(val if b != 0 else np.zeros_like(val))

    def mk(vals):
        M = sp.csr_matrix((np.array(vals, dtype=complex), (dst, src)), shape=(m, m))
        return M + M.conj().T

    return dict(
        masks=masks, inv=inv, occ=occ,
        K=mk(vK), Jx=mk(vJx), Jy=mk(vJy), Kx=mk(vKx), Ky=mk(vKy),
    )


def build_3x3_perms(masks):
    X, Y, L = 3, 3, 9
    m = len(masks)
    inv = np.full(1 << L, -1, dtype=int)
    inv[masks] = np.arange(m)

    def perm(dx, dy):
        p = np.zeros(m, dtype=int)
        s = np.ones(m)
        for idx, mk in enumerate(masks):
            pos = [i for i in range(L) if (mk >> i) & 1]
            mp = [((i % X + dx) % X) + X * ((i // X + dy) % Y) for i in pos]
            invs = 0
            for a in range(len(mp)):
                for b in range(a + 1, len(mp)):
                    if mp[a] > mp[b]:
                        invs += 1
            p[idx] = inv[sum(1 << q for q in mp)]
            if invs % 2:
                s[idx] = -1.0
        return p, s

    return perm(1, 0), perm(0, 1)


def build_3x3_projs(nu, nd, perm_cache):
    L = 9
    for n in (nu, nd):
        if n not in perm_cache:
            c = np.array(list(itertools.combinations(range(L), n)), dtype=int)
            masks = (1 << c).sum(axis=1)
            perm_cache[n] = (len(masks),) + build_3x3_perms(masks)
    mu_d, (pu_x, su_x), (pu_y, su_y) = perm_cache[nu]
    md_d, (pd_x, sd_x), (pd_y, sd_y) = perm_cache[nd]
    N = mu_d * md_d
    iu = np.repeat(np.arange(mu_d), md_d)
    id_ = np.tile(np.arange(md_d), mu_d)
    tx_m = pu_x[iu] * md_d + pd_x[id_]
    tx_s = su_x[iu] * sd_x[id_]
    ty_m = pu_y[iu] * md_d + pd_y[id_]
    ty_s = su_y[iu] * sd_y[id_]
    visited = np.zeros(N, dtype=bool)
    blocks = {(kx, ky): [] for kx in range(3) for ky in range(3)}
    ph = [np.exp(-1j * 2 * np.pi * k * np.arange(3) / 3.0) for k in range(3)]
    for r0 in range(N):
        if visited[r0]:
            continue
        oi = np.empty((3, 3), dtype=int)
        os_ = np.empty((3, 3), dtype=float)
        ci, cs = r0, 1.0
        for rx in range(3):
            yi, ys = ci, cs
            for ry in range(3):
                oi[rx, ry] = yi
                os_[rx, ry] = ys
                visited[yi] = True
                ys *= ty_s[yi]
                yi = ty_m[yi]
            cs *= tx_sgn_val(tx_s, ci)
            ci = tx_m[ci]
        if len(set(oi.ravel().tolist())) == 9:
            inv3 = 1.0 / 3.0
            for kx in range(3):
                px = ph[kx]
                for ky in range(3):
                    py = ph[ky]
                    blocks[(kx, ky)].append((oi.ravel(), ((px[:, None] * py[None, :]) * os_ * inv3).ravel()))
        else:
            for kx in range(3):
                px = ph[kx]
                for ky in range(3):
                    py = ph[ky]
                    vd = {}
                    for rx in range(3):
                        for ry in range(3):
                            it = int(oi[rx, ry])
                            vd[it] = vd.get(it, 0.0) + px[rx] * py[ry] * os_[rx, ry]
                    n2 = sum(abs(v) ** 2 for v in vd.values())
                    if n2 > 1e-12:
                        invn = 1.0 / math.sqrt(n2)
                        ks = np.array(list(vd.keys()), dtype=int)
                        vs = np.array([v * invn for v in vd.values()], dtype=complex)
                        blocks[(kx, ky)].append((ks, vs))
    projs = {}
    for key, vecs in blocks.items():
        if not vecs:
            continue
        rows = np.concatenate([v[0] for v in vecs])
        cols = np.concatenate([np.full(len(v[0]), c, dtype=int) for c, v in enumerate(vecs)])
        vals = np.concatenate([v[1] for v in vecs])
        projs[key] = sp.csr_matrix((vals, (rows, cols)), shape=(N, len(vecs)))
    return projs


def tx_sgn_val(arr, idx):
    return arr[idx]


def diag_3x3_sector(nu, nd, U, ax, ay, proj_cache, perm_cache, need_ops=True):
    su = build_3x3_sector(nu, ax, ay)
    sd = build_3x3_sector(nd, ax, ay)
    K = sp.kronsum(sd["K"], su["K"], format="csr")
    dbl = (su["occ"] @ sd["occ"].T).ravel()
    H = K + sp.diags(U * dbl, format="csr")
    if need_ops:
        Jx = sp.kronsum(sd["Jx"], su["Jx"], format="csr")
        Jy = sp.kronsum(sd["Jy"], su["Jy"], format="csr")
        Kx = sp.kronsum(sd["Kx"], su["Kx"], format="csr")
        Ky = sp.kronsum(sd["Ky"], su["Ky"], format="csr")
    if (nu, nd) not in proj_cache:
        proj_cache[(nu, nd)] = build_3x3_projs(nu, nd, perm_cache)
    sdata = {}
    for key, P in proj_cache[(nu, nd)].items():
        Hb = (P.conj().T @ (H @ P)).toarray()
        Hb = 0.5 * (Hb + Hb.conj().T)
        if need_ops:
            ev, ec = la.eigh(Hb)

            def proj_eig(M):
                Mb = (P.conj().T @ (M @ P)).toarray()
                Mb = 0.5 * (Mb + Mb.conj().T)
                return ec.conj().T @ Mb @ ec

            Jxe = proj_eig(Jx)
            Jye = proj_eig(Jy)
            Kxe_d = np.diag(proj_eig(Kx)).real
            Kye_d = np.diag(proj_eig(Ky)).real
            sdata[key] = (P, ev, ec, Jxe, Jye, Kxe_d, Kye_d)
        else:
            ev = la.eigvalsh(Hb)
            sdata[key] = (ev,)
    return su, sd, sdata


def eval_3x3_full_and_bubble(U, nu, nd, ax, ay, proj_cache, perm_cache, do_bubble=True, exact_dbub=False):
    L = 9
    su, sd, sdata = diag_3x3_sector(nu, nd, U, ax, ay, proj_cache, perm_cache, need_ops=True)
    emin = min(float(v[1][0]) for v in sdata.values())
    full_res = {}
    for beta in BETAS:
        Zs = sum(float(np.exp(-beta * (v[1] - emin)).sum()) for v in sdata.values())
        lZ = -beta * emin + math.log(Zs)
        stats = {}
        for dir_n, j_idx, k_idx in [("x", 3, 5), ("y", 4, 6)]:
            neg_k = 0.0
            C0 = 0.0
            C_inf = 0.0
            f_reg = 0.0
            f_alias = 0.0
            Jmean = 0.0
            M2 = 0.0
            sig_eta = np.zeros(len(ETAS))
            reg_hist = np.zeros(N_BINS)
            for v in sdata.values():
                ev, Je, Ke_d = v[1], v[j_idx], v[k_idx]
                p = np.exp(-beta * (ev - emin)) / Zs
                neg_k -= float(np.sum(p * Ke_d)) / L
                Jmean += float(np.sum(p * np.diag(Je).real))
                active_mask = p > 1e-13
                active = np.flatnonzero(active_mask)
                if len(active) == 0:
                    continue
                pa = p[active]
                ea = ev[active]
                Ja = Je[active, :]
                absJ2 = np.abs(Ja) ** 2
                dE = ev[None, :] - ea[:, None]
                wp = (pa[:, None] * absJ2) / L
                C0 += float(np.sum(wp))
                M2 += float(np.sum(wp * (dE ** 2)))
                md = np.abs(dE) < 1e-10
                C_inf += float(np.sum(wp[md]))
                mr = ~md
                if np.any(mr):
                    dp = pa[:, None] - p[None, :]
                    wr = np.zeros_like(dE)
                    wr[mr] = (dp[mr] / dE[mr]) * absJ2[mr] / L
                    inact_col = ~active_mask
                    mult = np.broadcast_to(np.where(inact_col[None, :], 2.0, 1.0), dE.shape)
                    f_reg += float(np.sum(wr * mult))
                    f_alias += float(np.sum((wr * mult)[np.abs(dE) > 4.0 * math.pi]))
                    keep = mr & (np.abs(wr) > 1e-14)
                    if np.any(keep):
                        ok = dE[keep]
                        wk = wr[keep]
                        mk = mult[keep]
                        for ie, eta in enumerate(ETAS):
                            sig_eta[ie] += float(np.sum(mk * wk * eta / (ok ** 2 + eta ** 2)))
                        add_to_hist(reg_hist, ok, wk)
                        ki = mk > 1.5
                        if np.any(ki):
                            add_to_hist(reg_hist, -ok[ki], wk[ki])
            D_conn = beta * (C_inf - (Jmean ** 2) / L)
            sig_conn_eta = sig_eta + D_conn / np.array(ETAS)
            sig_conn_om03 = hist_to_lorentz(reg_hist, 0.3) + D_conn * 0.3 / (OM_GRID ** 2 + 0.09)
            stats[dir_n] = dict(
                neg_k=neg_k, C0=C0, M2=M2, D_raw=beta * C_inf, D_conn=D_conn,
                bJm2=beta * (Jmean ** 2) / L, f_reg=f_reg, f_alias=f_alias,
                sig_conn_eta=sig_conn_eta, sig_conn_om03=sig_conn_om03,
            )
        full_res[beta] = dict(lZ=lZ, E0=emin, x=stats["x"], y=stats["y"])

    if not do_bubble:
        return full_res, None

    def diag_eig_only(n1, n2):
        s1 = build_3x3_sector(n1, ax, ay)
        s2 = build_3x3_sector(n2, ax, ay)
        K = sp.kronsum(s2["K"], s1["K"], format="csr")
        dbl = (s1["occ"] @ s2["occ"].T).ravel()
        H = K + sp.diags(U * dbl, format="csr")
        if (n1, n2) not in proj_cache:
            proj_cache[(n1, n2)] = build_3x3_projs(n1, n2, perm_cache)
        out_d = {}
        for key, P in proj_cache[(n1, n2)].items():
            Hb = (P.conj().T @ (H @ P)).toarray()
            Hb = 0.5 * (Hb + Hb.conj().T)
            ev, ec = la.eigh(Hb)
            out_d[key] = (P, ev, ec)
        return s1, s2, out_d

    s_p1, _, sd_p = diag_eig_only(nu + 1, nd)
    s_m1, _, sd_m = diag_eig_only(nu - 1, nd)
    c_plus_ops, c_minus_ops = [], []
    for i in range(L):
        ii = np.flatnonzero(su["occ"][:, i] == 0)
        jj = s_p1["inv"][su["masks"][ii] ^ (1 << i)]
        sgn = (-1.0) ** su["occ"][ii, :i].sum(axis=1)
        c_plus_ops.append(sp.csr_matrix((sgn, (jj, ii)), shape=(len(s_p1["masks"]), len(su["masks"]))))
        ii2 = np.flatnonzero(su["occ"][:, i] == 1)
        jj2 = s_m1["inv"][su["masks"][ii2] ^ (1 << i)]
        sgn2 = (-1.0) ** su["occ"][ii2, :i].sum(axis=1)
        c_minus_ops.append(sp.csr_matrix((sgn2, (jj2, ii2)), shape=(len(s_m1["masks"]), len(su["masks"]))))

    I_dn = sp.eye(len(sd["masks"]), format="csr")

    def get_binned_and_mu(su_ref, sd_ref, sdata_ref, sd_p_ref, sd_m_ref, c_p, c_m, target_nsig, on_up=True):
        """Pass 1: accumulate dw=0.02 histograms (tiny RAM) and solve mu_s per beta."""
        binned_all = {b: {} for b in BETAS}
        mu_by_b = {}
        p_by_b = {}
        for b in BETAS:
            Zs = sum(float(np.exp(-b * (v[1] - emin)).sum()) for v in sdata_ref.values())
            p_by_b[b] = {k: np.exp(-b * (v[1] - emin)) / Zs for k, v in sdata_ref.items()}
        I_other = sp.eye(len(sd_ref["masks"]) if on_up else len(su_ref["masks"]), format="csr")
        for kx in range(3):
            for ky in range(3):
                ol_b = {b: [] for b in BETAS}
                wl_b = {b: [] for b in BETAS}
                amp = np.array([np.exp(-1j * 2 * np.pi * (kx * (i % 3) + ky * (i // 3)) / 3.0) / 3.0 for i in range(L)])
                Cp = sum(amp[i] * c_p[i] for i in range(L))
                Cm = sum(amp[i].conj() * c_m[i] for i in range(L))
                Cp_full = sp.kron(Cp, I_other, format="csr") if on_up else sp.kron(I_other, Cp, format="csr")
                Cm_full = sp.kron(Cm, I_other, format="csr") if on_up else sp.kron(I_other, Cm, format="csr")
                for (kx0, ky0), v0 in sdata_ref.items():
                    P0, ev0, ec0 = v0[0], v0[1], v0[2]
                    k1 = ((kx0 + kx) % 3, (ky0 + ky) % 3)
                    P1, ev1, ec1 = sd_p_ref[k1]
                    Mp = ec1.conj().T @ (P1.conj().T @ (Cp_full @ P0)) @ ec0
                    absMp2 = np.abs(Mp) ** 2
                    dEp = ev1[:, None] - ev0[None, :]
                    k2 = ((kx0 - kx) % 3, (ky0 - ky) % 3)
                    P2, ev2, ec2 = sd_m_ref[k2]
                    Mm = ec2.conj().T @ (P2.conj().T @ (Cm_full @ P0)) @ ec0
                    absMm2 = np.abs(Mm) ** 2
                    dEm = ev0[None, :] - ev2[:, None]
                    for b in BETAS:
                        pn = p_by_b[b][(kx0, ky0)]
                        if pn.max() < 1e-14:
                            continue
                        Wp = pn[None, :] * absMp2
                        kp = Wp > 1e-13
                        if np.any(kp):
                            ol_b[b].append(dEp[kp])
                            wl_b[b].append(Wp[kp])
                        Wm = pn[None, :] * absMm2
                        km = Wm > 1e-13
                        if np.any(km):
                            ol_b[b].append(dEm[km])
                            wl_b[b].append(Wm[km])
                for b in BETAS:
                    oa = np.concatenate(ol_b[b])
                    wa = np.concatenate(wl_b[b])
                    o_b, w_b = bin_poles(oa, wa, dw=0.02)
                    assert abs(w_b.sum() - 1.0) < 1e-5, f"A norm err {w_b.sum()}"
                    binned_all[b][(kx, ky)] = (o_b, w_b)
                    del oa, wa
                del ol_b, wl_b
        for b in BETAS:
            lo, hi = -20.0, 20.0
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                occ_m = sum(
                    float(np.sum(wb / (1.0 + np.exp(np.clip(b * (ob - mid), -500, 500)))))
                    for ob, wb in binned_all[b].values()
                ) / L
                if occ_m < target_nsig:
                    lo = mid
                else:
                    hi = mid
            mu_by_b[b] = 0.5 * (lo + hi)
        return binned_all, mu_by_b, p_by_b

    def eval_exact_drude_spin(su_ref, sd_ref, sdata_ref, sd_p_ref, sd_m_ref, c_p, c_m, mu_by_b, p_by_b, on_up=True):
        """Pass 2: exact zero-bin-width D_bub one (k, beta) at a time (low peak RAM)."""
        d10_out = {b: {"x": 0.0, "y": 0.0} for b in BETAS}
        d12_out = {b: {"x": 0.0, "y": 0.0} for b in BETAS}
        I_other = sp.eye(len(sd_ref["masks"]) if on_up else len(su_ref["masks"]), format="csr")
        for kx in range(3):
            for ky in range(3):
                vx = 2.0 * math.sin(2.0 * math.pi * kx / 3.0 + ax)
                vy = 2.0 * math.sin(2.0 * math.pi * ky / 3.0 + ay)
                px_pref = (1.0 / L) * (vx ** 2)
                py_pref = (1.0 / L) * (vy ** 2)
                amp = np.array([np.exp(-1j * 2 * np.pi * (kx * (i % 3) + ky * (i // 3)) / 3.0) / 3.0 for i in range(L)])
                Cp = sum(amp[i] * c_p[i] for i in range(L))
                Cm = sum(amp[i].conj() * c_m[i] for i in range(L))
                Cp_full = sp.kron(Cp, I_other, format="csr") if on_up else sp.kron(I_other, Cp, format="csr")
                Cm_full = sp.kron(Cm, I_other, format="csr") if on_up else sp.kron(I_other, Cm, format="csr")
                # Stream matrix elements directly into per-beta pole lists without caching 900 MB blk_pairs
                for b in BETAS:
                    ol, wl = [], []
                    for (kx0, ky0), v0 in sdata_ref.items():
                        pn = p_by_b[b][(kx0, ky0)]
                        if pn.max() < 1e-14:
                            continue
                        P0, ev0, ec0 = v0[0], v0[1], v0[2]
                        k1 = ((kx0 + kx) % 3, (ky0 + ky) % 3)
                        P1, ev1, ec1 = sd_p_ref[k1]
                        Mp = ec1.conj().T @ (P1.conj().T @ (Cp_full @ P0)) @ ec0
                        Wp = pn[None, :] * (np.abs(Mp) ** 2)
                        kp = Wp > 1e-13
                        if np.any(kp):
                            ol.append((ev1[:, None] - ev0[None, :])[kp])
                            wl.append(Wp[kp])
                        k2 = ((kx0 - kx) % 3, (ky0 - ky) % 3)
                        P2, ev2, ec2 = sd_m_ref[k2]
                        Mm = ec2.conj().T @ (P2.conj().T @ (Cm_full @ P0)) @ ec0
                        Wm = pn[None, :] * (np.abs(Mm) ** 2)
                        km = Wm > 1e-13
                        if np.any(km):
                            ol.append((ev0[None, :] - ev2[:, None])[km])
                            wl.append(Wm[km])
                    oa = np.concatenate(ol)
                    wa = np.concatenate(wl)
                    del ol, wl
                    order = np.argsort(oa)
                    os_ = oa[order]
                    ws_ = wa[order]
                    del oa, wa, order
                    mu_s = mu_by_b[b]
                    u10, wn10 = exact_drude_sorted(os_, ws_, b, mu_s, 1.0, 1e-10)
                    u12, _ = exact_drude_sorted(os_, ws_, b, mu_s, 1.0, 1e-12)
                    del os_, ws_
                    assert abs(wn10 - 1.0) < 1e-5, f"Exact A norm err {wn10}"
                    d10_out[b]["x"] += px_pref * u10
                    d10_out[b]["y"] += py_pref * u10
                    d12_out[b]["x"] += px_pref * u12
                    d12_out[b]["y"] += py_pref * u12
        return d10_out, d12_out

    def bin_poles(oa, wa, dw=0.02):
        lo = math.floor(float(oa.min()) / dw) * dw
        idx = np.floor((oa - lo) / dw).astype(int)
        n_b = int(idx.max()) + 1
        wsum = np.bincount(idx, weights=wa, minlength=n_b)
        nz = np.flatnonzero(wsum > 1e-14)
        w_nz = wsum[nz]
        osum = np.bincount(idx, weights=oa * wa, minlength=n_b)[nz] / w_nz
        return osum, w_nz

    def exact_drude_sorted(os_, ws_, beta, mu_s, pref, tol):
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
        fa = 1.0 / (1.0 + np.exp(np.clip(beta * (om - mu_s), -500, 500)))
        return pref * float(np.sum((wm ** 2) * beta * fa * (1.0 - fa))), float(wm.sum())

    def finish_spin_bubble(binned_all, mu_by_b, d10_map, d12_map):
        out_by_b = {}
        for beta in BETAS:
            binned = binned_all[beta]
            mu_s = mu_by_b[beta]
            out_dir = {}
            for dir_n, use_x in [("x", True), ("y", False)]:
                bD = d10_map[beta][dir_n] if d10_map is not None else None
                bD12 = d12_map[beta][dir_n] if d12_map is not None else None
                if bD is not None:
                    assert abs(bD - bD12) < 1e-8, f"3x3 can D_bub tol instability b={beta}: {bD} vs {bD12}"
                bD_hist = 0.0
                bfr_hist = 0.0
                s_eta = np.zeros(len(ETAS))
                b_hist = np.zeros(N_BINS)
                for (kx, ky), (ob, wb) in binned.items():
                    v = 2.0 * math.sin(2.0 * math.pi * (kx if use_x else ky) / 3.0 + (ax if use_x else ay))
                    pref = (1.0 / L) * (v ** 2)
                    fa = 1.0 / (1.0 + np.exp(np.clip(beta * (ob - mu_s), -500, 500)))
                    dO = ob[None, :] - ob[:, None]
                    Wab = pref * (wb[:, None] * wb[None, :])
                    md = np.abs(dO) < 1e-9
                    ff = beta * fa * (1.0 - fa)
                    bD_h = float(np.sum((Wab * ff[:, None])[md]))
                    bD_hist += bD_h
                    mr = ~md
                    if np.any(mr):
                        df = fa[:, None] - fa[None, :]
                        Km = np.zeros_like(dO)
                        Km[mr] = (df[mr] / dO[mr]) * Wab[mr]
                        bfr_hist += float(np.sum(Km))
                        kb = mr & (Km > 1e-13)
                        if np.any(kb):
                            ok = dO[kb]
                            wk = Km[kb]
                            for ie, eta in enumerate(ETAS):
                                s_eta[ie] += float(np.sum(wk * eta / (ok ** 2 + eta ** 2)))
                            add_to_hist(b_hist, ok, wk)
                s_eta += bD_hist / np.array(ETAS)
                s_om03 = hist_to_lorentz(b_hist, 0.3) + bD_hist * 0.3 / (OM_GRID ** 2 + 0.09)
                ftot = bD_hist + bfr_hist
                out_dir[dir_n] = dict(
                    D=bD, D_tol1e12=bD12, f_tot=ftot,
                    f_reg=(ftot - bD) if bD is not None else None,
                    sig_eta=s_eta, sig_om03=s_om03, mu=mu_s,
                )
            out_by_b[beta] = out_dir
        return out_by_b

    bin_u, mu_u, p_u = get_binned_and_mu(su, sd, sdata, sd_p, sd_m, c_plus_ops, c_minus_ops, nu / L, on_up=True)
    if exact_dbub:
        d10_u, d12_u = eval_exact_drude_spin(su, sd, sdata, sd_p, sd_m, c_plus_ops, c_minus_ops, mu_u, p_u, on_up=True)
    else:
        d10_u = d12_u = None
    bu_all = finish_spin_bubble(bin_u, mu_u, d10_u, d12_u)
    del sd_p, sd_m, c_plus_ops, c_minus_ops, bin_u, p_u

    if nu == nd:
        bd_all = bu_all
    else:
        _, s_dp, sd_dp = diag_eig_only(nu, nd + 1)
        _, s_dm, sd_dm = diag_eig_only(nu, nd - 1)
        cd_p, cd_m = [], []
        for i in range(L):
            ii = np.flatnonzero(sd["occ"][:, i] == 0)
            jj = s_dp["inv"][sd["masks"][ii] ^ (1 << i)]
            sgn = (-1.0) ** sd["occ"][ii, :i].sum(axis=1)
            cd_p.append(sp.csr_matrix((sgn, (jj, ii)), shape=(len(s_dp["masks"]), len(sd["masks"]))))
            ii2 = np.flatnonzero(sd["occ"][:, i] == 1)
            jj2 = s_dm["inv"][sd["masks"][ii2] ^ (1 << i)]
            sgn2 = (-1.0) ** sd["occ"][ii2, :i].sum(axis=1)
            cd_m.append(sp.csr_matrix((sgn2, (jj2, ii2)), shape=(len(s_dm["masks"]), len(sd["masks"]))))
        bin_d, mu_d, p_d = get_binned_and_mu(su, sd, sdata, sd_dp, sd_dm, cd_p, cd_m, nd / L, on_up=False)
        if exact_dbub:
            d10_d, d12_d = eval_exact_drude_spin(su, sd, sdata, sd_dp, sd_dm, cd_p, cd_m, mu_d, p_d, on_up=False)
        else:
            d10_d = d12_d = None
        bd_all = finish_spin_bubble(bin_d, mu_d, d10_d, d12_d)
        del sd_dp, sd_dm, cd_p, cd_m, bin_d, p_d

    bub_res = {}
    for beta in BETAS:
        bu = bu_all[beta]
        bd = bd_all[beta]
        bub_res[beta] = {
            d: dict(
                D=(bu[d]["D"] + bd[d]["D"]) if bu[d]["D"] is not None else None,
                D_tol1e12=(bu[d]["D_tol1e12"] + bd[d]["D_tol1e12"]) if bu[d]["D_tol1e12"] is not None else None,
                f_tot=bu[d]["f_tot"] + bd[d]["f_tot"],
                f_reg=(bu[d]["f_reg"] + bd[d]["f_reg"]) if bu[d]["f_reg"] is not None else None,
                sig_eta=bu[d]["sig_eta"] + bd[d]["sig_eta"],
                sig_om03=bu[d]["sig_om03"] + bd[d]["sig_om03"],
                mu_up=bu[d]["mu"], mu_dn=bd[d]["mu"],
            )
            for d in ("x", "y")
        }
    return full_res, bub_res


def _worker_shard_3x3(spec):
    U, nu, nd, sid, exact_dbub = spec
    ax = ay = math.pi / 6.0
    proj_cache, perm_cache = {}, {}
    t1 = time.time()
    fr, br = eval_3x3_full_and_bubble(U, nu, nd, ax, ay, proj_cache, perm_cache, do_bubble=True, exact_dbub=exact_dbub)
    entry = {}
    for beta in BETAS:
        fx, fy = fr[beta]["x"], fr[beta]["y"]
        bx, by = br[beta]["x"], br[beta]["y"]
        sf = 0.5 * (fx["sig_conn_eta"] + fy["sig_conn_eta"])
        sb = 0.5 * (bx["sig_eta"] + by["sig_eta"])
        nk = 0.5 * (fx["neg_k"] + fy["neg_k"])
        Df = 0.5 * (fx["D_conn"] + fy["D_conn"])
        ff = Df + 0.5 * (fx["f_reg"] + fy["f_reg"])
        fb = 0.5 * (bx["f_tot"] + by["f_tot"])
        fa = 0.5 * (fx["f_alias"] + fy["f_alias"])
        rec = dict(
            E0=fr[beta]["E0"], lZ=fr[beta]["lZ"],
            neg_k=nk, D_raw=0.5 * (fx["D_raw"] + fy["D_raw"]), D_conn=Df,
            bJm2=0.5 * (fx["bJm2"] + fy["bJm2"]),
            f_reg=0.5 * (fx["f_reg"] + fy["f_reg"]), f_tot_conn=ff, f_alias=fa,
            C0=0.5 * (fx["C0"] + fy["C0"]), M2=0.5 * (fx["M2"] + fy["M2"]),
            bub_ftot=fb,
            mu_up=bx["mu_up"], mu_dn=bx["mu_dn"],
            etas=ETAS,
            sig_full_conn_eta=[round(float(x), 8) for x in sf],
            sig_bub_eta=[round(float(x), 8) for x in sb],
            ratio_conn=[round(float(a / b), 8) for a, b in zip(sf, sb)],
            sig_full_om03=[round(float(x), 8) for x in 0.5 * (fx["sig_conn_om03"] + fy["sig_conn_om03"])],
            sig_bub_om03=[round(float(x), 8) for x in 0.5 * (bx["sig_om03"] + by["sig_om03"])],
        )
        if bx["D"] is not None:
            Db = 0.5 * (bx["D"] + by["D"])
            Db12 = 0.5 * (bx["D_tol1e12"] + by["D_tol1e12"])
            rec["bub_D"] = Db
            rec["bub_D_tol1e12"] = Db12
            rec["bub_freg"] = 0.5 * (bx["f_reg"] + by["f_reg"])
            print(f"[CAN3] s{sid} b={beta}: D_f={Df:.5f} D_b={Db:.6f} (tol12={Db12:.6f})", flush=True)
        else:
            print(f"[CAN3] s{sid} b={beta}: D_f={Df:.5f} f_b={fb:.5f} (D_b omitted)", flush=True)
        entry[f"b{beta}"] = rec
    print(f"[CAN3] s{sid} done in {time.time() - t1:.1f}s", flush=True)
    return f"s{sid}", entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-4", default=os.path.join(REPO_ROOT, "data", "results_4.json.gz"))
    ap.add_argument("--output", default="ed_3x3.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard-ids", type=int, nargs="+", default=[4, 5, 6, 7])
    ap.add_argument("--skip-extreme-twists", action="store_true")
    ap.add_argument("--exact-dbub", action="store_true", help="Compute exact zero-bin-width D_bub (omitted by default)")
    args = ap.parse_args()

    t0 = time.time()
    proj_cache, perm_cache = {}, {}
    s4_tw_audit = []
    if not args.skip_extreme_twists:
        opener = gzip.open if args.results_4.endswith(".gz") else open
        with opener(args.results_4, "rt", encoding="utf-8") as f:
            d4 = json.load(f)
        s4_b4 = [d4["samples"][str(j)] for j in range(256) if d4["samples"][str(j)]["beta"] == 4.0]
        s4_b4.sort(key=lambda r: r["logweight"])
        extremes = [s4_b4[0], s4_b4[1], s4_b4[len(s4_b4) // 2], s4_b4[-2], s4_b4[-1]]
        for rec in extremes:
            _, _, sd_e = diag_3x3_sector(4, 4, 4.0, rec["ax"], rec["ay"], proj_cache, perm_cache, need_ops=False)
            all_ev = np.concatenate([v[0] for v in sd_e.values()])
            e0 = float(all_ev.min())
            lZ = -4.0 * e0 + math.log(float(np.exp(-4.0 * (all_ev - e0)).sum())) - math.log(len(all_ev))
            s4_tw_audit.append(dict(
                ax=rec["ax"], ay=rec["ay"], lw_hpc=rec["logweight"],
                lZ_over_N_exact=lZ, E0_exact=e0, dlw=rec["logweight"] - lZ,
            ))

    ax = ay = math.pi / 6.0
    all_specs = {
        4: (4.0, 4, 4, 4, args.exact_dbub),
        5: (4.0, 4, 3, 5, args.exact_dbub),
        6: (8.0, 4, 4, 6, args.exact_dbub),
        7: (8.0, 4, 3, 7, args.exact_dbub),
    }
    specs = [all_specs[s] for s in args.shard_ids]
    if args.workers > 1:
        with mp.get_context("spawn").Pool(min(args.workers, len(specs))) as pool:
            pairs = list(pool.map(_worker_shard_3x3, specs))
    else:
        pairs = [_worker_shard_3x3(s) for s in specs]
    results_3x3 = dict(pairs)

    u0_ctrl = compute_u0_mixed_ensemble_control(ax, ay)
    out = dict(
        twist_pt=[ax, ay],
        bub_D_note=(
            "Exact zero-bin-width D_bub (|dE| <= 1e-10, checked vs 1e-12) is computed only when "
            "--exact-dbub is passed. In the archived bundle, the bin-width-sensitive D_bub/bub_freg "
            "split is omitted rather than tabulating dw=0.02 histogram-binned values; only "
            "binning-insensitive bub_ftot and sigma_bub(eta >= 0.1) are retained."
        ),
        regular_part_pole_bin_dw=0.02,
        note="results_3x3 pairs canonical full conductivity with a GC-Fermi-function bubble (mixed ensemble; NOT pure vertex corrections). See u0_mixed_ensemble_control and ed_3x3_gc.",
        shard4_extreme_twists=s4_tw_audit,
        u0_mixed_ensemble_control=u0_ctrl,
        om_grid=[round(float(x), 4) for x in OM_GRID],
        results_3x3=results_3x3,
    )
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
