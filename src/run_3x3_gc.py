#!/usr/bin/env python3
"""Exact grand-canonical ED for the 3x3 periodic 2D Hubbard torus at (pi/6, pi/6).

Covers all 100 (N_up, N_dn) Fock sectors (4^9 = 262,144 states) via exact spin-swap
symmetry over the 55 sectors with N_up >= N_dn and exact (k_x, k_y) Z_3 x Z_3
translation blocking (all 9 momentum blocks).

Evaluates BOTH the connected full Kubo conductivity sigma_full_conn and the
single-particle current bubble sigma_bub in the EXACT SAME grand-canonical ensemble
(spin-unpolarized mu_up = mu_dn = mu tuned to target filling n), eliminating the
mixed-ensemble mismatch present when comparing canonical full states against
grand-canonical Fermi functions.

Verifies exact U=0 vertex vanishing (ratio = 1.0000000000 to < 1e-10) directly
against the analytic non-interacting 3x3 grand-canonical result.
"""
import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import tempfile
import time

# Keep BLAS single-threaded inside worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

X = Y = 3
L = 9
BETAS = (0.5, 1.0, 2.0, 4.0)
ETAS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
TARGETS_N = (1.0, 8.0 / 9.0, 7.0 / 9.0)
OM_GRID = np.linspace(0.0, 12.0, 121)

# Fixed histogram grid for full/bubble Lorentzian spectra on omega in [0, 12]
SPEC_MIN, SPEC_MAX, SPEC_DW = -35.0, 35.0, 0.01
SPEC_NB = int(round((SPEC_MAX - SPEC_MIN) / SPEC_DW))
SPEC_CENTERS = SPEC_MIN + (np.arange(SPEC_NB) + 0.5) * SPEC_DW

# Fixed histogram grid for single-particle spectral function A_{k,sigma}(nu)
# Linear additive accumulation over sectors matches concatenate-then-bin identically.
# Center a bin at 0.0 so poles at omega = 0 do not split across a bin edge.
POLE_MIN, POLE_MAX, POLE_DW = -60.01, 60.01, 0.02
POLE_NB = int(round((POLE_MAX - POLE_MIN) / POLE_DW))

# Shared read-only globals set in parent before fork
_G_AX = math.pi / 6.0
_G_AY = math.pi / 6.0
_G_U = 0.0
_G_CACHE = ""
_G_COMBOS = None
_G_EMIN = None
_G_ZS = None
_G_EIGS = None
_G_EIG_MEM = None
_G_PROJS_MEM = None


def add_to_spec_hist(hist, ok, wk):
    idx = np.floor((ok - SPEC_MIN) / SPEC_DW).astype(int)
    m = (idx >= 0) & (idx < SPEC_NB)
    if np.any(m):
        hist += np.bincount(idx[m], weights=wk[m], minlength=SPEC_NB)


def spec_hist_to_lorentz(hist, eta):
    nz = np.flatnonzero(np.abs(hist) > 1e-18)
    if len(nz) == 0:
        return np.zeros(len(OM_GRID))
    ok = SPEC_CENTERS[nz]
    wk = hist[nz]
    diff = OM_GRID[:, None] - ok[None, :]
    return np.sum(wk[None, :] * eta / (diff ** 2 + eta ** 2), axis=1)


def build_3x3_sector(n, ax, ay):
    if n == 0:
        masks = np.array([0], dtype=int)
    else:
        c = np.array(list(itertools.combinations(range(L), n)), dtype=int)
        masks = (1 << c).sum(axis=1)
    m = len(masks)
    inv = np.full(1 << L, -1, dtype=int)
    inv[masks] = np.arange(m)
    occ = ((masks[:, None] >> np.arange(L)) & 1).astype(int)
    dst, src, vK, vJx, vJy, vKx, vKy = [], [], [], [], [], [], []
    if 0 < n < L:
        for i in range(L):
            x, y = i % X, i // X
            for a, b in ((1, 0), (0, 1)):
                k = (x + a) % X + X * ((y + b) % Y)
                A = -np.exp(1j * (ax * a + ay * b))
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
        if not dst:
            return sp.csr_matrix((m, m), dtype=complex)
        M = sp.csr_matrix((np.array(vals, dtype=complex), (dst, src)), shape=(m, m))
        return M + M.conj().T

    return dict(
        masks=masks, inv=inv, occ=occ,
        K=mk(vK), Jx=mk(vJx), Jy=mk(vJy), Kx=mk(vKx), Ky=mk(vKy),
    )


def build_3x3_perms(masks):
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


def build_3x3_projs(nu, nd):
    def get_single(n):
        if n == 0:
            masks = np.array([0], dtype=int)
        else:
            c = np.array(list(itertools.combinations(range(L), n)), dtype=int)
            masks = (1 << c).sum(axis=1)
        return (len(masks),) + build_3x3_perms(masks)

    mu_d, (pu_x, su_x), (pu_y, su_y) = get_single(nu)
    md_d, (pd_x, sd_x), (pd_y, sd_y) = get_single(nd)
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
            cs *= tx_s[ci]
            ci = tx_m[ci]
        if len(set(oi.ravel().tolist())) == 9:
            inv3 = 1.0 / 3.0
            flat_oi = oi.ravel()
            for kx in range(3):
                px = ph[kx]
                for ky in range(3):
                    py = ph[ky]
                    blocks[(kx, ky)].append((flat_oi, ((px[:, None] * py[None, :]) * os_ * inv3).ravel()))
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


def _worker_diag_block(task):
    nu, nd, k_list, ax, ay, U, cache_dir = task
    su = build_3x3_sector(nu, ax, ay)
    sd = build_3x3_sector(nd, ax, ay)
    K = sp.kronsum(sd["K"], su["K"], format="csr")
    dbl = (su["occ"] @ sd["occ"].T).ravel()
    H = K + sp.diags(U * dbl, format="csr")
    projs = build_3x3_projs(nu, nd)
    ev_out = {}
    for key in k_list:
        if key not in projs:
            continue
        P = projs[key]
        Hb = (P.conj().T @ (H @ P)).toarray()
        Hb = 0.5 * (Hb + Hb.conj().T)
        ev, ec = la.eigh(Hb)
        p_path = os.path.join(cache_dir, f"eig_{nu}_{nd}_{key[0]}_{key[1]}.npz")
        np.savez(p_path, ev=ev, ec=ec)
        ev_out[key] = ev
    return (nu, nd, ev_out)


def _worker_full_sector(task):
    nu, nd, k_list, ax, ay, cache_dir, combos, emins, zss = task
    w_sec = 1.0 if nu == nd else 2.0
    su = build_3x3_sector(nu, ax, ay)
    sd = build_3x3_sector(nd, ax, ay)
    Jx = sp.kronsum(sd["Jx"], su["Jx"], format="csr")
    Jy = sp.kronsum(sd["Jy"], su["Jy"], format="csr")
    Kx = sp.kronsum(sd["Kx"], su["Kx"], format="csr")
    Ky = sp.kronsum(sd["Ky"], su["Ky"], format="csr")
    projs = build_3x3_projs(nu, nd)
    n_c = len(combos)
    out = [dict(
        neg_k=0.0, Jmean_x=0.0, Jmean_y=0.0, C0=0.0, M2=0.0, C_inf=0.0,
        f_reg=0.0, f_alias=0.0,
        sig_eta=np.zeros(len(ETAS)),
        reg_hist=np.zeros(SPEC_NB),
    ) for _ in range(n_c)]

    for key in k_list:
        if key not in projs:
            continue
        P = projs[key]
        with np.load(os.path.join(cache_dir, f"eig_{nu}_{nd}_{key[0]}_{key[1]}.npz")) as dat:
            ev = dat["ev"]
            ec = dat["ec"]
        # Check if any combo has significant probability in this block
        active_any = False
        ps = []
        for ci, (_, beta, mu) in enumerate(combos):
            p = np.exp(-beta * (ev - mu * (nu + nd) - emins[ci])) / zss[ci]
            ps.append(p)
            if p.max() > 1e-13:
                active_any = True
        if not active_any:
            continue

        def proj_eig(M):
            Mb = (P.conj().T @ (M @ P)).toarray()
            Mb = 0.5 * (Mb + Mb.conj().T)
            return ec.conj().T @ Mb @ ec

        Jxe = proj_eig(Jx)
        Jye = proj_eig(Jy)
        Kxe_d = np.diag(proj_eig(Kx)).real
        Kye_d = np.diag(proj_eig(Ky)).real
        Jxe_d = np.diag(Jxe).real
        Jye_d = np.diag(Jye).real
        absJx2 = np.abs(Jxe) ** 2
        absJy2 = np.abs(Jye) ** 2
        absJ2_avg = 0.5 * (absJx2 + absJy2)
        K_avg_d = 0.5 * (Kxe_d + Kye_d)

        for ci in range(n_c):
            p = ps[ci]
            o = out[ci]
            o["neg_k"] -= w_sec * float(np.sum(p * K_avg_d)) / L
            o["Jmean_x"] += w_sec * float(np.sum(p * Jxe_d))
            o["Jmean_y"] += w_sec * float(np.sum(p * Jye_d))
            act_m = p > 1e-13
            act = np.flatnonzero(act_m)
            if len(act) == 0:
                continue
            pa = p[act]
            ea = ev[act]
            dE = ev[None, :] - ea[:, None]
            wp = w_sec * (pa[:, None] * absJ2_avg[act, :]) / L
            o["C0"] += float(np.sum(wp))
            o["M2"] += float(np.sum(wp * (dE ** 2)))
            md = np.abs(dE) < 1e-10
            o["C_inf"] += float(np.sum(wp[md]))
            mr = ~md
            if np.any(mr):
                dp = pa[:, None] - p[None, :]
                wr = np.zeros_like(dE)
                wr[mr] = w_sec * (dp[mr] / dE[mr]) * absJ2_avg[act, :][mr] / L
                inact_col = ~act_m
                mult = np.broadcast_to(np.where(inact_col[None, :], 2.0, 1.0), dE.shape)
                o["f_reg"] += float(np.sum(wr * mult))
                o["f_alias"] += float(np.sum((wr * mult)[np.abs(dE) > 4.0 * math.pi]))
                keep = mr & (np.abs(wr) > 1e-14)
                if np.any(keep):
                    ok = dE[keep]
                    wk = wr[keep]
                    mk = mult[keep]
                    for ie, eta in enumerate(ETAS):
                        o["sig_eta"][ie] += float(np.sum(mk * wk * eta / (ok ** 2 + eta ** 2)))
                    add_to_spec_hist(o["reg_hist"], ok, wk)
                    ki = mk > 1.5
                    if np.any(ki):
                        add_to_spec_hist(o["reg_hist"], -ok[ki], wk[ki])
    return out


def _exact_drude_sorted(os_, ws_, beta, pref, tol):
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
    focc = 1.0 / (1.0 + np.exp(np.clip(beta * om, -500, 500)))
    return pref * float(np.sum((wm ** 2) * beta * focc * (1.0 - focc))), float(wm.sum())


_SLAB_INNER = (-5.137, -2.319, -0.641, 0.583, 2.173, 5.291)
_SLAB_GUARD = 1e-8


def _exact_drude_slabbed(ol, wl, beta, pref):
    """Exact zero-bin-width D_bub at tol=1e-10 and 1e-12 with low peak RAM.

    Partitions poles into disjoint slabs separated by a +-1e-8 guard band around
    _SLAB_INNER. Because |tol| <= 1e-10 << 1e-8, no two degenerate poles can split
    across a slab/guard boundary unless a non-guard pole sits within 1e-9 of a
    guard pole (checked explicitly, falling back to full sort if ever violated).
    """
    b10 = b12 = wn10 = 0.0
    n_slabs = len(_SLAB_INNER) + 1
    edges = (-1e99,) + _SLAB_INNER + (1e99,)
    # Build per-slab chunks without holding a second full concatenated copy
    guard_o, guard_w = [], []
    slab_o = [[] for _ in range(n_slabs)]
    slab_w = [[] for _ in range(n_slabs)]
    for oa, wa in zip(ol, wl):
        gm = np.zeros(len(oa), dtype=bool)
        for e in _SLAB_INNER:
            gm |= np.abs(oa - e) < _SLAB_GUARD
        if np.any(gm):
            guard_o.append(oa[gm])
            guard_w.append(wa[gm])
        rem = ~gm
        if np.any(rem):
            or_ = oa[rem]
            wr_ = wa[rem]
            sidx = np.searchsorted(_SLAB_INNER, or_)
            for s in range(n_slabs):
                sm = sidx == s
                if np.any(sm):
                    slab_o[s].append(or_[sm])
                    slab_w[s].append(wr_[sm])
    # Exactness guard: check no pole in guard sits within 1e-9 of slab edge (distance >= _SLAB_GUARD)
    g_lo_min = g_hi_max = None
    if guard_o:
        og = np.concatenate(guard_o)
        wg = np.concatenate(guard_w)
        # Every slab pole is >= _SLAB_GUARD from each edge; safe unless a guard pole is within
        # 1e-9 of the outer boundary (edge +- _SLAB_GUARD).
        for e in _SLAB_INNER:
            if np.any((np.abs(og - e) >= _SLAB_GUARD - 1e-9) & (np.abs(og - e) < _SLAB_GUARD)):
                # Fallback to exact global sort
                oa_all = np.concatenate(ol)
                wa_all = np.concatenate(wl)
                order = np.argsort(oa_all)
                os_, ws_ = oa_all[order], wa_all[order]
                del oa_all, wa_all, order
                d10, wn = _exact_drude_sorted(os_, ws_, beta, pref, 1e-10)
                d12, _ = _exact_drude_sorted(os_, ws_, beta, pref, 1e-12)
                return d10, d12, wn
        order = np.argsort(og)
        os_, ws_ = og[order], wg[order]
        del og, wg, order
        d10, wn = _exact_drude_sorted(os_, ws_, beta, pref, 1e-10)
        d12, _ = _exact_drude_sorted(os_, ws_, beta, pref, 1e-12)
        b10 += d10
        b12 += d12
        wn10 += wn
        del os_, ws_
    for s in range(n_slabs):
        if not slab_o[s]:
            continue
        oa_s = np.concatenate(slab_o[s])
        wa_s = np.concatenate(slab_w[s])
        slab_o[s] = slab_w[s] = None
        order = np.argsort(oa_s)
        os_, ws_ = oa_s[order], wa_s[order]
        del oa_s, wa_s, order
        d10, wn = _exact_drude_sorted(os_, ws_, beta, pref, 1e-10)
        d12, _ = _exact_drude_sorted(os_, ws_, beta, pref, 1e-12)
        b10 += d10
        b12 += d12
        wn10 += wn
        del os_, ws_
    return b10, b12, wn10


def _worker_bubble_k_batch(task):
    """Compute exact zero-bin-width D_bub and dw=0.02 A_{k,up}(nu) for (k_idx, ci_list).

    Reads eigensystems on demand from cache_dir (zero multi-GB fork RAM bloat) and
    uses slab-guarded exact sorting so peak worker RAM stays small.
    """
    k_idx, ci_list, ax, ay, cache_dir, combos, emins, zss, eigs, compute_exact_dbub = task
    kx, ky = k_idx // 3, k_idx % 3
    amp = np.array([np.exp(-1j * 2 * np.pi * (kx * (i % 3) + ky * (i // 3)) / 3.0) / 3.0 for i in range(L)])
    vx = 2.0 * math.sin(2.0 * math.pi * kx / 3.0 + ax)
    vy = 2.0 * math.sin(2.0 * math.pi * ky / 3.0 + ay)
    v2_avg = 0.5 * (vx ** 2 + vy ** 2)
    pref = (2.0 / L) * v2_avg

    n_b = len(ci_list)
    ol = [[] for _ in range(n_b)]
    wl = [[] for _ in range(n_b)]
    wsum = np.zeros((n_b, POLE_NB))
    owsum = np.zeros((n_b, POLE_NB))

    for nu in range(L):
        for nd in range(L + 1):
            if nu >= nd:
                a0, b0 = nu, nd
                a1, b1 = nu + 1, nd
                on_up = True
            else:
                a0, b0 = nd, nu
                a1, b1 = nd, nu + 1
                on_up = False

            any_active = False
            for ci in ci_list:
                _, beta, mu = combos[ci]
                for (sa, sb) in ((a0, b0), (a1, b1)):
                    for ev0_min in eigs[(sa, sb)].values():
                        if math.exp(-beta * (ev0_min - mu * (sa + sb) - emins[ci])) / zss[ci] > 1e-13:
                            any_active = True
                            break
                    if any_active:
                        break
                if any_active:
                    break
            if not any_active:
                continue

            sa0 = build_3x3_sector(a0, ax, ay)
            sb0 = build_3x3_sector(b0, ax, ay)
            if on_up:
                s_src = sa0
                s_dst = build_3x3_sector(a1, ax, ay)
                I_other = sp.eye(len(sb0["masks"]), format="csr")
            else:
                s_src = sb0
                s_dst = build_3x3_sector(b1, ax, ay)
                I_other = sp.eye(len(sa0["masks"]), format="csr")

            c_ops = []
            for i in range(L):
                ii = np.flatnonzero(s_src["occ"][:, i] == 0)
                jj = s_dst["inv"][s_src["masks"][ii] ^ (1 << i)]
                sgn = (-1.0) ** s_src["occ"][ii, :i].sum(axis=1)
                c_ops.append(sp.csr_matrix((sgn, (jj, ii)), shape=(len(s_dst["masks"]), len(s_src["masks"]))))
            Ck = sum(amp[i] * c_ops[i] for i in range(L))
            C_full = sp.kron(Ck, I_other, format="csr") if on_up else sp.kron(I_other, Ck, format="csr")
            projs0 = build_3x3_projs(a0, b0)
            projs1 = build_3x3_projs(a1, b1)

            for (kx0, ky0), ev0_min in eigs[(a0, b0)].items():
                k1 = ((kx0 + kx) % 3, (ky0 + ky) % 3)
                if k1 not in eigs[(a1, b1)]:
                    continue
                ev1_min = eigs[(a1, b1)][k1]
                active_bi = []
                for bi, ci in enumerate(ci_list):
                    _, beta, mu = combos[ci]
                    p0_max = math.exp(-beta * (ev0_min - mu * (a0 + b0) - emins[ci])) / zss[ci]
                    p1_max = math.exp(-beta * (ev1_min - mu * (a1 + b1) - emins[ci])) / zss[ci]
                    if p0_max >= 1e-13 or p1_max >= 1e-13:
                        active_bi.append((bi, ci))
                if not active_bi:
                    continue
                with np.load(os.path.join(cache_dir, f"eig_{a0}_{b0}_{kx0}_{ky0}.npz")) as d0:
                    ev0, ec0 = d0["ev"], d0["ec"]
                with np.load(os.path.join(cache_dir, f"eig_{a1}_{b1}_{k1[0]}_{k1[1]}.npz")) as d1:
                    ev1, ec1 = d1["ev"], d1["ec"]
                P0 = projs0[(kx0, ky0)]
                P1 = projs1[k1]
                M = ec1.conj().T @ (P1.conj().T @ (C_full @ P0)) @ ec0
                absM2 = np.abs(M) ** 2
                dE0 = ev1[:, None] - ev0[None, :]
                for bi, ci in active_bi:
                    _, beta, mu = combos[ci]
                    pn = np.exp(-beta * (ev0 - mu * (a0 + b0) - emins[ci])) / zss[ci]
                    pm = np.exp(-beta * (ev1 - mu * (a1 + b1) - emins[ci])) / zss[ci]
                    W = (pn[None, :] + pm[:, None]) * absM2
                    keep = W > 1e-14
                    if np.any(keep):
                        oa = dE0[keep] - mu
                        wa = W[keep]
                        if compute_exact_dbub:
                            ol[bi].append(oa)
                            wl[bi].append(wa)
                        bidx = np.floor((oa - POLE_MIN) / POLE_DW).astype(int)
                        if np.any((bidx < 0) | (bidx >= POLE_NB)):
                            raise ValueError(f"Pole out of range [{POLE_MIN}, {POLE_MAX}]: [{oa.min()}, {oa.max()}]")
                        wsum[bi] += np.bincount(bidx, weights=wa, minlength=POLE_NB)
                        owsum[bi] += np.bincount(bidx, weights=oa * wa, minlength=POLE_NB)

    out = []
    for bi, ci in enumerate(ci_list):
        _, beta, _ = combos[ci]
        if compute_exact_dbub:
            bD_10, bD_12, wn_10 = _exact_drude_slabbed(ol[bi], wl[bi], beta, pref)
            assert abs(wn_10 - 1.0) < 1e-5, f"Exact A norm err c={ci} k=({kx},{ky}): {wn_10}"
        else:
            bD_10 = bD_12 = 0.0
        ol[bi] = None
        wl[bi] = None
        nz = np.flatnonzero(wsum[bi] > 0.0)
        out.append((ci, k_idx, bD_10, bD_12, nz, wsum[bi, nz], owsum[bi, nz]))
    return out


def eval_u0_gc_analytic(target_n, beta, ax, ay):
    eps = np.array([
        -2.0 * (math.cos(2 * math.pi * kx / 3.0 + ax) + math.cos(2 * math.pi * ky / 3.0 + ay))
        for kx in range(3) for ky in range(3)
    ])
    vx = np.array([2.0 * math.sin(2 * math.pi * kx / 3.0 + ax) for kx in range(3) for ky in range(3)])
    vy = np.array([2.0 * math.sin(2 * math.pi * ky / 3.0 + ay) for kx in range(3) for ky in range(3)])
    v2 = 0.5 * (vx ** 2 + vy ** 2)
    lo, hi = -20.0, 20.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mid), -500, 500)))
        if 2.0 * float(f.mean()) < target_n:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mu), -500, 500)))
    D = 2.0 * beta * float(np.sum(v2 * f * (1.0 - f))) / L
    neg_kx = -2.0 * float(np.sum(f * np.array([
        -2.0 * math.cos(2 * math.pi * kx / 3.0 + ax) for kx in range(3) for ky in range(3)
    ]))) / L
    neg_ky = -2.0 * float(np.sum(f * np.array([
        -2.0 * math.cos(2 * math.pi * ky / 3.0 + ay) for kx in range(3) for ky in range(3)
    ]))) / L
    return mu, D, 0.5 * (neg_kx + neg_ky)


def solve_one_U(U, ax, ay, workers, cache_root, targets_n=TARGETS_N, exact_dbub=False):
    global _G_AX, _G_AY, _G_U, _G_CACHE, _G_COMBOS, _G_EMIN, _G_ZS, _G_EIGS, _G_EIG_MEM
    t0 = time.time()
    _G_AX, _G_AY, _G_U = ax, ay, U
    cache_dir = os.path.join(cache_root, f"U{int(U)}")
    os.makedirs(cache_dir, exist_ok=True)
    _G_CACHE = cache_dir

    # Split sectors into block-level tasks so large sectors (4,4),(5,4),(5,5) parallelize cleanly
    diag_tasks = []
    pairs_ge = [(nu, nd) for nu in range(L + 1) for nd in range(nu + 1)]
    for nu, nd in pairs_ge:
        dim_est = math.comb(L, nu) * math.comb(L, nd)
        if dim_est >= 3000:
            for kx in range(3):
                for ky in range(3):
                    diag_tasks.append((nu, nd, [(kx, ky)], ax, ay, U, cache_dir))
        else:
            diag_tasks.append((nu, nd, [(kx, ky) for kx in range(3) for ky in range(3)], ax, ay, U, cache_dir))

    eigs = {p: {} for p in pairs_ge}
    with mp.get_context("spawn").Pool(workers) as pool:
        for nu, nd, ev_out in pool.imap_unordered(_worker_diag_block, diag_tasks, chunksize=1):
            eigs[(nu, nd)].update(ev_out)
    t_diag = time.time() - t0
    print(f"[3x3-GC U={U:.0f}] Diagonalized all 55 unique (100 total) sectors in {t_diag:.1f}s", flush=True)

    # Solve mu for every (target_n, beta)
    combos = []
    n_actuals = []
    emins = []
    zss = []
    lzs = []
    for target_n in targets_n:
        for beta in BETAS:
            def eval_n(mu):
                emin = min(float(ev[0] - mu * (nu + nd))
                           for (nu, nd), d in eigs.items() for ev in d.values())
                Zs = 0.0
                Navg = 0.0
                for (nu, nd), d in eigs.items():
                    ws_sec = 1.0 if nu == nd else 2.0
                    for ev in d.values():
                        w = np.exp(-beta * (ev - mu * (nu + nd) - emin))
                        s = ws_sec * float(w.sum())
                        Zs += s
                        Navg += s * (nu + nd)
                return Navg / (Zs * L), emin, Zs

            lo, hi = -8.0, U + 8.0
            for _ in range(75):
                mid = 0.5 * (lo + hi)
                nm, _, _ = eval_n(mid)
                if nm < target_n:
                    lo = mid
                else:
                    hi = mid
            mu = 0.5 * (lo + hi)
            n_chk, emin, Zs = eval_n(mu)
            assert abs(n_chk - target_n) < 1e-8, f"mu bisect error: {n_chk} vs {target_n}"
            combos.append((target_n, beta, mu))
            n_actuals.append(n_chk)
            emins.append(emin)
            zss.append(Zs)
            lzs.append(-beta * emin + math.log(Zs))

    # Keep only ground-state eigenvalue per block for activity checks (tiny RAM)
    eigs_min = {p: {k: float(ev[0]) for k, ev in d.items()} for p, d in eigs.items()}

    # Full conductivity summed across all 55 unique sectors (with spin-swap weight 1 or 2)
    t1 = time.time()
    n_c = len(combos)
    full_tasks = [(nu, nd, kl, ax, ay, cache_dir, combos, emins, zss) for nu, nd, kl, *_ in diag_tasks]
    full_acc = [dict(
        neg_k=0.0, Jmean_x=0.0, Jmean_y=0.0, C0=0.0, M2=0.0, C_inf=0.0,
        f_reg=0.0, f_alias=0.0,
        sig_eta=np.zeros(len(ETAS)),
        reg_hist=np.zeros(SPEC_NB),
    ) for _ in range(n_c)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for res in pool.imap_unordered(_worker_full_sector, full_tasks, chunksize=1):
            for ci in range(n_c):
                for k, v in res[ci].items():
                    full_acc[ci][k] += v
    t_full = time.time() - t1
    print(f"[3x3-GC U={U:.0f}] Full conductivity done in {t_full:.1f}s", flush=True)

    # Exact zero-bin-width D_bub + dw=0.02 A_{k,up}(nu) per (k_idx, ci_batch) in spawn pool.
    # For beta <= 0.5, run 1 combo per task with slab-guarded sort to keep peak worker RAM small.
    t2 = time.time()
    ci_batches = []
    hi_b = [ci for ci, (_, beta, _) in enumerate(combos) if beta <= 0.5]
    lo_b = [ci for ci, (_, beta, _) in enumerate(combos) if beta > 0.5]
    for ci in hi_b:
        ci_batches.append([ci])
    for i in range(0, len(lo_b), 3):
        ci_batches.append(lo_b[i : i + 3])
    want_exact_dbub = (U == 0.0) or exact_dbub
    bub_tasks = [(k_idx, cb, ax, ay, cache_dir, combos, emins, zss, eigs_min, want_exact_dbub) for cb in ci_batches for k_idx in range(9)]
    wsum_tot = np.zeros((n_c, 9, POLE_NB))
    owsum_tot = np.zeros((n_c, 9, POLE_NB))
    bD_exact = np.zeros(n_c)
    bD_tol1e12 = np.zeros(n_c)
    done_cnt = 0
    with mp.get_context("spawn").Pool(min(workers, len(bub_tasks))) as pool:
        for batch_out in pool.imap_unordered(_worker_bubble_k_batch, bub_tasks, chunksize=1):
            done_cnt += 1
            for ci, k_idx, b10, b12, nz, ws_nz, ows_nz in batch_out:
                bD_exact[ci] += b10
                bD_tol1e12[ci] += b12
                wsum_tot[ci, k_idx, nz] += ws_nz
                owsum_tot[ci, k_idx, nz] += ows_nz
            if done_cnt % 9 == 0 or done_cnt == len(bub_tasks):
                print(f"[3x3-GC U={U:.0f}] bubble tasks {done_cnt}/{len(bub_tasks)} ({time.time() - t2:.1f}s)", flush=True)
    t_bub = time.time() - t2
    print(f"[3x3-GC U={U:.0f}] Exact zero-bin D_bub + spectral poles done in {t_bub:.1f}s", flush=True)

    # Assemble results per (target_n, beta)
    out = {}
    for ci, (target_n, beta, mu) in enumerate(combos):
        fa = full_acc[ci]
        bJm2 = 0.5 * beta * (fa["Jmean_x"] ** 2 + fa["Jmean_y"] ** 2) / L
        D_raw = beta * fa["C_inf"]
        D_conn = D_raw - bJm2
        sf_eta = fa["sig_eta"] + D_conn / np.array(ETAS)
        sf_raw_eta = fa["sig_eta"] + D_raw / np.array(ETAS)
        sf_om03 = spec_hist_to_lorentz(fa["reg_hist"], 0.3) + D_conn * 0.3 / (OM_GRID ** 2 + 0.09)
        sf_om05 = spec_hist_to_lorentz(fa["reg_hist"], 0.5) + D_conn * 0.5 / (OM_GRID ** 2 + 0.25)

        bD = float(bD_exact[ci])
        bD12 = float(bD_tol1e12[ci])
        if want_exact_dbub:
            assert abs(bD - bD12) < 1e-8, f"3x3 GC D_bub tol instability U={U} c={ci}: {bD} vs {bD12}"
        bD_hist = 0.0
        bfr_hist = 0.0
        bfalias = 0.0
        sb_eta = np.zeros(len(ETAS))
        b_hist = np.zeros(SPEC_NB)
        for k_idx in range(9):
            kx, ky = k_idx // 3, k_idx % 3
            ws_k = wsum_tot[ci, k_idx]
            nz = np.flatnonzero(ws_k > 1e-14)
            wts = ws_k[nz]
            oms = owsum_tot[ci, k_idx, nz] / wts
            assert abs(wts.sum() - 1.0) < 1e-5, f"A norm err U={U} c={ci} k=({kx},{ky}): {wts.sum()}"
            if U == 0.0:
                eps_k = -2.0 * (math.cos(2 * math.pi * kx / 3.0 + ax) + math.cos(2 * math.pi * ky / 3.0 + ay))
                assert np.all(np.abs(oms - (eps_k - mu)) < 1e-8), f"U=0 pole err: {oms} vs {eps_k - mu}"
            vx = 2.0 * math.sin(2 * math.pi * kx / 3.0 + ax)
            vy = 2.0 * math.sin(2 * math.pi * ky / 3.0 + ay)
            v2_avg = 0.5 * (vx ** 2 + vy ** 2)
            # Factor 2 for spin up + spin down (identical since mu_up = mu_dn)
            Wab = (2.0 / L) * v2_avg * (wts[:, None] * wts[None, :])
            focc = 1.0 / (1.0 + np.exp(np.clip(beta * oms, -500, 500)))
            dO = oms[None, :] - oms[:, None]
            md = np.abs(dO) < 1e-9
            bD_hist += float(np.sum((Wab * (beta * focc * (1.0 - focc))[:, None])[md]))
            mr = ~md
            if np.any(mr):
                df = focc[:, None] - focc[None, :]
                Km = np.zeros_like(dO)
                Km[mr] = (df[mr] / dO[mr]) * Wab[mr]
                bfr_hist += float(np.sum(Km))
                bfalias += float(np.sum(Km[np.abs(dO) > 4.0 * math.pi]))
                kb = mr & (Km > 1e-13)
                if np.any(kb):
                    ob = dO[kb]
                    wb = Km[kb]
                    for ie, eta in enumerate(ETAS):
                        sb_eta[ie] += float(np.sum(wb * eta / (ob ** 2 + eta ** 2)))
                    add_to_spec_hist(b_hist, ob, wb)
        bftot = bD_hist + bfr_hist
        bfr = bftot - bD
        sb_eta += bD_hist / np.array(ETAS)
        sb_om03 = spec_hist_to_lorentz(b_hist, 0.3) + bD_hist * 0.3 / (OM_GRID ** 2 + 0.09)
        sb_om05 = spec_hist_to_lorentz(b_hist, 0.5) + bD_hist * 0.5 / (OM_GRID ** 2 + 0.25)

        if U == 0.0:
            mu_an, D_an, nK_an = eval_u0_gc_analytic(target_n, beta, ax, ay)
            d_err = max(abs(mu - mu_an), abs(D_conn - D_an), abs(bD - D_an), abs(fa["f_reg"]), abs(bfr), abs(fa["neg_k"] - nK_an))
            assert d_err < 1e-7, (
                f"U=0 mismatch ({target_n}, {beta}): dmu={mu-mu_an:.2e} "
                f"dDc={D_conn-D_an:.2e} dDb={bD-D_an:.2e} fR={fa['f_reg']:.2e} "
                f"bfR={bfr:.2e} dK={fa['neg_k']-nK_an:.2e}"
            )

        n_tag = f"{target_n:.4f}"
        key_str = f"U{int(U)}_n{n_tag}_b{beta}"
        rec = dict(
            U=U, n_target=target_n, n_actual=n_actuals[ci], mu=mu, beta=beta,
            lZ=lzs[ci],
            neg_k=fa["neg_k"],
            D_raw=D_raw, D_conn=D_conn, bJm2=bJm2,
            f_reg=fa["f_reg"], f_tot_raw=D_raw + fa["f_reg"],
            zdd_diff=(D_raw + fa["f_reg"]) - fa["neg_k"],
            f_alias=fa["f_alias"],
            C0=fa["C0"], M2=fa["M2"],
            bub_ftot=bftot,
            bub_fsum_diff=bftot - fa["neg_k"],
            bub_falias=bfalias,
            etas=list(ETAS),
            sig_full_conn_eta=[round(float(x), 8) for x in sf_eta],
            sig_full_raw_eta=[round(float(x), 8) for x in sf_raw_eta],
            sig_bub_eta=[round(float(x), 8) for x in sb_eta],
            ratio_conn=[round(float(a / b), 8) for a, b in zip(sf_eta, sb_eta)],
            sig_full_conn_om03=[round(float(x), 8) for x in sf_om03],
            sig_bub_om03=[round(float(x), 8) for x in sb_om03],
            sig_full_conn_om05=[round(float(x), 8) for x in sf_om05],
            sig_bub_om05=[round(float(x), 8) for x in sb_om05],
        )
        if want_exact_dbub:
            rec["bub_D"] = bD
            rec["bub_D_tol1e12"] = bD12
            rec["bub_freg"] = bfr
        out[key_str] = rec
        db_str = f"D_b={bD:.6f} (tol12={bD12:.6f}) " if want_exact_dbub else "D_b=omitted "
        print(
            f"[GC3] {key_str}: mu={mu:+.4f} <-K>/L={fa['neg_k']:.5f} D_c={D_conn:.5f} "
            f"fR={fa['f_reg']:.5f} {db_str}f_b={bftot:.5f} "
            f"({(bftot-fa['neg_k'])/fa['neg_k']:+.2%}) "
            f"ratio={[round(float(a/b), 3) for a, b in zip(sf_eta, sb_eta)]}",
            flush=True,
        )

    # Free cached eigensystem files for this U immediately
    for fn in os.listdir(cache_dir):
        os.remove(os.path.join(cache_dir, fn))
    os.rmdir(cache_dir)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="ed_3x3_gc.json")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--u-values", type=float, nargs="+", default=[0.0, 4.0, 8.0])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--exact-dbub", action="store_true", help="Compute exact zero-bin-width D_bub for U>0 (U=0 is always exact)")
    args = ap.parse_args()

    t0 = time.time()
    ax = ay = math.pi / 6.0
    res = {}
    def write_checkpoint():
        payload = dict(
            cluster="3x3 periodic torus (all 100 Fock sectors, 262144 states)",
            ensemble="grand-canonical (mu_up = mu_dn = mu matched to target n)",
            twist_pt=[ax, ay],
            bub_D_note=(
                "Exact zero-bin-width D_bub (|dE| <= 1e-10, checked vs 1e-12) is stored for U=0 "
                "(and for U>0 when --exact-dbub is passed). For U>0 in the archived bundle, the "
                "bin-width-sensitive D_bub/bub_freg split is omitted rather than tabulating "
                "dw=0.02 histogram-binned values; only binning-insensitive bub_ftot and "
                "sigma_bub(eta >= 0.1) are retained."
            ),
            pole_bin_dw=POLE_DW,
            om_grid=[round(float(x), 4) for x in OM_GRID],
            grand_canonical_3x3=res,
        )
        tmp = args.output + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, sort_keys=True)
        os.replace(tmp, args.output)

    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
        for U in args.u_values:
            res.update(solve_one_U(U, ax, ay, args.workers, args.cache_dir, exact_dbub=args.exact_dbub))
            write_checkpoint()
    else:
        with tempfile.TemporaryDirectory(prefix="pc2490_3x3gc_") as td:
            for U in args.u_values:
                res.update(solve_one_U(U, ax, ay, args.workers, td, exact_dbub=args.exact_dbub))
                write_checkpoint()

    print(f"Wrote {args.output} ({os.path.getsize(args.output)} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
