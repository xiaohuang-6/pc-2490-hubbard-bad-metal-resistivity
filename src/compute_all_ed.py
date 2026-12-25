"""Exact symmetry-blocked (kx, Py) ED helpers for the 4x2 open-y Hubbard ladder.

Provides:
  - 4x2 sector operator builders (K, J_x, K_x, T_x, P_y) and symmetry projectors.
  - Canonical ED evaluator (exact Kubo sum rules, annealed & quenched Kohn identities).
  - U=0 2D infinite square-lattice (256x256 BZ) thermodynamic-limit benchmark.

Used by src/run_4x2_can.py and src/run_4x2_gc.py.
"""
import itertools
import json
import math
import os
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

BETAS = [0.5, 1.0, 2.0, 4.0]
ETAS = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
OM_GRID = np.linspace(0.0, 12.0, 121)  # d_om = 0.1
T_GRID = np.arange(81) * 0.25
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


def build_4x2_sector_ops(ax, ay=0.0):
    X, Y = 4, 2
    L = 8
    bonds = []
    for i in range(L):
        x, y = i % X, i // X
        for a, b, t in [(1, 0, 1.0), (0, 1, 1.0)]:
            if b and y + b not in [0, 1]:
                continue
            k = (x + a) % X + X * ((y + b) % Y)
            A = -t * np.exp(1j * (ax * a + ay * b))
            bonds.append((i, k, A, a))

    sec = {}
    for n in range(L + 1):
        if n == 0:
            masks = np.array([0], dtype=int)
        else:
            c = np.array(list(itertools.combinations(range(L), n)), dtype=int)
            masks = (1 << c).sum(axis=1)
        m = len(masks)
        inv = np.full(1 << L, -1, dtype=int)
        inv[masks] = np.arange(m)
        occ = ((masks[:, None] >> np.arange(L)) & 1).astype(int)
        K = np.zeros((m, m), dtype=complex)
        J = np.zeros((m, m), dtype=complex)
        Kx = np.zeros((m, m), dtype=complex)
        for i, k, A, a in bonds:
            ii = np.flatnonzero(occ[:, i] * (1 - occ[:, k]))
            if len(ii) == 0:
                continue
            jj = inv[masks[ii] ^ (1 << i) ^ (1 << k)]
            sign = (-1.0) ** occ[ii, min(i, k) + 1 : max(i, k)].sum(axis=1)
            val = sign * A
            K[jj, ii] += val
            K[ii, jj] += val.conj()
            if a != 0:
                J[jj, ii] += 1j * a * val
                J[ii, jj] += -1j * a * val.conj()
                Kx[jj, ii] += val
                Kx[ii, jj] += val.conj()

        def perm_op(kind):
            p = np.zeros(m, dtype=int)
            s = np.ones(m)
            for idx, mk in enumerate(masks):
                pos = [i for i in range(L) if (mk >> i) & 1]
                if kind == "tx":
                    mp = [((i % X + 1) % X) + X * (i // X) for i in pos]
                else:
                    mp = [(i % X) + X * (Y - 1 - i // X) for i in pos]
                invs = 0
                for a_i in range(len(mp)):
                    for b_i in range(a_i + 1, len(mp)):
                        if mp[a_i] > mp[b_i]:
                            invs += 1
                p[idx] = inv[sum(1 << q for q in mp)]
                if invs % 2:
                    s[idx] = -1.0
            return p, s

        sec[n] = dict(
            masks=masks, inv=inv, occ=occ,
            K=sp.csr_matrix(K), J=sp.csr_matrix(J), Kx=sp.csr_matrix(Kx),
            tx=perm_op("tx"), py=perm_op("py"),
        )
    return sec


def build_sym_projectors(sec, nu, nd):
    X = 4
    su, sd = sec[nu], sec[nd]
    mu_d, md_d = len(su["masks"]), len(sd["masks"])
    N = mu_d * md_d
    pu_t, sgn_u_t = su["tx"]
    pd_t, sgn_d_t = sd["tx"]
    pu_p, sgn_u_p = su["py"]
    pd_p, sgn_d_p = sd["py"]
    iu_grid = np.repeat(np.arange(mu_d), md_d)
    id_grid = np.tile(np.arange(md_d), mu_d)
    tx_map = pu_t[iu_grid] * md_d + pd_t[id_grid]
    tx_sgn = sgn_u_t[iu_grid] * sgn_d_t[id_grid]
    py_map = pu_p[iu_grid] * md_d + pd_p[id_grid]
    py_sgn = sgn_u_p[iu_grid] * sgn_d_p[id_grid]

    visited = np.zeros(N, dtype=bool)
    blocks = {(kx, p): [] for kx in range(X) for p in range(2)}
    phase_table = [np.exp(-1j * 2 * np.pi * kx * np.arange(4) / X) for kx in range(X)]
    for r0 in range(N):
        if visited[r0]:
            continue
        orb_idx = np.empty((4, 2), dtype=int)
        orb_sgn = np.empty((4, 2), dtype=float)
        cur_i, cur_s = r0, 1.0
        for r in range(4):
            orb_idx[r, 0] = cur_i
            orb_sgn[r, 0] = cur_s
            orb_idx[r, 1] = py_map[cur_i]
            orb_sgn[r, 1] = cur_s * py_sgn[cur_i]
            visited[orb_idx[r, 0]] = True
            visited[orb_idx[r, 1]] = True
            cur_s *= tx_sgn[cur_i]
            cur_i = tx_map[cur_i]
        for kx in range(X):
            pr = phase_table[kx]
            for p_i, pv in enumerate((1.0, -1.0)):
                vd = {}
                for r in range(4):
                    for s_i in range(2):
                        it = int(orb_idx[r, s_i])
                        vd[it] = vd.get(it, 0.0) + pr[r] * (pv ** s_i) * orb_sgn[r, s_i]
                n2 = sum(abs(v) ** 2 for v in vd.values())
                if n2 > 1e-12:
                    inv_n = 1.0 / math.sqrt(n2)
                    blocks[(kx, p_i)].append({k: v * inv_n for k, v in vd.items()})
    projs = {}
    for key, vecs in blocks.items():
        if not vecs:
            continue
        rows, cols, vals = [], [], []
        for col, vd in enumerate(vecs):
            for r, v in vd.items():
                rows.append(r)
                cols.append(col)
                vals.append(v)
        projs[key] = sp.csr_matrix((vals, (rows, cols)), shape=(N, len(vecs)))
    return projs


def diag_sector(sec, projs_cache, nu, nd, U):
    su, sd = sec[nu], sec[nd]
    K_sp = sp.kronsum(sd["K"], su["K"], format="csr")
    J_sp = sp.kronsum(sd["J"], su["J"], format="csr")
    Kx_sp = sp.kronsum(sd["Kx"], su["Kx"], format="csr")
    dbl = (su["occ"] @ sd["occ"].T).ravel()
    H_sp = K_sp + sp.diags(U * dbl, format="csr")
    D_sp = sp.diags(dbl.astype(float), format="csr")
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
        Db = (P.conj().T @ (D_sp @ P)).toarray()
        Db = 0.5 * (Db + Db.conj().T)
        Je = ec.conj().T @ Jb @ ec
        Kxe_diag = np.diag(ec.conj().T @ Kxb @ ec).real
        De_diag = np.diag(ec.conj().T @ Db @ ec).real
        sdata[key] = (P, ev, ec, Je, Kxe_diag, De_diag)
    return sdata


def eval_canonical_from_sdata(sdata, betas, L=8):
    emin = min(float(v[1][0]) for v in sdata.values())
    res = {}
    for beta in betas:
        Z_shift = sum(float(np.exp(-beta * (ev - emin)).sum()) for _, ev, _, _, _, _ in sdata.values())
        lZ = -beta * emin + math.log(Z_shift)
        neg_kx = 0.0
        E_avg = 0.0
        dbl_avg = 0.0
        Jmean = 0.0
        C0 = 0.0
        C_inf = 0.0
        f_reg = 0.0
        f_alias = 0.0
        M2 = 0.0
        C_t = np.zeros(len(T_GRID), dtype=complex)
        sig_eta = np.zeros(len(ETAS))
        reg_hist = np.zeros(N_BINS)
        for _, ev, _, Je, Kxe_d, De_d in sdata.values():
            p = np.exp(-beta * (ev - emin)) / Z_shift
            E_avg += float(np.sum(p * ev))
            neg_kx -= float(np.sum(p * Kxe_d)) / L
            dbl_avg += float(np.sum(p * De_d)) / L
            Jmean += float(np.sum(p * np.diag(Je).real))
            absJ2 = np.abs(Je) ** 2
            dE = ev[None, :] - ev[:, None]  # Em - En
            w_p = (p[:, None] * absJ2) / L
            C0 += float(np.sum(w_p))
            M2 += float(np.sum(w_p * (dE ** 2)))
            md = np.abs(dE) < 1e-10
            C_inf += float(np.sum(w_p[md]))
            mr = ~md
            if np.any(mr):
                dp = p[:, None] - p[None, :]
                wr = np.zeros_like(dE)
                wr[mr] = (dp[mr] / dE[mr]) * absJ2[mr] / L
                f_reg += float(np.sum(wr))
                f_alias += float(np.sum(wr[np.abs(dE) > 4.0 * math.pi]))
                keep = mr & (np.abs(wr) > 1e-15)
                if np.any(keep):
                    ok = dE[keep]
                    wk = wr[keep]
                    for i_e, eta in enumerate(ETAS):
                        sig_eta[i_e] += float(np.sum(wk * eta / (ok ** 2 + eta ** 2)))
                    add_to_hist(reg_hist, ok, wk)
            keep_t = w_p > 1e-15
            if np.any(keep_t):
                dt_e = dE[keep_t]
                wt_e = w_p[keep_t]
                for s_idx in range(0, len(wt_e), 50000):
                    de_c = dt_e[s_idx : s_idx + 50000]
                    we_c = wt_e[s_idx : s_idx + 50000]
                    C_t += we_c @ np.exp(-1j * np.outer(de_c, T_GRID))
        for i_e, eta in enumerate(ETAS):
            sig_eta[i_e] += (beta * C_inf) / eta
        sig_om_03 = hist_to_lorentz(reg_hist, 0.3) + (beta * C_inf) * 0.3 / (OM_GRID ** 2 + 0.09)
        sig_om_05 = hist_to_lorentz(reg_hist, 0.5) + (beta * C_inf) * 0.5 / (OM_GRID ** 2 + 0.25)
        res[beta] = dict(
            lZ=lZ, E_per_site=E_avg / L, dbl=dbl_avg, neg_kx=neg_kx,
            Jmean=Jmean, C0=C0, M2=M2, C_inf=C_inf, beta_Cinf=beta * C_inf,
            f_reg=f_reg, f_alias=f_alias,
            sig_eta=sig_eta, sig_om_03=sig_om_03, sig_om_05=sig_om_05, C_t=C_t,
        )
    return res


def run_u0_thermo():
    """Exact U=0 infinite square lattice (256x256 BZ) benchmark."""
    Nk = 256
    k = (np.arange(Nk) + 0.5) * (2.0 * math.pi / Nk)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    eps = -2.0 * (np.cos(kx) + np.cos(ky))
    vx2 = 4.0 * (np.sin(kx) ** 2)
    out = {}
    for target_n in [1.0, 0.888889, 0.777778, 0.75]:
        for beta in BETAS:
            if abs(target_n - 1.0) < 1e-12:
                mu = 0.0
            else:
                lo, hi = -8.0, 8.0
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mid), -500, 500)))
                    if 2.0 * float(f.mean()) < target_n:
                        lo = mid
                    else:
                        hi = mid
                mu = 0.5 * (lo + hi)
            f = 1.0 / (1.0 + np.exp(np.clip(beta * (eps - mu), -500, 500)))
            neg_kx = 2.0 * float(np.mean(2.0 * np.cos(kx) * f))
            D_c = 2.0 * beta * float(np.mean(vx2 * f * (1.0 - f)))
            out[f"n{target_n:.3f}_b{beta}"] = dict(
                n=2.0 * float(f.mean()), mu=mu, beta=beta, neg_kx=neg_kx, D_c=D_c,
                fsum_err=abs(D_c - neg_kx),
            )
    return out
