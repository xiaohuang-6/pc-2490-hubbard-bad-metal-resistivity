#!/usr/bin/env python3
"""Certified kernel constants (flint.arb), exact expm_multiply vs eigh check,
exact beta=0 Frobenius moment checks, and bare U=0 twist-shell swings.
"""
import argparse
import itertools
import json
import math
import os
import sys
from fractions import Fraction
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from compute_all_ed import build_4x2_sector_ops, build_sym_projectors


def check_kernels():
    import flint
    M = 80
    dt = 0.25
    N = M + 1
    flint.ctx.dps = 50
    pi = flint.arb.pi()
    a = pi / (N + 1)
    g_fk = [((N - m + 1) * (a * m).cos() + (a * m).sin() / a.tan()) / (N + 1) for m in range(N)]
    g_fk_f = np.array([float(x) for x in g_fk])
    g_fj_f = 1.0 - np.arange(N) / N
    g_hn_f = 0.5 * (1.0 + np.cos(np.pi * np.arange(N) / M))
    theta = np.linspace(0, np.pi, 10001)
    cm = np.cos(np.outer(theta, np.arange(1, N)))
    W_fk = 1.0 + 2.0 * (cm @ g_fk_f[1:])
    W_fj = 1.0 + 2.0 * (cm @ g_fj_f[1:])
    W_hn = 1.0 + 2.0 * (cm @ g_hn_f[1:])

    def hwhm(W):
        half = 0.5 * W[0]
        idx = int(np.argmax(W < half))
        th = theta[idx - 1] + (theta[idx] - theta[idx - 1]) * (W[idx - 1] - half) / (W[idx - 1] - W[idx])
        return float(th / dt)

    return dict(
        M=M, dt=dt, T_max=M * dt, nyquist_omega=math.pi / dt,
        fk_g0=float(g_fk[0]),
        fk_g1_arb=g_fk[1].str(20),
        fk_peak_W0=float(W_fk[0]),
        fk_min_rel=float(W_fk.min() / W_fk[0]),
        fk_hwhm_omega=hwhm(W_fk),
        fk_sidelobe_max_rel=float(np.max(W_fk[theta > 0.25]) / W_fk[0]),
        fejer_min_rel=float(W_fj.min() / W_fj[0]),
        fejer_hwhm_omega=hwhm(W_fj),
        fejer_sidelobe_max_rel=float(np.max(W_fj[theta > 0.25]) / W_fj[0]),
        hann_min_rel=float(W_hn.min() / W_hn[0]),
        hann_hwhm_omega=hwhm(W_hn),
        fk_weights=[round(float(x), 14) for x in g_fk_f],
    )


def check_expm_and_exact_moments():
    sec = build_4x2_sector_ops(0.23, 0.0)
    su = sec[3]
    K_sp = sp.kronsum(su["K"], su["K"], format="csr")
    J_sp = sp.kronsum(su["J"], su["J"], format="csr")
    dbl = (su["occ"] @ su["occ"].T).ravel()
    H_sp = K_sp + sp.diags(8.0 * dbl, format="csr")
    N = H_sp.shape[0]
    projs = build_sym_projectors(sec, 3, 3)
    rng = np.random.default_rng([2490, 3, 999])
    v0 = rng.normal(size=N) + 1j * rng.normal(size=N)
    v0 /= la.norm(v0)
    y_ex = np.zeros(N, dtype=complex)
    y_sp = sla.expm_multiply(H_sp * (-2.0), v0)
    blk_eig = {}
    for key, P in projs.items():
        Hb = (P.conj().T @ (H_sp @ P)).toarray()
        Hb = 0.5 * (Hb + Hb.conj().T)
        ev, ec = la.eigh(Hb)
        Jb = (P.conj().T @ (J_sp @ P)).toarray()
        Jb = 0.5 * (Jb + Jb.conj().T)
        Je = ec.conj().T @ Jb @ ec
        cv0 = ec.conj().T @ (P.conj().T @ v0)
        y_ex += P @ (ec @ (np.exp(-2.0 * ev) * cv0))
        blk_eig[key] = (P, ev, ec, Je)
    imag_rel_err = float(la.norm(y_sp - y_ex) / la.norm(y_ex))
    v_ex = y_ex / la.norm(y_ex)
    w_ex = J_sp @ v_ex
    v_sp, w_sp = v_ex.copy(), w_ex.copy()
    coeffs = {
        k: (ec.conj().T @ (P.conj().T @ v_ex), ec.conj().T @ (P.conj().T @ w_ex))
        for k, (P, ev, ec, Je) in blk_eig.items()
    }
    max_dc = 0.0
    max_norm_err = 0.0
    for step in range(81):
        t = 0.25 * step
        c_ex = 0.0j
        for k, (P, ev, ec, Je) in blk_eig.items():
            cv, cw = coeffs[k]
            ph = np.exp(-1j * ev * t)
            c_ex += np.vdot(ph * cv, Je @ (ph * cw)) / 8.0
        c_sp = np.vdot(v_sp, J_sp @ w_sp) / 8.0
        max_dc = max(max_dc, float(abs(c_ex - c_sp)))
        max_norm_err = max(max_norm_err, float(abs(la.norm(v_sp) - 1.0)))
        if step < 80:
            v_sp, w_sp = sla.expm_multiply(H_sp * (-0.25j), np.stack((v_sp, w_sp), axis=1)).T

    def exact_m0_m2_check(U, up, dn):
        L = 8
        sec_t = build_4x2_sector_ops(0.23, 0.0)
        su_t, sd_t = sec_t[up], sec_t[dn]
        H_t = sp.kronsum(sd_t["K"], su_t["K"], format="csr") + sp.diags(U * (su_t["occ"] @ sd_t["occ"].T).ravel(), format="csr")
        J_t = sp.kronsum(sd_t["J"], su_t["J"], format="csr")
        N_t = H_t.shape[0]
        m0_num = float((J_t.multiply(J_t.conj())).sum().real) / (L * N_t)
        comm = J_t @ H_t - H_t @ J_t
        m2_num = float((comm.multiply(comm.conj())).sum().real) / (L * N_t)
        m0_ex = float(Fraction(2 * (up * (L - up) + dn * (L - dn)), L * (L - 1)))
        m2_ex = float(Fraction(8 * int(U) ** 2 * up * (L - up) * dn * (L - dn), (L * (L - 1)) ** 2))
        return dict(U=U, up=up, dn=dn, m0_num=m0_num, m0_ex=m0_ex, m0_err=abs(m0_num - m0_ex),
                    m2_num=m2_num, m2_ex=m2_ex, m2_err=abs(m2_num - m2_ex))

    def bare_swing(X, Y, up, dn):
        gs = []
        a_x = np.linspace(-math.pi / X, math.pi / X, 121)
        a_y = [0.0] if Y == 2 else np.linspace(-math.pi / Y, math.pi / Y, 121)
        for ax in a_x:
            for ay in a_y:
                eps = sorted([
                    -2.0 * (math.cos(2 * math.pi * ix / X + ax) + (0.0 if Y == 2 else math.cos(2 * math.pi * iy / Y + ay)))
                    - ((1 if iy == 0 else -1) if Y == 2 else 0.0)
                    for ix in range(X) for iy in range(Y)
                ])
                gs.append(sum(eps[:up]) + sum(eps[:dn]))
        return dict(X=X, Y=Y, up=up, dn=dn, E0_min=min(gs), E0_max=max(gs), swing=max(gs) - min(gs))

    return dict(
        expm_4x2_U8_33_b4=dict(imag_rel_err=imag_rel_err, max_dC_t0_20=max_dc, max_norm_err=max_norm_err),
        beta0_moment_checks=[exact_m0_m2_check(4, 4, 4), exact_m0_m2_check(8, 3, 3)],
        bare_twist_swings=[bare_swing(3, 3, 4, 4), bare_swing(3, 3, 4, 3), bare_swing(4, 2, 4, 4), bare_swing(4, 2, 3, 3)],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="kernels_and_checks.json")
    args = ap.parse_args()
    out = dict(kernels=check_kernels(), checks=check_expm_and_exact_moments())
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
