#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Reproducible Verification Suite for Fluctuation-Response Decompositions
in Open Quantum Systems (GKSL / Lindblad Dynamics).

Verifies:
  - Suite Q1: Lemma 1 and Theorem 1:
              (a) Right-GNS martingale covariance [Eq. (9)] vs. second-order tilted-Liouvillian perturbation.
              (b) Full-basis Riesz-Gram reconstruction [Eq. (15)] built non-circularly from separate
                  finite-difference perturbations of L_k (at fixed H) and H (at fixed L_k).
              (c) Dynamical rank-deficient steady state (3-level system relaxing into a 2D active
                  subspace, rank(rho_ss) = 2 < d = 3) reconstructed via Moore-Penrose G_{rho_ss}^+ from
                  direct finite-difference generator perturbations.
  - Suite Q2: Finite-time nonautonomous Lindblad protocols with nonzero state operators (O != 0) across
              jump-counting, continuous homodyne, and hybrid jump + homodyne unravelings.
  - Suite Q3: Theorem 2 (SLH Coherent-Probe Orthogonal Decomposition):
              (a) Active squeezed single-mode cavity (Degenerate Parametric Amplifier, DPA) exhibiting
                  sub-shot-noise squeezing (< 1) and anti-squeezed amplification (> 1) with Var_rho(Phi) = 0
                  to numerical precision, direct SLH finite-difference probe checks, explicit Fock-tail
                  population check, and finite-time exactness from a non-Gaussian Fock state |2><2|.
              (b) Thermal linear cavity under photon counting (Gaussian state with quadratic observable,
                  confirming Var_rho(Phi) > 0 stems from nonlinearity of [Q, L]).
              (c) Driven two-level resonance fluorescence (Mollow regime) verified against SLH finite differences.
  - Suite Q4: Theorem 3 (Uncompensated Kinetic-Rate Decomposition, Euler Time-Rescaling Identity,
              Scale-Response Quantum KUR / psi-KUR equivalence, Coherence Witness, and Mandel antibunching F = 1/4).
  - Suite Q5: Theorem 4 and Corollary 4a (Quantum Local Detailed Balance, Harmonic-Flux Decomposition,
              Fixed-Barrier Affinity Bound [Eq. (26)], Operational Fermi Bias-Conductance Bound [Eq. (28)],
              and Stationary Friction Bound [Eq. (30)] in a 4-state Coherent Fermionic Double Quantum Dot).
  - Suite Q6: Theorem 5 (Finite-Time Symmetric-Barrier Friction Hierarchy and Spectral Pseudo-Entropy [Eqs. (29)-(30)]):
              (a) Separate evaluation on 100 random paired-LDB dynamical NESS systems (with backward-Poisson Q^ss),
                  200 random full-rank states, and 20 rank-2 boundary states.
              (b) Three-state ring mechanism-isolation benchmark separating multi-transition channel bundling
                  (rank(C_e) > 1, which already breaks macro-flux sigma_e^ps in purely classical diagonal chains)
                  from genuine quantum coherence (rank(C_e) = 1 elementary jumps, where sigma_e^ps == Sigma_{Q,e}^ps
                  with 0/200 failures for diagonal H, vs. frequent failures under coherent off-diagonal H).
              (c) Physical steady-state models breaking macro-flux sigma_e^ps via quantum coherence even for
                  rank-1 jumps: a weak-coupling local-master-equation asymmetric coherent double quantum dot
                  (both lead-bundled and Fock-transition-split into four rank-1 jumps) and a thermodynamically
                  consistent global-LDB 3-level degenerate V-system two-bath heat-transport model (all rank-1 jumps).
              (d) Finite-time global-master-equation 3-level degenerate V-system starting from the incoherent
                  maximally mixed state rho(0) = I_3/3 (generating genuine bath-induced coherence), verifying
                  all five steps of Eq. (30) against direct finite-difference barrier shifts.
"""

import json
import os
import platform
import sys
import numpy as np
import scipy
from scipy.integrate import solve_ivp


def build_liouvillian(H, Ls):
    """Row-major superoperator for L(rho) = -i[H, rho] + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})."""
    d = H.shape[0]
    Id = np.eye(d, dtype=complex)
    L_sup = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
    for Lk in Ls:
        LdL = Lk.conj().T @ Lk
        L_sup += np.kron(Lk, Lk.conj()) - 0.5 * (np.kron(LdL, Id) + np.kron(Id, LdL.T))
    return L_sup


def stationary_density_matrix(L_sup, d):
    """Solve L_sup @ vec(rho) = 0 with Tr(rho) = 1 via direct augmented linear least squares."""
    Id_row = np.eye(d, dtype=complex).ravel().conj()[None, :]
    A_aug = np.vstack([L_sup, Id_row])
    b_aug = np.zeros(d * d + 1, dtype=complex)
    b_aug[-1] = 1.0
    v, _, _, _ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    rho = v.reshape(d, d)
    rho = 0.5 * (rho + rho.conj().T)
    rho /= np.trace(rho)
    return rho


def drazin_resolvent(L_sup, rho_ss):
    d = rho_ss.shape[0]
    Id_vec = np.eye(d, dtype=complex).ravel()
    P_inf = np.outer(rho_ss.ravel(), Id_vec.conj())
    return np.linalg.inv(P_inf - L_sup) - P_inf


def exact_scgf_covariance_ness(L0, rho_ss, O1, x1, O2, x2, Ls, mode="jump", c1=None, c2=None, ph=None):
    """Exact second-order perturbation of the tilted Liouvillian eigenvalue at (0, 0)."""
    d = rho_ss.shape[0]
    Id = np.eye(d, dtype=complex)
    R_sup = drazin_resolvent(L0, rho_ss)

    def build_L1(O_op, x_v, c_v):
        S = 0.5 * (np.kron(O_op, Id) + np.kron(Id, O_op.T))
        for k, Lk in enumerate(Ls):
            if mode == "jump":
                S += x_v[k] * np.kron(Lk, Lk.conj())
            else:
                ep = np.exp(-1j * ph[k])
                S += c_v[k] * (ep * np.kron(Lk, Id) + np.conj(ep) * np.kron(Id, Lk.conj()))
        return S

    L1 = build_L1(O1, x1, c1)
    L2 = build_L1(O2, x2, c2)
    L12 = np.zeros_like(L0)
    for k, Lk in enumerate(Ls):
        if mode == "jump":
            L12 += (x1[k] * x2[k]) * np.kron(Lk, Lk.conj())
        else:
            L12 += (c1[k] * c2[k]) * np.kron(Id, Id)

    rho_v = rho_ss.ravel()
    Id_v = Id.ravel().conj()
    m1 = Id_v @ (L1 @ rho_v)
    m2 = Id_v @ (L2 @ rho_v)
    cov = (
        Id_v @ (L12 @ rho_v)
        + Id_v @ (L2 @ (R_sup @ (L1 @ rho_v - m1 * rho_v)))
        + Id_v @ (L1 @ (R_sup @ (L2 @ rho_v - m2 * rho_v)))
    )
    return float(np.real(cov))


def solve_quantum_poisson_ness(L0, rho_ss, src_op):
    d = rho_ss.shape[0]
    Id = np.eye(d, dtype=complex)
    mean_val = float(np.real(np.trace(src_op @ rho_ss)))
    P_adj = np.outer(Id.ravel(), rho_ss.ravel().conj())
    Q_vec = (np.linalg.inv(P_adj - L0.conj().T) - P_adj) @ (src_op - mean_val * Id).ravel()
    Q_op = Q_vec.reshape(d, d)
    return 0.5 * (Q_op + Q_op.conj().T), mean_val


def real_operator_basis(d):
    basis = []
    for m in range(d):
        for n in range(d):
            E = np.zeros((d, d), dtype=complex)
            E[m, n] = 1.0
            basis.append(E)
            basis.append(1j * E)
    return basis


def mean_mixed_ness(H_op, L_list, O_op, x_vec):
    d = H_op.shape[0]
    rho_p = stationary_density_matrix(build_liouvillian(H_op, L_list), d)
    src_p = O_op + sum(x_vec[k] * (L_list[k].conj().T @ L_list[k]) for k in range(len(L_list)))
    return float(np.real(np.trace(src_p @ rho_p)))


def test_suite_q1_noncircular_gns_and_quantum_frr():
    rng = np.random.default_rng(101)
    max_gns_cov_err = 0.0
    max_noncircular_fd_frr_err = 0.0

    # (A) 50 trials testing Lemma 1 [Eq. (9)], plus 10 trials building Eq. (15) solely from
    #     separate finite-difference perturbations of L_k (at fixed H) and H (at fixed L_k).
    for trial in range(50):
        d = 3 if trial < 10 else int(rng.integers(2, 5))
        K = 2 if trial < 10 else int(rng.integers(2, 5))
        Ah = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (Ah + Ah.conj().T)
        Ls = [0.6 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(K)]
        L0 = build_liouvillian(H, Ls)
        rho = stationary_density_matrix(L0, d)

        B1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        O1 = 0.5 * (B1 + B1.conj().T)
        x1 = rng.normal(size=K)
        B2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        O2 = 0.5 * (B2 + B2.conj().T)
        x2 = rng.normal(size=K)

        cov_exact = exact_scgf_covariance_ness(L0, rho, O1, x1, O2, x2, Ls, mode="jump")
        src1 = O1 + sum(x1[k] * (Ls[k].conj().T @ Ls[k]) for k in range(K))
        src2 = O2 + sum(x2[k] * (Ls[k].conj().T @ Ls[k]) for k in range(K))
        Q1, _ = solve_quantum_poisson_ness(L0, rho, src1)
        Q2, _ = solve_quantum_poisson_ness(L0, rho, src2)
        Phi1 = [x1[k] * Ls[k] + (Q1 @ Ls[k] - Ls[k] @ Q1) for k in range(K)]
        Phi2 = [x2[k] * Ls[k] + (Q2 @ Ls[k] - Ls[k] @ Q2) for k in range(K)]
        cov_gns = sum(float(np.real(np.trace(Phi1[k].conj().T @ Phi2[k] @ rho))) for k in range(K))
        max_gns_cov_err = max(max_gns_cov_err, abs(cov_exact - cov_gns))

        if trial < 10:
            basis = real_operator_basis(d)
            nb = len(basis)
            G_rho = np.array([
                [float(np.real(np.trace(basis[a_i].conj().T @ basis[b_i] @ rho))) for b_i in range(nb)]
                for a_i in range(nb)
            ])
            G_pinv = np.linalg.pinv(G_rho, rcond=1e-13)
            eps = 1e-7
            cov_fd_frr = 0.0
            for k in range(K):
                R1_hor_fd = np.zeros(nb)
                R2_hor_fd = np.zeros(nb)
                for a_i, B_op in enumerate(basis):
                    Ls_p = [Ls[j] + (0.5 * eps * B_op if j == k else 0.0) for j in range(K)]
                    Ls_m = [Ls[j] - (0.5 * eps * B_op if j == k else 0.0) for j in range(K)]
                    r1_jump = (mean_mixed_ness(H, Ls_p, O1, x1) - mean_mixed_ness(H, Ls_m, O1, x1)) / (2.0 * eps)
                    r2_jump = (mean_mixed_ness(H, Ls_p, O2, x2) - mean_mixed_ness(H, Ls_m, O2, x2)) / (2.0 * eps)

                    dH_op = 0.25j * (B_op.conj().T @ Ls[k] - Ls[k].conj().T @ B_op)
                    r1_ham = (mean_mixed_ness(H + eps * dH_op, Ls, O1, x1) - mean_mixed_ness(H - eps * dH_op, Ls, O1, x1)) / (2.0 * eps)
                    r2_ham = (mean_mixed_ness(H + eps * dH_op, Ls, O2, x2) - mean_mixed_ness(H - eps * dH_op, Ls, O2, x2)) / (2.0 * eps)

                    R1_hor_fd[a_i] = r1_jump + r1_ham
                    R2_hor_fd[a_i] = r2_jump + r2_ham
                cov_fd_frr += float(R1_hor_fd @ G_pinv @ R2_hor_fd)
            max_noncircular_fd_frr_err = max(max_noncircular_fd_frr_err, abs(cov_exact - cov_fd_frr))

    # (B) Dynamical rank-deficient steady-state test:
    #     3-level system {|0>, |1>, |2>} with irreversible decay |2> -> |0> yielding rank(rho_ss) = 2 < 3.
    e0, e1, e2 = np.eye(3)[:, 0], np.eye(3)[:, 1], np.eye(3)[:, 2]
    H_rd = 0.7 * (np.outer(e0, e1) + np.outer(e1, e0)) + 0.3 * np.outer(e1, e1) + 1.1 * np.outer(e2, e2)
    Ls_rd = [
        np.sqrt(0.9) * np.outer(e1, e0),
        np.sqrt(0.4) * np.outer(e0, e1),
        np.sqrt(1.3) * np.outer(e0, e2),
    ]
    L0_rd = build_liouvillian(H_rd, Ls_rd)
    rho_rd = stationary_density_matrix(L0_rd, 3)
    eig_rd = np.sort(np.real(np.linalg.eigvalsh(rho_rd)))
    x_rd = np.array([1.0, -0.5, 0.8])
    O_rd = np.zeros((3, 3), dtype=complex)
    var_rd_exact = exact_scgf_covariance_ness(L0_rd, rho_rd, O_rd, x_rd, O_rd, x_rd, Ls_rd)

    basis3 = real_operator_basis(3)
    nb3 = len(basis3)
    G_rd = np.array([
        [float(np.real(np.trace(basis3[a_i].conj().T @ basis3[b_i] @ rho_rd))) for b_i in range(nb3)]
        for a_i in range(nb3)
    ])
    G_rd_pinv = np.linalg.pinv(G_rd, rcond=1e-12)
    eps = 1e-7
    var_rd_fd = 0.0
    for k in range(3):
        R_rd = np.zeros(nb3)
        for a_i, B_op in enumerate(basis3):
            Ls_p = [Ls_rd[j] + (0.5 * eps * B_op if j == k else 0.0) for j in range(3)]
            Ls_m = [Ls_rd[j] - (0.5 * eps * B_op if j == k else 0.0) for j in range(3)]
            r_jump = (mean_mixed_ness(H_rd, Ls_p, O_rd, x_rd) - mean_mixed_ness(H_rd, Ls_m, O_rd, x_rd)) / (2.0 * eps)
            dH_op = 0.25j * (B_op.conj().T @ Ls_rd[k] - Ls_rd[k].conj().T @ B_op)
            r_ham = (mean_mixed_ness(H_rd + eps * dH_op, Ls_rd, O_rd, x_rd) - mean_mixed_ness(H_rd - eps * dH_op, Ls_rd, O_rd, x_rd)) / (2.0 * eps)
            R_rd[a_i] = r_jump + r_ham
        var_rd_fd += float(R_rd @ G_rd_pinv @ R_rd)

    return {
        "max_gns_martingale_cov_error_50_trials": max_gns_cov_err,
        "max_noncircular_fd_full_frr_error_10_trials": max_noncircular_fd_frr_err,
        "dynamical_rank2_of_3_steady_state_min_eig": float(eig_rd[0]),
        "dynamical_rank_deficient_fd_frr_error": abs(var_rd_exact - var_rd_fd),
    }


def test_suite_q2_finite_time_hybrid_unravelings():
    rng = np.random.default_rng(102)
    d = 3
    K = 2
    T = 1.3
    M0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho0 = M0 @ M0.conj().T + 0.25 * np.eye(d)
    rho0 /= np.trace(rho0)

    H0 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H0 = 0.5 * (H0 + H0.conj().T)
    H1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H1 = 0.5 * (H1 + H1.conj().T)
    L0s = [0.65 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(K)]
    Oa = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Oa = 0.5 * (Oa + Oa.conj().T)
    Ob = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Ob = 0.5 * (Ob + Ob.conj().T)

    def params_at(t):
        H_t = H0 + 0.35 * np.sin(2.1 * t) * H1
        L_t = [L0s[0] * (1.0 + 0.2 * np.cos(1.6 * t)), L0s[1] * np.exp(0.25j * t)]
        O1_t = Oa * (1.0 + 0.2 * np.cos(t))
        O2_t = Ob * (1.0 - 0.15 * np.sin(t))
        x1_t = np.array([0.9, -0.6]) * (1.0 + 0.25 * np.sin(1.4 * t))
        x2_t = np.array([-0.5, 0.8])
        c1_t = np.array([0.7, -0.4])
        c2_t = np.array([0.3, 0.65])
        ph_t = np.array([0.35, -0.75])
        return H_t, L_t, O1_t, O2_t, x1_t, x2_t, c1_t, c2_t, ph_t

    out = {}
    for mode in ["jump", "homodyne", "hybrid"]:
        det_types = ["jump", "jump"] if mode == "jump" else (["hom", "hom"] if mode == "homodyne" else ["jump", "hom"])

        def tilted_L(t, l1, l2):
            H_t, L_t, O1_t, O2_t, x1_t, x2_t, c1_t, c2_t, ph_t = params_at(t)
            Id = np.eye(d, dtype=complex)
            Ls_m = -1j * (np.kron(H_t, Id) - np.kron(Id, H_t.T))
            Ot = l1 * O1_t + l2 * O2_t
            Ls_m += 0.5 * (np.kron(Ot, Id) + np.kron(Id, Ot.T))
            for k in range(K):
                Lk = L_t[k]
                LdL = Lk.conj().T @ Lk
                if det_types[k] == "jump":
                    tilt = np.exp(l1 * x1_t[k] + l2 * x2_t[k])
                    Ls_m += tilt * np.kron(Lk, Lk.conj()) - 0.5 * (np.kron(LdL, Id) + np.kron(Id, LdL.T))
                else:
                    Ls_m += np.kron(Lk, Lk.conj()) - 0.5 * (np.kron(LdL, Id) + np.kron(Id, LdL.T))
                    ck = l1 * c1_t[k] + l2 * c2_t[k]
                    ep = np.exp(-1j * ph_t[k])
                    Ls_m += ck * (ep * np.kron(Lk, Id) + np.conj(ep) * np.kron(Id, Lk.conj())) + 0.5 * (ck ** 2) * np.kron(Id, Id)
            return Ls_m

        def log_mgf(l1, l2):
            sol = solve_ivp(lambda t, v: tilted_L(t, l1, l2) @ v, [0.0, T], rho0.ravel(), rtol=1e-12, atol=1e-14)
            return float(np.real(np.log(np.trace(sol.y[:, -1].reshape(d, d)))))

        dl = 1e-4
        cov_tilted = (log_mgf(dl, dl) - log_mgf(dl, -dl) - log_mgf(-dl, dl) + log_mgf(-dl, -dl)) / (4.0 * dl * dl * T)
        sol_f = solve_ivp(lambda t, v: tilted_L(t, 0.0, 0.0) @ v, [0.0, T], rho0.ravel(), rtol=1e-12, atol=1e-14, dense_output=True)

        def back_ode(t, y):
            _, L_t, O1_t, O2_t, x1_t, x2_t, c1_t, c2_t, ph_t = params_at(t)
            L0_adj = tilted_L(t, 0.0, 0.0).conj().T
            g1 = O1_t.copy().astype(complex)
            g2 = O2_t.copy().astype(complex)
            for k in range(K):
                Lk = L_t[k]
                if det_types[k] == "jump":
                    g1 += x1_t[k] * (Lk.conj().T @ Lk)
                    g2 += x2_t[k] * (Lk.conj().T @ Lk)
                else:
                    q_op = np.exp(-1j * ph_t[k]) * Lk + np.exp(+1j * ph_t[k]) * Lk.conj().T
                    g1 += c1_t[k] * q_op
                    g2 += c2_t[k] * q_op
            return np.concatenate([-L0_adj @ y[:d * d] - g1.ravel(), -L0_adj @ y[d * d:] - g2.ravel()])

        sol_b = solve_ivp(back_ode, [T, 0.0], np.zeros(2 * d * d, dtype=complex), rtol=1e-12, atol=1e-14, dense_output=True)
        Q1_0 = sol_b.sol(0.0)[:d * d].reshape(d, d)
        Q2_0 = sol_b.sol(0.0)[d * d:].reshape(d, d)
        cov0 = float(np.real(0.5 * np.trace((Q1_0 @ Q2_0 + Q2_0 @ Q1_0) @ rho0) - np.trace(Q1_0 @ rho0) * np.trace(Q2_0 @ rho0))) / T

        pts, wts = np.polynomial.legendre.leggauss(64)
        tg = 0.5 * T * (pts + 1.0)
        wg = 0.5 * T * wts
        gns_int = 0.0
        for tv, wv in zip(tg, wg):
            rt = sol_f.sol(tv).reshape(d, d)
            Q1t = sol_b.sol(tv)[:d * d].reshape(d, d)
            Q2t = sol_b.sol(tv)[d * d:].reshape(d, d)
            _, L_t, _, _, x1_t, x2_t, c1_t, c2_t, ph_t = params_at(tv)
            for k in range(K):
                Lk = L_t[k]
                if det_types[k] == "jump":
                    P1 = x1_t[k] * Lk + (Q1t @ Lk - Lk @ Q1t)
                    P2 = x2_t[k] * Lk + (Q2t @ Lk - Lk @ Q2t)
                else:
                    P1 = c1_t[k] * np.exp(1j * ph_t[k]) * np.eye(d) + (Q1t @ Lk - Lk @ Q1t)
                    P2 = c2_t[k] * np.exp(1j * ph_t[k]) * np.eye(d) + (Q2t @ Lk - Lk @ Q2t)
                gns_int += (wv / T) * float(np.real(np.trace(P1.conj().T @ P2 @ rt)))

        out[mode] = {
            "tilted_dyn_cov": cov_tilted - cov0,
            "gns_integral": gns_int,
            "discrepancy": abs((cov_tilted - cov0) - gns_int),
        }
    return out


def test_suite_q3_slh_coherent_probe_decomposition():
    # (A) Active squeezed single-mode cavity: Degenerate Parametric Amplifier (DPA)
    d_cav = 28
    a_op = np.zeros((d_cav, d_cav), dtype=complex)
    for n in range(1, d_cav):
        a_op[n - 1, n] = np.sqrt(float(n))
    adag = a_op.conj().T
    Id_c = np.eye(d_cav, dtype=complex)
    kappa = 1.6
    Delta_cav = 0.3
    lam_sq = 0.35

    H_dpa = Delta_cav * (adag @ a_op) + 0.5j * lam_sq * (adag @ adag - a_op @ a_op)
    L_dpa = [np.sqrt(kappa) * a_op]
    L0_dpa = build_liouvillian(H_dpa, L_dpa)
    rho_dpa = stationary_density_matrix(L0_dpa, d_cav)
    dpa_fock_tail_n_ge_24 = float(np.real(np.sum(np.diag(rho_dpa)[24:])))

    def slh_homodyne_mean_dpa(u1, u2, phi_h):
        u_c = u1 + 1j * u2
        Lp = L_dpa[0] + 0.5 * u_c * Id_c
        Hp = H_dpa + 0.25j * (np.conj(u_c) * L_dpa[0] - u_c * L_dpa[0].conj().T)
        rp = stationary_density_matrix(build_liouvillian(Hp, [Lp]), d_cav)
        Yp = np.exp(-1j * phi_h) * Lp + np.exp(+1j * phi_h) * Lp.conj().T
        return float(np.real(np.trace(Yp @ rp)))

    dpa_quadratures = {}
    eu = 1e-7
    for label, phi_h in [("anti_squeezed_phi0", 0.0), ("sub_shot_squeezed_phi_pi2", 0.5 * np.pi)]:
        var_h = exact_scgf_covariance_ness(
            L0_dpa, rho_dpa, np.zeros((d_cav, d_cav)), None, np.zeros((d_cav, d_cav)), None,
            L_dpa, mode="hom", c1=[1.0], c2=[1.0], ph=[phi_h]
        )
        Y_op = np.exp(-1j * phi_h) * L_dpa[0] + np.exp(+1j * phi_h) * L_dpa[0].conj().T
        Q_h, _ = solve_quantum_poisson_ness(L0_dpa, rho_dpa, Y_op)
        Phi_h = np.exp(1j * phi_h) * Id_c + (Q_h @ L_dpa[0] - L_dpa[0] @ Q_h)
        mPhi = complex(np.trace(Phi_h @ rho_dpa))
        dPhi = Phi_h - mPhi * Id_c
        op_var = float(np.real(np.trace(dPhi.conj().T @ dPhi @ rho_dpa)))

        Ru1_fd = (slh_homodyne_mean_dpa(+eu, 0.0, phi_h) - slh_homodyne_mean_dpa(-eu, 0.0, phi_h)) / (2.0 * eu)
        Ru2_fd = (slh_homodyne_mean_dpa(0.0, +eu, phi_h) - slh_homodyne_mean_dpa(0.0, -eu, phi_h)) / (2.0 * eu)
        fd_err = max(abs(np.real(mPhi) - Ru1_fd), abs(np.imag(mPhi) - Ru2_fd))
        dpa_quadratures[label] = {
            "exact_homodyne_noise": var_h,
            "slh_probe_R_u1_sq_plus_R_u2_sq": abs(mPhi) ** 2,
            "slh_probe_fd_sq": Ru1_fd ** 2 + Ru2_fd ** 2,
            "slh_probe_fd_error": fd_err,
            "operator_variance_Var_rho_Phi": op_var,
        }

    # Finite-time T = 1.2 DPA homodyne test from non-Gaussian Fock state rho(0) = |2><2| at phi_1 = pi/2
    # Compare Fock cutoffs d = 12 vs d = 22 to confirm truncation-error convergence toward machine floor.
    T_ft = 1.2
    phi_ft = 0.5 * np.pi
    lam_sq_ft = 0.25
    pts, wts = np.polynomial.legendre.leggauss(48)
    tg, wg = 0.5 * T_ft * (pts + 1.0), 0.5 * T_ft * wts
    fock2_cutoff_residuals = {}
    fock2_ft_total_var_err = 0.0

    for d_ft in [12, 22]:
        a_f = a_op[:d_ft, :d_ft]
        ad_f = a_f.conj().T
        Id_f = np.eye(d_ft, dtype=complex)
        H_f = Delta_cav * (ad_f @ a_f) + 0.5j * lam_sq_ft * (ad_f @ ad_f - a_f @ a_f)
        L_f = [np.sqrt(kappa) * a_f]
        L0_f = build_liouvillian(H_f, L_f)
        rho0_fock2 = np.zeros((d_ft, d_ft), dtype=complex)
        rho0_fock2[2, 2] = 1.0
        Y_f = np.exp(-1j * phi_ft) * L_f[0] + np.exp(+1j * phi_ft) * L_f[0].conj().T
        L0_f_adj = L0_f.conj().T

        sol_rf = solve_ivp(lambda t, v: L0_f @ v, [0.0, T_ft], rho0_fock2.ravel(), rtol=1e-12, atol=1e-14, dense_output=True)
        sol_qf = solve_ivp(lambda t, v: -L0_f_adj @ v - Y_f.ravel(), [T_ft, 0.0], np.zeros(d_ft * d_ft, dtype=complex), rtol=1e-12, atol=1e-14, dense_output=True)

        max_opvar = 0.0
        int_probe_sq = 0.0
        for tv, wv in zip(tg, wg):
            rt = sol_rf.sol(tv).reshape(d_ft, d_ft)
            Qt = sol_qf.sol(tv).reshape(d_ft, d_ft)
            Phi_t = np.exp(1j * phi_ft) * Id_f + (Qt @ L_f[0] - L_f[0] @ Qt)
            mP = complex(np.trace(Phi_t @ rt))
            int_probe_sq += (wv / T_ft) * (abs(mP) ** 2)
            dP = Phi_t - mP * Id_f
            max_opvar = max(max_opvar, abs(float(np.real(np.trace(dP.conj().T @ dP @ rt)))))
        fock2_cutoff_residuals[f"d_{d_ft}"] = max_opvar

        if d_ft == 22:
            Q0_ft = sol_qf.sol(0.0).reshape(d_ft, d_ft)
            var0_fock2 = float(np.real(np.trace((Q0_ft @ Q0_ft) @ rho0_fock2) - (np.trace(Q0_ft @ rho0_fock2) ** 2))) / T_ft

            def dpa_tilted_logZ(lam):
                ep = np.exp(-1j * phi_ft)
                Lt = L0_f + lam * (ep * np.kron(L_f[0], Id_f) + np.conj(ep) * np.kron(Id_f, L_f[0].conj())) + 0.5 * (lam ** 2) * np.kron(Id_f, Id_f)
                sol_t = solve_ivp(lambda t, v: Lt @ v, [0.0, T_ft], rho0_fock2.ravel(), rtol=1e-12, atol=1e-14)
                return float(np.real(np.log(np.trace(sol_t.y[:, -1].reshape(d_ft, d_ft)))))

            dl_f = 1e-4
            tot_var_fock2_tilted = (dpa_tilted_logZ(+dl_f) - 2.0 * dpa_tilted_logZ(0.0) + dpa_tilted_logZ(-dl_f)) / (dl_f * dl_f * T_ft)
            fock2_ft_total_var_err = abs(tot_var_fock2_tilted - (var0_fock2 + int_probe_sq))

    # (B) Thermal linear cavity under photon counting (d = 14, kappa_th = 1.2, Delta_th = 0.4, n_th = 0.3)
    d_th = 14
    a_th = a_op[:d_th, :d_th]
    ad_th = a_th.conj().T
    nth = 0.3
    L_th = [np.sqrt(1.2 * (nth + 1.0)) * a_th, np.sqrt(1.2 * nth) * ad_th]
    L0_th = build_liouvillian(0.4 * (ad_th @ a_th), L_th)
    rho_th = stationary_density_matrix(L0_th, d_th)
    Q_th, _ = solve_quantum_poisson_ness(L0_th, rho_th, L_th[0].conj().T @ L_th[0])
    Phi_th0 = L_th[0] + (Q_th @ L_th[0] - L_th[0] @ Q_th)
    dPhi_th0 = Phi_th0 - complex(np.trace(Phi_th0 @ rho_th)) * np.eye(d_th)
    gaussian_state_counting_opvar = float(np.real(np.trace(dPhi_th0.conj().T @ dPhi_th0 @ rho_th)))

    # (C) Driven two-level atom resonance fluorescence (Mollow regime; {|g>=(1,0), |e>=(0,1)}, sm = |g><e|)
    Omega_rabi = 1.6
    Delta_atom = 0.4
    gamma_sp = 1.0
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    sp = sm.conj().T
    H_at = Delta_atom * (sp @ sm) + 0.5 * Omega_rabi * (sp + sm)
    L_at = [np.sqrt(gamma_sp) * sm]
    L0_at = build_liouvillian(H_at, L_at)
    rho_at = stationary_density_matrix(L0_at, 2)

    var_cnt_at = exact_scgf_covariance_ness(
        L0_at, rho_at, np.zeros((2, 2)), [1.0], np.zeros((2, 2)), [1.0], L_at, mode="jump"
    )
    Q_at, _ = solve_quantum_poisson_ness(L0_at, rho_at, L_at[0].conj().T @ L_at[0])
    Phi_at = L_at[0] + (Q_at @ L_at[0] - L_at[0] @ Q_at)
    mean_Phi_at = complex(np.trace(Phi_at @ rho_at))
    dPhi_at = Phi_at - mean_Phi_at * np.eye(2)
    op_var_at = float(np.real(np.trace(dPhi_at.conj().T @ dPhi_at @ rho_at)))

    def slh_photon_flux(u1, u2):
        u_c = u1 + 1j * u2
        L_p = L_at[0] + 0.5 * u_c * np.eye(2)
        H_p = H_at + 0.25j * (np.conj(u_c) * L_at[0] - u_c * L_at[0].conj().T)
        rp = stationary_density_matrix(build_liouvillian(H_p, [L_p]), 2)
        return float(np.real(np.trace(L_p.conj().T @ L_p @ rp)))

    R_u1_fd = (slh_photon_flux(+eu, 0.0) - slh_photon_flux(-eu, 0.0)) / (2.0 * eu)
    R_u2_fd = (slh_photon_flux(0.0, +eu) - slh_photon_flux(0.0, -eu)) / (2.0 * eu)

    return {
        "active_squeezed_DPA_homodyne": dpa_quadratures,
        "DPA_steady_state_fock_tail_n_ge_24": dpa_fock_tail_n_ge_24,
        "DPA_finite_time_Fock2_Var_Phi_by_cutoff": fock2_cutoff_residuals,
        "DPA_finite_time_Fock2_total_var_eq17_error": fock2_ft_total_var_err,
        "thermal_gaussian_cavity_counting_Var_Phi0_positive": gaussian_state_counting_opvar,
        "mollow_resonance_fluorescence_counting": {
            "exact_counting_var": var_cnt_at,
            "slh_probe_term": abs(mean_Phi_at) ** 2,
            "nonlinear_operator_var": op_var_at,
            "sum_decomposition_error": abs(var_cnt_at - (abs(mean_Phi_at) ** 2 + op_var_at)),
            "slh_probe_fd_error": max(abs(np.real(mean_Phi_at) - R_u1_fd), abs(np.imag(mean_Phi_at) - R_u2_fd)),
        },
    }


def test_suite_q4_kinetic_decomposition_and_3level_maser():
    rng = np.random.default_rng(104)
    violations_qkur = 0
    max_euler_err_100 = 0.0
    max_euler_fd_err_25 = 0.0

    for tr_i in range(100):
        d = int(rng.integers(2, 6))
        K = int(rng.integers(2, 5))
        Ah = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (Ah + Ah.conj().T)
        Ls = [0.6 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(K)]
        x = rng.normal(size=K)
        L0 = build_liouvillian(H, Ls)
        rho = stationary_density_matrix(L0, d)

        js = np.array([float(np.real(np.trace(Lk.conj().T @ Lk @ rho))) for Lk in Ls])
        A_jump = float(np.sum(js))
        mean_J = float(np.sum(x * js))
        var_J = exact_scgf_covariance_ness(L0, rho, np.zeros((d, d)), x, np.zeros((d, d)), x, Ls, mode="jump")

        src = sum(x[k] * (Ls[k].conj().T @ Ls[k]) for k in range(K))
        Q_op, _ = solve_quantum_poisson_ness(L0, rho, src)
        Phis = [x[k] * Ls[k] + (Q_op @ Ls[k] - Ls[k] @ Q_op) for k in range(K)]
        R_eps = np.array([float(np.real(np.trace(Ls[k].conj().T @ Phis[k] @ rho))) for k in range(K)])
        R_H_scale = float(np.real(1j * np.trace(H @ (Q_op @ rho - rho @ Q_op))))
        max_euler_err_100 = max(max_euler_err_100, abs(float(np.sum(R_eps)) + R_H_scale - mean_J))

        if tr_i < 25:
            he = 1e-7
            R_eps_fd = np.zeros(K)
            for k in range(K):
                Lp_k = [Ls[j] * (np.exp(+0.5 * he) if j == k else 1.0) for j in range(K)]
                Lm_k = [Ls[j] * (np.exp(-0.5 * he) if j == k else 1.0) for j in range(K)]
                R_eps_fd[k] = (mean_mixed_ness(H, Lp_k, np.zeros((d, d)), x) - mean_mixed_ness(H, Lm_k, np.zeros((d, d)), x)) / (2.0 * he)
            RH_fd = (mean_mixed_ness(np.exp(+he) * H, Ls, np.zeros((d, d)), x) - mean_mixed_ness(np.exp(-he) * H, Ls, np.zeros((d, d)), x)) / (2.0 * he)
            max_euler_fd_err_25 = max(max_euler_fd_err_25, abs(float(np.sum(R_eps_fd)) + RH_fd - mean_J))
            kin_sum = float(np.sum((R_eps_fd ** 2) / js))
            qkur_bnd = ((mean_J - RH_fd) ** 2) / A_jump
        else:
            kin_sum = float(np.sum((R_eps ** 2) / js))
            qkur_bnd = ((mean_J - R_H_scale) ** 2) / A_jump
        if kin_sum > var_J + 1e-9 or qkur_bnd > kin_sum + 1e-9:
            violations_qkur += 1

    g_rf = 1.0
    Om_rf = g_rf / np.sqrt(2.0)
    sm_rf = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    H_rf = 0.5 * Om_rf * (sm_rf + sm_rf.conj().T)
    L_rf = [np.sqrt(g_rf) * sm_rf]
    L0_rf = build_liouvillian(H_rf, L_rf)
    rho_rf = stationary_density_matrix(L0_rf, 2)
    j_rf = float(np.real(np.trace(L_rf[0].conj().T @ L_rf[0] @ rho_rf)))
    var_rf = exact_scgf_covariance_ness(L0_rf, rho_rf, np.zeros((2, 2)), [1.0], np.zeros((2, 2)), [1.0], L_rf)
    Q_rf, _ = solve_quantum_poisson_ness(L0_rf, rho_rf, L_rf[0].conj().T @ L_rf[0])
    Phi_rf = L_rf[0] + (Q_rf @ L_rf[0] - L_rf[0] @ Q_rf)
    Reps_rf = float(np.real(np.trace(L_rf[0].conj().T @ Phi_rf @ rho_rf)))
    RH_rf = float(np.real(1j * np.trace(H_rf @ (Q_rf @ rho_rf - rho_rf @ Q_rf))))

    e0, e1, e2 = np.eye(3)[:, 0], np.eye(3)[:, 1], np.eye(3)[:, 2]
    Omega_m = 0.55
    gh, nh, gc, nc = 0.4, 2.5, 1.2, 0.05
    H_m = Omega_m * (np.outer(e0, e1) + np.outer(e1, e0))
    Ls_m = [
        np.sqrt(gh * nh) * np.outer(e2, e0),
        np.sqrt(gh * (nh + 1.0)) * np.outer(e0, e2),
        np.sqrt(gc * (nc + 1.0)) * np.outer(e1, e2),
        np.sqrt(gc * nc) * np.outer(e2, e1),
    ]
    x_m = np.array([+1.0, -1.0, 0.0, 0.0])
    L0_m = build_liouvillian(H_m, Ls_m)
    rho_m = stationary_density_matrix(L0_m, 3)
    js_m = np.array([float(np.real(np.trace(Lk.conj().T @ Lk @ rho_m))) for Lk in Ls_m])
    mJ_m = float(np.sum(x_m * js_m))
    Aj_m = float(np.sum(js_m))
    varJ_m = exact_scgf_covariance_ness(L0_m, rho_m, np.zeros((3, 3)), x_m, np.zeros((3, 3)), x_m, Ls_m)

    he = 1e-7
    Reps_m_fd = np.array([
        (mean_mixed_ness(H_m, [Ls_m[j] * (np.exp(+0.5 * he) if j == k else 1.0) for j in range(4)], np.zeros((3, 3)), x_m)
         - mean_mixed_ness(H_m, [Ls_m[j] * (np.exp(-0.5 * he) if j == k else 1.0) for j in range(4)], np.zeros((3, 3)), x_m)) / (2.0 * he)
        for k in range(4)
    ])
    RH_m_fd = (mean_mixed_ness(np.exp(+he) * H_m, Ls_m, np.zeros((3, 3)), x_m) - mean_mixed_ness(np.exp(-he) * H_m, Ls_m, np.zeros((3, 3)), x_m)) / (2.0 * he)
    maser_euler_fd_err = abs(float(np.sum(Reps_m_fd)) + RH_m_fd - mJ_m)
    maser_qkur_valid = bool(((mJ_m - RH_m_fd) ** 2) / Aj_m <= float(np.sum((Reps_m_fd ** 2) / js_m)) + 1e-9 <= varJ_m + 1e-9)

    return {
        "random_100_trials_qkur_violations": violations_qkur,
        "max_euler_analytic_error_100_trials": max_euler_err_100,
        "max_euler_noncircular_fd_error_25_trials": max_euler_fd_err_25,
        "resonance_fluorescence_max_antibunching": {
            "fano_factor_exact_quarter": var_rf / j_rf,
            "classical_KUR_violated": bool(var_rf / (j_rf ** 2) < 1.0 / j_rf),
            "abs_R_eps_ss": abs(Reps_rf),
            "kinetic_fano_term_zero": (Reps_rf ** 2) / (j_rf ** 2),
            "perp_coherent_fano_quarter": (var_rf - (Reps_rf ** 2) / j_rf) / j_rf,
            "RH_scale_equals_mean_J": abs(RH_rf - j_rf),
            "positive_coherence_witness": j_rf - np.sqrt(j_rf * var_rf),
        },
        "three_level_maser": {
            "rel_var_exact": varJ_m / (mJ_m ** 2),
            "classical_KUR_1_over_A": 1.0 / Aj_m,
            "scale_Q_KUR": ((mJ_m - RH_m_fd) ** 2) / ((mJ_m ** 2) * Aj_m),
            "kinetic_sum_term": float(np.sum((Reps_m_fd ** 2) / js_m)) / (mJ_m ** 2),
            "euler_fd_error": maser_euler_fd_err,
            "qkur_hierarchy_valid": maser_qkur_valid,
        },
    }


def spohn_spectral_rates_and_pseudo_ep(rho, Cs, Bs, Ss):
    """
    Basis-independent evaluation of trajectory entropy-production rate Sigma_dot
    and spectral pseudo-entropy rate Sigma_Q^ps_e for each paired edge e.
    """
    d = rho.shape[0]
    p_eig, U_eig = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    p_eig = np.maximum(p_eig, 0.0)
    sigma_q_ps_edges = []
    sigma_spohn_tot = 0.0
    all_reversible = True
    for e_i, Ce in enumerate(Cs):
        Ce_eig = U_eig.conj().T @ Ce @ U_eig
        absC2 = np.abs(Ce_eig) ** 2
        sq_e = 0.0
        eb_p = np.exp(Bs[e_i] + 0.5 * Ss[e_i])
        eb_m = np.exp(Bs[e_i] - 0.5 * Ss[e_i])
        for m in range(d):
            for n in range(d):
                if absC2[m, n] <= 1e-30:
                    continue
                ff = eb_p * absC2[m, n] * p_eig[n]
                fr = eb_m * absC2[m, n] * p_eig[m]
                if ff + fr > 0.0:
                    sq_e += ((ff - fr) ** 2) / (ff + fr)
                    if ff > 0.0 and fr > 0.0:
                        sigma_spohn_tot += (ff - fr) * np.log(ff / fr)
                    elif abs(ff - fr) > 0.0:
                        all_reversible = False
        sigma_q_ps_edges.append(sq_e)
    return sigma_q_ps_edges, (sigma_spohn_tot if all_reversible else np.inf)


def test_suite_q5_coherent_fermionic_dqd_tur_kur_violation():
    """
    4-state coherent fermionic Double Quantum Dot (basis |00>, |10>, |01>, |11>) at V_bias = 6.0, gamma = 1.0.
    Verifies Eq. (26) (including direct FD checks of R_{eps_k}), Eq. (28) (Fermi conductance bound),
    and the stationary edge-resolved friction bound of Eq. (30).
    """
    cL_dag = np.zeros((4, 4), dtype=complex)
    cL_dag[1, 0] = 1.0
    cL_dag[3, 2] = 1.0
    cR_dag = np.zeros((4, 4), dtype=complex)
    cR_dag[2, 0] = 1.0
    cR_dag[3, 1] = -1.0
    cL, cR = cL_dag.conj().T, cR_dag.conj().T
    x = np.array([0.0, 0.0, +1.0, -1.0])

    V_bias = 6.0
    gamma = 1.0

    def solve_at_V(Vb, Om):
        fL_v = 1.0 / (1.0 + np.exp(-0.5 * Vb))
        fR_v = 1.0 / (1.0 + np.exp(+0.5 * Vb))
        H_v = Om * (cL_dag @ cR + cR_dag @ cL)
        Ls_v = [
            np.sqrt(gamma * fL_v) * cL_dag,
            np.sqrt(gamma * (1.0 - fL_v)) * cL,
            np.sqrt(gamma * (1.0 - fR_v)) * cR,
            np.sqrt(gamma * fR_v) * cR_dag,
        ]
        L0_v = build_liouvillian(H_v, Ls_v)
        rho_v = stationary_density_matrix(L0_v, 4)
        js_v = np.array([float(np.real(np.trace(Lk.conj().T @ Lk @ rho_v))) for Lk in Ls_v])
        return L0_v, Ls_v, rho_v, js_v, fL_v, fR_v

    table_rows = []
    he = 1e-7
    for Omega in [0.20, 0.35, 0.50, 0.80, 1.50]:
        L0, Ls, rho, js, fL, fR = solve_at_V(V_bias, Omega)
        H_dqd = Omega * (cL_dag @ cR + cR_dag @ cL)
        mJ = js[2] - js[3]
        A_jump = float(np.sum(js))
        sigma = mJ * V_bias

        var_J = exact_scgf_covariance_ness(L0, rho, np.zeros((4, 4)), x, np.zeros((4, 4)), x, Ls, mode="jump")
        src = Ls[2].conj().T @ Ls[2] - Ls[3].conj().T @ Ls[3]
        Q_op, _ = solve_quantum_poisson_ness(L0, rho, src)
        Phis = [x[k] * Ls[k] + (Q_op @ Ls[k] - Ls[k] @ Q_op) for k in range(4)]
        R_eps = np.array([float(np.real(np.trace(Ls[k].conj().T @ Phis[k] @ rho))) for k in range(4)])
        R_H_scale = float(np.real(1j * np.trace(H_dqd @ (Q_op @ rho - rho @ Q_op))))

        R_eps_fd = np.array([
            (mean_mixed_ness(H_dqd, [Ls[j] * (np.exp(+0.5 * he) if j == k else 1.0) for j in range(4)], np.zeros((4, 4)), x)
             - mean_mixed_ness(H_dqd, [Ls[j] * (np.exp(-0.5 * he) if j == k else 1.0) for j in range(4)], np.zeros((4, 4)), x)) / (2.0 * he)
            for k in range(4)
        ])
        max_kinetic_fd_err = float(np.max(np.abs(R_eps - R_eps_fd)))

        term_S = 0.0
        term_BS = 0.0
        for p_i, m_i in [(0, 1), (2, 3)]:
            jp, jm = js[p_i], js[m_i]
            ae, Ie, mue = jp + jm, jp - jm, (jp * jm) / (jp + jm)
            RSe = 0.5 * (R_eps[p_i] - R_eps[m_i])
            RBe = R_eps[p_i] + R_eps[m_i]
            term_S += 4.0 * (RSe ** 2) / ae
            term_BS += ((RBe - (2.0 * Ie / ae) * RSe) ** 2) / (4.0 * mue)

        term_perp = 0.0
        for k in range(4):
            proj = (R_eps[k] / js[k]) * Ls[k]
            perp = Phis[k] - proj
            term_perp += float(np.real(np.trace(perp.conj().T @ perp @ rho)))

        dV = 1e-6
        _, _, _, js_vp, _, _ = solve_at_V(V_bias + dV, Omega)
        _, _, _, js_vm, _, _ = solve_at_V(V_bias - dV, Omega)
        G_phys_fd = ((js_vp[2] - js_vp[3]) - (js_vm[2] - js_vm[3])) / (2.0 * dV)
        G_phys_an = 0.5 * ((1.0 - fL) * R_eps[0] - fL * R_eps[1] + fR * R_eps[2] - (1.0 - fR) * R_eps[3])
        denom_fermi = ((1.0 - fL) ** 2) * js[0] + (fL ** 2) * js[1] + (fR ** 2) * js[2] + ((1.0 - fR) ** 2) * js[3]
        phys_cond_bound = 4.0 * (G_phys_an ** 2) / denom_fermi

        sq_dqd, _ = spohn_spectral_rates_and_pseudo_ep(
            rho, [cL_dag, cR],
            [np.log(gamma * np.sqrt(fL * (1.0 - fL))), np.log(gamma * np.sqrt(fR * (1.0 - fR)))],
            [0.5 * V_bias, 0.5 * V_bias]
        )
        RB_L, RB_R = R_eps[0] + R_eps[1], R_eps[2] + R_eps[3]
        spohn_friction_bound = (RB_L ** 2) / sq_dqd[0] + (RB_R ** 2) / sq_dqd[1]

        rv = var_J / (mJ ** 2)
        en_b = term_S / (mJ ** 2)
        bs_b = term_BS / (mJ ** 2)
        pp_b = term_perp / (mJ ** 2)
        table_rows.append({
            "Omega": Omega,
            "fano_factor": var_J / mJ,
            "rel_var_exact": rv,
            "classical_TUR_2_over_sigma": 2.0 / sigma,
            "classical_KUR_1_over_A": 1.0 / A_jump,
            "both_TUR_and_KUR_violated": bool(rv < 2.0 / sigma and rv < 1.0 / A_jump),
            "entropic_fixed_B_term": en_b,
            "coherent_BS_mismatch_term": bs_b,
            "orthogonal_perp_norm_term": pp_b,
            "max_kinetic_fd_err": max_kinetic_fd_err,
            "physical_conductance_G_phys": G_phys_an,
            "physical_conductance_fd_err": abs(G_phys_an - G_phys_fd),
            "physical_fermi_conductance_bound": phys_cond_bound / (mJ ** 2),
            "spohn_friction_response_bound": spohn_friction_bound / (mJ ** 2),
            "spohn_friction_bound_valid": bool(spohn_friction_bound <= var_J + 1e-12),
            "scale_Q_KUR_bound": ((mJ - R_H_scale) ** 2) / (A_jump * (mJ ** 2)),
            "identity_error": abs(var_J - (term_S + term_BS + term_perp)),
            "normalized_identity_error": abs(rv - (en_b + bs_b + pp_b)),
        })
    return table_rows


def test_suite_q6_quantum_friction_response_tur():
    """
    Verify Theorem 5 [Eqs. (29)-(30)] with separated ensembles, mechanism isolation, and physical benchmarks:
      (A1) 100 random paired-LDB dynamical NESS systems (d = 4, |E_+| = 3, dense C_e = 0.6 Z): solve true
           rho_ss and backward-Poisson Q^ss, testing the stationary spectral identity, edgewise and summed
           Theorem 5 bounds, and multi-transition/coherent macro-flux sigma_e^{ps} failures.
      (A2) 200 random full-rank states + 20 rank-2 boundary states with arbitrary Hermitian Q: algebraic
           pointwise tests of the nonstationary spectral identity and Cauchy-Schwarz inequality.
      (B)  3-state ring mechanism isolation (seed = 107, 200 trials each): compares classical rank-2 bundled
           jumps vs. classical rank-1 elementary jumps (0/200 failures, Sigma_{Q,e}^{ps} == sigma_e^{ps}) vs.
           coherent rank-1 elementary jumps (purely quantum-coherence-driven failures).
      (C)  Steady-state physical models breaking macro-flux sigma_e^{ps} even for rank-1 jumps: local-ME
           asymmetric coherent DQD (lead-bundled and Fock-transition-split rank-1) and global-LDB 3-level
           degenerate V-system two-bath heat transport (all rank-1 eigen-operators).
      (D)  Finite-time global-master-equation 3-level degenerate V-system over [0, T = 1.2] from rho(0) = I_3/3,
           verifying genuine bath-induced coherence, direct forward-ODE barrier FD, and all five steps of Eq. (30).
    """
    rng = np.random.default_rng(106)
    d = 4
    M_edges = 3

    # (A1) 100 random paired-LDB dynamical NESS systems
    max_ness_spectral_id_err = 0.0
    ness_violations_thm5 = 0
    ness_edgewise_violations_thm5 = 0
    ness_naive_macro_failures = 0

    for _ in range(100):
        Ah = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (Ah + Ah.conj().T)
        Cs = [0.6 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(M_edges)]
        Bs = rng.uniform(-1.0, 1.0, size=M_edges)
        Ss = rng.uniform(-3.0, 3.0, size=M_edges)
        xs = rng.normal(size=M_edges)

        Ls_n = []
        for e_i in range(M_edges):
            Ls_n.append(np.exp(0.5 * (Bs[e_i] + 0.5 * Ss[e_i])) * Cs[e_i])
            Ls_n.append(np.exp(0.5 * (Bs[e_i] - 0.5 * Ss[e_i])) * Cs[e_i].conj().T)
        L0_n = build_liouvillian(H, Ls_n)
        rho_n = stationary_density_matrix(L0_n, d)
        src_n = sum(
            xs[e_i] * (Ls_n[2 * e_i].conj().T @ Ls_n[2 * e_i] - Ls_n[2 * e_i + 1].conj().T @ Ls_n[2 * e_i + 1])
            for e_i in range(M_edges)
        )
        Q_n, _ = solve_quantum_poisson_ness(L0_n, rho_n, src_n)

        sq_edges, sig_sp_ness = spohn_spectral_rates_and_pseudo_ep(rho_n, Cs, Bs, Ss)
        bath_ep_ness = 0.0
        gns_tot, bnd_spohn_ps, bnd_macro_ps = 0.0, 0.0, 0.0
        for e_i in range(M_edges):
            Lp, Lm = Ls_n[2 * e_i], Ls_n[2 * e_i + 1]
            jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_n)))
            jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_n)))
            bath_ep_ness += (jp - jm) * Ss[e_i]
            Pp = xs[e_i] * Lp + (Q_n @ Lp - Lp @ Q_n)
            Pm = -xs[e_i] * Lm + (Q_n @ Lm - Lm @ Q_n)
            gns_e = float(np.real(np.trace(Pp.conj().T @ Pp @ rho_n) + np.trace(Pm.conj().T @ Pm @ rho_n)))
            gns_tot += gns_e
            RBe = float(np.real(np.trace(Lp.conj().T @ Pp @ rho_n) + np.trace(Lm.conj().T @ Pm @ rho_n)))
            if sq_edges[e_i] > 0.0:
                bnd_e = (RBe ** 2) / sq_edges[e_i]
                bnd_spohn_ps += bnd_e
                if bnd_e > gns_e + 1e-11:
                    ness_edgewise_violations_thm5 += 1
            elif abs(RBe) > 1e-11:
                ness_edgewise_violations_thm5 += 1
            mps = ((jp - jm) ** 2) / (jp + jm) if (jp + jm) > 0 else 0.0
            if mps > 1e-12:
                bnd_macro_ps += (RBe ** 2) / mps

        max_ness_spectral_id_err = max(max_ness_spectral_id_err, abs(bath_ep_ness - sig_sp_ness))
        if bnd_spohn_ps > gns_tot + 1e-11:
            ness_violations_thm5 += 1
        if bnd_macro_ps > gns_tot + 1e-9:
            ness_naive_macro_failures += 1

    # (A2) 200 full-rank nonstationary states + 20 rank-2 boundary states (pointwise algebraic test)
    max_nonstat_spectral_id_err = 0.0
    pointwise_fullrank_violations = 0
    pointwise_rankdef_violations = 0
    pointwise_edgewise_660_violations = 0
    pointwise_naive_macro_failures = 0

    for tr in range(220):
        Ah = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        H = 0.5 * (Ah + Ah.conj().T)
        Cs = [0.6 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(M_edges)]
        Bs = rng.uniform(-1.0, 1.0, size=M_edges)
        Ss = rng.uniform(-3.0, 3.0, size=M_edges)
        xs = rng.normal(size=M_edges)
        Aq = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        Q_op = 0.5 * (Aq + Aq.conj().T)

        if tr < 200:
            Mr = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = Mr @ Mr.conj().T + 0.1 * np.eye(d)
            rho /= np.trace(rho)

            drho = -1j * (H @ rho - rho @ H)
            jp_l, jm_l = np.zeros(M_edges), np.zeros(M_edges)
            for e_i in range(M_edges):
                Lp = np.exp(0.5 * (Bs[e_i] + 0.5 * Ss[e_i])) * Cs[e_i]
                Lm = np.exp(0.5 * (Bs[e_i] - 0.5 * Ss[e_i])) * Cs[e_i].conj().T
                drho += Lp @ rho @ Lp.conj().T - 0.5 * (Lp.conj().T @ Lp @ rho + rho @ Lp.conj().T @ Lp)
                drho += Lm @ rho @ Lm.conj().T - 0.5 * (Lm.conj().T @ Lm @ rho + rho @ Lm.conj().T @ Lm)
                jp_l[e_i] = float(np.real(np.trace(Lp.conj().T @ Lp @ rho)))
                jm_l[e_i] = float(np.real(np.trace(Lm.conj().T @ Lm @ rho)))
            pe, Ue = np.linalg.eigh(rho)
            ln_r = Ue @ np.diag(np.log(pe)) @ Ue.conj().T
            sig_true = -float(np.real(np.trace(drho @ ln_r))) + float(np.sum((jp_l - jm_l) * Ss))
            sq_edges, sig_sp = spohn_spectral_rates_and_pseudo_ep(rho, Cs, Bs, Ss)
            max_nonstat_spectral_id_err = max(max_nonstat_spectral_id_err, abs(sig_true - sig_sp))
        else:
            V2 = rng.normal(size=(d, 2)) + 1j * rng.normal(size=(d, 2))
            rho = V2 @ V2.conj().T
            rho /= np.trace(rho)
            sq_edges, _ = spohn_spectral_rates_and_pseudo_ep(rho, Cs, Bs, Ss)

        gns_tot, bnd_spohn_ps, bnd_macro_ps = 0.0, 0.0, 0.0
        for e_i in range(M_edges):
            Lp = np.exp(0.5 * (Bs[e_i] + 0.5 * Ss[e_i])) * Cs[e_i]
            Lm = np.exp(0.5 * (Bs[e_i] - 0.5 * Ss[e_i])) * Cs[e_i].conj().T
            Pp = xs[e_i] * Lp + (Q_op @ Lp - Lp @ Q_op)
            Pm = -xs[e_i] * Lm + (Q_op @ Lm - Lm @ Q_op)
            gns_e = float(np.real(np.trace(Pp.conj().T @ Pp @ rho) + np.trace(Pm.conj().T @ Pm @ rho)))
            gns_tot += gns_e
            RBe = float(np.real(np.trace(Lp.conj().T @ Pp @ rho) + np.trace(Lm.conj().T @ Pm @ rho)))
            if sq_edges[e_i] > 0.0:
                bnd_e = (RBe ** 2) / sq_edges[e_i]
                bnd_spohn_ps += bnd_e
                if bnd_e > gns_e + 1e-11:
                    pointwise_edgewise_660_violations += 1
            elif abs(RBe) > 1e-11:
                pointwise_edgewise_660_violations += 1
            jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho)))
            jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho)))
            mps = ((jp - jm) ** 2) / (jp + jm) if (jp + jm) > 0 else 0.0
            if mps > 1e-12:
                bnd_macro_ps += (RBe ** 2) / mps

        if tr < 200:
            if bnd_spohn_ps > gns_tot + 1e-11:
                pointwise_fullrank_violations += 1
            if bnd_macro_ps > gns_tot + 1e-9:
                pointwise_naive_macro_failures += 1
        else:
            if bnd_spohn_ps > gns_tot + 1e-11:
                pointwise_rankdef_violations += 1

    # (B) Three-state ring mechanism isolation (seed = 107, 200 trials each):
    #     Separates multi-transition channel bundling (rank(C_e) > 1) from genuine quantum coherence (rank(C_e) = 1).
    rng_ring = np.random.default_rng(107)
    H_cl3 = np.diag([0.0, 1.0, 2.3]).astype(complex)
    C_b1 = np.zeros((3, 3), dtype=complex)
    C_b1[1, 0] = 1.0
    C_b1[2, 1] = 0.7  # rank-2 channel bundling 0->1 and 1->2
    C_b2 = np.zeros((3, 3), dtype=complex)
    C_b2[0, 2] = 1.0
    cl_bundled_macro_fails = 0
    cl_bundled_max_offdiag = 0.0
    for _ in range(200):
        Bs_b = rng_ring.uniform(-1.0, 1.0, size=2)
        Ss_b = rng_ring.uniform(-3.0, 3.0, size=2)
        xe_b = rng_ring.normal(size=2)
        Cs_b = [C_b1, C_b2]
        Ls_b, xs_b = [], []
        for ei in range(2):
            Ls_b.append(np.exp(0.5 * (Bs_b[ei] + 0.5 * Ss_b[ei])) * Cs_b[ei])
            Ls_b.append(np.exp(0.5 * (Bs_b[ei] - 0.5 * Ss_b[ei])) * Cs_b[ei].conj().T)
            xs_b.extend([xe_b[ei], -xe_b[ei]])
        xs_b = np.array(xs_b)
        L0_b = build_liouvillian(H_cl3, Ls_b)
        rho_b = stationary_density_matrix(L0_b, 3)
        var_b = exact_scgf_covariance_ness(L0_b, rho_b, np.zeros((3, 3)), xs_b, np.zeros((3, 3)), xs_b, Ls_b)
        src_b = sum(xs_b[k] * (Ls_b[k].conj().T @ Ls_b[k]) for k in range(4))
        Q_b, _ = solve_quantum_poisson_ness(L0_b, rho_b, src_b)
        cl_bundled_max_offdiag = max(
            cl_bundled_max_offdiag,
            float(np.max(np.abs(rho_b - np.diag(np.diag(rho_b))))),
            float(np.max(np.abs(Q_b - np.diag(np.diag(Q_b))))),
        )
        Phis_b = [xs_b[k] * Ls_b[k] + (Q_b @ Ls_b[k] - Ls_b[k] @ Q_b) for k in range(4)]
        mb_b = 0.0
        for ei in range(2):
            Lp, Lm = Ls_b[2 * ei], Ls_b[2 * ei + 1]
            jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_b)))
            jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_b)))
            RB = float(np.real(np.trace(Lp.conj().T @ Phis_b[2 * ei] @ rho_b + Lm.conj().T @ Phis_b[2 * ei + 1] @ rho_b)))
            s_ps = (jp - jm) ** 2 / (jp + jm)
            if s_ps > 1e-12:
                mb_b += (RB ** 2) / s_ps
        if mb_b > var_b + 1e-9:
            cl_bundled_macro_fails += 1

    E01 = np.zeros((3, 3), dtype=complex)
    E01[1, 0] = 1.0
    E12 = np.zeros((3, 3), dtype=complex)
    E12[2, 1] = 1.0
    E20 = np.zeros((3, 3), dtype=complex)
    E20[0, 2] = 1.0
    Cs_elem = [E01, E12, E20]
    ring_elem_stats = {}
    for ring_mode in ("classical_diagonal_H", "coherent_offdiagonal_H"):
        rng_m = np.random.default_rng(107)
        m_fails, thm5_v, max_ps_diff = 0, 0, 0.0
        for _ in range(200):
            if ring_mode == "classical_diagonal_H":
                Hm = np.diag(rng_m.normal(size=3)).astype(complex)
            else:
                Zm = rng_m.normal(size=(3, 3)) + 1j * rng_m.normal(size=(3, 3))
                Hm = 0.5 * (Zm + Zm.conj().T)
            Bs_m = rng_m.uniform(-1.0, 1.0, size=3)
            Ss_m = rng_m.uniform(-3.0, 3.0, size=3)
            xe_m = rng_m.normal(size=3)
            Ls_m, xs_m = [], []
            for ei in range(3):
                Ls_m.append(np.exp(0.5 * (Bs_m[ei] + 0.5 * Ss_m[ei])) * Cs_elem[ei])
                Ls_m.append(np.exp(0.5 * (Bs_m[ei] - 0.5 * Ss_m[ei])) * Cs_elem[ei].conj().T)
                xs_m.extend([xe_m[ei], -xe_m[ei]])
            xs_m = np.array(xs_m)
            L0_m = build_liouvillian(Hm, Ls_m)
            rho_m = stationary_density_matrix(L0_m, 3)
            var_m = exact_scgf_covariance_ness(L0_m, rho_m, np.zeros((3, 3)), xs_m, np.zeros((3, 3)), xs_m, Ls_m)
            src_m = sum(xs_m[k] * (Ls_m[k].conj().T @ Ls_m[k]) for k in range(6))
            Q_m, _ = solve_quantum_poisson_ness(L0_m, rho_m, src_m)
            Phis_m = [xs_m[k] * Ls_m[k] + (Q_m @ Ls_m[k] - Ls_m[k] @ Q_m) for k in range(6)]
            sq_m, _ = spohn_spectral_rates_and_pseudo_ep(rho_m, Cs_elem, Bs_m, Ss_m)
            mb_m, sb_m = 0.0, 0.0
            for ei in range(3):
                Lp, Lm = Ls_m[2 * ei], Ls_m[2 * ei + 1]
                jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_m)))
                jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_m)))
                RB = float(np.real(np.trace(Lp.conj().T @ Phis_m[2 * ei] @ rho_m + Lm.conj().T @ Phis_m[2 * ei + 1] @ rho_m)))
                s_ps = (jp - jm) ** 2 / (jp + jm)
                max_ps_diff = max(max_ps_diff, abs(sq_m[ei] - s_ps))
                if s_ps > 1e-12:
                    mb_m += (RB ** 2) / s_ps
                if sq_m[ei] > 0.0:
                    sb_m += (RB ** 2) / sq_m[ei]
            if mb_m > var_m + 1e-9:
                m_fails += 1
            if sb_m > var_m + 1e-11:
                thm5_v += 1
        ring_elem_stats[ring_mode] = {
            "macro_flux_failures_out_of_200": m_fails,
            "thm5_violations_out_of_200": thm5_v,
            "max_abs_SigmaQps_minus_sigmaps": max_ps_diff,
        }

    # (C) Steady-state physical models breaking macro-flux pseudo-entropy even for rank-1 elementary jumps:
    #     (i) Weak-coupling local-master-equation asymmetric 4-state coherent fermionic DQD
    #         (V_bias=2.0, gamma_L=1.4, gamma_R=0.6, Omega=0.30) — both lead-bundled (rank 2) and
    #         Fock-transition-split into four rank-1 elementary jumps (identical dynamics by superselection)
    cL_dag = np.zeros((4, 4), dtype=complex)
    cL_dag[1, 0] = 1.0
    cL_dag[3, 2] = 1.0
    cR_dag = np.zeros((4, 4), dtype=complex)
    cR_dag[2, 0] = 1.0
    cR_dag[3, 1] = -1.0
    cL_op, cR_op = cL_dag.conj().T, cR_dag.conj().T
    Vb_a, gL_a, gR_a, Om_a = 2.0, 1.4, 0.6, 0.30
    fL_a = 1.0 / (1.0 + np.exp(-0.5 * Vb_a))
    fR_a = 1.0 / (1.0 + np.exp(+0.5 * Vb_a))
    H_dqd_a = Om_a * (cL_dag @ cR_op + cR_dag @ cL_op)
    Cs_dqd_a = [cL_dag, cR_op]
    Bs_dqd_a = [float(np.log(gL_a * np.sqrt(fL_a * (1.0 - fL_a)))), float(np.log(gR_a * np.sqrt(fR_a * (1.0 - fR_a))))]
    Ss_dqd_a = [0.5 * Vb_a, 0.5 * Vb_a]
    Ls_dqd_a = [
        np.sqrt(gL_a * fL_a) * cL_dag,
        np.sqrt(gL_a * (1.0 - fL_a)) * cL_op,
        np.sqrt(gR_a * (1.0 - fR_a)) * cR_op,
        np.sqrt(gR_a * fR_a) * cR_dag,
    ]
    x_dqd_a = np.array([0.0, 0.0, 1.0, -1.0])
    L0_dqd_a = build_liouvillian(H_dqd_a, Ls_dqd_a)
    rho_dqd_a = stationary_density_matrix(L0_dqd_a, 4)
    var_dqd_a = exact_scgf_covariance_ness(L0_dqd_a, rho_dqd_a, np.zeros((4, 4)), x_dqd_a, np.zeros((4, 4)), x_dqd_a, Ls_dqd_a)
    src_dqd_a = Ls_dqd_a[2].conj().T @ Ls_dqd_a[2] - Ls_dqd_a[3].conj().T @ Ls_dqd_a[3]
    Q_dqd_a, _ = solve_quantum_poisson_ness(L0_dqd_a, rho_dqd_a, src_dqd_a)
    Phis_dqd_a = [x_dqd_a[k] * Ls_dqd_a[k] + (Q_dqd_a @ Ls_dqd_a[k] - Ls_dqd_a[k] @ Q_dqd_a) for k in range(4)]
    sq_dqd_a, _ = spohn_spectral_rates_and_pseudo_ep(rho_dqd_a, Cs_dqd_a, Bs_dqd_a, Ss_dqd_a)
    dqd_macro_bnd, dqd_spohn_bnd = 0.0, 0.0
    for ei in range(2):
        Lp, Lm = Ls_dqd_a[2 * ei], Ls_dqd_a[2 * ei + 1]
        jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_dqd_a)))
        jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_dqd_a)))
        RBe = float(np.real(np.trace(Lp.conj().T @ Phis_dqd_a[2 * ei] @ rho_dqd_a + Lm.conj().T @ Phis_dqd_a[2 * ei + 1] @ rho_dqd_a)))
        dqd_macro_bnd += (RBe ** 2) / ((jp - jm) ** 2 / (jp + jm))
        dqd_spohn_bnd += (RBe ** 2) / sq_dqd_a[ei]

    # Fock-transition-split rank-1 channels for the same asymmetric DQD
    C_f1 = np.zeros((4, 4), dtype=complex); C_f1[1, 0] = 1.0
    C_f2 = np.zeros((4, 4), dtype=complex); C_f2[3, 2] = 1.0
    C_f3 = np.zeros((4, 4), dtype=complex); C_f3[0, 2] = 1.0
    C_f4 = np.zeros((4, 4), dtype=complex); C_f4[1, 3] = -1.0
    Cs_fsp = [C_f1, C_f2, C_f3, C_f4]
    Bs_fsp = [Bs_dqd_a[0], Bs_dqd_a[0], Bs_dqd_a[1], Bs_dqd_a[1]]
    Ss_fsp = [0.5 * Vb_a] * 4
    xe_fsp = [0.0, 0.0, 1.0, 1.0]
    Ls_fsp, xs_fsp = [], []
    for ei in range(4):
        Ls_fsp.append(np.exp(0.5 * (Bs_fsp[ei] + 0.5 * Ss_fsp[ei])) * Cs_fsp[ei])
        Ls_fsp.append(np.exp(0.5 * (Bs_fsp[ei] - 0.5 * Ss_fsp[ei])) * Cs_fsp[ei].conj().T)
        xs_fsp.extend([xe_fsp[ei], -xe_fsp[ei]])
    xs_fsp = np.array(xs_fsp)
    L0_fsp = build_liouvillian(H_dqd_a, Ls_fsp)
    rho_fsp = stationary_density_matrix(L0_fsp, 4)
    var_fsp = exact_scgf_covariance_ness(L0_fsp, rho_fsp, np.zeros((4, 4)), xs_fsp, np.zeros((4, 4)), xs_fsp, Ls_fsp)
    src_fsp = sum(xs_fsp[k] * (Ls_fsp[k].conj().T @ Ls_fsp[k]) for k in range(8))
    Q_fsp, _ = solve_quantum_poisson_ness(L0_fsp, rho_fsp, src_fsp)
    Phis_fsp = [xs_fsp[k] * Ls_fsp[k] + (Q_fsp @ Ls_fsp[k] - Ls_fsp[k] @ Q_fsp) for k in range(8)]
    sq_fsp, _ = spohn_spectral_rates_and_pseudo_ep(rho_fsp, Cs_fsp, Bs_fsp, Ss_fsp)
    dqd_fsp_macro_bnd, dqd_fsp_spohn_bnd = 0.0, 0.0
    for ei in range(4):
        Lp, Lm = Ls_fsp[2 * ei], Ls_fsp[2 * ei + 1]
        jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_fsp)))
        jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_fsp)))
        RBe = float(np.real(np.trace(Lp.conj().T @ Phis_fsp[2 * ei] @ rho_fsp + Lm.conj().T @ Phis_fsp[2 * ei + 1] @ rho_fsp)))
        dqd_fsp_macro_bnd += (RBe ** 2) / ((jp - jm) ** 2 / (jp + jm))
        dqd_fsp_spohn_bnd += (RBe ** 2) / sq_fsp[ei]

    #     (ii) Stationary thermodynamically consistent global-LDB 3-level degenerate V-system heat-transport model (all rank-1 jumps)
    d3 = 3
    Tf = 1.2
    E1 = 2.0
    e0, e1a, e1b = np.eye(3)[:, 0], np.eye(3)[:, 1], np.eye(3)[:, 2]
    H_glob = E1 * (np.outer(e1a, e1a) + np.outer(e1b, e1b))
    th_dip, ps_dip = 0.35, 1.15
    C_hot = np.outer(np.cos(th_dip) * e1a + np.sin(th_dip) * e1b, e0)
    C_cold = np.outer(e0, np.cos(ps_dip) * e1a + np.sin(ps_dip) * e1b)
    C_hot2 = np.outer(-np.sin(th_dip) * e1a + np.cos(th_dip) * e1b, e0)
    comm_err = max(
        float(np.max(np.abs((H_glob @ C_hot - C_hot @ H_glob) - E1 * C_hot))),
        float(np.max(np.abs((H_glob @ C_cold - C_cold @ H_glob) + E1 * C_cold))),
        float(np.max(np.abs((H_glob @ C_hot2 - C_hot2 @ H_glob) - E1 * C_hot2))),
    )

    Cs_vss = [C_hot, C_cold, C_hot2]
    Bs_vss = [0.3, 0.5, -0.2]
    Ss_vss = [-0.20 * E1, +2.0 * E1, -0.20 * E1]
    Ls_vss = []
    for ei in range(3):
        Ls_vss.append(np.exp(0.5 * (Bs_vss[ei] + 0.5 * Ss_vss[ei])) * Cs_vss[ei])
        Ls_vss.append(np.exp(0.5 * (Bs_vss[ei] - 0.5 * Ss_vss[ei])) * Cs_vss[ei].conj().T)
    x_vss = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    L0_vss = build_liouvillian(H_glob, Ls_vss)
    rho_vss = stationary_density_matrix(L0_vss, d3)
    var_vss = exact_scgf_covariance_ness(L0_vss, rho_vss, np.zeros((d3, d3)), x_vss, np.zeros((d3, d3)), x_vss, Ls_vss)
    src_vss = sum(x_vss[k] * (Ls_vss[k].conj().T @ Ls_vss[k]) for k in range(6))
    Q_vss, _ = solve_quantum_poisson_ness(L0_vss, rho_vss, src_vss)
    Phis_vss = [x_vss[k] * Ls_vss[k] + (Q_vss @ Ls_vss[k] - Ls_vss[k] @ Q_vss) for k in range(6)]
    sq_vss, _ = spohn_spectral_rates_and_pseudo_ep(rho_vss, Cs_vss, Bs_vss, Ss_vss)
    vss_macro_bnd, vss_spohn_bnd = 0.0, 0.0
    for ei in range(3):
        Lp, Lm = Ls_vss[2 * ei], Ls_vss[2 * ei + 1]
        jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rho_vss)))
        jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rho_vss)))
        RBe = float(np.real(np.trace(Lp.conj().T @ Phis_vss[2 * ei] @ rho_vss + Lm.conj().T @ Phis_vss[2 * ei + 1] @ rho_vss)))
        mps = (jp - jm) ** 2 / (jp + jm)
        if mps > 1e-12:
            vss_macro_bnd += (RBe ** 2) / mps
        if sq_vss[ei] > 0.0:
            vss_spohn_bnd += (RBe ** 2) / sq_vss[ei]

    # (D) Global-master-equation 3-level degenerate V-system over [0, T = 1.2]
    #     from the incoherent diagonal maximally mixed state rho(0) = I_3 / 3:
    rho0 = np.eye(d3, dtype=complex) / float(d3)
    init_coh_1a1b = abs(complex(rho0[1, 2]))
    xf = [1.0, -1.0, 0.4, -0.4]
    Id3 = np.eye(d3, dtype=complex)

    def ft_mod(t, eps_B=0.0):
        beta_h_t = 0.35 * (1.0 - 0.25 * np.sin(1.5 * t))
        beta_c = 1.25
        Bt = [0.25 + 0.15 * np.cos(t) + eps_B, 0.40 - 0.10 * np.sin(t) + eps_B]
        St = [-beta_h_t * E1, +beta_c * E1]
        Ct = [C_hot, C_cold]
        Lst = [
            np.exp(0.5 * (Bt[0] + 0.5 * St[0])) * C_hot,
            np.exp(0.5 * (Bt[0] - 0.5 * St[0])) * C_hot.conj().T,
            np.exp(0.5 * (Bt[1] + 0.5 * St[1])) * C_cold,
            np.exp(0.5 * (Bt[1] - 0.5 * St[1])) * C_cold.conj().T,
        ]
        return H_glob, Lst, Bt, St, Ct

    def liouv_f(t, lam=0.0, eps_B=0.0):
        Ht, Lst, _, _, _ = ft_mod(t, eps_B)
        Lm = -1j * (np.kron(Ht, Id3) - np.kron(Id3, Ht.T))
        for k, Lk in enumerate(Lst):
            Ld = Lk.conj().T @ Lk
            Lm += np.exp(lam * xf[k]) * np.kron(Lk, Lk.conj()) - 0.5 * (np.kron(Ld, Id3) + np.kron(Id3, Ld.T))
        return Lm

    def logZ_f(lam):
        sol = solve_ivp(lambda t, v: liouv_f(t, lam, 0.0) @ v, [0.0, Tf], rho0.ravel(), rtol=1e-12, atol=1e-14)
        return float(np.real(np.log(np.trace(sol.y[:, -1].reshape(d3, d3)))))

    def mean_current_direct_ode(eps_B):
        """Integrate forward master equation + accumulated mean current directly (avoids double lambda/B FD noise)."""
        def rhs_aug(t, y):
            rt_v = y[:d3 * d3]
            rt_m = rt_v.reshape(d3, d3)
            _, Lst, _, _, _ = ft_mod(t, eps_B)
            gt = sum(xf[k] * (Lst[k].conj().T @ Lst[k]) for k in range(4))
            j_inst = np.real(np.trace(gt @ rt_m))
            return np.concatenate([liouv_f(t, 0.0, eps_B) @ rt_v, [j_inst]])

        y0 = np.concatenate([rho0.ravel(), [0.0 + 0.0j]])
        sol_m = solve_ivp(rhs_aug, [0.0, Tf], y0, rtol=1e-13, atol=1e-15)
        return float(np.real(sol_m.y[-1, -1])) / Tf

    dl = 1e-4
    var_tot_f = (logZ_f(+dl) - 2.0 * logZ_f(0.0) + logZ_f(-dl)) / (dl * dl * Tf)
    db = 1e-6
    dB_fd = (mean_current_direct_ode(+db) - mean_current_direct_ode(-db)) / (2.0 * db)

    sol_rf = solve_ivp(lambda t, v: liouv_f(t) @ v, [0.0, Tf], rho0.ravel(), rtol=1e-13, atol=1e-15, dense_output=True)
    rhoTf = sol_rf.y[:, -1].reshape(d3, d3)

    def back_q_rhs(t, qv):
        _, Lst, _, _, _ = ft_mod(t)
        L0_a = liouv_f(t).conj().T
        gt = sum(xf[k] * (Lst[k].conj().T @ Lst[k]) for k in range(4))
        return -L0_a @ qv - gt.ravel()

    sol_qf = solve_ivp(back_q_rhs, [Tf, 0.0], np.zeros(d3 * d3, dtype=complex), rtol=1e-13, atol=1e-15, dense_output=True)
    Q0_f = sol_qf.sol(0.0).reshape(d3, d3)
    var0_f = float(np.real(np.trace((Q0_f @ Q0_f) @ rho0) - (np.trace(Q0_f @ rho0) ** 2))) / Tf
    dyn_var_f = var_tot_f - var0_f

    def svn(r):
        ev = np.linalg.eigvalsh(0.5 * (r + r.conj().T))
        return -float(np.sum(ev * np.log(ev)))

    pts, wts = np.polynomial.legendre.leggauss(64)
    tg, wg = 0.5 * Tf * (pts + 1.0), 0.5 * Tf * wts
    bath_int, sp_int, sp_ps_int, edge_time_bnd_int, dB_an = 0.0, 0.0, 0.0, 0.0, 0.0
    max_coh_1a1b = 0.0
    for tv, wv in zip(tg, wg):
        rt = sol_rf.sol(tv).reshape(d3, d3)
        max_coh_1a1b = max(max_coh_1a1b, abs(complex(rt[1, 2])))
        Qt = sol_qf.sol(tv).reshape(d3, d3)
        _, Lst, Bt, St, Ct = ft_mod(tv)
        sq_e, sp_dot = spohn_spectral_rates_and_pseudo_ep(rt, Ct, Bt, St)
        sp_int += wv * sp_dot
        sp_ps_int += wv * sum(sq_e)
        for ei in range(2):
            Lp, Lm = Lst[2 * ei], Lst[2 * ei + 1]
            jp = float(np.real(np.trace(Lp.conj().T @ Lp @ rt)))
            jm = float(np.real(np.trace(Lm.conj().T @ Lm @ rt)))
            bath_int += wv * (jp - jm) * St[ei]
            Pp = xf[2 * ei] * Lp + (Qt @ Lp - Lp @ Qt)
            Pm = xf[2 * ei + 1] * Lm + (Qt @ Lm - Lm @ Qt)
            RBe_t = float(np.real(np.trace(Lp.conj().T @ Pp @ rt) + np.trace(Lm.conj().T @ Pm @ rt)))
            dB_an += (wv / Tf) * RBe_t
            if sq_e[ei] > 0.0:
                edge_time_bnd_int += (wv / Tf) * ((RBe_t ** 2) / sq_e[ei])

    Sigma_bar = ((svn(rhoTf) - svn(rho0)) + bath_int) / Tf
    Sigma_Q_ps_bar = sp_ps_int / Tf
    bnd_ps_ft = (dB_fd ** 2) / Sigma_Q_ps_bar
    bnd_ep_ft = 2.0 * (dB_fd ** 2) / Sigma_bar
    chain_ok = bool(
        bnd_ep_ft <= bnd_ps_ft + 1e-11
        and bnd_ps_ft <= edge_time_bnd_int + 1e-11
        and edge_time_bnd_int <= dyn_var_f + 1e-8
        and dyn_var_f <= var_tot_f + 1e-11
    )

    return {
        "dynamical_ness_100_systems": {
            "max_spectral_identity_error": max_ness_spectral_id_err,
            "thm5_violations": ness_violations_thm5,
            "edgewise_300_thm5_violations": ness_edgewise_violations_thm5,
            "naive_classical_macro_pseudo_ep_failures": ness_naive_macro_failures,
        },
        "pointwise_nonstationary_and_rank_deficient": {
            "max_nonstationary_spectral_identity_error_200_trials": max_nonstat_spectral_id_err,
            "full_rank_200_thm5_violations": pointwise_fullrank_violations,
            "rank2_boundary_20_thm5_violations": pointwise_rankdef_violations,
            "edgewise_660_thm5_violations": pointwise_edgewise_660_violations,
            "full_rank_200_naive_macro_failures": pointwise_naive_macro_failures,
        },
        "mechanism_isolation_3state_ring": {
            "classical_bundled_rank2": {
                "macro_flux_failures_out_of_200": cl_bundled_macro_fails,
                "max_offdiag_rho_or_Q": cl_bundled_max_offdiag,
            },
            "classical_elementary_rank1_diagonal_H": ring_elem_stats["classical_diagonal_H"],
            "coherent_elementary_rank1_offdiagonal_H": ring_elem_stats["coherent_offdiagonal_H"],
        },
        "physical_steady_state_breakdowns": {
            "local_me_asymmetric_coherent_dqd_bundled": {
                "exact_current_variance": var_dqd_a,
                "classical_macro_pseudo_ep_expression": dqd_macro_bnd,
                "thm5_spectral_pseudo_ep_bound": dqd_spohn_bnd,
                "classical_macro_violated": bool(dqd_macro_bnd > var_dqd_a + 1e-9),
                "thm5_valid": bool(dqd_spohn_bnd <= var_dqd_a + 1e-12),
            },
            "local_me_asymmetric_coherent_dqd_fock_split_rank1": {
                "exact_current_variance": var_fsp,
                "classical_macro_pseudo_ep_expression": dqd_fsp_macro_bnd,
                "thm5_spectral_pseudo_ep_bound": dqd_fsp_spohn_bnd,
                "classical_macro_violated": bool(dqd_fsp_macro_bnd > var_fsp + 1e-9),
                "thm5_valid": bool(dqd_fsp_spohn_bnd <= var_fsp + 1e-12),
            },
            "global_ldb_3level_V_heat_transport_rank1": {
                "exact_eigenoperator_commutator_error": comm_err,
                "steady_state_bath_induced_coherence_rho1a1b": float(abs(rho_vss[1, 2])),
                "exact_current_variance": var_vss,
                "classical_macro_pseudo_ep_expression": vss_macro_bnd,
                "thm5_spectral_pseudo_ep_bound": vss_spohn_bnd,
                "classical_macro_violated": bool(vss_macro_bnd > var_vss + 1e-9),
                "thm5_valid": bool(vss_spohn_bnd <= var_vss + 1e-12),
            },
        },
        "finite_time_global_V_system": {
            "exact_eigenoperator_commutator_error": comm_err,
            "initial_coherence_rho1a1b": init_coh_1a1b,
            "max_bath_induced_quadrature_node_coherence_rho1a1b": max_coh_1a1b,
            "Sigma_bar_second_law": Sigma_bar,
            "Sigma_bar_spohn_integral_diff": abs(Sigma_bar - sp_int / Tf),
            "dB_response_fd_vs_analytic_diff": abs(dB_fd - dB_an),
            "1_total_variance": var_tot_f,
            "2_dynamical_variance": dyn_var_f,
            "3_time_edge_spohn_bound": edge_time_bnd_int,
            "4_global_spohn_pseudo_ep_bound": bnd_ps_ft,
            "5_total_entropy_production_bound": bnd_ep_ft,
            "full_5_step_chain_valid": chain_ok,
        },
    }


def _require(cond, msg):
    """Explicit runtime check that remains active even under `python -O`."""
    if not cond:
        raise RuntimeError(f"Verification check failed: {msg}")


def run_regression_checks(res):
    """Enforce acceptance tolerances and headline benchmark checks across Suites Q1-Q6."""
    q1 = res["suite_q1_noncircular_gns_and_quantum_frr"]
    _require(q1["max_gns_martingale_cov_error_50_trials"] < 1e-12, "Q1 GNS cov error")
    _require(q1["max_noncircular_fd_full_frr_error_10_trials"] < 1e-5, "Q1 FD FRR error")
    _require(abs(q1["dynamical_rank2_of_3_steady_state_min_eig"]) < 1e-14, "Q1 rank-deficient min eig")
    _require(q1["dynamical_rank_deficient_fd_frr_error"] < 1e-7, "Q1 rank-deficient FD error")

    q2 = res["suite_q2_finite_time_hybrid_unravelings"]
    for m_k in ("jump", "homodyne", "hybrid"):
        _require(q2[m_k]["discrepancy"] < 1e-6, f"Q2 {m_k} discrepancy")

    q3 = res["suite_q3_slh_coherent_probe_decomposition"]
    _require(q3["active_squeezed_DPA_homodyne"]["anti_squeezed_phi0"]["exact_homodyne_noise"] > 1.0, "Q3 DPA anti-squeezed")
    _require(q3["active_squeezed_DPA_homodyne"]["sub_shot_squeezed_phi_pi2"]["exact_homodyne_noise"] < 1.0, "Q3 DPA squeezed")
    for q_k in ("anti_squeezed_phi0", "sub_shot_squeezed_phi_pi2"):
        _require(abs(q3["active_squeezed_DPA_homodyne"][q_k]["operator_variance_Var_rho_Phi"]) < 1e-10, f"Q3 DPA {q_k} Var")
        _require(q3["active_squeezed_DPA_homodyne"][q_k]["slh_probe_fd_error"] < 1e-6, f"Q3 DPA {q_k} FD")
    _require(q3["DPA_steady_state_fock_tail_n_ge_24"] < 1e-14, "Q3 DPA Fock tail")
    _require(q3["DPA_finite_time_Fock2_Var_Phi_by_cutoff"]["d_22"] < 1e-13, "Q3 DPA FT Var")
    _require(q3["DPA_finite_time_Fock2_total_var_eq17_error"] < 1e-5, "Q3 DPA FT total var")
    _require(q3["thermal_gaussian_cavity_counting_Var_Phi0_positive"] > 0.04, "Q3 thermal Var > 0.04")
    _require(q3["mollow_resonance_fluorescence_counting"]["sum_decomposition_error"] < 1e-15, "Q3 Mollow sum")
    _require(q3["mollow_resonance_fluorescence_counting"]["slh_probe_fd_error"] < 1e-7, "Q3 Mollow FD")

    q4 = res["suite_q4_kinetic_and_3level_maser"]
    _require(q4["random_100_trials_qkur_violations"] == 0, "Q4 Q-KUR violations")
    _require(q4["max_euler_analytic_error_100_trials"] < 1e-12, "Q4 Euler analytic")
    _require(q4["max_euler_noncircular_fd_error_25_trials"] < 1e-6, "Q4 Euler FD")
    ab = q4["resonance_fluorescence_max_antibunching"]
    _require(abs(ab["fano_factor_exact_quarter"] - 0.25) < 1e-14, "Q4 antibunching F=0.25")
    _require(ab["abs_R_eps_ss"] < 1e-14, "Q4 antibunching R_eps=0")
    _require(ab["RH_scale_equals_mean_J"] < 1e-14, "Q4 antibunching R_H=J")
    _require(q4["three_level_maser"]["euler_fd_error"] < 1e-7, "Q4 maser Euler FD")
    _require(q4["three_level_maser"]["qkur_hierarchy_valid"], "Q4 maser hierarchy")

    q5 = res["suite_q5_coherent_dqd_tur_kur_violation"]
    _require(len(q5) == 5, "Q5 5 rows")
    for row in q5:
        _require(row["identity_error"] < 1e-14, "Q5 unnormalized identity error")
        _require(row["normalized_identity_error"] < 1e-12, "Q5 normalized identity error")
        _require(row["max_kinetic_fd_err"] < 1e-7, "Q5 kinetic FD error")
        _require(row["physical_conductance_fd_err"] < 1e-8, "Q5 conductance FD error")
        _require(row["spohn_friction_bound_valid"], "Q5 friction bound valid")
        tur_v = row["rel_var_exact"] < row["classical_TUR_2_over_sigma"]
        kur_v = row["rel_var_exact"] < row["classical_KUR_1_over_A"]
        if row["Omega"] in (0.5, 0.8):
            _require(row["both_TUR_and_KUR_violated"] and tur_v and kur_v, f"Q5 Omega={row['Omega']} simultaneous violation")
        if row["Omega"] == 1.5:
            _require((not tur_v) and kur_v, "Q5 Omega=1.5 KUR violation")

    q6 = res["suite_q6_quantum_friction_response_tur"]
    _require(q6["dynamical_ness_100_systems"]["max_spectral_identity_error"] < 1e-11, "Q6 NESS spectral id")
    _require(q6["dynamical_ness_100_systems"]["thm5_violations"] == 0, "Q6 NESS Thm5")
    _require(q6["dynamical_ness_100_systems"]["edgewise_300_thm5_violations"] == 0, "Q6 NESS edgewise")
    _require(q6["dynamical_ness_100_systems"]["naive_classical_macro_pseudo_ep_failures"] >= 20, "Q6 NESS macro failures")
    _require(q6["pointwise_nonstationary_and_rank_deficient"]["max_nonstationary_spectral_identity_error_200_trials"] < 1e-11, "Q6 pointwise spectral id")
    _require(q6["pointwise_nonstationary_and_rank_deficient"]["full_rank_200_thm5_violations"] == 0, "Q6 pointwise Thm5")
    _require(q6["pointwise_nonstationary_and_rank_deficient"]["rank2_boundary_20_thm5_violations"] == 0, "Q6 rank2 Thm5")
    _require(q6["pointwise_nonstationary_and_rank_deficient"]["edgewise_660_thm5_violations"] == 0, "Q6 pointwise edgewise")
    _require(q6["pointwise_nonstationary_and_rank_deficient"]["full_rank_200_naive_macro_failures"] >= 25, "Q6 pointwise macro failures")

    iso = q6["mechanism_isolation_3state_ring"]
    _require(iso["classical_bundled_rank2"]["max_offdiag_rho_or_Q"] < 1e-14, "Q6 classical bundled offdiag=0")
    _require(iso["classical_bundled_rank2"]["macro_flux_failures_out_of_200"] >= 100, "Q6 classical bundled failures")
    _require(iso["classical_elementary_rank1_diagonal_H"]["macro_flux_failures_out_of_200"] == 0, "Q6 classical rank1 0 failures")
    _require(iso["classical_elementary_rank1_diagonal_H"]["max_abs_SigmaQps_minus_sigmaps"] < 1e-12, "Q6 classical rank1 Sigma_Q==sigma")
    _require(iso["coherent_elementary_rank1_offdiagonal_H"]["macro_flux_failures_out_of_200"] >= 30, "Q6 coherent rank1 failures")
    _require(iso["coherent_elementary_rank1_offdiagonal_H"]["thm5_violations_out_of_200"] == 0, "Q6 coherent rank1 Thm5")

    phys_b = q6["physical_steady_state_breakdowns"]
    _require(phys_b["local_me_asymmetric_coherent_dqd_bundled"]["classical_macro_violated"] and phys_b["local_me_asymmetric_coherent_dqd_bundled"]["thm5_valid"], "Q6 DQD bundled")
    _require(phys_b["local_me_asymmetric_coherent_dqd_fock_split_rank1"]["classical_macro_violated"] and phys_b["local_me_asymmetric_coherent_dqd_fock_split_rank1"]["thm5_valid"], "Q6 DQD Fock-split rank1")
    _require(abs(phys_b["local_me_asymmetric_coherent_dqd_bundled"]["exact_current_variance"] - phys_b["local_me_asymmetric_coherent_dqd_fock_split_rank1"]["exact_current_variance"]) < 1e-13, "Q6 DQD superselection invariance")
    _require(phys_b["global_ldb_3level_V_heat_transport_rank1"]["exact_eigenoperator_commutator_error"] < 1e-15, "Q6 V-NESS eigenop")
    _require(phys_b["global_ldb_3level_V_heat_transport_rank1"]["classical_macro_violated"] and phys_b["global_ldb_3level_V_heat_transport_rank1"]["thm5_valid"], "Q6 physical V-NESS breakdown")

    ft_v = q6["finite_time_global_V_system"]
    _require(ft_v["exact_eigenoperator_commutator_error"] < 1e-15, "Q6 FT V eigenop")
    _require(ft_v["initial_coherence_rho1a1b"] == 0.0, "Q6 FT V zero initial coherence")
    _require(ft_v["max_bath_induced_quadrature_node_coherence_rho1a1b"] > 0.06, "Q6 FT V bath-induced coherence")
    _require(ft_v["Sigma_bar_spohn_integral_diff"] < 1e-11, "Q6 FT V Sigma diff")
    _require(ft_v["dB_response_fd_vs_analytic_diff"] < 1e-8, "Q6 FT V dB FD diff")
    _require(ft_v["full_5_step_chain_valid"], "Q6 FT V 5-step chain")


if __name__ == "__main__":
    results = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": f"{platform.system()}-{platform.machine()}",
        },
        "suite_q1_noncircular_gns_and_quantum_frr": test_suite_q1_noncircular_gns_and_quantum_frr(),
        "suite_q2_finite_time_hybrid_unravelings": test_suite_q2_finite_time_hybrid_unravelings(),
        "suite_q3_slh_coherent_probe_decomposition": test_suite_q3_slh_coherent_probe_decomposition(),
        "suite_q4_kinetic_and_3level_maser": test_suite_q4_kinetic_decomposition_and_3level_maser(),
        "suite_q5_coherent_dqd_tur_kur_violation": test_suite_q5_coherent_fermionic_dqd_tur_kur_violation(),
        "suite_q6_quantum_friction_response_tur": test_suite_q6_quantum_friction_response_tur(),
    }
    run_regression_checks(results)
    out_json = json.dumps(results, indent=2)
    print(out_json)
    out_dir = os.environ.get("QUANTUM_FRR_OUT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "quantum_verification_results.json"), "w") as f:
        f.write(out_json + "\n")
