"""Unit tests verifying mathematical identities, invariances, RG recovery, and probes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.info_theory import (
    block_gaussian_o_information,
    cov_with_snr,
    discrete_o_information,
    gaussian_copula_transform,
    gaussian_o_information,
    ksg_o_information,
)
from src.probes import uniform_quantize_array, uniform_quantize_tensor
from src.rg import run_bialek_rg_flow, run_block_partition_rg_flow


def _brute_force_gaussian_o_info(Sigma: np.ndarray) -> tuple[float, float, float]:
    """Naive O(N^4) reference implementation via definition (H_full and leave-one-out)."""
    N = Sigma.shape[0]
    _, logdet_full = np.linalg.slogdet(Sigma)
    H_full = 0.5 * N * np.log(2 * np.pi * np.e) + 0.5 * logdet_full
    H_marg = [0.5 * np.log(2 * np.pi * np.e * Sigma[i, i]) for i in range(N)]
    H_loo = []
    for i in range(N):
        sub = np.delete(np.delete(Sigma, i, axis=0), i, axis=1)
        _, ld = np.linalg.slogdet(sub)
        H_loo.append(0.5 * (N - 1) * np.log(2 * np.pi * np.e) + 0.5 * ld)
    TC = sum(H_marg) - H_full
    DTC = sum(H_loo) - (N - 1) * H_full
    Omega = TC - DTC
    return TC, DTC, Omega


def test_scalar_gaussian_o_info_matches_bruteforce() -> None:
    rng = np.random.default_rng(123)
    for N in (3, 5, 10):
        A = rng.normal(size=(N, N))
        Sigma = A @ A.T + 0.3 * np.eye(N)
        tc_ref, dtc_ref, om_ref = _brute_force_gaussian_o_info(Sigma)
        res = gaussian_o_information(Sigma, in_bits=False)
        assert np.isclose(res["TC"], tc_ref, atol=1e-10)
        assert np.isclose(res["DTC"], dtc_ref, atol=1e-10)
        assert np.isclose(res["Omega"], om_ref, atol=1e-10)
        assert np.isclose(res["S_info"], tc_ref + dtc_ref, atol=1e-10)


def test_two_variables_zero_omega() -> None:
    Sigma = np.array([[2.0, 1.3], [1.3, 3.0]])
    res = gaussian_o_information(Sigma, in_bits=True)
    assert np.isclose(res["Omega"], 0.0, atol=1e-12)
    assert np.isclose(res["rho_syn"], 0.5, atol=1e-12)


def test_scale_invariance() -> None:
    rng = np.random.default_rng(7)
    A = rng.normal(size=(6, 6))
    Sigma = A @ A.T + 0.2 * np.eye(6)
    scales = np.array([0.01, 5.0, 100.0, 0.3, 12.0, 2.5])
    Sigma_scaled = np.diag(scales) @ Sigma @ np.diag(scales)
    r1 = gaussian_o_information(Sigma, in_bits=True)
    r2 = gaussian_o_information(Sigma_scaled, in_bits=True)
    for k in ("TC", "DTC", "Omega", "S_info", "rho_syn"):
        assert np.isclose(r1[k], r2[k], atol=1e-10)


def test_block_gaussian_o_info_matches_scalar_and_bruteforce() -> None:
    rng = np.random.default_rng(99)
    D = 9
    A = rng.normal(size=(D, D))
    Sigma = A @ A.T + 0.4 * np.eye(D)

    # 1. Size-1 blocks match scalar estimator
    res_blk1 = block_gaussian_o_information(Sigma, [1] * D, in_bits=False)
    res_sca = gaussian_o_information(Sigma, in_bits=False)
    for k in ("TC", "DTC", "Omega", "rho_syn"):
        assert np.isclose(res_blk1[k], res_sca[k], atol=1e-10)

    # 2. Unequal blocks [2, 3, 4] match brute-force block determinant definition
    sizes = [2, 3, 4]
    res_blk = block_gaussian_o_information(Sigma, sizes, in_bits=False)
    _, ld_full = np.linalg.slogdet(Sigma)
    H_full = 0.5 * D * np.log(2 * np.pi * np.e) + 0.5 * ld_full

    offsets = [0, 2, 5, 9]
    H_marg = []
    H_loo = []
    for i, b in enumerate(sizes):
        s, e = offsets[i], offsets[i + 1]
        _, ldm = np.linalg.slogdet(Sigma[s:e, s:e])
        H_marg.append(0.5 * b * np.log(2 * np.pi * np.e) + 0.5 * ldm)
        idx_keep = [idx for idx in range(D) if not (s <= idx < e)]
        _, ldl = np.linalg.slogdet(Sigma[np.ix_(idx_keep, idx_keep)])
        H_loo.append(0.5 * (D - b) * np.log(2 * np.pi * np.e) + 0.5 * ldl)
    tc_ref = sum(H_marg) - H_full
    dtc_ref = sum(H_loo) - (len(sizes) - 1) * H_full
    assert np.isclose(res_blk["TC"], tc_ref, atol=1e-10)
    assert np.isclose(res_blk["DTC"], dtc_ref, atol=1e-10)
    assert np.isclose(res_blk["Omega"], tc_ref - dtc_ref, atol=1e-10)


def test_discrete_xor_and_redundancy() -> None:
    rng = np.random.default_rng(42)
    T = 20000
    a = rng.integers(0, 2, size=T)
    b = rng.integers(0, 2, size=T)
    c_xor = a ^ b
    res_xor = discrete_o_information(np.column_stack([a, b, c_xor]), in_bits=True)
    assert np.isclose(res_xor["TC"], 1.0, atol=0.02)
    assert np.isclose(res_xor["DTC"], 2.0, atol=0.02)
    assert np.isclose(res_xor["Omega"], -1.0, atol=0.02)
    assert np.isclose(res_xor["rho_syn"], 2.0 / 3.0, atol=0.01)

    res_red = discrete_o_information(np.column_stack([a, a, a]), in_bits=True)
    assert np.isclose(res_red["TC"], 2.0, atol=0.02)
    assert np.isclose(res_red["DTC"], 1.0, atol=0.02)
    assert np.isclose(res_red["Omega"], 1.0, atol=0.02)
    assert np.isclose(res_red["rho_syn"], 1.0 / 3.0, atol=0.01)


def test_ksg_and_copula_nonlinear() -> None:
    rng = np.random.default_rng(11)
    T = 4000
    x1 = rng.normal(size=T)
    x2 = rng.normal(size=T)
    z_xor = np.sign(x1 * x2) + 0.1 * rng.normal(size=T)
    X_xor = np.column_stack([x1, x2, z_xor])
    res_ksg = ksg_o_information(X_xor, k=5, in_bits=True)
    assert res_ksg["Omega"] < -0.2

    # Monotonic nonlinear distortion of linear synergy preserved by Copula
    x3 = (x1 + x2) / np.sqrt(2.0) + 0.15 * rng.normal(size=T)
    X_lin = np.column_stack([x1, x2, x3])
    X_dist = np.sinh(1.5 * X_lin)
    S_lin, _ = cov_with_snr(X_lin, snr_db=20.0)
    S_cop, _ = cov_with_snr(gaussian_copula_transform(X_dist), snr_db=20.0)
    r_lin = gaussian_o_information(S_lin, in_bits=True)
    r_cop = gaussian_o_information(S_cop, in_bits=True)
    assert np.isclose(r_lin["Omega"], r_cop["Omega"], atol=0.05)


def test_rg_recovers_hierarchical_emergence_scale() -> None:
    rng = np.random.default_rng(2026)
    T = 4096
    # 16 macro-nodes = 4 independent synergistic 4-tuples
    macros = []
    for _ in range(4):
        u1 = rng.normal(size=T)
        u2 = rng.normal(size=T)
        u3 = rng.normal(size=T)
        u4 = (u1 + u2 + u3) / np.sqrt(3.0) + 0.15 * rng.normal(size=T)
        macros.extend([u1, u2, u3, u4])
    M = np.column_stack(macros)  # (T, 16)
    # Replicate each macro 4x with noise -> 64 micro-nodes (ground truth emergence at k=2 -> N=16)
    X = np.hstack([M[:, [j]] + 0.25 * rng.normal(size=(T, 4)) for j in range(16)])

    res_sum = run_bialek_rg_flow(X, snr_db=20.0, min_nodes=4, mode="max_abs_corr")
    res_blk = run_block_partition_rg_flow(X, snr_db=20.0, min_blocks=4, mode="max_abs_corr")
    assert res_sum["summary"]["k_star"] == 2
    assert res_sum["summary"]["N_star"] == 16
    assert res_sum["summary"]["rho_syn_peak"] > 0.55
    assert res_blk["summary"]["k_star"] == 2
    assert res_blk["summary"]["N_star"] == 16


def test_uniform_quantization_levels() -> None:
    rng = np.random.default_rng(5)
    arr = rng.normal(size=(4, 64))
    for b in (2, 3, 4):
        q = uniform_quantize_array(arr, num_bits=b, group_size=64)
        for row in q:
            assert len(np.unique(np.round(row, 8))) <= (1 << b)
    t = torch.from_numpy(arr).float()
    q_t = uniform_quantize_tensor(t, num_bits=4, group_size=64)
    assert q_t.shape == t.shape
    assert torch.allclose(uniform_quantize_tensor(t, num_bits=16), t)
