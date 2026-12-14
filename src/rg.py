"""Correlation-space Renormalization Group (RG) flows for scale discovery.

Implements:
- Bialek phenomenological sum-RG (greedy strongest-correlation pairing; sign-aligned for neural reps)
- Block-partition RG (exact covariance coarse-graining preserving all dimensions inside vector blocks)
- Random-pairing RG null baseline
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .info_theory import (
    _cholesky_with_jitter,
    block_gaussian_o_information,
    cov_with_snr,
    gaussian_copula_transform,
    gaussian_o_information,
    standardize,
)


def _greedy_pair_indices(
    score_matrix: np.ndarray,
    mode: str = "max_abs_corr",
    rng: np.random.Generator | None = None,
) -> tuple[list[tuple[int, int]], int | None, float]:
    """Greedily form disjoint pairs from an N x N symmetric similarity matrix."""
    N = score_matrix.shape[0]
    if mode == "random":
        if rng is None:
            rng = np.random.default_rng(0)
        perm = rng.permutation(N)
        pairs = [(int(perm[2 * m]), int(perm[2 * m + 1])) for m in range(N // 2)]
        leftover = int(perm[-1]) if (N % 2 == 1) else None
        if pairs:
            mean_c = float(np.mean([abs(score_matrix[i, j]) for i, j in pairs]))
        else:
            mean_c = 0.0
        return pairs, leftover, mean_c

    triu_i, triu_j = np.triu_indices(N, k=1)
    if mode == "max_abs_corr":
        vals = np.abs(score_matrix[triu_i, triu_j])
        order = np.argsort(vals)[::-1]
    elif mode == "max_pos_corr":
        vals = score_matrix[triu_i, triu_j]
        order = np.argsort(vals)[::-1]
    elif mode == "min_abs_corr":
        vals = np.abs(score_matrix[triu_i, triu_j])
        order = np.argsort(vals)
    else:
        raise ValueError(f"Unknown pairing mode: {mode}")
    used = np.zeros(N, dtype=bool)
    pairs: list[tuple[int, int]] = []
    pair_scores: list[float] = []
    for idx in order:
        i = int(triu_i[idx])
        j = int(triu_j[idx])
        if not used[i] and not used[j]:
            used[i] = True
            used[j] = True
            pairs.append((i, j))
            pair_scores.append(float(vals[idx]))
            if len(pairs) == N // 2:
                break

    leftover = None
    if N % 2 == 1:
        rem = np.where(~used)[0]
        if len(rem) > 0:
            leftover = int(rem[0])
    mean_c = float(np.mean(pair_scores)) if pair_scores else 0.0
    return pairs, leftover, mean_c


def bialek_sum_rg_step(
    X: np.ndarray,
    mode: str = "max_abs_corr",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Perform one Bialek correlation-space sum-RG coarse-graining step on (T, N)."""
    Z = standardize(X)
    T, N = Z.shape
    C = (Z.T @ Z) / float(max(T - 1, 1))
    C = np.clip(0.5 * (C + C.T), -1.0, 1.0)
    np.fill_diagonal(C, 1.0)

    pairs, leftover, mean_c = _greedy_pair_indices(C, mode=mode, rng=rng)
    cols = []
    for i, j in pairs:
        if mode in ("max_abs_corr", "min_abs_corr"):
            sign = 1.0 if C[i, j] >= 0.0 else -1.0
        else:
            sign = 1.0
        cols.append(Z[:, i] + sign * Z[:, j])
    if leftover is not None:
        cols.append(Z[:, leftover])
    X_next = standardize(np.column_stack(cols))
    return X_next, mean_c


def _select_intrinsic_scale(
    flow: list[dict[str, float]],
    min_s_per_node: float = 0.02,
) -> dict[str, float]:
    """Select the intrinsic synergistic emergence scale k* along an RG flow."""
    valid = [row for row in flow if row["S_per_node"] >= min_s_per_node]
    if not valid:
        valid = flow
    best = max(valid, key=lambda r: (r["rho_syn"], -r["scale_k"]))
    return {
        "k_star": int(best["scale_k"]),
        "N_star": int(best["N_k"]),
        "norm_scale_star": float(best["norm_scale"]),
        "rho_syn_0": float(flow[0]["rho_syn"]),
        "rho_syn_peak": float(best["rho_syn"]),
        "delta_rho_rg": float(best["rho_syn"] - flow[0]["rho_syn"]),
        "omega_norm_peak": float(best["omega_norm"]),
        "omega_per_node_0": float(flow[0]["omega_per_node"]),
        "omega_per_node_star": float(best["omega_per_node"]),
    }


def run_bialek_rg_flow(
    X: np.ndarray,
    snr_db: float | None = 20.0,
    ridge: float = 1e-6,
    use_copula: bool = False,
    min_nodes: int = 4,
    mode: str = "max_abs_corr",
    in_bits: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Run multi-scale Bialek correlation-space sum-RG and track O-information flow."""
    X_curr = np.asarray(X, dtype=np.float64)
    N0 = X_curr.shape[1]
    denom_log2 = float(np.log2(max(N0, 2)))
    flow: list[dict[str, float]] = []
    scale_k = 0

    while X_curr.shape[1] >= min_nodes:
        X_eval = gaussian_copula_transform(X_curr) if use_copula else standardize(X_curr)
        Sigma, _ = cov_with_snr(X_eval, snr_db=snr_db, ridge=ridge, already_standardized=True)
        metrics = gaussian_o_information(Sigma, in_bits=in_bits)
        row = {
            "scale_k": int(scale_k),
            "N_k": int(X_curr.shape[1]),
            "norm_scale": float(scale_k / denom_log2),
            **metrics,
            "mean_pair_corr": np.nan,
        }
        flow.append(row)
        if X_curr.shape[1] // 2 < min_nodes:
            break
        X_curr, mean_c = bialek_sum_rg_step(X_curr, mode=mode, rng=rng)
        flow[-1]["mean_pair_corr"] = float(mean_c)
        scale_k += 1

    summary = _select_intrinsic_scale(flow)
    return {"flow": flow, "summary": summary}


def run_block_partition_rg_flow(
    X: np.ndarray,
    snr_db: float | None = 20.0,
    ridge: float = 1e-6,
    use_copula: bool = False,
    min_blocks: int = 4,
    mode: str = "max_abs_corr",
    in_bits: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Exact full-dimension Block-Partition RG preserving all microscopic dimensions.

    Precomputes the SNR-aligned covariance Sigma and precision matrix Lambda = Sigma^-1
    once in O(D^3), then hierarchically merges strongly correlated blocks and evaluates
    exact block-Gaussian O-information at each scale k.
    """
    Z = gaussian_copula_transform(X) if use_copula else standardize(X)
    Sigma, _ = cov_with_snr(Z, snr_db=snr_db, ridge=ridge, already_standardized=True)
    D = Sigma.shape[0]
    d = np.sqrt(np.maximum(np.diag(Sigma), 1e-15))
    R = Sigma / np.outer(d, d)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)

    L = _cholesky_with_jitter(R)
    logdet_R = 2.0 * float(np.sum(np.log(np.diag(L))))
    Lambda = linalg.cho_solve((L, True), np.eye(D, dtype=np.float64), check_finite=False)
    Lambda = 0.5 * (Lambda + Lambda.T)

    blocks: list[list[int]] = [[i] for i in range(D)]
    denom_log2 = float(np.log2(max(D, 2)))
    flow: list[dict[str, float]] = []
    scale_k = 0

    while len(blocks) >= min_blocks:
        perm = [idx for blk in blocks for idx in blk]
        sizes = [len(blk) for blk in blocks]
        R_perm = R[np.ix_(perm, perm)]
        Lam_perm = Lambda[np.ix_(perm, perm)]
        metrics = block_gaussian_o_information(
            R_perm,
            sizes,
            in_bits=in_bits,
            precomputed=(logdet_R, Lam_perm),
        )
        row = {
            "scale_k": int(scale_k),
            "N_k": int(len(blocks)),
            "norm_scale": float(scale_k / denom_log2),
            **metrics,
            "mean_pair_corr": np.nan,
        }
        flow.append(row)
        if len(blocks) // 2 < min_blocks:
            break

        n_b = len(blocks)
        M_blk = np.zeros((D, n_b), dtype=np.float64)
        for b_idx, blk in enumerate(blocks):
            M_blk[blk, b_idx] = 1.0 / float(len(blk))
        R_use = np.abs(R) if mode == "max_abs_corr" else R
        block_corr = M_blk.T @ R_use @ M_blk
        block_corr = 0.5 * (block_corr + block_corr.T)
        np.fill_diagonal(block_corr, 1.0)

        pairs, leftover, mean_c = _greedy_pair_indices(block_corr, mode=mode, rng=rng)
        flow[-1]["mean_pair_corr"] = float(mean_c)

        next_blocks = [blocks[a] + blocks[b] for a, b in pairs]
        if leftover is not None:
            next_blocks.append(blocks[leftover])
        blocks = next_blocks
        scale_k += 1

    summary = _select_intrinsic_scale(flow)
    return {"flow": flow, "summary": summary}
