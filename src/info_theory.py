"""Information-theoretic estimators for high-order synergy and redundancy.

Implements:
- Exact O(N^3) scalar Gaussian O-information via Cholesky precision matrix
- Exact O(D^3) block-Gaussian O-information for vector nodes / attention heads
- Rank-based Gaussian Copula marginal normalization
- KSG k-NN differential entropy & O-information (nonlinear cross-check)
- Exact discrete Shannon O-information (ground-truth verification)
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, special, stats
from scipy.spatial import cKDTree

_EPS_ZERO_DEP = 1e-9


def standardize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Standardize each column of X (shape (T, D)) to zero mean and unit sample std."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (T, D), got shape {arr.shape}")
    T, _ = arr.shape
    mean = np.mean(arr, axis=0, keepdims=True)
    ddof = 1 if T > 1 else 0
    std = np.std(arr, axis=0, ddof=ddof, keepdims=True)
    valid = std > eps
    std_safe = np.where(valid, std, 1.0)
    out = (arr - mean) / std_safe
    out = np.where(valid, out, 0.0)
    return out


def gaussian_copula_transform(X: np.ndarray) -> np.ndarray:
    """Transform each marginal of X (T, D) to standard normal via rank scores (Blom/van der Waerden)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (T, D), got shape {arr.shape}")
    T, D = arr.shape
    out = np.zeros((T, D), dtype=np.float64)
    for j in range(D):
        col = arr[:, j]
        if np.ptp(col) <= 1e-15:
            continue
        ranks = stats.rankdata(col, method="average")
        u = (ranks - 0.5) / float(T)
        out[:, j] = stats.norm.ppf(u)
    return standardize(out)


def cov_with_snr(
    X: np.ndarray,
    snr_db: float | None = None,
    ridge: float = 1e-6,
    already_standardized: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute sample covariance of standardized X with optional isotropic SNR noise injection.

    If `snr_db` is finite, adds `sigma^2 = 10^(-snr_db/10)` to the diagonal,
    aligning signal-to-noise ratio across architectures and substrates.
    """
    Z = np.asarray(X, dtype=np.float64) if already_standardized else standardize(X)
    T, D = Z.shape
    denom = float(max(T - 1, 1))
    Sigma = (Z.T @ Z) / denom
    Sigma = 0.5 * (Sigma + Sigma.T)
    if snr_db is not None and np.isfinite(snr_db):
        sigma2 = 10.0 ** (-float(snr_db) / 10.0)
    else:
        sigma2 = float(ridge)
    if sigma2 > 0.0:
        Sigma = Sigma + sigma2 * np.eye(D, dtype=np.float64)
    return Sigma, sigma2


def _cholesky_with_jitter(A: np.ndarray, max_tries: int = 6) -> np.ndarray:
    """Compute lower-triangular Cholesky factor, adding minimal jitter only if needed."""
    D = A.shape[0]
    jitter = 0.0
    for attempt in range(max_tries):
        try:
            mat = A if jitter == 0.0 else A + jitter * np.eye(D, dtype=np.float64)
            return linalg.cholesky(mat, lower=True, check_finite=False)
        except linalg.LinAlgError:
            jitter = 1e-10 if jitter == 0.0 else jitter * 100.0
    raise linalg.LinAlgError("Matrix is not positive definite even after jitter regularization.")


def _finalize_metrics(TC: float, DTC: float, N: int, in_bits: bool) -> dict[str, float]:
    """Assemble TC, DTC, Omega, S_info, and dimensionless synergy ratio."""
    TC = max(0.0, float(TC))
    DTC = max(0.0, float(DTC))
    Omega = TC - DTC
    S_info = TC + DTC
    if S_info < _EPS_ZERO_DEP:
        rho_syn = 0.5
        omega_norm = 0.0
    else:
        rho_syn = float(np.clip(DTC / S_info, 0.0, 1.0))
        omega_norm = float(np.clip(-Omega / S_info, -1.0, 1.0))
    scale = 1.0 / np.log(2.0) if in_bits else 1.0
    return {
        "TC": TC * scale,
        "DTC": DTC * scale,
        "Omega": Omega * scale,
        "S_info": S_info * scale,
        "rho_syn": rho_syn,
        "omega_norm": omega_norm,
        "omega_per_node": (Omega * scale) / float(N),
        "S_per_node": (S_info * scale) / float(N),
        "N": int(N),
    }


def gaussian_o_information(Sigma: np.ndarray, in_bits: bool = False) -> dict[str, float]:
    """Closed-form O(N^3) scalar-node Gaussian O-information via Cholesky precision matrix."""
    S = np.asarray(Sigma, dtype=np.float64)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"Expected square covariance matrix, got {S.shape}")
    N = S.shape[0]
    if N < 2:
        raise ValueError(f"O-information requires N >= 2 variables, got {N}")

    d = np.sqrt(np.maximum(np.diag(S), 1e-15))
    R = S / np.outer(d, d)
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)

    L = _cholesky_with_jitter(R)
    logdet_R = 2.0 * float(np.sum(np.log(np.diag(L))))
    R_inv = linalg.cho_solve((L, True), np.eye(N, dtype=np.float64), check_finite=False)
    diag_inv = np.maximum(np.diag(R_inv), 1.0)

    TC = -0.5 * logdet_R
    DTC = 0.5 * logdet_R + 0.5 * float(np.sum(np.log(diag_inv)))
    return _finalize_metrics(TC, DTC, N, in_bits=in_bits)


def block_gaussian_o_information(
    Sigma: np.ndarray,
    block_sizes: list[int] | np.ndarray,
    in_bits: bool = False,
    precomputed: tuple[float, np.ndarray] | None = None,
) -> dict[str, float]:
    """Exact O(D^3) vector-node Gaussian O-information across vector blocks.

    `precomputed` optionally passes `(logdet_Sigma, Sigma_inv)` so repeated calls
    over different partitions of the same covariance matrix skip Cholesky entirely.
    """
    S = np.asarray(Sigma, dtype=np.float64)
    sizes = [int(b) for b in block_sizes]
    D = S.shape[0]
    if sum(sizes) != D:
        raise ValueError(f"Sum of block_sizes ({sum(sizes)}) != Sigma dim ({D})")
    n_blocks = len(sizes)
    if n_blocks < 2:
        raise ValueError(f"Need at least 2 blocks, got {n_blocks}")

    if precomputed is None:
        S_sym = 0.5 * (S + S.T)
        L = _cholesky_with_jitter(S_sym)
        logdet_Sigma = 2.0 * float(np.sum(np.log(np.diag(L))))
        Lambda = linalg.cho_solve((L, True), np.eye(D, dtype=np.float64), check_finite=False)
        Lambda = 0.5 * (Lambda + Lambda.T)
    else:
        logdet_Sigma, Lambda = precomputed
        S_sym = S

    sum_logdet_Sii = 0.0
    sum_logdet_Lii = 0.0
    offset = 0
    for b in sizes:
        sl = slice(offset, offset + b)
        if b == 1:
            sum_logdet_Sii += float(np.log(max(S_sym[offset, offset], 1e-15)))
            sum_logdet_Lii += float(np.log(max(Lambda[offset, offset], 1e-15)))
        else:
            L_s = _cholesky_with_jitter(S_sym[sl, sl])
            L_l = _cholesky_with_jitter(Lambda[sl, sl])
            sum_logdet_Sii += 2.0 * float(np.sum(np.log(np.diag(L_s))))
            sum_logdet_Lii += 2.0 * float(np.sum(np.log(np.diag(L_l))))
        offset += b

    TC = 0.5 * sum_logdet_Sii - 0.5 * logdet_Sigma
    DTC = 0.5 * logdet_Sigma + 0.5 * sum_logdet_Lii
    return _finalize_metrics(TC, DTC, n_blocks, in_bits=in_bits)


def ksg_entropy(X: np.ndarray, k: int = 5, jitter: float = 1e-10, seed: int = 0) -> float:
    """Kozachenko-Leonenko / KSG k-NN differential entropy (nats) under Chebyshev norm."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    T, d = arr.shape
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        arr = arr + rng.normal(0.0, jitter, size=arr.shape)
    tree = cKDTree(arr)
    dists, _ = tree.query(arr, k=k + 1, p=np.inf)
    eps = np.maximum(dists[:, k], 1e-15)
    return float(special.digamma(T) - special.digamma(k) + d * np.mean(np.log(2.0 * eps)))


def ksg_o_information(
    X: np.ndarray,
    k: int = 5,
    in_bits: bool = True,
    jitter: float = 1e-9,
    seed: int = 0,
) -> dict[str, float]:
    """Nonlinear k-NN O-information estimator for low-dimensional systems (N <= 8)."""
    Z = standardize(X)
    T, N = Z.shape
    if N < 2:
        raise ValueError(f"Need N >= 2 variables, got {N}")
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        Z = Z + rng.normal(0.0, jitter, size=Z.shape)

    H_full = ksg_entropy(Z, k=k, jitter=0.0)
    H_marg = [ksg_entropy(Z[:, [i]], k=k, jitter=0.0) for i in range(N)]
    H_loo = [ksg_entropy(np.delete(Z, i, axis=1), k=k, jitter=0.0) for i in range(N)]

    TC = sum(H_marg) - H_full
    DTC = sum(H_loo) - (N - 1) * H_full
    return _finalize_metrics(TC, DTC, N, in_bits=in_bits)


def discrete_o_information(X_int: np.ndarray, in_bits: bool = True) -> dict[str, float]:
    """Exact empirical Shannon O-information for discrete integer-valued arrays (T, N)."""
    arr = np.asarray(X_int)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.shape}")
    T, N = arr.shape
    if N < 2:
        raise ValueError(f"Need N >= 2 variables, got {N}")

    def _entropy(sub: np.ndarray) -> float:
        _, counts = np.unique(sub, axis=0, return_counts=True)
        probs = counts.astype(np.float64) / float(T)
        return float(-np.sum(probs * np.log(probs)))

    H_full = _entropy(arr)
    H_marg = [_entropy(arr[:, [i]]) for i in range(N)]
    H_loo = [_entropy(np.delete(arr, i, axis=1)) for i in range(N)]

    TC = sum(H_marg) - H_full
    DTC = sum(H_loo) - (N - 1) * H_full
    return _finalize_metrics(TC, DTC, N, in_bits=in_bits)
