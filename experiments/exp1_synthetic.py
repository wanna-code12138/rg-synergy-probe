"""Experiment 1: Synthetic Ground-Truth Validation of Correlation-RG, SNR, and Nonlinear Probes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.info_theory import (
    cov_with_snr,
    discrete_o_information,
    gaussian_copula_transform,
    gaussian_o_information,
    ksg_o_information,
)
from src.probes import uniform_quantize_array
from src.rg import run_bialek_rg_flow, run_block_partition_rg_flow


def _mean_std_dicts(rows: list[dict[str, float]], keys: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def _gen_synergistic_tuples(
    rng: np.random.Generator,
    T: int,
    n_tuples: int,
    noise_std: float,
) -> np.ndarray:
    cols = []
    for _ in range(n_tuples):
        u1 = rng.normal(size=T)
        u2 = rng.normal(size=T)
        u3 = rng.normal(size=T)
        u4 = (u1 + u2 + u3) / np.sqrt(3.0) + noise_std * rng.normal(size=T)
        cols.extend([u1, u2, u3, u4])
    return np.column_stack(cols)


def run_exp1(T: int = 8192, n_seeds: int = 5) -> dict[str, Any]:
    metric_keys = ["TC", "DTC", "Omega", "S_info", "rho_syn", "omega_norm", "omega_per_node", "S_per_node"]

    # 1-3: Canonical Baselines (White Noise, Redundant, Pure Linear Synergy) at N=64, SNR=20 dB
    canonical_raw: dict[str, list[dict[str, float]]] = {
        "white_noise": [],
        "redundant": [],
        "linear_synergy": [],
    }
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        X_white = rng.normal(size=(T, 64))
        z = rng.normal(size=(T, 1))
        X_red = z + 0.25 * rng.normal(size=(T, 64))
        X_syn = _gen_synergistic_tuples(rng, T, n_tuples=16, noise_std=0.15)

        for name, X in [("white_noise", X_white), ("redundant", X_red), ("linear_synergy", X_syn)]:
            S, _ = cov_with_snr(X, snr_db=20.0)
            canonical_raw[name].append(gaussian_o_information(S, in_bits=True))

    canonical_summary = {k: _mean_std_dicts(v, metric_keys) for k, v in canonical_raw.items()}

    # 4: Hierarchical Redundant-of-Synergy (M=16 -> N=64, true emergence at k*=2, N_k=16)
    rg_methods = ["bialek_sum_rg", "block_partition_rg", "random_pairing_rg"]
    rg_flows_by_method: dict[str, list[list[dict[str, float]]]] = {m: [] for m in rg_methods}
    rg_summaries_by_method: dict[str, list[dict[str, float]]] = {m: [] for m in rg_methods}

    for seed in range(n_seeds):
        rng = np.random.default_rng(2000 + seed)
        M = _gen_synergistic_tuples(rng, T, n_tuples=4, noise_std=0.15)  # (T, 16)
        X_hier = np.hstack([M[:, [j]] + 0.25 * rng.normal(size=(T, 4)) for j in range(16)])

        r_sum = run_bialek_rg_flow(X_hier, snr_db=20.0, min_nodes=4, mode="max_abs_corr", in_bits=True)
        r_blk = run_block_partition_rg_flow(X_hier, snr_db=20.0, min_blocks=4, mode="max_abs_corr", in_bits=True)
        r_rnd = run_bialek_rg_flow(X_hier, snr_db=20.0, min_nodes=4, mode="random", in_bits=True, rng=rng)

        rg_flows_by_method["bialek_sum_rg"].append(r_sum["flow"])
        rg_summaries_by_method["bialek_sum_rg"].append(r_sum["summary"])
        rg_flows_by_method["block_partition_rg"].append(r_blk["flow"])
        rg_summaries_by_method["block_partition_rg"].append(r_blk["summary"])
        rg_flows_by_method["random_pairing_rg"].append(r_rnd["flow"])
        rg_summaries_by_method["random_pairing_rg"].append(r_rnd["summary"])

    hier_summary: dict[str, Any] = {}
    for m in rg_methods:
        n_scales = len(rg_flows_by_method[m][0])
        scale_rows = []
        for s_idx in range(n_scales):
            per_seed = [rg_flows_by_method[m][sd][s_idx] for sd in range(n_seeds)]
            agg = _mean_std_dicts(per_seed, metric_keys)
            agg["scale_k"] = int(per_seed[0]["scale_k"])
            agg["N_k"] = int(per_seed[0]["N_k"])
            agg["norm_scale"] = float(per_seed[0]["norm_scale"])
            scale_rows.append(agg)
        k_stars = [int(s["k_star"]) for s in rg_summaries_by_method[m]]
        hier_summary[m] = {
            "flow": scale_rows,
            "k_star_values": k_stars,
            "rho_syn_peak": _mean_std_dicts(rg_summaries_by_method[m], ["rho_syn_peak", "delta_rho_rg"]),
        }

    # 5: Floating-Point Near-Collinearity Artifact vs Macroscopic Synergy (SNR & Quantization Sweep)
    snr_grid = [None, 60.0, 40.0, 30.0, 20.0, 15.0, 10.0, 5.0, 0.0]
    bit_grid = [16, 8, 6, 4, 3, 2]
    snr_probe: dict[str, list[dict[str, Any]]] = {"macro_synergy": [], "fp_artifact": []}
    quant_probe: dict[str, list[dict[str, Any]]] = {"macro_synergy": [], "fp_artifact": []}

    for snr_db in snr_grid:
        rows_m, rows_a = [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(3000 + seed)
            X_macro = _gen_synergistic_tuples(rng, T, n_tuples=16, noise_std=0.15)
            X_art = _gen_synergistic_tuples(rng, T, n_tuples=16, noise_std=1e-5)
            Sm, _ = cov_with_snr(X_macro, snr_db=snr_db, ridge=1e-10)
            Sa, _ = cov_with_snr(X_art, snr_db=snr_db, ridge=1e-10)
            rows_m.append(gaussian_o_information(Sm, in_bits=True))
            rows_a.append(gaussian_o_information(Sa, in_bits=True))
        snr_probe["macro_synergy"].append({"snr_db": snr_db, "metrics": _mean_std_dicts(rows_m, metric_keys)})
        snr_probe["fp_artifact"].append({"snr_db": snr_db, "metrics": _mean_std_dicts(rows_a, metric_keys)})

    for b in bit_grid:
        rows_m, rows_a = [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(3500 + seed)
            X_macro = _gen_synergistic_tuples(rng, T, n_tuples=16, noise_std=0.15)
            X_art = _gen_synergistic_tuples(rng, T, n_tuples=16, noise_std=1e-5)
            Qm = uniform_quantize_array(X_macro, num_bits=b, group_size=64)
            Qa = uniform_quantize_array(X_art, num_bits=b, group_size=64)
            Sm, _ = cov_with_snr(Qm, snr_db=None, ridge=1e-7)
            Sa, _ = cov_with_snr(Qa, snr_db=None, ridge=1e-7)
            rows_m.append(gaussian_o_information(Sm, in_bits=True))
            rows_a.append(gaussian_o_information(Sa, in_bits=True))
        quant_probe["macro_synergy"].append({"bits": b, "metrics": _mean_std_dicts(rows_m, metric_keys)})
        quant_probe["fp_artifact"].append({"bits": b, "metrics": _mean_std_dicts(rows_a, metric_keys)})

    # 6: Nonlinear Validation (XOR, Monotonic-Distorted Synergy, Redundancy)
    nl_results: dict[str, Any] = {}
    T_nl = 4096
    for case in ("binary_xor_discrete", "noisy_xor_continuous", "distorted_linear_synergy", "redundant_3var"):
        est_rows: dict[str, list[dict[str, float]]] = {"linear_gaussian": [], "gaussian_copula": [], "ksg_knn": []}
        if case == "binary_xor_discrete":
            est_rows["discrete_exact"] = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(4000 + seed)
            if case == "binary_xor_discrete":
                a = rng.integers(0, 2, size=T_nl)
                b = rng.integers(0, 2, size=T_nl)
                c = a ^ b
                X_int = np.column_stack([a, b, c])
                est_rows["discrete_exact"].append(discrete_o_information(X_int, in_bits=True))
                X = X_int.astype(np.float64) + 0.05 * rng.normal(size=(T_nl, 3))
            elif case == "noisy_xor_continuous":
                x1 = rng.normal(size=T_nl)
                x2 = rng.normal(size=T_nl)
                z = np.sign(x1 * x2) + 0.1 * rng.normal(size=T_nl)
                X = np.column_stack([x1, x2, z])
            elif case == "distorted_linear_synergy":
                x1 = rng.normal(size=T_nl)
                x2 = rng.normal(size=T_nl)
                x3 = (x1 + x2) / np.sqrt(2.0) + 0.15 * rng.normal(size=T_nl)
                X = np.sinh(1.5 * np.column_stack([x1, x2, x3]))
            else:
                z = rng.normal(size=T_nl)
                X = np.column_stack([z, z + 0.15 * rng.normal(size=T_nl), z + 0.15 * rng.normal(size=T_nl)])

            S_lin, _ = cov_with_snr(X, snr_db=20.0)
            S_cop, _ = cov_with_snr(gaussian_copula_transform(X), snr_db=20.0)
            est_rows["linear_gaussian"].append(gaussian_o_information(S_lin, in_bits=True))
            est_rows["gaussian_copula"].append(gaussian_o_information(S_cop, in_bits=True))
            est_rows["ksg_knn"].append(ksg_o_information(X, k=5, in_bits=True, seed=seed))

        nl_results[case] = {est: _mean_std_dicts(rows, metric_keys) for est, rows in est_rows.items()}

    return {
        "config": {"T": T, "n_seeds": n_seeds, "T_nonlinear": T_nl},
        "canonical_baselines": canonical_summary,
        "hierarchical_rg": hier_summary,
        "snr_probe": snr_probe,
        "quant_probe": quant_probe,
        "nonlinear_validation": nl_results,
    }


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_exp1()
    out_path = out_dir / "exp1_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    for k, v in res["canonical_baselines"].items():
        print(f"  {k}: Omega={v['Omega']['mean']:.3f} bits, rho_syn={v['rho_syn']['mean']:.3f}")
    for m in ("bialek_sum_rg", "block_partition_rg", "random_pairing_rg"):
        h = res["hierarchical_rg"][m]
        print(f"  RG {m}: k*={h['k_star_values']}, peak rho_syn={h['rho_syn_peak']['rho_syn_peak']['mean']:.3f}")


if __name__ == "__main__":
    main()
