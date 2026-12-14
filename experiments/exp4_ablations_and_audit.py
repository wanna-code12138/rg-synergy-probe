"""Experiment 4: Mathematical/Pipeline Audit & Systematic Ablation/Necessity Suite.

Part A (Audit):
  A1: Exact information-theoretic identity & NaN/Inf audit across all Exp 1-3 JSONs
  A2: Finite-sample T/D convergence & Ledoit-Wolf shrinkage cross-check (GPT-2 L5)
  A3: Linear Gaussian vs Gaussian Copula rank consistency across layers & sleep stages
  A4: RG coarse-scale degeneracy & scale-selection threshold audit

Part B (Ablation & Necessity Tests):
  Ablation 1: RG pairing strategy necessity (max_abs_corr vs max_pos_corr vs min_abs_corr vs random vs block_rg)
  Ablation 2: SNR alignment necessity (split-half stability & condition number: SNR=inf vs SNR=20 dB)
  Ablation 3: GPT-2 quantization group-size sensitivity & selective Early/Mid/Late W2 causal ablation
  Ablation 4: CAP Sleep per-subject breakdown, filter sensitivity, & FFT phase-shuffled surrogate control
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
from scipy import stats
from sklearn.covariance import LedoitWolf
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration

from experiments.exp2_llm import eval_perplexity_and_acc, extract_activations_and_heads
from experiments.exp3_eeg_bridge import CAP_SUBJECTS, TARGET_CAP_CHANNELS, _parse_cap_hypnogram
from src.data_utils import load_llm_corpora
from src.info_theory import cov_with_snr, gaussian_o_information, standardize
from src.probes import apply_weight_quantization, snapshot_linear_weights
from src.rg import _select_intrinsic_scale, run_bialek_rg_flow, run_block_partition_rg_flow


def audit_a1_identities() -> dict[str, Any]:
    """Verify exact TC, DTC, Omega, S_info, rho_syn identities and check for NaN/Inf across Exp 1-3."""
    checked = 0
    violations: list[str] = []
    non_finite: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        nonlocal checked
        if isinstance(obj, dict):
            if all(k in obj for k in ("TC", "DTC", "Omega", "S_info", "rho_syn")) and isinstance(
                obj["TC"], (int, float)
            ):
                checked += 1
                tc, dtc, om, si, rho = (
                    float(obj["TC"]),
                    float(obj["DTC"]),
                    float(obj["Omega"]),
                    float(obj["S_info"]),
                    float(obj["rho_syn"]),
                )
                vals = [tc, dtc, om, si, rho]
                if not all(np.isfinite(v) for v in vals):
                    non_finite.append(path)
                else:
                    if tc < -1e-9 or dtc < -1e-9:
                        violations.append(f"{path}: negative TC/DTC ({tc}, {dtc})")
                    if abs(om - (tc - dtc)) > 1e-6:
                        violations.append(f"{path}: Omega mismatch {om} vs {tc - dtc}")
                    if abs(si - (tc + dtc)) > 1e-6:
                        violations.append(f"{path}: S_info mismatch {si} vs {tc + dtc}")
                    if not (-1e-9 <= rho <= 1.0 + 1e-9):
                        violations.append(f"{path}: rho_syn out of [0,1]: {rho}")
            for k, v in obj.items():
                if k == "mean_pair_corr":
                    continue
                if isinstance(v, (int, float)) and not np.isfinite(v):
                    non_finite.append(f"{path}.{k}")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    for fn in ("exp1_results.json", "exp2_results.json", "exp3_results.json"):
        p = Path("results") / fn
        if p.exists():
            _walk(json.loads(p.read_text(encoding="utf-8")), fn)

    return {
        "records_checked": checked,
        "identity_violations": violations,
        "non_finite_entries": non_finite,
        "passed": len(violations) == 0 and len(non_finite) == 0 and checked > 0,
    }


def audit_a3_copula_consistency() -> dict[str, Any]:
    """Spearman rank consistency between Linear Gaussian and Gaussian Copula across Exp 2 & Exp 3."""
    out: dict[str, Any] = {}
    e2 = json.loads(Path("results/exp2_results.json").read_text(encoding="utf-8"))
    for mkey in ("gpt2", "qwen35_08b"):
        rows = e2["models"][mkey]["layer_profiles"]["trained_complex"]
        g_rho = [r["micro"]["rho_syn"] for r in rows]
        c_rho = [r["micro_copula"]["rho_syn"] for r in rows]
        g_om = [r["micro"]["Omega"] for r in rows]
        c_om = [r["micro_copula"]["Omega"] for r in rows]
        r_rho, p_rho = stats.spearmanr(g_rho, c_rho)
        r_om, p_om = stats.spearmanr(g_om, c_om)
        out[mkey] = {
            "rho_syn_spearman": float(r_rho),
            "rho_syn_p": float(p_rho),
            "omega_spearman": float(r_om),
            "omega_p": float(p_om),
        }

    e3 = json.loads(Path("results/exp3_results.json").read_text(encoding="utf-8"))["exp3a_cap_sleep"]["stages"]
    stages = [s for s in ("Awake", "REM", "Light_NREM", "Deep_NREM") if s in e3]
    out["cap_sleep_stage_means"] = {
        s: {
            "linear_rho_syn": e3[s]["rho_syn"]["mean"],
            "copula_rho_syn": e3[s]["rho_syn_copula"]["mean"],
            "linear_omega": e3[s]["Omega"]["mean"],
            "copula_omega": e3[s]["omega_copula"]["mean"],
        }
        for s in stages
    }
    return out


def audit_a4_rg_threshold_sensitivity(
    gpt2_l5: np.ndarray,
    qwen_l11: np.ndarray,
    qwen_l12: np.ndarray,
) -> dict[str, Any]:
    """Compare RG scale-selection thresholds and S_RG / S_Null retention ratios."""
    out: dict[str, Any] = {}
    for label, X in [("gpt2_L5", gpt2_l5), ("qwen35_L11_full", qwen_l11), ("qwen35_L12_deltanet", qwen_l12)]:
        rg = run_bialek_rg_flow(X, snr_db=20.0, min_nodes=4, mode="max_abs_corr", in_bits=True)
        rnd = run_bialek_rg_flow(X, snr_db=20.0, min_nodes=4, mode="random", in_bits=True, rng=np.random.default_rng(7))
        thresh_res = {}
        for thr in (0.02, 0.10, 0.25, 0.50):
            thresh_res[str(thr)] = _select_intrinsic_scale(rg["flow"], min_s_per_node=thr)
        scale_ratios = []
        for r_g, r_n in zip(rg["flow"], rnd["flow"]):
            scale_ratios.append(
                {
                    "scale_k": r_g["scale_k"],
                    "N_k": r_g["N_k"],
                    "S_rg": r_g["S_info"],
                    "S_null": r_n["S_info"],
                    "S_retention_ratio": float(r_g["S_info"] / max(r_n["S_info"], 1e-9)),
                    "DTC_rg": r_g["DTC"],
                    "DTC_null": r_n["DTC"],
                    "rho_rg": r_g["rho_syn"],
                    "rho_null": r_n["rho_syn"],
                }
            )
        out[label] = {"threshold_sensitivity": thresh_res, "scale_ratios": scale_ratios}
    return out


def audit_a2_sample_convergence_and_lw(X: np.ndarray) -> dict[str, Any]:
    """Check finite-sample convergence T in [1024..8192] vs Ledoit-Wolf shrinkage at SNR=20 dB."""
    rows = []
    sigma2 = 10.0 ** (-20.0 / 10.0)
    for T_sub in (1024, 2048, 4096, 6144, 8192):
        Xs = X[:T_sub]
        S_emp, _ = cov_with_snr(Xs, snr_db=20.0)
        g_emp = gaussian_o_information(S_emp, in_bits=True)

        Z = standardize(Xs)
        lw = LedoitWolf(assume_centered=True).fit(Z)
        S_lw = lw.covariance_ + sigma2 * np.eye(Z.shape[1], dtype=np.float64)
        g_lw = gaussian_o_information(S_lw, in_bits=True)
        rows.append(
            {
                "T": T_sub,
                "T_over_D": float(T_sub / X.shape[1]),
                "empirical": g_emp,
                "ledoit_wolf": g_lw,
                "lw_shrinkage": float(lw.shrinkage_),
            }
        )
    return {"D": int(X.shape[1]), "rows": rows}


def ablation_1_rg_pairing(systems: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare max_abs_corr vs max_pos_corr vs min_abs_corr vs random vs block_partition_rg."""
    out: dict[str, Any] = {}
    for sys_name, X in systems.items():
        sys_res: dict[str, Any] = {}
        for mode in ("max_abs_corr", "max_pos_corr", "min_abs_corr"):
            r = run_bialek_rg_flow(X, snr_db=20.0, min_nodes=4, mode=mode, in_bits=True)
            sys_res[mode] = {"summary": r["summary"], "flow": r["flow"]}
        # 5-seed random
        r_nulls = [
            run_bialek_rg_flow(X, snr_db=20.0, min_nodes=4, mode="random", in_bits=True, rng=np.random.default_rng(s))
            for s in range(5)
        ]
        sys_res["random_mean_peak"] = float(np.mean([r["summary"]["rho_syn_peak"] for r in r_nulls]))
        sys_res["random_flow_N8_S"] = float(
            np.mean([[row for row in r["flow"] if row["N_k"] <= 16][-1]["S_info"] for r in r_nulls])
        )
        blk = run_block_partition_rg_flow(X, snr_db=20.0, min_blocks=4, mode="max_abs_corr", in_bits=True)
        sys_res["block_partition_rg"] = {"summary": blk["summary"], "flow": blk["flow"]}
        out[sys_name] = sys_res
    return out


def ablation_2_snr_stability(systems: dict[str, np.ndarray]) -> dict[str, Any]:
    """Split-half estimator stability and correlation condition number: SNR=inf vs SNR=20 dB."""
    out: dict[str, Any] = {}
    for name, X in systems.items():
        T = X.shape[0]
        X1, X2 = X[: T // 2], X[T // 2 :]
        entry: dict[str, Any] = {}
        for label, snr in [("raw_inf", None), ("snr_20db", 20.0)]:
            S_full, _ = cov_with_snr(X, snr_db=snr, ridge=1e-7)
            d = np.sqrt(np.maximum(np.diag(S_full), 1e-15))
            R_full = S_full / np.outer(d, d)
            cond_num = float(np.linalg.cond(R_full))

            S1, _ = cov_with_snr(X1, snr_db=snr, ridge=1e-7)
            S2, _ = cov_with_snr(X2, snr_db=snr, ridge=1e-7)
            g1 = gaussian_o_information(S1, in_bits=True)
            g2 = gaussian_o_information(S2, in_bits=True)
            g_full = gaussian_o_information(S_full, in_bits=True)
            rel_diff_om = float(abs(g1["Omega"] - g2["Omega"]) / (0.5 * (abs(g1["Omega"]) + abs(g2["Omega"])) + 1e-9))
            abs_diff_rho = float(abs(g1["rho_syn"] - g2["rho_syn"]))
            entry[label] = {
                "full": g_full,
                "cond_number": cond_num,
                "split_half_rel_diff_omega": rel_diff_om,
                "split_half_abs_diff_rho": abs_diff_rho,
            }
        out[name] = entry
    return out


def ablation_3_gpt2_quant_causal(corpora: dict[str, torch.Tensor]) -> dict[str, Any]:
    """3a: Group-size sensitivity (32, 64, 128, 768). 3b: Selective Early/Mid/Late W2 causal ablation."""
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float16).cuda().eval()
    orig_w = snapshot_linear_weights(model)

    # 3a: Group-size sensitivity at W4, W3, W2
    gs_res: dict[str, Any] = {}
    for gs in (32, 64, 128, 768):
        rows = []
        for b in (4, 3, 2):
            apply_weight_quantization(model, orig_w, num_bits=b, group_size=gs)
            ev_w = eval_perplexity_and_acc(model, corpora["ppl_wiki"], batch_size=16)
            ev_g = eval_perplexity_and_acc(model, corpora["ppl_gsm8k"], batch_size=16)
            acts, _ = extract_activations_and_heads(model, "gpt2", corpora["ppl_gsm8k"][:48], batch_size=16, capture_heads=False)
            S5, _ = cov_with_snr(acts[5], snr_db=20.0)
            g5 = gaussian_o_information(S5, in_bits=True)
            rows.append({"bits": b, "wiki_ppl": ev_w["ppl"], "gsm_ppl": ev_g["ppl"], "L5": g5})
        gs_res[str(gs)] = rows

    # 3b: Selective Early (L0-3), Middle Core (L4-7), Late (L8-11) W2 Causal Ablation
    def _quant_layer_subset(layer_indices: list[int], num_bits: int = 2, group_size: int = 64) -> None:
        apply_weight_quantization(model, orig_w, num_bits=16, group_size=group_size)
        if num_bits >= 16:
            return
        subset_w = {
            k: v
            for k, v in orig_w.items()
            if any(f"transformer.h.{idx}." in k for idx in layer_indices)
        }
        apply_weight_quantization(model, subset_w, num_bits=num_bits, group_size=group_size)

    causal_rows = []
    configs = [
        ("FP16_baseline", []),
        ("W2_early_L0_3", [0, 1, 2, 3]),
        ("W2_middle_L4_7", [4, 5, 6, 7]),
        ("W2_late_L8_11", [8, 9, 10, 11]),
        ("W2_all_L0_11", list(range(12))),
    ]
    for cname, idxs in configs:
        _quant_layer_subset(idxs, num_bits=2 if idxs else 16, group_size=64)
        ev_w = eval_perplexity_and_acc(model, corpora["ppl_wiki"], batch_size=16)
        ev_g = eval_perplexity_and_acc(model, corpora["ppl_gsm8k"], batch_size=16)
        acts, _ = extract_activations_and_heads(model, "gpt2", corpora["ppl_gsm8k"][:48], batch_size=16, capture_heads=False)
        S11, _ = cov_with_snr(acts[11], snr_db=20.0)
        g11 = gaussian_o_information(S11, in_bits=True)
        S5, _ = cov_with_snr(acts[5], snr_db=20.0)
        g5 = gaussian_o_information(S5, in_bits=True)
        causal_rows.append(
            {
                "config": cname,
                "quantized_layers": idxs,
                "eval_wiki": ev_w,
                "eval_gsm8k": ev_g,
                "L5": g5,
                "L11": g11,
            }
        )

    del model, orig_w
    gc.collect()
    torch.cuda.empty_cache()
    return {"group_size_sensitivity": gs_res, "selective_w2_causal": causal_rows}


def _fft_phase_shuffle(ep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Destroy cross-channel spatial coupling while preserving exact per-channel power spectrum."""
    T, C = ep.shape
    F = np.fft.rfft(ep, axis=0)
    n_freq = F.shape[0]
    out = np.zeros_like(ep)
    for c in range(C):
        phases = rng.uniform(0.0, 2.0 * np.pi, size=n_freq)
        phases[0] = 0.0
        if T % 2 == 0:
            phases[-1] = 0.0
        F_shuf = np.abs(F[:, c]) * np.exp(1j * phases)
        out[:, c] = np.fft.irfft(F_shuf, n=T)
    return out


def ablation_4_eeg_robustness() -> dict[str, Any]:
    """Per-subject CAP Sleep breakdown, filter sensitivity, and FFT phase-shuffled surrogate."""
    mne.set_log_level("WARNING")
    cap_dir = Path("data/eeg/capslpdb")
    per_subject: dict[str, Any] = {}
    n5_filter_sens: dict[str, Any] = {}
    n5_surrogate: dict[str, Any] = {}
    rng = np.random.default_rng(999)

    for subj in CAP_SUBJECTS:
        edf_path = cap_dir / f"{subj}.edf"
        txt_path = cap_dir / f"{subj}.txt"
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        ch_lookup = {c.upper(): c for c in raw.ch_names}
        picked = [ch_lookup[t] for t in TARGET_CAP_CHANNELS if t in ch_lookup]
        raw.pick(picked)
        raw.load_data()
        raw.notch_filter(50.0, verbose=False)
        raw_05_40 = raw.copy().filter(0.5, 40.0, verbose=False).resample(128.0, verbose=False)

        fs = float(raw_05_40.info["sfreq"])
        data = raw_05_40.get_data().T
        parsed = _parse_cap_hypnogram(txt_path, raw_05_40.info["meas_date"])
        ep_len = int(round(30.0 * fs))

        stage_metrics: dict[str, list[dict[str, float]]] = {"Awake": [], "Deep_NREM": []}
        awake_eps = []
        for off, st in parsed:
            if st not in stage_metrics:
                continue
            i0 = int(round(off * fs))
            i1 = i0 + ep_len
            if i1 > data.shape[0]:
                continue
            ep = data[i0:i1]
            if np.max(np.abs(ep)) * 1e6 <= 500.0:
                stage_metrics[st].append(ep)
                if st == "Awake":
                    awake_eps.append(ep)

        subj_res: dict[str, Any] = {}
        vals_by_st: dict[str, list[dict[str, float]]] = {}
        for st in ("Awake", "Deep_NREM"):
            eps = stage_metrics[st]
            if len(eps) > 30:
                idxs = np.linspace(0, len(eps) - 1, 30, dtype=int)
                eps = [eps[i] for i in idxs]
            rows = []
            for ep in eps:
                S20, _ = cov_with_snr(ep, snr_db=20.0)
                rows.append(gaussian_o_information(S20, in_bits=True))
            vals_by_st[st] = rows
            subj_res[st] = {
                "n": len(rows),
                "rho_syn_mean": float(np.mean([r["rho_syn"] for r in rows])),
                "rho_syn_std": float(np.std([r["rho_syn"] for r in rows], ddof=1)),
                "Omega_mean": float(np.mean([r["Omega"] for r in rows])),
                "DTC_mean": float(np.mean([r["DTC"] for r in rows])),
            }
        u_stat, p_val = stats.mannwhitneyu(
            [r["rho_syn"] for r in vals_by_st["Awake"]],
            [r["rho_syn"] for r in vals_by_st["Deep_NREM"]],
            alternative="two-sided",
        )
        subj_res["Awake_vs_Deep_p"] = float(p_val)
        per_subject[subj] = subj_res

        if subj == "n5":
            # Surrogate control on n5 Awake epochs
            eps_sur = awake_eps[:30]
            real_rows, surr_rows = [], []
            for ep in eps_sur:
                Sr, _ = cov_with_snr(ep, snr_db=20.0)
                real_rows.append(gaussian_o_information(Sr, in_bits=True))
                ep_s = _fft_phase_shuffle(ep, rng)
                Ss, _ = cov_with_snr(ep_s, snr_db=20.0)
                surr_rows.append(gaussian_o_information(Ss, in_bits=True))
            n5_surrogate = {
                "n": len(real_rows),
                "real_Awake": {
                    "S_info_mean": float(np.mean([r["S_info"] for r in real_rows])),
                    "DTC_mean": float(np.mean([r["DTC"] for r in real_rows])),
                    "rho_syn_mean": float(np.mean([r["rho_syn"] for r in real_rows])),
                },
                "fft_phase_shuffled": {
                    "S_info_mean": float(np.mean([r["S_info"] for r in surr_rows])),
                    "DTC_mean": float(np.mean([r["DTC"] for r in surr_rows])),
                    "rho_syn_mean": float(np.mean([r["rho_syn"] for r in surr_rows])),
                },
            }

            # Filter sensitivity: 1-30 Hz on n5
            raw_1_30 = raw.copy().filter(1.0, 30.0, verbose=False).resample(128.0, verbose=False)
            d_130 = raw_1_30.get_data().T
            for st in ("Awake", "Deep_NREM"):
                eps2 = []
                for off, st2 in parsed:
                    if st2 != st:
                        continue
                    i0 = int(round(off * fs))
                    i1 = i0 + ep_len
                    if i1 <= d_130.shape[0] and np.max(np.abs(d_130[i0:i1])) * 1e6 <= 500.0:
                        eps2.append(d_130[i0:i1])
                if len(eps2) > 30:
                    idxs = np.linspace(0, len(eps2) - 1, 30, dtype=int)
                    eps2 = [eps2[i] for i in idxs]
                rows2 = [gaussian_o_information(cov_with_snr(ep, snr_db=20.0)[0], in_bits=True) for ep in eps2]
                n5_filter_sens[st] = {
                    "rho_syn_mean": float(np.mean([r["rho_syn"] for r in rows2])),
                    "Omega_mean": float(np.mean([r["Omega"] for r in rows2])),
                }

    return {
        "per_subject_awake_vs_deep": per_subject,
        "n5_filter_1_30Hz": n5_filter_sens,
        "n5_phase_shuffled_surrogate": n5_surrogate,
    }


def main() -> None:
    print("=== Part A1: Mathematical & Cleanliness Audit ===")
    a1 = audit_a1_identities()
    print("A1 passed:", a1["passed"], "checked:", a1["records_checked"], "violations:", len(a1["identity_violations"]))

    print("=== Part A3: Copula Rank Consistency ===")
    a3 = audit_a3_copula_consistency()

    # Extract representations needed for A2, A4, Ablation 1, Ablation 2
    tok_g = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok_g.pad_token_id = tok_g.eos_token_id
    corp_g = load_llm_corpora(tok_g, n_seqs=64, seq_len=128)
    m_g = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float16).cuda().eval()
    acts_g, _ = extract_activations_and_heads(m_g, "gpt2", corp_g["complex"], batch_size=16, capture_heads=False)
    gpt2_l5 = acts_g[5]
    del m_g, acts_g
    gc.collect()
    torch.cuda.empty_cache()

    tok_q = AutoTokenizer.from_pretrained("data/models/Qwen3.5-0.8B", local_files_only=True)
    corp_q = load_llm_corpora(tok_q, n_seqs=64, seq_len=128)
    m_q = Qwen3_5ForConditionalGeneration.from_pretrained(
        "data/models/Qwen3.5-0.8B", dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    acts_q, _ = extract_activations_and_heads(m_q, "qwen35_08b", corp_q["complex"], batch_size=16, capture_heads=False)
    qwen_l11, qwen_l12 = acts_q[11], acts_q[12]
    del m_q, acts_q
    gc.collect()
    torch.cuda.empty_cache()

    # Synthetic hierarchical & FP-artifact + 64-ch EEG S001 R01
    rng = np.random.default_rng(2026)
    T = 8192
    macros = []
    for _ in range(4):
        u1, u2, u3 = rng.normal(size=T), rng.normal(size=T), rng.normal(size=T)
        u4 = (u1 + u2 + u3) / np.sqrt(3.0) + 0.15 * rng.normal(size=T)
        macros.extend([u1, u2, u3, u4])
    M = np.column_stack(macros)
    X_hier = np.hstack([M[:, [j]] + 0.25 * rng.normal(size=(T, 4)) for j in range(16)])

    art_cols = []
    for _ in range(16):
        u1, u2, u3 = rng.normal(size=T), rng.normal(size=T), rng.normal(size=T)
        u4 = (u1 + u2 + u3) / np.sqrt(3.0) + 1e-5 * rng.normal(size=T)
        art_cols.extend([u1, u2, u3, u4])
    X_art = np.column_stack(art_cols)

    mne.set_log_level("WARNING")
    p_eeg = mne.datasets.eegbci.load_data(1, [1], path="data/eeg/eegmmidb", update_path=False, verbose=False)[0]
    raw_eeg = mne.io.read_raw_edf(p_eeg, preload=True, verbose=False)
    mne.datasets.eegbci.standardize(raw_eeg)
    raw_eeg.pick("eeg").notch_filter(60.0, verbose=False).filter(0.5, 40.0, verbose=False)
    X_eeg64 = raw_eeg.get_data().T

    print("=== Part A2 & A4: T/D Convergence, Ledoit-Wolf, & RG Degeneracy Audit ===")
    a2 = audit_a2_sample_convergence_and_lw(gpt2_l5)
    a4 = audit_a4_rg_threshold_sensitivity(gpt2_l5, qwen_l11, qwen_l12)

    print("=== Ablation 1: RG Pairing Strategy Necessity ===")
    abl1 = ablation_1_rg_pairing(
        {
            "synthetic_hierarchical": X_hier,
            "gpt2_L5": gpt2_l5,
            "qwen35_L11_full": qwen_l11,
            "qwen35_L12_deltanet": qwen_l12,
            "human_eeg_64ch": X_eeg64,
        }
    )

    print("=== Ablation 2: SNR Alignment & Split-Half Stability ===")
    abl2 = ablation_2_snr_stability(
        {
            "synthetic_fp_artifact": X_art,
            "gpt2_L5": gpt2_l5,
            "qwen35_L11_full": qwen_l11,
            "human_eeg_64ch": X_eeg64,
        }
    )

    print("=== Ablation 3: GPT-2 Quantization Group-Size & Selective Layer-Group W2 Causal Ablation ===")
    abl3 = ablation_3_gpt2_quant_causal(corp_g)

    print("=== Ablation 4: CAP Sleep Per-Subject, Filter Sensitivity & Surrogate Control ===")
    abl4 = ablation_4_eeg_robustness()

    payload = {
        "audit": {
            "a1_identities": a1,
            "a2_sample_convergence_lw": a2,
            "a3_copula_consistency": a3,
            "a4_rg_threshold_audit": a4,
        },
        "ablations": {
            "ablation1_rg_pairing": abl1,
            "ablation2_snr_stability": abl2,
            "ablation3_gpt2_quant_causal": abl3,
            "ablation4_eeg_robustness": abl4,
        },
    }
    out_path = Path("results/exp4_audit_ablations.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
