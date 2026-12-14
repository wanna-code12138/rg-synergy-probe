"""Experiment 2: Open-Source LLM Synergy Probes (GPT-2 124M & Qwen3.5-0.8B Hybrid).

2A: Layer-wise Synergy Profiles (Trained vs Random-Init; Simple vs Complex; DeltaNet vs Full-Attn; Heads)
2B: Multi-Scale Correlation-RG Flow vs 5-Seed Random-Pairing Null + KSG Nonlinear Spot-Check
2C: SNR Noise-Injection Probe (Floating-Point Near-Collinearity Artifacts vs Macroscopic Synergy)
2D: Multi-Bit Weight & Activation Quantization Collapse (FP/BF16 -> W8 -> W6 -> W4 -> W3 -> W2)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3_5ForConditionalGeneration,
)

from src.data_utils import load_llm_corpora
from src.info_theory import (
    block_gaussian_o_information,
    cov_with_snr,
    gaussian_copula_transform,
    gaussian_o_information,
    ksg_o_information,
)
from src.probes import (
    apply_weight_quantization,
    snapshot_linear_weights,
    uniform_quantize_array,
)
from src.rg import run_bialek_rg_flow, run_block_partition_rg_flow


def _get_layers_and_types(model: nn.Module, model_key: str) -> tuple[nn.ModuleList, list[str]]:
    if model_key == "gpt2":
        layers = model.transformer.h
        return layers, ["full_attention"] * len(layers)
    layers = model.model.language_model.layers
    cfg_types = getattr(model.config.text_config, "layer_types", None)
    if cfg_types and len(cfg_types) == len(layers):
        return layers, list(cfg_types)
    ltypes = ["full_attention" if hasattr(lyr, "self_attn") else "linear_attention" for lyr in layers]
    return layers, ltypes


def _get_head_spec(layer: nn.Module, model_key: str, model_cfg: Any) -> tuple[nn.Module, list[int]]:
    if model_key == "gpt2":
        n_heads = int(model_cfg.n_head)
        hdim = int(model_cfg.n_embd // n_heads)
        return layer.attn.c_proj, [hdim] * n_heads
    if hasattr(layer, "self_attn"):
        proj = layer.self_attn.o_proj
        n_heads = int(model_cfg.text_config.num_attention_heads)
        hdim = int(proj.in_features // n_heads)
        return proj, [hdim] * n_heads
    proj = layer.linear_attn.out_proj
    n_heads = int(model_cfg.text_config.linear_num_value_heads)
    hdim = int(proj.in_features // n_heads)
    return proj, [hdim] * n_heads


@torch.no_grad()
def extract_activations_and_heads(
    model: nn.Module,
    model_key: str,
    input_ids: torch.Tensor,
    batch_size: int = 16,
    capture_heads: bool = True,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, list[int]]] | None]:
    """Run batched forward pass and return float64 CPU hidden states & head-input tensors per layer."""
    layers, _ = _get_layers_and_types(model, model_key)
    n_layers = len(layers)
    device = next(model.parameters()).device

    layer_bufs: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    head_bufs: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    head_specs: list[list[int]] = []
    handles = []

    if capture_heads:
        for idx, lyr in enumerate(layers):
            proj_mod, b_sizes = _get_head_spec(lyr, model_key, model.config)
            head_specs.append(b_sizes)

            def _make_hook(l_idx: int):
                def _hook(_mod, args):
                    x = args[0].detach()
                    head_bufs[l_idx].append(x.reshape(-1, x.shape[-1]).float().cpu().numpy())

                return _hook

            handles.append(proj_mod.register_forward_pre_hook(_make_hook(idx)))

    try:
        for i in range(0, input_ids.shape[0], batch_size):
            batch = input_ids[i : i + batch_size].to(device)
            out = model(input_ids=batch, use_cache=False, output_hidden_states=True)
            # hidden_states[0] is embedding output; hidden_states[1..L] are layer outputs
            for l_idx in range(n_layers):
                hs = out.hidden_states[l_idx + 1].detach()
                layer_bufs[l_idx].append(hs.reshape(-1, hs.shape[-1]).float().cpu().numpy())
    finally:
        for h in handles:
            h.remove()

    layer_acts = [np.concatenate(buf, axis=0).astype(np.float64) for buf in layer_bufs]
    if not capture_heads:
        return layer_acts, None
    head_acts = [
        (np.concatenate(head_bufs[i], axis=0).astype(np.float64), head_specs[i])
        for i in range(n_layers)
    ]
    return layer_acts, head_acts


@torch.no_grad()
def eval_perplexity_and_acc(
    model: nn.Module,
    input_ids: torch.Tensor,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute token-level cross-entropy loss, perplexity, and next-token top-1 accuracy."""
    device = next(model.parameters()).device
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for i in range(0, input_ids.shape[0], batch_size):
        batch = input_ids[i : i + batch_size].to(device)
        out = model(input_ids=batch, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = batch[:, 1:]
        total_loss += float(loss_fn(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
        preds = logits.argmax(dim=-1)
        total_correct += int((preds == targets).sum().item())
        total_tokens += int(targets.numel())

    mean_nll = total_loss / float(total_tokens)
    ppl = float(math.exp(min(mean_nll, 50.0)))
    acc = float(total_correct / float(total_tokens))
    return {"nll": mean_nll, "ppl": ppl, "top1_acc": acc, "n_tokens": total_tokens}


def _analyze_layer(
    X: np.ndarray,
    layer_idx: int,
    layer_type: str,
    snr_db: float = 20.0,
    head_tuple: tuple[np.ndarray, list[int]] | None = None,
    include_copula: bool = True,
    include_block_rg: bool = True,
) -> dict[str, Any]:
    S_mic, _ = cov_with_snr(X, snr_db=snr_db)
    micro = gaussian_o_information(S_mic, in_bits=True)
    bialek = run_bialek_rg_flow(X, snr_db=snr_db, min_nodes=4, mode="max_abs_corr", in_bits=True)

    entry: dict[str, Any] = {
        "layer": int(layer_idx),
        "layer_type": layer_type,
        "micro": micro,
        "bialek_rg": bialek["summary"],
    }
    if include_copula:
        S_cop, _ = cov_with_snr(gaussian_copula_transform(X), snr_db=snr_db)
        entry["micro_copula"] = gaussian_o_information(S_cop, in_bits=True)
    if include_block_rg:
        blk = run_block_partition_rg_flow(X, snr_db=snr_db, min_blocks=4, mode="max_abs_corr", in_bits=True)
        entry["block_rg"] = blk["summary"]
    if head_tuple is not None:
        H_arr, b_sizes = head_tuple
        S_h, _ = cov_with_snr(H_arr, snr_db=snr_db)
        entry["heads"] = block_gaussian_o_information(S_h, b_sizes, in_bits=True)
    return entry


def _run_detailed_rg_and_ksg(
    X: np.ndarray,
    snr_db: float = 20.0,
    n_null_seeds: int = 5,
    ksg_subsample: int = 2048,
) -> dict[str, Any]:
    bialek = run_bialek_rg_flow(X, snr_db=snr_db, min_nodes=4, mode="max_abs_corr", in_bits=True)
    block = run_block_partition_rg_flow(X, snr_db=snr_db, min_blocks=4, mode="max_abs_corr", in_bits=True)

    null_flows = [
        run_bialek_rg_flow(
            X, snr_db=snr_db, min_nodes=4, mode="random", in_bits=True, rng=np.random.default_rng(500 + s)
        )["flow"]
        for s in range(n_null_seeds)
    ]
    n_scales = len(null_flows[0])
    keys = ["TC", "DTC", "Omega", "S_info", "rho_syn", "omega_norm", "omega_per_node"]
    null_agg = []
    for sc in range(n_scales):
        row: dict[str, Any] = {
            "scale_k": int(null_flows[0][sc]["scale_k"]),
            "N_k": int(null_flows[0][sc]["N_k"]),
            "norm_scale": float(null_flows[0][sc]["norm_scale"]),
        }
        for k in keys:
            vals = [float(null_flows[s][sc][k]) for s in range(n_null_seeds)]
            row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        null_agg.append(row)

    # Coarsen manually down to <= 8 macro-nodes for KSG nonlinear spot-check
    from src.rg import bialek_sum_rg_step

    X_coarse = X.copy()
    while X_coarse.shape[1] > 8:
        X_coarse, _ = bialek_sum_rg_step(X_coarse, mode="max_abs_corr")
    X_sub = X_coarse[:ksg_subsample]
    S_sub, _ = cov_with_snr(X_sub, snr_db=snr_db)
    S_sub_cop, _ = cov_with_snr(gaussian_copula_transform(X_sub), snr_db=snr_db)
    ksg_check = {
        "N_macro": int(X_sub.shape[1]),
        "T_subsample": int(X_sub.shape[0]),
        "gaussian": gaussian_o_information(S_sub, in_bits=True),
        "copula": gaussian_o_information(S_sub_cop, in_bits=True),
        "ksg_knn": ksg_o_information(X_sub, k=5, in_bits=True, seed=0),
    }

    return {
        "bialek_sum_rg": bialek["flow"],
        "block_partition_rg": block["flow"],
        "random_pairing_null": null_agg,
        "ksg_macro_spot_check": ksg_check,
    }


def _deltanet_vs_full_attn_stats(layer_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    lin = [r for r in layer_rows if r["layer_type"] == "linear_attention"]
    ful = [r for r in layer_rows if r["layer_type"] == "full_attention"]
    if not lin or not ful:
        return None
    out: dict[str, Any] = {"n_linear": len(lin), "n_full": len(ful), "comparisons": {}}
    metrics = [
        ("micro_rho_syn", lambda r: r["micro"]["rho_syn"]),
        ("bialek_rho_syn_peak", lambda r: r["bialek_rg"]["rho_syn_peak"]),
        ("block_rho_syn_peak", lambda r: r["block_rg"]["rho_syn_peak"]),
        ("head_rho_syn", lambda r: r["heads"]["rho_syn"]),
        ("micro_omega_per_node", lambda r: r["micro"]["omega_per_node"]),
    ]
    for name, fn in metrics:
        vl = [float(fn(r)) for r in lin]
        vf = [float(fn(r)) for r in ful]
        u_stat, p_val = stats.mannwhitneyu(vl, vf, alternative="two-sided")
        out["comparisons"][name] = {
            "linear_mean": float(np.mean(vl)),
            "linear_std": float(np.std(vl, ddof=1)),
            "full_mean": float(np.mean(vf)),
            "full_std": float(np.std(vf, ddof=1)),
            "u_stat": float(u_stat),
            "p_value": float(p_val),
        }
    return out


def run_model_suite(model_key: str, model_id: str, dtype: torch.dtype) -> dict[str, Any]:
    print(f"\n==================== Running Exp 2 for {model_key} ({model_id}) ====================")
    t_start = time.time()
    is_local = Path(model_id).exists()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=is_local)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    corpora = load_llm_corpora(tok, n_seqs=64, seq_len=128)
    print(f"[{model_key}] Corpora packed:", {k: tuple(v.shape) for k, v in corpora.items()})

    if model_key == "gpt2":
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).cuda().eval()
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, local_files_only=is_local
        ).cuda().eval()

    layers, layer_types = _get_layers_and_types(model, model_key)
    n_layers = len(layers)
    batch_size = 16

    # Exp 2A: Trained Simple & Complex
    print(f"[{model_key}] Exp 2A: Extracting trained activations (simple & complex)...")
    acts_simple, heads_simple = extract_activations_and_heads(model, model_key, corpora["simple"], batch_size=batch_size)
    acts_complex, heads_complex = extract_activations_and_heads(model, model_key, corpora["complex"], batch_size=batch_size)

    trained_simple_rows = [
        _analyze_layer(acts_simple[i], i, layer_types[i], snr_db=20.0, head_tuple=heads_simple[i])
        for i in range(n_layers)
    ]
    trained_complex_rows = [
        _analyze_layer(acts_complex[i], i, layer_types[i], snr_db=20.0, head_tuple=heads_complex[i])
        for i in range(n_layers)
    ]

    # SNR sensitivity check (15 dB & 30 dB) on trained_complex
    snr_sensitivity = {}
    for snr_chk in (15.0, 30.0):
        snr_sensitivity[f"{int(snr_chk)}dB"] = [
            _analyze_layer(
                acts_complex[i], i, layer_types[i], snr_db=snr_chk, head_tuple=None, include_copula=False, include_block_rg=False
            )
            for i in range(n_layers)
        ]

    # Exp 2B: Detailed multi-scale RG flow + KSG on representative trained layers
    rep_layers = [0, 5, 11] if model_key == "gpt2" else [0, 11, 12, 23]
    mid_layer = 5 if model_key == "gpt2" else 11
    print(f"[{model_key}] Exp 2B: Detailed RG flow & KSG spot-check on layers {rep_layers}...")
    detailed_rg = {
        f"trained_L{l}": _run_detailed_rg_and_ksg(acts_complex[l], snr_db=20.0)
        for l in rep_layers
    }

    # Exp 2C: SNR probe on Early, Mid, Late layers (Trained)
    snr_grid = [None, 50.0, 40.0, 30.0, 20.0, 15.0, 10.0, 5.0, 0.0]
    snr_probe_layers = [0, mid_layer, n_layers - 1]
    snr_probe: dict[str, list[dict[str, Any]]] = {}
    for l in snr_probe_layers:
        rows = []
        for snr_v in snr_grid:
            S_v, _ = cov_with_snr(acts_complex[l], snr_db=snr_v, ridge=1e-7)
            rows.append({"snr_db": snr_v, "metrics": gaussian_o_information(S_v, in_bits=True)})
        snr_probe[f"trained_L{l}"] = rows

    # Exp 2D: Multi-Bit Weight Quantization Collapse Sweep
    print(f"[{model_key}] Exp 2D: Quantization collapse sweep [16, 8, 6, 4, 3, 2]...")
    orig_weights = snapshot_linear_weights(model)
    bit_grid = [16, 8, 6, 4, 3, 2]
    quant_sweep: list[dict[str, Any]] = []
    # Use 48 seqs (6144 tokens = 6 * D) for fast quantization activation extraction
    q_act_tokens = corpora["ppl_gsm8k"][:48]

    for b in bit_grid:
        apply_weight_quantization(model, orig_weights, num_bits=b, group_size=64)
        ev_wiki = eval_perplexity_and_acc(model, corpora["ppl_wiki"], batch_size=batch_size)
        ev_gsm = eval_perplexity_and_acc(model, corpora["ppl_gsm8k"], batch_size=batch_size)
        q_acts, _ = extract_activations_and_heads(
            model, model_key, q_act_tokens, batch_size=batch_size, capture_heads=False
        )
        q_layers = [
            _analyze_layer(
                q_acts[i],
                i,
                layer_types[i],
                snr_db=20.0,
                head_tuple=None,
                include_copula=False,
                include_block_rg=False,
            )
            for i in range(n_layers)
        ]
        mid_indices = list(range(n_layers // 3, (2 * n_layers) // 3))
        mid_mean_rho = float(np.mean([q_layers[i]["micro"]["rho_syn"] for i in mid_indices]))
        mid_mean_peak = float(np.mean([q_layers[i]["bialek_rg"]["rho_syn_peak"] for i in mid_indices]))
        mid_mean_tc = float(np.mean([q_layers[i]["micro"]["TC"] for i in mid_indices]))
        mid_mean_dtc = float(np.mean([q_layers[i]["micro"]["DTC"] for i in mid_indices]))
        print(
            f"  [{model_key}] W{b}: wiki_ppl={ev_wiki['ppl']:.2f}, gsm_ppl={ev_gsm['ppl']:.2f}, "
            f"mid_rho={mid_mean_rho:.4f}, mid_peak={mid_mean_peak:.4f}, TC={mid_mean_tc:.1f}, DTC={mid_mean_dtc:.1f}"
        )
        quant_sweep.append(
            {
                "bits": b,
                "eval_wiki": ev_wiki,
                "eval_gsm8k": ev_gsm,
                "mid_third_summary": {
                    "rho_syn_micro": mid_mean_rho,
                    "rho_syn_peak": mid_mean_peak,
                    "TC": mid_mean_tc,
                    "DTC": mid_mean_dtc,
                    "Omega": mid_mean_tc - mid_mean_dtc,
                },
                "mid_layer": q_layers[mid_layer],
                "layers": q_layers,
            }
        )

    # Restore FP/BF16 and run activation-only quantization probe on mid_layer
    apply_weight_quantization(model, orig_weights, num_bits=16, group_size=64)
    act_quant_sweep = []
    for b in bit_grid:
        q_arr = uniform_quantize_array(acts_complex[mid_layer], num_bits=b, group_size=64)
        S_raw, _ = cov_with_snr(q_arr, snr_db=None, ridge=1e-7)
        S_20, _ = cov_with_snr(q_arr, snr_db=20.0)
        act_quant_sweep.append(
            {
                "bits": b,
                "layer": mid_layer,
                "raw_ridge1e7": gaussian_o_information(S_raw, in_bits=True),
                "snr_20db": gaussian_o_information(S_20, in_bits=True),
            }
        )

    cfg = model.config
    del orig_weights, model, acts_simple, heads_simple, heads_complex
    gc.collect()
    torch.cuda.empty_cache()

    # Random-Init Control Model
    print(f"[{model_key}] Building Random-Init control (seed=42)...")
    torch.manual_seed(42)
    if model_key == "gpt2":
        rand_model = AutoModelForCausalLM.from_config(cfg).to(dtype).cuda().eval()
    else:
        rand_model = Qwen3_5ForConditionalGeneration(cfg).to(dtype).cuda().eval()

    rand_acts, rand_heads = extract_activations_and_heads(rand_model, model_key, corpora["complex"], batch_size=batch_size)
    random_complex_rows = [
        _analyze_layer(rand_acts[i], i, layer_types[i], snr_db=20.0, head_tuple=rand_heads[i])
        for i in range(n_layers)
    ]
    detailed_rg[f"random_L{mid_layer}"] = _run_detailed_rg_and_ksg(rand_acts[mid_layer], snr_db=20.0)

    rand_snr_rows = []
    for snr_v in snr_grid:
        S_v, _ = cov_with_snr(rand_acts[mid_layer], snr_db=snr_v, ridge=1e-7)
        rand_snr_rows.append({"snr_db": snr_v, "metrics": gaussian_o_information(S_v, in_bits=True)})
    snr_probe[f"random_L{mid_layer}"] = rand_snr_rows

    del rand_model, rand_acts, rand_heads, acts_complex
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[{model_key}] Finished in {time.time() - t_start:.1f}s")
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "hidden_size": int(cfg.n_embd if model_key == "gpt2" else cfg.text_config.hidden_size),
        "layer_types": layer_types,
        "rep_layers": rep_layers,
        "mid_layer": mid_layer,
        "layer_profiles": {
            "trained_simple": trained_simple_rows,
            "trained_complex": trained_complex_rows,
            "random_complex": random_complex_rows,
        },
        "snr_sensitivity_complex": snr_sensitivity,
        "architecture_comparison": {
            "trained_complex": _deltanet_vs_full_attn_stats(trained_complex_rows),
            "trained_simple": _deltanet_vs_full_attn_stats(trained_simple_rows),
        },
        "detailed_rg_flows": detailed_rg,
        "snr_probe": snr_probe,
        "quantization_sweep": quant_sweep,
        "activation_quant_sweep": act_quant_sweep,
    }


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_gpt2 = run_model_suite("gpt2", "openai-community/gpt2", torch.float16)
    res_qwen = run_model_suite("qwen35_08b", "data/models/Qwen3.5-0.8B", torch.bfloat16)
    payload = {
        "config": {"snr_db": 20.0, "n_seqs": 64, "seq_len": 128, "group_size": 64},
        "models": {"gpt2": res_gpt2, "qwen35_08b": res_qwen},
    }
    out_path = out_dir / "exp2_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
