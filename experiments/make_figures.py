"""Generate all 8 publication-quality figures (300 DPI PNG + PDF) from Exp 1-4 JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

OUT_DIR = Path("figures")


def _save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png/.pdf")


def fig1_exp1_synthetic(e1: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # (a) Hierarchical RG flow (64 -> 4)
    ax = axes[0]
    for key, label, color, marker, ls in [
        ("bialek_sum_rg", "Bialek Sum-RG", "#1f77b4", "o", "-"),
        ("block_partition_rg", "Block-Partition RG", "#2ca02c", "s", "-"),
        ("random_pairing_rg", "Random-Pairing Null", "#7f7f7f", "^", "--"),
    ]:
        flow = e1["hierarchical_rg"][key]["flow"]
        ks = [r["scale_k"] for r in flow]
        ns = [r["N_k"] for r in flow]
        mu = [r["rho_syn"]["mean"] for r in flow]
        sd = [r["rho_syn"]["std"] for r in flow]
        ax.errorbar(ks, mu, yerr=sd, label=label, color=color, marker=marker, linestyle=ls, linewidth=2, capsize=3)
    ax.axvline(2, color="#d62728", linestyle=":", linewidth=1.6, label="Ground-truth scale k*=2 (N=16)")
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xticks([r["scale_k"] for r in e1["hierarchical_rg"]["bialek_sum_rg"]["flow"]])
    ax.set_xticklabels([f"k={r['scale_k']}\n(N={r['N_k']})" for r in e1["hierarchical_rg"]["bialek_sum_rg"]["flow"]])
    ax.set_ylabel(r"Synergy Ratio $\rho_{\mathrm{syn}} = \mathrm{DTC}/(\mathrm{TC}+\mathrm{DTC})$")
    ax.set_title("(a) Hierarchical RG Scale Discovery (64 -> 4)")
    ax.legend(loc="lower right", frameon=True)

    # (b) SNR Probe: FP Artifact vs Macroscopic Synergy
    ax = axes[1]
    snr_labels = ["inf" if r["snr_db"] is None else f"{int(r['snr_db'])}" for r in e1["snr_probe"]["macro_synergy"]]
    xs = np.arange(len(snr_labels))
    for key, label, color, marker in [
        ("fp_artifact", "Near-Collinear FP Artifact (delta=1e-5)", "#d62728", "o"),
        ("macro_synergy", "True Macroscopic Synergy (delta=0.15)", "#1f77b4", "s"),
    ]:
        rows = e1["snr_probe"][key]
        mu = [-r["metrics"]["Omega"]["mean"] for r in rows]
        sd = [r["metrics"]["Omega"]["std"] for r in rows]
        ax.errorbar(xs, mu, yerr=sd, label=label, color=color, marker=marker, linewidth=2, capsize=3)
    ax.axvspan(3.5, 5.5, color="#2ca02c", alpha=0.12, label="SNR-aligned zone (15-20 dB)")
    ax.set_xticks(xs)
    ax.set_xticklabels(snr_labels)
    ax.set_xlabel("Injected SNR (dB)")
    ax.set_ylabel(r"Net Synergy $-\Omega$ (bits)")
    ax.set_title("(b) Floating-Point Artifact vs Macro Synergy")
    ax.legend(loc="upper right", frameon=True)

    # (c) Nonlinear Benchmark Comparison
    ax = axes[2]
    cases = ["binary_xor_discrete", "noisy_xor_continuous", "distorted_linear_synergy", "redundant_3var"]
    case_labels = ["Binary\nXOR", "Noisy\nXOR", "Sinh-Distorted\nSynergy", "Redundant\n3-Var"]
    ests = [("linear_gaussian", "Linear Gaussian", "#4c72b0"), ("gaussian_copula", "Gaussian Copula", "#55a868"), ("ksg_knn", "KSG k-NN", "#dd8452")]
    x = np.arange(len(cases))
    w = 0.25
    for idx, (ek, elabel, col) in enumerate(ests):
        vals = [e1["nonlinear_validation"][c][ek]["rho_syn"]["mean"] for c in cases]
        errs = [e1["nonlinear_validation"][c][ek]["rho_syn"]["std"] for c in cases]
        ax.bar(x + (idx - 1) * w, vals, width=w, yerr=errs, label=elabel, color=col, capsize=2, edgecolor="black", linewidth=0.5)
    # Mark exact discrete XOR truth
    ax.scatter([0], [e1["nonlinear_validation"]["binary_xor_discrete"]["discrete_exact"]["rho_syn"]["mean"]],
               color="black", marker="*", s=110, zorder=5, label="Exact Discrete Truth")
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(case_labels)
    ax.set_ylim(0.25, 0.78)
    ax.set_ylabel(r"Synergy Ratio $\rho_{\mathrm{syn}}$")
    ax.set_title("(c) Linear vs Copula vs Nonlinear KSG")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    _save(fig, "fig1_exp1_synthetic_validation")


def fig2_exp2_layer_profiles(e2: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    models = [("gpt2", "GPT-2 (124M, Pure Softmax, D=768)"), ("qwen35_08b", "Qwen3.5-0.8B (Hybrid DeltaNet + Full-Attn, D=1024)")]

    for col_idx, (mkey, mtitle) in enumerate(models):
        md = e2["models"][mkey]
        layers = np.arange(md["n_layers"])
        ltypes = md["layer_types"]

        # Top row: Bialek RG Peak & Micro rho_syn
        ax_top = axes[0, col_idx]
        for var, label, color, ls in [
            ("trained_complex", "Trained (GSM8K) RG-Peak", "#1f77b4", "-"),
            ("trained_simple", "Trained (WikiText) RG-Peak", "#2ca02c", "-"),
            ("random_complex", "Random-Init RG-Peak", "#7f7f7f", "--"),
        ]:
            rows = md["layer_profiles"][var]
            ax_top.plot(layers, [r["bialek_rg"]["rho_syn_peak"] for r in rows], label=label, color=color, linestyle=ls, marker="o", markersize=4, linewidth=1.8)
        ax_top.plot(layers, [r["micro"]["rho_syn"] for r in md["layer_profiles"]["trained_complex"]],
                    label="Trained (GSM8K) Micro (k=0)", color="#1f77b4", linestyle=":", marker=".", linewidth=1.5)

        if mkey == "qwen35_08b":
            full_idx = [i for i, t in enumerate(ltypes) if t == "full_attention"]
            for fi in full_idx:
                ax_top.axvline(fi, color="#ff7f0e", alpha=0.22, linewidth=6)
            ax_top.plot([], [], color="#ff7f0e", alpha=0.35, linewidth=6, label="Full-Attention layers (3,7,11,15,19,23)")

        ax_top.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.5)
        ax_top.set_title(mtitle)
        ax_top.set_xlabel("Layer Index")
        ax_top.set_ylabel(r"Synergy Ratio $\rho_{\mathrm{syn}}$")
        ax_top.legend(loc="best", fontsize=7.8, frameon=True)

        # Bottom row: DTC & S_info per node (Trained vs Random-Init)
        ax_bot = axes[1, col_idx]
        for var, label, color, ls in [
            ("trained_complex", "Trained (GSM8K) DTC (bits)", "#d62728", "-"),
            ("trained_simple", "Trained (WikiText) DTC (bits)", "#ff7f0e", "-."),
            ("random_complex", "Random-Init DTC (bits)", "#7f7f7f", "--"),
        ]:
            rows = md["layer_profiles"][var]
            ax_bot.plot(layers, [r["micro"]["DTC"] for r in rows], label=label, color=color, linestyle=ls, marker="s", markersize=4, linewidth=1.8)
        if mkey == "qwen35_08b":
            for fi in [i for i, t in enumerate(ltypes) if t == "full_attention"]:
                ax_bot.axvline(fi, color="#ff7f0e", alpha=0.22, linewidth=6)
        ax_bot.set_xlabel("Layer Index")
        ax_bot.set_ylabel("Dual Total Correlation DTC (bits)")
        ax_bot.set_title(f"{mkey.upper()}: Layer-Wise Shared Synergistic Information (DTC)")
        ax_bot.legend(loc="best", fontsize=8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig2_exp2_layer_profiles")


def fig3_exp2_rg_and_heads(e2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # (a) GPT-2 L5 & Qwen3.5 L11/L12 Bialek RG S_info retention vs Random Null
    ax = axes[0]
    for mkey, lkey, label, col in [
        ("gpt2", "trained_L5", "GPT-2 L5 (Softmax)", "#1f77b4"),
        ("qwen35_08b", "trained_L11", "Qwen3.5 L11 (Full-Attn)", "#ff7f0e"),
        ("qwen35_08b", "trained_L12", "Qwen3.5 L12 (DeltaNet)", "#2ca02c"),
    ]:
        det = e2["models"][mkey]["detailed_rg_flows"][lkey]
        rg = det["bialek_sum_rg"]
        nl = det["random_pairing_null"]
        x = [r["norm_scale"] for r in rg]
        s_rg = [r["S_info"] for r in rg]
        s_nl = [r["S_info"]["mean"] for r in nl]
        ax.semilogy(x, s_rg, color=col, marker="o", linewidth=2, label=f"{label} RG")
        ax.semilogy(x, s_nl, color=col, marker="^", linestyle="--", alpha=0.65, linewidth=1.4, label=f"{label} Null")
    ax.set_xlabel("Normalized RG Scale k / log2(D)")
    ax.set_ylabel("Total Integration S_info (bits, log scale)")
    ax.set_title("(a) Correlation-RG Macro-Information Retention")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    # (b) GPT-2 Head-level Block-Gaussian O-info across layers
    ax = axes[1]
    md = e2["models"]["gpt2"]
    ls = np.arange(md["n_layers"])
    ax.plot(ls, [r["heads"]["rho_syn"] for r in md["layer_profiles"]["trained_complex"]],
            color="#1f77b4", marker="o", linewidth=2, label="Trained (GSM8K)")
    ax.plot(ls, [r["heads"]["rho_syn"] for r in md["layer_profiles"]["trained_simple"]],
            color="#2ca02c", marker="s", linewidth=1.8, label="Trained (WikiText)")
    ax.plot(ls, [r["heads"]["rho_syn"] for r in md["layer_profiles"]["random_complex"]],
            color="#7f7f7f", marker="^", linestyle="--", linewidth=1.8, label="Random-Init")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel(r"Head-Level Synergy Ratio $\rho_{\mathrm{syn}}$")
    ax.set_title("(b) GPT-2 (12 Heads x 64d): Trained vs Random")
    ax.legend(loc="best", frameon=True)

    # (c) Qwen3.5-0.8B Head-level Block-Gaussian O-info: Gated DeltaNet vs Full Attention
    ax = axes[2]
    mq = e2["models"]["qwen35_08b"]
    rows_q = mq["layer_profiles"]["trained_complex"]
    ls_q = np.arange(mq["n_layers"])
    rhos_q = [r["heads"]["rho_syn"] for r in rows_q]
    ltypes_q = mq["layer_types"]
    lin_idx = [i for i, t in enumerate(ltypes_q) if t == "linear_attention"]
    ful_idx = [i for i, t in enumerate(ltypes_q) if t == "full_attention"]
    ax.plot(ls_q, rhos_q, color="#bbbbbb", linewidth=1.2, zorder=1)
    ax.scatter(lin_idx, [rhos_q[i] for i in lin_idx], color="#2ca02c", s=45, zorder=3, label="Gated DeltaNet (16 heads, mean=0.404)")
    ax.scatter(ful_idx, [rhos_q[i] for i in ful_idx], color="#d62728", marker="D", s=55, zorder=4, label="Full Softmax Attn (8 heads, mean=0.376)")
    ax.axhline(np.mean([rhos_q[i] for i in lin_idx]), color="#2ca02c", linestyle="--", alpha=0.6)
    ax.axhline(np.mean([rhos_q[i] for i in ful_idx]), color="#d62728", linestyle="--", alpha=0.6)
    p_val = mq["architecture_comparison"]["trained_complex"]["comparisons"]["head_rho_syn"]["p_value"]
    ax.text(0.04, 0.08, f"Mann-Whitney p = {p_val:.4f}", transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    ax.set_xlabel("Layer Index")
    ax.set_ylabel(r"Head-Level Synergy Ratio $\rho_{\mathrm{syn}}$")
    ax.set_title("(c) Qwen3.5-0.8B: DeltaNet vs Full-Attn Heads")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig3_exp2_rg_flow_and_heads")


def fig4_exp2_snr_probe(e2: dict, e3: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    gpt_rows = e2["models"]["gpt2"]["snr_probe"]["trained_L5"]
    qwen_rows = e2["models"]["qwen35_08b"]["snr_probe"]["trained_L11"]
    qwen_rnd = e2["models"]["qwen35_08b"]["snr_probe"]["random_L11"]
    eeg_rows = e3["exp3b_eegbci_64ch"]["snr_sweep_eyes_open"]

    labels = ["inf" if r["snr_db"] is None else f"{int(r['snr_db'])}" for r in gpt_rows]
    xs = np.arange(len(labels))

    ax = axes[0]
    for rows, lbl, col, mk, ls in [
        (gpt_rows, "GPT-2 Trained L5 (D=768)", "#1f77b4", "o", "-"),
        (qwen_rows, "Qwen3.5 Trained L11 (D=1024)", "#ff7f0e", "s", "-"),
        (qwen_rnd, "Qwen3.5 Random-Init L11 (D=1024)", "#7f7f7f", "^", "--"),
        (eeg_rows, "Human 64ch EEG (Eyes Open, D=64)", "#2ca02c", "D", "-"),
    ]:
        vals = [r["metrics"]["DTC"]["mean"] if isinstance(r["metrics"]["DTC"], dict) else r["metrics"]["DTC"] for r in rows]
        ax.plot(xs, vals, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2)
    ax.axvspan(3.5, 5.5, color="#2ca02c", alpha=0.12, label="Aligned regime (15-20 dB)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Injected SNR (dB)")
    ax.set_ylabel("Dual Total Correlation DTC (bits)")
    ax.set_title("(a) Shared Synergistic Information Across SNR")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    ax = axes[1]
    for rows, lbl, col, mk, ls in [
        (gpt_rows, "GPT-2 Trained L5 (D=768)", "#1f77b4", "o", "-"),
        (qwen_rows, "Qwen3.5 Trained L11 (D=1024)", "#ff7f0e", "s", "-"),
        (qwen_rnd, "Qwen3.5 Random-Init L11 (D=1024)", "#7f7f7f", "^", "--"),
        (eeg_rows, "Human 64ch EEG (Eyes Open, D=64)", "#2ca02c", "D", "-"),
    ]:
        vals = [r["metrics"]["S_per_node"]["mean"] if isinstance(r["metrics"]["S_per_node"], dict) else r["metrics"]["S_per_node"] for r in rows]
        ax.plot(xs, vals, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2)
    ax.axvspan(3.5, 5.5, color="#2ca02c", alpha=0.12)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Injected SNR (dB)")
    ax.set_ylabel("Per-Node Integration S_info / N (bits/node)")
    ax.set_title("(b) Cross-Substrate Normalized Capacity vs SNR")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig4_exp2_snr_probe")


def fig5_exp2_quantization(e2: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    models = [("gpt2", "GPT-2 (124M)"), ("qwen35_08b", "Qwen3.5-0.8B")]

    for col_idx, (mkey, mtitle) in enumerate(models):
        qs = e2["models"][mkey]["quantization_sweep"]
        bits = [str(r["bits"]) for r in qs]
        xs = np.arange(len(bits))
        wiki_ppl = [r["eval_wiki"]["ppl"] for r in qs]
        gsm_ppl = [r["eval_gsm8k"]["ppl"] for r in qs]
        tcs = [r["mid_third_summary"]["TC"] for r in qs]
        dtcs = [r["mid_third_summary"]["DTC"] for r in qs]
        rhos = [r["mid_third_summary"]["rho_syn_micro"] for r in qs]

        # Top: PPL (log) vs DTC
        ax = axes[0, col_idx]
        ax2 = ax.twinx()
        l1 = ax.semilogy(xs, wiki_ppl, color="#d62728", marker="o", linewidth=2, label="WikiText-2 PPL (log)")
        l2 = ax.semilogy(xs, gsm_ppl, color="#ff7f0e", marker="s", linestyle="--", linewidth=2, label="GSM8K PPL (log)")
        l3 = ax2.plot(xs, dtcs, color="#1f77b4", marker="D", linewidth=2.2, label="Mid-Core DTC (bits)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"W{b}" for b in bits])
        ax.set_ylabel("Perplexity (log scale)", color="#d62728")
        ax2.set_ylabel("Dual Total Correlation DTC (bits)", color="#1f77b4")
        ax.set_title(f"{mtitle}: Perplexity Surge vs Synergistic DTC Collapse")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8, frameon=True)

        # Bottom: TC vs DTC vs rho_syn
        axb = axes[1, col_idx]
        axb2 = axb.twinx()
        b1 = axb.plot(xs, tcs, color="#9467bd", marker="^", linewidth=2, label="Total Correlation TC (Redundancy)")
        b2 = axb.plot(xs, dtcs, color="#1f77b4", marker="D", linewidth=2, label="Dual Total Corr. DTC (Synergy)")
        b3 = axb2.plot(xs, rhos, color="#2ca02c", marker="o", linestyle=":", linewidth=2.2, label=r"Synergy Ratio $\rho_{\mathrm{syn}}$")
        axb.set_xticks(xs)
        axb.set_xticklabels([f"W{b}" for b in bits])
        axb.set_xlabel("Weight Bit-Width (group_size=64)")
        axb.set_ylabel("Information (bits)")
        axb2.set_ylabel(r"Synergy Ratio $\rho_{\mathrm{syn}}$", color="#2ca02c")
        axb.set_title(f"{mtitle}: Redundancy (TC) vs Synergy (DTC) Trajectory")
        lines_b = b1 + b2 + b3
        axb.legend(lines_b, [l.get_label() for l in lines_b], loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig5_exp2_quantization_collapse")


def fig6_exp3_human_eeg(e3: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    cap = e3["exp3a_cap_sleep"]
    stages = ["Awake", "REM", "Light_NREM", "Deep_NREM"]
    stage_lbls = ["Awake", "REM", "Light\nNREM", "Deep\nNREM"]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]

    # (a) CAP Sleep Omega (Redundancy Surge in Deep NREM)
    ax = axes[0]
    om_mu = [cap["stages"][s]["Omega"]["mean"] for s in stages]
    om_se = [cap["stages"][s]["Omega"]["std"] / np.sqrt(cap["stages"][s]["Omega"]["n"]) for s in stages]
    ax.bar(np.arange(4), om_mu, yerr=om_se, color=colors, edgecolor="black", capsize=4)
    p_ad = cap["statistical_tests"]["Awake_vs_Deep_NREM"]["Omega"]["p_value"]
    p_rd = cap["statistical_tests"]["REM_vs_Deep_NREM"]["Omega"]["p_value"]
    ax.text(0.5, 0.90, f"Awake vs Deep: p={p_ad:.1e}\nREM vs Deep: p={p_rd:.1e}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(stage_lbls)
    ax.set_ylabel(r"O-Information $\Omega$ (bits, >0 Redundancy)")
    ax.set_title("(a) CAP Sleep (12ch): Slow-Wave Redundancy Surge")

    # (b) CAP Sleep Synergy Throughput Rate (bits/s)
    ax = axes[1]
    rt_mu = [cap["stages"][s]["dtc_rate_bps"]["mean"] for s in stages]
    rt_se = [cap["stages"][s]["dtc_rate_bps"]["std"] / np.sqrt(cap["stages"][s]["dtc_rate_bps"]["n"]) for s in stages]
    ax.bar(np.arange(4), rt_mu, yerr=rt_se, color=colors, edgecolor="black", capsize=4)
    p_rt = cap["statistical_tests"]["Awake_vs_Deep_NREM"]["dtc_rate_bps"]["p_value"]
    ax.text(0.5, 0.90, f"Awake vs Deep Rate:\np={p_rt:.1e} (2.4x drop)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(stage_lbls)
    ax.set_ylabel("Synergy Throughput Rate (DTC bits/s)")
    ax.set_title("(b) CAP Sleep: Orthogonal Rate Collapse")

    # (c) 64-ch EEGBCI RG Flow vs Random Null
    ax = axes[2]
    eb = e3["exp3b_eegbci_64ch"]["conditions"]
    for cond, lbl, col in [
        ("Eyes_Open", "Eyes Open (RG)", "#1f77b4"),
        ("Eyes_Closed", "Eyes Closed (RG)", "#2ca02c"),
        ("Motor_Task", "Motor Task (RG)", "#ff7f0e"),
    ]:
        flow = eb[cond]["bialek_sum_rg"]
        ks = [r["scale_k"] for r in flow]
        mu = [r["rho_syn"]["mean"] for r in flow]
        sd = [r["rho_syn"]["std"] for r in flow]
        ax.errorbar(ks, mu, yerr=sd, color=col, marker="o", linewidth=2, capsize=3, label=lbl)
    null_flow = eb["Eyes_Open"]["random_pairing_rg"]
    ax.errorbar([r["scale_k"] for r in null_flow],
                [r["rho_syn"]["mean"] for r in null_flow],
                yerr=[r["rho_syn"]["std"] for r in null_flow],
                color="#7f7f7f", marker="^", linestyle="--", linewidth=1.8, capsize=3, label="Random-Pairing Null")
    ax.set_xticks([r["scale_k"] for r in null_flow])
    ax.set_xticklabels([f"k={r['scale_k']}\n(N={r['N_k']})" for r in null_flow])
    ax.set_ylabel(r"Synergy Ratio $\rho_{\mathrm{syn}}$")
    ax.set_title("(c) Human 64-ch Cortex RG Flow (64 -> 4)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig6_exp3_human_eeg")


def fig7_cross_substrate_bridge(e3: dict) -> None:
    rows = e3["cross_substrate_bridge"]
    fig = plt.figure(figsize=(16.5, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.26)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax_leg = fig.add_subplot(gs[0, 2])
    ax_leg.axis("off")

    style_map = {
        "Synthetic": ("#7f7f7f", "s"),
        "LLM": ("#1f77b4", "o"),
        "LLM-Quant": ("#d62728", "X"),
        "Bio-EEG-Sleep": ("#2ca02c", "^"),
        "Bio-EEG-64ch": ("#9467bd", "D"),
    }

    # Deterministic small radial offsets for dense cluster clarity
    offsets = [
        (5, 4), (5, -9), (5, 4), (-14, 6),
        (6, 5), (6, -8), (-16, 4), (6, 4), (-16, -9), (6, -9),
        (-16, 6), (6, 5), (-16, -8), (6, -6),
        (6, 5), (-16, 5), (6, -8), (-16, -8),
        (6, 6), (6, -2), (6, -9),
    ]

    legend_lines = []
    for idx, r in enumerate(rows, start=1):
        col, mk = style_map.get(r["substrate"], ("black", "o"))
        dx, dy = offsets[(idx - 1) % len(offsets)]
        ax0.scatter(r["rho_syn_0"], r["rho_syn_peak"], color=col, marker=mk, s=95, edgecolor="black", linewidth=0.6, zorder=4)
        ax0.annotate(str(idx), (r["rho_syn_0"], r["rho_syn_peak"]), fontsize=7.8, fontweight="bold",
                     xytext=(dx, dy), textcoords="offset points",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75))

        ax1.scatter(r["S_per_node_0"], r["rho_syn_0"], color=col, marker=mk, s=95, edgecolor="black", linewidth=0.6, zorder=4)
        ax1.annotate(str(idx), (r["S_per_node_0"], r["rho_syn_0"]), fontsize=7.8, fontweight="bold",
                     xytext=(dx, dy), textcoords="offset points",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75))

        short = (
            r["system"]
            .replace("Synthetic: ", "Syn: ")
            .replace("Human EEG ", "EEG ")
        )
        legend_lines.append((idx, col, mk, short))

    ax0.plot([0, 0.72], [0, 0.72], color="black", linestyle=":", linewidth=1.0, alpha=0.5, label="No RG gain (peak = micro)")
    ax0.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.5)
    ax0.axvline(0.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.5)
    for sub, (col, mk) in style_map.items():
        ax0.scatter([], [], color=col, marker=mk, s=75, edgecolor="black", label=sub)
    ax0.set_xlim(0.0, 0.74)
    ax0.set_ylim(0.0, 0.74)
    ax0.set_xlabel(r"Micro Synergy Ratio $\rho_{\mathrm{syn}}(0)$ (SNR = 20 dB)")
    ax0.set_ylabel(r"RG-Peak Synergy Ratio $\rho_{\mathrm{syn}}^*$")
    ax0.set_title("(a) Micro vs Macro Synergy Map")
    ax0.legend(loc="lower right", fontsize=8, frameon=True)

    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, alpha=0.5)
    ax1.set_xlim(-0.08, 2.08)
    ax1.set_ylim(0.0, 0.74)
    ax1.set_xlabel(r"Per-Node Integration Capacity $S_{\mathrm{info}} / N$ (bits/node)")
    ax1.set_ylabel(r"Micro Synergy Ratio $\rho_{\mathrm{syn}}(0)$")
    ax1.set_title("(b) Integration Intensity vs Synergy Balance")

    ax_leg.set_title("System Index (SNR = 20 dB)", loc="left", fontsize=10.5, pad=6)
    y_pos = np.linspace(0.96, 0.04, len(legend_lines))
    for y, (idx, col, mk, short) in zip(y_pos, legend_lines):
        ax_leg.scatter([0.04], [y], color=col, marker=mk, s=60, edgecolor="black", linewidth=0.5, transform=ax_leg.transAxes)
        ax_leg.text(0.10, y, f"[{idx:2d}] {short}", transform=ax_leg.transAxes, va="center", fontsize=8.0)

    _save(fig, "fig7_cross_substrate_bridge")


def fig8_ablations(e4: dict) -> None:
    ab = e4["ablations"]
    au = e4["audit"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # (a) Ablation 1: RG Pairing Modes
    ax = axes[0, 0]
    syss = ["synthetic_hierarchical", "human_eeg_64ch", "qwen35_L11_full", "qwen35_L12_deltanet", "gpt2_L5"]
    slbls = ["Synthetic\nHier (64)", "Human EEG\n(64ch)", "Qwen3.5\nL11 Full", "Qwen3.5\nL12 Delta", "GPT-2\nL5"]
    modes = [
        ("max_abs_corr", "Sign-Aligned RG", "#1f77b4"),
        ("max_pos_corr", "No-Sign RG", "#ff7f0e"),
        ("min_abs_corr", "Anti-RG (min |r|)", "#d62728"),
        ("block_partition_rg", "Block-Partition RG", "#2ca02c"),
    ]
    x = np.arange(len(syss))
    w = 0.19
    for idx, (mk, mlbl, col) in enumerate(modes):
        vals = [ab["ablation1_rg_pairing"][s][mk]["summary"]["rho_syn_peak"] for s in syss]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mlbl, color=col, edgecolor="black", linewidth=0.5)
    ax.scatter(x, [ab["ablation1_rg_pairing"][s]["random_mean_peak"] for s in syss],
               color="black", marker="x", s=60, zorder=5, label="Random Null Peak")
    ax.set_xticks(x)
    ax.set_xticklabels(slbls)
    ax.set_ylim(0.0, 0.88)
    ax.set_ylabel(r"RG-Peak $\rho_{\mathrm{syn}}^*$")
    ax.set_title("(a) Ablation 1: RG Pairing Strategy Necessity")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True)

    # (b) Audit A2: Finite-Sample T/D Convergence & Ledoit-Wolf
    ax = axes[0, 1]
    a2_rows = au["a2_sample_convergence_lw"]["rows"]
    tds = [r["T_over_D"] for r in a2_rows]
    l1 = ax.plot(tds, [r["empirical"]["DTC"] for r in a2_rows], marker="o", color="#1f77b4", linewidth=2, label="Empirical Cov DTC (bits)")
    l2 = ax.plot(tds, [r["ledoit_wolf"]["DTC"] for r in a2_rows], marker="s", color="#2ca02c", linestyle="--", linewidth=2, label="Ledoit-Wolf Shrinkage DTC")
    ax2 = ax.twinx()
    l3 = ax2.plot(tds, [r["empirical"]["rho_syn"] for r in a2_rows], marker="^", color="#d62728", linestyle=":", linewidth=2, label=r"Empirical $\rho_{\mathrm{syn}}$")
    ax.set_xlabel("Sample-to-Dimension Ratio T / D (GPT-2 L5, D=768)")
    ax.set_ylabel("DTC (bits)", color="#1f77b4")
    ax2.set_ylabel(r"$\rho_{\mathrm{syn}}$", color="#d62728")
    ax.set_title("(b) Audit A2: Finite-Sample T/D Convergence & Shrinkage")
    lines_a2 = l1 + l2 + l3
    ax.legend(lines_a2, [l.get_label() for l in lines_a2], loc="upper right", fontsize=8, frameon=True)

    # (c) Ablation 3b: Selective Early/Mid/Late W2 Causal Ablation on GPT-2
    ax = axes[1, 0]
    crows = ab["ablation3_gpt2_quant_causal"]["selective_w2_causal"]
    clbls = ["FP16\nBase", "W2 Early\n(L0-3)", "W2 Mid\n(L4-7)", "W2 Late\n(L8-11)", "W2 All\n(L0-11)"]
    xc = np.arange(len(crows))
    ax.bar(xc - 0.18, [r["eval_wiki"]["ppl"] for r in crows], width=0.35, color="#d62728", edgecolor="black", label="WikiText-2 PPL")
    ax.bar(xc + 0.18, [r["eval_gsm8k"]["ppl"] for r in crows], width=0.35, color="#ff7f0e", edgecolor="black", label="GSM8K PPL")
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls)
    ax.set_ylabel("Perplexity (log scale)")
    ax.set_title("(c) Ablation 3b: Selective Layer-Group W2 Causal Sensitivity")
    ax.legend(loc="upper left", frameon=True)

    # (d) Ablation 4: Per-Subject EEG & FFT Phase-Shuffled Surrogate
    ax = axes[1, 1]
    ps = ab["ablation4_eeg_robustness"]["per_subject_awake_vs_deep"]
    sur = ab["ablation4_eeg_robustness"]["n5_phase_shuffled_surrogate"]
    cats = ["n5\n(n=6/30)", "n10\n(n=30/30)", "n11\n(n=30/30)", "n5 Surrogate\nControl"]
    awake_vals = [ps["n5"]["Awake"]["Omega_mean"], ps["n10"]["Awake"]["Omega_mean"], ps["n11"]["Awake"]["Omega_mean"], sur["real_Awake"]["DTC_mean"]]
    deep_vals = [ps["n5"]["Deep_NREM"]["Omega_mean"], ps["n10"]["Deep_NREM"]["Omega_mean"], ps["n11"]["Deep_NREM"]["Omega_mean"], sur["fft_phase_shuffled"]["DTC_mean"]]
    xd = np.arange(4)
    ax.bar(xd - 0.18, awake_vals, width=0.35, color="#2ca02c", edgecolor="black", label="Awake (Omega) / Real Awake (DTC)")
    ax.bar(xd + 0.18, deep_vals, width=0.35, color="#9467bd", edgecolor="black", label="Deep NREM (Omega) / FFT-Shuffled (DTC)")
    ax.set_xticks(xd)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, 6.9)
    ax.set_ylabel("Information (bits)")
    ax.set_title("(d) Ablation 4: Per-Subject EEG & Phase-Shuffled Surrogate")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig8_ablations_and_audit")


def main() -> None:
    e1 = json.loads(Path("results/exp1_results.json").read_text(encoding="utf-8"))
    e2 = json.loads(Path("results/exp2_results.json").read_text(encoding="utf-8"))
    e3 = json.loads(Path("results/exp3_results.json").read_text(encoding="utf-8"))
    e4 = json.loads(Path("results/exp4_audit_ablations.json").read_text(encoding="utf-8"))

    fig1_exp1_synthetic(e1)
    fig2_exp2_layer_profiles(e2)
    fig3_exp2_rg_and_heads(e2)
    fig4_exp2_snr_probe(e2, e3)
    fig5_exp2_quantization(e2)
    fig6_exp3_human_eeg(e3)
    fig7_cross_substrate_bridge(e3)
    fig8_ablations(e4)


if __name__ == "__main__":
    main()
