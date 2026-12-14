"""Experiment 3: Real Human Multi-Channel EEG Cross-Substrate Bridge.

3A: PhysioNet CAP Sleep Database (Awake, REM, Light NREM, Deep NREM; 12 bilateral scalp ch)
3B: PhysioNet EEGBCI Motor Movement/Imagery (64 scalp ch; Eyes Open, Eyes Closed, Motor Task)
3C: Unified Cross-Substrate Bridge comparing Exp 1 Synthetic, Exp 2 LLMs, and Exp 3 Human EEG
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import requests
from scipy import signal, stats

from src.info_theory import (
    cov_with_snr,
    gaussian_copula_transform,
    gaussian_o_information,
)
from src.rg import run_bialek_rg_flow, run_block_partition_rg_flow

CAP_BASE_URL = "https://physionet.org/files/capslpdb/1.0.0"
CAP_SUBJECTS = ["n5", "n10", "n11"]
TARGET_CAP_CHANNELS = [
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "F8-T4",
    "T4-T6",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "F7-T3",
    "T3-T5",
]

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, allow_redirects=True, timeout=20)
    total = int(head.headers.get("content-length", 0))
    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"[cached] {dest.name} ({total / 1e6:.1f} MB)")
        return dest

    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if (0 < existing < total) else {}
    mode = "ab" if headers else "wb"
    t0 = time.time()
    r = requests.get(url, headers=headers, stream=True, timeout=45)
    r.raise_for_status()
    done = existing
    last_p = t0
    with open(dest, mode) as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if total > 5e6 and now - last_p > 5.0:
                    rate = (done - existing) / 1e6 / max(now - t0, 1e-3)
                    print(f"  {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({rate:.1f} MB/s)", flush=True)
                    last_p = now
    print(f"[done] {dest.name} ({done / 1e6:.1f} MB in {time.time() - t0:.1f}s)")
    return dest


def _parse_cap_hypnogram(txt_path: Path, meas_date) -> list[tuple[float, str]]:
    """Parse RemLogic sleep stage export into (offset_seconds, stage_label) tuples."""
    lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        if line.startswith("Sleep Stage"):
            start_idx = i + 1
            break
    if start_idx is None:
        raise ValueError(f"Could not find 'Sleep Stage' header in {txt_path}")

    meas_sec = meas_date.hour * 3600 + meas_date.minute * 60 + meas_date.second
    stage_map = {
        "SLEEP-S0": "Awake",
        "SLEEP-S1": "Light_NREM",
        "SLEEP-S2": "Light_NREM",
        "SLEEP-S3": "Deep_NREM",
        "SLEEP-S4": "Deep_NREM",
        "SLEEP-REM": "REM",
    }

    epochs: list[tuple[float, str]] = []
    seen_offsets: set[int] = set()
    for line in lines[start_idx:]:
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        event = parts[3].strip()
        if event not in stage_map:
            continue
        try:
            dur = float(parts[4].strip())
        except ValueError:
            continue
        if abs(dur - 30.0) > 1.0:
            continue
        t_str = parts[2].strip()
        hms = t_str.split(":")
        if len(hms) != 3:
            continue
        hh, mm, ss = int(hms[0]), int(hms[1]), int(float(hms[2]))
        ev_sec = hh * 3600 + mm * 60 + ss
        offset = ev_sec - meas_sec
        if offset < -6 * 3600:
            offset += 86400
        if offset < -30 or offset in seen_offsets:
            continue
        offset = max(0, offset)
        seen_offsets.add(int(offset))
        epochs.append((float(offset), stage_map[event]))
    return epochs


def _bandpass_sos(data: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data, axis=0)


def _effective_bandwidth_hz(epoch: np.ndarray, fs: float) -> float:
    """Estimate mean effective spectral bandwidth (Hz) across channels via Welch PSD."""
    freqs, psd = signal.welch(epoch, fs=fs, nperseg=min(512, epoch.shape[0]), axis=0)
    mask = (freqs >= 0.5) & (freqs <= 40.0)
    p = psd[mask]
    df = float(freqs[1] - freqs[0])
    num = np.sum(p, axis=0) ** 2
    den = np.sum(p**2, axis=0) + 1e-30
    bw = (num / den) * df
    return float(np.mean(bw))


def _summarize_dicts(rows: list[dict[str, float]], keys: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        if vals:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "n": len(vals),
            }
    return out


def run_exp3a_cap_sleep(
    snr_db: float = 20.0,
    max_epochs_per_stage: int = 30,
) -> dict[str, Any]:
    mne.set_log_level("WARNING")
    cap_dir = Path("data/eeg/capslpdb")
    stages = ["Awake", "REM", "Light_NREM", "Deep_NREM"]
    pooled: dict[str, list[dict[str, float]]] = {s: [] for s in stages}
    pooled_15db: dict[str, list[dict[str, float]]] = {s: [] for s in stages}
    pooled_rg_flows: dict[str, list[list[dict[str, float]]]] = {s: [] for s in stages}
    pooled_rand_flows: dict[str, list[list[dict[str, float]]]] = {s: [] for s in stages}
    pooled_bands: dict[str, dict[str, list[dict[str, float]]]] = {
        s: {b: [] for b in BANDS} for s in stages
    }
    subject_counts: dict[str, dict[str, int]] = {}

    rng = np.random.default_rng(2026)

    for subj in CAP_SUBJECTS:
        edf_path = _download_file(f"{CAP_BASE_URL}/{subj}.edf", cap_dir / f"{subj}.edf")
        txt_path = _download_file(f"{CAP_BASE_URL}/{subj}.txt", cap_dir / f"{subj}.txt")

        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        ch_lookup = {c.upper(): c for c in raw.ch_names}
        picked = [ch_lookup[t] for t in TARGET_CAP_CHANNELS if t in ch_lookup]
        if len(picked) < 12:
            raise RuntimeError(f"{subj}: found only {len(picked)} target EEG channels: {picked}")

        raw.pick(picked)
        raw.load_data()
        raw.notch_filter(50.0, verbose=False)
        raw.filter(0.5, 40.0, verbose=False)
        raw.resample(128.0, verbose=False)
        fs = float(raw.info["sfreq"])
        data = raw.get_data().T  # (T_total, 12) in Volts

        parsed = _parse_cap_hypnogram(txt_path, raw.info["meas_date"])
        by_stage: dict[str, list[np.ndarray]] = {s: [] for s in stages}
        ep_len = int(round(30.0 * fs))
        max_amps_uv: list[float] = []

        for offset_s, stage in parsed:
            idx0 = int(round(offset_s * fs))
            idx1 = idx0 + ep_len
            if idx1 > data.shape[0]:
                continue
            ep = data[idx0:idx1]
            amp_uv = float(np.max(np.abs(ep)) * 1e6)
            max_amps_uv.append(amp_uv)
            if amp_uv <= 500.0:
                by_stage[stage].append(ep)

        p50 = float(np.median(max_amps_uv)) if max_amps_uv else 0.0
        p95 = float(np.percentile(max_amps_uv, 95)) if max_amps_uv else 0.0
        print(
            f"[{subj}] Clean epochs (amp<=500uV, p50={p50:.1f}uV, p95={p95:.1f}uV):",
            {s: len(by_stage[s]) for s in stages},
        )
        subject_counts[subj] = {}

        for stage in stages:
            eps = by_stage[stage]
            if len(eps) > max_epochs_per_stage:
                idxs = np.linspace(0, len(eps) - 1, max_epochs_per_stage, dtype=int)
                eps = [eps[i] for i in idxs]
            subject_counts[subj][stage] = len(eps)

            for ep in eps:
                # 20 dB Gaussian & Copula + Bialek RG (12 -> 6 -> 3)
                S20, _ = cov_with_snr(ep, snr_db=snr_db)
                g20 = gaussian_o_information(S20, in_bits=True)
                S20_cop, _ = cov_with_snr(gaussian_copula_transform(ep), snr_db=snr_db)
                c20 = gaussian_o_information(S20_cop, in_bits=True)

                rg_sum = run_bialek_rg_flow(ep, snr_db=snr_db, min_nodes=3, mode="max_abs_corr", in_bits=True)
                rg_blk = run_block_partition_rg_flow(ep, snr_db=snr_db, min_blocks=3, mode="max_abs_corr", in_bits=True)
                rg_rnd = run_bialek_rg_flow(ep, snr_db=snr_db, min_nodes=3, mode="random", in_bits=True, rng=rng)

                bw_hz = _effective_bandwidth_hz(ep, fs)
                eff_step_hz = 2.0 * bw_hz

                pooled[stage].append(
                    {
                        **g20,
                        "rho_syn_copula": c20["rho_syn"],
                        "omega_copula": c20["Omega"],
                        "rho_syn_peak": float(rg_sum["summary"]["rho_syn_peak"]),
                        "delta_rho_rg": float(rg_sum["summary"]["delta_rho_rg"]),
                        "k_star": float(rg_sum["summary"]["k_star"]),
                        "rho_syn_block_peak": float(rg_blk["summary"]["rho_syn_peak"]),
                        "bw_eff_hz": bw_hz,
                        "dtc_rate_bps": float(g20["DTC"]) * eff_step_hz,
                        "omega_rate_bps": float(g20["Omega"]) * eff_step_hz,
                    }
                )
                pooled_rg_flows[stage].append(rg_sum["flow"])
                pooled_rand_flows[stage].append(rg_rnd["flow"])

                S15, _ = cov_with_snr(ep, snr_db=15.0)
                pooled_15db[stage].append(gaussian_o_information(S15, in_bits=True))

                for bname, (flo, fhi) in BANDS.items():
                    ep_b = _bandpass_sos(ep, fs, flo, fhi)
                    Sb, _ = cov_with_snr(ep_b, snr_db=snr_db)
                    pooled_bands[stage][bname].append(gaussian_o_information(Sb, in_bits=True))

    keys = [
        "TC",
        "DTC",
        "Omega",
        "S_info",
        "rho_syn",
        "omega_norm",
        "omega_per_node",
        "S_per_node",
        "rho_syn_copula",
        "omega_copula",
        "rho_syn_peak",
        "delta_rho_rg",
        "k_star",
        "rho_syn_block_peak",
        "bw_eff_hz",
        "dtc_rate_bps",
        "omega_rate_bps",
    ]
    stage_summary = {s: _summarize_dicts(pooled[s], keys) for s in stages}
    stage_summary_15db = {s: _summarize_dicts(pooled_15db[s], ["TC", "DTC", "Omega", "rho_syn"]) for s in stages}

    rg_flow_summary: dict[str, Any] = {}
    for s in stages:
        if not pooled_rg_flows[s]:
            continue
        n_scales = len(pooled_rg_flows[s][0])
        rg_flow_summary[s] = {"bialek_sum_rg": [], "random_pairing_rg": []}
        for sc in range(n_scales):
            rows_r = [f[sc] for f in pooled_rg_flows[s]]
            rows_n = [f[sc] for f in pooled_rand_flows[s]]
            agg_r = _summarize_dicts(rows_r, ["TC", "DTC", "Omega", "S_info", "rho_syn", "omega_per_node"])
            agg_r["scale_k"] = int(rows_r[0]["scale_k"])
            agg_r["N_k"] = int(rows_r[0]["N_k"])
            agg_n = _summarize_dicts(rows_n, ["TC", "DTC", "Omega", "S_info", "rho_syn", "omega_per_node"])
            agg_n["scale_k"] = int(rows_n[0]["scale_k"])
            agg_n["N_k"] = int(rows_n[0]["N_k"])
            rg_flow_summary[s]["bialek_sum_rg"].append(agg_r)
            rg_flow_summary[s]["random_pairing_rg"].append(agg_n)

    band_summary = {
        s: {b: _summarize_dicts(pooled_bands[s][b], ["TC", "DTC", "Omega", "rho_syn"]) for b in BANDS}
        for s in stages
    }

    # Mann-Whitney U significance tests
    stat_tests: dict[str, Any] = {}
    for s_a, s_b in [("Awake", "Deep_NREM"), ("REM", "Deep_NREM"), ("Awake", "Light_NREM"), ("Awake", "REM")]:
        stat_tests[f"{s_a}_vs_{s_b}"] = {}
        for metric in ("rho_syn", "rho_syn_peak", "Omega", "DTC", "TC", "dtc_rate_bps"):
            va = [r[metric] for r in pooled[s_a]]
            vb = [r[metric] for r in pooled[s_b]]
            if va and vb:
                u_stat, p_val = stats.mannwhitneyu(va, vb, alternative="two-sided")
                stat_tests[f"{s_a}_vs_{s_b}"][metric] = {
                    "u_stat": float(u_stat),
                    "p_value": float(p_val),
                    "mean_a": float(np.mean(va)),
                    "mean_b": float(np.mean(vb)),
                    "n_a": len(va),
                    "n_b": len(vb),
                }

    return {
        "subjects": CAP_SUBJECTS,
        "channels": TARGET_CAP_CHANNELS,
        "snr_db": snr_db,
        "subject_epoch_counts": subject_counts,
        "stages": stage_summary,
        "stages_15db": stage_summary_15db,
        "rg_flows": rg_flow_summary,
        "band_breakdown": band_summary,
        "statistical_tests": stat_tests,
    }


def run_exp3b_eegbci_64ch(snr_db: float = 20.0) -> dict[str, Any]:
    mne.set_log_level("WARNING")
    eegbci_dir = Path("data/eeg/eegmmidb")
    eegbci_dir.mkdir(parents=True, exist_ok=True)
    subjects = [1, 2, 3, 4, 5]
    runs = {1: "Eyes_Open", 2: "Eyes_Closed", 4: "Motor_Task"}
    snr_grid = [None, 50.0, 40.0, 30.0, 20.0, 15.0, 10.0, 5.0, 0.0]

    by_cond_bialek: dict[str, list[list[dict[str, float]]]] = {v: [] for v in runs.values()}
    by_cond_block: dict[str, list[list[dict[str, float]]]] = {v: [] for v in runs.values()}
    by_cond_rand: dict[str, list[list[dict[str, float]]]] = {v: [] for v in runs.values()}
    by_cond_sum: dict[str, list[dict[str, float]]] = {v: [] for v in runs.values()}
    snr_rows: dict[str, list[dict[str, float]]] = {str(s): [] for s in snr_grid}

    rng = np.random.default_rng(777)

    for subj in subjects:
        paths = mne.datasets.eegbci.load_data(
            subj, list(runs.keys()), path=str(eegbci_dir), update_path=False, verbose=False
        )
        for run_id, p in zip(runs.keys(), paths):
            cond = runs[run_id]
            raw = mne.io.read_raw_edf(p, preload=True, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            raw.pick("eeg")
            raw.notch_filter(60.0, verbose=False)
            raw.filter(0.5, 40.0, verbose=False)
            fs = float(raw.info["sfreq"])
            X = raw.get_data().T  # (~9600, 64)

            rg_sum = run_bialek_rg_flow(X, snr_db=snr_db, min_nodes=4, mode="max_abs_corr", in_bits=True)
            rg_blk = run_block_partition_rg_flow(X, snr_db=snr_db, min_blocks=4, mode="max_abs_corr", in_bits=True)
            by_cond_bialek[cond].append(rg_sum["flow"])
            by_cond_block[cond].append(rg_blk["flow"])

            for sd in range(5):
                rg_rnd = run_bialek_rg_flow(
                    X, snr_db=snr_db, min_nodes=4, mode="random", in_bits=True, rng=np.random.default_rng(100 * subj + sd)
                )
                by_cond_rand[cond].append(rg_rnd["flow"])

            bw_hz = _effective_bandwidth_hz(X, fs)
            f0 = rg_sum["flow"][0]
            by_cond_sum[cond].append(
                {
                    **f0,
                    "rho_syn_peak": float(rg_sum["summary"]["rho_syn_peak"]),
                    "delta_rho_rg": float(rg_sum["summary"]["delta_rho_rg"]),
                    "k_star": float(rg_sum["summary"]["k_star"]),
                    "norm_scale_star": float(rg_sum["summary"]["norm_scale_star"]),
                    "rho_syn_block_peak": float(rg_blk["summary"]["rho_syn_peak"]),
                    "bw_eff_hz": bw_hz,
                    "dtc_rate_bps": float(f0["DTC"]) * (2.0 * bw_hz),
                }
            )

            if run_id == 1:
                for snr_v in snr_grid:
                    S_v, _ = cov_with_snr(X, snr_db=snr_v, ridge=1e-7)
                    snr_rows[str(snr_v)].append(gaussian_o_information(S_v, in_bits=True))

    flow_keys = ["TC", "DTC", "Omega", "S_info", "rho_syn", "omega_norm", "omega_per_node", "S_per_node"]
    cond_results: dict[str, Any] = {}
    for cond in runs.values():
        n_sc = len(by_cond_bialek[cond][0])
        b_flow, blk_flow, rnd_flow = [], [], []
        for sc in range(n_sc):
            r_b = [f[sc] for f in by_cond_bialek[cond]]
            r_k = [f[sc] for f in by_cond_block[cond]]
            r_n = [f[sc] for f in by_cond_rand[cond]]
            for lst, src in [(b_flow, r_b), (blk_flow, r_k), (rnd_flow, r_n)]:
                agg = _summarize_dicts(src, flow_keys)
                agg["scale_k"] = int(src[0]["scale_k"])
                agg["N_k"] = int(src[0]["N_k"])
                agg["norm_scale"] = float(src[0]["norm_scale"])
                lst.append(agg)
        cond_results[cond] = {
            "summary": _summarize_dicts(
                by_cond_sum[cond],
                flow_keys + ["rho_syn_peak", "delta_rho_rg", "k_star", "norm_scale_star", "rho_syn_block_peak", "bw_eff_hz", "dtc_rate_bps"],
            ),
            "bialek_sum_rg": b_flow,
            "block_partition_rg": blk_flow,
            "random_pairing_rg": rnd_flow,
        }

    snr_sweep = [
        {"snr_db": snr_v, "metrics": _summarize_dicts(snr_rows[str(snr_v)], flow_keys)}
        for snr_v in snr_grid
    ]

    return {
        "subjects": subjects,
        "n_channels": 64,
        "snr_db": snr_db,
        "conditions": cond_results,
        "snr_sweep_eyes_open": snr_sweep,
    }


def build_cross_substrate_bridge(exp3a: dict[str, Any], exp3b: dict[str, Any]) -> list[dict[str, Any]]:
    """Combine Exp 1 Synthetic, Exp 2 LLMs, and Exp 3 EEG into one SNR-matched table."""
    rows: list[dict[str, Any]] = []
    exp1_p = Path("results/exp1_results.json")
    if exp1_p.exists():
        e1 = json.loads(exp1_p.read_text(encoding="utf-8"))
        for name, label in [("white_noise", "Synthetic: White Noise (N=64)"), ("redundant", "Synthetic: Redundant (N=64)"), ("linear_synergy", "Synthetic: Linear Synergy (N=64)")]:
            m = e1["canonical_baselines"][name]
            rows.append(
                {
                    "system": label,
                    "substrate": "Synthetic",
                    "N_0": 64,
                    "rho_syn_0": m["rho_syn"]["mean"],
                    "rho_syn_peak": m["rho_syn"]["mean"],
                    "norm_scale_star": 0.0,
                    "omega_per_node_0": m["omega_per_node"]["mean"],
                    "S_per_node_0": m["S_per_node"]["mean"],
                }
            )
        hr = e1["hierarchical_rg"]["bialek_sum_rg"]
        rows.append(
            {
                "system": "Synthetic: Hierarchical RG (N=64->16)",
                "substrate": "Synthetic",
                "N_0": 64,
                "rho_syn_0": hr["flow"][0]["rho_syn"]["mean"],
                "rho_syn_peak": hr["rho_syn_peak"]["rho_syn_peak"]["mean"],
                "norm_scale_star": 2.0 / 6.0,
                "omega_per_node_0": hr["flow"][0]["omega_per_node"]["mean"],
                "S_per_node_0": hr["flow"][0]["S_per_node"]["mean"],
            }
        )

    exp2_p = Path("results/exp2_results.json")
    if exp2_p.exists():
        e2 = json.loads(exp2_p.read_text(encoding="utf-8"))
        for mkey, label in [("gpt2", "GPT-2 (124M)"), ("qwen35_08b", "Qwen3.5-0.8B")]:
            if mkey not in e2.get("models", {}):
                continue
            md = e2["models"][mkey]
            for variant, vlabel in [("trained_complex", "Trained (GSM8K)"), ("trained_simple", "Trained (WikiText)"), ("random_complex", "Random-Init")]:
                if variant not in md["layer_profiles"]:
                    continue
                layers = md["layer_profiles"][variant]
                mid = max(layers, key=lambda r: r["bialek_rg"]["rho_syn_peak"])
                rows.append(
                    {
                        "system": f"{label} {vlabel} [Peak L{mid['layer']}]",
                        "substrate": "LLM",
                        "N_0": mid["micro"]["N"],
                        "rho_syn_0": mid["micro"]["rho_syn"],
                        "rho_syn_peak": mid["bialek_rg"]["rho_syn_peak"],
                        "norm_scale_star": mid["bialek_rg"]["norm_scale_star"],
                        "omega_per_node_0": mid["micro"]["omega_per_node"],
                        "S_per_node_0": mid["micro"]["S_per_node"],
                    }
                )
            for bits_row in md.get("quantization_sweep", []):
                b = bits_row["bits"]
                if b in (4, 2):
                    mid_q = bits_row["mid_layer"]
                    rows.append(
                        {
                            "system": f"{label} W{b} [Mid L{mid_q['layer']}]",
                            "substrate": "LLM-Quant",
                            "N_0": mid_q["micro"]["N"],
                            "rho_syn_0": mid_q["micro"]["rho_syn"],
                            "rho_syn_peak": mid_q["bialek_rg"]["rho_syn_peak"],
                            "norm_scale_star": mid_q["bialek_rg"]["norm_scale_star"],
                            "omega_per_node_0": mid_q["micro"]["omega_per_node"],
                            "S_per_node_0": mid_q["micro"]["S_per_node"],
                        }
                    )

    for stage in ("Awake", "REM", "Light_NREM", "Deep_NREM"):
        st = exp3a["stages"].get(stage)
        if not st:
            continue
        rows.append(
            {
                "system": f"Human EEG CAP ({stage}, 12ch)",
                "substrate": "Bio-EEG-Sleep",
                "N_0": 12,
                "rho_syn_0": st["rho_syn"]["mean"],
                "rho_syn_peak": st["rho_syn_peak"]["mean"],
                "norm_scale_star": st["k_star"]["mean"] / np.log2(12.0),
                "omega_per_node_0": st["omega_per_node"]["mean"],
                "S_per_node_0": st["S_per_node"]["mean"],
                "dtc_rate_bps": st["dtc_rate_bps"]["mean"],
            }
        )

    for cond in ("Eyes_Open", "Eyes_Closed", "Motor_Task"):
        cd = exp3b["conditions"].get(cond)
        if not cd:
            continue
        sm = cd["summary"]
        rows.append(
            {
                "system": f"Human EEG Cortex ({cond}, 64ch)",
                "substrate": "Bio-EEG-64ch",
                "N_0": 64,
                "rho_syn_0": sm["rho_syn"]["mean"],
                "rho_syn_peak": sm["rho_syn_peak"]["mean"],
                "norm_scale_star": sm["norm_scale_star"]["mean"],
                "omega_per_node_0": sm["omega_per_node"]["mean"],
                "S_per_node_0": sm["S_per_node"]["mean"],
                "dtc_rate_bps": sm["dtc_rate_bps"]["mean"],
            }
        )
    return rows


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== Running Exp 3A: PhysioNet CAP Sleep (12ch) ===")
    exp3a = run_exp3a_cap_sleep(snr_db=20.0, max_epochs_per_stage=30)
    print("=== Running Exp 3B: PhysioNet EEGBCI (64ch) ===")
    exp3b = run_exp3b_eegbci_64ch(snr_db=20.0)
    print("=== Building Cross-Substrate Bridge ===")
    bridge = build_cross_substrate_bridge(exp3a, exp3b)

    res = {"exp3a_cap_sleep": exp3a, "exp3b_eegbci_64ch": exp3b, "cross_substrate_bridge": bridge}
    out_path = out_dir / "exp3_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
