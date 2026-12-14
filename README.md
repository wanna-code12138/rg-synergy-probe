# Correlation-Space RG & Precision-Probed High-Order Synergy (`rg-synergy-probe`)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code, verified empirical datasets/results (`results/*.json`), 8 publication figures (`figures/`), and the complete academic manuscript for:

> **Correlation-Space Renormalization Group and Precision-Probed High-Order Synergy Across Large Language Models and Human Cortical EEG**

### Read the Paper & Full Report
- **Compiled Academic Paper (PDF):** [`paper/main.pdf`](paper/main.pdf)
- **English Academic Paper (GitHub-rendered):** [`paper/PAPER.md`](paper/PAPER.md)
- **中文完整学术论文（GitHub 在线阅读）:** [`paper/PAPER_ZH.md`](paper/PAPER_ZH.md)
- **LaTeX Manuscript (Overleaf / arXiv-ready):** [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib)
- **Detailed Experimental Report:** [`REPORT.md`](REPORT.md)

---

## Key Empirical Highlights

1. **Exact $\mathcal{O}(D^3)$ Precision-Matrix O-Information & Correlation-RG:** Recovers ground-truth hierarchical emergence scale ($k^*=2, N^*=16, \rho_{\text{syn}}^*=0.656\text{–}0.661$ vs. random null $0.470$), while $\text{SNR}=20\text{ dB}$ alignment cuts covariance condition numbers by up to $10^5\times$ ($2.16\times 10^7 \to 217$).
2. **Hybrid LLM Architecture Differentiation (`GPT-2 124M` & `Qwen3.5-0.8B`):** Head-level block O-information sharply separates trained `GPT-2` ($\rho_{\text{syn}} \in [0.345, 0.405]$) from random initialization ($[0.232, 0.304]$), and reveals within `Qwen3.5-0.8B` that recurrent **Gated DeltaNet** heads maintain significantly higher synergy ratios ($0.4044 \pm 0.0141$) than **Full Softmax Attention** heads ($0.3761 \pm 0.0161$, Mann–Whitney $p = 9.51 \times 10^{-4}$).
3. **Quantization Phase-Transition Collapse (`W16` $\to$ `W2`):** Both `GPT-2` and `Qwen3.5-0.8B` hold task accuracy and synergistic `DTC` through `W4`, then collapse sharply across `W3 -> W2` (`GPT-2` PPL $68.84 \to 8{,}629.39$; `Qwen3.5-0.8B` PPL $43.78 \to 54{,}183.48$). Selective `W2` causal ablation shows middle-core quantization hurts GSM8K reasoning $4.4\times$ more than late layers.
4. **Human Sleep & 64-Channel Cortical EEG Bridge:** In `PhysioNet CAP Sleep` ($n=336$ clean 30 s epochs), Deep NREM triggers a Delta slow-wave redundancy surge ($\Omega = 2.940$ vs. Awake $2.205$ bits, $p = 3.67 \times 10^{-6}$) and a $2.4\times$ drop in **Synergy Throughput Rate** ($59.2 \to 24.7\text{ bits/s}$, $p = 2.41 \times 10^{-20}$); in 64-ch `EEGBCI`, correlation-RG climbs $+0.236\text{–}0.261$ over random pairing ($+0.10\text{–}0.12$).

| Multi-Bit Quantization Collapse | Human Sleep & 64-ch Cortex EEG | Cross-Substrate Synergy Map |
| :---: | :---: | :---: |
| ![Quantization Collapse](figures/fig5_exp2_quantization_collapse.png) | ![Human EEG](figures/fig6_exp3_human_eeg.png) | ![Cross-Substrate Bridge](figures/fig7_cross_substrate_bridge.png) |

---

## Repository Structure

```text
├── pyproject.toml                       # Project dependencies (Python 3.12 + CUDA 12.8)
├── LICENSE                              # MIT License
├── README.md                            # Repository guide & reproduction commands
├── REPORT.md                            # Complete technical report
├── paper/
│   ├── main.pdf                         # Compiled publication-ready academic paper PDF (14 pages)
│   ├── main.tex                         # Complete LaTeX manuscript (arXiv / Overleaf ready)
│   ├── references.bib                   # Complete BibTeX bibliography
│   ├── Makefile                         # pdflatex + bibtex build script
│   ├── PAPER.md                         # English academic paper (GitHub Markdown)
│   └── PAPER_ZH.md                      # 中文完整学术论文 (GitHub Markdown)
├── src/
│   ├── info_theory.py                   # Scalar & Block-Gaussian O-info, Copula, KSG k-NN, Discrete O-info
│   ├── rg.py                            # Bialek Sign-Aligned Sum-RG, Block-Partition RG, Null/Anti-RG
│   ├── probes.py                        # Isotropic SNR noise injection & vectorized per-group RTN quantization
│   └── data_utils.py                    # WikiText-2 & GSM8K token packing
├── tests/
│   └── test_core.py                     # 8 unit tests verifying analytical identities & RG recovery
├── experiments/
│   ├── exp1_synthetic.py                # Exp 1: Canonical baselines, Hierarchical RG, SNR & XOR validation
│   ├── exp2_llm.py                      # Exp 2: GPT-2 & Qwen3.5-0.8B profiles, heads, RG, SNR & quantization
│   ├── exp3_eeg_bridge.py               # Exp 3: CAP Sleep (12ch), EEGBCI (64ch) & cross-substrate bridge
│   ├── exp4_ablations_and_audit.py      # Exp 4: Automated math/pipeline audit + 4 necessity ablations
│   └── make_figures.py                  # Generates all 8 publication figures (300 DPI PNG + PDF)
├── results/                             # Saved JSON artifacts (exp1_results..exp4_audit_ablations)
└── figures/                             # 8 figures (fig1..fig8 in .png and .pdf)
```

---

## Reproducing All Tests, Experiments, and Figures

Verified on NVIDIA GeForce RTX 5060 (8 GB VRAM, CUDA 13.5 driver) with Python 3.12 and PyTorch `2.11.0+cu128`:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe transformers accelerate safetensors datasets pillow numpy scipy scikit-learn matplotlib seaborn pandas mne tqdm pytest

# 1. Unit tests (analytical identities & RG scale recovery)
.venv\Scripts\pytest.exe tests/test_core.py -v

# 2. Run Experiments 1-4
.venv\Scripts\python.exe -m experiments.exp1_synthetic
$env:HF_HUB_DISABLE_XET="1"
.venv\Scripts\python.exe -u -m experiments.exp2_llm
.venv\Scripts\python.exe -u -m experiments.exp3_eeg_bridge
.venv\Scripts\python.exe -u -m experiments.exp4_ablations_and_audit

# 3. Regenerate figures from results/*.json
.venv\Scripts\python.exe -m experiments.make_figures
```

---

## Citation

```bibtex
@misc{david2026rgsynergy,
  title={Correlation-Space Renormalization Group and Precision-Probed High-Order Synergy Across Large Language Models and Human Cortical EEG},
  author={David},
  year={2026},
  howpublished={\url{https://github.com/wanna-code12138/rg-synergy-probe}}
}
```
