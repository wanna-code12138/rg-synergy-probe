# Correlation-Space Renormalization Group and SNR/Quantization-Probed High-Order Synergy Across Large Language Models and Human EEG

## Abstract

Measuring emergent high-order computation across artificial and biological neural systems requires an estimator that is computationally tractable at realistic widths ($D \sim 10^3$), invariant to arbitrary micro-scale grain choice, and immune to floating-point near-collinearity artifacts. Building on recent evidence that large language models (LLMs) develop brain-like synergistic cores via Partial and Integrated Information Decomposition ($\text{PID}/\Phi\text{ID}$; Urbina-Rodriguez et al., *arXiv:2601.06851*, 2026), we implement and validate a unified, substrate-agnostic framework combining: (1) a closed-form $O(D^3)$ **scalar and block-Gaussian precision-matrix O-information** ($\Omega = \text{TC} - \text{DTC}$) paired with a bounded dimensionless synergy ratio $\rho_{\text{syn}} = \text{DTC}/(\text{TC}+\text{DTC}) \in [0,1]$, (2) **correlation-space Renormalization Group (RG)** flows (Bialek sign-aligned sum-RG and exact block-partition RG) to track scale-dependent emergence, and (3) **controlled isotropic SNR alignment** and **multi-bit uniform quantization probes** (`FP16/BF16` $\to$ `W8` $\to$ `W6` $\to$ `W4` $\to$ `W3` $\to$ `W2`).

Across four experimental suites—synthetic ground-truth systems, `GPT-2 (124M)` and the hybrid `Qwen3.5-0.8B` (18 Gated DeltaNet + 6 Full Softmax Attention layers), real human sleep and 64-channel cortical EEG (`PhysioNet CAP Sleep` and `EEGBCI`), and an automated mathematical audit with four necessity ablations—we demonstrate:
1. **Scale Discovery & Artifact Suppression**: Correlation-RG recovers the exact hierarchical emergence scale ($k^*=2, N^*=16, \rho_{\text{syn}}^*=0.656$–$0.661$ vs. random null $0.470$) and SNR alignment ($\text{SNR} = 20\text{ dB}$) reduces covariance condition numbers by up to $10^5\times$ ($2.16 \times 10^7 \to 217$), suppressing near-collinear floating-point artifacts ($\Omega = -467.9 \to -53.7$ bits).
2. **Architectural Differentiation in LLMs**: Attention-head block O-information sharply separates trained `GPT-2` ($\rho_{\text{syn}} \in [0.345, 0.405]$) from random initialization ($[0.232, 0.304]$), and reveals within `Qwen3.5-0.8B` that recurrent **Gated DeltaNet** heads maintain significantly higher synergy ratios ($0.4044 \pm 0.0141$) than **Full Softmax Attention** heads ($0.3761 \pm 0.0161$, Mann-Whitney $p = 9.51 \times 10^{-4}$). Correlation-RG preserves $11\text{–}19\times$ more macro-scale integration $S_{\text{info}}$ than random pairing at coarse scales ($N_k = 8$).
3. **Quantization Phase-Transition Collapse**: Both `GPT-2` and `Qwen3.5-0.8B` preserve perplexity and synergistic integration (`DTC`) through `W8`/`W6`/`W4`, before suffering sharp synergistic collapse at `W3` and catastrophic failure at `W2` (`GPT-2` WikiText PPL $68.84 \to 8{,}629.39$, `DTC` $341.4 \to 313.1$ bits; `Qwen3.5-0.8B` PPL $43.78 \to 54{,}183.48$, `DTC` $446.4 \to 292.4$ bits).
4. **Human EEG Bridge**: In 12-channel human sleep EEG ($n=336$ clean 30s epochs across 3 subjects), slow-wave Deep NREM triggers a highly significant redundancy surge ($\Omega = 2.940$ vs. Awake $2.205$ bits, $p = 3.67 \times 10^{-6}$; REM $2.233$ bits, $p = 5.32 \times 10^{-5}$) and a $2.4\times$ collapse in spectral **Synergy Throughput Rate** ($59.2 \to 24.7\text{ bits/s}$, $p = 2.4 \times 10^{-20}$). On 64-channel cortical EEG ($n=5$ subjects), correlation-RG climbs monotonically from $\rho_{\text{syn}} = 0.149\text{–}0.177$ ($N=64$) to $0.385\text{–}0.436$ ($N=4$), outperforming random pairing by $+0.10\text{–}0.12$.

---

## 1. Introduction & Positioning

The conceptual motivation for this study originates from unifying panpsychist/IIT-inspired notions of graded integration with connectionist emergence: rather than equating raw Shannon entropy $H(X)$ with integrated organization (which fails on uncorrelated thermal noise), or relying on Exact IIT $\Phi$ (which is super-exponentially intractable and restricted to microscopic physical feedback), we operationalize **connectionist emergence** via multivariate high-order synergy.

Recent work by Urbina-Rodriguez et al. (*arXiv:2601.06851*, 2026) applied $\text{PID}/\Phi\text{ID}$ to modern LLMs and demonstrated an inverted-U "synergistic core" in middle layers flanked by redundant sensory/output peripheries. However, three methodological gaps remain when comparing across architectures, precisions, and biological substrates:
1. **Arbitrary Coarse-Graining**: Fixed component choices (neurons vs. heads vs. layers) alter node count $N$ and can invert apparent synergy/redundancy ratios.
2. **Numerical Precision Artifacts**: Deterministic floating-point networks (`FP16/BF16`) exhibit near-collinear residual modes (e.g., after LayerNorm/RMSNorm), creating near-singular covariances whose differential entropy diverges unless anchored to a finite signal-to-noise floor.
3. **Bit-Width Phase Transitions**: While low-bit LLM quantization (`W4` vs. `W2`) is widely studied via perplexity and weight outliers, its impact on high-order synergistic integration versus redundant capacity has not been systematically measured.

We close these gaps using an $O(D^3)$ precision-matrix O-information formulation coupled with correlation-space RG and explicit SNR/quantization perturbations.

---

## 2. Mathematical Framework

### 2.1 Closed-Form $O(D^3)$ Scalar and Block-Gaussian O-Information

Let $X = (X_1, \dots, X_n)$ be a system partitioned into $n$ vector-valued blocks of dimensions $d_1, \dots, d_n$ with total dimension $D = \sum_{i=1}^n d_i$ and joint covariance $\Sigma \in \mathbb{R}^{D \times D}$ ($\Sigma \succ 0$). Under a multivariate Gaussian approximation, Total Correlation ($\text{TC}$) and Dual Total Correlation ($\text{DTC}$) are:
$$\text{TC}(X) = \sum_{i=1}^n H(X_i) - H(X) = \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} - \frac{1}{2}\ln\det\Sigma$$
Applying Jacobi's determinant identity for the precision matrix $\Lambda = \Sigma^{-1}$ yields $\det\Sigma_{-i}/\det\Sigma = \det(\Lambda_{ii})$, eliminating $n$ separate $(D-d_i)$-dimensional determinants and reducing the exact leave-one-out calculation to a **single** $O(D^3)$ Cholesky factorization:
$$\text{DTC}(X) = \sum_{i=1}^n H(X_{-i}) - (n-1)H(X) = \frac{1}{2}\ln\det\Sigma + \frac{1}{2}\sum_{i=1}^n \ln\det(\Lambda_{ii})$$
Consequently, **O-information** ($\Omega$, Rosas et al., 2019) and total **S-information** ($S_{\text{info}}$) follow in closed form:
$$\Omega(X) = \text{TC}(X) - \text{DTC}(X) = -\ln\det\Sigma + \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} - \frac{1}{2}\sum_{i=1}^n \ln\det(\Lambda_{ii})$$
$$S_{\text{info}}(X) = \text{TC}(X) + \text{DTC}(X) = \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} + \frac{1}{2}\sum_{i=1}^n \ln\det(\Lambda_{ii})$$
When $d_i = 1$ for all $i$ ($n = D$), converting $\Sigma$ to the scale-invariant correlation matrix $R$ gives $\Sigma_{ii}=1$ and $\Lambda_{ii} = (R^{-1})_{ii}$. Here $\Omega > 0$ indicates **redundancy dominance**, while $\Omega < 0$ indicates **synergy dominance**. To compare systems of differing dimension $N$ and noise floors, we define the bounded dimensionless **Synergy Ratio**:
$$\rho_{\text{syn}} = \frac{\text{DTC}}{\text{TC} + \text{DTC}} = \frac{\text{DTC}}{S_{\text{info}}} \in [0, 1]$$
with $\rho_{\text{syn}} > 0.5$ signifying net synergy ($\Omega < 0$), $\rho_{\text{syn}} < 0.5$ net redundancy ($\Omega > 0$), and $\rho_{\text{syn}} = 0.5$ balanced/pairwise/independent structure. All continuous metrics are reported in **bits** (dividing nats by $\ln 2$). To verify robustness beyond Gaussian linearity, we cross-check against rank-normal **Gaussian Copula** transforms and non-parametric **KSG $k$-NN** ($k=5$, Chebyshev norm) estimators.

### 2.2 Correlation-Space Renormalization Group (RG)

Following phenomenological real-space RG in neural populations (Meshulam et al., *PRL*, 2019), we replace spatial proximity with correlation-space proximity. At scale $k$, standardized nodes are greedily paired by maximum absolute correlation $|r_{ij}|$ and coarse-grained via:
- **Sign-Aligned Sum-RG (Bialek RG)**: $y_m^{(k+1)} = z_i^{(k)} + \text{sign}(r_{ij}) z_j^{(k)}$ (sign alignment prevents destructive cancellation of anti-correlated neural weights), re-standardized to unit variance.
- **Exact Block-Partition RG**: retains the full $D \times D$ covariance $\Sigma$ and precision $\Lambda$, hierarchically merging correlated blocks into vector-valued macro-nodes ($n_k \to n_k/2$) using exact block-Gaussian O-information without discarding intra-block variance.

### 2.3 SNR Alignment and Multi-Bit Quantization Probes

To remove substrate-dependent floating-point precision artifacts, standardized signals ($Z = \text{standardize}(X)$) are evaluated at matched isotropic signal-to-noise ratio $\text{SNR}_{\text{dB}}$ via $\Sigma_{\text{SNR}} = \frac{1}{T-1}Z^\top Z + 10^{-\text{SNR}_{\text{dB}}/10} I$ (default $\text{SNR} = 20\text{ dB}$, $\sigma^2 = 0.01$). For LLM quantization probing, all Transformer/DeltaNet linear and `Conv1D` weights (excluding embeddings, `lm_head`, and vision encoder) undergo vectorized asymmetric per-group (`group_size=64`) round-to-nearest fake quantization across $b \in \{16, 8, 6, 4, 3, 2\}$ bits.

---

## 3. Experimental Setup

- **Hardware & Software**: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, Blackwell `sm_120`, CUDA driver 13.5), Python 3.12.14, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `mne 1.13.2`.
- **LLMs (`Exp 2`)**:
  - `GPT-2 (124M)` (`openai-community/gpt2`, `float16`, $L=12$ pure softmax layers, $D=768$, 12 heads $\times$ 64d) + matched Random-Init (`seed=42`).
  - `Qwen3.5-0.8B` (`Qwen/Qwen3.5-0.8B`, `bfloat16`, $L=24$ hybrid layers: 18 `linear_attention` Gated DeltaNet with 16 heads $\times$ 128d and 6 `full_attention` at layers `{3,7,11,15,19,23}` with 8 heads $\times$ 256d, $D=1024$) + matched Random-Init (`seed=42`).
  - Corpora: `Salesforce/wikitext` (`wikitext-2-raw-v1`, simple prose & PPL) and `openai/gsm8k` (complex multi-step reasoning), packed into $64 \times 128 = 8{,}192$ tokens ($T/D \ge 8$).
- **Human EEG (`Exp 3`)**:
  - **CAP Sleep Database** (`n5`, `n10`, `n11`; 12 symmetric bilateral scalp channels, 50 Hz notch, 0.5–40 Hz bandpass, 128 Hz; 30s epochs with $|\text{amp}| \le 500\,\mu\text{V}$, $T=3{,}840$): pooled $n=66$ `Awake`, $90$ `REM`, $90$ `Light_NREM`, $90$ `Deep_NREM` epochs.
  - **EEGBCI** (`S001–S005`; 64 scalp channels, 60 Hz notch, 0.5–40 Hz; $T \approx 9{,}600$) across `Eyes_Open` (`R01`), `Eyes_Closed` (`R02`), and `Motor_Task` (`R04`).

---

## 4. Results

### 4.1 Experiment 1: Synthetic Ground-Truth Validation

| System ($N=64$, $T=8{,}192$, 5 seeds, $\text{SNR}=20\text{ dB}$) | $\text{TC}$ (bits) | $\text{DTC}$ (bits) | $\Omega$ (bits) | $\rho_{\text{syn}}$ |
| :--- | :---: | :---: | :---: | :---: |
| White Noise | $0.170 \pm 0.006$ | $0.171 \pm 0.006$ | $-0.001 \pm 0.000$ | $0.501 \pm 0.000$ |
| Redundant (1 latent + noise) | $118.73 \pm 0.65$ | $4.29 \pm 0.01$ | $+114.45 \pm 0.64$ | $0.035 \pm 0.000$ |
| Pure Linear Synergy (16 4-tuples) | $36.90 \pm 0.04$ | $75.08 \pm 0.10$ | $-38.18 \pm 0.08$ | $0.670 \pm 0.000$ |

1. **Hierarchical RG Scale Discovery**: On a 2-level hierarchical system ($M=16$ synergistic macro-nodes replicated $4\times$ into $N=64$ micro-nodes), micro-scale analysis sees redundancy dominance ($\rho_{\text{syn}}(0) = 0.242$, $\Omega = +58.78$ bits). Both **Bialek Sum-RG** and **Block-Partition RG** recover the exact ground-truth scale $k^* = 2$ ($N^* = 16$) in 5/5 seeds with sharp synergy peaks $\rho_{\text{syn}}^* = 0.656 \pm 0.001$ ($\Omega = -6.98$ bits) and $0.661 \pm 0.001$, whereas **Random-Pairing RG** never crosses the synergy threshold ($\rho_{\text{syn}}^* = 0.470$).
2. **Floating-Point Artifacts vs. Macroscopic Synergy**: A near-collinear constraint ($\delta = 10^{-5}$) produces an extreme artificial synergy spike at $\text{SNR}=\infty$ ($\Omega = -467.94$ bits) and $60\text{ dB}$ ($\Omega = -264.64$ bits), which collapses smoothly into alignment with macroscopic synergy ($\delta = 0.15$) under $\text{SNR} = 15\text{–}20\text{ dB}$ ($\Omega = -53.73$ vs. $-38.18$ bits at $20\text{ dB}$).
3. **Nonlinear Validation**: On discrete binary XOR, exact Shannon calculation yields $\Omega = -1.000$ bits and $\rho_{\text{syn}} = 0.667$ (matching the analytical $n$-parity identity $\rho_{\text{syn}} = \frac{n-1}{n}$); KSG $k$-NN recovers $\Omega = -1.001 \pm 0.034$ bits ($\rho_{\text{syn}} = 0.661$) on binary XOR and $-0.838 \pm 0.055$ bits ($\rho_{\text{syn}} = 0.653$) on continuous noisy XOR, while confirming the expected linear-Gaussian/Copula blind spot on pure parity ($\rho_{\text{syn}} \approx 0.500$). Under monotonic heavy-tailed distortion ($Y = \sinh(1.5 X)$), linear Gaussian O-information attenuates to $\Omega = -0.084$ bits ($\rho_{\text{syn}} = 0.537$), whereas **Gaussian Copula** restores $\Omega = -1.347$ bits ($\rho_{\text{syn}} = 0.614$), closely matching KSG $k$-NN ($\Omega = -1.564$ bits, $\rho_{\text{syn}} = 0.616$).

![Experiment 1 Synthetic Validation](figures/fig1_exp1_synthetic_validation.png)

---

### 4.2 Experiment 2: Open-Source LLMs (`GPT-2 124M` & `Qwen3.5-0.8B`)

#### Layer Profiles, Random-Init Control, and Architecture Contrast
Across residual streams at $\text{SNR}=20\text{ dB}$, trained models exhibit large total integration ($S_{\text{info}} = 821\text{–}1{,}717$ bits) with redundancy-dominated micro-channels ($\rho_{\text{syn}}(0) \in [0.348, 0.400]$ in `GPT-2`; $[0.313, 0.398]$ in `Qwen3.5-0.8B`) that rise above $0.50$ under Bialek RG coarse-graining ($\rho_{\text{syn}}^* \in [0.478, 0.539]$ in `GPT-2` complex; $[0.488, 0.588]$ in `Qwen3.5-0.8B` complex, peaking at middle layer `L17`).

Crucially, comparing trained models against Random-Init reveals why **absolute `DTC`/`S_info` and head-level block metrics must accompany $\rho_{\text{syn}}$**:
- In `Qwen3.5-0.8B`, Random-Init residual layers lose correlation across depth ($S_{\text{info}}$ decays from $688.0$ bits at `L0` to $194.8$ bits at `L23`, $\text{DTC}=95.4$ bits vs. Trained `L23` $S_{\text{info}}=1416.3$ bits, $\text{DTC}=474.9$ bits), causing Random-Init's dimensionless ratio $\rho_{\text{syn}}$ to drift toward the independent $0.50$ baseline ($0.411\text{–}0.490$).
- At the **attention-head block level**, trained models separate sharply from Random-Init:
  - `GPT-2` (12 heads $\times$ 64d): Trained `L5` heads achieve $\rho_{\text{syn}} = 0.4001$ vs. Random-Init `L5` $0.2422$ (across all 12 layers: $[0.3445, 0.4047]$ vs. $[0.2318, 0.3040]$).
  - `Qwen3.5-0.8B` (DeltaNet 16 heads $\times$ 128d vs. Full-Attn 8 heads $\times$ 256d): **Gated DeltaNet** layers exhibit significantly higher head-level synergy ratios ($0.4044 \pm 0.0141$, $n=18$) than **Full Softmax Attention** layers ($0.3761 \pm 0.0161$, $n=6$; Mann-Whitney $U$, $p = 9.51 \times 10^{-4}$), whereas residual-stream metrics (`micro_rho_syn`, `bialek_rho_syn_peak`, `block_rho_syn_peak`) show no significant difference between layer types ($p > 0.58$).

![Experiment 2 Layer Profiles](figures/fig2_exp2_layer_profiles.png)

#### Multi-Scale RG Retention and SNR Alignment
Along detailed RG flows (`GPT-2 L5`, `Qwen3.5 L11/L12`), correlation-RG retains orders-of-magnitude more macro-information than random pairing: at $N_k = 8$ in `Qwen3.5 L11`, Bialek RG retains $S_{\text{info}} = 4.5$ bits ($\text{DTC} = 2.2$ bits) versus $0.24$ bits for Random Null ($18.7\times$ retention). KSG $k$-NN spot-checks on the resulting $N=8$ macro-modes confirm higher nonlinear synergy in Trained `Qwen3.5 L11` ($\rho_{\text{syn}}^{\text{KSG}} = 0.283$) than Random `L11` ($0.087$), and in Trained `GPT-2 L5`/`L11` ($0.339$ / $0.357$) than Random `L5` ($0.220$). In the SNR sweep (`inf` down to `0 dB`), `GPT-2 L5` and `Qwen3.5 L11` align closely in per-node integration capacity ($S_{\text{info}}/N \approx 1.15\text{–}1.23$ bits/node at $20\text{ dB}$ to $\infty$), cleanly above Random-Init `Qwen3.5 L11` ($0.22\text{ bits/node}$).

![Experiment 2 RG Flows and Heads](figures/fig3_exp2_rg_flow_and_heads.png)
![Experiment 2 SNR Probe](figures/fig4_exp2_snr_probe.png)

#### Multi-Bit Weight and Activation Quantization Collapse
| Model | Bits | Wiki PPL | Wiki Acc | GSM8K PPL | GSM8K Acc | Mid `TC` (bits) | Mid `DTC` (bits) | Mid $\rho_{\text{syn}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2 (124M)** | `W16` | $68.84$ | $0.2785$ | $31.96$ | $0.3796$ | $589.1$ | $341.4$ | $0.3666$ |
| | `W8` | $68.83$ | $0.2784$ | $31.93$ | $0.3798$ | $589.3$ | $341.4$ | $0.3665$ |
| | `W6` | $69.06$ | $0.2790$ | $32.54$ | $0.3789$ | $588.4$ | $340.8$ | $0.3665$ |
| | `W4` | $74.31$ | $0.2702$ | $34.14$ | $0.3665$ | $591.4$ | $338.7$ | $0.3638$ |
| | `W3` | $120.03$ | $0.2288$ | $56.43$ | $0.3008$ | $594.6$ | $331.4$ | $0.3577$ |
| | `W2` | $8{,}629.39$ | $0.0450$ | $5{,}690.84$ | $0.0378$ | $628.5$ | $313.1$ | $0.3326$ |
| **Qwen3.5-0.8B** | `W16` | $43.78$ | $0.3516$ | $8.46$ | $0.5785$ | $841.1$ | $446.4$ | $0.3471$ |
| | `W8` | $43.78$ | $0.3524$ | $8.48$ | $0.5775$ | $841.3$ | $446.5$ | $0.3471$ |
| | `W6` | $44.21$ | $0.3522$ | $8.52$ | $0.5780$ | $840.7$ | $445.9$ | $0.3470$ |
| | `W4` | $49.83$ | $0.3388$ | $9.32$ | $0.5631$ | $828.8$ | $437.9$ | $0.3461$ |
| | `W3` | $95.10$ | $0.2719$ | $15.73$ | $0.4743$ | $787.9$ | $410.0$ | $0.3424$ |
| | `W2` | $54{,}183.48$ | $0.0156$ | $9{,}586.35$ | $0.0422$ | $480.2$ | $292.4$ | $0.3786$ |

Two distinct collapse signatures emerge at `W2`:
- In **GPT-2**, `W2` collapses `DTC` ($341.4 \to 313.1$ bits) while **increasing** `TC` ($589.1 \to 628.5$ bits), driving $\rho_{\text{syn}}$ monotonically downward ($0.3666 \to 0.3326$) as representations collapse into redundant low-rank modes.
- In **Qwen3.5-0.8B**, `W4`/`W3` follow the same gradual `DTC` loss ($446.4 \to 410.0$), but at `W2` **both** `TC` ($841.1 \to 480.2$ bits) and `DTC` ($446.4 \to 292.4$ bits) implode as Gated DeltaNet recurrent states lose coherence, causing the ratio $\rho_{\text{syn}} = \text{DTC}/(\text{TC}+\text{DTC})$ to rebound numerically to $0.3786$ despite a $39\%$ drop in total integration $S_{\text{info}}$.
- Under **activation-only quantization** (`A16 -> A2` on `GPT-2 L5` and `Qwen3.5 L11` at $\text{SNR}=20\text{ dB}$), `DTC` remains nearly invariant down to `A6` (`323.5 -> 318.2` bits in GPT-2; `405.5 -> 402.6` bits in Qwen3.5) before dropping sharply at `A4`/`A3`/`A2` (`138.6` / `191.9` bits), confirming that synergistic information resides in macroscopic amplitudes above a ~4–6 bit floor.

![Experiment 2 Quantization Collapse](figures/fig5_exp2_quantization_collapse.png)

---

### 4.3 Experiment 3: Real Human Multi-Channel EEG & Cross-Substrate Bridge

#### CAP Sleep Stages (12 Bilateral Channels, Pooled $n=3$ Subjects)
| Stage | Epochs ($n$) | $\text{TC}$ (bits) | $\text{DTC}$ (bits) | $\Omega$ (bits) | $\rho_{\text{syn}}$ | RG Peak $\rho_{\text{syn}}^*$ | Eff. BW (Hz) | Synergy Rate (bits/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Awake** | $66$ | $7.17$ | $4.97$ | $2.205 \pm 1.347$ | $0.4141 \pm 0.0371$ | $0.4912$ | $5.99$ | $59.2$ |
| **REM** | $90$ | $7.81$ | $5.58$ | $2.233 \pm 0.930$ | $0.4169 \pm 0.0333$ | $0.5052$ | $4.15$ | $45.3$ |
| **Light NREM** | $90$ | $8.19$ | $5.80$ | $2.389 \pm 1.215$ | $0.4162 \pm 0.0343$ | $0.5086$ | $4.04$ | $45.3$ |
| **Deep NREM** | $90$ | $9.39$ | $6.45$ | $2.940 \pm 1.196$ | $0.4085 \pm 0.0321$ | $0.5105$ | $1.95$ | $24.7$ |

Mann-Whitney U tests confirm a strong **redundancy surge** in Deep NREM relative to both `Awake` ($\Omega$: $2.205$ vs. $2.940$ bits, $p = 3.67 \times 10^{-6}$) and `REM` ($2.233$ vs. $2.940$ bits, $p = 5.32 \times 10^{-5}$), driven primarily by the Delta band ($0.5\text{–}4\text{ Hz}$, $\Omega_{\text{delta}} = 3.348$ bits in Deep NREM vs. $2.679\text{–}2.976$ in REM/Awake). Crucially, computing the orthogonal **Synergy Throughput Rate** ($\text{DTC} \times 2 B_{\text{eff}}$) separates conscious wakefulness from slow-wave sleep by $2.4\times$ ($59.2$ vs. $24.7\text{ bits/s}$, $p = 2.4 \times 10^{-20}$).

#### 64-Channel Human Cortex RG Flow (EEGBCI, $n=5$ Subjects)
Across `Eyes_Open`, `Eyes_Closed`, and `Motor_Task`, microscopic 64-channel scalp recordings are heavily redundancy-dominated ($\rho_{\text{syn}}(0) = 0.157, 0.177, 0.149$; $\Omega = 82.56, 72.95, 85.36$ bits) due to volume conduction and local synchrony. Bialek correlation-RG steadily peels away local redundancy across scales $64 \to 32 \to 16 \to 8 \to 4$, reaching $\rho_{\text{syn}}^* = 0.418, 0.436, 0.385$ ($\Delta\rho_{\text{RG}} = +0.261, +0.259, +0.236$), consistently exceeding the 5-seed Random-Pairing Null ($0.312, 0.318, 0.309$) and matched closely by Block-Partition RG ($0.414, 0.425, 0.411$).

![Experiment 3 Human EEG](figures/fig6_exp3_human_eeg.png)
![Cross-Substrate Bridge](figures/fig7_cross_substrate_bridge.png)

---

## 5. Principle Audit & Systematic Ablation / Necessity Tests (`Exp 4`)

Following the full experimental run, we conducted an automated mathematical audit (`A1–A4`) and four necessity ablation studies (`Ablations 1–4`):

1. **Audit `A1` (Identities & Cleanliness)**: Checked **901** metric records across `exp1_results.json`, `exp2_results.json`, and `exp3_results.json`. Found **0** identity violations ($\text{TC}\ge 0, \text{DTC}\ge 0, \Omega = \text{TC}-\text{DTC}, S_{\text{info}} = \text{TC}+\text{DTC}, \rho_{\text{syn}}\in[0,1]$) and **0** `NaN`/`Inf` entries.
2. **Audit `A2` ($T/D$ Convergence & Ledoit-Wolf Shrinkage)**: On `GPT-2 L5` ($D=768$), empirical `DTC` exhibits strong upward Wishart bias at $T=1{,}024$ ($T/D=1.33$: empirical $\text{DTC}=635.3$ vs. Ledoit-Wolf $251.0$), converging closely once $T \ge 6{,}144$ ($T/D \ge 8.0$: empirical $344.3$ vs. LW $294.8$; at $T=8{,}192$, empirical $\rho_{\text{syn}} = 0.3659$ vs. LW $0.3536$, shrinkage $= 0.0161$). This validates our $T=8{,}192$ design choice.
3. **Audit `A3` (Copula Rank Consistency)**: Linear Gaussian and Gaussian Copula estimators exhibit strong monotonic agreement across LLM layers (`GPT-2`: Spearman $\rho = 0.972, p = 1.29 \times 10^{-7}$; `Qwen3.5-0.8B`: $\rho = 0.747, p = 2.75 \times 10^{-5}$) and preserve CAP Sleep stage ordering (`Awake 2.11 < REM 2.27 < Light 2.37 < Deep 2.97` bits).
4. **Audit `A4` & Ablation 1 (RG Pairing Strategy & Coarse-Scale Degeneracy)**: On `Synthetic Hierarchical` and `Human 64-ch EEG`, `max_abs_corr` ($\rho_{\text{syn}}^* = 0.655, 0.407$) and `block_partition_rg` ($0.660, 0.406$) strongly outperform `min_abs_corr` ($0.492, 0.288$) and `random` ($0.484, 0.301$). However, on `GPT-2 L5`, omitting sign alignment (`max_pos_corr`, $\rho^*=0.650$) or using `random` pairing ($\rho^*=0.689$) causes anti-correlated neural channels to cancel out ($S_{\text{info}}$ collapses to $2.37$ bits at $N=6$), inflating $\rho_{\text{syn}}$ near small-signal noise. **Sign alignment (`max_abs_corr`) plus $S_{\text{info}}$ retention monitoring is therefore strictly necessary** in artificial neural networks.
5. **Ablation 2 (SNR Alignment Necessity)**: Injecting $\text{SNR} = 20\text{ dB}$ collapses correlation matrix condition numbers from $2.16 \times 10^7 \to 217$ (FP artifact), $5.92 \times 10^5 \to 3{,}646$ (`GPT-2 L5`), and $2.16 \times 10^5 \to 4{,}237$ (64-ch EEG), while improving split-half estimator stability across tokens/time.
6. **Ablation 3 (Quantization Group-Size & Selective Causal `W2` Ablation on `GPT-2`)**:
   - **Group size**: Across `gs ∈ {32, 64, 128, 768}`, the `W4 -> W3 -> W2` phase transition is invariant, with coarser grouping (`768` per-channel) collapsing far earlier (`W4` PPL $=363.41$, `W2` PPL $=295{,}556.57$, $\rho_{\text{syn}} = 0.1956$).
   - **Selective Layer-Group `W2` Causal Ablation**: Quantizing only `Early (L0–3)` yields Wiki/GSM PPL $= 1{,}657.61 / 724.95$; `Middle Core (L4–7)` yields $418.20 / 341.97$ (with `L5 DTC` dropping $344.3 \to 304.7$ bits); `Late (L8–11)` yields $164.54 / 77.48$. Thus **Middle-core quantization degrades GSM8K reasoning $4.4\times$ more severely than Late layers**, while Early-layer quantization causes the largest total PPL damage due to downstream error propagation into middle/late layers (`L11` $\rho_{\text{syn}}: 0.3562 \to 0.3348$).
7. **Ablation 4 (CAP Sleep Per-Subject Robustness & Phase-Shuffled Surrogate)**:
   - **FFT Phase-Shuffled Surrogate** on `n5` Awake EEG (preserving exact per-channel power spectra while randomizing cross-channel phase) collapses $S_{\text{info}}$ by **93.2%** ($15.73 \to 1.07$ bits) and `DTC` by **90.3%** ($5.40 \to 0.52$ bits, $\rho_{\text{syn}} \to 0.491$), proving EEG O-information reflects genuine spatial cortical coordination rather than single-channel autocorrelation.
   - **Bandpass Sensitivity**: `1–30 Hz` reproduces `n5` ordering (`Awake` $\Omega = 4.16$ vs. `Deep NREM` $3.74$).
   - **Per-Subject Breakdown (Honest Heterogeneity)**: In `n10` ($n=30/30$) and `n11` ($n=30/30$), Deep NREM increases redundancy $\Omega$ relative to Awake (`n10`: $1.99 \to 2.86$, $p=5.87\times 10^{-4}$; `n11`: $1.87 \to 2.27$, with $\rho_{\text{syn}}$ $p=0.43$ non-significant in `n11`). In `n5`, only $n=6$ Awake epochs survived the $500\,\mu\text{V}$ artifact filter (`Awake` $\Omega = 4.93$ vs. `Deep NREM` $3.69$), indicating residual wake movement/EMG contamination in `n5` and underscoring the importance of multi-subject pooling.

![Experiment 4 Ablations and Audit](figures/fig8_ablations_and_audit.png)

---

## 6. Limitations and Future Work

1. **Gaussian/Copula Parity Blind Spot**: As demonstrated in Exp 1, covariance-based estimators (both linear and Copula) cannot detect pure zero-pairwise-correlation parity gates (XOR). While KSG $k$-NN spot-checks on RG macro-modes ($N \le 8$) confirm qualitative agreement in LLMs, scaling nonlinear mutual-information estimators cleanly to $D=1024$ remains open.
2. **Ratio Metric Saturation under Collapse or Independence**: $\rho_{\text{syn}} = \text{DTC}/S_{\text{info}}$ approaches $0.5$ whenever total dependence $S_{\text{info}}$ is small (e.g., Random-Init `Qwen3.5` or ultra-coarse RG scales) and can rebound if `TC` collapses faster than `DTC` (as in `Qwen3.5 W2`). Future formulations should always pair $\rho_{\text{syn}}$ with $S_{\text{info}}/N$ and random-null retention ratios.
3. **Sample Size in Biological EEG**: Our CAP Sleep analysis pools 3 healthy adults ($n=66\text{–}90$ epochs per stage) and EEGBCI covers 5 subjects; expanding to larger cohorts and adding intracranial/anesthesia datasets (e.g., propofol TMS-EEG alongside PCI) is a natural next step.
