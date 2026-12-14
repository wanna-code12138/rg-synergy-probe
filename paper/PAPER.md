# Correlation-Space Renormalization Group and Precision-Probed High-Order Synergy Across Large Language Models and Human Cortical EEG

**Author:** David (`wangyan0297@outlook.com`)  
**Repository:** [wanna-code12138/rg-synergy-probe](https://github.com/wanna-code12138/rg-synergy-probe) | **PDF:** [main.pdf](main.pdf) | **LaTeX Source:** [main.tex](main.tex) | **中文版本:** [PAPER_ZH.md](PAPER_ZH.md)

---

## Abstract

Quantifying emergent high-order computation across both artificial neural networks and biological brains demands multivariate information measures that scale cleanly to realistic widths ($D \sim 10^3$), avoid arbitrary component-granularity bias, and resist floating-point collinearity artifacts. Building on recent evidence that large language models (LLMs) develop brain-like synergistic cores under Partial and Integrated Information Decomposition ($\text{PID}/\Phi\text{ID}$; Urbina-Rodriguez et al., 2026), we introduce a unified, substrate-agnostic framework combining: (1) an exact $\mathcal{O}(D^3)$ **scalar and block-Gaussian precision-matrix O-information** ($\Omega = \text{TC} - \text{DTC}$) paired with a bounded dimensionless synergy ratio $\rho_{\text{syn}} = \text{DTC}/(\text{TC}+\text{DTC}) \in [0,1]$, (2) **correlation-space Renormalization Group (RG)** flows (sign-aligned Bialek sum-RG and single-factorization exact block-partition RG) to track scale-dependent emergence, and (3) **controlled isotropic SNR alignment** alongside **multi-bit uniform quantization probing** (`FP16/BF16` $\to$ `W8` $\to$ `W6` $\to$ `W4` $\to$ `W3` $\to$ `W2`).

Across four experimental suites—synthetic ground-truth systems, `GPT-2 (124M)` and the hybrid `Qwen3.5-0.8B` (18 Gated DeltaNet + 6 Full Softmax Attention layers), real human sleep and 64-channel cortical EEG (`PhysioNet CAP Sleep` and `EEGBCI`), and an automated mathematical audit with four necessity ablations—we obtain four primary findings:
1. **Scale Discovery & Artifact Suppression:** Correlation-space RG recovers the exact ground-truth hierarchical emergence scale ($k^*=2, N^*=16, \rho_{\text{syn}}^* = 0.656\text{--}0.661$ vs. random null $0.470$), while SNR alignment ($20\text{ dB}$) reduces correlation condition numbers by up to $10^5\times$ ($2.16\times 10^7 \to 217$), eliminating spurious collinear singularities ($\Omega = -467.94 \to -53.73$ bits).
2. **Head-Level & Hybrid Architecture Differentiation in LLMs:** Head-level block O-information sharply separates trained `GPT-2` ($\rho_{\text{syn}} \in [0.345, 0.405]$) from random initialization ($[0.232, 0.304]$), and reveals within `Qwen3.5-0.8B` that recurrent *Gated DeltaNet* heads sustain higher synergy ratios ($0.4044 \pm 0.0141$) than *Full Softmax Attention* heads ($0.3761 \pm 0.0161$, Mann–Whitney $p = 9.51 \times 10^{-4}$), while correlation-RG preserves $11\text{–}19\times$ more macro-scale integration $S_{\text{info}}$ than random pairing at $N_k=8$.
3. **Multi-Bit Quantization Phase Transition:** Both models remain stable through `W4`, then lose synergistic `DTC` at `W3` and collapse at `W2` (`GPT-2` WikiText PPL $68.84 \to 8{,}629.39$, `DTC` $341.4 \to 313.1$ bits; `Qwen3.5-0.8B` PPL $43.78 \to 54{,}183.48$, `DTC` $446.4 \to 292.4$ bits).
4. **Human Cortical & Sleep EEG Bridge:** In human sleep EEG ($n=336$ clean 30 s epochs across 3 subjects), slow-wave Deep NREM induces a strong redundancy surge ($\Omega = 2.940$ vs. Awake $2.205$ bits, $p = 3.67\times 10^{-6}$; REM $2.233$ bits, $p = 5.32\times 10^{-5}$) and a $2.4\times$ drop in spectral *Synergy Throughput Rate* ($59.2 \to 24.7\text{ bits/s}$, $p = 2.41\times 10^{-20}$), while 64-channel cortical EEG ($n=5$ subjects) exhibits monotonic RG synergy gain ($0.149\text{--}0.177 \to 0.385\text{--}0.436$), exceeding random pairing by $+0.10\text{--}0.12$.

---

## 1. Introduction

A central question spanning computational neuroscience, statistical physics, and mechanistic interpretability is how distributed networks of simple units generate macro-scale, irreducible collective computation—the hallmark of *connectionist emergence*. Classical Shannon entropy $H(X)$ measures marginal uncertainty rather than integration: an ideal gas or independent Gaussian white noise maximizes entropy while exhibiting zero functional coordination, whereas a rigid crystal minimizes entropy with maximal redundancy. Integrated Information Theory (IIT) formalizes irreducibility via $\Phi$, yet exact $\Phi$ suffers super-exponential combinatorial explosion over bipartitions and restricts integration to physical recurrent hardware, rendering feed-forward deep networks formally zero-$\Phi$ and limiting exact evaluation to $N \lesssim 20$ binary gates.

To bridge continuous neural computation and high-order information theory without combinatorial partition searches, multivariate extensions of mutual information—specifically **Partial Information Decomposition (PID)**, **Integrated Information Decomposition ($\Phi\text{ID}$)**, and **O-information** ($\Omega$)—quantify the net balance between *redundancy* ($\Omega > 0$) and *synergy* ($\Omega < 0$). Neuroimaging studies established that human association cortices form a high-synergy core compared to redundant sensory-motor peripheries (Luppi et al., 2022), and Urbina-Rodriguez et al. (2026) recently demonstrated via $\text{PID}/\Phi\text{ID}$ that modern LLMs develop an analogous middle-layer synergistic core that drives behavior and learning efficiency.

Despite this progress, three foundational measurement challenges hinder rigorous comparisons across architectures, bit-precisions, and biological substrates:
1. **Scale Ambiguity:** Multivariate synergy depends sensitively on coarse-graining grain size (individual neurons/hidden channels vs. attention heads vs. cortical lobes).
2. **Floating-Point Near-Collinearity Artifacts:** Deterministic `FP16/BF16` activations after normalization layers (LayerNorm/RMSNorm) contain nearly linearly dependent subspaces whose differential entropy diverges toward $-\infty$ unless anchored to a matched SNR.
3. **Quantization Collapse Dynamics:** Low-bit post-training quantization (`W4` vs. `W2`) is typically diagnosed by perplexity or weight outliers, leaving open whether quantization degrades redundant capacity first before triggering a sharp phase transition in synergistic integration.

### Contributions
- **Closed-Form $\mathcal{O}(D^3)$ Scalar & Block-Gaussian O-Information:** Using Jacobi's determinant identity on $\Lambda = \Sigma^{-1}$, we derive a single-Cholesky estimator for both scalar channels and arbitrary vector blocks, cross-checked against Gaussian Copula and KSG $k$-NN estimators.
- **Correlation-Space Renormalization Group (RG):** Adapting Bialek's phenomenological RG with sign alignment for signed neural activations alongside a single-factorization exact Block-Partition RG, we locate intrinsic emergence scales and track macro-information retention relative to random-pairing nulls.
- **Hybrid-LLM Architecture & Multi-Bit Quantization Probing:** Evaluating `GPT-2 (124M)` and `Qwen3.5-0.8B` (18 Gated DeltaNet + 6 Full Attention layers), we reveal significant head-level synergy differences between recurrent linear attention and softmax attention, and map joint perplexity/synergy collapse from `W16` to `W2` alongside selective `W2` layer-group causal ablations.
- **Human EEG Cross-Substrate Bridge & Full Methodological Audit:** Applying the identical pipeline to 12-channel sleep EEG (`CAP Sleep`) and 64-channel cortical EEG (`EEGBCI`), we place biological and silicon systems in one dimensionless coordinate space and verify every component via four automated audits and four necessity ablations.

---

## 2. Related Work

- **Integrated Information, PCI, and Multivariate Synergy:** The Perturbational Complexity Index (PCI; Casali et al., 2013) approximates IIT by compressing TMS-evoked EEG responses via Lempel–Ziv complexity, separating conscious wakefulness and dreaming from deep NREM sleep and anesthesia; analogous anesthetic collapse occurs in *Drosophila* LFPs (Leung et al., 2021). Rosas et al. (2019) introduced O-information ($\Omega$) to circumvent the super-exponential PID lattice (Williams & Beer, 2010), and Luppi et al. (2022) identified a human fronto-parietal synergistic core via $\Phi\text{ID}$.
- **Synergy in Artificial Neural Networks and LLMs:** Proca et al. (2024) showed multi-task training drives synergy while dropout increases redundancy. Urbina-Rodriguez et al. (2026) applied $\Phi\text{ID}$ to Llama, Gemma, Qwen, and DeepSeek, discovering a brain-like middle-layer synergistic core. We adopt this work as our baseline and extend it with correlation-space RG, SNR regularization, quantization probing, and hybrid Gated DeltaNet (Yang et al., 2025) vs. softmax comparisons.
- **Renormalization Group and Coarse-Graining:** Variational RG mappings to RBMs (Mehta & Schwab, 2014) and mutual-information RG (Koch-Janusz & Ringel, 2018) connect statistical physics with deep learning. Meshulam et al. (2019) introduced phenomenological correlation-space RG on neuronal ensembles, while Hoel (2017) formalized causal emergence across scales.

---

## 3. Theoretical Framework and Methodology

### 3.1 Closed-Form $\mathcal{O}(D^3)$ Scalar and Block-Gaussian O-Information

Consider $X \in \mathbb{R}^D$ partitioned into $n \ge 2$ disjoint vector-valued nodes $X = (X_1, \dots, X_n)$ of dimensions $d_1, \dots, d_n$ ($\sum_{i=1}^n d_i = D$), with joint covariance $\Sigma \succ 0$ and precision matrix $\Lambda = \Sigma^{-1}$. Let $\Sigma_{ii}, \Lambda_{ii} \in \mathbb{R}^{d_i \times d_i}$ denote the $i$-th diagonal blocks.

**Proposition 1 (Single-Factorization Block-Gaussian O-Information).** *Under $X \sim \mathcal{N}(\mu, \Sigma)$, Total Correlation ($\text{TC}$), Dual Total Correlation ($\text{DTC}$), O-information ($\Omega$), and S-information ($S_{\text{info}}$) are given exactly in $\mathcal{O}(D^3)$ time from a single Cholesky factorization of $\Sigma$ by:*
$$\text{TC}(X) = \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} - \frac{1}{2}\ln\det\Sigma$$
$$\text{DTC}(X) = \frac{1}{2}\ln\det\Sigma + \frac{1}{2}\sum_{i=1}^n \ln\det\Lambda_{ii}$$
$$\Omega(X) = \text{TC}(X) - \text{DTC}(X) = -\ln\det\Sigma + \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} - \frac{1}{2}\sum_{i=1}^n \ln\det\Lambda_{ii}$$
$$S_{\text{info}}(X) = \text{TC}(X) + \text{DTC}(X) = \frac{1}{2}\sum_{i=1}^n \ln\det\Sigma_{ii} + \frac{1}{2}\sum_{i=1}^n \ln\det\Lambda_{ii}$$
*All four quantities are invariant under arbitrary invertible block-diagonal rescalings $X_i \mapsto A_i X_i$, and $\Omega(X_1, X_2) \equiv 0$ for $n=2$.*

*Proof sketch.* Using $H(\mathcal{N}(0,C)) = \frac{k}{2}\ln(2\pi e) + \frac{1}{2}\ln\det C$, the $\frac{1}{2}\ln(2\pi e)$ terms cancel identically in $\text{TC}$. By Jacobi's complementary minor identity on $\Lambda = \Sigma^{-1}$, $\det(\Lambda_{ii}) = \det(\Sigma_{-i,-i})/\det(\Sigma)$, so $H(X_{-i}) - H(X) = -\frac{d_i}{2}\ln(2\pi e) + \frac{1}{2}\ln\det\Lambda_{ii}$; summing over $i=1\dots n$ and adding $H(X)$ yields $\text{DTC}$ and cancels all $(2\pi e)$ constants. Under block rescaling $A = \text{blkdiag}(A_1,\dots,A_n)$, $\ln\det\Sigma'_{ii}$ shifts by $+2\ln|\det A_i|$ while $\ln\det\Lambda'_{ii}$ shifts by $-2\ln|\det A_i|$, cancelling identically. For $n=2$, $\det\Lambda_{11} = \det\Sigma_{22}/\det\Sigma$ and $\det\Lambda_{22} = \det\Sigma_{11}/\det\Sigma$, giving $\text{DTC}=\text{TC}=I(X_1;X_2)$ and $\Omega=0$. $\square$

For scalar nodes ($d_i=1, n=D$), normalizing $\Sigma$ to correlation $R$ gives $\text{TC} = -\frac{1}{2}\ln\det R$ and $\text{DTC} = \frac{1}{2}\ln\det R + \frac{1}{2}\sum_i \ln(R^{-1})_{ii}$. All continuous metrics are converted to **bits** (dividing by $\ln 2$), and we define the bounded dimensionless **Synergy Ratio**:
$$\rho_{\text{syn}} = \frac{\text{DTC}}{\text{TC} + \text{DTC}} = \frac{\text{DTC}}{S_{\text{info}}} \in [0, 1]$$
where $\rho_{\text{syn}} > 0.5$ denotes net synergy ($\Omega < 0$), $\rho_{\text{syn}} < 0.5$ net redundancy ($\Omega > 0$), and $\rho_{\text{syn}} = 0.5$ balanced/independent structure.

**Proposition 2 (Analytical Bounds for Discrete $n$-Parity and $n$-Copy Systems).** *For $n \ge 2$ uniform binary variables, an $n$-way parity gate ($X_n = \bigoplus_{i=1}^{n-1} X_i$) achieves $\text{TC}=1\text{ bit}$, $\text{DTC}=n-1\text{ bits}$, $\Omega=-(n-2)\text{ bits}$, and $\rho_{\text{syn}} = \frac{n-1}{n}$ ($\frac{2}{3}$ for 3-bit XOR). An $n$-copy redundant system achieves $\text{TC}=n-1\text{ bits}$, $\text{DTC}=1\text{ bit}$, $\Omega=+(n-2)\text{ bits}$, and $\rho_{\text{syn}} = \frac{1}{n}$ ($\frac{1}{3}$ for $n=3$).*

To cross-check non-Gaussian dependencies, we pair linear Gaussian O-information with rank-normal **Gaussian Copula** transforms and non-parametric **KSG $k$-NN** ($k=5$, Chebyshev norm) on low-dimensional systems and coarsened RG macro-modes ($N_k \le 8$).

### 3.2 Correlation-Space Renormalization Group (RG)
1. **Sign-Aligned Bialek Sum-RG:** Greedily pairs variables in descending order of $|C_{ij}|$ via $y_m^{(k+1)} = z_i^{(k)} + \text{sign}(C_{ij}) z_j^{(k)}$, re-standardizing to unit variance at each step down to $N_k \ge 4$ (or $3$ for 12-ch EEG). Sign alignment prevents destructive cancellation of anti-correlated neural activations.
2. **Exact Block-Partition RG:** Precomputes $R$ and $\Lambda = R^{-1}$ *once*, then hierarchically merges block pairs maximizing $(C_{\text{blk}})_{ab} = (M^\top |R| M)_{ab}$ and evaluates exact block-Gaussian O-information via Proposition 1.

Intrinsic emergence scale $k^*$ maximizes $\rho_{\text{syn}}(k)$ subject to $S_{\text{info}}(k)/N_k \ge 0.02\text{ bits/node}$.

### 3.3 SNR Alignment, Multi-Bit Quantization, and Synergy Throughput Rate
- **Isotropic SNR Alignment:** $\Sigma_{\text{SNR}} = \frac{1}{T-1}Z^\top Z + 10^{-\text{SNR}_{\text{dB}}/10}I$ (default $\text{SNR} = 20\text{ dB}$, $\sigma^2 = 0.01$).
- **Uniform RTN Weight Quantization:** Vectorized asymmetric per-group (`group_size=64`) fake quantization across $b \in \{16, 8, 6, 4, 3, 2\}$ bits on all Transformer/DeltaNet linear and `Conv1D` weights (skipping embeddings, `lm_head`, vision).
- **Orthogonal Depth vs. Rate:** For EEG 30 s epochs, effective spectral bandwidth $B_{\mathrm{eff}} = \langle (\int P_c(f)\,df)^2 / \int P_c(f)^2\,df \rangle_c$ over $0.5\text{–}40\text{ Hz}$ yields **Synergy Throughput Rate** $\text{Rate}_{\text{DTC}} = 2 B_{\text{eff}} \cdot \text{DTC}$ ($\text{bits/s}$).

---

## 4. Experimental Setup

Executed on an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, Blackwell `sm_120`), Python 3.12.14, PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `mne 1.13.2`.
- **Exp 1 (Synthetic, $T=8{,}192$, 5 seeds):** Canonical $N=64$ baselines; 2-level hierarchical system ($M=16 \to N=64$); near-collinear FP artifact ($\delta=10^{-5}$) vs. macroscopic synergy ($\delta=0.15$); nonlinear XOR & $\sinh(1.5 X)$ ($T=4{,}096$).
- **Exp 2 (LLMs):** `GPT-2 (124M)` (`float16`, 12 softmax layers, $D=768$, 12 heads $\times$ 64d) and `Qwen3.5-0.8B` (`bfloat16`, 24 hybrid layers: 18 Gated DeltaNet 16 heads $\times$ 128d + 6 Full Attention 8 heads $\times$ 256d, $D=1024$) + Random-Init (`seed=42`). Corpora: `WikiText-2` (`simple`) and `GSM8K` (`complex`), $T=8{,}192$ tokens ($64 \times 128$, $T/D \ge 8$).
- **Exp 3 (Human EEG):** `PhysioNet CAP Sleep` (`n5, n10, n11`; 12 bilateral scalp channels, 128 Hz, 50 Hz notch, 0.5–40 Hz bandpass, $|\text{amp}| \le 500\,\mu\text{V}$): $n=66$ `Awake`, $90$ `REM`, $90$ `Light_NREM`, $90$ `Deep_NREM` 30 s epochs. `PhysioNet EEGBCI` (`S001–S005`; 64 channels, 60 Hz notch, 0.5–40 Hz) across `Eyes_Open`, `Eyes_Closed`, and `Motor_Task`.
- **Exp 4 (Audit & Ablations):** Automated identity/NaN checks; $T/D$ convergence vs. Ledoit-Wolf shrinkage; Copula Spearman checks; RG pairing ablations; split-half SNR stability; GPT-2 group-size and selective `Early/Mid/Late W2` causal ablation; CAP Sleep per-subject and FFT phase-shuffled surrogate controls.

---

## 5. Results

### 5.1 Experiment 1: Synthetic Ground-Truth Validation

| System / Benchmark | Estimator / Method | $\text{TC}$ (bits) | $\text{DTC}$ (bits) | $\Omega$ (bits) | $\rho_{\text{syn}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| White Noise ($N=64$) | Gaussian (20 dB) | $0.170 \pm 0.006$ | $0.171 \pm 0.006$ | $-0.001 \pm 0.000$ | $0.501 \pm 0.000$ |
| Redundant ($N=64$) | Gaussian (20 dB) | $118.73 \pm 0.65$ | $4.29 \pm 0.01$ | $+114.45 \pm 0.64$ | $0.035 \pm 0.000$ |
| Linear Synergy ($N=64$) | Gaussian (20 dB) | $36.90 \pm 0.04$ | $75.08 \pm 0.10$ | $-38.18 \pm 0.08$ | $0.670 \pm 0.000$ |
| Hierarchical ($64 \to 16$) | Micro ($k=0, N=64$) | $86.30 \pm 0.11$ | $27.52 \pm 0.02$ | $+58.78 \pm 0.09$ | $0.242 \pm 0.000$ |
| Hierarchical ($64 \to 16$) | Bialek Sum-RG ($k^*=2$) | $7.67 \pm 0.02$ | $14.65 \pm 0.05$ | $-6.98 \pm 0.05$ | **0.656 ± 0.001** |
| Hierarchical ($64 \to 16$) | Block-Part. RG ($k^*=2$) | $25.19 \pm 0.04$ | $49.17 \pm 0.12$ | $-23.98 \pm 0.09$ | **0.661 ± 0.001** |
| Hierarchical ($64 \to 16$) | Random-Pairing Null | — | — | — | $0.470 \pm 0.017$ |
| FP Artifact ($\delta=10^{-5}$) | Unaligned ($\text{SNR}=\infty$) | $253.21 \pm 0.03$ | $721.15 \pm 0.05$ | $-467.94 \pm 0.06$ | $0.740 \pm 0.000$ |
| FP Artifact ($\delta=10^{-5}$) | SNR-Aligned (20 dB) | $45.43 \pm 0.02$ | $99.16 \pm 0.05$ | $-53.73 \pm 0.07$ | $0.686 \pm 0.000$ |
| Binary XOR ($N=3$) | Discrete / KSG $k$-NN | $1.000 / 1.053$ | $2.000 / 2.054$ | $-1.000 / -1.001$ | $0.667 / 0.661$ |
| Binary XOR ($N=3$) | Linear Gauss / Copula | $0.000 / 0.001$ | $0.000 / 0.001$ | $0.000 / 0.000$ | $0.501 / 0.499$ |
| $\sinh$-Distorted Synergy | Linear Gauss | $0.495 \pm 0.124$ | $0.579 \pm 0.160$ | $-0.084 \pm 0.036$ | $0.537 \pm 0.008$ |
| $\sinh$-Distorted Synergy | Copula / KSG $k$-NN | $2.284 / 2.587$ | $3.631 / 4.151$ | $-1.347 / -1.564$ | $0.614 / 0.616$ |

![Figure 1: Experiment 1 Synthetic Validation](../figures/fig1_exp1_synthetic_validation.png)

### 5.2 Experiment 2: Layer Profiles, Head Synergy, and Hybrid Attention in LLMs

| Model / Comparison | Condition / Subset | $\text{DTC}$ (bits) | $S_{\text{info}}$ (bits) | Micro $\rho_{\text{syn}}$ | Head / RG Peak $\rho_{\text{syn}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GPT-2` ($L=12, D=768$) | Trained L5 (Mid) | $323.5$ | $884.1$ | $0.3659$ | Head $0.4001$ / RG $0.5265$ |
| `GPT-2` | Random-Init L5 | $438.3$ | $1{,}128.1$ | $0.3886$ | Head $0.2422$ / RG $0.4836$ |
| `GPT-2` | Trained Range (`L0–L11`) | $292.1\text{–}555.3$ | $821.4\text{–}1{,}388.6$ | $0.3483\text{–}0.3999$ | Head $[0.345, 0.405]$ |
| `Qwen3.5-0.8B` ($L=24, D=1024$) | Trained L11 (Full-Attn) | $405.5$ | $1{,}156.0$ | $0.3508$ | Head $0.3576$ / RG $0.5143$ |
| `Qwen3.5-0.8B` | Trained L12 (DeltaNet) | $413.0$ | $1{,}180.0$ | $0.3500$ | Head $0.4106$ / RG $0.5429$ |
| `Qwen3.5-0.8B` | Random-Init L11 | $108.0$ | $227.9$ | $0.4741$ | Head $0.3654$ / RG $0.4959$ |
| `Qwen3.5-0.8B` | DeltaNet ($n=18$) vs. Full ($n=6$) | — | — | $0.3517$ vs. $0.3508$ | Head **0.4044** vs. **0.3761** ($p=9.51\times 10^{-4}$) |

Attention-head block O-information sharply separates trained `GPT-2` from random initialization ($[0.345, 0.405]$ vs. $[0.232, 0.304]$) and demonstrates significantly higher head-level synergy in `Qwen3.5-0.8B`'s Gated DeltaNet layers ($0.4044 \pm 0.0141$) than Full Softmax Attention layers ($0.3761 \pm 0.0161$, $p=9.51\times 10^{-4}$). Along RG flows, correlation-RG preserves $18.7\times$ more $S_{\text{info}}$ at $N_k=8$ in `Qwen3.5 L11` ($4.5$ vs. $0.24$ bits for random null), and KSG $k$-NN confirms higher nonlinear macro-mode synergy in trained `Qwen3.5 L11` ($0.283$ vs. random $0.087$) and `GPT-2 L5` ($0.339$ vs. random $0.220$).

![Figure 2: Experiment 2 Layer Profiles](../figures/fig2_exp2_layer_profiles.png)
![Figure 3: Experiment 2 RG Flow and Heads](../figures/fig3_exp2_rg_flow_and_heads.png)
![Figure 4: Experiment 2 SNR Probe](../figures/fig4_exp2_snr_probe.png)

### 5.3 Experiment 2D: Multi-Bit Quantization Collapse

| Model / Bits | Wiki PPL | Wiki Acc | GSM8K PPL | GSM8K Acc | Mid `TC` (bits) | Mid `DTC` (bits) | Mid $\rho_{\text{syn}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT-2` W16 | $68.84$ | $0.2785$ | $31.96$ | $0.3796$ | $589.1$ | $341.4$ | $0.3666$ |
| `GPT-2` W8 | $68.83$ | $0.2784$ | $31.93$ | $0.3798$ | $589.3$ | $341.4$ | $0.3665$ |
| `GPT-2` W6 | $69.06$ | $0.2790$ | $32.54$ | $0.3789$ | $588.4$ | $340.8$ | $0.3665$ |
| `GPT-2` W4 | $74.31$ | $0.2702$ | $34.14$ | $0.3665$ | $591.4$ | $338.7$ | $0.3638$ |
| `GPT-2` W3 | $120.03$ | $0.2288$ | $56.43$ | $0.3008$ | $594.6$ | $331.4$ | $0.3577$ |
| `GPT-2` W2 | $8{,}629.39$ | $0.0450$ | $5{,}690.84$ | $0.0378$ | $628.5$ | $313.1$ | $0.3326$ |
| `Qwen3.5` W16 | $43.78$ | $0.3516$ | $8.46$ | $0.5785$ | $841.1$ | $446.4$ | $0.3471$ |
| `Qwen3.5` W8 | $43.78$ | $0.3524$ | $8.48$ | $0.5775$ | $841.3$ | $446.5$ | $0.3471$ |
| `Qwen3.5` W6 | $44.21$ | $0.3522$ | $8.52$ | $0.5780$ | $840.7$ | $445.9$ | $0.3470$ |
| `Qwen3.5` W4 | $49.83$ | $0.3388$ | $9.32$ | $0.5631$ | $828.8$ | $437.9$ | $0.3461$ |
| `Qwen3.5` W3 | $95.10$ | $0.2719$ | $15.73$ | $0.4743$ | $787.9$ | $410.0$ | $0.3424$ |
| `Qwen3.5` W2 | $54{,}183.48$ | $0.0156$ | $9{,}586.35$ | $0.0422$ | $480.2$ | $292.4$ | $0.3786$ |

![Figure 5: Experiment 2 Quantization Collapse](../figures/fig5_exp2_quantization_collapse.png)

### 5.4 Experiment 3: Real Human EEG and the Cross-Substrate Bridge

| Dataset / Condition | $n$ | $\text{TC}$ (bits) | $\text{DTC}$ (bits) | $\Omega$ (bits) | $\rho_{\text{syn}}(0)$ | RG Peak $\rho_{\text{syn}}^*$ | Rate (bits/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CAP: Awake | $66$ | $7.17 \pm 1.72$ | $4.97 \pm 0.63$ | $2.205 \pm 1.347$ | $0.414 \pm 0.037$ | $0.491$ | $59.2 \pm 20.5$ |
| CAP: REM | $90$ | $7.81 \pm 1.29$ | $5.58 \pm 0.96$ | $2.233 \pm 0.930$ | $0.417 \pm 0.033$ | $0.505$ | $45.3 \pm 15.3$ |
| CAP: Light NREM | $90$ | $8.19 \pm 1.54$ | $5.80 \pm 0.91$ | $2.389 \pm 1.215$ | $0.416 \pm 0.034$ | $0.509$ | $45.3 \pm 16.4$ |
| CAP: Deep NREM | $90$ | $9.39 \pm 1.45$ | $6.45 \pm 0.80$ | **2.940 ± 1.196** | $0.409 \pm 0.032$ | $0.511$ | **24.7 ± 8.1** |
| EEGBCI: Eyes Open | $5$ | $98.09$ | $15.53$ | $82.56$ | $0.157$ | **0.418** (null $0.312$) | $230.9$ |
| EEGBCI: Eyes Closed | $5$ | $89.96$ | $17.01$ | $72.95$ | $0.177$ | **0.436** (null $0.318$) | $312.6$ |
| EEGBCI: Motor Task | $5$ | $100.37$ | $15.01$ | $85.36$ | $0.149$ | **0.385** (null $0.309$) | $251.5$ |

![Figure 6: Experiment 3 Human EEG](../figures/fig6_exp3_human_eeg.png)
![Figure 7: Cross-Substrate Bridge](../figures/fig7_cross_substrate_bridge.png)

---

## 6. Methodological Audit and Necessity Ablations (Experiment 4)

| Check / Ablation | System / Scope | Verified Outcome |
| :--- | :--- | :--- |
| A1: Identity & NaN Audit | All 901 records (Exp 1–3) | **0 violations**, **0 NaN/Inf** (`passed=True`) |
| A2: Sample $T/D$ vs. LW | `GPT-2 L5` ($D=768$) | $T=1024$: $\text{DTC}=635.3$ (LW $251.0$) $\to$ $T=8192$: $\rho_{\text{syn}}=0.366$ (LW $0.354$) |
| A3: Copula Consistency | `GPT-2` / `Qwen3.5` layers | Spearman $\rho = 0.972$ ($p=1.29\times 10^{-7}$) / $\rho = 0.747$ ($p=2.75\times 10^{-5}$) |
| Abl. 1: RG Pairing | `Qwen3.5 L11`, EEG 64ch | Sign-aligned $S_{\text{RG}}/S_{\text{Null}} = 18.7\times$ ($N=8$); EEG $0.407$ vs. rand $0.301$ |
| Abl. 2: SNR Alignment | FP Artifact / `GPT-2` / EEG | Condition number $2.16\times 10^7 \to 217$ (FP); $5.92\times 10^5 \to 3{,}646$ (`GPT-2`) |
| Abl. 3a: Group Size | `GPT-2` ($gs \in \{32,64,128,768\}$) | `W4->W3->W2` cliff invariant; $gs=768$ PPL $=295{,}556.6$ ($\rho_{\text{syn}}=0.196$) |
| Abl. 3b: Selective `W2` | `GPT-2` Early/Mid/Late | GSM8K PPL: Late $77.5$ $<$ Mid $342.0$ ($4.4\times$) $<$ Early $725.0$ (Base $32.0$) |
| Abl. 4: EEG Surrogate | `n5` Awake vs. FFT-Shuffled | $S_{\text{info}}: 15.73 \to 1.07$ bits ($-93.2\%$); $\text{DTC}: 5.40 \to 0.52$ bits ($\rho_{\text{syn}}=0.491$) |

![Figure 8: Audit and Ablations](../figures/fig8_ablations_and_audit.png)

---

## 7. Discussion, Limitations, and Conclusion

We demonstrate that precision-matrix O-information combined with correlation-space RG and SNR/quantization probes captures multi-scale emergence across silicon and biological networks. We frame these metrics strictly as measures of *distributed synergistic information integration* rather than machine consciousness. Key limitations include: (1) Gaussian/Copula covariance blindness to pure XOR parity; (2) ratio saturation of $\rho_{\text{syn}}$ near $0.5$ under weak dependence or joint `TC/DTC` collapse (`Qwen3.5 W2`), requiring joint reporting with absolute `DTC` and $S_{\text{info}}/N$; and (3) individual EEG heterogeneity (`n5` had only 6 clean Awake epochs with residual muscle noise, whereas `n10` and `n11` drove the Deep NREM redundancy surge).

---

## References
1. Casali, A. G., et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. *Science Translational Medicine*, 5(198), 198ra105.
2. Cobbe, K., et al. (2021). Training verifiers to solve math word problems. *arXiv:2110.14168*.
3. Hoel, E. P. (2017). When the map is better than the territory. *Entropy*, 19(5), 188.
4. Koch-Janusz, M., & Ringel, Z. (2018). Mutual information, neural networks and the renormalization group. *Nature Physics*, 14(6), 578–582.
5. Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E*, 69(6), 066138.
6. Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Analysis*, 88(2), 365–411.
7. Leung, A., et al. (2021). Integrated information structure collapses with anesthesia in *Drosophila melanogaster*. *PLOS Computational Biology*, 17(2), e1008722.
8. Luppi, A. I., et al. (2022). A synergistic core for human brain evolution and cognition. *Nature Neuroscience*, 25(6), 771–782.
9. Mediano, P. A. M., et al. (2021). Towards an extended taxonomy of information dynamics via Integrated Information Decomposition. *arXiv:2109.13186*.
10. Mehta, P., & Schwab, D. J. (2014). An exact mapping between the Variational Renormalization Group and Deep Learning. *arXiv:1410.3831*.
11. Merity, S., et al. (2017). Pointer Sentinel Mixture Models. *ICLR*.
12. Meshulam, L., et al. (2019). Coarse graining, fixed points, and scaling in a large population of neurons. *Physical Review Letters*, 123(17), 178103.
13. Proca, A. M., et al. (2024). Synergistic information supports modality integration and flexible learning in neural networks solving multiple tasks. *PLOS Computational Biology*, 20(6), e1012178.
14. Radford, A., et al. (2019). Language models are unsupervised multitask learners. *OpenAI Technical Report*.
15. Rosas, F. E., et al. (2019). Quantifying high-order interdependencies via multivariate extensions of the mutual information. *Physical Review E*, 100(3), 032305.
16. Schalk, G., et al. (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE Trans. Biomed. Eng.*, 51(6), 1034–1043.
17. Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423.
18. Terzano, M. G., et al. (2001). Atlas, rules, and recording techniques for the scoring of cyclic alternating pattern (CAP) in human sleep. *Sleep Medicine*, 2(6), 537–553.
19. Tononi, G. (2004). An information integration theory of consciousness. *BMC Neuroscience*, 5(1), 42.
20. Tononi, G., et al. (2016). Integrated information theory: from consciousness to its physical substrate. *Nature Reviews Neuroscience*, 17(7), 450–461.
21. Urbina-Rodriguez, P., et al. (2026). A Brain-like Synergistic Core in LLMs Drives Behaviour and Learning. *arXiv:2601.06851*.
22. Williams, P. L., & Beer, R. D. (2010). Nonnegative decomposition of multivariate information. *arXiv:1004.2515*.
23. Yang, S., Kautz, J., & Hatamizadeh, A. (2025). Gated Delta Networks: Improving Mamba2 with Delta Rule. *ICLR*.
