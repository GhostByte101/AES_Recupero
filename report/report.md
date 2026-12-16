# CNN-Based AES Key Recovery Under Power Trace Shifts

**Course:** CS351 — Artificial Intelligence  
**Team:** Muhammad Abdullah (2024321), Fatima Ali (2024173), Syeda Maheen Kazmi (2024627)  
**Repository:** `GhostByte101/AES_Recupero`

---

## Abstract

Physical countermeasures such as Boolean masking and random trace desynchronization protect AES hardware implementations against side-channel power analysis. In this project, we benchmark classical side-channel attacks (plain template attacks, extended mask-aware template attacks, and second-order CPA) against three neural architectures (MLP, standard CNN, and a shift-augmented CNN) on the public ASCAD fixed-key dataset across three desynchronization levels (`desync0`, `desync50`, `desync100`), totaling 73 frozen runs. On aligned masked traces (`desync0`), classical attacks recover key byte 2 fastest (335–1,378 traces), followed by the MLP (1,530 ± 425 traces, 5/5 seeds) and CNN models (2,620–3,093 traces, 5/5). Once traces are randomly shifted (`desync50` and `desync100`), every classical attack, the MLP, and the standard unaugmented CNN fail to reach guessing entropy 0 within 10,000 traces. Only the shift-augmented CNN (`flatten` head + `±10` random shift augmentation) consistently recovers the key across all seeds—averaging 4,110 ± 867 traces on `desync50` (5/5) and 3,841 ± 228 traces on `desync100` (5/5). Controlled ablations show that replacing the `flatten` head with global average pooling causes total collapse (0/2 on both shifted sets), whereas widening the shift augmentation to `±50` still recovers reliably given 100 epochs (2/2 on both sets). We also report the engineering diagnostics that shaped our final protocol, including why validation guessing entropy (`valGE`) must replace cross-entropy loss on masked data and how an alignment oracle separated genuine desynchronization difficulty from pipeline bugs.

---

## 1. Introduction and Background

Side-channel analysis (SCA) recovers secret cryptographic keys by exploiting data-dependent variations in power consumption or electromagnetic (EM) emissions during encryption. Against unprotected AES-128 devices, classical correlation or template attacks recover a key byte in tens of traces. Practical embedded targets therefore deploy two complementary defenses: **Boolean masking**, which XORs sensitive intermediate values with a fresh random mask byte per encryption so no single sample correlates with the secret, and **desynchronization**, which shifts each trace randomly in time to break fixed point-of-interest alignment.

Classical profiled attacks such as Template Attacks (Chari et al., 2003) and non-profiled Second-Order Correlation Power Analysis (Prouff et al., 2009) can break first-order masking on aligned traces by combining leakage from both the mask and masked-value time points, but both assume tight temporal alignment. Deep learning—specifically convolutional neural networks with shift-based data augmentation (Cagli et al., 2017)—was introduced to survive trace jitter without explicit trace realignment. Benadjila et al. (2020) standardized this comparison with the public **ASCAD** benchmark, showing that VGG-style 1D CNNs and MLPs can attack masked AES traces without knowing the masks at profiling time.

We formulate key recovery on byte 2 of AES first-round SubBytes as a 256-class profiling task. Given a standardized power trace $x \in \mathbb{R}^{700}$, a model outputs log-probabilities $\log \hat{p}(s \mid x)$ over the 256 possible S-box outputs $s = \mathrm{SBOX}[p_2 \oplus k_2]$. At attack time, log-probabilities are summed across $N$ held-out attack traces for every candidate key $k \in \{0, \dots, 255\}$:

$$\mathrm{score}(k) = \sum_{i=1}^{N} \log \hat{p}\!\left(\mathrm{SBOX}[p_{i,2} \oplus k] \;\middle|\; x_i\right)$$

and the 256 key guesses are sorted in descending order.

Our research question is concrete: **how do classical attacks, MLPs, and CNNs degrade under Boolean masking and random time shifts (`desync0`, `desync50`, `desync100`), and which specific architectural and augmentation choices are actually needed to preserve key recovery?** Alongside the final 73-run benchmark, we document the engineering hiccups, diagnostic tests, and revised hypotheses from our development log so the path to the working pipeline is completely transparent.

---

## 2. Dataset, Preprocessing, and Evaluation Metric

We use the public **ASCAD fixed-key** database, recorded from a first-order Boolean-masked AES-128 implementation on an 8-bit AVR ATmega8515 microcontroller. Every experiment targets key byte 2 (true value `224` / `0xE0`). Three HDF5 files provide increasing desynchronization:

- `ASCAD.h5` (`desync0`): original aligned recordings (SHA-256 `f5662597...e9684f91`).
- `ASCAD_desync50.h5` (`desync50`): traces shifted earlier by a uniform random integer in `0..49` samples (SHA-256 `8716a01d...563c0937`).
- `ASCAD_desync100.h5` (`desync100`): traces shifted earlier by a uniform random integer in `0..99` samples (SHA-256 `f6b9e967...e338b8e`).

Each file contains **50,000 profiling traces**—split into the first **45,000 training** and last **5,000 validation** traces—and **10,000 held-out attack traces** of 700 samples each. Verification scripts confirmed that labels equal `SBOX[plaintext[2] XOR 224]` across every split (`check_data.py`), that all three laptops held bit-identical HDF5 files, and that `desync50` traces match the `desync0` recordings shifted earlier by the exact `desync` metadata field (`check_align.py`, correlation 1.0). All traces are standardized per time point using only the training-set mean and standard deviation (`utils.py`).

Before running any attacks, we verified the physical masking structure by computing per-sample Signal-to-Noise Ratio (SNR) on the `desync0` training traces (`snr_analysis.py`, Figure 1). The unmasked S-box output stays flat at the noise floor (~0.005–0.007), confirming first-order masking is active. Scanning the 16 mask bytes identified `masks[0]` as the active mask for byte 2, with a sharp mask leakage peak (>1.2) around samples 150–185 and a strong masked-value peak (`SBOX[pt XOR k] XOR masks[0]`, >6.0) around samples 515–545—roughly 350 samples apart.

![SNR on ASCAD desync0](../results/snr_desync0.png)  
*Figure 1: Training-set SNR on `desync0`. Unmasked S-box output stays flat (top), while the masked S-box output (middle, near sample 515) and mask `masks[0]` (bottom, near samples 150–185) show strong, well-separated peaks.*

**Evaluation metric.** Single-trace classification accuracy stays near random (~0.4%) on masked traces and does not reflect attack strength. Instead, we evaluate **Guessing Entropy (GE)**: the mean rank of the true key byte (`0` = ranked first; `127.5` = uniform random guessing) versus the number of attack traces $N \in [1, 10{,}000]$, averaged over 100 random permutations of the attack set (`ge.py`). Our primary metric is **traces to GE = 0**—the smallest $N$ after which GE stays at 0 through $N = 10{,}000$. Any run that fails to reach GE = 0 within 10,000 traces is counted as *not recovered*.

---

## 3. Methodology and Frozen Experimental Protocol

### 3.1 Classical Side-Channel Baselines
All classical attacks were profiled on the 45,000 training traces using `desync0` SNR peaks (since individual SNR peaks flatten out under random shifts) and evaluated on the 10,000 attack traces:

1. **Plain Template Attack (`template_pca10`, `template_pca50`):** Selects the top 100 time points ranked by `max(SNR_mv, SNR_mask)`, projects them with PCA to 10 or 50 components, and fits one multivariate Gaussian per S-box class using regularized Quadratic Discriminant Analysis (`reg_param=0.1`, `template_attack.py`).
2. **Extended Template Attack (`template_ext`):** Uses the profiling mask values to fit two pooled-covariance Gaussian templates (top 10 POIs each)—one for `s XOR r` and one for `r`—and marginalizes over all 256 masks assuming a uniform prior: $P(x \mid s) = \sum_{r=0}^{255} P(x_{\text{mv}} \mid s \oplus r)\, P(x_{\text{mask}} \mid r)$.
3. **Second-Order CPA (`cpa2`):** Multiplies the centered mask-peak and masked-value-peak samples on each attack trace and correlates the product with the Hamming weight of `SBOX[pt XOR k]` across all 256 key guesses, averaging rank over 100 random trace permutations (`cpa2.py`).

On `desync50` and `desync100`, each classical attack was run both with fixed `desync0` POIs and with widened shift windows (`_win` using PCA over `[peak - desync, peak]` for templates; `_search` scanning sample pairs across those windows on training traces for `cpa2`).

### 3.2 Neural Architectures, Ablations, and Hardware Split
All neural networks share identical frozen code (`train.py`, `run_queue.py`, verified by SHA-256 hashes across laptops): **fp32** precision, Keras-style Glorot-uniform weights with zero biases, RMSprop (`lr=1e-5`, `alpha=0.9`, `eps=1e-7`), and **best-epoch selection by validation GE (`valGE`)** computed over the 5,000 validation traces (3 permutations) after every epoch. The attack set is evaluated once on the selected checkpoint.

| Model / Variant | Key Architecture & Training Settings | Seeds | Assigned Laptop & GPU |
|---|---|---:|---|
| **MLP** (`mlp`) | 6 × 200 dense (ReLU), 200 epochs, batch 100 | 5 (`0–4`) | `desync0`: GTX 1050 · `desync50`: GTX 1660 Ti · `desync100`: RTX 4050 |
| **Standard CNN** (`cnn`) | 5 Conv1D blocks `(64,128,256,512,512)`, k=11, AvgPool(2), `flatten`, 2 × 4096 dense (~66.7M params), no aug, 100 ep, batch 200 | 5 (`0–4`) | `desync0`: GTX 1050 · `desync50`: GTX 1660 Ti · `desync100`: RTX 4050 |
| **Improved CNN** (`cnn_improved`) | Identical to `cnn` + training-time `±10` random shift augmentation (zero-padded edges = standardized mean), 100 ep | 5 (`0–4`) | All 3 desync levels (15 runs): RTX 4050 |
| **Ablation `_global`** | `cnn_improved` with `flatten` replaced by `AdaptiveAvgPool1d(1)` (same `±10` shift and 2 × 4096 head), `desync50/100` | 2 (`0–1`) | GTX 1660 Ti (4 runs) |
| **Ablation `_shift50`** | `cnn_improved` with `±10` shift widened to `±50` (same `flatten` head), `desync50/100` | 2 (`0–1`) | GTX 1660 Ti (4 runs) |
| **Classical Suite** | `template_pca10/50`, `template_ext`, `cpa2` (+ `_win`/`_search` on desync50/100) | 1 (det.) | CPU on GTX 1660 Ti laptop (20 runs) |

*Table 1: Frozen model configurations and GPU-balanced workload allocation. Every 5-seed block stayed on one machine so seed variance is never confounded by GPU hardware, while balancing total compute to ~10–11.5 hours per laptop.*

All summary standard deviations in Section 4 follow `aggregate.py` (population SD, `ddof=0`). For sample SD (`ddof=1`) on `n=5` blocks, multiply SD by $\sqrt{5/4} \approx 1.118$ (e.g., MLP `desync0` sample SD = 476; Standard CNN `desync0` sample SD = 538). For 2-seed ablations we report both individual seed counts explicitly.

---

## 4. Quantitative Results

Table 2 reports all 73 frozen runs (53 neural + 20 classical; tuning runs with seed 100 are excluded). Figures 2–4 plot the corresponding GE curves across `desync0`, `desync50`, and `desync100`.

| Model / Method | Desync | Rec. | Traces to GE=0 (Mean ± SD) | Median | GE@100 | GE@1000 | GE@10k | Avg Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Extended Template (`template_ext`) | 0 | 1/1 | **335** | 335 | 1.6 | 0.0 | 0.0 | 0.2 |
| Second-Order CPA (`cpa2`) | 0 | 1/1 | **595** | 595 | 14.9 | 0.0 | 0.0 | 0.4 |
| Plain Template PCA-10 | 0 | 1/1 | **767** | 767 | 25.3 | 0.0 | 0.0 | <0.1 |
| Plain Template PCA-50 | 0 | 1/1 | **1,378** | 1,378 | 28.0 | 0.0 | 0.0 | <0.1 |
| MLP (`mlp`) | 0 | 5/5 | **1,530 ± 425** | 1,394 | 11.3 ± 1.6 | 0.1 ± 0.1 | 0.0 ± 0.0 | 6.1 |
| Improved CNN (`cnn_improved`, ±10) | 0 | 5/5 | **2,620 ± 903** | 2,031 | 23.4 ± 2.0 | 0.5 ± 0.3 | 0.0 ± 0.0 | 31.2 |
| Standard CNN (`cnn`) | 0 | 5/5 | **3,093 ± 481** | 3,189 | 25.9 ± 4.9 | 0.6 ± 0.5 | 0.0 ± 0.0 | 119.3 |
| MLP (`mlp`) | 50 | 0/5 | — | — | 132.8 ± 8.0 | 145.2 ± 14.1 | 191.4 ± 48.0 | 5.8 |
| Standard CNN (`cnn`)* | 50 | 0/5 | — | — | 129.0 ± 9.6 | 130.3 ± 27.6 | 183.6 ± 90.0 | 55.2 |
| **Improved CNN (`cnn_improved`, ±10)** | **50** | **5/5** | **4,110 ± 867** | **3,905** | **26.4 ± 1.4** | **2.0 ± 0.5** | **0.0 ± 0.0** | **31.2** |
| Ablation: `cnn_improved_shift50` (±50) | 50 | 2/2 | **4,512** *(3,792; 5,231)* | 4,512 | 31.2 ± 0.4 | 2.2 ± 0.7 | 0.0 ± 0.0 | 53.5 |
| Ablation: `cnn_improved_global` (GAP) | 50 | 0/2 | — | — | 129.6 ± 0.1 | 151.9 ± 3.2 | 237.5 ± 6.5 | 41.1 |
| Extended Template (`template_ext`, fixed) | 50 | 0/1 | — | — | 101.5 | 88.5 | **8.0** | 0.2 |
| All other classical (`desync50`, 7 runs) | 50 | 0/7 | — | — | 127.9–138.4 | 134.3–151.7 | 167.0–196.0 | ≤0.4 |
| MLP (`mlp`) | 100 | 0/5 | — | — | 126.9 ± 2.1 | 134.0 ± 16.0 | 169.8 ± 50.6 | 4.1 |
| Standard CNN (`cnn`) | 100 | 0/5 | — | — | 128.3 ± 4.5 | 140.9 ± 14.7 | 205.4 ± 42.9 | 32.3 |
| **Improved CNN (`cnn_improved`, ±10)** | **100** | **5/5** | **3,841 ± 228** | **3,979** | **34.1 ± 3.1** | **1.4 ± 0.5** | **0.0 ± 0.0** | **31.2** |
| Ablation: `cnn_improved_shift50` (±50) | 100 | 2/2 | **4,592** *(4,318; 4,867)* | 4,592 | 47.0 ± 2.9 | 5.0 ± 1.1 | 0.0 ± 0.0 | 55.6 |
| Ablation: `cnn_improved_global` (GAP) | 100 | 0/2 | — | — | 129.2 ± 1.5 | 149.0 ± 2.7 | 231.5 ± 5.5 | 41.7 |
| Extended Template (`template_ext`, fixed) | 100 | 0/1 | — | — | 121.5 | 99.4 | **51.0** | 0.2 |
| All other classical (`desync100`, 7 runs) | 100 | 0/7 | — | — | 123.6–137.6 | 107.0–150.9 | 70.0–197.0 | ≤0.4 |

*Table 2: Master quantitative results across all 73 frozen runs (population SD, `ddof=0`). \*Standard CNN `desync50` seed 4 reached `GE@10k = 4.0`, while seeds 0–3 finished at 221–238.*

![GE curves on desync0](../results/ge_desync0.png)  
*Figure 2: Guessing entropy on aligned masked traces (`desync0`). Every method recovers key byte 2; classical baselines and MLP converge fastest.*

![GE curves on desync50](../results/ge_desync50.png)  
*Figure 3: Guessing entropy on `desync50`. Only `cnn_improved` (orange) and `cnn_improved_shift50` (red) drop cleanly to 0; fixed-POI `template_ext` (gray) drops to GE = 8.0 by 10,000 traces.*

![GE curves on desync100](../results/ge_desync100.png)  
*Figure 4: Guessing entropy on `desync100`. Shift-augmented flatten CNNs continue to recover reliably (~3.8k–4.6k traces) while every baseline fails.*

### Key Observations
1. **Aligned traces favor classical profiling and MLP.** On `desync0`, `template_ext` recovers key byte 2 in 335 traces by leveraging ground-truth masks during profiling at exact peak samples. Among neural networks, MLP (1,530 traces; individual seeds `1,025` to `2,181`) requires roughly half as many traces as Standard CNN (3,093; seeds `2,287` to `3,757`) and trains ~20× faster on the same GTX 1050. Adding `±10` shift augmentation on `desync0` did not degrade CNN performance (median improved from 3,189 to 2,031, though seed spread increased to ±903 due to seed 4 at 4,228).
2. **Desynchronization completely reverses the ranking.** On `desync50` and `desync100`, every classical attack, the MLP, and the standard unaugmented CNN drop to **0% recovery**. Only `cnn_improved` succeeds across all 5 seeds on both shifted files—degrading by only ~1.5× compared to its `desync0` average (`2,620 → 4,110` and `3,841`). Importantly, `desync100` is not easier than `desync50`: their medians are essentially identical (`3,905` vs. `3,979`) and early `GE@100` worsens as expected (`26.4 → 34.1`); `desync50`'s slightly higher mean is driven by two slower seeds (`5,099` and `5,120`).
3. **Ablations pinpoint both required components.** Removing shift augmentation (`cnn`) drops recovery from 5/5 to 0/5. Replacing `flatten` with global average pooling (`_global`) drops recovery to 0/2 on both `desync50` and `desync100` (`GE@10k = 231.5–237.5`). Widening the shift range to `±50` (`_shift50`) still recovers 2/2 on both shifted sets (`4,512` and `4,592`), though with slower early `GE@100` on `desync100` (`47.0` vs. `34.1`). With only 2 ablation seeds, the difference between `±10` and `±50` falls within seed variance.

---

## 5. Engineering Hiccups, Diagnostics, and Error Analysis

Reaching a clean, reproducible 73-run grid involved working through several real engineering and modeling obstacles. Table 3 summarizes the key pre-freeze tuning and diagnostic experiments (seed 100 / Milestone 1) that drove our final design.

| Stage / Diagnostic Run | Setup | Measured Outcome | Lesson / Action Taken |
|---|---|---|---|
| `ge.py` self-test (initial) | 1 random model asserted near 127 | Failed (rank = 245) | 1 random model lands uniformly in `0..255`; averaged over 60 models → `124.6` (passed). |
| Checkpoint 1 (`train_mlp.py`) | `desync0`, 5 ep vs. 200 ep | 5 ep: GE 199 · 200 ep: GE 0 @ 424 | Short smoke tests look dead on masked traces; judge on full training. |
| First CNN (`train.py` v1) | Global pool, ±50, 75 ep, val-loss select | GE 249 (picked epoch 0!) | Val loss rises from epoch 0; switched to `valGE` + Keras init & RMSprop. |
| `desync0` CNN sweep | Standard CNN vs. global pool variants | Flatten: GE 0 @ 2,352 · Global: GE 1–27 | Global pooling weakens even aligned attacks; kept `flatten`. |
| `desync50` Oracle (`--realign`) | MLP on `desync50` realigned w/ metadata | GE 0 @ 1,682 (after raw-first fix) | Proved code/labels were clean; shifts alone caused `desync50` failures. |
| `desync50` shift & epoch sweep | Flatten + ±10 / ±20 / ±50 at 50 & 100 ep | ±10 50ep: 9,613 · ±20 50ep: 9,036 · ±10 100ep: 3,508 | Learning starts near epoch 45–50; froze 100 epochs + `±10` shift. |

*Table 3: Pre-freeze tuning and diagnostic milestones (seed 100 / `runs_tune/`, excluded from Table 2).*

### 5.1 Why Validation Loss Fails on Masked Traces
Our most impactful debugging catch occurred on the very first CNN run: using PyTorch defaults and selecting the best epoch by validation cross-entropy loss yielded `GE = 249` (worse than random) because validation loss rose immediately from epoch 0, causing the script to save an untrained epoch-0 checkpoint. On masked data, per-trace leakage is too weak to push cross-entropy meaningfully below `ln(256) ≈ 5.545` before mild overfitting inflates the loss: on `mlp` (`desync0`), validation loss climbed from `5.547` to `5.659` over 200 epochs while **`valGE` fell from `101` to `0.9`**. Likely explanation *(hypothesis)*: tiny per-trace log-probability improvements are invisible in single-trace cross-entropy, yet compound cleanly when summed over hundreds of traces. Switching checkpointing to `valGE` (validation traces only) and matching Keras initialization (`glorot_uniform`, zero bias) and RMSprop (`alpha=0.9`, `eps=1e-7`) fixed the problem immediately.

### 5.2 Ruling Out Bugs with the `--realign` Oracle
When MLP and Standard CNN both failed on `desync50`, we needed to be certain there was no indexing or label bug. First, `check_align.py` verified exact correlation `1.0` between `desync50` and shifted `desync0` traces. Next, we added an oracle `--realign` option to `train.py` using the ground-truth `desync` metadata. Our first oracle test was inconclusive because we standardized traces *before* realigning them, introducing shift-dependent normalization artifacts; reversing the order (realign raw traces first, then standardize) caused MLP on `desync50` to recover the key in **1,682 traces**—confirming the pipeline was sound and desynchronization alone defeated the unaugmented models.

### 5.3 The 50-Epoch Plateau and Revising the `shift50` Hypothesis
Because Standard CNN peaked around epochs 17–20 on `desync0`, we initially lowered the CNN budget from 75 to 50 epochs to save GPU hours. On `desync50`, however, `cnn_improved` stayed flat through ~epoch 35 and only began dropping `valGE` sharply between epochs 45 and 60; extending from 50 to 100 epochs improved seed-100 recovery from `9,613` to `3,508` traces. During those earlier 50-epoch sweeps, `flatten + ±50` shift appeared to collapse, leading us to hypothesize that `±50` augmentation was too wide. Once the frozen 100-epoch ablations completed, `cnn_improved_shift50` recovered **2/2 seeds** on both `desync50` and `desync100`—overturning that earlier claim: `±50` simply had a longer initial plateau that 50 epochs truncated prematurely.

### 5.4 Why Plain Template Attack Recovered on Masked `desync0`
We initially expected the plain template attack to fail under Boolean masking. Instead, `template_pca10` (767 traces) and `template_pca50` (1,378 traces) both succeeded on `desync0`. Inspecting `template_attack.py` shows why—and confirms it is valid side-channel behavior rather than a bug: the top-100 SNR selection (`max(SNR_mv, SNR_mask)`) captures **both** the mask peak and the masked-value peak, and QDA fits a **separate covariance matrix per class**. Although Boolean masking removes first-order differences in class means, the *covariance* between mask and masked-value samples still depends on the unmasked S-box output, allowing full-covariance QDA to capture second-order leakage without explicit mask labels. `PCA-10` beat `PCA-50` because estimating a 10×10 covariance matrix per class from ~176 profiling traces/class (`45,000 / 256`) is much less noisy than estimating a 50×50 matrix.

### 5.5 Failure Modes, Outlier Seeds, and Hardware Friction
Figure 5 plots every individual seed trajectory on `desync50`, exposing two subtle partial-learning cases that averages alone would hide:

![Per-seed GE curves on desync50](../results/seeds_desync50.png)  
*Figure 5: Per-seed GE curves on `desync50`. All `cnn_improved` (orange) and `shift50` (red) seeds converge tightly to 0, while one outlier Standard CNN seed (`cnn_desync50_seed4`, lone blue curve) and fixed-POI `template_ext` (gray) both trend downward to GE = 4.0 and 8.0 without reaching 0 within 10,000 traces.*

- **Global pooling collapse *(hypothesis)*:** Because the mask and masked-value peaks are ~350 samples apart (Figure 1), global average pooling collapses spatial position across the whole trace, preventing the dense head from pairing mask and masked-value activations; training loss stayed frozen near `5.5425`.
- **Standard CNN memorization vs. outlier seed:** Without augmentation, the 66.7M-parameter CNN memorized training traces on shifted data (4/5 `desync50` seeds ended at GE 221–238), yet seed 4 reached `GE@10k = 4.0`, showing occasional weak generalization without reliability.
- **Classical partial signal under desync *(hypothesis)*:** Fixed-POI `template_ext` reached `GE@10k = 8.0` on `desync50` and `51.0` on `desync100`, likely extracting signal from the small fraction of attack traces with near-zero shifts; widened shift windows (`_win`, `_search`) dropped to GE `167–197` because pooling over 50–100 shifted positions diluted sparse leakage with background noise.
- **Practical multi-laptop friction:** The original plan assumed one RTX 4050 using `bfloat16`, which our GTX 1050 and 1660 Ti lack—forcing fp32 everywhere and a GPU-weighted split. An accidentally duplicated run on the same seed also demonstrated GPU nondeterminism directly (`valGE 47.7` vs. `33.7` at epoch 0), reinforcing why multi-seed evaluation was necessary. Small tooling snags (`run_queue.py` relative path lookup failing from `src/`, Windows PowerShell execution policy and `torch+cu126` install order) were resolved before the SHA-256 code freeze.

---

## 6. Limitations, Conclusion, and Team Contributions

### Limitations
- **Scope:** Single device, single dataset (ASCAD fixed-key), and one target byte (byte 2); no cross-device or variable-key claims are made.
- **Cross-machine comparisons & nondeterminism:** Each 5-seed block ran on one laptop GPU, keeping within-block seed spread clean, but cross-model comparisons at a given desync level cross GPUs (logged in every `*_meta.json`). Non-bit-exact GPU execution means reported seed variance includes hardware noise.
- **Tuning & ablation size:** Hyperparameters were tuned on `desync0` and `desync50` (seed 100), not `desync100`, and early pre-freeze printouts displayed attack-set GE (all post-freeze decisions used `valGE` strictly). Ablations used 2 seeds—decisive for global-pooling collapse vs. recovery, but too small to separate `±10` and `±50` shift strengths statistically.

### Conclusion
Across 73 frozen experiments, our project establishes a clean empirical contrast between classical and deep-learning side-channel attacks: classical templates and 2nd-order CPA dominate on aligned masked traces, yet break down completely once random trace desynchronization is introduced. A VGG-style 1D CNN recovers key byte 2 on 100% of seeds across both `desync50` and `desync100`—provided three ingredients are combined: **validation-GE model selection**, **preserving temporal structure via `flatten` instead of global pooling**, and **training-time shift augmentation over a 100-epoch budget**. Natural follow-ups include testing the same frozen pipeline on the ASCAD variable-key dataset and expanding the `±10` vs. `±50` ablation to 5 seeds.

### Team Contributions
- **Muhammad Abdullah (2024321):** Designed and froze the core deep-learning codebase (`utils.py`, `ge.py`, `models.py`, `train.py`, `run_queue.py`, `check_data.py`, `timing_test.py`), led debugging of the `ge.py` self-test, `valGE` selection fix, and `--realign` oracle diagnosis, coordinated the SHA-256 code freeze and repository, and ran the `desync0` MLP and Standard CNN blocks (10 runs on GTX 1050).
- **Syeda Maheen Kazmi (2024627):** Conducted the `desync50` tuning sweeps that identified the 100-epoch `flatten + ±10` configuration, executed the largest GPU workload (`desync100` MLP/CNN and all 15 `cnn_improved` runs across `desync0/50/100` on RTX 4050), and built the merging, aggregation, and plotting pipeline (`aggregate.py`, `plots.py`).
- **Fatima Ali (2024173):** Built and executed the full classical side-channel suite (`snr_analysis.py`, `template_attack.py`, `cpa2.py`, `classical_table.py`, 20 runs + SNR plots) and ran the `desync50` MLP/Standard CNN blocks plus all 8 ablation runs (`_global`, `_shift50`) on GTX 1660 Ti.

---

## References
1. R. Benadjila, E. Prouff, R. Strullu, E. Cagli, and C. Dumas, *"Deep learning for side-channel analysis and introduction to ASCAD database,"* Journal of Cryptographic Engineering, vol. 10, pp. 163–188, 2020.
2. E. Cagli, C. Dumas, and E. Prouff, *"Convolutional neural networks with data augmentation against jitter-based countermeasures,"* CHES 2017, LNCS 10529, pp. 45–68, 2017.
3. S. Chari, J. R. Rao, and P. Rohatgi, *"Template attacks,"* CHES 2002, LNCS 2523, pp. 13–28, 2003.
4. E. Prouff, M. Rivain, and R. Bevan, *"Statistical analysis of second order differential power analysis,"* IEEE Transactions on Computers, vol. 58, no. 6, pp. 799–811, 2009.
