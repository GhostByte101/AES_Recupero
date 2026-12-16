# AES_Recupero

**CNN-Based AES Key Recovery Under Power Trace Shifts**  
CS351 (Artificial Intelligence) Project — Fatima Ali (2024173), Muhammad Abdullah (2024321), Syeda Maheen Kazmi (2024627)

## Overview

Side-channel power analysis attacks recover secret AES keys from chip power traces, while hardware countermeasures such as **Boolean masking** and **desynchronization (random time shifts)** are designed to defeat them. This repository evaluates how classical side-channel attacks, MLPs, standard CNNs, and shift-augmented CNNs perform on the public **ASCAD fixed-key** dataset across three desynchronization levels (`desync0`, `desync50`, `desync100`).

### Key Findings (73 Frozen Runs)
- **Aligned masked traces (`desync0`):** Classical attacks (`335–1,378` traces) and MLP (`1,530` traces) recover the key faster than CNNs (`2,620–3,093` traces).
- **Desynchronized traces (`desync50` and `desync100`):** Every baseline — MLP, Standard CNN, Plain Template, Extended Template, and Second-Order CPA — fails to reach Guessing Entropy (GE) 0 within 10,000 traces. Only the **Improved CNN** (flatten head + training-time random shift augmentation) consistently recovers the key (**5/5 seeds** on `desync50` and **5/5 seeds** on `desync100`).
- **Ablations:** Replacing the `flatten` head with global average pooling causes complete collapse (`0/2` on both `desync50` and `desync100`), confirming that preserving temporal position structure is essential on masked traces. Increasing shift augmentation from `±10` to `±50` still recovers the key at 100 epochs (`2/2` on both levels), with slightly higher average trace counts.
- **Model selection matters:** On masked data, validation cross-entropy stays near `ln(256) ≈ 5.545` or rises even as key recovery improves. Selecting the best epoch by **validation Guessing Entropy (`valGE`)** rather than validation loss is critical.

---

## Dataset & Problem Setup

- **Dataset:** Public ASCAD fixed-key dataset (ANSSI), single device, target **key byte 2** (`224` / `0xE0`).
- **Label:** `SBOX[plaintext[2] XOR key[2]]` (256 classes).
- **Splits:** 50,000 profiling traces (first 45,000 train, last 5,000 validation) and 10,000 held-out attack traces (700 samples per trace). Standardization is fitted per time sample on training traces only.
- **Files & SHA-256 verification:**
  - `data/ASCAD.h5` (`desync0`) — `f56625977fb6db8075ab620b1f3ef49a2a349ae75511097505855376e9684f91`
  - `data/ASCAD_desync50.h5` (`desync50`, shifts 0–49) — `8716a01d4aea2df0650636504803af57dd597623854facfa75beae5a563c0937`
  - `data/ASCAD_desync100.h5` (`desync100`, shifts 0–99) — `f6b9e967af287e82f0a152320e58f8f0ded35cd74d499b5f7b1505a5ce338b8e`
- **Metric:** Guessing Entropy (GE, mean rank of the true key over 100 random attack-trace orderings; `0` = key ranked first) and **traces to GE = 0** (within 10,000 attack traces).

---

## Models & Frozen Experimental Protocol

All deep-learning grid runs use **fp32**, **Keras-style initialization** (Glorot-uniform weights, zero bias), **RMSprop** (`lr=1e-5`, `alpha=0.9`, `eps=1e-7`), and **best-epoch selection on `valGE`** (validation traces only). Main grid models are evaluated across **5 seeds (`0–4`)**; ablations use **2 seeds (`0–1`)**.

| Model / Method | Configuration |
|---|---|
| **MLP** (`mlp`) | 6 × 200 dense layers (ReLU), 200 epochs, batch 100 |
| **Standard CNN** (`cnn`) | 5 Conv1d blocks `(64, 128, 256, 512, 512)`, kernel 11, AvgPool1d(2), `flatten`, 2 × 4096 dense (~66.7M params), no augmentation, 100 epochs, batch 200 |
| **Improved CNN** (`cnn_improved`) | Standard CNN + training-time random shift augmentation (`±10` samples), 100 epochs, batch 200 |
| **Ablation: `_shift50`** | `cnn_improved` with `±50` random shift (`flatten`), 100 epochs |
| **Ablation: `_global`** | `cnn_improved` with global average pooling (`±10` shift), 100 epochs |
| **Classical Baselines** | Plain Template Attack (PCA 10 & 50), Extended Template Attack (mask + masked value), Second-Order CPA (`cpa2`), plus widened-window / search variants on desync50 & desync100 |

---

## Results Summary

Values show **traces to reach GE = 0** (mean ± population SD across recovered seeds, with `recovered/total` in parentheses; `—` indicates 0 seeds reached GE 0 within 10,000 traces). Tuning runs (seed 100) are excluded.

| Method | `desync0` | `desync50` | `desync100` |
|---|---|---|---|
| **MLP** | `1,530 ± 425` (5/5, med `1,394`) | — (0/5) | — (0/5) |
| **Standard CNN** | `3,093 ± 481` (5/5, med `3,189`) | — (0/5)* | — (0/5) |
| **Improved CNN (`flatten`, ±10 shift)** | `2,620 ± 903` (5/5, med `2,031`) | `4,110 ± 867` (5/5, med `3,905`) | `3,841 ± 228` (5/5, med `3,979`) |
| **Ablation: `shift50` (`flatten`, ±50, 2 seeds)** | *not run* | `4,512` (2/2; seeds `3,792`, `5,231`) | `4,592` (2/2; seeds `4,318`, `4,867`) |
| **Ablation: `global` (GAP, ±10, 2 seeds)** | *not run* | — (0/2) | — (0/2) |
| **Extended Template** (single run) | `335` (1/1) | — (0/1, GE@10k `8.0`) | — (0/1, GE@10k `51.0`) |
| **Second-Order CPA** (single run) | `595` (1/1) | — (0/1) | — (0/1) |
| **Plain Template, PCA-10** (single run) | `767` (1/1) | — (0/1) | — (0/1) |
| **Plain Template, PCA-50** (single run) | `1,378` (1/1) | — (0/1) | — (0/1) |

\* *One seed of Standard CNN on `desync50` (seed 4) reached `GE@10,000 = 4.0`, short of full recovery (`0/5`).*  
*Note: `cnn_improved` has a slightly lower mean on `desync100` (`3,841`) than `desync50` (`4,110`) due to two high-variance seeds on `desync50` (`5,099` and `5,120`); the medians are nearly identical (`3,905` vs. `3,979`), and `GE@100` is higher on `desync100` (`34.1` vs. `26.4`).*

---

## Repository Structure

```text
AES_Recupero/
├── src/
│   ├── utils.py          # ASCAD HDF5 loader, S-box, training-only standardization, run saving
│   ├── ge.py             # Guessing entropy curve, key ranking, and self-test
│   ├── models.py         # MLP, Standard/Improved CNN (flatten & global), random_shift augmentation
│   ├── train.py           # Frozen training script (fp32, Keras init, valGE checkpointing)
│   ├── run_queue.py       # Resumable seed-by-seed job runner for grid & ablation experiments
│   ├── snr_analysis.py    # Signal-to-noise ratio (SNR) analysis for mask & masked S-box peaks
│   ├── template_attack.py # Plain (PCA 10/50) and extended (mask-aware) template attacks
│   ├── cpa2.py            # Second-order correlation power analysis (2nd-order CPA)
│   ├── classical_table.py # Classical attack summary table generator
│   ├── aggregate.py       # Multi-seed aggregation into results/summary.csv & per_run.csv
│   ├── plots.py           # GE curves, traces-to-GE0 bar chart, and seed-variance plots
│   ├── check_data.py      # Dataset shape, label, and key-byte integrity check
│   ├── timing_test.py     # GPU throughput and VRAM benchmark
│   └── train_mlp.py       # Early Milestone-1 MLP script (superseded by train.py)
├── data/                  # ASCAD HDF5 files (gitignored; download separately)
├── runs/                  # Per-run outputs (*_logp.npy, *_meta.json, *_ge.npy, *_history.json)
├── results/               # Aggregated CSVs (summary, per_run, classical_results) and PNG plots
├── report/                # Final report and presentation assets
├── requirements.txt       # Pinned environment packages
└── context.md             # Hardware verification & setup notes
```

---

## Setup & Reproduction

Tested on **Windows (PowerShell), Python 3.13, PyTorch 2.14.1+cu126** across three GPUs (GTX 1050 4 GB, GTX 1660 Ti 6 GB, RTX 4050 6 GB).

### 1. Environment
Install PyTorch with CUDA 12.6 first (PyPI does not host `torch+cu126`), then the remaining packages:

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install numpy h5py scikit-learn matplotlib
```

### 2. Verify Data & Metric Self-Test
Place `ASCAD.h5`, `ASCAD_desync50.h5`, and `ASCAD_desync100.h5` in `data/`, then run:

```powershell
python src/ge.py
python src/check_data.py
```

### 3. Train a Single Model
```powershell
# Example: Improved CNN on desync50, seed 0
python src/train.py --file data/ASCAD_desync50.h5 --desync 50 --model cnn_improved --seed 0
```

Add `--save_ckpt` to also save the best model weights (`*_best.pt`) for inference/demo use.

### 4. Run the Experiment Queue
`run_queue.py` runs seed-by-seed and automatically skips runs whose `*_meta.json` already exists:

```powershell
# Preview jobs without training
python src/run_queue.py --desync 0 50 100 --seeds 0 1 2 3 4 --dry_run

# Run a specific model block
python src/run_queue.py --desync 50 --only cnn_improved --seeds 0 1 2 3 4

# Run ablations only (desync50 and desync100, seeds 0 and 1)
python src/run_queue.py --desync 50 100 --ablations_only --seeds 0 1 --abl_seeds 2
```

---

## Limitations

- **Single device, single dataset, single target byte:** All experiments target key byte 2 of the ASCAD fixed-key dataset; no cross-device or variable-key generalization claims are made.
- **Hardware and nondeterminism:** Each 5-seed block ran on one laptop GPU (GTX 1050, GTX 1660 Ti, or RTX 4050) so within-block seed variance is not mixed across hardware, while model-to-model comparisons within a desync level cross machines (logged in each `*_meta.json`). GPU training is not bit-for-bit repeatable, so seed spread includes hardware noise.
- **Ablation sample size:** Ablations (`_global`, `_shift50`) use 2 seeds per desync level, which is sufficient to show global-pooling failure vs. recovery, but too small to separate `±10` and `±50` shift magnitudes statistically.
- **Tuning scope:** Hyperparameters were tuned on `desync0` and `desync50` using tuning seed 100 (`runs_tune/`); `desync100` was not tuned separately.

---

## 👥 Meet the Team

Meet the contributors:

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/FatimaAlli">
        <img src="https://github.com/FatimaAlli.png?size=120" width="120px" alt="Fatima Ali" /><br />
        <b>Fatima Ali</b><br />
        @FatimaAlli
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/GhostByte101">
        <img src="https://github.com/GhostByte101.png?size=120" width="120px" alt="Muhammad Abdullah" /><br />
        <b>Muhammad Abdullah</b><br />
        @GhostByte101
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/syedamaheenkazmi172">
        <img src="https://github.com/syedamaheenkazmi172.png?size=120" width="120px" alt="Syeda Maheen Kazmi" /><br />
        <b>Syeda Maheen Kazmi</b><br />
        @syedamaheenkazmi172
      </a>
    </td>
  </tr>
</table>
