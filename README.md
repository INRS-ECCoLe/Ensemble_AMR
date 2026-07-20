# Physics-Informed Bagging and Specialist-Augmented Cascade Ensembles for Automatic Modulation Classification

Official code for the paper by **Atik Mahabub** and **Shervin Vakili** — Édge Computing, Communication, and Learning (ECCoLe) Lab, Énergie Matériaux Télécommunications Research Centre, Institut National de la Recherche Scientifique (INRS–ÉMT), Montréal, QC, Canada.

📄 Manuscript: [`main.pdf`](./main.pdf) — *IEEE Open Journal of Signal Processing* (open access, CC BY 4.0)
🎓 Funding: NSERC Grant RGPIN 2024-06368, with compute from the Digital Research Alliance of Canada and Calcul Québec

---

## Table of contents

- [What this repo does](#what-this-repo-does)
- [Results at a glance](#results-at-a-glance)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [The method in one page](#the-method-in-one-page)
- [Script reference](#script-reference)
  - [1. Baseline sweep — Bagging (`Bagging_NoPI_std.py`, `Bagging_PI_std.py`)](#1-baseline-sweep--bagging)
  - [2. Specialist sweep — "Boosting" (`Boosting_NoPI_std.py`, `Boosting_PI_std.py`)](#2-specialist-sweep--boosting)
  - [3. Optimized bagging (`amr_optimized_bagging.py`)](#3-optimized-bagging)
  - [4. Optimized generalists on the PSK/QAM subset (`amr_optimized_psk_qam.py`)](#4-optimized-generalists-on-the-pskqam-subset)
  - [5. Specialist-Augmented Cascade (`amr_specialist_evaluation.py`)](#5-specialist-augmented-cascade)
  - [6. Efficiency profiler (`EfficiencyReport.py`)](#6-efficiency-profiler)
- [Figure/Table ↔ script cross-reference](#figuretable--script-cross-reference)
- [Output file map](#output-file-map)
- [Reproducing the paper end to end](#reproducing-the-paper-end-to-end)
- [Notes for exact reproduction](#notes-for-exact-reproduction)
- [Citation](#citation)
- [Contact](#contact)

---

## What this repo does

Automatic Modulation Classification (AMC) networks trained on RadioML 2018.01A (RML2018) plateau above ~+10 dB SNR because they confuse dense, same-family constellations (e.g. 64/128/256-QAM). This repo implements and statistically validates a three-piece, **model-agnostic** ensemble recipe that fixes this at the macro/architecture level instead of the layer level:

1. **A physics-informed (PI) input representation Φ** — append instantaneous amplitude and phase to the raw I/Q pair, at (almost) no parameter cost.
2. **Optimized bagging** — weighted soft voting across architecturally diverse generalists, which reduces variance and collapses gate-leakage.
3. **A Specialist-Augmented Cascade (SAC)** — a hard-gated, two-stage mixture of experts that routes only confusion-prone PSK/QAM traffic to a restricted-label specialist, with a normalization-preserving fusion rule.

Every component only ever touches model **inputs** and **softmax posteriors**, so any backbone (LSTM, GRU, CNN/RNN hybrids, and in principle attention/Transformer or LLM experts) can be dropped in unmodified.

> **Terminology note:** an earlier draft of the paper called track (3) "boosting." It isn't canonical boosting (no sequential reweighting/additive combination) — it's a two-expert, hard-gated mixture of experts with cascade-style conditional execution, so the paper renames it **Specialist-Augmented Cascade (SAC)**. The scripts in this repo still carry the old `Boosting_*` filenames; treat `Boosting_NoPI_std.py` / `Boosting_PI_std.py` as **specialist training/evaluation** scripts, not literal AdaBoost.

## Results at a glance

*(Headline numbers from the manuscript's conclusion; see `main.pdf` for full per-SNR tables and 3-seed statistics.)*

| Component | Headline result |
|---|---|
| PI representation (Φ) | ≤ 1.6% extra parameters on every non-CNN backbone; up to **+1.9 pp** accuracy for generalists at matched training floors |
| Training-floor pruning | Discards up to 19.2% of training frames at **−0.1 to +2.0 pp** accuracy change |
| Baseline bagging | **63.76 ± 0.13%** overall (+1.50 pp avg / +4.36 pp peak over the best single generalist); gate leakage 0.157% → **0.010%** |
| Optimized bagging | **64.54 ± 0.48%** overall |
| SAC — accuracy-first (BiLSTM expert) | **64.53%** overall, **98.2%** at +30 dB; up to +1.45 pp average / +5.3 pp peak gain per generalist it augments |
| SAC — efficiency-first (PETCGDNN expert) | 8.6× smaller / 5.0× faster than the BiLSTM expert; accuracy parity; cuts measured average system latency **5.53 ms → 1.70 ms**/sample |

## Repository structure

```
.
├── main.pdf                      # the manuscript (this README summarizes it)
│
├── Bagging_NoPI_std.py           # No-PI  (2-ch raw I/Q) baseline generalists + bagging, multi-seed
├── Bagging_PI_std.py             # PI     (4-ch I/Q/Amp/Phase) baseline generalists + bagging, multi-seed
│
├── Boosting_NoPI_std.py          # No-PI  (2-ch) enhanced specialists on the 11-class PSK/QAM/OQPSK subset
├── Boosting_PI_std.py            # PI     (4-ch) enhanced specialists on the 11-class PSK/QAM/OQPSK subset
│
├── amr_optimized_bagging.py      # Bagging of the per-backbone BEST (optimized) PI/floor configs → Fig. 6
├── amr_optimized_psk_qam.py      # Those same optimized generalists, scored on PSK/QAM traffic only → Fig. 9
├── amr_specialist_evaluation.py  # Optimized generalists × selected specialists → the 8 SAC pairings → Fig. 10
│
└── EfficiencyReport.py           # Standalone, dataset-free CPU cost profiler → Tables V–VII
```

Naming convention: filenames now say **`NoPI` = raw I/Q (Φ₂ = identity, 2 channels)** vs. **`PI` = physics-informed (Φ₄ = [I, Q, Amp, Phase], 4 channels)** directly. Internally, the scripts still use the shorthand `2`/`2ch`/`I2` (No-PI) and `4`/`4ch`/`I4` (PI) in variable names, result-directory names, and JSON filenames (e.g. `results_data_voting_comprehensive_I2_std/`, `results_aggregated_2ch_TrainMin-10.json`) — that convention is unchanged even though the script filenames themselves were renamed.

## Setup

```bash
pip install torch numpy h5py scikit-learn
```

All training/evaluation scripts read the dataset path from an environment variable and default to a file named `RML2018.hdf5` in the working directory:

```bash
export HDF5_DATA_PATH=/path/to/RML2018.hdf5
```

Get **RadioML 2018.01A** from DeepSig (<https://www.deepsig.ai/datasets>). The scripts expect three top-level HDF5 datasets — `X` (I/Q samples, reshaped internally to `[N, 1024, 2]`), `Y` (one-hot labels over the 24 classes in Table I of the paper), and `Z` (per-frame SNR) — which is the layout DeepSig ships. Rename/symlink whatever you download to match `HDF5_DATA_PATH`, or just export the variable to point at it directly.

Every training script auto-selects `cuda` if available, else falls back to CPU (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`). `EfficiencyReport.py` is the one exception — it force-pins itself to CPU (matching the paper's declared profiling platform: Intel Core Ultra 9 275HX, 64 GB RAM, no GPU) and needs **no dataset at all**.

## The method in one page

**1. Physics-informed map Φ** (identical in every script that builds 4-channel input):

```python
I, Q  = X[:, :, 0], X[:, :, 1]
Amp   = np.sqrt(I**2 + Q**2)     # instantaneous amplitude — rotation-invariant
Phase = np.arctan2(Q, I)         # instantaneous phase — rotation-equivariant
X_PI  = np.stack([I, Q, Amp, Phase], axis=2)   # 2-channel → 4-channel
```

**2. Weighted soft-voting bagging** (`compute_weights` + `predict_ensemble` in the `Bagging_*` / `amr_optimized_bagging.py` scripts): each member's vote is weighted by its held-out validation accuracy, normalized to sum to 1, then posteriors are mixed and MAP-decoded.

**3. Specialist-Augmented Cascade** (`amr_specialist_evaluation.py`): a 24-class generalist's own arg-max decides whether a frame is "hard" (i.e. lands in the 11-class PSK/QAM/OQPSK subset `K′`). If so, an 11-class specialist is consulted and its posterior is blended in with a grid-searched weight `B`; otherwise the generalist's own decision stands untouched. This is the hard-gated, normalization-preserving fusion of the paper (Eq. 14–16), evaluated here as the arg-max decision rather than a fully renormalized probability vector (the two are equivalent for MAP decoding — see [Notes for exact reproduction](#notes-for-exact-reproduction)).

**4. Two selected specialists** (also hard-coded in `amr_specialist_evaluation.py` / `EfficiencyReport.py`):
- **Accuracy-first: BiLSTM**, raw I/Q, trained on `[-20, +30]` dB — the larger, more accurate expert.
- **Efficiency-first: improved PETCGDNN**, raw I/Q, trained on `[-10, +30]` dB — 8.6× fewer parameters, 5.0× lower latency, essentially equivalent accuracy.

## Script reference

### 1. Baseline sweep — Bagging

**`Bagging_NoPI_std.py`** / **`Bagging_PI_std.py`**

Trains all five generalist backbones — **LSTM** (2×128, unidirectional), **GRU** (2×320, unidirectional), **MCLDNN** (3-branch conv + 2×LSTM(128)), **PETCGDNN** (learned phase correction + 2 conv blocks + GRU(128)), and **CNN** (4×Conv2D, kept only for the ablation) — from scratch under a 3-seed protocol (`SEEDS = [42, 123, 2024]`), then builds four always-on weighted-soft-voting ensembles from their logits:

| Ensemble name in code | Architectures (by the code's hard-coded indices) |
|---|---|
| `Top2_LSTM_MCLDNN` | LSTM + GRU |
| `Top3_LSTM_MCLDNN_PETCGDNN` | LSTM + MCLDNN + GRU |
| `All4_Without_CNN` | LSTM + MCLDNN + PETCGDNN + GRU |
| `All5_With_CNN` | LSTM + MCLDNN + PETCGDNN + GRU + CNN |

It also computes, per model and per ensemble: the full accuracy-vs-SNR curve, raw and row-normalized confusion matrices at every SNR, and an internal **cascade-failure / gate-leakage diagnostic** (fraction of truly-hard-class frames — `32/64/128/256-QAM, 16/32-PSK` — that are confidently, i.e. softmax ≥ 0.80, misrouted outside that set).

| | `Bagging_NoPI_std.py` | `Bagging_PI_std.py` |
|---|---|---|
| Input channels | 2 (raw I/Q) | 4 (I/Q/Amp/Phase) |
| Training floors swept | `[-20, -14, -10]` dB (as shipped) | `[-20, -14, -10]` dB |
| Max epochs / patience | 150 / 15 | 150 / 15 |
| Checkpointing | retrains every run | caches `.pth` per arch/seed/floor, skips if present |
| Results dir | `results_data_voting_comprehensive_I2_std/` | `results_data_voting_comprehensive_I4_std/` |

`TRAIN_SNR_MINS` and `INPUT_CHANNELS_LOOP` are plain Python lists — extend them to sweep the full `{-20,-14,-10} dB × {2,4} ch` grid in one run instead of editing and re-running.

```bash
export HDF5_DATA_PATH=/path/to/RML2018.hdf5
python Bagging_NoPI_std.py   # → Fig. 1, Fig. 2, Fig. 4 (raw-I/Q side), part of Table III
python Bagging_PI_std.py     # → Fig. 5 (PI curves), rest of Table III
```

### 2. Specialist sweep — "Boosting"

**`Boosting_NoPI_std.py`** / **`Boosting_PI_std.py`**

Filters RML2018 down to the **11-class PSK/QAM/OQPSK subset** `K′ = {BPSK, QPSK, 8/16/32-PSK, OQPSK, 16/32/64/128/256-QAM}`, then trains four **enhanced/bidirectional** architectures on that subset alone, under the same 3-seed × 3-floor protocol:

- `LSTM_Improved` → the paper's **BiLSTM**: BatchNorm1d input, 3-layer **bidirectional** LSTM (256 hidden/direction), dropout.
- `GRU_Improved` → **BiGRU**: same recipe with a bidirectional GRU.
- `MCLDNN_Improved` → enhanced MCLDNN: same 3-branch conv front-end, BatchNorm added, bidirectional LSTM backend.
- `PETCGDNN_Improved` → enhanced PETCGDNN: same phase-correction front end, BatchNorm added, bidirectional GRU backend.
- Plus a `CNN` specialist variant, included only for the same kind of ablation as in the baseline sweep.

Like the baseline scripts, it also assembles Top-2/Top-3/All-4/All-5 bagged combinations of these specialists (a byproduct of reusing the same ensembling code — the paper does not report specialist bagging; it evaluates each specialist standalone to pick the two SAC experts).

| | `Boosting_NoPI_std.py` | `Boosting_PI_std.py` |
|---|---|---|
| Input channels | 2 | 4 |
| Training floors swept | `[-20, -14, -10]` dB | `[-20, -14, -10]` dB |
| Max epochs / patience | 100 / 15 | 100 / 15 |
| Checkpointing | caches `.pth` per arch/seed/floor | same |
| Results dir | `results_data_boostingI2_std/` | `results_data_boostingI4_std/` |

```bash
python Boosting_NoPI_std.py   # → Fig. 7, Fig. 8 (No-PI specialist curves)
python Boosting_PI_std.py     # → Fig. 7, Fig. 8 (PI specialist curves)
```

### 3. Optimized bagging

**`amr_optimized_bagging.py`**

Instead of sweeping every floor/channel combination, this trains (or loads cached weights for) exactly the four **per-backbone best** configurations identified by the sweep above:

```python
BASELINE_CONFIGS = [
    ("LSTM_4ch_-14",     "LSTM",     4, -14),
    ("MCLDNN_4ch_-10",   "MCLDNN",   4, -14),
    ("PETCGDNN_4ch_-20", "PETCGDNN", 4, -20),
    ("GRU_4ch_-20",      "GRU",      4, -20),
]
```

It then extracts logits on a **unified, unfiltered** (all-SNR) validation/test split, and evaluates those four generalists individually plus three weighted-voting ensembles (`Top2_LSTM_MCLDNN`, `Top3_LSTM_MCLDNN_PETCGDNN`, `All4_Ensemble` — no CNN tier here). 150 max epochs / 25 patience, `.pth` cached per config × seed under `amr_bagging_optimized/`.

```bash
python amr_optimized_bagging.py
# → results: amr_bagging_optimized/results_aggregated_bagging_optimized.json
# → Fig. 6 (baseline vs. optimized bagging)
```

### 4. Optimized generalists on the PSK/QAM subset

**`amr_optimized_psk_qam.py`**

Trains (or loads) the **same four optimized generalist configs** as above, on all 24 classes as usual — but then evaluates them *exclusively* on the 11-class PSK/QAM/OQPSK subset (masking predictions/targets down to those 11 classes post-hoc, at every SNR). This produces the **generalist side** of the specialist-vs-generalist comparison; the specialist side comes from the standalone specialist runs in `Boosting_NoPI_std.py` / `Boosting_PI_std.py`, which are already scored on that same 11-class subset by construction.

```bash
python amr_optimized_psk_qam.py
# → results_psk_qam_baselines/final_psk_qam_statistics.json
# → Fig. 9 (best specialists vs. best generalists, PSK/QAM traffic only)
```

### 5. Specialist-Augmented Cascade

**`amr_specialist_evaluation.py`**

This is the script that actually builds the cascade. It trains/loads:

- the same **4 optimized generalists** (`BASELINE_CONFIGS`, identical to §3/§4), and
- the **2 selected specialists** (`BOOSTER_CONFIGS`): `Imp_LSTM_2ch_-20` (BiLSTM, raw I/Q, floor −20 dB — accuracy-first) and `Imp_PETCGDNN_2ch_-10` (improved PETCGDNN, raw I/Q, floor −10 dB — efficiency-first),

then pairs **every generalist with every specialist** (4 × 2 = **8 cascade pairings**) using a hard gate:

```python
preds_base   = argmax(probs_base)                     # 24-way generalist decision
is_psk_qam   = isin(preds_base, GLOBAL_INDICES_FOR_BOOSTER)   # hard gate G(X)
# gated rows only:
p_weighted   = 1.0 * probs_base[:, PSKQAM_COLS] + B * probs_boost
final_pred   = PSKQAM_COLS[argmax(p_weighted)]         # equivalent to Eq. (16)'s arg-max
```

`B` (the specialist's unnormalized fusion weight, `A` implicitly fixed at 1.0) is grid-searched over `np.arange(1.0, 15.2, 0.4)` to maximize accuracy. Per-SNR accuracy is aggregated as mean ± std across the 3 seeds. On the last seed only, it also times CPU inference for the base+conditional-specialist pipeline (mirroring the paper's conditional-execution latency model).

250 max epochs / 15 patience (best-val-loss criterion, no LR scheduler — see [notes](#notes-for-exact-reproduction)), checkpoints cached under `results_AMR_specialist_evaluation/`.

```bash
python amr_specialist_evaluation.py
# → results_AMR_specialist_evaluation/final_boosting_statistics.json
# → Fig. 10, Table IV (all eight SAC pairings)
```

### 6. Efficiency profiler

**`EfficiencyReport.py`**

A static, **CPU-only, dataset-free** profiler. It rebuilds every architecture from this repo (generalists at 2ch/4ch, both specialists, every bagging tier, every cascade pairing) with random weights and shape-matched dummy tensors, then measures/derives, for each entity, all of:

**Params · fp32 memory (MB) · MACs (G) · FLOPs (G) · latency (ms) · throughput (frames/s)**

...under three routing scenarios for cascades — **Best** (`p → 0`, specialist never fires), **Average** (`p` = the measured/assumed routing fraction, default the balanced prior `11/24 = 0.4583`), **Worst** (`p → 1`, specialist always fires). Standalone models and always-on bagging ensembles are, by construction, identical across all three (there's no data-dependent branching to vary).

Because parameter counts, FLOPs, and memory depend only on architecture + input shape (not learned weights or data), and none of these networks has data-dependent control flow, this script needs **no trained checkpoints and no HDF5 file** — everything is either exact (params/FLOPs/memory) or benchmarked on synthetic tensors of the right shape (latency/throughput).

```bash
python EfficiencyReport.py
# env overrides (all optional): PROF_BATCH, PROF_WARMUP, PROF_ITERS,
# PROF_BATCH1, PROF_B1_ITERS, PROF_THREADS, PROF_ROUTE_P, PROF_OUTDIR
```

Outputs (default `./efficiency_report/`):

| File | Contents |
|---|---|
| `standalone_efficiency.csv` | every generalist (2ch & 4ch) + both specialists, standalone → **Table V** |
| `bagging_efficiency.csv` | all 7 bagging tiers (4 baseline + 3 optimized) → **Table VI** |
| `cascade_efficiency.csv` | all 8 cascade pairings, Best/Average/Worst → **Table VII** |
| `efficiency_best_avg_worst.csv` / `efficiency_long.csv` | master / long-format dumps of everything above |
| `table_baw_full.tex`, `table_baw_compact.tex`, `table_cascade.tex`, `table_bagging.tex` | camera-ready LaTeX table snippets |
| `run_metadata.json` | CPU model, thread count, torch build, profiler settings (for citing the measurement platform) |

> Table VIII (per-SNR accuracy ± 3-seed std for all 15 deployed ensemble/cascade systems) is **not** produced here — it's assembled by combining the `snr_curve_mean` / `snr_curve_std` fields from the Bagging scripts' and `amr_optimized_bagging.py`'s aggregated JSON (7 bagging rows) with `final_boosting_statistics.json` from `amr_specialist_evaluation.py` (8 cascade rows). See the [output file map](#output-file-map) below.

## Figure/Table ↔ script cross-reference

| Paper item | What it shows | Produced by |
|---|---|---|
| Table I | Modulation classes in RML2018 | — (dataset description) |
| Table II | Baseline vs. enhanced architecture comparison | — (architecture description; params match `param_stats()` in `EfficiencyReport.py`) |
| Fig. 1, Fig. 2 | Baseline generalists: accuracy vs. SNR / confusion matrices | `Bagging_NoPI_std.py` |
| Fig. 3 | Framework diagram | — (schematic) |
| Fig. 4 | Baseline-model bagging ensembles vs. SNR | `Bagging_NoPI_std.py` |
| Table III | Deployed generalist accuracy across the 6 training conditions | `Bagging_NoPI_std.py` + `Bagging_PI_std.py` |
| Fig. 5 | Per-backbone accuracy across all 6 training conditions | `Bagging_PI_std.py` |
| Fig. 6 | Baseline vs. optimized bagging ensembles | `amr_optimized_bagging.py` |
| Fig. 7, Fig. 8 | Specialist candidates: comparison / across 6 conditions | `Boosting_NoPI_std.py` + `Boosting_PI_std.py` |
| Fig. 9 | Best specialist vs. best generalist, PSK/QAM traffic only | `amr_optimized_psk_qam.py` (generalists) + `Boosting_NoPI_std.py`/`Boosting_PI_std.py` (specialists) |
| Fig. 10, Table IV | The 8 SAC pairings vs. reference generalists | `amr_specialist_evaluation.py` |
| Fig. 11 | Confusion matrices of the fused cascade | `amr_specialist_evaluation.py` |
| Table V | Per-sample cost profile, standalone models | `EfficiencyReport.py` → `standalone_efficiency.csv` |
| Table VI | Per-sample cost profile, always-on bagging | `EfficiencyReport.py` → `bagging_efficiency.csv` |
| Table VII | SAC system profile, Best/Average/Worst | `EfficiencyReport.py` → `cascade_efficiency.csv` |
| Fig. 12, Fig. 13 | All deployed systems vs. SNR / SNR-resolved improvement heatmap | combine outputs of `Bagging_PI_std.py`, `amr_optimized_bagging.py`, `amr_specialist_evaluation.py` |
| Table VIII | Per-SNR accuracy ± 3-seed std, all 15 deployed systems | combine `Bagging_*`/`amr_optimized_bagging.py` (7 bagging rows) + `amr_specialist_evaluation.py` (8 cascade rows) |

No plotting code is included in this set of scripts — everything above lands as JSON/CSV; plug it into matplotlib/seaborn (or the `.tex` table snippets from `EfficiencyReport.py`) to regenerate the figures.

## Output file map

| Script | Results directory | Key output file(s) |
|---|---|---|
| `Bagging_NoPI_std.py` | `results_data_voting_comprehensive_I2_std/` | `results_aggregated_2ch_TrainMin-10.json` |
| `Bagging_PI_std.py` | `results_data_voting_comprehensive_I4_std/` | `results_aggregated_4ch_TrainMin{-20,-14,-10}.json` (+ cached `.pth`) |
| `Boosting_NoPI_std.py` | `results_data_boostingI2_std/` | `results_aggregated_imp_2ch_TrainMin{-20,-14,-10}.json` (+ cached `.pth`) |
| `Boosting_PI_std.py` | `results_data_boostingI4_std/` | `results_aggregated_imp_4ch_TrainMin{-20,-14,-10}.json` (+ cached `.pth`) |
| `amr_optimized_bagging.py` | `amr_bagging_optimized/` | `results_aggregated_bagging_optimized.json` (+ cached `.pth`) |
| `amr_optimized_psk_qam.py` | `results_psk_qam_baselines/` | `final_psk_qam_statistics.json` (+ cached `.pth`) |
| `amr_specialist_evaluation.py` | `results_AMR_specialist_evaluation/` | `final_boosting_statistics.json` (+ cached `.pth`) |
| `EfficiencyReport.py` | `efficiency_report/` (override with `PROF_OUTDIR`) | see the table in [§6](#6-efficiency-profiler) |

Every JSON here follows the same shape: an aggregated `*_mean` / `*_std` pair per SNR bin, plus a `raw_seed_runs` (or per-seed nested dict) list for full traceability back to the 3 individual seeds.

## Reproducing the paper end to end

```bash
export HDF5_DATA_PATH=/path/to/RML2018.hdf5

# 1. Baseline sweep (generalists + raw bagging) — Figs. 1, 2, 4, 5; Table III
python Bagging_NoPI_std.py
python Bagging_PI_std.py

# 2. Specialist sweep — Figs. 7, 8
python Boosting_NoPI_std.py
python Boosting_PI_std.py

# 3. Optimized configurations — Figs. 6, 9, 10; Table IV
python amr_optimized_bagging.py
python amr_optimized_psk_qam.py
python amr_specialist_evaluation.py

# 4. Cost profiling — Tables V, VI, VII (no dataset needed, runs independently/first if you like)
python EfficiencyReport.py
```

`EfficiencyReport.py` has no dependency on the other six scripts and can be run at any point (even with no dataset downloaded at all).

## Notes for exact reproduction

A few implementation details worth knowing if you're matching numbers back to specific paper tables:

- **Bagging ensemble membership is fixed by architecture, not by rank.** `Bagging_NoPI_std.py` / `Bagging_PI_std.py` hard-code `Top2_LSTM_MCLDNN` = LSTM+MCLDNN and `Top3_LSTM_MCLDNN_PETCGDNN` = LSTM+MCLDNN+PETCGDNN via the `indices` list in `ensemble_configs`. The manuscript's prose names its Top-2/Top-3 tiers by rank (the *two*/*three* strongest individual generalists, which — per the reported single-model accuracies — are LSTM+GRU and LSTM+GRU+MCLDNN). All-4 and All-5 are unaffected (same four/five members either way). If you need the row labeled "Bagging LSTM & GRU" in Table VIII exactly, change `indices` to select by validation rank rather than by the shipped literal list.
- **`B` (specialist fusion weight) is grid-searched directly against the evaluation split** in `amr_specialist_evaluation.py`, rather than against a separate held-out validation split as described in the manuscript's weight-selection procedure. Swap in a validation-only search if you need a strictly held-out selection.
- **Two different train/val/test partitioning conventions are in play.** `Bagging_*` and `Boosting_*` fix the partition with `np.random.seed(2016)`, so only weight init / batch order / dropout vary across the three seeds. `amr_optimized_bagging.py`, `amr_optimized_psk_qam.py`, and `amr_specialist_evaluation.py` instead call `split_data(n, seed)` with the *training* seed, so the partition itself also changes seed-to-seed in those three scripts.
- **The in-script "cascade failure rate"** (`calculate_cascade_failure`, used in `Bagging_*` / `Boosting_*` / `amr_optimized_bagging.py`) is a monitoring diagnostic over a 6-class hard subset (`32/64/128/256-QAM, 16/32-PSK`) at a fixed 0.80 confidence threshold. It is conceptually related to, but not numerically identical to, the formally defined gate-leakage rate β (Eq. 17) computed over the full 11-class routing decision in the paper.
- **Early-stopping criterion differs by script family:** `Bagging_*` / `Boosting_*` / `amr_optimized_bagging.py` track *best validation accuracy* with a `ReduceLROnPlateau` schedule; `amr_optimized_psk_qam.py` and `amr_specialist_evaluation.py` track *best validation loss* with a fixed learning rate. All use Adam, batch size 256, initial LR `1e-3`.

| Script | Max epochs | Patience | Best-model criterion | LR schedule |
|---|---|---|---|---|
| `Bagging_NoPI_std.py` | 150 | 15 | max val accuracy | ReduceLROnPlateau (×0.5, patience 5, floor 1e-6) |
| `Bagging_PI_std.py` | 150 | 15 | max val accuracy | ReduceLROnPlateau (same) |
| `Boosting_NoPI_std.py` / `Boosting_PI_std.py` | 100 | 15 | max val accuracy | ReduceLROnPlateau (same) |
| `amr_optimized_bagging.py` | 150 | 15 | max val accuracy | ReduceLROnPlateau (same) |
| `amr_optimized_psk_qam.py` | 150 | 15 | min val loss | fixed (no scheduler) |
| `amr_specialist_evaluation.py` | 150 | 15 | min val loss | fixed (no scheduler) |

## Citation

```bibtex
@article{mahabub2026physics,
  title   = {Physics-Informed Bagging and Specialist-Augmented Cascade Ensembles
             for Automatic Modulation Classification},
  author  = {Mahabub, Atik and Vakili, Shervin},
  journal = {IEEE Open Journal of Signal Processing},
  year    = {2026},
  note    = {Open access, CC BY 4.0. Volume/issue/DOI to be finalized on publication --
             check the IEEE Xplore listing for the final record.}
}
```

Code: <https://github.com/atikmahabub42/Ensemble_AMR.git> (as cited in the manuscript).
Dataset: RadioML 2018.01A, O'Shea, Roy & Clancy, *IEEE J. Sel. Topics Signal Process.*, 2018 — <https://www.deepsig.ai/datasets>.

## Contact

- **Atik Mahabub** — atik.mahabub@inrs.ca
- **Shervin Vakili** (corresponding author) — shervin.vakili@inrs.ca

INRS–ÉMT, Montréal, QC, Canada.

---

*No license file is currently included for the code in this repository — the CC BY 4.0 notice on `main.pdf` covers the manuscript text/figures, not necessarily the source files. Add a `LICENSE` (e.g. MIT/Apache-2.0) if you want to state reuse terms for the code explicitly.*
