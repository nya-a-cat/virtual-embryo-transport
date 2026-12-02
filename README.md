# Virtual Embryo Challenge — Team Composition

**Track:** Human Team | **Phase 3 Total Score:** 194.75

Official implementation for **Team Composition** in the **NeurIPS Virtual Embryo Challenge**. Using a single unified three-stage transport architecture across all three competition tasks (T1 temporal extrapolation, T2 spatial-transcriptomic extrapolation and interpolation, and T3 perturbation prediction), our approach achieved a final Phase 3 total score of **194.75**, exceeding the 50.0 prize floor on every test board.

<p align="center">
  <img src="assets/method_animation.gif" alt="Unified Three-Stage Transport Architecture Animation" width="100%"/>
</p>

---

## Overview

Predicting developmental trajectories and genetic perturbations in single-cell and spatial transcriptomics requires simultaneously matching **gene-level marginal shifts**, **cell-type composition changes**, **gene–gene co-variation** (variogram), and **3D spatial tissue organization** (local neighborhoods and global morphology). Generative models that sample from noise often degrade gene–gene co-variation and spatial neighborhood structure.

Instead of sampling synthetic cells from noise, **Team Composition** formulates all four test boards under one shared, interpretable **three-stage transport model** (`vec/expr.py`, `vec/methods.py`):

1. **Real-Cell Carrier Selection** — Anchor predictions on real cells from the closest observed developmental stage or wild-type condition, preserving authentic within-gene ranks (co-variation) and spatial coordinates.
2. **Exponential Composition Tilt** — Resample carrier cells with $w_i \propto \exp(\beta z_i)$ along a standardized developmental axis $z_i$, shifting cell-type proportions without inventing out-of-manifold states.
3. **Rank-Preserving Marginal & Spatial Transport** — Map target per-gene quantile functions (or count-space log fold changes) onto the carrier's within-gene ranks, and optionally morph 3D coordinates via canonical optimal-transport (OT) displacement interpolation.

---

## Method & Conceptual Overview

```mermaid
flowchart LR
    A["Observed Carrier Cells<br/>(Closest Stage / WT)"] --> B["Stage 2: Exponential Tilt<br/>w_i ∝ exp(β · z_i)<br/>(Between & Within Type)"]
    B --> C["Stage 3a: Marginal Transport<br/>Quantile Affine Blend /<br/>Count-Space LFC"]
    C --> D["Rank Mapping<br/>X_g ← Q_tgt(rank(X_g))<br/>(Preserves Variogram)"]
    B --> E["Stage 3b: Spatial OT Morph<br/>(T2 Only)<br/>x(f) = (1-f)a + f·b"]
    D --> F["Final Prediction<br/>(.h5ad)"]
    E --> F
```

### Why Separate Marginals from Co-Variation?
* **Pseudobulk & Marginal Metrics (`DES`, `DCS`, `Severity`, `MMD`)** depend primarily on each gene's marginal distribution and mean shift. By constructing target quantile functions $Q_{\text{target}}(u)$ as affine combinations of observed stages (or shifting counts via $\text{expm1} \to \times \exp(\lambda \cdot \text{LFC}_g) \to \text{renormalize} \to \text{log1p}$), we directly control the target pseudobulk and zero-inflation rate.
* **Co-Variation & Spatial Metrics (`CSS / Variogram`, `Neighborhood MMD`)** depend on joint cell-level structure. By mapping $Q_{\text{target}}$ onto the **within-gene ranks** of real carrier cells (`vec.expr.rank_map`), every cell retains its empirical gene–gene correlation structure and local spatial neighborhood.
* **Composition vs. Within-Type Shift (`vec/tilt.py`)**: Developmental pseudobulk shifts arise largely from changing cell-type proportions. Decomposing the projection $z_i$ into a **between-type** mean $\bar{z}_{c(i)}$ and a **within-type** residual $z_i - \bar{z}_{c(i)}$ allows independent control ($\beta_{\text{between}}, \beta_{\text{within}}$) over cell-type shares and intra-cluster maturation.

---

## Key Features

* **Unified Generality Architecture**: One core codebase (`vec/expr.py`, `vec/methods.py`) parameterized by a declarative `Spec` dataclass handles T1, T2 (heart & embryo), and T3.
* **Zero-Noise Rank Mapping**: Deterministic/jitter-tie-broken rank mapping preserves empirical variograms and avoids Poisson/generative redraw penalties.
* **Safe Count-Space LFC Shifting**: Extreme-value-capped count-space log-fold-change updates (`lfc_shift` / `match_logmean`) prevent outlier inflation on barely expressed genes.
* **Canonical OT Spatial Morphing**: `vec.methods.morph` centers, PCA-aligns (right-handed), and unit-RMS-scales point clouds before solving exact 1-to-1 linear assignment (`scipy.optimize.linear_sum_assignment`) for displacement interpolation.
* **Minimax-Regret Robustness Sweeps**: `vec/robust.py` evaluates candidate recipes across multiple backtest folds and reference-stage hypotheses to select minimax-regret configurations.
* **Official Scorer Parity & GPU Acceleration**: `vec/score.py` and `vec/gpu.py` mirror the official `veckit` metrics and leaderboard skill normalization.
* **Strict Data & Compliance Hygiene**: Protected developmental windows are filtered at ingest (`jobs/ext_heart.py`) and logged explicitly for full reproducibility.

---

## Final P3 Results

Our final Phase 3 total score was **194.75** (Human Team track). Below is the progression from Attempt 1 to Attempt 2 across all four test boards and the official per-metric skill breakdown:

<p align="center">
  <img src="assets/results_overview.png" alt="Final P3 Results Overview" width="100%"/>
</p>

| Board | Target | Attempt 1 | Attempt 2 | Kept Score | Best Candidate | Key Method Configuration |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`T1:test`** | E12.5 Extrap | 58.27 | **69.97** | **69.97** | `t1_bw050_125_l045` | Own E10.5 carrier; between-type tilt 0.50, within-type 1.25; external heart LFC ($\lambda=0.45$, no Hb) |
| **`T2:heart:test_extrap`** | E12.5 Heart | 40.82 | **56.03** | **56.03** | `heart_e95_f025_l06cc` | E9.5 reference carrier + own coords; external tilt & LFC ($\lambda=0.6$, capped) |
| **`T2:embryo:test_interp`** | E7.75 Embryo | **73.49** | 68.95 | **73.49** | `p3_anchor_scale` | Hurdle + quantile anchoring with unmodified stage coordinates (100.0 occupancy) |
| **`T3:bcatenin`** | $\beta$-catenin KO | 49.49 | **60.02** | **60.02** | `t3_mix20_f10` | WT E8.75 carrier + 20% WT E9.5 cells + 10% quantile shift |

### Key Scientific Takeaways
1. **1-Day Folds Over-Reward Aggressive Composition Shifts (T1)**: Reducing the between-type tilt from $\beta=2.0$ (`58.27`) to $\beta=0.5$ (`69.97`, blood share ~18%) improved every metric (`DES 73.7`, `DCS 77.6`, `MMD 67.2`, `Variogram 59.9`).
2. **Population Fidelity Beats Dissection Mismatch (T2 Heart)**: E10.5 dissections had broader non-heart context than the E12.5 truth; switching the carrier to E9.5 with a mild forward shift lifted all distribution metrics above the 50.0 floor (`40.82` $\to$ `56.03`).
3. **Geometry Sensitivity on `occupancy_dice` (T2 Embryo)**: Unmodified real stage coordinates achieved `100.0` occupancy skill (`73.49` total), whereas OT-morphed coordinates dropped occupancy to `3.9` despite improving `d2_shape` (`86.2`) and `MMD` (`77.0`).
4. **Cross-Genotype KO Transfer Fails; WT Stage Mix Generalizes (T3)**: Leave-one-genotype-out evaluation (`vec/ko.py`) showed Gata4 KO cells do not transfer to $\beta$-catenin KO (`49.49`), whereas a WT carrier with a mild forward stage shift (`t3_mix20_f10`) reached `60.02` (`Severity 74.9`).

---

## Repository Structure

```text
virtual-embryo-challenge/
├── assets/                 # Method animation GIF and P3 results figures
├── docs/                   # Policy digest, method summary, and experiment status logs
│   ├── METHOD_SUMMARY.md   # Architecture & external data disclosure
│   ├── POLICY.md           # Competition rules & scoring breakdown
│   └── STATUS.md           # Detailed backtest logs, ablations, and P3 post-mortem
├── jobs/                   # Executable experiment, backtest, sweep, and submission scripts
├── panels/                 # Official gene panels and board index (index.json)
├── tools/                  # Remote Colab sync/execution & submission utilities
│   ├── sync.py             # Bundles repo for remote Colab execution
│   ├── rx.py               # Runs foreground/background/chained jobs on Colab
│   ├── pull.py             # Pulls logs and artifacts from Colab
│   └── submit_local.py     # Format-checks and submits .h5ad predictions
├── vec/                    # Core library
│   ├── expr.py             # Quantile ops, rank_map, hurdle_map, count-space LFC
│   ├── methods.py          # Spec dataclass, build(), canonical(), OT morph()
│   ├── tilt.py             # Exponential tilt scores & between/within-type decomposition
│   ├── external.py         # External UCSC heart reference ingestion & LFC extraction
│   ├── robust.py           # Minimax-regret sweep utilities
│   ├── ko.py               # T3 knockout anatomy & leave-one-genotype-out analysis
│   ├── legacy.py           # Legacy hurdle-anchoring interpolation baseline
│   ├── data.py, boards.py  # Stage data loading & validation/test board definitions
│   ├── evaluate.py         # Multi-seed local evaluation harness
│   ├── score.py, gpu.py    # Official veckit-aligned scoring & GPU acceleration
│   └── submit.py           # Prediction export & format validation
└── veckit/                 # Official scoring library (git submodule: aristoteleo/veckit)
```

---

## Setup & Usage

### 1. Clone with Submodules
```bash
git clone --recursive https://github.com/nya-a-cat/virtual-embryo-transport.git
cd virtual-embryo-transport
```

If already cloned without `--recursive`:
```bash
git submodule update --init --recursive
```

### 2. Environment Requirements
* Python 3.8+
* Core dependencies: `numpy`, `scipy`, `scikit-learn`, `anndata`, `scanpy`, `torch` (optional, for GPU metric evaluation in `vec/gpu.py`)

### 3. Running Backtests & Building Predictions
All heavy computation was designed to run on a Colab GPU runtime via `tools/sync.py` and `tools/rx.py`, using competition data stored under `/content/vec/data`.

```bash
# Sync source code to Colab session
python tools/sync.py

# Run a backtest or candidate generation job remotely
python tools/rx.py --bg jobs/bt_t3.py
python tools/rx.py --tail bt_t3

# Generate final test candidates
python tools/rx.py jobs/make_test.py
```

To use the core operators programmatically in Python:
```python
from vec.methods import Spec, build
from vec.boards import load_panel

genes = load_panel("T1:test")
spec = Spec(
    sources=[("T1", "E10.5", 1.0)],
    carrier=("T1", "E10.5"),
    n_cells=5000,
    seed=0,
)
X_pred, coords_pred = build(spec, genes)
```

---

## External Data & Compliance Disclosure

* **P2 Validation Data**: Official P2 validation answers (T1 E10.5; T2 E7.5, E8.5, E10.5; T3 Gata4 KO E8.75) were used strictly for P3 development and backtesting as permitted by the P3 rules.
* **External Reference (T1 & T2 Heart only)**: UCSC Cell Browser *"Mouse Developing Heart"* (`cells.ucsc.edu/?ds=mouse-dev-heart`, CD1 & C57BL/6 wild-type). **All cells staged after E9.5 up to and including E13.5 were removed at ingest** (`jobs/ext_heart.py`) prior to any analysis. Only expression counts and stage labels were used (author cell-type labels and embeddings were excluded).
* **No Test Ground Truth**: No test ground truth or protected-window data was accessed or used.
