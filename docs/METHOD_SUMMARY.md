# Method summary — team Composition (Human Team track)

Draft for P3 submissions. Update the per-board section with the exact candidate name and file SHA-256
before each submission.

## One shared architecture for all three tasks (Generality Award)

Every prediction is built by the same three-stage transport model; nothing is sampled from noise.

1. **Carrier.** Real cells from the closest observed condition (last observed stage for extrapolation,
   bracketing stage for interpolation, the closest observed knockout or wild type for T3). Each carrier
   cell keeps its within-gene ranks (gene-gene co-variation) and, in T2, its own 3D coordinates
   (spatial neighbourhoods).
2. **Composition shift.** Carrier cells are resampled with an exponential tilt w_i ∝ exp(β z_i), where
   z_i is the cell's standardised projection on a developmental direction. This moves cell-type
   proportions, which is how most of the pseudobulk change arises between stages. For T1 the score is
   split into its between-type part (the mean of z within each of our own annotated cell types) and the
   within-type residual, tilted with separate strengths; the two T1 candidates differ in how far the
   composition is moved (resampled blood-cell share 37% vs 18%, from 15% at E10.5).
3. **Marginal shift.** Per-gene changes are applied either as affine combinations of observed quantile
   functions (rank-mapped onto the carrier) or as a count-space log fold change
   (expm1, multiply by exp(λ·LFC_g), renormalise each cell to its original total, log1p).
   For T2, coordinates are optionally displacement-interpolated by optimal transport between the two
   bracketing embryos in a canonical (centred, PCA-aligned, unit-RMS) frame.

What is shared: the carrier / tilt / marginal-shift operators and the code path (`vec/expr.py`,
`vec/methods.py`). What differs per task: the gene panel, whether coordinates exist, and which observed
conditions serve as carrier and direction.

## Data used

- Released training data and the official P2 validation answers obtained through the P3 opt-in
  (T1 E10.5; T2 E7.5, E8.5, E10.5; T3 Gata4 KO E8.75). No test ground truth.
- **External (T1 and T2 heart only):** UCSC Cell Browser "Mouse Developing Heart"
  (https://cells.ucsc.edu/?ds=mouse-dev-heart; University of Pittsburgh; CD1 and C57BL/6 wild-type
  hearts, MULTI-seq barcoded scRNA-seq). **All cells staged after E9.5 up to and including E13.5 were
  removed at ingest, before any use** (`jobs/ext_heart.py`). Stages used: E9.5 and E14.5–E18.5
  (postnatal stages present but unused unless stated). Only expression counts and stage labels are used;
  the authors' cell-type labels, clusters and embeddings are not used, since they were derived with the
  protected stages present.
- No other external data, pretrained models or literature-derived gene lists.

## Per board (fill in at submission time)

| Board | Candidate | Carrier | Direction / shift | External data |
| --- | --- | --- | --- | --- |
| T1:test | `t1_bw150_090_l045` / `t1_bw050_125_l045` | own E10.5 cells | tilt along ext(E14.5–17.5)−ext(E9.5), split into a between-type part (strength 1.5 / 0.5; our own official E10.5 cell-type labels) and a within-type part (0.9 / 1.25); count-space external LFC λ=0.45; haemoglobin genes excluded from the external signal | UCSC heart, as above |
| T2:heart:test_extrap | `heartA_b05_l06_r13` / `heartB_b05_l06_r16` | own E10.5 cells + own coordinates | tilt β=0.5 along the same external direction; external LFC λ=0.6; coordinates scaled ×1.3 / ×1.6 | UCSC heart, as above |
| T2:embryo:test_interp | `emb_f50_morph30` | own E7.5 cells | quantile midpoint E7.5/E8.0; OT morph 0.3 toward E8.0 | none |
| T3:bcatenin | `t3A_gata4_pooled` / `t3B_delay` | pooled Gata4 KO E8.75 cells (Gata4 column mapped to WT) / WT E8.75 moved toward WT E8.5 | — | none |

Parameter choices were made on folds built from released and validation data only; returned test scores
are used solely to choose between pre-built candidates.
