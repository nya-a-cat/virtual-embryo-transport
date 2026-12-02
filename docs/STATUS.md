# Final P3 standing (2026-11-14): all 8 attempts used, total 194.75, rank 17 / 169

| Board | Attempt 1 | Attempt 2 | Kept |
| --- | --- | --- | --- |
| T1:test | `t1_bw200_125_l030` 58.27 (DES 63.3, DCS 70.1, MMD 53.5, var 44.4) | `t1_bw050_125_l045` **69.97** (73.7, 77.6, 67.2, 59.9) | 69.97 |
| T2:heart:test_extrap | `heartA_b05_l06_r13` 40.82 (E10.5 carrier; MMD 26.5, nbhd 34.4) | `heart_e95_f025_l06cc` **56.03** (E9.5 carrier; DES 52.3, DCS 62.2, MMD 52.1, var 53.1, d2 54.0, occ 49.2, scale 80.4, nbhd 53.1) | 56.03 |
| T2:embryo:test_interp | `p3_anchor_scale` **73.49** | `emb_hurdle_mix_close` 68.95 | 73.49 |
| T3:bcatenin | `t3A_gata4_pooled` 49.49 | `t3_mix20_f10` **60.02** (DES 54.9, DCS 60.5, severity 74.9, MMD 46.8, var 51.1) | 60.02 |

What the second attempts showed (selection lessons, not used to compute anything):
- T1: the strong between-type tilt (blood 15% -> 42%) overshot on the 2-day step; the mild one (18%) improved
  all four metrics. The 1-day folds over-rewarded composition shifts.
- Heart: an E10.5 carrier is a worse population model of the E12.5 truth than the E9.5 reference copy (the
  broader E10.5 dissection); an E9.5 carrier with a mild change brought every distribution metric back above
  the floor. Also found and fixed in the candidate: count-space mean matching scaled barely-expressed genes by
  up to e^5 (values ~11.5 vs an observed max of ~8.5); capped at e^1, external LFC clipped to +-1.5.
- T3: a wild-type carrier with a small forward stage shift (20% real E9.5 cells + 10% quantile shift) beat the
  knockout-cell carrier, as the leave-one-genotype-out analysis predicted.
- Not run: the Gata4 target-gene parity test for the Wnt prior (results lost with a reclaimed VM); no prior
  was used in any submission.

# P3 submissions made on 2026-11-13 (approved by the captain; files archived in results_colab/final)

| Board | File | Score | Board rank | Attempts used | Per-metric skills (x100) |
| --- | --- | --- | --- | --- | --- |
| T3:bcatenin | `t3A_gata4_pooled` (sha a9122fe1) | **49.49** | 116 / 132 | 1 of 2 | DES 51.6, DCS 60.5, severity 50.0, MMD 31.4, variogram 32.4 |
| T2:embryo:test_interp | `emb_hurdle_mix_close` (sha 277407d0) | **68.95** (board keeps the earlier 73.49) | 12 / 116 | 2 of 2 | DES 63.8, DCS 73.0, MMD 77.0, variogram 61.3, d2 86.2, occupancy **3.9**, scale 93.8, neighbourhood 75.4 |
| (earlier) embryo | `p3_anchor_scale` | 73.49 | | | DES 64.2, DCS 69.7, MMD 72.1, variogram 66.2, d2 53.0, occupancy **100.0**, scale 91.1, neighbourhood 75.9 |

Lessons (use for selection only, never to compute a prediction):
- T3: same-genotype replicate transfer (81 on the Gata4 board) did not carry over to another genotype. Direction
  was weakly right (DCS above floor), but the response on the truth's DE genes did not track (severity at floor)
  and Gata4 KO cells are a worse population model for the beta-catenin KO than wild-type cells (MMD / variogram
  far below floor). Attempt 2 should use a wild-type carrier.
- Embryo: occupancy_dice on the test board is extremely sensitive. Copied stage coordinates scored 100; the OT
  morph scored 3.9, which cost ~8 points and more than cancelled the gains in d2 (+33), MMD (+5) and DCS (+3).
  None of our folds showed this (occupancy skill 0.5-0.9 with morph). We should have read the per-metric
  breakdown of the earlier 73.49 entry before changing geometry. With occupancy at 100 the same file would have
  scored ~77.
- Both boards scored well below their backtests: treat fold numbers for T1 / heart as optimistic, and prefer
  candidates that keep real, unmodified coordinates on the heart board.
- The server requires `confirm_final=true` on a scored P3 POST (tools/submit_local.py sends it only with
  `--confirm <board>`).

Standings after these: total 86.24 (embryo 73.49, T3 49.49; T1 and heart not yet submitted), rank 91 / 160.
Leader 215.41. Board tops have moved: embryo 81.0, T3 78.3.

# Status (2026-11-12)

Nothing has been submitted in P3 except the earlier embryo entry (73.49). All candidates below pass the
free server format check; files are archived in `results_colab/` (`out/sub/<name>.h5ad` + `.json`).

## Candidates

| Board | A | B | Notes |
| --- | --- | --- | --- |
| T1:test | `t1_bw200_125_l030` (robust choice of the 320-config sweep) | `t1_bw100_125_l045` (composition hedge, already built) | hedge on E12.5 composition |
| T2:heart:test_extrap | `heartA_b05_l06_r13` | `heartB_b05_l06_r16` | hedge on 2-day growth (radius x1.3 / x1.6) |
| T2:embryo:test_interp | `emb_hurdle_mix_close` (hurdle on E8.0-matched expression, OT 0.3; +3.7 over legacy in backtest) | `emb_legacy_close` (legacy, brackets E7.5/E8.0) | one attempt left; 73.49 on the board; see robust sweeps 2026-11-13 (`emb_best_close` superseded) |
| T3:bcatenin | `t3A_gata4_pooled` | `t3_dev08` (forward shift toward E9.5) | cannot be backtested across genotypes; `t3B_delay` (backward) only as a fallback if A's real score is clearly below 50 (direction reversed) |

The earlier T1 candidates `t1_bw150_090_l045` and `t1_bw050_125_l045` are superseded by the two above.

T1 and heart use external data (see METHOD_SUMMARY.md): find where P3 disclosure is entered before submitting.

## Backtests (local scorer; measured anchors are pessimistic, compare rows not boards)

| Fold | Reference | Best | Config |
| --- | --- | --- | --- |
| T1 carrier E9.5 -> E10.5 | E8.5 (two back) | 82.6 | between 2.0 / within 0.9, LFC 0.3, no Hb |
| T1 carrier E9.5 -> E10.5 | E9.5 (published anchors) | 73.0 | same |
| T1 carrier E8.5 -> E10.5 (2-day) | E8.5 | 69.9 | uniform tilt 1.25, LFC 0.45 |
| heart carrier E9.5 -> E10.5 | E8.75 (two back) | 78.7 | tilt 0.5, LFC 0.6, radius x1.3 |
| heart carrier E9.5 -> E10.5 | E9.5 (published anchors) | 62.7 | same |
| embryo E7.5 from E7.25/E8.0 | E6.75 (two back) | 75.8 | quantile interp + OT morph |
| embryo E7.5 from E7.25/E8.0 | E7.25 (published anchors) | 63.5 | same |
| T3 Gata4 rep2 from rep1 cells | WT E8.75 | 81 | same-genotype diagnostic only |

## Open questions (asked on Slack, unanswered)

1. Reference stage of the test boards (metadata suggests the last original training stage for T1 / embryo).
2. Whether the external-data use is acceptable, and where to disclose it for a P3 submission.

## Literature check (2026-11-12)

- Organisers' NeurIPS proposal: `copy_last` reproduces "the most recent training stage" (supports the
  reference-two-back reading); official simple baseline is `pseudobulk_shift` (per-cell-type constant velocity
  on real cells of the last stage); T3 knockouts are conditional, beta-catenin "more broadly expressed".
- Perturbation benchmarks (Ahlmann-Eltze et al. 2025; Systema, Vinas Torne et al. 2025; Virtual Cell Challenge
  2025 wrap-up): simple / mean-of-perturbations baselines are not reliably beaten, because perturbed-vs-control
  differences are largely systematic. Supports T3 candidate A (pooled Gata4 KO cells).
- Nuclei vs whole cells: mitochondrial, ribosomal and dissociation-stress genes are higher in whole cells.
  Tested by excluding these classes from the external signal: ribosomal -3.2, mitochondrial -0.9, others
  within +-0.3 on the T1 folds. Not adopted (only the haemoglobin exclusion stays).
- Spatial alignment methods (PASTE, moscot, DeST-OT, Spateo) match on expression and position jointly.
  Tested as a fused cost in the OT morph: worse than purely spatial matching on both embryo folds
  (neighbourhood term drops). Not adopted.

## Reweighting ceiling and attempts to create absent states (2026-11-13)

Diagnostic on the T1 fold (carrier E9.5 -> E10.5; uses the fold truth for analysis only): resampling E9.5
cells by their realised E10.5 descendant mass caps at 86.9 (ref two back) / 77.2 (published anchors), vs
82.6 / 73.1 for the current recipe and ~100 for real E10.5 cells. Reweighting is nearly exhausted; the rest of
the gap is states absent from the carrier. Attempts to create them, all on the 1-day folds and the 2-day fold:

| Attempt | Result |
| --- | --- |
| Growth weights learned on E8.5->E9.5 (kNN descendant mass + regressor) | does not transfer (Spearman 0.09 vs 0.46 for the external projection); -2 to -30 |
| Own cell-level displacement x + gamma (x - ancestor(x)) | always worse (best -1.0, up to -30) |
| State-conditional external change (OT inside the external atlas, transferred by kNN) | within noise (+-0.4); cross-platform match quality is poor (median 0.14-0.19) |
| Poisson count redraw to switch genes on | the null redraw alone costs 5-8 points (variogram, MMD) |

Literature survey (methods only; no protected-stage or held-out-genotype results collected): no published method
is shown to create correct new cell states when extrapolating; generative extrapolators beat a copy-last
baseline but improve on each other by only a few percent (scNODE, flow matching, scTimeBench), and for
perturbations simple mean / systematic-shift baselines remain hard to beat (Systema, Virtual Cell Challenge).

## Embryo legacy vs new recipe; T3 delay decomposition (2026-11-13)

`jobs/bt_emb_oldnew.py` (log `emb_oldnew`, `out/emb_oldnew.json`). legacy = P3 method behind the 73.49 entry
(5000 left-bracket carrier cells, per-cell-type hurdle + quantile anchoring, `vec.expr.hurdle_map`); new =
current recipe (global quantile interpolation + OT morph 0.3). Headline +- sd over seeds:

| Board | Brackets (target) | legacy | new | new - legacy |
| --- | --- | --- | --- | --- |
| val_interp (published anchors) | E7.25/E8.0 (E7.5) | 64.38 +- 0.37 | 62.80 +- 0.29 | -1.6 |
| fold_ref6.75 (ref two back) | E7.25/E8.0 (E7.5) | 77.72 +- 0.25 | 75.83 +- 0.53 | -1.9 |
| fold_7.25 far | E6.75/E8.0 (E7.25) | 52.40 +- 0.69 | 50.90 +- 0.83 | -1.5 |
| fold_7.25 close | E6.75/E7.5 (E7.25) | 55.29 +- 1.21 | 56.82 +- 0.96 | +1.5 |
| close - far gain | | +2.9 | +5.9 | |

Legacy wins on mmd_unbalanced, variogram and occupancy; new wins on d2_shape and slightly on de_score.
Conclusions: at matched brackets legacy is better by 1.5-1.9 on 3 of 4 comparisons; the only reversal (close
brackets, +1.5) is a single fold within ~1 combined sd. A closer bracket helps both (+2.9 / +5.9), but in this
fold "close" moves the right bracket while the carrier stays E6.75; on the test, E7.5/E8.0 instead changes the
carrier (left bracket) to E7.5, which the backtest does not cover. Final embryo candidate: **legacy method with
close brackets E7.5/E8.0** (replaces `emb_f50_morph30`), moderate confidence (~60-65%); expected gain over
73.49 is plausible but not established.

`jobs/t3_decomp.py` (log `t3decomp`). D = KO pseudobulk - WT pseudobulk; projection on the WT forward stage
axis (positive = shifted toward the later stage).

- Gata4 (E8.75): coefficient +0.342, 31% of |D|^2. Mab21l2 (E9.5): +0.154 on the E9.5 axis (4% of |D|^2),
  -0.190 on the E8.75 axis.
- corr(residual Gata4, residual Mab21l2) = -0.054 (+0.006 with the E8.75 axis for both); corr(raw) = -0.149.
- Top residual genes contain each knocked-out gene itself; Nr2f1/Gja1/Gata4 down and Thsd4/Ahnak up in both,
  but Myl7 is down in Gata4 and up in Mab21l2.

| Target | Prediction | de_score | de_direction |
| --- | --- | --- | --- |
| Gata4 rep2 | delay only 0.3 / 0.6 / 1.0 x WT axis | +0.173 / +0.166 / +0.166 | +0.375 / +0.369 / +0.363 |
| Gata4 rep2 | 0.6 x axis + 0.5 / 1.0 x Mab21l2 residual | +0.166 / +0.029 | +0.310 / +0.243 |
| Gata4 rep2 | 0.5 / 1.0 x Mab21l2 residual only | -0.353 / -0.366 | +0.086 / +0.071 |
| Mab21l2 | delay only -0.6 / -0.3 x WT axis | -0.115 / -0.120 | -0.338 / -0.289 |
| Mab21l2 | delay only +0.3 / +0.6 x WT axis | +0.173 / +0.182 | +0.373 / +0.393 |
| Mab21l2 | 0.5 / 1.0 x Gata4 residual only | +0.105 / +0.086 | +0.065 / +0.051 |
| Mab21l2 | 0.5 / 1.0 x Gata4 raw response | -0.039 / -0.039 | -0.091 / -0.114 |

severity_slope is mostly at its floor (-6.908) and not informative here (Gata4 delay-only: -1.29 / -0.61 /
-0.11 for 0.3 / 0.6 / 1.0). Conclusions: no shared non-delay residual between the two knockouts (corr ~0);
adding the other genotype's residual hurts. A positive (forward-axis) shift transfers in both directions with
similar skill (de_score ~+0.17, de_direction ~+0.37-0.39); the negative sign is clearly wrong; magnitude
0.3-1.0 barely matters for the DE metrics. For an unseen knockout (beta-catenin) the transferable part is a
small FORWARD shift along the WT stage axis, i.e. `t3_dev08` (WT E8.75 moved toward E9.5); the backward (delay)
shift scores negative, so this evidence argues AGAINST `t3B_delay` (WT E8.75 moved toward E8.5), not for it
(corrected 2026-11-13; an earlier version of this paragraph had the direction backwards). Genotype-specific
residuals, including the knocked-out gene, cannot be predicted from these two. Caveats: two genotypes only, so
the sign is a weak prior; and at E8.75 (the beta-catenin stage) the sign evidence comes from Gata4 alone --
Mab21l2 is at E9.5 and its coefficient changes sign with the stage axis used (+0.154 on the E9.5 axis, -0.190
on the E8.75 axis).

## Embryo factorial: which ingredient of legacy vs new matters (2026-11-13)

`jobs/bt_emb_factorial.py` (log `embfact`, `out/emb_factorial.json`); shared implementation in `vec/legacy.py`
(`interp(op, n, geom)`; `legacy()` = type/5000/own, reproduces the earlier legacy rows exactly). Expression op:
type = per-type hurdle with global fallback, global = hurdle only, rank = global quantile rank-map. Geometry:
own = carrier coordinates, morph15 = OT 0.15 with carrier expression, morph30o = OT 0.3 with right-bracket
expression (rank only). All rescaled to the log-interpolated radius. Prediction built once, 3 scoring seeds.

Marginal means (val_interp / fold_ref6.75 / fold_7.25 | mean; op and n over the balanced own/morph15 design):

| Factor | Level | Marginal | Note |
| --- | --- | --- | --- |
| op | type | 63.6 / 76.7 / 54.6 \| 65.0 | |
| op | global | 63.7 / 76.8 / 52.8 \| 64.4 | = type on E7.5 folds, -1.8 on fold_7.25 |
| op | rank | 60.6 / 74.0 / 50.7 \| 61.8 | -3.2: loses mmd_u (0.53 vs 0.64) and variogram |
| n | 2000 | 62.8 / 76.2 / 51.9 \| 63.6 | |
| n | 5000 | 63.7 / 76.9 / 53.7 \| 64.8 | best on all boards |
| n | truth | 61.5 / 74.4 / 52.4 \| 62.7 | |
| geom | own | 62.6 / 76.0 / 52.0 \| 63.5 | |
| geom | morph15 | 62.7 / 75.7 / 53.4 \| 63.9 | noise |
| geom | morph30o (rank only) | vs rank/own: +2.4 / +1.7 / +5.6 | d2_shape, neighbourhood; partly offsets rank's loss |

Key configs (headline):

| Config | val_interp | fold_ref6.75 | fold_7.25 | mean |
| --- | --- | --- | --- | --- |
| type/5000/morph15 (best robust) | 64.92 | 77.98 | 55.64 | 66.18 |
| type/5000/own (legacy) | 64.38 | 77.72 | 55.29 | 65.80 |
| rank/5000/morph30o | 63.62 | 76.68 | 57.13 | 65.81 |
| rank/2000/morph30o (new) | 62.98 | 76.00 | 56.45 | 65.14 |

Conclusions: the legacy advantage comes from the hurdle expression operator (rank-map costs ~3 points) and
from 5000 cells (+1.1 over 2000, +2 over truth size); per-type vs global hurdle matters only on fold_7.25.
The OT morph 0.3 with right-bracket expression is the one good ingredient of the new recipe (best on fold_7.25)
but cannot be combined with the hurdle operator as defined. The best robust config, type/5000/morph15, is
ahead of legacy on all three boards but by < 1 point each (noise).

Test candidates (brackets E7.5 carrier / E8.0, f = 0.5, `jobs/make_test.py`, free format check 200, ok):

| Candidate | Config | cells x genes | RMS radius | zero frac | X min / max | sha |
| --- | --- | --- | --- | --- | --- | --- |
| `emb_legacy_close` | type/5000/own | 5000 x 497 | 255.65 | 0.8981 | 0 / 8.53 | 49c32f141ee18009 |
| `emb_best_close` | type/5000/morph15 | 5000 x 497 | 255.65 | 0.8980 | 0 / 8.53 | 6192a1ebf37d422f |

Embryo A = `emb_legacy_close` (the factorial shows no factor change that is reliably better); `emb_best_close`
is an equivalent alternative (+0.3 to +0.5, within noise). Neither has been submitted.

## Robust parameter sweeps: embryo carrier mix, T1, heart (2026-11-13)

Jobs `jobs/sweep_emb.py`, `jobs/sweep_t1.py`, `jobs/sweep_heart.py` (logs `sw_emb`, `sw_t1`, `sw_heart`; full
results in `out/sweep_{emb,t1,heart}.json`, archived in `results_colab/pull_20261113_1639.tgz`). Selection rule
(`vec/robust.py`): regret per fold = fold best - score; rank by worst regret (minimax); near-best = within 1.0 of the
best minimax regret; choice = most near-best grid neighbours (plateau), then least extreme parameters. Differences
< 1 point are ties. Columns below: per-board headline | mean | worst regret.

### A. Embryo: hurdle operator on a mixed carrier (`vec/legacy.py::interp_mix`)

p = fraction of emitted cells whose expression and cell-type label come from the OT-matched RIGHT-bracket cell; fm =
OT position fraction (0 = left cell's own position); op = per-type hurdle with global fallback (type) or global
only. n = 5000, radius log-interpolated. p = fm = 0 / type reproduces legacy exactly (64.38 / 77.72 / 55.29).
Boards val_interp / fold_ref6.75 / fold_7.25; 40 configs.

| Config (p / fm / op) | val_interp | fold_ref6.75 | fold_7.25 | mean | worst regret | plateau |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 / 0.3 / global (choice) | 67.73 | 80.31 | 58.67 | 68.90 | 1.15 | 1.00 |
| 1.0 / 0.15 / global | 68.26 | 80.94 | 57.30 | 68.84 | 1.37 | 0.75 |
| 1.0 / 0.15 / type | 67.41 | 79.92 | 57.28 | 68.20 | 1.47 | 0.75 |
| 1.0 / 0.5 / global | 67.38 | 79.75 | 58.28 | 68.47 | 1.50 | 0.33 |
| 0.75 / 0.15 / global | 67.43 | 80.20 | 57.07 | 68.24 | 1.60 | 0.60 |
| 1.0 / 0.3 / type | 66.94 | 79.35 | 58.67 | 68.32 | 1.93 | 0.50 |
| 0.75 / 0.3 / global | 66.94 | 79.61 | 58.54 | 68.36 | 1.94 | 0.40 |
| 0.75 / 0.15 / type | 66.88 | 79.42 | 57.00 | 67.77 | 1.99 | 0.40 |
| 1.0 / 0.5 / type | 66.64 | 78.81 | 58.29 | 67.91 | 2.24 | 0.67 |
| 0.75 / 0.5 / global | 66.63 | 79.07 | 58.23 | 67.98 | 2.25 | 0.50 |
| legacy 0 / 0 / type (rank 28) | 64.38 | 77.72 | 55.29 | 65.80 | 4.50 | 0 |
| emb_best_close 0 / 0.15 / type (rank 21) | 64.92 | 77.98 | 55.64 | 66.18 | 3.96 | 0 |

Plateau: all 8 near-best configs have p >= 0.75 (p = 1.0: 5) and fm in 0.15-0.5; global 5, type 3. Every p <= 0.5
config is outside. Build-noise check (mean +- sd over build seeds 0-2): legacy 64.54 / 77.83 / 53.85 (mean 65.41);
choice 67.98 / 80.58 / 58.66 (mean 69.07), delta +3.44 / +2.75 / +4.80, mean +3.66; build sd <= 0.3 except legacy
on fold_7.25 (1.09). The gain comes mainly from neighborhood_mmd (skill ~0.65 -> ~0.74 on val_interp), d2_shape and
occupancy on fold_7.25; DE / MMD / variogram are unchanged. Interpretation: the hurdle operator fixes the marginals,
so the carrier only supplies the joint structure, and the more differentiated right-bracket cells (spatial
expression pattern of the later stage) carry it better than the left-bracket cells. Criterion (>= +1.0 mean, no
board worse by > 0.5) met: built `emb_hurdle_mix_close` (E7.5 / E8.0, f = 0.5, p = 1, fm = 0.3, global; 5000 x 497,
RMS radius 255.652, zero frac 0.8984, X 0 / 8.532, sha 277407d0059c4e9d, free format check 200 ok). Not submitted.

### B. T1 (carrier E9.5: fold_ref8.5, val; carrier E8.5: fold_8.5_to_10.5), 320 configs

| between / within / lam / window / n | fold_ref8.5 | val | 2-day | mean | worst regret | plateau |
| --- | --- | --- | --- | --- | --- | --- |
| 2.0 / 0.9 / 0.6 / 17.5 / 5118 | 81.12 | 71.47 | 69.92 | 74.17 | 1.60 | 0.43 |
| 2.0 / 0.9 / 0.6 / 17.5 / 3000 | 81.11 | 71.50 | 69.90 | 74.17 | 1.62 | 0.43 |
| 2.0 / 0.9 / 0.45 / 17.5 / 3000 | 82.13 | 72.42 | 69.58 | 74.71 | 1.67 | 0.62 |
| 2.0 / 0.9 / 0.45 / 17.5 / 5118 | 82.06 | 72.39 | 69.57 | 74.68 | 1.67 | 0.62 |
| 2.5 / 1.25 / 0.45 / 17.5 / 5118 | 81.35 | 71.86 | 69.55 | 74.25 | 1.70 | 0.43 |
| 2.0 / 1.25 / 0.45 / 17.5 / 5118 | 81.29 | 71.35 | 69.85 | 74.17 | 1.71 | 0.50 |
| 2.0 / 1.25 / 0.3 / 17.5 / 5118 (choice) | 82.00 | 72.03 | 69.49 | 74.50 | 1.76 | 0.75 |
| 2.0 / 1.5 / 0.15 / 17.5 / 5118 | 80.99 | 71.19 | 69.33 | 73.84 | 1.92 | 0.33 |
| 2.0 / 0.9 / 0.45 / 15.5 / 3000 | 80.99 | 71.10 | 69.46 | 73.85 | 1.96 | 0.50 |
| 2.5 / 1.25 / 0.15 / 15.5 / 5118 | 81.18 | 71.08 | 69.53 | 73.93 | 1.98 | 0.67 |
| candidate A setting 1.5 / 0.9 / 0.45 / 17.5 / 5118 (rank 80) | 79.57 | 69.78 | 69.52 | 72.96 | 3.29 | 0.12 |
| candidate B setting 0.5 / 1.25 / 0.45 / 17.5 / 5118 (rank 244) | 75.82 | 65.70 | 68.03 | 69.85 | 7.36 | 0 |

(window 17.5 = (14.5, 17.5), 15.5 = (14.5, 15.5).) Plateau (38 near-best configs): between 2.0 (23) or 2.5 (15),
none below; within 0.9-1.25 (28 of 38); lam 0.3 (16) > 0.45 (10) > 0.15 (7) > 0.6 (5); window and n split.
Marginals: between dominates (0.5 -> 2.0: +6.4 / +6.6 / +2.7); within, lam, window and n move < 1 point except
within 0.6 on the 2-day fold (-1.3 to -2.6) and lam 0.15 on the 2-day fold (-1.7). With between held at a candidate's
value, that candidate's own (within, lam, window, n) is the sub-grid robust choice (1.5: worst regret 3.29 vs best
2.87 in the sub-grid; 0.5: 7.36 vs 6.97) -- all within 0.4, ties. Conclusion: do not change lam, within, the window or
the cell count of the T1 candidates; the only lever that matters on these folds is the between-type strength, which
is the deliberate E12.5 composition hedge (candidate A costs 1.7 worst-case regret vs the plateau, B 5.6).

### C. Heart extrapolation (fold_ref8.75, val_extrap), 54 configs, radius x1.3

| beta / lam / n / jitter | fold_ref8.75 | val_extrap | mean | worst regret | plateau |
| --- | --- | --- | --- | --- | --- |
| 0.5 / 0.6 / 8393 / 0 | 78.69 | 62.77 | 70.73 | 0.05 | 0.67 |
| 0.5 / 0.6 / 8393 / 2 (current) | 78.67 | 62.74 | 70.70 | 0.07 | 0.71 |
| 0.25 / 0.9 / 8393 / 0 | 78.74 | 62.64 | 70.69 | 0.13 | 1.00 |
| 0.25 / 0.9 / 8393 / 5 | 78.74 | 62.63 | 70.69 | 0.14 | 1.00 |
| 0.5 / 0.6 / 8393 / 5 | 78.58 | 62.64 | 70.61 | 0.16 | 0.67 |
| 0.25 / 0.9 / 8393 / 2 (choice) | 78.71 | 62.61 | 70.66 | 0.16 | 1.00 |
| 0.5 / 0.9 / 8393 / 0 | 78.50 | 62.66 | 70.58 | 0.24 | 0.80 |
| 0.5 / 0.9 / 8393 / 2 | 78.47 | 62.62 | 70.55 | 0.27 | 0.83 |
| 0.25 / 0.6 / 8393 / 5 | 78.56 | 62.47 | 70.51 | 0.31 | 0.80 |
| 0.25 / 0.6 / 8393 / 0 | 78.55 | 62.46 | 70.50 | 0.31 | 0.80 |

Plateau (24 near-best configs): beta 0.25-0.5 and lam 0.6-0.9 with either n and any jitter; beta 0.75 or lam 0.3
are outside (-1.1 to -1.6). Jitter has no effect (< 0.02); n 8393 is +0.5 / +0.7 over 4000. The current candidate
setting is rank 2 and inside the plateau; the robust choice differs from it by 0.04 mean. No change to the heart
candidates.

## Infrastructure

- GPU path (`vec/gpu.py`, L4): generation and the heavy metrics in torch, same random indices as veckit;
  agreement with the official CPU code checked by `jobs/gpu_check.py` (worst relative difference 1.2e-6).
  T1 config: 26 s -> 1 s.
- External data integrity: a truncated download once produced a 6-cell file silently. Ingest now checks the
  matrix header against the metadata and the gzip stream; loading checks cell count and non-zero count.
- `jobs/setup.py` restores challenge data (threaded) and the external reference in parallel.

## Tried and dropped

Own-trend extrapolation; switch-on/off shifting; mixing platform-corrected external cells; cell-type-resolved
external LFC (label transfer); gene-level regression of the change (does not transfer across stage pairs);
own-direction and stage-classifier tilts; gene-weighted projections; between/within split on the heart board;
tilt on the embryo board; pseudocount and late-window variations.

## T3 post-mortem and attempt-2 candidate (2026-11-13, evening)

Jobs `jobs/t3_ko.py` (log `t3ko`, `out/t3_ko.json`) and `jobs/t3_fine.py` (log `t3fine`, `out/t3_fine.json`);
shared code `vec/ko.py`; new measured-anchor folds `T3:mab21l2` (truth 2515 Mab21l2 cells, reference 5374 WT E9.5)
and `T3:gata4_r1` in `vec/boards.py`. Released data only; no Wnt / beta-catenin knowledge. The real attempt-1
skills were used only to choose among candidates.

### 1. Anatomy of a knockout response (Shapley split of pb(KO) - pb(WT same stage))

WT cell types transferred to KO cells by a classifier of the matching WT stage (CV accuracy 0.82 at E8.75, 0.83 at
E9.5). Shares of |D|^2; DE skills (x100) of each part alone as a pseudobulk prediction on the sample's own board.

| Sample | comp | within | cross | TV(comp) | full DES/DCS/SEV | comp-only DES/DCS/SEV | within-only DES/DCS/SEV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gata4 r1 | 0.12 | 0.61 | +0.26 | 0.20 | 97 / 100 / 100 | 66 / 70 / 84 | 77 / 93 / 96 |
| Gata4 r2 | 0.18 | 0.48 | +0.34 | 0.33 | 99 / 100 / 100 | 69 / 75 / 87 | 70 / 83 / 94 |
| Mab21l2 | 0.06 | 0.87 | +0.08 | 0.20 | 100 / 100 / 100 | 59 / 63 / 75 | 96 / 98 / 99 |

Gata4 composition: extra-embryonic types (ExEM-1, EXE-Endoderm, HEM-Endoth) and PAM-4 up, IFT-CM / V-CM / NCC down.
Gata4 embryos: composition TV 0.20 between them, corr(response) 0.88 (within part 0.90, composition part 0.70),
77 vs 104 genes with |lfc| >= 0.25 (66 shared, same sign); r1 response -> r2 board DES/DCS/SEV 69/82/95.
Across genotypes (E8.75 vocabulary): corr(response) -0.15, corr(within) -0.13, corr(composition part) +0.04,
corr(per-type log ratios) +0.42.

### 2. WT-based population models (headline; MMD / variogram skill x100)

| Model | Gata4 r2 | Gata4 r1 | Mab21l2 |
| --- | --- | --- | --- |
| WT same stage (5000 cells) | 50.9 (50 / 49) | 51.0 (49 / 50) | 49.8 (50 / 50) |
| WT previous stage cells | 47.3 (38 / 29) | 55.2 (29 / 25) | 59.5 (24 / 29) |
| WT next stage cells | 66.6 (47 / 50) | 57.8 (22 / 31) | 49.5 (20 / 31) |
| cells 75/25 same + next | 65.2 (62 / 59) | 61.3 (55 / 56) | 57.2 (44 / 50) |
| quantile f = +0.3 | 64.3 (58 / 51) | 60.1 (51 / 47) | 55.2 (40 / 52) |
| ORACLE composition (reweight) | 76.7 (76 / 72) | 73.2 (73 / 67) | 61.3 (55 / 52) |
| ORACLE within-type shift only | 83.4 (76 / 72) | 87.5 (77 / 74) | 92.3 (80 / 74) |
| ORACLE composition + within | 98.8 (95 / 92) | 98.6 (95 / 92) | 96.4 (89 / 79) |
| other Gata4 embryo's cells | 81.0 (82 / 85) | 84.6 (71 / 81) | - |

Composition alone closes about half of the distribution gap for Gata4 and little for Mab21l2; the within-type shift
is the larger part in both. Neither is predictable across genotypes (section 3).

### 3. Leave-one-genotype-out transfer, WT carrier (headline; skills DES / DCS / SEV / MMD / VAR x100; 3 seeds)

| Candidate | G->M (Mab21l2 board) | M->G (Gata4 r2) | r1->r2 (same genotype) |
| --- | --- | --- | --- |
| wt_identity | 49.8 (50/50/50/50/50) | 50.9 (41/56/59/50/49) | 50.9 |
| stage f = -0.3 | 57.6 (55/57/70/47/48) | 53.6 (45/58/68/48/37) | 53.6 |
| stage f = +0.2 | 56.4 (55/59/63/44/53) | 62.9 (55/63/81/55/50) | 62.9 |
| stage f = +0.4 | 53.0 (56/61/50/37/51) | 65.4 (55/63/88/59/52) | 65.4 |
| stage f = +0.8 (t3_dev08) | 51.2 (56/62/50/26/43) | 67.0 (55/62/96/55/55) | 67.0 |
| stage f = learned (+0.34 / +0.15) | 53.2 | 61.9 | 63.4 |
| composition g = 1 | 46.8 | 41.1 | 65.0 |
| within-type x0.5 / x1.0 | 46.4 / 45.1 | 46.5 / 45.5 | 71.6 / 75.8 |
| within-type, shrunk to global (n0 200) | 45.1 | 45.2 | 76.8 |
| pseudobulk shift x0.5 / x1.0 | 45.9 / 43.9 | 45.8 / 44.3 | 75.2 / 79.2 |
| comp + within-type x0.5 | 45.1 | 40.7 | 75.5 |
| stage 0.8 + within-type x0.5 | 48.6 | 67.5 | 71.4 |
| stage 0.4 + comp g = 0.5 | 50.2 | 60.0 | 69.7 |
| other KO cells, stage-corrected (attempt-1 analogue) | 47.6 (50/50/50/35/44) | 41.0 (37/50/50/25/25) | 82.2 |

Every component learned from the other genotype (composition, within-type, pseudobulk shift = the other genotype's
response as a one-component 'generic knockout', its cells) is below wt_identity in both cross-genotype directions,
although all of them work within a genotype (r1->r2 up to 82). The only family above wt_identity in both directions
is the genotype-free WT stage shift. Refinement (`t3_fine`; 3 builds x 5 seeds; gain over wt_identity):

| Candidate | Mab21l2 | Gata4 r2 | Gata4 r1 | min | mean (M, G2) | MMD skill on worst board |
| --- | --- | --- | --- | --- | --- | --- |
| stage f = -0.3 | +7.5 | +1.9 | +3.2 | +1.9 | +4.7 | 46.5 |
| stage f = +0.1 | +4.7 | +10.3 | +7.1 | +4.7 | +7.5 | 47.2 |
| stage f = +0.2 | +5.1 | +13.1 | +8.9 | +5.1 | +9.1 | 44.0 |
| **stage f = +0.3 (t3_dev03)** | **+5.0** | **+14.8** | **+9.6** | **+5.0** | **+9.9** | 40.7 |
| stage f = +0.4 | +4.5 | +15.9 | +9.9 | +4.5 | +10.2 | 37.5 |
| stage f = +0.6 | +1.6 | +17.3 | +9.7 | +1.6 | +9.5 | 31.6 |
| stage f = +0.8 (t3_dev08) | +0.7 | +17.8 | +9.2 | +0.7 | +9.3 | 26.8 |
| next-stage cells p = 0.2 | +4.6 | +14.1 | +9.8 | +4.6 | +9.4 | 45.6 |
| next-stage cells p = 0.15 + f = 0.15 | +5.2 | +14.7 | +9.5 | +5.2 | +10.0 | 43.6 |

Absolute headlines of t3_dev03: Mab21l2 56.8, Gata4 r2 64.2, Gata4 r1 60.2. On the Mab21l2 board severity sits at
its floor in 40-50% of seeds for every forward f (the forward stage axis barely tracks its DE genes); on the Gata4
boards never. f = 0.2-0.4 is a plateau (differences < 1 point, within seed noise).

### 4. Consistency with the attempt-1 result (selection only)

Attempt 1 (Gata4 cells) scored DES 51.6, DCS 60.5, SEV 50.0, MMD 31.4, VAR 32.4. Its LOGO analogue (other KO cells)
shows the same pattern in both directions: severity at floor, MMD / variogram far below floor, DES / DCS near floor.
So the failure was predictable: knockout responses do not transfer across genotypes (corr -0.15), and another
genotype's cells carry its own composition and within-type changes as pure distribution error. Families consistent
with "WT cells are a better population than Gata4 cells": WT-carrier stage shifts (all f). Inconsistent:
composition / within-type / pseudobulk transfer and other-KO cells (all below wt_identity in LOGO).

### Decision for the last T3 attempt

Recommended: `t3_dev03` (WT E8.75 cells, marginals 0.3 toward E9.5; 5000 cells x 500 genes, own coordinates;
sha c007a8abca495c74; format check 200 ok; not submitted). It replaces `t3_dev08` as the maximin choice: same
mean gain, but +5.0 instead of +0.7 on the Mab21l2 fold and MMD skill >= 40 on all folds. Estimated
P(score > 50) ~ 0.75, P(score > 60) ~ 0.35. Main risk: the sign of the stage shift is a weak prior (forward is
best for Gata4; for Mab21l2 backward is better, +7.5 vs +5.0); if the beta-catenin response is anti-aligned with
the WT forward axis, expect ~45-50. The expected ceiling of this family is ~60-65, below the board leaders (73-78).
