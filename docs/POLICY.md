# Competition policy digest (taken from the official site, 2026-11-11)

Sources: <https://virtualembryo.ai/challenge/rules>, `/faq`, `/timeline`, `/evaluation`. The site is
authoritative; this is a summary.

## Who we are

- Team **Composition**, **Human Team** track, captain neko.
- P2 is permanently closed for us (validation answers were unlocked on 2026-10-30). Only P3 remains.

## Dates

| Date | Event |
| --- | --- |
| 2026-12-02 | Final submission deadline (do not leave it to the last hour; uptime is not guaranteed) |
| 2026-12-04 | Official evaluation starts |
| 2026-12-11 | Results announced at NeurIPS |

## Submission budget (P3)

- **2 submissions per test board for the whole of P3**, not per day. Each is scored and published
  immediately and cannot be withdrawn; the board keeps the better one.
- Format checks are unlimited and free. Rejected files cost nothing.
- Maximum file size 1200 MB.
- Test boards: `T1:test` (E12.5), `T2:heart:test_extrap` (E12.5), `T2:embryo:test_interp` (E7.75),
  `T3:bcatenin` (β-catenin KO at E8.75).
- Total = T1 + mean(two T2 boards) + T3. **A board never submitted counts as 0.**
- Prize eligibility: total > 150 (every task above its floor of 50).

As of 2026-11-11: embryo used 1 of 2 (73.49); T1, heart and T3 unused (2 each).

## Data use

- The official P2 validation answers (T1 E10.5, T2 E7.5/E8.5/E10.5, T3 Gata4 KO) **may** be used for P3.
- Test ground truth is never available and may not be recovered by any route.
- External public data, pretrained models and public code are allowed, but **every external source must
  be disclosed with the submission**; non-disclosure is itself a violation.
- Protected stages and genotypes may not be used by any route (directly, via a pretrained model, or via a
  public dataset that contains them):
  - T1: external data **after E9.5 up to and including E13.5 is banned**; **after E13.5** is allowed with
    source and stages stated; exactly E9.5 is allowed.
  - T2 embryo: external data strictly between E7.25 and E8.0 is banned.
  - T2 heart: strictly between E8.25 and E8.75 banned; extrapolation window as for T1.
  - T3: Gata4 / β-catenin (Ctnnb1) knockouts, other alleles of the same gene, and phenocopying
    perturbations count as held-out conditions.
  - A general resource spanning a held-out window may be used only after removing the cells in the window,
    and the removal must be described in the method summary.
- If a source is borderline, ask **before** submitting: virtual.embryo.moonshot@gmail.com.
- Scores may be used to *select* among predictions, never to *compute* one (no inverting the skill map,
  no differencing scores across submissions).
- Code sharing across teams and multiple accounts are disqualifying.

## Scoring (each board 0-100, floor 50, ceiling 100)

skill = d_floor / (d_floor + d), d = distance to the ceiling, clipped at 1. Signed metrics
(`scale_log_ratio`, `severity_slope`) are scored on absolute value. Missing or NaN counts as 0.

| Task | Questions and weights |
| --- | --- |
| T1 | DES 25% · DCS 25% · MMD 30% · CSS (variogram) 20% |
| T2 | expression change 25% (DES .5 / DCS .5) · cell-state distribution 25% (MMD .6 / CSS .4) · shape and scale 25% (d2 / occupancy / scale, 1/3 each) · local spatial organisation 25% (neighborhood_mmd) |
| T3 | DES 30% · DCS 25% · severity_slope 25% · distribution 20% (MMD .6 / CSS .4). **Coordinates are not scored** but must be present |

- DES, DCS and severity_slope depend only on the predicted pseudobulk minus the reference pseudobulk;
  DES and DCS only on its ranking.
- MMD is computed in a 30-PC space fitted on the **truth**; the variogram on random gene pairs.

## Obligations after winning

- A method report within 14 days (published). The organisers may ask to see code or rerun privately.
- Generality Award ($8K, across both tracks): one shared architecture for at least two tasks, described in
  the method summary.

## Organiser clarifications (relayed by the captain, 2026-11-13)

The captain reports that the organisers agreed to both of the following. The original reply text should be
archived with this repo (screenshot or copy) before any prize claim; until it is, treat the scope narrowly.

1. External data: a public dataset that spans the protected window may be used after removing every cell
   inside the window, using only expression counts and stage labels (our UCSC heart use, see below).
2. Generic Wnt pathway knowledge: textbook / public-gene-set knowledge of canonical Wnt / beta-catenin target
   genes may be used for the beta-catenin knockout board, disclosed with the submission.

Scope we hold ourselves to for (2): only generic pathway knowledge (canonical direct targets and feedback
regulators, as in standard reviews and curated pathway sets). No measured results from beta-catenin (Ctnnb1)
knockout embryos or phenocopying perturbations, which remain held-out data under the Rules.

Still unanswered: the reference stage of the test boards; where external sources are disclosed for a Human
Team P3 entry (we embed the full disclosure in the file metadata and name the source in the model label).

## External sources in use (must be disclosed with each submission that uses them)

| Source | Stages kept | Removed | Used for |
| --- | --- | --- | --- |
| UCSC Cell Browser "Mouse Developing Heart" (`cells.ucsc.edu/?ds=mouse-dev-heart`, CD1 and C57BL/6 wild type, Univ. of Pittsburgh) | E9.5, E14.5-E18.5, P0-P9 | every cell staged after E9.5 up to and including E13.5, removed at ingest (`jobs/ext_heart.py`) | per-gene pseudobulk change direction for T1 and T2 heart |
