# 20261227-0020_glymph-050rc2-bench
Request: the best version of Glymph, confirmed and pushed. This is the confirmation run of Glymph 0.5.0rc2, frozen before the run.
Routing: HPC3 A30 (53 public libraries, three wild-type lanes), a Mac Studio with an M5 Max (three public nuclei samples).
Jobs: 60949062 (Glymph), 60949063 (scores), 60949064 (ARS and ERS), 60949065 (tables), 60949068 (wild-type lanes). Status: DONE.
Env: HPC3 conda env `scanpy` (Python 3.12, PyTorch 2.10, CUDA 12). CellBender 0.4.0, SoupX 1.6.2, DecontX, scAR 0.7.0 in their own benchmark envs.

## What 0.5.0rc2 changes against 0.4.1rc3
Calibration only. The output rule and the cell thresholds are those of 0.4.1rc3.
1. A pool with no estimate is tried again with larger starting amounts (`calib_depth_retry`).
2. The cluster-by-cluster reading is not used where the clusters disagree more than 4-fold on the depth-proportional amount (`calib_envelope_max_spread`).
3. A second pass with a weak pull of the constant amount toward the empty-droplet level (`kappa_anchor` 0.01). A pool keeps the first pass where the reading was applied, and where the second pass ends further from the empty-droplet level than the first.
README points 16 to 18 give the data behind each change.

## 12 human + mouse mixtures never used in development

| | Glymph 0.5.0rc2 | Glymph 0.4.1rc3 | CellBender 0.4.0 |
|---|---|---|---|
| Foreign counts removed, every gene equal (ARS) | 0.766 | 0.733 | 0.658 |
| Own counts kept, every gene equal (ERS) | 0.984 | 0.984 | 0.994 |
| Foreign counts removed, by molecule | 90.1% | 88.5% | 83.4% |
| Own counts kept, by molecule | 98.5% | 98.5% | 99.0% |
| Per-cell error | 0.019 | 0.019 | 0.047 |

- Per-cell error: lower than CellBender's in 12 of 12 (Wilcoxon p 0.0005).
- ARS: Glymph is higher in 9 of the 12, CellBender in 3 (`hgmm_10k_5p_gemx`, `hgmm_1k_3p_LT`, `hgmm_20k_5pv2_HT`).
- The gain over 0.4.1rc3 comes from one library. `xeno_HSC_2` had no estimate in 0.4.1rc3 and has one now: ARS 0.347 to 0.753 (CellBender 0.471), foreign counts removed 63.6% to 82.9% (77.6%), cells returned 7,850 to 2,471 (CellBender calls 1,896). The other 11 change by at most 0.005 of ARS.
- At equal retention (CellBender's strength sweep of `../20261226-0335_glymph-041rc2-bench/`, read at Glymph's ERS by interpolation; `matched_retention_vs_cellbender_sweep.tsv`): ARS 0.766 against 0.715, Glymph ahead in 8 of 12 (p 0.20). With the counts pooled over genes 0.762 against 0.716, ahead in 10 of 12 (p 0.002). Over all 26 mixtures: ARS 0.769 against 0.723, 18 of 26 (p 0.024). With pooled counts 22 of 26 (p below 0.001).
- These 12 were scored with each release candidate since 0.3.0. No setting was chosen from them.

## All 27 mixtures, by kind (foreign counts removed, by molecule)

| Kind | Libraries | Glymph 0.5.0rc2 | Glymph 0.4.1rc3 | CellBender 0.4.0 |
|---|---|---|---|---|
| 10x cell lines, used for tuning | 7 | 96.5% | 96.5% | 95.9% |
| 10x cell lines, other | 9 | 93.8% | 93.6% | 91.5% |
| Xenograft skin | 6 | 84.2% | 81.0% | 69.4% |
| BD Rhapsody | 2 | 93.1% | 91.8% | 92.6% |
| Parse Evercode | 2 | 78.6% | 78.9% | 62.3% |
| Nuclei mixture | 1 | 79.5% | 79.4% | 32.3% |

## Kidney with genotype truth (5 libraries)
Per-cell error 0.089 (CellBender 0.097; 0.4.1rc3 0.090). Removed over true background 1.02 (CellBender 0.96; 0.4.1rc3 1.03).

## Speed and memory (one A30, 53 libraries)
Median 109 s per library (CellBender 0.4.0: 2,135 s). Median peak memory 3.2 GB of RAM and 7.0 GB on the GPU (CellBender 11.7 and 8.3).
On an Apple M5 Max: 40 s for 4,400 nuclei, 155 s for 19,000 nuclei.

## Synthetic libraries with a known truth (61 libraries, three grounds)
Tables: `synthetic_blood.tsv`, `synthetic_cortex_plate_source.tsv`, `synthetic_cellbender_simulator.tsv`, the same by gene class (`*_by_gene_class.tsv`, with an oracle row), and `synthetic_libraries.tsv` for the scenarios. Draft figure: `fig2_synthetic_draft.png` (`code/benchmark/synth/fig_synthetic_all_tools.py`).
Every other tool got the list of true cells. Glymph made its own cell call.

Per-cell error, mean over the libraries (in brackets: background removed over true background):

| Tool | Blood, 21 | Cortex nuclei from a plate-based source, 24 | CellBender's simulator, 16 |
|---|---|---|---|
| Glymph 0.5.0rc2 | 0.037 (1.07) | 0.026 (1.00) | 0.008 (1.01) |
| Glymph 0.4.1rc3 | 0.079 (0.43) | 0.026 (0.99) | 0.013 (0.96) |
| SoupX 1.6.2 | 0.041 (1.43) | 0.040 (0.81) | 0.025 (0.84), 14 libraries |
| DecontX with the empty droplets as background | 0.193 (3.69) | 0.046 (1.20) | 0.007 (1.00) |
| DecontX | 0.176 (3.38) | 0.068 (0.89) | 0.025 (0.77) |
| CellBender 0.4.0, automatic settings | 0.089 (0.28) | 0.114 (0.25) | 0.035 (0.79) |
| CellBender 0.4.0, guided where the automatic settings fail | 0.086 (0.31) | 0.093 (0.34) | 0.035 (0.79) |
| scAR 0.7.0 | 0.250 (4.26) | 0.280 (4.19) | 0.053 (1.60) |

- Glymph has the lowest error in 13 of 21 blood libraries (SoupX in 8), in 19 of 24 plate-based libraries (SoupX 3, DecontX with background 2), and in 4 of 16 simulator libraries (DecontX with background in 12).
- CellBender removes the part of the background at the empty-droplet level and little of the part that grows with depth (panel c of the figure).
- In 5 libraries where the empty droplets hold many counts, CellBender at automatic settings took about 25,000 empty droplets for cells and removed 1% to 2% of the background. With the number of cells and of droplets given (`--expected-cells 5000 --total-droplets-included 25000`, tool `cellbender_guided` in the tables) it removes 0.43 to 0.75 of the background there. The figure uses the guided runs for these 5 libraries. Glymph has the lower error in all 5 (0.028 to 0.065 against 0.070 to 0.201 on the 4 plate-based ones).
- With CellBender at its best settings, Glymph has the lower error than CellBender in 20 of 21, 24 of 24 and 16 of 16 libraries.
- SoupX at its defaults fails on 2 simulator libraries (no barcodes under 100 counts).
- Not in these tables: 24 libraries built from a droplet library of cortex nuclei. Their truth is flawed (README point 18).

Where Glymph is weak on these libraries:
- 1,000 cells: 0.23 of the true background removed on blood (no estimate), and 110 to 254 empty droplets returned as cells.
- 1,100 to 1,500 simulated cell fragments are returned as cells in most libraries of 5,000 cells.
- Weakly expressed genes: Glymph keeps 0.59 of their counts on blood (SoupX 0.74, CellBender 0.78).
- One blood library with a low weak-gene level (`pbmc_weak1`): 2.4 times the true background removed.

## Public nuclei kept out of development
Run once with 0.5.0rc2. Unchanged against 0.4.1rc3.
GSE303083 `MUX_01-1`: CellBender (run by the authors) is ahead on most scores, see the README under known limits. ARS 0.560 against 0.691, ERS 0.962 against 0.936, foreign counts removed 72.9% against 80.9%, own counts kept 95.7% against 97.8%, per-cell error 0.038 against 0.047.
GSE243678, against SoupX (run by the authors): foreign Xist removed 47% against 19% and 64% against 36%, Y genes 33% against 14% and 33% against 7%.

## Wild-type mouse brain nuclei (own data, not public yet)
Scores are with the data, outside this repository. 0.5.0rc2 equals 0.4.1rc3 on these lanes.

## How this version was frozen
0.5.0rc1 was frozen and run on 2026-12-26. I found two faults before I read any score of the public libraries.
- The submission left out the platform keys of the 11 split-pool libraries. `10_glymph_array.sbatch` now passes the keys.
- One development library with no truth (`bd_demo_pbmc`) got a constant amount of 2.10 in the pass with the pull and 1.10 in the pass without it. A pull toward 1.0 cannot cause that.

The rule "a pool keeps the first pass where the second pass ends further from the empty-droplet level" answers the second fault. I tested it on the 27 development libraries and 4 synthetic libraries, and froze 0.5.0rc2. Then I made this run and scored it once.

## Open
- The number of barcodes returned as cells changes with the fitted amounts in a library with a long tail of low-count barcodes (`bd_demo_pbmc`: 75,391 with 0.4.1rc3, 105,368 here, 11,370 confident cells, CellBender 22,400). `--call-test` is the candidate answer and is not the default.
- The strength sweep was not run again. The equal-retention numbers use CellBender's curve from the sweep of 2026-12-26.
