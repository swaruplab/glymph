# Glymph

Platform-general ambient RNA removal for single-cell and single-nucleus RNA-seq, by thinning the observed counts.

The name comes from the glymphatic system, which flushes extracellular waste out of the brain. Glymph does the same for RNA that came from outside the cell.

**Status: version 0.5.0rc3, a release candidate (2026-12-28).** It is 0.5.0rc2 with one change in the cell call: a tall tail of low-count barcodes is no longer taken for the empty wells, so nuclei in wells need no `--low-count` floor. The thresholds of all 200 benchmark libraries are equal to 0.5.0rc2, and the numbers below are those of 0.5.0rc2. 0.5.0rc2 was confirmed once, with frozen code, on 53 public libraries beside CellBender 0.4.0, and on 61 synthetic libraries with a known truth beside CellBender, SoupX, DecontX and scAR. The record is `runs/20261227-0020_glymph-050rc2-bench/RUN.md`. Earlier versions: `docs/version_history.md`.

## How it compares with CellBender

All numbers are Glymph 0.5.0rc2 against CellBender 0.4.0 on the same libraries. The 12 human + mouse mixtures were never used in development. ARS and ERS are the scores of [Cargnelli, Nielsen and Madsen 2026](https://doi.org/10.3389/fbinf.2026.1844838), which weigh every gene equally.

**Where Glymph is better**

| | Glymph | CellBender |
|---|---|---|
| Per-cell error, 12 held-out mixtures (lower in 12 of 12) | 0.019 | 0.047 |
| Foreign counts removed, every gene equal (ARS) | 76.6% | 65.8% |
| Foreign counts removed, by molecule | 90.1% | 83.4% |
| Xenografts, foreign counts removed | 84.2% | 69.4% |
| Parse split-pool mixtures, foreign counts removed | 78.6% | 62.3% |
| Nuclei mixture, foreign counts removed | 79.5% | 32.3% |
| Synthetic blood, per-cell error (removed over true background) | 0.037 (1.07) | 0.086 (0.31) |
| Synthetic cortex nuclei, per-cell error (removed over true background) | 0.026 (1.00) | 0.093 (0.34) |
| CellBender's own simulator, per-cell error (removed over true background) | 0.008 (1.01) | 0.035 (0.79) |
| Run time per library, one A30 GPU (median) | 109 s | 2,135 s |

- On the synthetic libraries Glymph has the lower error in 60 of 61. CellBender has its best settings there: the number of cells and droplets is given where its automatic settings fail.
- Glymph removes the background that grows with a cell's depth. CellBender removes mostly the part at the empty-droplet level.
- Glymph needs no cell number from the user and no vendor cell call. It runs on 10x, BD Rhapsody and Parse data with the same defaults.
- Glymph runs on an Apple GPU: 40 s for 4,400 nuclei and 155 s for 19,000 on an M5 Max.

**Where the two are level**

| | Glymph | CellBender |
|---|---|---|
| Own counts kept, every gene equal (ERS) | 98.4% | 99.4% |
| Own counts kept, by molecule | 98.5% | 99.0% |
| ARS at equal retention (CellBender tuned to keep as much as Glymph) | 0.766 | 0.715 |
| Mouse kidney with genotype truth, per-cell error | 0.089 | 0.097 |
| Mouse kidney, removed over true background | 1.02 | 0.96 |
| 10x cell-line mixtures used in development, foreign counts removed | 96.5% | 95.9% |
| BD Rhapsody mixtures, foreign counts removed | 93.1% | 92.6% |

Background and the reasoning behind the design: `reports/Ambient RNA removal beyond CellBender.md`.

## The idea: measure the background, do not infer it

A generative model of a droplet cannot tell how much of a cell's RNA is background from the likelihood alone: if the model assumes too little, its decoder simply learns to "express" the background genes a little, and the fit is as good. CellBender handles this with priors and a tunable false-positive rate. Glymph measures the amount instead, from **negative controls that every library already contains**:

- A group of similar cells does not express every gene. Counts of those **silent genes** in those cells can only be background.
- Real expression lifts a gene above the background level and never below it, so across the library the silent genes are the *lowest* group of "observed over expected background", and they can be found without labels.
- Fitting each cell's silent-gene counts gives the background amounts directly: how much every partition carries, how much grows with the cell's depth, and how much is chimeric. Each cell's own silent-gene counts then say whether that cell carries more or less than its neighbours, the way reads of another genotype do in a strain mixture.

On the mouse kidney strain mixture (Janssen 2023), where the truth is known from genotypes, this recovered the structure with no labels: whole cells carry a flat amount whatever their depth, and nuclei carry a constant plus an amount that grows with depth. In one library the truth is 0.55 empty-partition levels plus 0.47 per unit of relative depth; 0.3.0 measured 0.60 and 0.44, and 0.4.0rc2 measures 0.69 and 0.33.

## What it does differently from CellBender

| | CellBender | Glymph |
|---|---|---|
| How much background | inferred by the likelihood, held in place by priors | measured from silent genes (`exclusion.silent_budget`), per library and per cell (`cell_multipliers`), then held fixed |
| Kinds of background | ambient, plus swapping in the full model | ambient per partition; ambient that grows with depth (nuclei); chimeric counts with the pool's average cell profile |
| Background structure | one ambient profile per run | one soup per **unit**, one chimera profile per **pool** (10x: library and library; Parse: round 1 well and sublibrary; Rhapsody: cartridge) |
| Where cells end | needs an empty-droplet plateau, or expected cells and total droplets from the user | plateau when there is one (checked to be cell-free by its gene-count dispersion), otherwise the knee of the rank curve; no vendor cell calls needed. On BD Rhapsody the knee gives 8,061 cells where the vendor calls 8,061, and within about 10% on five more cartridges |
| Training | Pyro SVI, 150 epochs, batch 128, dense likelihood | plain PyTorch, a few thousand steps at batch 1,024, likelihood on nonzero entries only, library held as CSR on the GPU |
| Integer output | posterior sampling plus a knapsack solver | same objective in closed form (water-filling and a bisection); optionally also keeps each cell's background total (`thinning.gene_cell_budget`) |
| Count integrity | subtraction only | subtraction only, by construction (`0 <= output <= raw`) |
| Multi-GPU | none | one library per GPU (`glymph batch`, or a Slurm array) |

## Model

For barcode `n` with counts `x[n, :]` summing to `N[n]`, unit `u`, pool `p`:

```
empty partition (y = 0)
  x | N ~ Multinomial(N, (1 - s_p) * soup_u + s_p * chibar_p)
  N     ~ NegBinomial(mean = e_u / (1 - s_p), shape from the spread of the empty partitions)

cell (y = 1)
  ambient UMIs   eps[n] * e_u                     profile soup_u     per partition; eps[n] near k[n]
  swapped UMIs   s_p * N[n]                       profile chibar_p   proportional to depth
  native UMIs    d[n] = N[n](1 - s_p) - eps[n]e_u profile chi[n] = decoder(z[n])
  x | N ~ Multinomial(N, mixture of the three)

measured, not learned
  k[n] = kappa + kappa_d * N[n] / N_ref, then adjusted by the cell's own silent-gene counts
  s_p, kappa, kappa_d   from the silent-gene fit

output
  background share of each nonzero entry  p = (ambient + swapped rate) / total rate
  per gene: remove round(sum over cells of x * p) counts, from the entries where p is highest
```

`soup_u`, `chibar_p` and `e_u` are computed before training (`background.py`). `z`, `eps` and `y` come from an MLP encoder; `y` is enumerated exactly.

### Steps

1. **Priors** (`background.estimate_priors`): empty-partition level, soup profile, cell threshold. Three modes, chosen from the data: plateau, knee, order of magnitude. Also a confident-cell depth (the lowest gap above the threshold).
2. **First fit**: the model learns cell profiles and a latent space.
3. **Calibration** (`exclusion.py`): k-means on principal components of the counts (`multires.pca_embedding`), so that two runs give the same clusters; silent genes; a robust per-cell Poisson fit that drops cells and clusters carrying real expression (doublets); per-cell multipliers.
4. **Second fit** with the measured amounts held fixed, so the decoder gives the background back.
5. **Thinning** (`thinning.py`): integer counts, per gene, most probable entries first.

### What real data changed, in order

The diagnostics are in `code/benchmark/diag_*.py`; the dated account is in each run's `decisions.tsv` (for 0.4.0: `runs/20261118-1245_glymph-040-dev/decisions.tsv`).

1. **The swapped fraction is not identified by the likelihood** (cell-line mixtures, 0.2.0). Read from silent genes instead.
2. **The output rule matters as much as the posterior** (0.1.0): a per-gene budget given to the most probable entries.
3. **Tissue is different from cell lines** (kidney, 0.3.0): there the background is mostly ambient, and a cluster sum cannot tell a few percent of doublets from background. The fit moved to single cells, and silent genes are taken from the lowest ridge of the whole library.
4. **Nuclei carry background that grows with their depth**, with the soup's profile (kidney nuclei, a nuclei barnyard). A third term.
5. **The mean background per cell is 1.4 to 1.6 times the median** (kidney truth). One number over-removes for the typical cell, so each cell gets its own multiplier.
6. **BD Rhapsody and split-pool data have no empty-droplet plateau.** A knee mode, and a test that a candidate plateau is really cell-free.
7. **A cell placed in the wrong cluster must not be held to that cluster's silent genes** (xenograft skin, 0.3.2). The few human immune cells of a mouse xenograft sat in mouse clusters, every human gene was silent there, and 0.3.1 removed 92 to 99% of their counts. A cell with far more counts on its cluster's silent genes than background explains is now cleaned that way only when those counts follow the measured background profile (`exclusion.background_match`) and are at most a fifth of the cell. Otherwise it carries expression of its own there (a rare cell type, or a doublet): it is left alone, cleaned at the ordinary level, and flagged (`glymph_doublet_like`). The species and genotype truths set the two limits: below them the flagged cells carry at least as much background as is removed, above them two to twenty times less.
8. **The calibration clusters must be the same in every run** (0.4.0). Clusters built on the model's latent space differ between two runs on a GPU, and on libraries with few testable genes the background level moved with them (1 to 2 points of removal on average, up to 17). Clusters are now built on principal components of the counts; two runs agree within about 0.1 point when they keep the same set of confident cells on the same kind of device (`docs/known_limits.md` says when they do not).
9. **Depth-proportional background has two possible profiles, and a sum cannot tell them apart** (0.4.0). Summed over a cell's silent genes, ambient RNA that grows with depth and swapped molecules look alike, and the fit left the swapped fraction at zero: 14 to 28% too little background on three cell-line mixtures. Gene by gene they differ (cells hold more nuclear and mitochondrial RNA than the soup does), so the split is searched: the proportion at which the most candidate genes line up on one level wins (`exclusion._swap_shape`). It is used only where the depth-proportional background is at most 5% of depth; on kidney nuclei the same search over-cleaned by the genotype truth, because related cell types express each other's genes weakly and in the proportions of the average cell.
10. **What is right on cell-line mixtures can be wrong in tissue** (0.4.0). Three additions gained 2 to 4 points on mixtures, where every cross-species count is background by construction, and failed on kidney with genotype truth or on tissue markers: a first multi-resolution tree that set sub-clusters aside, a per-gene background level shared across clusters (`multires.shared_level`), and a rule that gives a cluster of dirty cells its neighbour's silent genes (`superpose`). All three are in the code, off by default, with the reason in their docstrings. The tree that is on can only protect: a sub-cluster overrules its cluster for a gene that a quarter of its cells carry. Spliced against unspliced molecules for nuclei (`splice.py`, `--splice`, needs `layers["unspliced"]`) is a real signal on average and too weak per gene and cluster to change the kidney scores; it is opt-in.
11. **A background fit can run away** (0.4.0). The pairs of genes and clusters tested for the level can follow the fit or be settled at the start; under either rule a larger background can make weakly expressed genes count as silent, which pulls the level up further (one BD Rhapsody PBMC library ended at 17% of depth where 3% is right). Both rules are now run, and where they differ by more than half the lower answer is kept (`calib_cross_check`): expression can only add counts to genes taken for silent.
12. **The benchmark's truth for same-species background needed a second version** (0.4.0). The usual extrapolation multiplies a cell's cross-species counts by the species split of the empty partitions. Measured where it is visible (human RNA in mouse cells against mouse RNA in human cells), the background inside cells has a different split on several libraries (`code/benchmark/diag_species_split.py`). `species_mix_metrics.py` reports both; columns ending in `_measured` use the measured split.
13. **In tissue with graded expression, the "silent" genes of most clusters are not silent** (brain nuclei, 0.4.0rc3). In neuron clusters most genes taken for silent are weakly expressed, and their counts grow with depth. One plane fitted through the silent genes of every cluster then turns depth-proportional: the constant amount falls to its lower bound, and the background comes out about 1.35 times what genes that neurons cannot express indicate. Where the pooled fit puts the constant amount below half of the empty-partition level, the constant amount is now set to 0.7 of that level (less where the cleanest clusters hold fewer counts), every cluster gets its own depth-proportional amount, and the background takes the mean over the cleanest clusters that together hold a tenth of the cells (`exclusion._cluster_envelope`, option `calib_envelope`). Expression only adds counts, so the cleanest clusters are the lowest. Four estimators that need no floor failed first: the flattest genes, the lowest donor cluster, mitochondrial transcripts, and a constant fitted inside the clusters. The data of such a library does not place the constant amount, so the floor is an assumption (a partition with a nucleus holds the same volume of suspension as an empty one). It is wrong for a library whose constant amount is truly low (`docs/known_limits.md`).
14. **A peak of barcodes near zero is not a plateau of empty wells** (0.4.1). On one BD Rhapsody lane the threshold search took a peak near 11 counts for the empty wells, whose real level was near 270, and returned 250,000 barcodes. A candidate plateau is now refused when a second, separate peak lies above it, and the search continues at that peak or at the knee (`background.higher_peak`). On a second lane the empty wells (near 470 counts) lay so close under the nuclei that no gap showed between them, and 155,000 barcodes came back as cells. There the valley between the two decides (`background.peak_below_valley`), and only when the lower peak looks cell-free. A valley too shallow for that gives a warning. The thresholds of the 55 public libraries do not change.
15. **A posterior cannot protect a rare gene** (0.4.1). Genes with 1 to 10 counts in the whole library lost 5 to 12% of their counts where background explains 1 to 3%. A cell-weighted score does not show this, and a score that weighs every gene equally does (ARS and ERS of [Cargnelli, Nielsen and Madsen 2026](https://doi.org/10.3389/fbinf.2026.1844838)). Each gene now has a limit from the measured background: twice what the called cells can hold of it, plus two standard deviations (`gene_limit`, `gene_limit_sd`, `api._gene_limit`). It holds only for genes with under 10 expected background counts (`gene_limit_below`): with more, the gene's own counts say enough, and on a split-pool mixture whose measured background was three times too low the limit held back common genes. Tested and refused in the same round: to spread a gene's removal over the cells by its overdispersion, which moved foreign sex-gene removal by 2 to 9 points on septum nuclei and nothing on mixtures.
16. **A library can give no estimate at all, and the result then looks like a clean library** (0.5.0). The screen for testable pairs of genes and clusters expects the background of the starting amounts. Where the cells hold far more background than an empty partition, few pairs pass, a library of a few thousand cells gets no estimate, and the amounts stay at what the network learned. On 21 synthetic blood libraries with a known truth, 0.4.1 removed 0.43 of the true background (15 libraries had no estimate). The calibration now tries again with larger starting amounts for the pools that gave no estimate (`calib_depth_retry`, on by default). A pool that had an estimate keeps it. The same libraries: 1.07 of the truth, and the per-cell error falls from 0.079 to 0.037.
17. **Where the cells of a cluster have a narrow range of depth, the data cannot split the background into its constant and its depth-proportional part** (0.5.0). On three libraries from CellBender's own simulator the pooled fit put the constant amount at 0.21 to 0.47 of the empty-droplet level (truth 1.0). The cluster-by-cluster reading of point 13 then started, took the depth-proportional amount from clusters that disagreed 5- to 30-fold on it, and 0.4.1 removed 0.71 to 0.84 of the true background. Two changes. The reading is not used where the clusters disagree more than 4-fold on the depth-proportional amount (`calib_envelope_max_spread`; brain and kidney nuclei libraries have 1.6 to 2.7). And the calibration runs a second pass with a weak pull of the constant amount toward the empty-droplet level (`kappa_anchor`, 0.01: it settles a split that the data cannot make, and moves one that the data fix by under 0.1). A pool keeps the first pass where the reading was applied in it, and where the second pass ends further from the empty-droplet level than the first (the pull cannot cause that). The three libraries: 0.97 to 1.01 of the truth.
18. **A synthetic library is only as clean as its source** (0.5.0). Synthetic libraries built from a droplet library of cortex nuclei gave a false result: the source nuclei carry background of their own, the tools remove it, and the score counts that as an error. Three synthetic grounds are in use now: blood cells from a droplet library with little background (21 libraries), cortex nuclei from a plate-based source with no droplet background (Allen Institute human MTG Smart-seq, 24 libraries), and CellBender's own simulator (16 libraries). `code/benchmark/synth/` has the generators and the scenario tables. They also show two regimes: CellBender 0.4.0 removes the part of the background that sits at the empty-droplet level and little of the part that grows with a cell's depth.

Practical notes:
- Glymph needs the background barcodes. It cannot run on a matrix of called cells only.
- The calibration needs at least two kinds of cells in a library.
- Look at the rank plot (`--plot`) and the cell count in the report. Filter the cells on `glymph_cell_probability` and on depth.
- The open points of each version are in `docs/known_limits.md`.

## Use

```bash
export PYTHONPATH=src
python -m glymph.cli run --input raw_feature_bc_matrix.h5 --output sample.h5ad --plot sample.rank.png
python -m glymph.cli batch --manifest libs.tsv --outdir out --devices cuda:0,cuda:1,cuda:2,cuda:3
```

Output `.h5ad`: `X` = denoised integer counts for called cells, `layers["raw"]` = the input counts, `obs` columns prefixed `glymph_` (cell probability, removed counts, background fraction, expected ambient and swapped counts; `glymph_doublet_like` for cells left alone because they carry expression of their own on their cluster's silent genes, with `glymph_background_match` and `glymph_silent_share` for every cell that was examined), `obsm["X_glymph"]` = latent, `uns["glymph"]["report_json"]` = the run report, and a `.report.json` beside it with timings, GPU memory, learned `e` and `s`, the swap calibration and the thresholds chosen.

Inputs: 10x `.h5`, MEX folders (Cell Ranger, STARsolo, BD Rhapsody), BD Rhapsody tables (`*_MolsPerCell_Unfiltered.csv`, `*_Expression_Data_Unfiltered.st`), Parse split-pipe DGE folders, `.h5ad`. Platform structure is passed as `obs` columns of an `.h5ad` input: `--unit-key` (which barcodes share a soup) and `--pool-key` (which were amplified together). `--cell-calls` takes the vendor's called barcodes as weak labels; none are needed. `--expected-cells` sets the cell threshold from the number of cells you expect, for a library where the automatic threshold fails.

Options worth knowing: `--no-calibrate-swap` (skip calibration and the second fit), `--no-cell-multipliers` (one multiplier per pool), `--keep-cell-totals` (output rule that also keeps each cell's background total), `--fpr` (false-positive budget, default 0.003, the value at which same-species removal equals its expected amount on the development mixtures; CellBender's default is 0.01), `--s-max`, `--doublet-match` and `--doublet-share-max` (when a cell with a large excess on silent genes is left alone: profile match below 0.5, or more than 20% of its counts there; `--spare-doublets` leaves every such cell alone), `--calib-embedding latent` (calibration clusters on the latent space, as up to 0.3.2), `--no-swap-contrast`, `--no-calib-cross-check`, `--no-calib-envelope` (the calibration of 0.4.0rc2: the pooled fit alone, without the cluster-by-cluster reading), `--no-calib-depth-retry`, `--kappa-anchor 0` and `--calib-envelope-max-spread 0` (together: the calibration of 0.4.1), `--amount-rule likelihood --amount-max 1.0 --amount-shape 5` (an output amount for each cell from its own silent genes; it lowers the removal on tissue nuclei and costs removal on mixtures, so it is not the default), `--call-test` (a test that a called barcode holds more than background; not the default), `--splice` (use `layers["unspliced"]` of an `.h5ad` input, nuclei).

## Apple silicon

Glymph also runs on the GPU of an Apple silicon Mac, so an NVIDIA card is not required.

```bash
pip install mlx        # optional, Apple silicon only: the two training phases then run in MLX
python -m glymph.cli run --input raw_feature_bc_matrix.h5 --output sample.h5ad                         # --device auto takes the Mac's GPU
python -m glymph.cli run --input raw_feature_bc_matrix.h5 --output sample.h5ad --train-backend torch   # PyTorch only, no MLX
```

`--device auto` takes a CUDA GPU when there is one, otherwise the Apple GPU (`mps`), otherwise the CPU. On a Mac the work is split like this:

- **Training, both phases:** MLX when the `mlx` package is installed (`--train-backend auto`, the default), otherwise PyTorch's Metal backend. Both routes were built and timed on the same libraries, and MLX is the default because it was the faster one on every library. The MLX loop (`mlx_fit.py`) has the objective of the PyTorch loop (on a test batch the two losses agree to 4 parts in a million and every gradient to a cosine above 0.999999), and the same schedule, gradient clipping, Adam and early stopping. The network stays a PyTorch module: its weights are copied into MLX when a phase starts and back when it ends.
- **Posterior passes and the output stage:** PyTorch on the GPU in float32. The count sums that decide the output are kept exact as 64-bit integers.
- **Calibration statistics:** on the CPU, because they need float64 and Metal has none. A Mac's CPU and GPU share their memory, so nothing is transferred.

Seconds for one library, reading and writing included (mean of two passes on a Mac Studio with an M5 Max, 40-core GPU and 128 GB, macOS 27.2, PyTorch 2.14, MLX 0.32; the NVIDIA A30 column is the two passes of the 0.4.0rc2 benchmark):

| library | called cells | NVIDIA A30 | M5 Max, MLX training | M5 Max, PyTorch only | M5 Max, CPU |
|---|---|---|---|---|---|
| bd_hgmm_mix2 (BD Rhapsody) | 24,000 | 92 | 94 | 146 | 792 |
| parse_igvf_BVLA (Parse) | 17,000 | 90 | 93 | 138 | 733 |
| kidney_nuc2 (10x, nuclei) | 26,000 | 77 | 60 | 85 | 428 |
| hgmm_10k_v3 (10x) | 17,000 | 206 | 212 | 310 | not run |
| hgmm_10k_5p_gemx (10x) | 25,000 | 245 | 241 | 350 | not run |
| hgmm_20k_v31_HT (10x) | 37,000 | 224 | 251 | 336 | not run |
| parse_bm_hfd (Parse, 8 sublibraries) | 98,000 | 452 | 497 | 668 | not run |
| all seven | | 1,387 | 1,447 | 2,034 | |

With MLX the M5 Max is 4% slower than the A30 over the seven libraries, 1.4 times faster than PyTorch alone on the same Mac, and 7 to 8 times faster than that Mac's CPU. Its training phases are shorter than the A30's on every library; what remains is the calibration statistics on the CPU (9 to 136 s; on the A30 they took 3 to 43 s on the three libraries where they were timed).

**Are the results the same as on CUDA?** Not bit for bit: the random numbers and the rounding differ. The Apple outputs were therefore scored with the benchmark's scripts beside further CUDA runs of the same libraries (the same seed repeated, and two other seeds; 4 to 9 per library), which show how far two CUDA runs are apart.

- Human and mouse mixtures: the share of cross-species counts removed on Apple was 0.9446 to 0.9451 for the BD library (CUDA 0.9448 to 0.9455 at the same seed, 0.918 and 0.951 at other seeds) and within 0.001 of the CUDA runs at the same seed on the three 10x libraries. The loss of native counts and the per-cell error were equal.
- Kidney nuclei with genotype truth (17 runs on the Mac's GPU, 11 on CUDA): removed over true background was 0.891 to 0.942 on Apple (median 0.93) and 0.906 to 0.961 on CUDA (median 0.92); the per-cell error was 0.132 to 0.142 against 0.138 to 0.141. This library varies from run to run on every device (see the limits above). Four of the 17 Apple runs called about 28,000 nuclei where every other run called 25,900 to 27,300; those four have the lowest per-cell error of all runs. Eleven CUDA runs are too few to say that CUDA never lands there.
- No Apple output had a count above the input, a negative count or a non-integer count.
- On the mixtures and the two Parse libraries an Apple output is as close to a CUDA output, cell by cell, as a second CUDA run with another seed, or closer.

One difference is systematic and comes from CUDA, not from the Mac. On CUDA Glymph lets matrix products run in TF32, which has a 10-bit mantissa; a CPU and the Apple GPU compute them in full float32. The embedding behind the calibration clusters goes through such products. A few cells change cluster, and the silent-gene estimate can move with them: for the third sublibrary of parse_bm_hfd the multiplier is 1.51 on CUDA and 2.15 on the Mac (10.4% of the counts removed over the library, against 11.0 to 12.5% on CUDA at three seeds). Given one trained network, the unchanged 0.4.0rc2 computes the Mac's multipliers on a Linux CPU, and on CUDA once TF32 is switched off. That library has no truth, so which value is the better one is not known. See the limits above.

Limits on Apple silicon:
- Measured on two Macs only. On a Mac Studio with an **M1 Ultra** (macOS 27.0) the GPU was slower than the CPU: bd_hgmm_mix2 took 791 s on the CPU, 1,620 s with MLX training and 2,116 s with PyTorch on the GPU, with the same result. The cause is not known. On a chip older than the M5, time one library with `--device cpu` and with the default before a large batch.
- Memory: the process peaked at 11 to 47 GB of the Mac's unified memory with MLX training and at 7 to 47 GB with PyTorch only (peak footprint, CPU and GPU sides together; 47 GB for the library with 98,000 cells). The A30 runs used 4 to 17 GB of GPU memory and 3 to 19 GB of host memory. Both MLX and PyTorch keep freed GPU memory in their own caches, which is why the MLX runs sit higher on the mid-sized libraries.
- The MLX loop has the multinomial likelihood only, which is the default. Any other likelihood trains with PyTorch.
- `glymph batch` was not tried on a Mac.

## Tests

```bash
python tests/test_smoke.py              # unit tests plus a synthetic library, about a minute on 4 CPU threads
python tests/test_species_mix_e2e.py    # simulated barnyard through the CLI and the metrics script
python tests/test_calibration.py        # prior modes, silent-gene calibration with doublets (with and without the cluster-by-cluster reading), output rules
python tests/test_readers.py            # BD Rhapsody and Parse readers
python tests/test_large_path.py         # block-wise paths for large libraries give the single-pass answer
python tests/test_background_match.py   # the profile test that tells a contaminated cell from one with a second expression program
python tests/test_multires.py           # reproducible clusters, sub-clusters, the level shared across clusters
python tests/test_splice.py             # spliced against unspliced molecules as a second negative control
python tests/test_superpose.py          # a cluster of dirty cells against a true cell type
python -m pytest tests/test_anchor.py tests/test_scope.py   # the two-pass calibration and the pull of the constant amount; the scope of the gene budget
python tests/test_apple.py              # Apple silicon: MLX objective against PyTorch's, the output stage and a synthetic library on the Mac's GPU (skipped elsewhere)
```

The unit tests cover the integrity of every output rule, the gene budget's totals, the readers, the three prior modes, and the calibration on simulated tissue with 5% doublets (fitted background within 2 to 7% of the truth across the depth range). The simulator follows the model's own assumptions, so the synthetic library shows the code is wired correctly, not that it is accurate. Accuracy is what `code/benchmark/` measures.

## Layout

```
src/glymph/          the package (io, background, sparse, model, exclusion, multires, splice, thinning, api, mlx_fit, cli, simulate)
tests/               unit and synthetic tests
code/benchmark/      download, environment builds, Slurm jobs, metrics, diagnostics (see its README)
code/dashboard/      builds the tracker file behind the project dashboard
code/deck/           builds the overview deck and the benchmark figures (make_deck_figures.py also draws the website's)
code/site/           writes the website's pages from the benchmark tables
code/hpc_relay/      reaching HPC3 through an on-campus machine when off the VPN
config/              library table (datasets.tsv), download manifest, tool table, published reference values
dashboard/           the dashboard page and its data file
data/                DATA_LOCATIONS.md (large data lives on HPC3)
runs/                index.tsv, INDEX.md and one folder per run
reports/             the literature review, the deck with its figures (deck_figures/), the website's figures (site_figures/)
research_notes/      source notes behind the review
```

## License

MIT; see `LICENSE`. The icons in `code/deck/icons/` are Phosphor Icons, also MIT.
