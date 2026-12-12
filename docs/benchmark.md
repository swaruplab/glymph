# Benchmark

<p class="gl-kicker">54 libraries, three platforms, 5 tools, measured truth</p>

<div class="gl-stats">
<div class="gl-stat"><b>54</b><span>libraries</span></div>
<div class="gl-stat"><b>3</b><span>platforms</span></div>
<div class="gl-stat"><b>5</b><span>tools, same GPU model</span></div>
<div class="gl-stat"><b>12</b><span>mixtures never used in development</span></div>
</div>


Every tool was run on every library, and every score comes from a truth that does not depend on any tool:

- **27 human and mouse mixtures** (cell lines on 10x, BD Rhapsody and Parse, a nuclei mixture, six xenografts). Every count of the other species is background.
- **5 mouse kidney libraries** pooled from three strains, where genotypes give the background of every cell (Janssen et al. 2023).
- **8 Parse libraries** with one tissue per well, and **14 libraries without truth**, scored on count integrity and marker leakage.

Glymph 0.4.0rc2 is at its default false-positive budget (0.3%), CellBender 0.4.0 at its default (1%). Glymph 0.4.0rc2 was run twice
with the same code: the two runs differ by a median of 0.04 points of cross-species removal, and by at most
1.5 points (`xeno_HSC_2`). The outputs of CellBender 0.4.0, scAR, SoupX, DecontX and Glymph 0.3.2 come from earlier runs of this
benchmark on the same libraries and were scored again with the same scripts. Genes that collect reads aligned to the wrong genome,
such as ribosomal RNA on mouse Gm42418, are masked for every tool by a rule that uses raw counts only.

## Speed

<div class="gl-fig" markdown>
![Wall time per library for each tool](assets/figures/dark/speed_per_library.png#only-dark)
![Wall time per library for each tool](assets/figures/light/speed_per_library.png#only-light)
</div>
<p class="gl-cap">Wall time per library on one A30 GPU (SoupX and DecontX on four CPU cores). Lines are medians over 54 libraries.</p>


Glymph's median is 98 s per library and CellBender's 36 min; the median ratio across
libraries is 21. The whole benchmark took Glymph 1.9 GPU-hours and CellBender 34.5.

<div class="gl-fig" markdown>
![Wall time against library size](assets/figures/dark/scaling.png#only-dark)
![Wall time against library size](assets/figures/light/scaling.png#only-light)
</div>
<p class="gl-cap">One 20,000-cell library copied one to eight times, on one A30 with 24 GB. Time and memory only, never accuracy. Measured with Glymph 0.3.2; not repeated for 0.4.0rc2.</p>


At 160,000 cells Glymph 0.3.2 takes 16 min with 46 GB of memory; CellBender 0.4.0 takes
4 h 29 min with 128 GB.

## Per-cell accuracy

<div class="gl-fig" markdown>
![Per-cell error, Glymph against CellBender](assets/figures/dark/percell_error.png#only-dark)
![Per-cell error, Glymph against CellBender](assets/figures/light/percell_error.png#only-light)
</div>
<p class="gl-cap">One point per library with truth. Lower is better; points under the dashed line are libraries where Glymph is more accurate.</p>


Glymph has the lower per-cell error on 30 of 32 libraries with truth and the higher rank agreement on 28.
For the mixtures, a cell's true same-species background is its cross-species counts scaled by the species split of the background. Here that split is measured inside cells (human RNA in mouse cells against mouse RNA in human cells). The older extrapolation from the empty partitions is off by up to 2.5 times on some libraries; the tables in the repository hold both versions.

## Removal and counts kept

### Libraries never used in development

12 mixtures were never used to choose anything in Glymph. They are the test.

| Group | Tool | Libraries | Cross-species removed | Own counts kept | Per-cell error | Rank agreement | Adds counts |
|---|---|---|---|---|---|---|---|
| 10x cell-line mixtures | Glymph 0.4.0rc2 | 7 | 94.1% | 98.88% | 0.007 | 0.85 | no |
| 10x cell-line mixtures | Glymph 0.4.0rc2, second run | 7 | 94.2% | 98.88% | 0.007 | 0.85 | no |
| 10x cell-line mixtures | Glymph 0.3.2 | 7 | 93.8% | 98.86% | 0.008 | 0.79 | no |
| 10x cell-line mixtures | CellBender 0.4.0 | 7 | 92.6% | 98.72% | 0.043 | 0.67 | no |
| 10x cell-line mixtures | scAR | 7 | 96.4% | 98.69% | 0.018 | 0.39 | yes |
| 10x cell-line mixtures | SoupX | 7 | 57.5% | 99.16% | 0.023 | 0.22 | no |
| 10x cell-line mixtures | DecontX | 7 | 48.7% | 99.87% | 0.022 | 0.72 | no |
| BD Rhapsody mixtures | Glymph 0.4.0rc2 | 1 | 94.5% | 99.27% | 0.010 | 0.81 | no |
| BD Rhapsody mixtures | Glymph 0.4.0rc2, second run | 1 | 94.5% | 99.27% | 0.010 | 0.80 | no |
| BD Rhapsody mixtures | Glymph 0.3.2 | 1 | 91.6% | 99.21% | 0.010 | 0.82 | no |
| BD Rhapsody mixtures | CellBender 0.4.0 | 1 | 92.6% | 99.56% | 0.041 | 0.60 | no |
| BD Rhapsody mixtures | scAR | 1 | 98.9% | 97.09% | 0.029 | 0.25 | yes |
| BD Rhapsody mixtures | SoupX | 1 | 63.2% | 99.45% | 0.015 | 0.39 | no |
| BD Rhapsody mixtures | DecontX | 1 | 69.3% | 99.96% | 0.015 | 0.76 | no |
| Xenograft skin | Glymph 0.4.0rc2 | 4 | 77.4% | 97.64% | 0.043 | 0.39 | no |
| Xenograft skin | Glymph 0.4.0rc2, second run | 4 | 77.0% | 97.65% | 0.043 | 0.39 | no |
| Xenograft skin | Glymph 0.3.2 | 4 | 70.0% | 98.05% | 0.044 | 0.37 | no |
| Xenograft skin | CellBender 0.4.0 | 4 | 65.1% | 99.28% | 0.054 | 0.32 | no |
| Xenograft skin | scAR | 4 | 82.4% | 73.95% | 0.193 | -0.01 | yes |
| Xenograft skin | SoupX | 4 | 29.8% | 99.04% | 0.052 | -0.07 | no |
| Xenograft skin | DecontX | 4 | 35.9% | 97.03% | 0.069 | 0.28 | no |


### All mixtures

| Group | Tool | Libraries | Cross-species removed | Own counts kept | Per-cell error | Rank agreement | Adds counts |
|---|---|---|---|---|---|---|---|
| 10x cell-line mixtures | Glymph 0.4.0rc2 | 9 | 93.7% | 98.66% | 0.008 | 0.83 | no |
| 10x cell-line mixtures | Glymph 0.4.0rc2, second run | 9 | 93.7% | 98.66% | 0.008 | 0.83 | no |
| 10x cell-line mixtures | Glymph 0.3.2 | 9 | 92.9% | 98.75% | 0.009 | 0.77 | no |
| 10x cell-line mixtures | CellBender 0.4.0 | 9 | 91.5% | 98.66% | 0.045 | 0.64 | no |
| 10x cell-line mixtures | scAR | 9 | 95.9% | 98.46% | 0.018 | 0.41 | yes |
| 10x cell-line mixtures | SoupX | 9 | 57.4% | 99.04% | 0.026 | 0.23 | no |
| 10x cell-line mixtures | DecontX | 9 | 51.9% | 99.88% | 0.025 | 0.71 | no |
| 10x cell-line mixtures used for tuning | Glymph 0.4.0rc2 | 7 | 96.5% | 98.55% | 0.007 | 0.87 | no |
| 10x cell-line mixtures used for tuning | Glymph 0.4.0rc2, second run | 7 | 96.5% | 98.55% | 0.007 | 0.87 | no |
| 10x cell-line mixtures used for tuning | Glymph 0.3.2 | 7 | 96.0% | 98.52% | 0.008 | 0.79 | no |
| 10x cell-line mixtures used for tuning | CellBender 0.4.0 | 7 | 95.9% | 99.02% | 0.038 | 0.67 | no |
| 10x cell-line mixtures used for tuning | scAR | 7 | 98.4% | 97.03% | 0.026 | 0.39 | yes |
| 10x cell-line mixtures used for tuning | SoupX | 7 | 72.3% | 98.68% | 0.018 | 0.15 | no |
| 10x cell-line mixtures used for tuning | DecontX | 7 | 60.1% | 99.76% | 0.032 | 0.70 | no |
| BD Rhapsody mixtures | Glymph 0.4.0rc2 | 2 | 93.0% | 99.29% | 0.011 | 0.80 | no |
| BD Rhapsody mixtures | Glymph 0.4.0rc2, second run | 2 | 92.9% | 99.29% | 0.011 | 0.80 | no |
| BD Rhapsody mixtures | Glymph 0.3.2 | 2 | 91.5% | 99.23% | 0.011 | 0.80 | no |
| BD Rhapsody mixtures | CellBender 0.4.0 | 2 | 92.6% | 99.43% | 0.047 | 0.52 | no |
| BD Rhapsody mixtures | scAR | 2 | 98.2% | 96.14% | 0.039 | 0.18 | yes |
| BD Rhapsody mixtures | SoupX | 2 | 63.3% | 99.41% | 0.016 | 0.33 | no |
| BD Rhapsody mixtures | DecontX | 2 | 67.6% | 99.95% | 0.014 | 0.69 | no |
| Parse Evercode mixtures | Glymph 0.4.0rc2 | 2 | 80.2% | 97.97% | 0.021 | 0.36 | no |
| Parse Evercode mixtures | Glymph 0.4.0rc2, second run | 2 | 80.1% | 97.98% | 0.021 | 0.36 | no |
| Parse Evercode mixtures | Glymph 0.3.2 | 2 | 77.7% | 98.27% | 0.020 | 0.44 | no |
| Parse Evercode mixtures | CellBender 0.4.0 | 2 | 62.3% | 99.75% | 0.035 | 0.50 | no |
| Parse Evercode mixtures | scAR | 2 | 98.1% | 93.28% | 0.049 | 0.04 | yes |
| Parse Evercode mixtures | SoupX | 2 | 27.3% | 99.32% | 0.029 | 0.07 | no |
| Parse Evercode mixtures | DecontX | 2 | 45.3% | 98.70% | 0.036 | 0.78 | no |
| Xenograft skin | Glymph 0.4.0rc2 | 6 | 81.4% | 97.97% | 0.036 | 0.43 | no |
| Xenograft skin | Glymph 0.4.0rc2, second run | 6 | 81.1% | 97.98% | 0.036 | 0.43 | no |
| Xenograft skin | Glymph 0.3.2 | 6 | 73.8% | 98.17% | 0.038 | 0.39 | no |
| Xenograft skin | CellBender 0.4.0 | 6 | 69.4% | 99.34% | 0.046 | 0.26 | no |
| Xenograft skin | scAR | 6 | 84.8% | 77.53% | 0.177 | 0.04 | yes |
| Xenograft skin | SoupX | 6 | 30.3% | 99.06% | 0.045 | -0.04 | no |
| Xenograft skin | DecontX | 6 | 31.1% | 97.71% | 0.060 | 0.30 | no |
| Nuclei mixture | Glymph 0.4.0rc2 | 1 | 79.8% | 95.35% | 0.057 | 0.80 | no |
| Nuclei mixture | Glymph 0.4.0rc2, second run | 1 | 79.6% | 95.33% | 0.057 | 0.81 | no |
| Nuclei mixture | Glymph 0.3.2 | 1 | 79.6% | 94.94% | 0.053 | 0.81 | no |
| Nuclei mixture | CellBender 0.4.0 | 1 | 32.3% | 99.80% | 0.105 | 0.25 | no |
| Nuclei mixture | scAR | 1 | 79.9% | 63.85% | 0.211 | 0.05 | yes |
| Nuclei mixture | SoupX | 1 | 57.6% | 94.85% | 0.065 | 0.14 | no |
| Nuclei mixture | DecontX | 1 | 13.0% | 99.92% | 0.110 | 0.64 | no |


## Tissue with genotype truth

Five mouse kidney libraries. Glymph was developed on these, so this is a check and not a test. The two tools are level here.

| Tool | Per-cell error | Rank agreement | Removed / true background | Tubule markers removed from other cell types | Tubule markers kept in tubule cells |
|---|---|---|---|---|---|
| Glymph 0.4.0rc2 | 0.090 | 0.38 | 1.05 | 88% | 88% |
| Glymph 0.4.0rc2, second run | 0.090 | 0.38 | 1.05 | 88% | 88% |
| Glymph 0.3.2 | 0.089 | 0.38 | 0.99 | 86% | 88% |
| CellBender 0.4.0 | 0.097 | 0.37 | 0.96 | 83% | 87% |
| scAR | 0.158 | 0.11 | 3.34 | 82% | 82% |
| SoupX | 0.143 | -0.09 | 0.40 | 22% | 97% |
| DecontX | 0.205 | 0.10 | 2.80 | 70% | 73% |

## Cells that lose more than their background

<div class="gl-fig" markdown>
![Cells stripped far beyond their background, per tool](assets/figures/dark/stripped_cells.png#only-dark)
![Cells stripped far beyond their background, per tool](assets/figures/light/stripped_cells.png#only-light)
</div>
<p class="gl-cap">Cells that lost more than 10% of their counts when that is more than three times their true background plus three points, over 27 mixtures and 164,497 cells with a species truth.</p>


Glymph 0.4.0rc2 strips 144 cells this way, CellBender 0.4.0 4,206, scAR 9,704. Of Glymph's 144,
140 are on one xenograft library (`xeno_noHSC_2`). Glymph 0.3.2 stripped 9 in all, so this is a fault that 0.4.0rc2 added on that library.

## Where Glymph does not win yet

- **No estimate on one clean library.** On `xeno_HSC_2` the silent-gene measurement finds no signal and Glymph falls back to its learned values: 64% of cross-species counts removed against 78% for CellBender.
- **Cells stripped on one xenograft.** On `xeno_noHSC_2`, 140 of 3,312 cells lose far more than their true background.
- **Parse sublibraries.** The sublibraries of a Parse bone marrow experiment disagree about sixfold on the background level.
- **Dirty cells on BD Rhapsody.** About 150 cells of a cell-line mixture that carry 5 to 16% of the other species keep it.
- **Kidney tissue.** With genotype truth the two tools are level (per-cell error 0.090 against 0.097).
  Glymph is not ahead there by the margin seen on mixtures.
- **Own counts kept.** CellBender keeps slightly more of the cells' own counts (99.0% against 98.5%
  on the 12 libraries never seen). Part of that is same-species background it leaves in. On Parse tissue Glymph keeps
  98.0% of cluster-specific marker counts in their own cluster, CellBender 99.5%.
- **Brain nuclei, outside this benchmark.** On 12 lanes of mouse brain nuclei (in-house data, not public yet) every lane pools male and female mice, so Xist counts in nuclei of male mice and Y-gene counts in nuclei of female mice are foreign. Glymph 0.4.0rc2 removes 87% and 80% of those foreign counts (medians over the lanes). But in total it removes about 1.4 times the background that those genes indicate, and 5 to 9 points too much of the nuclei's own sex-specific counts. The cause is not known yet.

The full tables, one row per library and tool, are in the repository under `runs/20261118-2355_glymph-040rc2-bench/`.
