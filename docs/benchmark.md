# Benchmark

<p class="gl-kicker">Cell lines, tissue cells and tissue nuclei · three platforms · measured truth</p>

<div class="gl-stats">
<div class="gl-stat"><b>53</b><span>public libraries</span></div>
<div class="gl-stat"><b>61</b><span>synthetic libraries with a known truth</span></div>
<div class="gl-stat"><b>3</b><span>platforms</span></div>
<div class="gl-stat"><b>12</b><span>mixtures never used in development</span></div>
</div>


Every score comes from a truth that does not depend on any tool:

- **27 human and mouse mixtures** (cell lines on 10x, BD Rhapsody and Parse, a nuclei mixture, six xenografts of mouse skin). Every count of the other species is background.
- **5 mouse kidney libraries, cells and nuclei,** pooled from three strains, where genotypes give the background of every cell (Janssen et al. 2023).
- **Tissue libraries** on BD Rhapsody (ileum, liver, lung, prostate, spleen, blood) and Parse Evercode (bone marrow, and a plate with one tissue per well), scored on count integrity and marker genes.
- **61 synthetic libraries** from three sources (blood, plate-based cortex nuclei, and CellBender's own simulator), where the true background of every count is known.

Glymph 0.5.0rc2 is at its default false-positive budget (0.3%), CellBender 0.4.0 at its default (1%). The code was frozen before the
run, and the run was scored once. ARS and ERS are the scores of
[Cargnelli, Nielsen and Madsen 2026](https://doi.org/10.3389/fbinf.2026.1844838), which weigh every gene equally.
Version 0.5.0rc3 changes only the cell thresholds of nuclei in wells; every threshold of these libraries is unchanged.

## Per-cell accuracy

<div class="gl-fig" markdown>
![Per-cell error, Glymph against CellBender](assets/figures/dark/percell_error.png#only-dark)
![Per-cell error, Glymph against CellBender](assets/figures/light/percell_error.png#only-light)
</div>
<p class="gl-cap">One point per library with truth. Lower is better; points under the dashed line are libraries where Glymph is more accurate.</p>


Glymph has the lower per-cell error on 31 of 32 libraries with truth, and on 12 of 12 mixtures never used in development
(0.019 against 0.047).

## Mixtures never used in development

| | Glymph 0.5.0rc2 | CellBender 0.4.0 |
|---|---|---|
| Per-cell error (lower in 12 of 12) | 0.019 | 0.047 |
| Foreign counts removed, every gene equal (ARS) | 76.6% | 65.8% |
| Foreign counts removed, by molecule | 90.1% | 83.4% |
| Own counts kept, every gene equal (ERS) | 98.4% | 99.4% |
| Own counts kept, by molecule | 98.5% | 99.0% |
| ARS with CellBender tuned to keep as much as Glymph | 0.766 | 0.715 |

## By platform and sample type

Foreign counts removed, all mixtures of each kind.

| | Libraries | Glymph 0.5.0rc2 | CellBender 0.4.0 |
|---|---|---|---|
| 10x cell-line mixtures | 16 | 95.0% | 93.4% |
| BD Rhapsody mixtures | 2 | 93.1% | 92.6% |
| Parse Evercode mixtures | 2 | 78.6% | 62.3% |
| Xenograft skin (tissue) | 6 | 84.2% | 69.4% |
| Nuclei mixture | 1 | 79.5% | 32.3% |

## Tissue with genotype truth

Five mouse kidney libraries, cells and nuclei, pooled from three strains. Genotypes give the true background of every cell.

| | Glymph 0.5.0rc2 | CellBender 0.4.0 |
|---|---|---|
| Per-cell error | 0.089 | 0.097 |
| Rank agreement with the true background | 0.39 | 0.37 |
| Removed over true background | 1.02 | 0.96 |
| Tubule markers removed from other cell types | 86% | 83% |
| Tubule markers kept in tubule cells | 88% | 87% |

Glymph also recovers the structure of the background with no labels: whole cells carry a flat amount whatever their depth, and
nuclei carry a constant plus an amount that grows with depth.

## Synthetic libraries with a known truth

Per-cell error, with the share of the true background that was removed in brackets.

| | Glymph 0.5.0rc2 | CellBender 0.4.0 |
|---|---|---|
| Blood (21 libraries) | 0.037 (1.07) | 0.086 (0.31) |
| Cortex nuclei, plate-based source | 0.026 (1.00) | 0.093 (0.34) |
| CellBender's own simulator (16 libraries) | 0.008 (1.01) | 0.035 (0.79) |

Glymph has the lower error in 60 of 61 synthetic libraries. CellBender has its best settings there: the number of cells and
droplets is given where its automatic settings need it.

## Speed

<div class="gl-fig" markdown>
![Wall time per library for each tool](assets/figures/dark/speed_per_library.png#only-dark)
![Wall time per library for each tool](assets/figures/light/speed_per_library.png#only-light)
</div>
<p class="gl-cap">Wall time per library on one A30 GPU. Lines are medians over the libraries.</p>


Glymph's median is 109 s per library and CellBender's 36 min. The whole benchmark took Glymph 2.0 GPU-hours and
CellBender 34.5. Glymph's median host memory is 3.2 GB, CellBender's 11.7 GB.

<div class="gl-fig" markdown>
![Wall time against library size](assets/figures/dark/scaling.png#only-dark)
![Wall time against library size](assets/figures/light/scaling.png#only-light)
</div>
<p class="gl-cap">One 20,000-cell library copied one to eight times, on one A30 with 24 GB.</p>


At 160,000 cells Glymph takes 14 min; CellBender 0.4.0 takes 4 h 29 min.

## Apple silicon

On a Mac Studio with an M5 Max, seven benchmark libraries take 1,447 s in total, against 1,387 s on an NVIDIA A30. The scores on
the mixtures and on kidney nuclei are equal to those of the CUDA runs.

The full tables, one row per library and tool, are in the repository under `runs/20261227-0020_glymph-050rc2-bench/`.

<p class="gl-take"><b>TAKE-HOME</b>More accurate per cell, in cell lines and in tissue, at a twentieth of the time.</p>
