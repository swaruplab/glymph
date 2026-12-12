# Limits and FAQ

Glymph 0.4.0rc2 is a release candidate. These are its known limits and open faults.

## Known limits

- **Brain nuclei: too much is removed.** On 12 lanes of mouse brain nuclei (in-house data, not public yet) every lane pools male and female mice, so Xist counts in nuclei of male mice and Y-gene counts in nuclei of female mice are foreign. Glymph 0.4.0rc2 removes 87% and 80% of those foreign counts (medians over the lanes). But in total it removes about 1.4 times the background that those genes indicate, and 5 to 9 points too much of the nuclei's own sex-specific counts. The cause is not known yet.
- **The automatic cell threshold can fail.** On one of those 12 lanes the automatic threshold took a peak of barcodes near 11 counts for the plateau of empty wells and returned most barcodes as cells. `--expected-cells` gave the correct threshold there. Look at the rank plot (`--plot`) and at the cell count in the report.
- **GPU memory on large lanes.** The output step peaked at 22 to 23 GB of GPU memory on a lane with about 90,000 called nuclei, and one run failed on a 24 GB card. It finished on a card with more memory.
- **A very clean library can give no estimate.** With little background, few genes can be tested as silent. On one clean xenograft library (`xeno_HSC_2`) the measurement finds no signal; Glymph then falls back to its learned values and removes less (64% of cross-species counts against 78% for CellBender). The report says which happened (`swap_calibration`).
- **Cells stripped on one library.** On one xenograft library 140 of 3,312 cells lose far more than their true
  background (144 of 164,497 over all 27 mixtures).
- **Parse sublibraries.** The sublibraries of a Parse bone marrow experiment disagree about sixfold on the background level.
- **Dirty cells on BD Rhapsody.** About 150 cells of a cell-line mixture that carry 5 to 16% of the other species keep it.
- **Tissue.** On mouse kidney with genotype truth Glymph is level with CellBender 0.4.0, not ahead of it.
- **A single homogeneous population** has no silent genes. Glymph then keeps the empty-partition level and its learned swapped fraction.
- **It needs the empty partitions.** A matrix of called cells only cannot be run.
- **Rare cell types and doublets.** A cell that sits in a cluster of another kind has many counts on that cluster's silent genes.
  Glymph leaves such a cell alone when those counts do not follow the background profile or are more than a fifth of the cell, and
  flags it (`glymph_doublet_like`); it is still cleaned at the ordinary level. A flagged cell is a rare cell type or a doublet:
  look at it before discarding it. A subtler subtype, with less than a fifth of its counts on such genes, can still lose them.

## Do two runs give the same result?

Nearly. The clusters used for the measurement are built on principal components of the counts, so they are the same in every run.
Across the benchmark two runs differ by a median of 0.04 points of cross-species removal, and by at most 1.5.

## Does it need cell type labels or marker lists?

No. Clusters come from principal components of the counts.

## Does it change counts upward?

Never. The output is the input minus whole counts.

## Which budget should I use?

The default (0.3%). A larger `--fpr` removes more and keeps fewer of the cells' own counts.

## How was it tested?

On 54 libraries from three platforms against CellBender, scAR, SoupX and DecontX, with species, genotype and tissue truth.
12 libraries were never used in development. See the [benchmark](benchmark.md).

## What is the licence?

MIT. See `LICENSE` in the repository.

## Why "Glymph"?

After the glymphatic system, which clears waste from the brain.
