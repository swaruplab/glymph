# FAQ

## Was it tested on tissue?

Yes. The benchmark has cell lines, tissue cells and tissue nuclei:

- **Mouse kidney, cells and nuclei**, pooled from three strains, where genotypes give the true background of every cell. Glymph removes 1.02 times the true background, with a per-cell error of 0.089 (CellBender 0.4.0: 0.96 and 0.097).
- **Xenograft skin** (mouse skin with human immune cells): 84.2% of the foreign counts removed, against 69.4% for CellBender.
- **A nuclei mixture**: 79.5% of the foreign counts removed, against 32.3%.
- **Mouse brain nuclei** (septum, hypothalamus, cortex and hippocampus), where the sex genes of pooled male and female mice are the control.
- **BD Rhapsody tissue libraries** (ileum, liver, lung, prostate, spleen) and **Parse Evercode tissues** (bone marrow and a plate with one tissue per well).

See the [benchmark](benchmark.md).

## What does Glymph need?

The **raw** matrix with every barcode, not the filtered one: the empty partitions hold the background profile. A library with two or more kinds of cells gives the silent genes that the measurement uses.

## Does it need cell type labels, marker lists or a cell number?

No. Clusters come from principal components of the counts, and the cell threshold comes from the data. No vendor cell call is needed.

## Does it run on a Mac?

Yes. On Apple silicon the training runs in MLX and the rest in PyTorch on the Mac's GPU. An M5 Max takes about the same time as an NVIDIA A30 and gives the same result.

## Do two runs give the same result?

Nearly. The clusters used for the measurement are built on principal components of the counts, so they are the same in every run.
Across the benchmark two runs differ by a median of 0.04 points of cross-species removal.

## Does it change counts upward?

Never. The output is the input minus whole counts.

## Which budget should I use?

The default (0.3%). A larger `--fpr` removes more and keeps fewer of the cells' own counts.

## How was it tested?

On 53 public libraries from three platforms beside CellBender 0.4.0, with species, genotype and tissue truth, and on 61 synthetic
libraries with a known truth beside CellBender, SoupX, DecontX and scAR. 12 mixtures were never used in development.
See the [benchmark](benchmark.md).

## What should I look at after a run?

The rank plot (`--plot`) and the cell count in the report. Filter the cells on `glymph_cell_probability` and on depth, as with any cell call.

## What is the licence?

MIT. See `LICENSE` in the repository.

## Why "Glymph"?

After the glymphatic system, which clears waste from the brain.
