# Version history

The current version is described in the README.

**Version 0.5.0rc3 (2026-12-28).** The automatic cell thresholds handle nuclei in wells with no option from the user: a tall tail of low-count barcodes is not taken for the empty wells. The thresholds of all 200 benchmark libraries are equal to 0.5.0rc2. Two new tests in `tests/test_thresholds.py`.

**Version 0.5.0rc2 (2026-12-27).** More careful calibration (a second pass, and an estimate for very clean libraries), a synthetic benchmark of 61 libraries with a known truth, and a confirmation run on 53 public libraries with frozen code: `runs/20261227-0020_glymph-050rc2-bench/RUN.md`.

**Version 0.4.1rc3 (2026-12-26).** Robust cell thresholds, and a removal limit that protects rare genes (`gene_limit`, on by default). Scores of [Cargnelli, Nielsen and Madsen 2026](https://doi.org/10.3389/fbinf.2026.1844838) added to the benchmark.

**Version 0.4.0rc3 (2026-12-14).** The calibration reads the background cluster by cluster in tissue nuclei (`calib_envelope`, on by default). Glymph runs on Apple silicon (MLX training, PyTorch on the Mac's GPU).

**Version 0.4.0rc2 (2026-11-19).** Reproducible calibration clusters, depth-proportional background for nuclei, per-cell multipliers. First confirmation run on 54 libraries beside CellBender 0.4.0.

**Versions 0.2.0 to 0.3.2 (2026-11).** Silent genes as negative controls, the fit on single cells for tissue, three platforms, integer output by thinning.
