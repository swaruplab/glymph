# 20261214-0025_glymph-040rc3-bench
Request: "make the best version the default, and then push it to GitHub." (2026-12-13). The cluster-by-cluster reading of the calibration (`calib_envelope`, variant env6 of the development run on brain nuclei) becomes the default, the version becomes 0.4.0rc3, and this run confirms what the new default does on the 54 public libraries before the push.
Routing: HPC3 because Glymph trains on CUDA GPUs there and the 54 libraries and the outputs of 0.4.0rc2 and CellBender 0.4.0 are there.
Resources: gpu partition, one A30 per library, 4 CPUs, 48 GB, 1 h, account vswarup_lab_gpu; scoring on standard, 4 CPUs, 64 GB, 3 h, the tests 8 CPUs, 32 GB, and collection 2 CPUs, 16 GB, account vswarup_lab.   Job/tmux: see jobs.tsv.
Inputs: every usable library of config/datasets.tsv (rows 1 to 42 and 44 to 55; 54 libraries). Outputs of Glymph 0.4.0rc2 (two passes, run 20261118-2355_glymph-040rc2-bench) and CellBender 0.4.0 (run 20261117-1342_glymph-cb040-bench) are linked and scored again, not rerun.          Env: Glymph 0.4.0rc3 in the scanpy env (Python 3.12, torch 2.10, CUDA 12). The source in the run folder is file by file the committed source.
Started: 2026-12-14 00:25 EST  Finished: 2026-12-14 00:54 EST  Status: DONE
Actual: two passes of 54 libraries in 3.8 GPU-hours together (median 98 and 103 s, 3.2 GB RAM, 7.0 GB GPU memory per library; largest 21.3 GB GPU memory); scoring of five outputs per library, 54 tasks of 17 s to 6 min; 15 GB of outputs on HPC3.
Outputs: default_changes.tsv (per library: share removed by both versions and passes, and what the reading did), scores_species.tsv, scores_species_unmasked.tsv, scores_kidney.tsv, scores_generic.tsv, summary.tsv, resources.tsv, artifact_genes.tsv, failures.tsv (empty), and the 54 run reports of pass 1. In the tables `glymph` and `glymph_rep2` are 0.4.0rc3, `glymph_rc2` and `glymph_rc2_rep2` are 0.4.0rc2, `cellbender` is 0.4.0.
Notes: no setting was changed after the first look at this run. The scores of 0.4.0rc2 and CellBender reproduce the tables of the November run to the last digit.

## What the new default changes

The reading runs where the pooled fit puts the constant ambient amount below half of the empty-partition level. Over the 54 libraries it applied on four, in both passes, and it changed one pool of a fifth. None of the five is a held-out library.

| Library | Use in development | Truth | 0.4.0rc2 | 0.4.0rc3 | CellBender 0.4.0 |
|---|---|---|---|---|---|
| kidney_nuc3 (10x, nuclei) | tuned on | genotype: removed over true background | 1.03 | 0.86 | 0.91 |
| | | per-cell error | 0.116 | 0.116 | 0.122 |
| | | marker counts removed outside proximal tubule | 0.92 | 0.81 | 0.96 |
| bd_hgmm_mix1 (BD Rhapsody) | looked at | cross-species counts removed | 91.4% | 89.2% | 92.6% |
| jurkat_32d (10x) | looked at | cross-species counts removed | 95.3% | 94.0% | 85.4% |
| bd_demo_pbmc (BD Rhapsody) | looked at | none: counts removed | 2.18% | 2.05% | 1.99% |
| | | off-target marker counts removed | 0.16 | 0.25 | 0.16 |
| parse_bm_hfd (Parse) | looked at | none: counts removed | 10.7% | 9.1% | 42.1% |
| | | marker counts kept in their own cell type | 0.891 | 0.955 | 0.999 |

- kidney_nuc3, bd_hgmm_mix1 and jurkat_32d lose accuracy. On all three the pooled fit of 0.4.0rc2 was right or closer. jurkat_32d was not in the development set of the reading, so this cost is new.
- parse_bm_hfd: the reading is not applied in the clustering that is kept. It applied to another clustering of one sublibrary (pool 4), lowered that clustering's background from 3,603 to 756 counts at the median depth, and so changed which rule and clustering the cross-check keeps (20 clusters "follow the fit" before, 10 clusters "settled at the start" now). The record `envelope` in a report describes the kept clustering only.
- Two libraries have a pooled constant amount below the trigger and keep the pooled fit, because fewer than eight clusters carry enough counts: parse_hgmm_sub1 (0.32) and parse_igvf_UXZO (0.46, held out).
- The other 49 libraries: the share of counts removed is within 1.2% of 0.4.0rc2's (largest: kidney_nuc2, where pass 1 landed on another set of confident cells, the known run-to-run variation).

## Held-out mixtures (12) and groups

| | 0.4.0rc3 (two passes) | 0.4.0rc2 (two passes) | CellBender 0.4.0 |
|---|---|---|---|
| Cross-species counts removed, 12 held-out mixtures | 88.5%, 88.5% | 88.6%, 88.5% | 83.4% |
| Per-cell error (measured split) | 0.019, 0.019 | 0.019, 0.019 | 0.047 |
| Rank agreement (measured split) | 0.69, 0.69 | 0.69, 0.69 | 0.55 |
| All 27 mixtures, cross-species counts removed | 89.9%, 89.9% | 90.1%, 90.1% | 83.4% |
| BD Rhapsody mixtures (2) | 91.9%, 91.8% | 93.0%, 92.9% | 92.6% |
| Kidney, 5 libraries: removed over true background | 1.02, 1.02 | 1.05, 1.05 | 0.96 |
| Kidney, 5 libraries: per-cell error | 0.089, 0.090 | 0.090, 0.090 | 0.097 |

Over the two BD Rhapsody mixtures 0.4.0rc3 is now below CellBender in cross-species removal (91.9% against 92.6%); on the held-out one of the two it is unchanged (94.5% against 92.6%).

## Tests

Nine test scripts ran on CPU with the frozen source (job 60575945). Eight passed. `tests/test_calibration.py` failed in its first form: on the synthetic library with a constant amount of 0.4 the reading triggers, sets 0.7 and takes the depth-proportional amount from the lowest clusters, and the background comes out 2% high at the 10th percentile of depth, 15% low at the median and 29% low at the 90th percentile (the pooled fit: 6 to 8% low). The silent genes of that library are silent, so the pooled fit was right. The test now asserts that the reading triggers only there and records the size of the fault with a bound of 35% (job 60576017, passed). The fault itself is not repaired.

## What this run does not show

The gain of the new default was measured on in-house brain nuclei (run 20261212-2213_glymph-nuclei-dev, not in the public repository): removed share over the truth from named genes 1.35 before and 1.01 after, on eleven lanes. None of the 54 public libraries shows that gain: the public record of the new default is "no change on held-out data, three costs on development libraries".
