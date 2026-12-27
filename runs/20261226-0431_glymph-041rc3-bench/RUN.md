# 20261226-0431_glymph-041rc3-bench
Request: confirmation run of Glymph 0.4.1rc3, frozen before the run.
Routing: HPC3 A30 (54 public libraries, three wild-type lanes), home Studio (three public nuclei samples).
Jobs: 60933505 (Glymph), 60933506 (scores), 60933507 (ARS and ERS), 60933508 (tables), 60933509 (wild-type lanes). Status: DONE.

## 12 human + mouse mixtures never used in development

| | Glymph 0.4.1rc3 | Glymph 0.4.0rc3 | CellBender 0.4.0 |
|---|---|---|---|
| Foreign counts removed, every gene equal (ARS) | 0.733 | 0.742 | 0.658 |
| Own counts kept, every gene equal (ERS) | 0.984 | 0.964 | 0.994 |
| Foreign counts removed, by molecule | 88.5% | 88.5% | 83.4% |
| Own counts kept, by molecule | 98.5% | 98.5% | 99.0% |
| Per-cell error | 0.019 | 0.019 | 0.047 |

Glymph has the higher ARS in 8 of the 12, CellBender in 4 (`hgmm_10k_5p_gemx`, `hgmm_1k_3p_LT`, `hgmm_20k_5pv2_HT`, `xeno_HSC_2`).
rc1 and rc2 were scored on the same 12 before. No setting was chosen from them.

## Kidney with genotype truth (5 libraries)
Per-cell error 0.090 (CellBender 0.097). Removed over true background 1.03 (0.96).

## Strength sweep (12 held-out mixtures, both tools at several settings)
Data and figure: `../20261226-0335_glymph-041rc2-bench/strength_sweep.*` (Glymph 0.4.1rc2, CellBender 0.4.0).
- Per-cell error: Glymph 0.019 at its default. CellBender 0.033 at its lowest (fpr 0), 0.047 at its default, 0.094 at fpr 0.05.
- At equal retention (CellBender read at Glymph's ERS by interpolation), ARS is 0.733 against 0.706. Glymph is ahead in 7 of 12 (Wilcoxon p 0.62). Over all 26: 0.752 against 0.719, 16 of 26 (p 0.14).
- By molecule at equal retention: 74.5% against 71.5%, 9 of 12 (p 0.052). Over all 26: 73.9% against 70.5%, 20 of 26 (p 0.0007).
So most of the ARS lead at default settings comes from the more cautious default of CellBender.

## Wild-type mouse brain nuclei (own data, not public yet)
Scores are with the data, outside this repository.

## Public nuclei kept out of development
GSE303083 `MUX_01-1`: CellBender (run by the authors) is ahead on most scores, see the README under known limits.
GSE243678, against SoupX (run by the authors): foreign Xist removed 53% against 19% and 60% against 36%, Y genes 44% against 14% and 34% against 7%.
These were scored once with rc1 (0.47, 0.64, 0.30, 0.35) and once here.

## Dev records
`dev/seeds.tsv`: five seeds per mixture, columns library, clusterings, seed, clusters, kappa, kappa_depth, removed share, (empty), ARS, ERS, ARS pooled, ERS pooled.
