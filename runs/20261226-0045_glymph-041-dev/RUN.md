# 20261226-0045_glymph-041-dev
Request: improve Glymph until it can be submitted, and make an updated version.
Routing: home Studio for code and tests, HPC3 A30 for fits.
Inputs: 14 to 15 development mixtures, 55 public libraries for thresholds, wild-type mouse brain nuclei lanes (own data, unpublished).
Started: 2026-12-26 00:45  Status: DONE for 0.4.1rc3

What changed, in order:
1. Thresholds. A plateau far below the empty wells is refused (`higher_peak`). Two lanes had failed. The second one was found with the frozen rc1 on a lane that was kept out of development. That lane is development data from then on. `peak_below_valley` handles it.
2. Output limit for rare genes (`gene_limit` 2, `gene_limit_sd` 2), chosen on 15 development mixtures.
3. The limit holds only for genes with under 10 expected background counts (`gene_limit_below`), after rc2 showed a loss on `parse_hgmm_sub2`. A value of 3 scored slightly higher, but one library alone decides between 3 and 10, so 10 was kept.

Tested and refused:
- `native_spread`, spreading the removal of a gene over cells by its overdispersion (patch in the rc1 run folder, `dev/`).
- 9 clusterings in place of 3 for the calibration: same mean scores over 5 seeds.

Mistake to know about: the settings of change 2 were compared without `--unit-key` on the two Parse mixtures. Without those two libraries the chosen setting is within 0.001 of the best, so it was kept.
