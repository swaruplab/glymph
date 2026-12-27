# 20261226-0335_glymph-041rc2-bench
Glymph 0.4.1rc2 on 54 public libraries, two passes, with the project launcher (`12_glymph_variant_array.sbatch`), HPC3 A30. Jobs 60932689 to 60932693. Status: DONE.
Result: equal to 0.4.0rc3 on all libraries except `parse_hgmm_sub2`, where cross-species removal fell from 89.0% to 75.3% in both passes. This led to rc3.
The strength sweep of both tools ran in this folder on HPC3 (jobs 60933173, 60933174, 60933915). See `strength_sweep.tsv`.
