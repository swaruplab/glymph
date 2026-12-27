# 20261226-0150_glymph-041rc1-bench
**Superseded by 20261226-0431_glymph-041rc3-bench. Do not quote the Parse rows of this folder.**
Glymph 0.4.1rc1 on 54 public libraries, HPC3 A30. Status: DONE, with a fault.
Fault: the 11 Parse libraries ran without `--unit-key` and `--pool-key`, so the wells were not used. All Parse rows are wrong. The other libraries and the 12 held-out mixtures are not affected.
On the wild-type lanes this version returned 155,147 barcodes as cells in one lane. Fixed in rc2.
`dev/` holds the threshold comparison, the output-limit settings and the refused patch.
