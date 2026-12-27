#!/bin/bash
# Scores the Apple silicon outputs of 80_apple_bench.sh beside the CUDA outputs of the same libraries
# (two CUDA passes of the same code, copied from HPC3) and the CUDA runs with other seeds, with the
# benchmark's own scoring scripts, and measures how far each output is from the first CUDA pass
# (82_apple_agreement.py).
set -uo pipefail
PY="${PY:-python}"
export PYTHONPATH="$PWD/src"
STD=hpc3/data/std
REF=hpc3/20261118-2355_glymph-040rc2-bench/out
SEEDS=hpc3/20261212-1539_glymph-apple-gpu/out
LIBS="${LIBS:-bd_hgmm_mix2 parse_igvf_BVLA kidney_nuc2 hgmm_10k_v3 hgmm_10k_5p_gemx hgmm_20k_v31_HT parse_bm_hfd}"
mkdir -p out/metrics out/generic out/agreement logs
for name in $LIBS; do
  tools=(--tool "cuda=$REF/glymph/$name.h5ad" --tool "cuda_rep2=$REF/glymph_rep2/$name.h5ad")
  others=(--tool "cuda_rep2=$REF/glymph_rep2/$name.h5ad")
  for d in out/apple_*/; do
    t=$(basename "$d")
    if [ -s "$d$name.h5ad" ]; then tools+=(--tool "$t=$d$name.h5ad"); others+=(--tool "$t=$d$name.h5ad"); fi
  done
  # CUDA runs of this branch with seeds 0, 1 and 2, and of the code of main on the same day (84_apple_cuda_seeds.sbatch);
  # for kidney_nuc2 and hgmm_20k_v31_HT also repeats at seed 0 of the branch (cuda_r*) and of main (cuda_main_r*)
  for d in "$SEEDS"/cuda_s[0-2]/ "$SEEDS"/cuda_main_s0/ "$SEEDS"/cuda_r[1-3]_s0/ "$SEEDS"/cuda_main_r[12]_s0/; do
    t=$(basename "$d")
    if [ -s "$d$name.h5ad" ]; then tools+=(--tool "$t=$d$name.h5ad"); others+=(--tool "$t=$d$name.h5ad"); fi
  done
  echo "$(date +%T) $name: ${tools[*]}"
  case "$name" in
    hgmm_*|bd_hgmm_*)
      "$PY" code/benchmark/species_mix_metrics.py --name "$name" --raw "$STD/$name.h5ad" --cells "$REF/prep/$name.cells.txt" \
        "${tools[@]}" --out "out/metrics/$name.tsv" > "logs/score.$name.log" 2>&1 || echo "  species scoring failed" ;;
    kidney_*)
      "$PY" code/benchmark/kidney_metrics.py --name "$name" --replicate "${name#kidney_}" --kind nuclei --raw "$STD/$name.h5ad" \
        --meta data/kidney_strainmix/cell_metadata.tsv.gz --markers data/kidney_strainmix/top10_PT_markers.txt \
        "${tools[@]}" --out "out/metrics/$name.tsv" > "logs/score.$name.log" 2>&1 || echo "  kidney scoring failed" ;;
  esac
  "$PY" code/benchmark/generic_metrics.py --name "$name" --raw "$STD/$name.h5ad" --cells "$REF/prep/$name.cells.txt" \
    "${tools[@]}" --out "out/generic/$name.tsv" > "logs/generic.$name.log" 2>&1 || echo "  generic scoring failed"
  "$PY" code/benchmark/82_apple_agreement.py --name "$name" --ref "$REF/glymph/$name.h5ad" "${others[@]}" \
    --out "out/agreement/$name.tsv" > "logs/agreement.$name.log" 2>&1 || echo "  agreement failed"
done
"$PY" code/benchmark/83_apple_collect.py --libs $LIBS --out out/deliverables > logs/collect.log 2>&1 || echo "collect failed"
