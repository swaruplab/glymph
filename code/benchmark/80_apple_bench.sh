#!/bin/bash
# Glymph on Apple silicon: the same libraries on the Apple GPU through PyTorch ("mps"), with the two
# training phases on MLX, and on the CPU. Runs on a Mac Studio from the staged run folder, one library
# and one configuration at a time, so the times compare.
#
#   bash code/benchmark/80_apple_bench.sh            # every configuration below, every library
#   CONFIGS="apple_mlx:mps:mlx" LIBS="bd_hgmm_mix2" bash code/benchmark/80_apple_bench.sh
#
# Inputs (copied from HPC3 by the run's stage.sh): hpc3/data/std/<name>.h5ad.
# Outputs: out/<tag>/<name>.{h5ad,report.json,time.txt} and logs/<tag>.<name>.log. A finished run is skipped.
# The command line is the CUDA benchmark's (12_glymph_variant_array.sbatch) with another --device.
set -uo pipefail
PY="${PY:-python}"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16   # the Studio's budget per job
STD=hpc3/data/std
LIBS="${LIBS:-bd_hgmm_mix2 parse_igvf_BVLA kidney_nuc2 hgmm_10k_v3 hgmm_10k_5p_gemx hgmm_20k_v31_HT parse_bm_hfd}"
# tag:device:training library, in the order they run. The GPU configurations run twice so that the
# time and the result of each have a second sample; the CPU runs last because it is the slowest.
CONFIGS="${CONFIGS:-apple_mps:mps:torch apple_mlx:mps:mlx apple_mps_rep2:mps:torch apple_mlx_rep2:mps:mlx apple_cpu:cpu:torch}"
CPU_LIMIT_S="${CPU_LIMIT_S:-5400}"   # a CPU run is stopped after this long

run_one() {
  local tag=$1 dev=$2 backend=$3 name=$4 file="$STD/$4.h5ad" keys rc limit=()
  mkdir -p "out/$tag" logs
  if [ -s "out/$tag/$name.report.json" ]; then echo "$(date +%T) $tag $name: already done"; return 0; fi
  if [ ! -s "$file" ]; then echo "$(date +%T) $tag $name: input missing"; return 1; fi
  keys=$("$PY" - "$file" <<'PYEOF'
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    obs = set(f["obs"].keys())
print(" ".join(f"--{k}-key {k}" for k in ("unit", "pool") if k in obs))
PYEOF
)
  [ "$dev" = cpu ] && limit=(perl -e 'alarm shift; exec @ARGV' "$CPU_LIMIT_S")
  # shellcheck disable=SC2086
  ${limit[@]+"${limit[@]}"} /usr/bin/time -l -o "out/$tag/$name.time.txt" "$PY" -m glymph.cli run \
    --input "$file" --output "out/$tag/$name.h5ad" --report "out/$tag/$name.report.json" \
    --device "$dev" --train-backend "$backend" $keys > "logs/$tag.$name.log" 2>&1
  rc=$?
  echo "$(date +%T) $tag $name: exit $rc $(grep -o '"total_s": [0-9.]*' "out/$tag/$name.report.json" 2>/dev/null)"
  return 0
}

for cfg in $CONFIGS; do
  IFS=: read -r tag dev backend <<<"$cfg"
  for name in $LIBS; do
    run_one "$tag" "$dev" "$backend" "$name"
  done
done
