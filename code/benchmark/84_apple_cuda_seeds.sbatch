#!/bin/bash
#SBATCH --job-name=glymph_seeds
#SBATCH --account=vswarup_lab_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=1-21%8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# The Apple silicon branch of Glymph on CUDA, seven libraries x three seeds (0, 1, 2).
#   seed 0      must reproduce the benchmark's CUDA outputs (same code path, same seed)
#   seeds 1, 2  how far two CUDA runs with different seeds are from each other: the yardstick for
#               the gap between an Apple silicon run and a CUDA run, which also differ in their random numbers
# Outputs: out/cuda_s<seed>/<name>.{h5ad,report.json}. Submit from the run folder on HPC3.
# The code of main on the same day, as the control for seed 0 (same nodes, same software):
#   sbatch --array=1-7 --export=ALL,SRC=<benchmark folder>/src,TAGBASE=cuda_main 84_apple_cuda_seeds.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA=/dfs7/swaruplab/vswarup/compute/glymph/data/std
PY=/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python
export PYTHONPATH="${SRC:-$PWD/src}"
LIBS=(bd_hgmm_mix2 parse_igvf_BVLA kidney_nuc2 hgmm_10k_v3 hgmm_10k_5p_gemx hgmm_20k_v31_HT parse_bm_hfd)
i=$((SLURM_ARRAY_TASK_ID - 1))
name=${LIBS[$((i % 7))]}
seed=$((i / 7))
file="$DATA/$name.h5ad"
keys=$("$PY" - "$file" <<'PYEOF'
import sys, h5py
with h5py.File(sys.argv[1], "r") as f:
    obs = set(f["obs"].keys())
print(" ".join(f"--{k}-key {k}" for k in ("unit", "pool") if k in obs))
PYEOF
)
tag="${TAGBASE:-cuda}_s$seed"
mkdir -p "out/$tag"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 4000 ]; then echo "GPU already holds ${used} MiB from another process on $(hostname)" >&2; exit 75; fi
echo "name=$name seed=$seed keys=$keys code=$PYTHONPATH node=$(hostname)"
# shellcheck disable=SC2086
bash code/benchmark/profile.sh "out/$tag/$name" "$PY" -m glymph.cli run \
  --input "$file" --output "out/$tag/$name.h5ad" --report "out/$tag/$name.report.json" \
  --device cuda:0 --seed "$seed" $keys
