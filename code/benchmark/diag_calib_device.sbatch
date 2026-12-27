#!/bin/bash
#SBATCH --job-name=glymph_calibdev
#SBATCH --account=vswarup_lab_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=1-3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# diag_calib_device.py on three libraries. SRC chooses the code (default: this folder's src), TAG names the output folder.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA=/dfs7/swaruplab/vswarup/compute/glymph/data/std
PY=/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python
export PYTHONPATH="${SRC:-$PWD/src}"
export OMP_NUM_THREADS=16
LIBS=(parse_bm_hfd kidney_nuc2 hgmm_10k_v3)
name=${LIBS[$((SLURM_ARRAY_TASK_ID - 1))]}
tag="${TAG:-calibdev}"
mkdir -p "out/$tag"
echo "name=$name code=$PYTHONPATH node=$(hostname)"
"$PY" code/benchmark/diag_calib_device.py --input "$DATA/$name.h5ad" --out "out/$tag/$name.json" 2>&1 | grep -v "^\[glymph\] epoch"
