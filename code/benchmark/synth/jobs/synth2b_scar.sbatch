#!/bin/bash
#SBATCH --job-name=sb_scar
#SBATCH --account=vswarup_lab_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=1-45%12
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/v2b/logs/scar_%a.log
# scAR with its tutorial settings on one semi-synthetic library. The cell list is the list of true cells.
set -euo pipefail
C=/dfs7/swaruplab/vswarup/compute/glymph; B=$C/20261226-0431_glymph-041rc3-bench; O=${O:-$C/synth/v2b}; cd $O
PY=/dfs7/swaruplab/vswarup/bin/miniconda_envs/glymph_bench_scar/bin/python; export PYTHONNOUSERSITE=1
n=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${SCEN:-code/scenarios_v2b.tsv} | cut -f1)
mkdir -p out/scar; [ -s out/scar/$n.h5ad ] && { echo have; echo ALLDONE; exit 0; }
bash $B/code/benchmark/profile.sh out/scar/$n $PY ${RUNSCAR:-$B/code/benchmark/run_scar.py} --input prep/$n.raw_v3.h5 --cells prep/$n.cells.txt --output out/scar/$n.h5ad
echo ALLDONE
