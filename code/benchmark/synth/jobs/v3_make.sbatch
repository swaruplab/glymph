#!/bin/bash
#SBATCH --job-name=v3_make
#SBATCH --account=vswarup_lab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=1-24
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/v3/logs/make_%a.log
set -euo pipefail
C=/dfs7/swaruplab/vswarup/compute/glymph; B=$C/20261226-0431_glymph-041rc3-bench; O=$C/synth/v3; cd $O
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" code/scenarios_v3.tsv); n=$(cut -f1 <<<"$line"); src=$(cut -f2 <<<"$line"); args=$(cut -f3 <<<"$line")
export PYTHONNOUSERSITE=1 PYTHONPATH=$B/src; PY=/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python
$PY code/make_synthetic.py --source $C/data/std/$src.h5ad --name $n --out $O ${args//CURVE/$C/data/std/pfc_ga22.h5ad}
$PY $B/code/benchmark/prep_inputs.py --name $n --raw $O/$n.h5ad --cells $O/$n.cells.txt --outdir $O/prep
ls -la $O/$n.* $O/prep/$n.*; echo ALLDONE
