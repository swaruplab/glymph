#!/bin/bash
#SBATCH --job-name=cbs_make
#SBATCH --account=vswarup_lab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=1-16
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/cbsim/logs/make_%a.log
set -euo pipefail
C=/dfs7/swaruplab/vswarup/compute/glymph; B=$C/20261226-0431_glymph-041rc3-bench; O=$C/synth/cbsim; cd $O
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" code/scenarios_cbsim.tsv); n=$(cut -f1 <<<"$line"); kw=$(cut -f2 <<<"$line")
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
/dfs7/swaruplab/vswarup/bin/miniconda_envs/glymph_bench_cellbender040/bin/python code/make_cbsim.py --name $n --out $O --kwargs "$kw"
PYTHONPATH=$B/src /dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python $B/code/benchmark/prep_inputs.py --name $n --raw $O/$n.h5ad --cells $O/$n.cells.txt --outdir $O/prep
ls -la $O/$n.* $O/prep/$n.*; echo ALLDONE
