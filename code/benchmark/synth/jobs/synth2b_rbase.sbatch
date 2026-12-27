#!/bin/bash
#SBATCH --job-name=sb_rbase
#SBATCH --account=vswarup_lab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=1-45%12
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/v2b/logs/rbase_%a.log
# SoupX, DecontX and DecontX with background on one semi-synthetic library. The cell list is the list of true cells.
C=/dfs7/swaruplab/vswarup/compute/glymph; B=$C/20261226-0431_glymph-041rc3-bench; O=${O:-$C/synth/v2b}; cd $O
ENV=/dfs7/swaruplab/vswarup/bin/miniconda_envs/glymph_bench_r; export PATH="$ENV/bin:$PATH"
n=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${SCEN:-code/scenarios_v2b.tsv} | cut -f1)
status=0
for tool in soupx decontx decontx_bg; do
  mkdir -p out/$tool; [ -s out/$tool/$n.h5 ] && continue; ok=0
  for attempt in 1 2 3 4 5; do
    if bash $B/code/benchmark/profile.sh out/$tool/$n $ENV/bin/Rscript $B/code/benchmark/run_r_baselines.R --tool $tool \
        --input prep/$n.raw_v3.h5 --cells prep/$n.cells.txt --output out/$tool/$n.h5; then ok=1; break; fi
    echo "[baseline] $tool attempt $attempt failed on $n"; sleep 20
  done
  [ $ok = 1 ] || { echo "[baseline] $tool FAILED on $n"; status=1; }
done
[ $status = 0 ] && echo ALLDONE; exit $status
