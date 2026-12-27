#!/bin/bash
#SBATCH --job-name=set_cb
#SBATCH --account=vswarup_lab_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/logs_set_cb_%A_%a.log
# usage: sbatch --array=1-N --export=ALL,SET=cbsim,SCEN=scenarios_cbsim.tsv[,EXTRA="--expected-cells 5000 ...",SUB=cellbender040_guided] set_cb.sbatch
C=/dfs7/swaruplab/vswarup/compute/glymph; O=$C/synth/$SET; cd $O
n=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" code/$SCEN | cut -f1)
w=$O/out/${SUB:-cellbender040}/$n; mkdir -p $w; cd $w
[ -s ${n}_filtered.h5 ] && { echo have; echo ALLDONE; exit 0; }
/usr/bin/time -v -o $n.time.txt /dfs7/swaruplab/vswarup/bin/miniconda_envs/glymph_bench_cellbender040/bin/cellbender remove-background --cuda --input $O/prep/$n.raw_v3.h5 --output $n.h5 --checkpoint-mins 20 ${EXTRA:-} > $n.cb.log 2>&1 || true
test -s ${n}_filtered.h5 || { tail -30 $n.cb.log; exit 1; }
rm -f ckpt.tar.gz; echo ALLDONE
