#!/bin/bash
# usage: submit_set.sh <set folder under synth/> <scenario file in code/> <tag> "<extra glymph flags>" <array> [source dir]
# Runs Glymph from the source tree on one library set and scores each library.
set -euo pipefail
set_=$1; scen=$2; tag=$3; flags=${4:-}; arr=$5; srcdir=${6:-$PWD}   # source dir: the repository root
D=${GLYMPH_WORK:-$PWD/work}; mkdir -p "$D/jobs"            # where the job scripts and the list of submitted jobs go
{ cat <<H
#!/bin/bash
#SBATCH --job-name=${set_}_$tag
#SBATCH --account=vswarup_lab_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=$arr
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/$set_/logs/${tag}_%a.log
C=/dfs7/swaruplab/vswarup/compute/glymph; O=\$C/synth/$set_; mkdir -p \$O/out/$tag \$O/res/$tag; cd \$O
W=\$O/src_$tag/\$SLURM_ARRAY_TASK_ID; rm -rf \$W; mkdir -p \$W; base64 -d <<'B64' | tar xzf - -C \$W
H
tar czf - -C "$srcdir/src" glymph | base64
cat <<H
B64
n=\$(sed -n "\$((SLURM_ARRAY_TASK_ID + 1))p" code/$scen | cut -f1)
export PYTHONNOUSERSITE=1 PYTHONPATH=\$W; PY=/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python
\$PY -m glymph.cli run --input \$O/\$n.h5ad --output out/$tag/\$n.h5ad --report res/$tag/\$n.report.json --device cuda:0 $flags > res/$tag/\$n.log 2>&1 || { tail -5 res/$tag/\$n.log; echo FAILED; exit 1; }
\$PY code/score_synthetic.py --dir \$O --name \$n --tool glymph=out/$tag/\$n.h5ad --out res/$tag/\$n.score.tsv | tail -25; rm -rf \$W; echo ALLDONE
H
} > $D/jobs/${set_}job_$tag.sbatch
ssh -o BatchMode=yes hpc3 "mkdir -p /dfs7/swaruplab/vswarup/compute/glymph/synth/$set_/logs; sbatch --parsable" < $D/jobs/${set_}job_$tag.sbatch | tee -a $D/jobs/submitted.txt; echo "$set_ $tag $flags" >> $D/jobs/submitted.txt
