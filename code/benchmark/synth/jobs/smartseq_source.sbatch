#!/bin/bash
#SBATCH --job-name=ss_src
#SBATCH --account=vswarup_lab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/data/smartseq_mtg/convert_%j.log
set -euo pipefail
S=/dfs7/swaruplab/vswarup/compute/glymph/data/smartseq_mtg; C=/dfs7/swaruplab/vswarup/compute/glymph
mkdir -p $S/x; unzip -o -q $S/dl/human_MTG_gene_expression_matrices_2018-06-14.zip -d $S/x; ls -la $S/x; md5sum $S/dl/*.zip
export PYTHONNOUSERSITE=1
/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python -I $C/synth/v3/code/smartseq_source.py $S/x $C/data/std/smartseq_mtg.h5ad
rm -f $S/x/*matrix.csv; echo ALLDONE
