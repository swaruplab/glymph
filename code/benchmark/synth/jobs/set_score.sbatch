#!/bin/bash
#SBATCH --job-name=set_score
#SBATCH --account=vswarup_lab
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/dfs7/swaruplab/vswarup/compute/glymph/synth/logs_set_score_%j.log
# usage: sbatch --export=ALL,SET=cbsim,SCEN=scenarios_cbsim.tsv,GL="base retry retrylik",RES=cmp set_score.sbatch
# Scores every tool output that exists for each library of the set, on the cells that all of them return.
C=/dfs7/swaruplab/vswarup/compute/glymph; O=$C/synth/$SET; cd $O; R=res/${RES:-cmp}; mkdir -p $R; export PYTHONNOUSERSITE=1
for n in $(tail -n +2 code/$SCEN | cut -f1); do t=""
  f=out/cellbender040/$n/${n}_filtered.h5; [ -s $f ] && t="$t --tool cellbender=$f"
  f=out/cellbender040_guided/$n/${n}_filtered.h5; [ -s $f ] && t="$t --tool cellbender_guided=$f"
  for g in ${GL:-base retry retrylik}; do [ -s out/$g/$n.h5ad ] && t="$t --tool glymph_$g=out/$g/$n.h5ad"; done
  for g in soupx decontx decontx_bg; do [ -s out/$g/$n.h5 ] && t="$t --tool $g=out/$g/$n.h5"; done
  [ -s out/scar/$n.h5ad ] && t="$t --tool scar=out/scar/$n.h5ad"
  [ -n "$t" ] || continue
  /dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python code/score_synthetic.py --dir $O --name $n $t --out $R/$n.score.tsv > $R/$n.log 2>&1 || echo "failed $n"
  /dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python code/diag_ceiling.py --dir $O --name $n $t --out $R/$n.ceil.tsv > $R/$n.ceil.log 2>&1 || echo "ceiling failed $n"; done
/dfs7/swaruplab/vswarup/bin/miniconda_envs/scanpy/bin/python - <<PY
import pandas as pd, glob
d = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob("$R/*.score.tsv"))]); pd.set_option("display.width", 250)
d.to_csv("$R/all.tsv", sep="\t", index=False)
c = glob.glob("$R/*.ceil.tsv")
if c: pd.concat([pd.read_csv(f, sep="\t") for f in sorted(c)]).to_csv("$R/all_ceil.tsv", sep="\t", index=False)
print(d[["library", "tool", "cells_scored", "returned", "empties_returned", "true_fraction", "ratio", "err", "ARS", "ERS", "ars_m", "ers_m"]].round(3).to_string(index=False))
PY
echo ALLDONE
