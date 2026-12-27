import sys,os,glob,json,numpy as np,scipy.sparse as sp,importlib,warnings;warnings.filterwarnings('ignore')
R='/dfs7/swaruplab/vswarup/compute/glymph/20261226-0045_glymph-041-dev';f=sys.argv[1]
from glymph.io import read_counts
from glymph.background import estimate_priors
a=read_counts(f);d=estimate_priors(sp.csr_matrix(a.X)).diagnostics;n=os.path.basename(f).split('.')[0]
print('\t'.join(map(str,[sys.argv[2],n,d['threshold_method'],round(d['cell_threshold'],1),d['n_cells_prior'],round(d['empty_level'],1),round(d['empty_max'],1),round(d['confident_threshold'],1),d['n_confident'],d['n_analyzed'],json.dumps(d['rejected_plateau']),json.dumps(d.get('warnings'))])),flush=True)
