"""A library from CellBender's own simulator (cellbender.remove_background.data.extras.simulate,
generate_sample_dirichlet_dataset), written in the truth format of make_synthetic.py so that score_synthetic.py reads it.

    python make_cbsim.py --name cbs_base --out DIR --kwargs '{"empty_mean_umi": 200}'

The simulator is used as it is: gene profiles of the cell types from a Dirichlet prior, cell and empty-droplet sizes
log-normal, a droplet efficiency, and a swap fraction rho ~ Beta(rho_alpha, rho_beta). The background of a cell is
(empty-droplet size + rho x cell size) x efficiency, so the first part is constant and the second part grows with depth.
Run it in the CellBender environment. Barcodes are written in a random order."""
import argparse, json, sys, types, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
try: import sklearn  # noqa: F401
except ImportError:  # simulate.py imports DBSCAN and PCA for another function; the Dirichlet simulator does not use them
    for m, attr in (("sklearn", None), ("sklearn.cluster", "DBSCAN"), ("sklearn.decomposition", "PCA")):
        sys.modules[m] = types.ModuleType(m)
        if attr: setattr(sys.modules[m], attr, None)
from cellbender.remove_background.data.extras.simulate import generate_sample_dirichlet_dataset

ap = argparse.ArgumentParser(); ap.add_argument("--name"); ap.add_argument("--out"); ap.add_argument("--kwargs", default="{}"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
kw = dict(n_genes=10000, cells_of_each_type=[1500, 1200, 1000, 700, 400, 200], n_droplets=30000, model_type="full", dirichlet_alpha=0.05,
          cell_mean_umi=[5000], cell_lognormal_sigma=0.2, empty_mean_umi=200, empty_lognormal_sigma=0.4, alpha0=5000, epsilon_param=100,
          rho_alpha=3, rho_beta=80, random_seed=a.seed)
kw.update(json.loads(a.kwargs))
d = generate_sample_dirichlet_dataset(**kw)
nat, bg, lab = d["counts_true"].tocsr(), d["counts_bkg"].tocsr(), d["droplet_labels"]
n_c = int((lab > 0).sum()); assert (lab[:n_c] > 0).all() and (lab[n_c:] == 0).all()      # cells come first
genes = np.array(d["gene_names"]).astype(str); bc = np.array(d["barcodes"]).astype(str)
X = (nat + bg).tocsr().astype(np.float32)
tot_n, tot_b = np.asarray(nat.sum(1)).ravel(), np.asarray(bg.sum(1)).ravel()
obs = pd.DataFrame({"true_class": np.where(lab > 0, "cell", "empty"), "cell_type": lab - 1, "native": tot_n, "background": tot_b,
                    "rho": d["rho"], "epsilon": d["epsilon"], "d_cell": d["d_cell"], "d_empty": d["d_empty"]}, index=bc)
perm = np.random.default_rng(a.seed).permutation(len(bc))
ad.AnnData(X=X[perm], obs=pd.DataFrame(index=bc[perm]), var=pd.DataFrame(index=genes)).write_h5ad(f"{a.out}/{a.name}.h5ad", compression="gzip")
obs.to_csv(f"{a.out}/{a.name}.truth_obs.tsv", sep="\t")
sp.save_npz(f"{a.out}/{a.name}.truth_native.npz", nat[:n_c].astype(np.float32)); sp.save_npz(f"{a.out}/{a.name}.truth_background.npz", bg[:n_c].astype(np.float32))
K = int(lab.max()); chi = np.stack([d["chi"][str(i + 1)] for i in range(K)]); sizes = np.bincount(lab[lab > 0] - 1, minlength=K)
np.savez_compressed(f"{a.out}/{a.name}.truth_profiles.npz", soup=d["chi_ambient"], chibar=d["chi_ambient"], prof_c=chi, zero=np.zeros((K, len(genes)), bool),
                    given_back=np.zeros((K, len(genes)), bool), genes=genes, rare_type=int(np.argmin(sizes)))
with open(f"{a.out}/{a.name}.cells.txt", "w") as f: f.write("\n".join(bc[:n_c]) + "\n")
c = slice(0, n_c); e = slice(n_c, None); dep = tot_n[c] + tot_b[c]
const = d["epsilon"][c] * d["d_empty"][c]                                              # expected constant part of each cell
info = {"simulator": "cellbender generate_sample_dirichlet_dataset", "name": a.name, **{k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in kw.items()},
        "cells": n_c, "barcodes": int(len(bc)), "genes": int(len(genes)), "cell_types": K, "median_native_depth": float(np.median(tot_n[c])),
        "empty_level": float(np.median(tot_b[e])), "median_background_fraction_cells": float(np.median(tot_b[c] / dep)),
        "true_fraction": float(tot_b[c].sum() / dep.sum()), "constant_share": float(min(const.sum() / tot_b[c].sum(), 1.0)),
        "mean_rho": float(d["rho"][c].mean()), "empties_over_cell_depth": float(np.median(tot_b[e]) / np.median(dep))}
json.dump(info, open(f"{a.out}/{a.name}.params.json", "w"), indent=1); print(json.dumps(info, indent=1))
