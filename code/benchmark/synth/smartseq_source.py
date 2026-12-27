"""A source of native cells with no droplet background: plate-based Smart-seq nuclei of human cortex (Allen Institute,
human MTG, Hodge et al. 2019, 15,928 nuclei, file human_MTG_gene_expression_matrices_2018-06-14.zip).
Each nucleus sits in its own well, so no free RNA of other cells is counted with it. Exon and intron reads are summed, then
each nucleus is thinned (binomial) to a depth drawn from a log-normal (median 4,000 counts, sigma 0.45), which is the
depth of a droplet nucleus. Nuclei that the authors gave no cell class are left out. Counts are reads, not molecules:
gene-to-gene noise inside a cell type is larger than in molecule counts.

    python -I smartseq_source.py <folder with the unzipped csv files> <out.h5ad>"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
d, out = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(0)
genes = pd.read_csv(f"{d}/human_MTG_2018-06-14_genes-rows.csv"); samp = pd.read_csv(f"{d}/human_MTG_2018-06-14_samples-columns.csv")
def mat(kind):
    m = pd.read_csv(f"{d}/human_MTG_2018-06-14_{kind}-matrix.csv", index_col=0)
    assert list(m.columns) == list(samp["sample_name"]) and len(m) == len(genes); return m.to_numpy(dtype=np.int64)
X = (mat("exon") + mat("intron")).T                                     # nuclei x genes, reads
keep = samp["class"].astype(str).isin(["GABAergic", "Glutamatergic", "Non-neuronal"]).to_numpy() & (X.sum(1) >= 100000)
X, samp = X[keep], samp[keep].reset_index(drop=True); tot = X.sum(1)
target = np.minimum(np.exp(np.log(4000) + 0.45 * rng.standard_normal(len(tot))), tot)
C = rng.binomial(X, (target / tot)[:, None]).astype(np.float32)
sym = genes["gene"].astype(str).to_numpy(); u, idx = np.unique(sym, return_index=True); C = C[:, np.sort(idx)]; sym = sym[np.sort(idx)]
a = ad.AnnData(sp.csr_matrix(C), obs=samp[["sample_name", "class", "cluster"]].astype(str).set_index("sample_name"), var=pd.DataFrame(index=sym))
a.obs["reads"] = tot; a.write_h5ad(out, compression="gzip")
n = np.asarray(a.X.sum(1)).ravel()
print(f"nuclei {a.n_obs}, genes {a.n_vars}, median reads {np.median(tot):.0f}, median counts after thinning {np.median(n):.0f}, "
      f"genes detected per nucleus {np.median(np.asarray((a.X > 0).sum(1)).ravel()):.0f}, classes {a.obs['class'].value_counts().to_dict()}, clusters {a.obs['cluster'].nunique()}")
