"""How much of the gene-equal removal score (ARS) can any tool reach on a semi-synthetic library, and where do tools lose?
The oracle knows the true background rate of every gene in every cell (true profiles and true amounts) but not which
counts are background. It removes the expected background from every cell type. Genes are split by their number of
true background counts in the scored cells, because a gene with two background counts cannot be placed by any tool."""
import argparse, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, h5py
ap = argparse.ArgumentParser(); ap.add_argument("--dir"); ap.add_argument("--name"); ap.add_argument("--tool", action="append", default=[]); ap.add_argument("--out"); a = ap.parse_args()
def read_any(p):
    if p.endswith(".h5ad"):
        x = ad.read_h5ad(p); return sp.csr_matrix(x.X), np.array(x.obs_names).astype(str), np.array(x.var_names).astype(str)
    with h5py.File(p) as f:
        g = f["matrix"]; m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).T.tocsr()
        return m, g["barcodes"][:].astype(str), g["features/id"][:].astype(str)
pre = f"{a.dir}/{a.name}"; obs = pd.read_csv(pre + ".truth_obs.tsv", sep="\t", index_col=0)
nat = sp.load_npz(pre + ".truth_native.npz").tocsr().astype(np.float64); bg = sp.load_npz(pre + ".truth_background.npz").tocsr().astype(np.float64)
pr = np.load(pre + ".truth_profiles.npz", allow_pickle=True); genes = pr["genes"].astype(str); chibar = pr["chibar"]; amb_in = pr["amb_in"] if "amb_in" in pr.files else pr["soup"] / pr["soup"].sum()
nb = nat.shape[0]; tb = obs.index.to_numpy().astype(str)[:nb]; klass = obs["true_class"].to_numpy()[:nb]; ct = obs["cell_type"].to_numpy()[:nb]
bgt = obs["background"].to_numpy()[:nb]; sw = obs["bg_swapped"].to_numpy()[:nb] if "bg_swapped" in obs else np.zeros(nb)
tools = {}
for t in a.tool:
    k, p = t.split("=", 1)
    try: tools[k] = read_any(p)
    except Exception as e: print("skip", k, repr(e)[:100])
common = set(tb[klass == "cell"])
for k, (m, b, g) in tools.items(): common &= set(b)
sel = np.flatnonzero(np.isin(tb, list(common))); c = ct[sel]; K = int(c.max()) + 1
agg = sp.csr_matrix((np.ones(len(c)), (c, np.arange(len(c)))), shape=(K, len(c)))
Nat, Bg = nat[sel], bg[sel]; Raw = Nat + Bg
nat_cg, bg_cg, raw_cg = (np.asarray((agg @ M).todense()) for M in (Nat, Bg, Raw))
amb_c = np.bincount(c, weights=(bgt - sw)[sel], minlength=K); sw_c = np.bincount(c, weights=sw[sel], minlength=K)
exp_cg = np.minimum(amb_c[:, None] * amb_in[None, :] + sw_c[:, None] * chibar[None, :], raw_cg)   # the oracle's removal
rem = {"oracle": exp_cg}
for k, (m, b, g) in tools.items():
    j = {x: i for i, x in enumerate(b)}; M = m[[j[x] for x in tb[sel]]].astype(np.float64)
    if not np.array_equal(g, genes):
        look = {x: i for i, x in enumerate(g)}; col = np.array([look.get(x, -1) for x in genes]); ok = col >= 0
        P = sp.csr_matrix((np.ones(ok.sum()), (col[ok], np.flatnonzero(ok))), shape=(M.shape[1], len(genes))); M0 = (M @ P).tocsr()
        keepraw = sp.diags((~ok).astype(float)); M = (M0 + Raw @ keepraw).tocsr()
    rem[k] = np.maximum(np.asarray((agg @ (Raw - M)).todense()), 0)
gb, gn = bg_cg.sum(0), nat_cg.sum(0)
bins = [("1-4", 1, 5), ("5-19", 5, 20), ("20-99", 20, 100), ("100+", 100, np.inf), ("all", 1, np.inf)]
rows = []
for k, r in rem.items():
    good = np.minimum(r, bg_cg).sum(0); over = np.maximum(r - bg_cg, 0).sum(0); tot = r.sum(0)
    for lab, lo, hi in bins:
        m = (gb >= lo) & (gb < hi)
        rows.append(dict(library=a.name, tool=k, genes_bg=lab, n_genes=int(m.sum()), bg_share=float(gb[m].sum() / gb[gb >= 1].sum()), ARS=float(np.mean(good[m] / gb[m])),
                         ARS_total=float(np.mean(np.minimum(tot, gb)[m] / gb[m])), ars_m=float(good[m].sum() / gb[m].sum()),
                         ERS=float(np.mean(1 - np.minimum(over[m & (gn >= 1)] / gn[m & (gn >= 1)], 1))), ers_m=float(1 - over[m].sum() / max(gn[m].sum(), 1))))
d = pd.DataFrame(rows); d.to_csv(a.out, sep="\t", index=False, float_format="%.4f"); print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
