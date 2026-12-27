"""Semi-synthetic libraries with known background, built from the real cells of a public library.

The simulator does not follow Glymph's model, or any tool's. It follows the bench story of a droplet library:

  native     real cells of a real library, as counted. Per cell type, the genes that sit below `leak` (a tenth) of the level of
             the cell type that expresses them most are set to zero: in the real data those counts can be background.
             `weak` gives back a share of them as true weak expression (0 = none, 1 = all: the cell types then
             express every marker of every other type at a low level).
  ambient    RNA from lysed cells. Its profile is the cell types mixed by a random propensity to lyse, times a
             per-gene factor (sigma_soup) and more mitochondrial RNA (mt_boost). Empty partitions get this profile.
             Inside cells the profile differs again by a per-gene factor (sigma_in): what sticks to a cell or a
             nucleus is not what floats free.
  amount     per cell: a constant part (the empty-partition level times a capture factor that differs from cell to
             cell) and a part proportional to the cell's own depth. `f` sets the median background fraction, `const`
             the share of the constant part.
  swapped    a share `swap` of the cell's depth, with the profile of the average cell (chimeric molecules).
  barcodes   cells, doublets, empty partitions, fragments (a small share of a cell plus ambient RNA) and a tail of
             barcodes with a few counts.

Version 2 options (the defaults keep version 1 as it was):
  --tail-n N         number of tail barcodes. A real library holds several hundred thousand barcodes with 1 to 10
                     counts. With --tail-depth source their depths are drawn from the real barcodes of the source
                     library that hold 1 to 10 counts.
  --empty-cap R      the empty-partition level is at most R times the median native depth of a cell. Background above
                     that goes to the part that grows with depth. Without it a library with 40% background has empty
                     partitions nearly as deep as cells, which no real library that can be analysed shows.
  --curve FILE       a real library (h5ad, every barcode) whose barcodes below the cell threshold give the depths of
                     the non-cell barcodes: the empty partitions follow its plateau, with the long lower side that a
                     real plateau has, scaled to the scenario's level, and the tail barcodes take its lowest depths.
                     Without it the plateau is log-normal and a gap opens between tail and plateau, which no real
                     library shows (CellBender's automatic priors then took the empty partitions for cells).
  --capture C        a cell holds C times the free RNA of an empty partition (1 = the same). The background fraction of
                     the cells stays as --f sets it. The empty-partition level changes.

Every count of every barcode is recorded as native or background. Usage:
  python make_synthetic.py --source real.h5ad --name NAME --out DIR [--f 0.1 --const 1 --sigma-in 0.3 --weak 0.3 ...]
"""
import argparse, json, os
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-cells", type=int, default=5000); ap.add_argument("--k", type=int, default=12)
ap.add_argument("--f", type=float, default=0.10); ap.add_argument("--const", type=float, default=1.0)
ap.add_argument("--sigma-soup", type=float, default=0.5); ap.add_argument("--sigma-in", type=float, default=0.3)
ap.add_argument("--mt-boost", type=float, default=2.0); ap.add_argument("--swap", type=float, default=0.005)
ap.add_argument("--leak", type=float, default=0.10); ap.add_argument("--weak", type=float, default=0.3)
ap.add_argument("--doublets", type=float, default=0.04); ap.add_argument("--fragments", type=float, default=0.3)
ap.add_argument("--empties", type=float, default=5.0); ap.add_argument("--tail", type=float, default=3.0)
ap.add_argument("--empty-floor", type=float, default=20.0); ap.add_argument("--rare", type=float, default=0.005)
ap.add_argument("--tail-n", type=int, default=0); ap.add_argument("--tail-depth", choices=["geometric", "source"], default="geometric")
ap.add_argument("--empty-cap", type=float, default=0.0); ap.add_argument("--capture", type=float, default=1.0)
ap.add_argument("--curve", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)

# ---- real cells and their cell types -------------------------------------------------------------------------------
src = ad.read_h5ad(a.source)
X = sp.csr_matrix(src.X).astype(np.float64)
N = np.asarray(X.sum(1)).ravel()
N_source = N.copy()
top = np.sort(N)[::-1][: min(10000, int((N >= 200).sum()))]
T = 0.1 * np.quantile(top, 0.99)
good = np.flatnonzero(N >= T)
lo, hi = np.quantile(N[good], [0.2, 0.98])
good = good[(N[good] >= lo) & (N[good] <= hi)]
X = X[good]
genes = np.flatnonzero(np.asarray(X.sum(0)).ravel() >= 3)
X = X[:, genes].tocsr()
var = src.var_names[genes].astype(str)
G = len(var)
import scanpy as sc
from sklearn.cluster import KMeans
t = ad.AnnData(X.copy()); sc.pp.normalize_total(t, target_sum=1e4); sc.pp.log1p(t)
sc.pp.highly_variable_genes(t, n_top_genes=2000); sc.pp.pca(t, n_comps=30, mask_var="highly_variable", random_state=0)
lab = KMeans(n_clusters=a.k, n_init=5, random_state=0).fit_predict(t.obsm["X_pca"])
size = np.bincount(lab, minlength=a.k)
ok_c = np.flatnonzero(size >= 50)
keep = np.isin(lab, ok_c); X, lab = X[keep], np.searchsorted(ok_c, lab[keep]); K = len(ok_c)
onehot = sp.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(K, len(lab)))
Xc = np.asarray((onehot @ X).todense()); Nc = Xc.sum(1, keepdims=True)
rate = Xc / Nc; rmax = rate.max(0, keepdims=True)
silent = rate < a.leak * rmax                      # [K, G]: counts there can be background in the real data
given_back = silent & (rate > 0) & (rng.random(silent.shape) < a.weak)
zero = silent & ~given_back
native_pool = sp.vstack([X[lab == c].multiply(~zero[c]).tocsr() for c in range(K)]).tocsr()
pool_lab = np.concatenate([np.full(int((lab == c).sum()), c) for c in range(K)])
D_pool = np.asarray(native_pool.sum(1)).ravel()

# ---- which real cells become cells, doublets and fragments ---------------------------------------------------------
order = rng.permutation(len(pool_lab))
rare_c = int(np.argmin(np.bincount(pool_lab, minlength=K)))
if a.rare > 0:  # the smallest cell type is made rare
    is_r = pool_lab[order] == rare_c
    n_r = max(10, int(round(a.rare * a.n_cells)))
    order = np.concatenate([order[is_r][:n_r], order[~is_r]])
    order = order[rng.permutation(len(order))] if len(order) <= a.n_cells else np.concatenate([rng.permutation(np.concatenate([order[:n_r], order[n_r : a.n_cells]])), order[a.n_cells :]])
n_c = min(a.n_cells, len(order))
n_d = int(round(a.doublets * n_c)); n_fr = int(round(a.fragments * n_c))
cells = order[:n_c]
rest = order[n_c:] if len(order) - n_c >= 2 * n_d + n_fr else rng.choice(order, 2 * n_d + n_fr)
d1, d2, fr = rest[:n_d], rest[n_d : 2 * n_d], rest[2 * n_d : 2 * n_d + n_fr]
nat_cells = native_pool[cells]
nat_dbl = (native_pool[d1] + native_pool[d2]).tocsr()
u_fr = rng.uniform(0.03, 0.3, n_fr)
fp = native_pool[fr].tocoo()
nat_frag = sp.csr_matrix((rng.binomial(fp.data.astype(np.int64), u_fr[fp.row]).astype(np.float64), (fp.row, fp.col)), shape=fp.shape); nat_frag.eliminate_zeros()
native = sp.vstack([nat_cells, nat_dbl, nat_frag]).tocsr()
klass = np.array(["cell"] * n_c + ["doublet"] * n_d + ["fragment"] * n_fr)
ctype = np.concatenate([pool_lab[cells], np.full(n_d, -1), pool_lab[fr]])
D = np.asarray(native.sum(1)).ravel()

# ---- profiles -------------------------------------------------------------------------------------------------------
prof_c = np.zeros((K, G))
for c in range(K):
    m = (ctype == c) & (klass == "cell")
    prof_c[c] = np.asarray(nat_cells[m[:n_c]].sum(0)).ravel() if m.any() else 0
lyse = rng.gamma(2.0, 1.0, K)
soup = (lyse[:, None] * prof_c).sum(0)
mt = np.array([v.lower().split("_")[-1].startswith("mt-") for v in var])
soup = soup * np.exp(a.sigma_soup * rng.standard_normal(G)) * np.where(mt, a.mt_boost, 1.0)
soup = soup / soup.sum()
phi = np.exp(a.sigma_in * rng.standard_normal(G))
amb_in = soup * phi; amb_in = amb_in / amb_in.sum()
chibar = np.asarray(native[klass != "fragment"].sum(0)).ravel(); chibar = chibar / chibar.sum()

# ---- amounts ---------------------------------------------------------------------------------------------------------
Dm = float(np.median(D[klass == "cell"]))
B = a.f / (1.0 - a.f) * Dm
A0 = a.const * B
if a.empty_cap > 0: A0 = min(A0, a.empty_cap * a.capture * Dm)   # the rest of the background grows with depth
rho = (B - A0) / Dm
E_level = max(A0 / a.capture, a.empty_floor)
ln = lambda n, s: np.exp(s * rng.standard_normal(n) - 0.5 * s * s)  # mean 1
n_b = len(D)
lam_const = A0 * ln(n_b, 0.3) if A0 > 0 else np.zeros(n_b)
lam_const[klass == "fragment"] = E_level * ln(n_fr, 0.35)
lam_depth = rho * D * ln(n_b, 0.3)
lam_swap = a.swap * D

def draw(k_per_row, p):
    """Sparse counts: row r gets k_per_row[r] molecules with gene probabilities p."""
    k_per_row = k_per_row.astype(np.int64)
    g = rng.choice(len(p), size=int(k_per_row.sum()), p=p)
    r = np.repeat(np.arange(len(k_per_row)), k_per_row)
    m = sp.coo_matrix((np.ones(len(g)), (r, g)), shape=(len(k_per_row), len(p))).tocsr(); m.sum_duplicates()
    return m

frag = klass == "fragment"
k_amb = rng.poisson(lam_const + lam_depth)
bg_amb = draw(np.where(frag, 0, k_amb), amb_in) + draw(np.where(frag, k_amb, 0), soup)   # fragments float free: the soup's own profile
bg_swap = draw(rng.poisson(lam_swap), chibar)
background = (bg_amb + bg_swap).tocsr()
n_e, n_t = int(round(a.empties * n_c)), (a.tail_n if a.tail_n > 0 else int(round(a.tail * n_c)))
curve = None
if a.curve:
    Nt = N_source if os.path.abspath(a.curve) == os.path.abspath(a.source) else np.asarray(ad.read_h5ad(a.curve).X.sum(1)).ravel()
    top_t = np.sort(Nt)[::-1][: min(10000, int((Nt >= 200).sum()))]; T_t = 0.1 * np.quantile(top_t, 0.99)
    sub = Nt[(Nt >= 1) & (Nt < T_t)]
    v = np.log10(sub[sub >= 20]); e = np.arange(np.log10(20), v.max() + 0.05, 0.05); h = np.convolve(np.histogram(v, e)[0], np.ones(3) / 3, "same")
    E_t = 10 ** ((e[int(np.argmax(h))] + e[int(np.argmax(h)) + 1]) / 2)
    r_plateau, d_tail = sub[(sub >= 0.05 * E_t) & (sub <= 2 * E_t)] / E_t, sub[sub < 0.05 * E_t]
    curve = {"curve_cell_threshold": float(T_t), "curve_plateau_mode": float(E_t), "curve_plateau_barcodes": int(len(r_plateau)), "curve_tail_barcodes": int(len(d_tail)),
             "curve_plateau_median_over_mode": float(np.median(r_plateau))}
    empties = draw(np.maximum(rng.poisson(E_level * rng.choice(r_plateau, n_e)), 1), soup)
else:
    empties = draw(rng.poisson(E_level * ln(n_e, 0.35)), soup)
if curve is not None:
    k_tail = rng.choice(d_tail, n_t).astype(np.int64)
elif a.tail_depth == "source":
    low = N_source[(N_source >= 1) & (N_source <= 10)]
    k_tail = rng.choice(low, n_t).astype(np.int64)
else:
    k_tail = 1 + rng.geometric(1.0 / 3.0, n_t)
tail = draw(k_tail, 0.5 * soup + 0.5 * chibar)

# ---- write -----------------------------------------------------------------------------------------------------------
raw = sp.vstack([native + background, empties, tail]).tocsr()
n_all = raw.shape[0]
alphabet = np.array(list("ACGT"))
codes = set()
while len(codes) < n_all:
    codes.update("".join(x) + "-1" for x in alphabet[rng.integers(0, 4, (n_all - len(codes) + 100, 16))])
bc = np.array(sorted(codes))[rng.permutation(len(codes))][:n_all]
klass_all = np.concatenate([klass, np.full(n_e, "empty"), np.full(n_t, "tail")])
perm = rng.permutation(n_all)
obs = pd.DataFrame({"true_class": klass_all, "cell_type": np.concatenate([ctype, np.full(n_e + n_t, -1)]),
                    "native": np.concatenate([D, np.zeros(n_e + n_t)]), "background": np.asarray(raw.sum(1)).ravel() - np.concatenate([D, np.zeros(n_e + n_t)]),
                    "bg_swapped": np.concatenate([np.asarray(bg_swap.sum(1)).ravel(), np.zeros(n_e + n_t)])}, index=bc)
out = ad.AnnData(sp.csr_matrix(raw[perm]).astype(np.float32), obs=pd.DataFrame(index=bc[perm]), var=pd.DataFrame(index=var))
out.write_h5ad(f"{a.out}/{a.name}.h5ad", compression="gzip")
obs.to_csv(f"{a.out}/{a.name}.truth_obs.tsv", sep="\t")
sp.save_npz(f"{a.out}/{a.name}.truth_native.npz", native.astype(np.float32))
sp.save_npz(f"{a.out}/{a.name}.truth_background.npz", background.astype(np.float32))
np.savez_compressed(f"{a.out}/{a.name}.truth_profiles.npz", soup=soup, amb_in=amb_in, chibar=chibar, prof_c=prof_c, zero=zero, given_back=given_back, genes=var, rare_type=rare_c)
with open(f"{a.out}/{a.name}.cells.txt", "w") as f:
    f.write("\n".join(bc[: n_c + n_d]) + "\n")
cm = klass == "cell"
info = {**vars(a), "source_cells": int(len(pool_lab)), "cell_types": K, "genes": G, "cells": n_c, "doublets": n_d, "fragments": n_fr, "empties": n_e, "tail": n_t,
        "median_native_depth": Dm, "empty_level": E_level, "constant_amount": A0, "depth_rate": rho, "constant_share": float(A0 / B) if B > 0 else 0.0,
        "barcodes": int(n_all), "tail_median_depth": float(np.median(k_tail)), "tail_mean_depth": float(np.mean(k_tail)),
        "median_background_fraction_cells": float(np.median(1 - D[cm] / np.asarray(raw[: n_b][cm].sum(1)).ravel())),
        "zeroed_pairs": int(zero.sum()), "weak_pairs_given_back": int(given_back.sum()), "counts_zeroed_share": float(1 - D_pool.sum() / X.sum()),
        "rare_type": rare_c, "rare_cells": int(((ctype == rare_c) & cm).sum()), **(curve or {})}
json.dump(info, open(f"{a.out}/{a.name}.params.json", "w"), indent=1)
print(json.dumps(info))
