"""ARS and ERS of Cargnelli, Nielsen and Madsen 2026 (doi 10.3389/fbinf.2026.1844838).

Follows calc_ambient_removal_vs_total_ambient_UMIs_per_feature and its endogenous twin in
github.com/madsen-lab/AmbientRemovalBenchmark (scripts/R/R_files/01_functions.R):
per gene with raw counts > 0, sum over the cells of one species, take the net change,
average over genes with equal weight, then average the human and the mouse halves.
Cell rule: called by every tool that is compared, <= max_mito mitochondrial, >= 75% one species.
Difference from the paper: emptyDrops is not applied here.
"""
import argparse, h5py, numpy as np, scipy.sparse as sp, anndata as ad

def read_10x(p):
    with h5py.File(p) as f:
        g = f["matrix"]
        m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).T.tocsr()
        dec = lambda x: np.array([i.decode() for i in x[:]])
        return m, dec(g["barcodes"]), dec(g["features/id"]), dec(g["features/name"])

def read_any(p):
    if p.endswith(".h5ad"):
        a = ad.read_h5ad(p)
        return sp.csr_matrix(a.X), np.array(a.obs_names), np.array(a.var_names), np.array(a.var_names)
    return read_10x(p)

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--tool", action="append", required=True, help="name=path")
ap.add_argument("--max-mito", type=float, default=0.15); ap.add_argument("--min-umi", type=int, default=500)
a = ap.parse_args()
raw, bc, gid, gn = read_any(a.raw)
tools = {}
common = set(bc)
for t in a.tool:
    n, p = t.split("=", 1); m, b, i, nm = read_any(p); tools[n] = (m, b, i, nm); common &= set(b)
    print("tool", n, m.shape, "example genes", list(i[:2]), list(nm[:2]))
ix = {b: k for k, b in enumerate(bc)}
cells = np.array(sorted(common)); X = raw[[ix[c] for c in cells]]
up = np.char.lower(gn.astype(str)); full = np.char.add(np.char.add(gid.astype(str), "|"), gn.astype(str))
import re
hum = np.array([bool(re.search(r"(GRCh38|hg19|hg38)", s)) for s in full]); mus = np.array([bool(re.search(r"(mm10|GRCm39|mm39)", s)) for s in full])
assert hum.sum() + mus.sum() == len(gn), (hum.sum(), mus.sum(), len(gn))
mt = np.array(["_mt-" in s for s in up])
tot = np.asarray(X.sum(1)).ravel(); fm = np.asarray(X[:, mus].sum(1)).ravel() / tot
fmt = np.asarray(X[:, mt].sum(1)).ravel() / tot
ok = (tot >= a.min_umi) & (fmt <= a.max_mito) & ((fm <= .25) | (fm >= .75))
print("cells common", len(cells), "kept", ok.sum(), "mito genes", mt.sum())
cells, X, fm = cells[ok], X[ok], fm[ok]
sp_h, sp_m = fm <= .25, fm >= .75
amb = (X[sp_h][:, mus].sum() + X[sp_m][:, hum].sum()) / X.sum()
print(f"human {sp_h.sum()} mouse {sp_m.sum()} raw foreign share {100*amb:.2f}%")
print("tool ARS ERS ARS_pooled_counts ERS_pooled_counts")
for n, (m, b, i, nm) in tools.items():
    j = {x: k for k, x in enumerate(b)}
    M = m[[j[c] for c in cells]].tocsc()
    if len(i) != len(gid) or not (np.array_equal(i, gid) or np.array_equal(i, gn)):
        look = {x: k for k, x in enumerate(i)}
        key = gid if gid[0] in look else gn
        col = np.array([look.get(x, -1) for x in key]); keep = col >= 0
        print("  genes matched", keep.sum(), "of", len(key), "; unmatched genes count as unchanged removal of all")
        P = sp.csr_matrix((np.ones(keep.sum()), (col[keep], np.where(keep)[0])), shape=(M.shape[1], len(key)))
        M = (M @ P).tocsc()
    A, E, pa, pe = [], [], [0, 0], [0, 0]
    for rows, own, other in ((sp_h, hum, mus), (sp_m, mus, hum)):
        r = np.asarray(X[rows].sum(0)).ravel(); c = np.asarray(M.tocsr()[rows].sum(0)).ravel()
        g = other & (r > 0); A.append(np.minimum(1, np.abs(r[g] - c[g]) / r[g]).mean()); pa[0] += r[g].sum() - c[g].sum(); pa[1] += r[g].sum()
        g = own & (r > 0); E.append(np.maximum(0, 1 - np.abs(r[g] - c[g]) / r[g]).mean()); pe[0] += c[g].sum(); pe[1] += r[g].sum()
    print("SCORE", a.raw.split("/")[-1].split(".")[0], f"{100*amb:.2f}", len(cells), end=" "); print(f"{n} {np.mean(A):.3f} {np.mean(E):.3f} {pa[0]/pa[1]:.3f} {pe[0]/pe[1]:.3f}")
