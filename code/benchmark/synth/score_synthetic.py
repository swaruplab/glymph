"""Scores of tools on a semi-synthetic library (make_synthetic.py), against the recorded truth.

On the true single cells that every compared tool returns:
  ratio      counts removed over true background counts
  err        mean over cells of |removed share - true background share|
  ARS, ERS   as in Cargnelli 2026, with truth in place of species: per gene, background removed over background, and
             native kept over native, summed inside cell types first; genes weigh the same. ars_m, ers_m: by molecule.
  off_left   share of the background left on genes that the cell type does not express at all
  weak_kept  share of the native counts kept on genes that the cell type expresses weakly (given back by the simulator)
  rare_kept  share of the native counts kept in the rare cell type
  ARS_total, ERS_total   the ARS and ERS that the tool's per-gene totals allow: the same removed total of each gene,
             given to the cell types without error. ARS_total - ARS is what the tool loses by the choice of cells
             (which cell type loses the counts); 1 - ARS_total is what it loses by the amount removed of each gene.
Cell calls, per tool: true cells returned, and how many doublets, fragments, empties and tail barcodes it returned."""
import argparse, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, h5py

def read_any(p):
    if p.endswith(".h5ad"):
        x = ad.read_h5ad(p); return sp.csr_matrix(x.X), np.array(x.obs_names).astype(str), np.array(x.var_names).astype(str)
    with h5py.File(p) as f:
        g = f["matrix"]; m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).T.tocsr()
        return m, g["barcodes"][:].astype(str), g["features/id"][:].astype(str)

ap = argparse.ArgumentParser(); ap.add_argument("--dir"); ap.add_argument("--name"); ap.add_argument("--tool", action="append", default=[]); ap.add_argument("--out")
a = ap.parse_args(); pre = f"{a.dir}/{a.name}"
raw = ad.read_h5ad(pre + ".h5ad"); obs = pd.read_csv(pre + ".truth_obs.tsv", sep="\t", index_col=0)
nat = sp.load_npz(pre + ".truth_native.npz").tocsr().astype(np.float64); bg = sp.load_npz(pre + ".truth_background.npz").tocsr().astype(np.float64)
pr = np.load(pre + ".truth_profiles.npz", allow_pickle=True); genes = pr["genes"].astype(str); given = pr["given_back"]; zero = pr["zero"]; rare = int(pr["rare_type"])
assert np.array_equal(genes, np.array(raw.var_names).astype(str))
tb = obs.index.to_numpy().astype(str)[: nat.shape[0]]          # truth rows, in the truth's order
klass = obs["true_class"].to_numpy(); ct = obs["cell_type"].to_numpy()[: nat.shape[0]]
tools = {}
for t in a.tool:
    k, p = t.split("=", 1)
    try: tools[k] = read_any(p)
    except Exception as e: print("skip", k, repr(e)[:200])
single = klass[: nat.shape[0]] == "cell"
common = set(tb[single])
for k, (m, b, g) in tools.items(): common &= set(b)
sel = np.flatnonzero(np.isin(tb, list(common)))
Nat, Bg, c = nat[sel], bg[sel], ct[sel]; Raw = Nat + Bg; K = int(c.max()) + 1
agg = sp.csr_matrix((np.ones(len(c)), (c, np.arange(len(c)))), shape=(K, len(c)))
nat_cg, bg_cg = np.asarray((agg @ Nat).todense()), np.asarray((agg @ Bg).todense())
rows = []
cls_all = pd.Series(klass, index=obs.index.astype(str))
for k, (m, b, g) in tools.items():
    j = {x: i for i, x in enumerate(b)}; M = m[[j[x] for x in tb[sel]]].astype(np.float64)
    if not np.array_equal(g, genes):
        look = {x: i for i, x in enumerate(g)}; col = np.array([look.get(x, -1) for x in genes]); ok = col >= 0
        P = sp.csr_matrix((np.ones(ok.sum()), (col[ok], np.flatnonzero(ok))), shape=(M.shape[1], len(genes))); M = (M @ P).tocsr()
        miss = np.flatnonzero(~ok)
        if len(miss): M = (M + Raw.multiply(sp.csr_matrix((np.ones(len(miss)), (np.zeros(len(miss), int), miss)), shape=(1, len(genes))))).tocsr()  # a gene the tool dropped: unchanged
    Rm = Raw - M
    rem_cg = np.asarray((agg @ Rm).todense())
    good_cg = np.minimum(np.maximum(rem_cg, 0), bg_cg); over_cg = np.maximum(rem_cg - bg_cg, 0)
    gb, gn = bg_cg.sum(0), nat_cg.sum(0)
    ars = float(np.mean(good_cg.sum(0)[gb >= 1] / gb[gb >= 1])); ers = float(np.mean(1 - np.minimum(over_cg.sum(0)[gn >= 1] / gn[gn >= 1], 1)))
    rg = np.maximum(rem_cg, 0).sum(0)                          # removed total of each gene
    ars_t = float(np.mean(np.minimum(rg, gb)[gb >= 1] / gb[gb >= 1])); ers_t = float(np.mean(1 - np.minimum(np.maximum(rg - gb, 0)[gn >= 1] / gn[gn >= 1], 1)))
    rn, tn, bn = np.asarray(Rm.sum(1)).ravel(), np.asarray(Raw.sum(1)).ravel(), np.asarray(Bg.sum(1)).ravel()
    off = (nat_cg == 0) & (bg_cg > 0); wk = given[: K] & (nat_cg > 0)
    called = cls_all.reindex(b).fillna("unknown").value_counts()
    rows.append({"library": a.name, "tool": k, "cells_scored": len(sel), "true_cells": int(single.sum()), "returned": len(b), "true_cells_returned": int(called.get("cell", 0)),
                 "doublets_returned": int(called.get("doublet", 0)), "fragments_returned": int(called.get("fragment", 0)), "empties_returned": int(called.get("empty", 0)), "tail_returned": int(called.get("tail", 0)),
                 "true_fraction": round(float(bn.sum() / tn.sum()), 4), "ratio": round(float(rn.sum() / bn.sum()), 4), "err": round(float(np.mean(np.abs(rn / tn - bn / tn))), 5),
                 "ARS": round(ars, 4), "ERS": round(ers, 4), "ARS_total": round(ars_t, 4), "ERS_total": round(ers_t, 4), "ars_m": round(float(good_cg.sum() / bg_cg.sum()), 4), "ers_m": round(float(1 - over_cg.sum() / nat_cg.sum()), 5),
                 "off_left": round(float(1 - good_cg[off].sum() / bg_cg[off].sum()), 4), "weak_kept": round(float(1 - over_cg[wk].sum() / max(nat_cg[wk].sum(), 1)), 4) if wk.any() else np.nan,
                 "weak_native_counts": float(nat_cg[wk].sum()), "rare_kept": round(float(1 - over_cg[rare].sum() / max(nat_cg[rare].sum(), 1)), 4), "rare_cells": int((c == rare).sum())})
df = pd.DataFrame(rows); df.to_csv(a.out, sep="\t", index=False); print(df.T.to_string())
