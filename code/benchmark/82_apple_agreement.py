#!/usr/bin/env python
"""How far a Glymph output of one library is from a reference output of the same library.

    82_apple_agreement.py --name NAME --ref REF.h5ad --tool TAG=PATH [--tool ...] --out TABLE.tsv

The reference is the first CUDA pass of the benchmark. A second CUDA pass of the same code is one of
the tools, so the table also shows how far two runs on the same hardware are from each other; an
output from another device counts as the same result when it is no further away than that.

Per tool, over the barcodes that both outputs call cells:
  cells_ref, cells_tool, cells_common
  removed_ref, removed_tool    share of the raw counts removed
  cell_r, cell_mad, cell_p95   per-cell removed share: Pearson r, and the median and 95th percentile of the absolute gap
  gene_r                       per-gene log1p(removed counts): Pearson r
  entries_differ               share of the raw nonzero entries whose denoised value differs
  counts_moved                 sum of the absolute gaps over the raw counts
"""
from __future__ import annotations

import argparse

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def load(path):
    a = ad.read_h5ad(path)
    return a.obs_names.to_numpy().astype(str), sp.csr_matrix(a.layers["raw"]).astype(np.float64), sp.csr_matrix(a.X).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tool", action="append", default=[], help="TAG=PATH, repeatable")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names0, raw0, den0 = load(args.ref)
    at0 = pd.Series(np.arange(names0.size), index=names0)
    rows = []
    for spec in args.tool:
        tag, path = spec.split("=", 1)
        names1, raw1, den1 = load(path)
        common = np.intersect1d(names0, names1)
        i0 = at0.loc[common].to_numpy()
        i1 = pd.Series(np.arange(names1.size), index=names1).loc[common].to_numpy()
        r0, d0, d1 = raw0[i0], den0[i0], den1[i1]
        assert abs(r0.sum() - raw1[i1].sum()) < 0.5, "the two outputs do not hold the same raw counts"
        n = np.maximum(np.asarray(r0.sum(axis=1)).ravel(), 1.0)
        f0 = 1.0 - np.asarray(d0.sum(axis=1)).ravel() / n
        f1 = 1.0 - np.asarray(d1.sum(axis=1)).ravel() / n
        g0 = np.log1p(np.asarray((r0 - d0).sum(axis=0)).ravel())
        g1 = np.log1p(np.asarray((r0 - d1).sum(axis=0)).ravel())
        diff = (d0 - d1).tocsr()
        diff.eliminate_zeros()
        rows.append({
            "dataset": args.name, "tool": tag, "cells_ref": names0.size, "cells_tool": names1.size, "cells_common": common.size,
            "removed_ref": 1.0 - d0.sum() / r0.sum(), "removed_tool": 1.0 - d1.sum() / r0.sum(),
            "cell_r": float(np.corrcoef(f0, f1)[0, 1]), "cell_mad": float(np.median(np.abs(f0 - f1))),
            "cell_p95": float(np.quantile(np.abs(f0 - f1), 0.95)), "gene_r": float(np.corrcoef(g0, g1)[0, 1]),
            "entries_differ": diff.nnz / max(r0.nnz, 1), "counts_moved": float(np.abs(diff.data).sum() / r0.sum()),
        })
        print(rows[-1])
    pd.DataFrame(rows).to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
