#!/usr/bin/env python
"""Does the silent-gene calibration depend on the device its statistics run on?

    diag_calib_device.py --input LIB.h5ad --out RESULT.json [--device cuda:0] [--seed 0]

Runs Glymph up to the end of the first training phase on the GPU, then calls
api.calibrate_background twice on the same trained model: on a copy that lives on the CPU, and on
the model itself on the GPU (and on the GPU once more with TF32 matrix products switched off).
The run stops there. Works with the code of main and of the Apple
silicon branch (PYTHONPATH decides which), because it only wraps the function.

The two calls differ in the posterior pass too (float32 on another device), so the number of
confident cells of each is reported next to its estimates.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import scipy.sparse as sp
import torch

import glymph.api as api
from glymph.io import read_counts
from glymph.sparse import DeviceCSR


class _Done(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    adata = read_counts(args.input, "auto")
    keys = {f"{k}_key": k for k in ("unit", "pool") if k in adata.obs}
    original = api.calibrate_background
    result = {}

    def both(model, csr, unit, pool, prior_logit, cell_threshold, cfg, u=None):
        cpu = torch.device("cpu")
        X = sp.csr_matrix((csr.data.cpu().numpy(), csr.indices.cpu().numpy(), csr.indptr.cpu().numpy()), shape=csr.shape)
        t0 = time.perf_counter()
        with torch.no_grad():
            m_cpu = copy.deepcopy(model).to(cpu)
            result["cpu"] = original(m_cpu, DeviceCSR(X, cpu), unit.to(cpu), pool.to(cpu), prior_logit.to(cpu), cell_threshold, cfg,
                                     u=None if u is None else u.to(cpu))
        result["cpu_seconds"] = round(time.perf_counter() - t0, 1)
        # The GPU with full float32 matrix products. remove_background lets CUDA use TF32 (a 10-bit
        # mantissa inside matmul), which the CPU does not have.
        t0 = time.perf_counter()
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            result["gpu_no_tf32"] = original(copy.deepcopy(model), csr, unit, pool, prior_logit, cell_threshold, cfg, u=u)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        result["gpu_no_tf32_seconds"] = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()
        result["gpu"] = original(model, csr, unit, pool, prior_logit, cell_threshold, cfg, u=u)
        result["gpu_seconds"] = round(time.perf_counter() - t0, 1)
        raise _Done

    api.calibrate_background = both
    try:
        api.remove_background(adata, config=api.Config(device=args.device, seed=args.seed), **keys)
    except _Done:
        pass
    fmt = lambda xs: [None if v is None else round(float(v), 4) for v in xs]  # noqa: E731
    for d in ("gpu", "gpu_no_tf32", "cpu"):
        c = result[d]
        print(f"{d}: confident cells {c['n_confident_cells']}, multiplier {fmt(c['kappa_estimate'])}, swapped {fmt(c['swap_estimate'])}, {result[d + '_seconds']} s")
    json.dump(result, open(args.out, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
