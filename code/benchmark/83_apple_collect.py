#!/usr/bin/env python
"""Tables of the Apple silicon benchmark (80_apple_bench.sh, 81_apple_score.sh), into one folder.

  apple_runs.tsv        one row per library and configuration: stage times, steps, memory, calibration
  apple_agreement.tsv   82_apple_agreement.py, every library
  apple_scores.tsv      the benchmark's species and kidney scores, every library and tool
  apple_generic.tsv     generic_metrics.py, every library and tool
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import pandas as pd

REF = "hpc3/20261118-2355_glymph-040rc2-bench/out"


def time_file(path):
    """Peak resident memory and peak footprint in GB from /usr/bin/time -l (macOS) or -v (Linux)."""
    out = {}
    if not os.path.exists(path):
        return out
    txt = open(path).read()
    m = re.search(r"(\d+)\s+maximum resident set size", txt)
    if m:
        out["peak_rss_gb"] = int(m.group(1)) / 1e9  # bytes on macOS
    m = re.search(r"(\d+)\s+peak memory footprint", txt)
    if m:
        out["peak_footprint_gb"] = int(m.group(1)) / 1e9
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
    if m:
        out["peak_rss_gb"] = int(m.group(1)) * 1024 / 1e9
    m = re.search(r"([\d.]+) real", txt)
    if m:
        out["wall_s"] = float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    folders = {"cuda": f"{REF}/glymph", "cuda_rep2": f"{REF}/glymph_rep2"}
    folders.update({os.path.basename(d.rstrip("/")): d.rstrip("/") for d in sorted(glob.glob("hpc3/20261212-1539_glymph-apple-gpu/out/cuda_*/"))})
    folders.update({os.path.basename(d.rstrip("/")): d.rstrip("/") for d in sorted(glob.glob("out/apple_*/"))})
    rows = []
    for name in args.libs:
        for tag, d in folders.items():
            rp = f"{d}/{name}.report.json"
            if not os.path.exists(rp):
                continue
            r = json.load(open(rp))
            t, cal = r["timings"], r["swap_calibration"]
            num = lambda xs: ";".join("none" if v in (None, "none") else f"{float(v):.4f}" for v in xs)  # noqa: E731
            row = {"dataset": name, "tool": tag, "device": r["device"], "gpu": r["gpu"], "train_backend": r.get("train_backend", "torch"),
                   "n_cells": r["n_cells"], "removed_fraction_in_cells": r["removed_fraction_in_cells"],
                   **{k: t.get(k) for k in ("read_s", "priors_s", "setup_s", "train_s", "calibrate_s", "calibrate_stats_s", "denoise_s", "assemble_s", "write_s", "total_s")},
                   "epochs_main": r["train"].get("epochs_run"), "steps_main": r["train"].get("steps"),
                   "epochs_calibrated": r["train_calibrated"].get("epochs_run"), "steps_calibrated": r["train_calibrated"].get("steps"),
                   "best_val": r["train"].get("best_val"), "peak_gpu_mem_gb": r["peak_gpu_mem_gb"], "peak_mlx_mem_gb": r.get("peak_mlx_mem_gb", 0.0),
                   "confident_cells": cal.get("n_confident_cells"),
                   "kappa": num(cal.get("kappa_estimate", [])), "swap": num(cal.get("swap_estimate", [])),
                   "swap_used": num(r["swap_fraction"].values())}
            row["core_s"] = sum(t.get(k, 0.0) for k in ("priors_s", "setup_s", "train_s", "calibrate_s", "denoise_s", "assemble_s"))
            row["ms_per_step_main"] = 1000.0 * t["train_s"] / max(r["train"].get("steps", 0), 1)
            row.update(time_file(f"{d}/{name}.time.txt"))
            rows.append(row)
    pd.DataFrame(rows).to_csv(f"{args.out}/apple_runs.tsv", sep="\t", index=False)
    for src, dst in (("out/agreement", "apple_agreement.tsv"), ("out/metrics", "apple_scores.tsv"), ("out/generic", "apple_generic.tsv")):
        parts = [pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{src}/*.tsv"))]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(f"{args.out}/{dst}", sep="\t", index=False)
    print(f"{len(rows)} runs collected into {args.out}")


if __name__ == "__main__":
    main()
