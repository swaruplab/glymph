# 20261212-1539_glymph-apple-gpu
Request: 2026-12-12, "can we do something to make sure that Glimpse runs and supports Apple MLX platform so that it is not restricted to CUDA" and, after the assessment, "Both and compare and keep the faster one": build PyTorch support for the Apple GPU and an MLX training backend, compare them on real libraries, keep the faster.
Routing: home Studio (M5 Max, 40-core GPU, 128 GB) because the work needs an Apple GPU; seven benchmark libraries (2.5 GB) and their CUDA outputs (5 GB) copied from HPC3 straight to the Studio.
Resources: one library at a time, 16 CPU threads, the Apple GPU; no queue.   Job/tmux: tmux `20261212-1539_glymph-apple-gpu` on `studio` (staging: `20261212-1539_glymph-apple-gpu_stage`).
Inputs: `hpc3:/dfs7/swaruplab/vswarup/compute/glymph/data/std/<name>.h5ad` for bd_hgmm_mix2, parse_igvf_BVLA, kidney_nuc2, hgmm_10k_v3, hgmm_10k_5p_gemx, hgmm_20k_v31_HT, parse_bm_hfd; CUDA reference outputs (two passes, NVIDIA A30) from run 20261118-2355_glymph-040rc2-bench.          Env: `py_bioinfo` on the Studio (Python 3.12.15, torch 2.14.1 with MPS, mlx 0.32.4), macOS 27.2.1.
Started: 2026-12-12 15:48 EST  Finished: 2026-12-12 19:09 EST  Status: DONE
Actual: elapsed about 3.5 h for the benchmark and its controls. One library takes 60 to 497 s with MLX training on the M5 Max and peaks at 11 to 47 GB of unified memory (process footprint); no swap was used. HPC3 side: 21 + 7 + 10 + 9 array tasks on one A30 each, 1 to 9 minutes per task.
Outputs: `apple_bench/apple_runs.tsv` (96 runs: stage times, steps, memory, calibration), `apple_bench/apple_scores.tsv` (species and kidney truth scores), `apple_bench/apple_generic.tsv`, `apple_bench/apple_agreement.tsv` (distance of every output from the first CUDA benchmark pass), `apple_bench/reports/<configuration>/` (the report and time file of every run on the Mac), `apple_bench/run.log`. Large outputs stay on the Studios and on HPC3 (`data/DATA_LOCATIONS.md`). Figure: `figures/apple_benchmark_v2.pdf` and `.png` (six panels, 183 mm wide, Arial 8 pt, live text), one PDF per panel in `figures/apple_benchmark_v2_panels/`, every plotted value in `figures/apple_benchmark_v2_values.tsv`; made by `code/benchmark/85_apple_plot.py`, which also states what each panel shows. `figures/apple_benchmark_v1.*` is the first render: the same page with two panels 1 mm further left, and per-panel files that show fragments of the neighbouring panel. The three M1 Ultra run reports are in `apple_bench/reports_m1_ultra/`.

## Result

Both routes were built, and MLX training is kept as the default on the Apple GPU (`train_backend = "auto"`); PyTorch on the Apple GPU stays as the fallback and as `--train-backend torch`.

Seconds per library on the home Studio (M5 Max), mean of two passes, beside the NVIDIA A30 of the 0.4.0rc2 benchmark:

| library | A30 | M5 Max, MLX training | M5 Max, PyTorch only | M5 Max, CPU |
|---|---|---|---|---|
| bd_hgmm_mix2 | 92 | 94 | 146 | 792 |
| parse_igvf_BVLA | 90 | 93 | 138 | 733 |
| kidney_nuc2 | 77 | 60 | 85 | 428 |
| hgmm_10k_v3 | 206 | 212 | 310 | not run |
| hgmm_10k_5p_gemx | 245 | 241 | 350 | not run |
| hgmm_20k_v31_HT | 224 | 251 | 336 | not run |
| parse_bm_hfd | 452 | 497 | 668 | not run |
| all seven | 1,387 | 1,447 | 2,034 | |

- MLX is faster than PyTorch on the Apple GPU on every library in both passes (1.35 to 1.55 times for the whole run, 1.65 to 2.0 times for the first training phase), 4% slower than the A30 in total, and 7 to 8 times faster than the M5's CPU.
- Accuracy against truth is inside the range of further CUDA runs on the four species mixtures; on kidney_nuc2 the centre is the same and the spread somewhat wider (17 Apple runs against 11 CUDA runs). No output breaks count integrity (96 outputs).
- Office Studio (M1 Ultra): the Apple GPU is slower than the CPU there (bd_hgmm_mix2: CPU 791 s, MLX 1,620 s, PyTorch on the GPU 2,116 s). Cause not found.
- Found on the way, in 0.4.0rc2 itself: the kidney calibration is not reproducible run to run on CUDA (multiplier 0.54 to 0.82 with one code and seed), and the calibration depends on the device because CUDA computes the cluster embedding in TF32 (parse_bm_hfd, third sublibrary: 1.51 on CUDA, 2.15 on a CPU and on the Mac). Neither was changed here.

Every number above and how it was obtained is in `decisions.tsv`.

Notes: code under test is the working tree of branch `glymph-apple-gpu` (not committed): `src/glymph/sparse.py`, `thinning.py`, `api.py` (PyTorch on the Apple GPU: float64 statistics on the CPU, exact integer sums in the output stage), `src/glymph/mlx_fit.py` (the two training phases on MLX), `code/benchmark/80_apple_bench.sh` to `83_apple_collect.py`. Later additions: `tests/test_apple.py`, `code/benchmark/84_apple_cuda_seeds.sbatch`, `diag_calib_device.py` and its sbatch file, the README section "Apple silicon", the optional dependency `apple = ["mlx"]` in `pyproject.toml`. Not done: nothing is committed or pushed; the version number is still 0.4.0rc2; the website and the deck do not mention Apple silicon; the cause of the M1 Ultra slowness is open; `glymph batch` was not tried on a Mac; scratch on both Studios and on HPC3 is kept (deletion needs a yes).
