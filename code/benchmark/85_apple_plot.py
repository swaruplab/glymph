#!/usr/bin/env python3
"""Figure of the Apple silicon benchmark: run time, memory, time by stage, a second Mac, and accuracy against truth.

    python3 code/benchmark/85_apple_plot.py [version, default 1] [output folder]

A version that exists is not overwritten (a revision gets the next number), unless its name starts with "draft".

Reads, in runs/20261212-1539_glymph-apple-gpu/apple_bench:
  apple_runs.tsv                        one row per library and configuration (83_apple_collect.py)
  apple_scores.tsv                      species and kidney truth scores of every output
  reports_m1_ultra/<config>/*.report.json   the three runs on the office Mac Studio (M1 Ultra)
Writes, in runs/20261212-1539_glymph-apple-gpu/figures:
  apple_benchmark_v<version>.pdf and .png      the assembled page (183 mm wide, Arial, 8 pt, live text)
  apple_benchmark_v<version>_panels/<letter>.pdf   one vector file per panel
  apple_benchmark_v<version>_values.tsv        every plotted value

What is plotted:
  a  Run time of one library, reading and writing included. Bar: mean of the timing passes of that configuration (two; one
     for the CPU). Filled dot: one timing pass. Open dot: a further run with the same seed that was made for another
     purpose (repeats for the accuracy comparison, diagnostics); these are not in the mean.
  b  Peak memory. A30: peak GPU memory and peak resident memory of the host process, stacked. Mac: the larger of the peak
     memory footprint and the peak resident set (/usr/bin/time -l); CPU and GPU share that memory.
  c  Seconds per stage, summed over the seven libraries, mean of the two timing passes. The A30 timing passes did not time
     the calibration statistics separately: that value is from the one further A30 run per library that did (cuda_s0), and
     the A30's "training, phase 2" is its calibration stage less that value.
  d  bd_hgmm_mix2 on the two Macs (M5 Max: timing passes; M1 Ultra: one run per configuration).
  e  Share of cross-species counts removed, four cell-line mixtures, every scored output.
  f  Removed background over true background (genotype truth), kidney nuclei, every scored output.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

VERSION = sys.argv[1] if len(sys.argv) > 1 else "1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(ROOT, "runs", "20261212-1539_glymph-apple-gpu")
BENCH = os.path.join(RUN, "apple_bench")
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(RUN, "figures")
STEM = os.path.join(OUT, f"apple_benchmark_v{VERSION}")
if os.path.exists(STEM + ".pdf") and not VERSION.startswith("draft"):
    sys.exit(f"{STEM}.pdf exists: a revision gets a new version number")
os.makedirs(STEM + "_panels", exist_ok=True)

MM = 1 / 25.4
PT = 8  # the one text size of the figure
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# One colour and one marker per backend, in every panel. The three hues are the first three slots of the validated
# palette (all pairs pass for colour-vision deficiency); the reference GPU is neutral grey.
COL = {"a30": "#6f6f6f", "mlx": "#257de0", "mps": "#f47230", "cpu": "#00b894"}
HOST = "#b9b9b9"  # host memory of the A30 runs, a tint of the A30 grey
MARK = {"a30": "o", "mlx": "s", "mps": "^", "cpu": "D"}
NAME = {"a30": "NVIDIA A30, CUDA", "mlx": "M5 Max GPU, MLX training", "mps": "M5 Max GPU, PyTorch only", "cpu": "M5 Max CPU"}
SHORT = {"a30": "A30", "mlx": "MLX", "mps": "PyTorch", "cpu": "CPU"}
ORDER = ["a30", "mlx", "mps", "cpu"]
LIBS = [("bd_hgmm_mix2", "BD Rhapsody", "BD"), ("parse_igvf_BVLA", "Parse", ""), ("kidney_nuc2", "10x nuclei", ""),
        ("hgmm_10k_v3", "10x 3′ v3", "v3"), ("hgmm_10k_5p_gemx", "10x 5′ GEM-X", "GEM-X"),
        ("hgmm_20k_v31_HT", "10x 3′ v3.1 HT", "HT"), ("parse_bm_hfd", "Parse, 8 sublibraries", "")]
TIMING = {"cuda", "cuda_rep2", "apple_mlx", "apple_mlx_rep2", "apple_mps", "apple_mps_rep2", "apple_cpu"}
OTHER_SEED = {"cuda_s1", "cuda_s2"}

plt.rcParams.update({"font.family": "Arial", "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT, "xtick.labelsize": PT,
                     "ytick.labelsize": PT, "legend.fontsize": PT, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "hatch.linewidth": 0.5})


# ---------------------------------------------------------------- tables
def backend(device, train_backend):
    if str(device).startswith("cuda"):
        return "a30"
    if device == "cpu":
        return "cpu"
    return "mlx" if train_backend == "mlx" else "mps"


runs = pd.read_csv(os.path.join(BENCH, "apple_runs.tsv"), sep="\t")
runs["backend"] = [backend(d, t) for d, t in zip(runs.device, runs.train_backend)]
runs["role"] = np.where(runs.tool.isin(TIMING), "timing", np.where(runs.tool.isin(OTHER_SEED), "other_seed", "further"))
mac = runs.backend != "a30"
runs["mem_gb"] = np.where(mac, runs[["peak_rss_gb", "peak_footprint_gb"]].max(axis=1), runs.peak_gpu_mem_gb + runs.peak_rss_gb)
timing = runs[runs.role == "timing"]
assert set(timing.dataset) == {lib for lib, _, _ in LIBS} and timing.groupby(["dataset", "backend"]).size().isin([1, 2]).all()
scores = pd.read_csv(os.path.join(BENCH, "apple_scores.tsv"), sep="\t")
scores = scores[scores.tool != "raw"].merge(runs[["dataset", "tool", "backend", "role"]], on=["dataset", "tool"], how="left", validate="one_to_one")
assert scores.backend.notna().all()

m1 = []
for path in sorted(glob.glob(os.path.join(BENCH, "reports_m1_ultra", "*", "bd_hgmm_mix2.report.json"))):
    r = json.load(open(path))
    assert "M1 Ultra" in r["gpu"] or r["device"] == "cpu", r["gpu"]
    m1.append({"machine": "M1 Ultra", "backend": backend(r["device"], r.get("train_backend", "torch")), "total_s": r["timings"]["total_s"]})
m1 = pd.DataFrame(m1)
assert sorted(m1.backend) == ["cpu", "mlx", "mps"], m1
VALUES = []  # every plotted value: panel, library, backend, kind, value


def note(panel, library, be, kind, value):
    VALUES.append({"panel": panel, "library": library, "configuration": NAME.get(be, be), "kind": kind, "value": round(float(value), 4)})


# ---------------------------------------------------------------- panels
def letter(ax, char, title, dx=0.0):
    """Panel letter (bold, lowercase) and a short title, on one line above the axes."""
    for text, shift, weight in ((char, 0.0, "bold"), (title, 9.0, "normal")):
        ax.annotate(text, xy=(dx, 1.0), xycoords="axes fraction", xytext=(shift, 7.0), textcoords="offset points", fontsize=PT, fontweight=weight,
                    va="bottom", ha="left")


def rows():
    """y position of each (library, backend) bar of panels a and b, and the centre of each library group."""
    y, pos, centre = 0.0, {}, {}
    for lib, _, _ in LIBS:
        have = [b for b in ORDER if ((timing.dataset == lib) & (timing.backend == b)).any()]
        for b in have:
            pos[(lib, b)] = y
            y += 1.0
        centre[lib] = y - 0.5 - len(have) / 2
        y += 0.9
    return pos, centre, y - 0.9


def dots(ax, values, where, role, horizontal=True, size=2.9):
    filled = role == "timing"
    xs, ys = (values, [where] * len(values)) if horizontal else ([where] * len(values), values)
    ax.plot(xs, ys, ls="", marker="o", ms=size, mfc=INK if filled else "white", mec="white" if filled else INK,
            mew=0.4 if filled else 0.7, zorder=5 if filled else 4, clip_on=False)


def panel_a(ax):
    pos, centre, top = rows()
    for (lib, b), y in pos.items():
        t = runs[(runs.dataset == lib) & (runs.backend == b)]
        mean = t[t.role == "timing"].total_s.mean()
        ax.barh(y, mean, height=0.8, color=COL[b], zorder=2)
        dots(ax, t[t.role == "further"].total_s.values, y, "further")
        dots(ax, t[t.role == "timing"].total_s.values, y, "timing")
        note("a", lib, b, "run time, mean of the timing passes (s)", mean)
        for role in ("timing", "further"):
            for v in t[t.role == role].total_s:
                note("a", lib, b, f"run time, one {role} run (s)", v)
    for lib, platform, _ in LIBS:
        cells = timing[timing.dataset == lib].n_cells.mean()
        ax.text(-0.025, centre[lib], lib, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=PT)
        ax.text(-0.025, centre[lib] + 0.12, f"{platform}, {cells / 1000:.0f}k cells", transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=PT, color=INK2)
    ax.set_ylim(top - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_xlim(0, 840)
    ax.set_xticks(range(0, 801, 100))
    ax.set_xlabel("Run time (s)")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], ls="", marker=MARK[b], ms=6.2, color=COL[b], mec="white", mew=0.5, label=NAME[b]) for b in ORDER]  # bars and markers
    handles += [Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK, mec="white", mew=0.4, label="Timing pass"),
                Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK, mew=0.7, label="Further run, same seed")]
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 1 - 20.1 / (top + 1.0)), handlelength=1.1, handletextpad=0.4,
              labelspacing=0.35, borderaxespad=0.0)
    return pos, top


def panel_b(ax, pos, top):
    for (lib, b), y in pos.items():
        t = timing[(timing.dataset == lib) & (timing.backend == b)]
        if b == "a30":
            gpu, host = t.peak_gpu_mem_gb.mean(), t.peak_rss_gb.mean()  # the host figure exists for the first pass only
            ax.barh(y, gpu, height=0.8, color=COL[b], zorder=2)
            ax.barh(y, host, left=gpu, height=0.8, color=HOST, ec="white", lw=0.6, zorder=2)
            note("b", lib, b, "peak GPU memory (GB)", gpu)
            note("b", lib, b, "peak host memory (GB)", host)
        else:
            ax.barh(y, t.mem_gb.mean(), height=0.8, color=COL[b], zorder=2)
            note("b", lib, b, "peak memory, larger of footprint and resident set (GB)", t.mem_gb.mean())
    ax.set_ylim(top - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_xlim(0, 52)
    ax.set_xticks(range(0, 51, 10))
    ax.set_xlabel("Peak memory (GB)")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(fc=COL["a30"], ec="none", label="A30, GPU"), Patch(fc=HOST, ec="none", label="A30, host")], loc="upper right",
              bbox_to_anchor=(1.0, 1.0), handlelength=1.1, handleheight=0.8, labelspacing=0.35, borderaxespad=0.2)


def panel_c(ax):
    t = timing.assign(train1=timing.train_s, stats=timing.calibrate_stats_s, calib=timing.calibrate_s, out=timing.denoise_s + timing.assemble_s,
                      io=timing.read_s + timing.priors_s + timing.setup_s + timing.write_s)
    per_pass = t.groupby(["backend", "tool"])[["train1", "stats", "calib", "out", "io"]].sum(min_count=7)  # a pass counts with all seven libraries
    s = per_pass.groupby("backend").mean().loc[["a30", "mlx", "mps"]]
    timed = runs[runs.tool == "cuda_s0"]
    assert len(timed) == 7 and timed.calibrate_stats_s.notna().all()
    s.loc["a30", "stats"] = timed.calibrate_stats_s.sum()
    s["train2"] = s.calib - s.stats
    stages = [("train1", "Training, phase 1"), ("train2", "Training, phase 2,\nand posterior passes"), ("stats", "Calibration statistics"),
              ("out", "Output stage"), ("io", "Read, set up, write")]
    for i, (key, _) in enumerate(stages):
        ax.plot([s[key].min(), s[key].max()], [i, i], color=AXIS, lw=1.2, zorder=1, solid_capstyle="round")
        for b in ("a30", "mlx", "mps"):
            ax.plot([s.loc[b, key]], [i], ls="", marker=MARK[b], ms=5.2, color=COL[b], mec="white", mew=0.6, zorder=3)
            note("c", "sum of seven libraries", b, f"{stages[i][1].replace(chr(10), ' ')} (s)", s.loc[b, key])
    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels([label for _, label in stages])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(stages) - 0.45, -0.55)
    ax.set_xlim(0, 840)
    ax.set_xticks(range(0, 801, 200))
    ax.set_xlabel("Time, seven libraries (s)")
    ax.xaxis.grid(True, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)


def panel_d(ax):
    m5 = timing[(timing.dataset == "bd_hgmm_mix2") & (timing.backend != "a30")]
    width, order = 0.26, ["cpu", "mlx", "mps"]
    for g, (machine, table) in enumerate((("M5 Max", m5), ("M1 Ultra", m1))):
        for k, b in enumerate(order):
            v = table[table.backend == b].total_s
            x = g + (k - 1) * width
            ax.bar(x, v.mean(), width=width * 0.86, color=COL[b], zorder=2)
            dots(ax, v.values, x, "timing", horizontal=False)
            note("d", "bd_hgmm_mix2", f"{machine}, {SHORT[b]}", "run time (s)", v.mean())
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["M5 Max", "M1 Ultra"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 2300)
    ax.set_yticks(range(0, 2001, 500))
    ax.set_ylabel("Run time, bd_hgmm_mix2 (s)")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(fc=COL[b], ec="none", label=SHORT[b]) for b in order], loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.1,
              handleheight=0.8, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.2)


def strip(ax, table, column, centre, scale, panel, library, slot=0.2):
    """One marker per scored output: the backends side by side around `centre`, the runs of one backend spread inside its slot."""
    present = [b for b in ORDER if (table.backend == b).any()]
    for k, b in enumerate(present):
        t = table[table.backend == b].sort_values("tool")  # by name, not by value: a spread sorted by value would draw a trend
        x0 = centre + (k - (len(present) - 1) / 2) * slot
        xs = x0 + (np.linspace(-0.5, 0.5, len(t)) * slot * 0.62 if len(t) > 1 else np.zeros(1))
        for x, v, role in zip(xs, t[column] * scale, t.role):
            other = role == "other_seed"
            ax.plot([x], [v], ls="", marker=MARK[b], ms=3.6, mfc="white" if other else COL[b], mec=COL[b] if other else "white",
                    mew=0.8 if other else 0.4, zorder=3 if other else 4)
            note(panel, library, b, f"{column}{', other seed' if other else ''}", v)


def panel_e(ax):
    mixes = [(lib, short) for lib, _, short in LIBS if short]
    for i, (lib, _) in enumerate(mixes):
        strip(ax, scores[scores.dataset == lib], "cross_species_removed", i, 100.0, "e", lib)
    ax.set_xticks(range(len(mixes)))
    ax.set_xticklabels([short for _, short in mixes])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(mixes) - 0.45)
    ax.set_ylim(91, 100)
    ax.set_yticks(range(91, 100, 2))
    ax.set_ylabel("Cross-species counts removed (%)")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=COL["a30"], mew=0.8, label="A30, other seed")], loc="upper right",
              bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0.0)


def panel_f(ax):
    kid = scores[scores.dataset == "kidney_nuc2"]
    present = [b for b in ORDER if (kid.backend == b).any()]
    for i, b in enumerate(present):
        strip(ax, kid[kid.backend == b], "removed_over_truth", i, 1.0, "f", "kidney_nuc2", slot=0.9)
    ax.axhline(1.0, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([SHORT[b] for b in present], rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(present) - 0.4)
    ax.set_ylim(0.88, 1.01)
    ax.set_yticks([0.88, 0.92, 0.96, 1.0])
    ax.set_ylabel("Removed / true background")
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- page
FIG_W, FIG_H = 183 * MM, 168 * MM
fig = plt.figure(figsize=(FIG_W, FIG_H))


def axes(left, bottom, width, height):
    """Axes from a position in mm, measured from the left and the bottom of the page."""
    return fig.add_axes([left * MM / FIG_W, bottom * MM / FIG_H, width * MM / FIG_W, height * MM / FIG_H])


ax_a, ax_b = axes(44, 78, 89, 84), axes(138, 78, 43, 84)
ax_c, ax_d, ax_e, ax_f = axes(33, 11.5, 30, 46), axes(78, 11.5, 26, 46), axes(118, 11.5, 32.5, 46), axes(164.5, 11.5, 17, 46)
pos, top = panel_a(ax_a)
panel_b(ax_b, pos, top)
panel_c(ax_c)
panel_d(ax_d)
panel_e(ax_e)
panel_f(ax_f)
for ax, char, title, dx in ((ax_a, "a", "Run time of one library", -43 / 89), (ax_b, "b", "Peak memory", 0.0),
                            (ax_c, "c", "Time by stage", -32 / 30), (ax_d, "d", "Two Macs", -12.5 / 26),
                            (ax_e, "e", "Cell-line mixtures", -12.5 / 32.5), (ax_f, "f", "Kidney nuclei", -12.5 / 17)):
    letter(ax, char, title, dx)

# ---------------------------------------------------------------- checks and files
fig.canvas.draw()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
small = sorted({(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < PT - 1e-6})
assert not small, f"text below {PT} pt: {small}"
renderer = fig.canvas.get_renderer()
page = Bbox.from_bounds(0, 0, fig.bbox.width, fig.bbox.height)
outside = [t.get_text() for t in texts if not page.contains(*t.get_window_extent(renderer).min) or not page.contains(*t.get_window_extent(renderer).max)]
assert not outside, f"text outside the page: {outside}"
fig.savefig(STEM + ".pdf")
fig.savefig(STEM + ".png", dpi=300)
panels = ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e"), (ax_f, "f"))
boxes = {char: ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()) for ax, char in panels}
for ax, char in panels:  # one file per panel: the same page with the other panels switched off, cut to this panel
    for other, _ in panels:
        other.set_visible(other is ax)
    box = boxes[char]
    box = Bbox.from_extents(box.x0 - 1 * MM, box.y0 - 1 * MM, box.x1 + 1 * MM, box.y1 + 1 * MM)
    fig.savefig(os.path.join(STEM + "_panels", f"{char}.pdf"), bbox_inches=box)
for ax, _ in panels:
    ax.set_visible(True)
pd.DataFrame(VALUES).to_csv(STEM + "_values.tsv", sep="\t", index=False)
print(f"wrote {STEM}.pdf, .png, _panels/ and _values.tsv; {len(texts)} text items, all at {PT} pt or larger; {len(VALUES)} values")
