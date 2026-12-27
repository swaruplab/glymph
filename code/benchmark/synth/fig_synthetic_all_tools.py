"""fig_synthetic_all_tools.py <dir with <set>_all.tsv, <set>_ceil.tsv, params.tsv> <glymph tool name> <out prefix>

Draft of the synthetic benchmark figure: every tool on three synthetic grounds.
  a  error per cell, one dot per library, median as a bar
  b  background removed over true background (log axis, 1 = right)
  c  the two regimes: removed over true against the share of the background at the empty-droplet level.
     Hollow markers: the tool returned more than 1,000 empty droplets as cells (CellBender at automatic settings).
     Where that happens and a guided CellBender run exists (tool `cellbender_guided`: the number of cells and of
     droplets given), panels a, b and d use the guided run, and panel c shows both.
  d  removal by gene class (genes binned by their true background counts), with the oracle as the ceiling
DecontX (bg) is DecontX with the empty partitions given as its background.
Sets: v2b (blood libraries only; the cortex truth of that set is flawed), v3 (plate-based source), cbsim (CellBender's simulator).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d0, GL, out = sys.argv[1], sys.argv[2], sys.argv[3]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
NAMES = {GL: "Glymph", "cellbender": "CellBender", "soupx": "SoupX", "decontx": "DecontX", "decontx_bg": "DecontX (bg)", "scar": "scAR"}
GROUNDS = [("v2b", "Blood, droplet source\n(21 libraries)"), ("v3", "Cortex nuclei, plate-based source\n(24 libraries)"), ("cbsim", "CellBender's simulator\n(16 libraries)")]
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

par = pd.read_csv(f"{d0}/params.tsv", sep="\t").set_index("library")[["constant_share"]].astype(float)
S, FAILED, GUIDED = {}, [], []
for s, _ in GROUNDS:
    t = pd.read_csv(f"{d0}/{s}_all.tsv", sep="\t"); t = t[t.tool != "tool"]
    for c in ("ratio", "err", "empties_returned"): t[c] = t[c].astype(float)
    if s == "v2b": t = t[t.library.str.startswith("pbmc")]
    auto = t[(t.tool == "cellbender") & (t.empties_returned > 1000)]   # CellBender took the empty droplets for cells
    g = t[(t.tool == "cellbender_guided") & t.library.isin(auto.library)]
    FAILED.append(auto); GUIDED.append(g)
    t = t[~((t.tool == "cellbender") & t.library.isin(g.library))]
    t = pd.concat([t, g.assign(tool="cellbender")])
    S[s] = t[t.tool.isin(NAMES)]
FAILED, GUIDED = pd.concat(FAILED), pd.concat(GUIDED)
print("CellBender at automatic settings took empty droplets for cells:", sorted(FAILED.library), "| guided run used for:", sorted(GUIDED.library))

fig = plt.figure(figsize=(12.5, 9.2))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.25], hspace=0.62, wspace=0.62, left=0.09, right=0.955, top=0.93, bottom=0.07)


def strip(ax, t, col, log=False, ref=None):
    med = t.groupby("tool")[col].median()
    order = med.reindex([k for k in NAMES if k in med.index])
    order = order.sort_values(ascending=False) if col == "err" else order.iloc[(np.log(order) if log else order).abs().argsort()[::-1]]
    rng = np.random.default_rng(0)
    for i, tool in enumerate(order.index):
        v = t[t.tool == tool][col].values; c = BLUE if tool == GL else GREY
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=13, color=c, alpha=0.75 if tool == GL else 0.55, linewidth=0, zorder=3)
        ax.plot([order[tool]] * 2, [i - 0.32, i + 0.32], color=c if tool == GL else INK, lw=2, zorder=4, solid_capstyle="round")
        ax.text(1.01, i, f"{order[tool]:.3f}" if col == "err" else f"{order[tool]:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[k] for k in order.index])
    for lab, tool in zip(ax.get_yticklabels(), order.index):
        if tool == GL: lab.set_fontweight("bold")
    if log: ax.set_xscale("log")
    if ref is not None: ax.axvline(ref, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)


for j, (s, title) in enumerate(GROUNDS):
    ax = fig.add_subplot(gs[0, j]); strip(ax, S[s], "err"); ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=8)
    ax.set_xlabel("Error per cell (lower is better)")
    ax = fig.add_subplot(gs[1, j]); strip(ax, S[s], "ratio", log=True, ref=1.0)
    ax.set_xlabel("Background removed / true background (1 = right)")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10"]); ax.set_xlim(0.04, 20); ax.minorticks_off()

# c: the two regimes
ax = fig.add_subplot(gs[2, 0:2])
allt = pd.concat(S.values()).join(par, on="library")
for tool, c, m in (("cellbender", ORANGE, "s"), (GL, BLUE, "o")):
    t = allt[allt.tool == tool]; bad = t.empties_returned > 1000   # automatic run with no guided run to replace it
    if tool == "cellbender": t = t[~t.library.isin(GUIDED.library)]; bad = t.empties_returned > 1000
    ax.scatter(100 * t.constant_share[~bad], t.ratio[~bad], s=30, color=c, marker=m, edgecolor="white", linewidth=0.8, zorder=3 if tool == GL else 2, label=NAMES[tool])
    if tool == "cellbender" and len(FAILED):
        f, g = FAILED.join(par, on="library"), GUIDED.join(par, on="library")
        ax.scatter(100 * f.constant_share, f.ratio, s=30, facecolor="white", marker=m, edgecolor=c, linewidth=1.2, zorder=2, label="CellBender, automatic: empty droplets taken for cells")
        if len(g): ax.scatter(100 * g.constant_share, g.ratio, s=30, color=c, marker=m, edgecolor=INK, linewidth=1.0, zorder=2, label="CellBender, cell and droplet numbers given")
ax.plot([0, 100], [0, 1], color=ORANGE, lw=1, ls=(0, (3, 3)), zorder=1); ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
ax.text(52, 0.44, "removes only the part at\nthe empty-droplet level", color=INK2, fontsize=8, ha="left", va="top")
ax.set_ylim(0, 2.6); ax.set_xlim(-2, 102)
ax.set_xlabel("Share of the true background that sits at the empty-droplet level (%)"); ax.set_ylabel("Background removed / true background")
ax.grid(color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, loc="upper right", fontsize=8.5, handletextpad=0.3)
ax.set_title(f"Two regimes of background, {allt.library.nunique()} libraries", fontsize=9.5, color=INK, loc="left", pad=8)

# d: by gene class, with the oracle as the ceiling (plate-based set)
ax = fig.add_subplot(gs[2, 2])
c = pd.read_csv(f"{d0}/v3_ceil.tsv", sep="\t"); c = c[c.tool != "tool"]; c["ars_m"] = c.ars_m.astype(float)
gl = set(GUIDED.library) & set(c[c.tool == "cellbender_guided"].library)
c = pd.concat([c[~((c.tool == "cellbender") & c.library.isin(gl))], c[(c.tool == "cellbender_guided") & c.library.isin(gl)].assign(tool="cellbender")])
bins = ["1-4", "5-19", "20-99", "100+"]
m = c[c.genes_bg.isin(bins)].groupby(["tool", "genes_bg"]).ars_m.mean().unstack()[bins]
ends = []
for tool, col, ls, lw in (("oracle", INK2, (0, (3, 3)), 1.2), (GL, BLUE, "-", 2), ("soupx", AQUA, "-", 2), ("decontx_bg", YELLOW, "-", 2), ("cellbender", ORANGE, "-", 2)):
    if tool not in m.index: continue
    ax.plot(range(4), m.loc[tool].values, color=col, lw=lw, ls=ls, marker="o", ms=5 if tool != "oracle" else 0, mec="white", mew=0.8, zorder=3)
    ends.append([m.loc[tool].values[-1], "Oracle" if tool == "oracle" else NAMES[tool]])
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)): ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.065)
for y, lab in ends: ax.text(3.12, y, lab, va="center", ha="left", fontsize=8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(bins); ax.set_xlim(-0.2, 4.9); ax.set_ylim(0, 1.05)
ax.set_xlabel("True background counts of the gene"); ax.set_ylabel("Background removed, every gene equal")
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.set_title("By gene class, plate-based set", fontsize=9.5, color=INK, loc="left", pad=8)

for lab, (x, y) in zip("abcd", ((0.012, 0.955), (0.012, 0.655), (0.012, 0.345), (0.675, 0.345))):
    fig.text(x, y, lab, fontsize=13, fontweight="bold", color=INK)
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
print("wrote", out)
