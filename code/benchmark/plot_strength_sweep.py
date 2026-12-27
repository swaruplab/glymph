"""Strength sweep of Glymph and CellBender on the 12 held-out mixtures: python plot_strength_sweep.py <run folder>"""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1].rstrip("/") + "/"
held = "hgmm_20k_5pv2_HT hgmm_10k_5p_gemx hgmm_10k_3p_chromX hgmm_5k_3p_multiplex hgmm_1k_3p_LT hgmm_10k_v3_DI hgmm_1k_v2 xeno_noHSC_1 xeno_noHSC_2 xeno_noHSC_3 xeno_HSC_2 bd_hgmm_mix2".split()
s = pd.read_csv(R + "strength_sweep_species.tsv", sep="\t"); s = s[s.dataset.isin(held)].groupby("tool").mean(numeric_only=True)
a = pd.read_csv(R + "strength_sweep.tsv", sep="\t"); a = a[a.library.isin(held)].groupby("tool").mean(numeric_only=True)
T = [("Glymph", "#C2872B", ["glymph_0", "glymph_0.003", "glymph_0.01", "glymph_0.02", "glymph_0.05"], 1), ("CellBender", "#3A6FB5", ["cb_0.0", "cb_0.005", "cb_0.01", "cb_0.05", "cb_0.1"], 2)]
plt.rcParams.update({"font.family": "Avenir Next", "font.size": 10, "axes.edgecolor": "#A3AAB5", "text.color": "#16233A", "axes.labelcolor": "#3B4658", "xtick.color": "#6E7887", "ytick.color": "#6E7887", "pdf.fonttype": 42})
P = [(s, "cross_species_removed", "contam_rmsle_measured", "Error per cell", "Foreign molecules removed (%)", "Error per cell (lower is better)", 1),
     (a, "ARS", "ERS", "Every gene weighted equally", "Foreign counts removed, ARS (%)", "Own counts kept, ERS (%)", 100)]
off = {(0, "Glymph"): (0, -16), (0, "CellBender"): (-8, 10), (1, "Glymph"): (8, 6), (1, "CellBender"): (-12, -16)}
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2))
for i, (d, x, y, t, xl, yl, k) in enumerate(P):
    for n, c, o, j in T:
        q = d.loc[o]; ax[i].plot(100 * q[x], k * q[y], "-o", color=c, lw=2, ms=7, mec="white", mew=1.5, label=n, zorder=3)
        ax[i].plot(100 * q[x].iloc[j], k * q[y].iloc[j], "o", ms=13, mfc="none", mec=c, mew=1.6, zorder=4)
        ax[i].annotate(n, (100 * q[x].iloc[j], k * q[y].iloc[j]), xytext=off[(i, n)], textcoords="offset points", ha="right" if n == "CellBender" else "left", fontsize=11)
    ax[i].set(xlabel=xl, ylabel=yl); ax[i].set_title(t, loc="left", fontsize=12, color="#16233A"); ax[i].grid(color="#E4E7EC", lw=0.8); ax[i].set_axisbelow(True); ax[i].spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(0, None); ax[0].legend(frameon=False, loc="upper left")
fig.text(0.01, 0.01, "Means over the 12 human + mouse mixtures not used in development. Each point is one strength setting (Glymph fpr 0 to 0.05, CellBender fpr 0 to 0.1). Ring: default.", fontsize=8, color="#6E7887")
fig.tight_layout(rect=(0, 0.04, 1, 1)); [fig.savefig(R + "strength_sweep." + e, dpi=200) for e in ("png", "pdf")]
