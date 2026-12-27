"""Group means of one confirmation run: python show_ars_bench.py <run folder>. Held-out mixtures are listed here by name."""
import sys, pandas as pd
R = sys.argv[1].rstrip("/") + "/"
held = "hgmm_20k_5pv2_HT hgmm_10k_5p_gemx hgmm_10k_3p_chromX hgmm_5k_3p_multiplex hgmm_1k_3p_LT hgmm_10k_v3_DI hgmm_1k_v2 xeno_noHSC_1 xeno_noHSC_2 xeno_noHSC_3 xeno_HSC_2 bd_hgmm_mix2".split()
a = pd.read_csv(R + "scores_ars_ers.tsv", sep="\t")
for n, d in (("held out", a[a.library.isin(held)]), ("all", a)):
    print(n, d.library.nunique(), "\n", d.groupby("tool")[["ARS", "ERS", "ARS_pooled_counts", "ERS_pooled_counts"]].mean().round(4).to_string())
s = pd.read_csv(R + "scores_species.tsv", sep="\t"); s = s[s.tool != "raw"]
c = ["cross_species_removed", "own_retained", "contam_rmsle_measured"]
for n, d in (("held out", s[s.dataset.isin(held)]), ("all", s)):
    print(n, d.dataset.nunique(), "\n", d.groupby("tool")[c].mean().round(4).to_string())
k = pd.read_csv(R + "scores_kidney.tsv", sep="\t"); print(k[k.tool != "raw"].groupby("tool")[["contam_rmsle", "removed_over_truth"]].mean().round(4).to_string())
g = pd.read_csv(R + "scores_generic.tsv", sep="\t").pivot(index="dataset", columns="tool", values="removed_pct"); g["d"] = g.glymph - g.glymph_rc3
print(g[g.d.abs() > 0.3].round(2).to_string())
p = a.pivot(index="library", columns="tool", values=["ARS", "ERS"]); print(p.to_string())
