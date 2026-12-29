#!/usr/bin/env python3
"""NOTE: since 0.5.0 the pages in docs/ are edited by hand. This script built the 0.4.0rc2 pages; do not run it on the current docs.

Write the website's pages (docs/*.md) from the benchmark tables, so the site cannot drift from them.

    python3 code/deck/make_deck_figures.py dark  runs/<run> reports/site_figures
    python3 code/deck/make_deck_figures.py light runs/<run> reports/site_figures
    python3 code/site/build_site.py
    mkdocs build            # or: mkdocs gh-deploy --force

Numbers come from reports/site_figures/numbers.json (written by make_deck_figures.py for the run named below), from that
run's score tables, and from two of its run reports. Tools are named by role in the tables; versions.json in the run folder
says which versions they are. Figures are copied per colour scheme; the pages show the one that matches the reader's.

The site has its own figure folder because the deck (reports/deck_figures, reports/Glymph_overview_dark.pptx) is rebuilt
less often: on 2026-12-12 the site moved to 0.4.0rc2 while the deck still describes 0.3.2.
"""
import json
import os
import shutil

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN_ID = "20261118-2355_glymph-040rc2-bench"
RUN = os.path.join(ROOT, "runs", RUN_ID)
FIGS = os.path.join(ROOT, "reports", "site_figures")
DOCS = os.path.join(ROOT, "docs")
N = json.load(open(os.path.join(FIGS, "numbers.json")))
VERS = json.load(open(os.path.join(RUN, "versions.json")))
assert N["glymph_version"] == VERS["glymph"], "reports/site_figures/numbers.json was not built from this run"
for theme in ("dark", "light"):
    src, dst = os.path.join(FIGS, theme), os.path.join(DOCS, "assets", "figures", theme)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(dst):  # a figure this run does not have must not stay behind from an older one
        if f.endswith(".png"):
            os.remove(os.path.join(dst, f))
    for f in sorted(os.listdir(src)):
        if f.endswith(".png"):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def dur(s):
    s = float(s)
    if s >= 3600:
        return f"{int(s // 3600)} h {int(round(s % 3600 / 60))} min"
    return f"{s / 60:.0f} min" if s >= 120 else f"{s:.0f} s"


def fig(name, alt, cap, depth=""):
    return (f'<div class="gl-fig" markdown>\n![{alt}]({depth}assets/figures/dark/{name}.png#only-dark)\n'
            f'![{alt}]({depth}assets/figures/light/{name}.png#only-light)\n</div>\n<p class="gl-cap">{cap}</p>\n')


def stats(items):
    return '<div class="gl-stats">\n' + "\n".join(f'<div class="gl-stat"><b>{b}</b><span>{s}</span></div>' for b, s in items) + "\n</div>\n"


def cards(items):
    return '<div class="gl-cards">\n' + "\n".join(f'<div class="gl-card"><h3>{h}</h3><p>{p}</p></div>' for h, p in items) + "\n</div>\n"


def take(text):
    return f'<p class="gl-take"><b>TAKE-HOME</b>{text}</p>\n'


def write(name, text):
    assert "—" not in text, f"em dash in {name}"
    open(os.path.join(DOCS, name), "w").write(text)
    print("wrote docs/" + name)


sx = round(N["speedup_median"])
GV, CV, PV = N["glymph_version"], N["cellbender_version"], N.get("glymph_prev_version")
SV = N.get("scale_glymph_version", GV)  # the Glymph version of the scaling test, which is not repeated for every version
LABEL = {"glymph": f"Glymph {GV}", "glymph_rep2": f"Glymph {GV}, second run", "glymph_032": "Glymph 0.3.2", "glymph_031": "Glymph 0.3.1",
         "cellbender": f"CellBender {CV}", "cellbender032": "CellBender 0.3.2", "scar": "scAR", "soupx": "SoupX",
         "decontx_bg": "DecontX + background", "decontx": "DecontX"}
LABEL = {t: v for t, v in LABEL.items() if not (t in ("glymph_032", "glymph_031") and v == f"Glymph {GV}")}
summ = pd.read_csv(os.path.join(RUN, "summary.tsv"), sep="\t")
sp = pd.read_csv(os.path.join(RUN, "scores_species.tsv"), sep="\t")
st = pd.read_csv(os.path.join(RUN, "stripped_cells.tsv"), sep="\t")
TOOLS = sorted({"decontx" if t == "decontx_bg" else t for t in sp.tool.unique() if t in ("glymph", "cellbender", "scar", "soupx", "decontx", "decontx_bg")})
GROUP_OF = {"t1_holdout": "cell-line mixtures, other (10x)", "t1_tuning": "cell-line mixtures, tuning (10x)", "t3_rhapsody": "BD Rhapsody",
            "t4_parse": "Parse Evercode", "t2_xeno": "xenograft skin (10x)", "t1_nuclei": "nuclei mixture (10x)"}
sp["group"] = sp.tier.map(GROUP_OF)
GNAME = {"cell-line mixtures, other (10x)": "10x cell-line mixtures", "cell-line mixtures, tuning (10x)": "10x cell-line mixtures used for tuning",
         "BD Rhapsody": "BD Rhapsody mixtures", "Parse Evercode": "Parse Evercode mixtures", "xenograft skin (10x)": "Xenograft skin",
         "nuclei mixture (10x)": "Nuclei mixture"}
# per-cell error and rank agreement against the species split measured inside cells, where the run scored it (0.4.0 on)
MEAS = N.get("species_truth") == "measured"
ERR, RANK = ("contam_rmsle_measured", "contam_kendall_measured") if MEAS else ("contam_rmsle", "contam_kendall")


def species_table(scope, groups):
    """One row per group and tool, from the per-library scores; the removal column is checked against summary.tsv."""
    out = ["| Group | Tool | Libraries | Cross-species removed | Own counts kept | Per-cell error | Rank agreement | Adds counts |", "|---|---|---|---|---|---|---|---|"]
    t = sp if scope == "all" else sp[sp.development == scope]
    ref = summ[(summ.scores == "species") & (summ.libraries == scope)]
    for g in groups:
        for tool in LABEL:
            r = t[(t.group == g) & (t.tool == tool)]
            if not len(r):
                continue
            want = ref[(ref.group == g) & (ref.tool == tool)].iloc[0]
            assert int(want.n) == len(r) and abs(float(want.cross_species_removed) - r.cross_species_removed.mean()) < 1e-4, (scope, g, tool)
            out.append(f"| {GNAME[g]} | {LABEL[tool]} | {len(r)} | {pct(r.cross_species_removed.mean())} | {pct(r.own_retained.mean(), 2)} | "
                       f"{r[ERR].mean():.3f} | {r[RANK].mean():.2f} | {'yes' if r.n_above_raw.sum() > 0 else 'no'} |")
    return "\n".join(out) + "\n"


def report(lib):
    return json.load(open(os.path.join(RUN, lib + ".report.json")))


def removed(lib, tool):
    return float(sp[(sp.dataset == lib) & (sp.tool == tool)].cross_species_removed.iloc[0])


# ---------------------------------------------------------------- facts read from the run
FPR = report("kidney_nuc2")["config"]["fpr"]  # the default false-positive budget of this version
FPR_TXT = f"{100 * FPR:g}%"
kn = report("kidney_nuc2")["swap_calibration"]["per_cell"]["0"]
K_CONST, K_DEPTH = kn["kappa"], kn["kappa_depth"]  # measured: constant and depth-proportional background of kidney nuclei
K_TRUE = (0.55, 0.47)  # the same two amounts from genotypes (runs/20261116-2010_glymph-datasets/decisions.tsv, 2026-11-16 21:08)
NOEST = [lib for lib in sorted(sp.dataset.unique()) if os.path.exists(os.path.join(RUN, lib + ".report.json"))
         and not report(lib)["swap_calibration"]["applied"]]  # mixtures for which the silent-gene measurement found no signal
sg = st[st.tool == "glymph"].sort_values("cells_stripped_far_beyond_truth", ascending=False)
STRIP_LIB, STRIP_LIB_N, STRIP_LIB_CELLS = sg.dataset.iloc[0], int(sg.cells_stripped_far_beyond_truth.iloc[0]), int(sg.cells.iloc[0])
gen = summ[(summ.scores == "generic") & (summ.libraries == "all") & (summ.group == "Parse Evercode")].set_index("tool")
PARSE_G, PARSE_C = float(gen.loc["glymph", "marker_kept_on"]), float(gen.loc["cellbender", "marker_kept_on"])
N_HELD = int(sp[sp.development == "held out"].dataset.nunique())

# A check on in-house data that is not in this repository: 12 lanes of mouse brain nuclei on BD Rhapsody, each lane a pool of
# male and female mice, run with 0.4.0rc2 on 2026-12-12. Xist counts in nuclei of male mice and Y-linked counts in nuclei of
# female mice are foreign there. Medians over the 12 lanes. Only what the check says about Glymph is on the site.
INHOUSE = dict(lanes=12, foreign_xist=0.87, foreign_y=0.80, removed_over_estimate=1.4, own_low=5, own_high=9, gpu_low=22, gpu_high=23, gpu_cells=90000)
NUCLEI_LIMIT = (f"On {INHOUSE['lanes']} lanes of mouse brain nuclei (in-house data, not public yet) every lane pools male and female mice, so "
                f"Xist counts in nuclei of male mice and Y-gene counts in nuclei of female mice are foreign. Glymph {GV} removes "
                f"{pct(INHOUSE['foreign_xist'], 0)} and {pct(INHOUSE['foreign_y'], 0)} of those foreign counts (medians over the lanes). "
                f"But in total it removes about {INHOUSE['removed_over_estimate']} times the background that those genes indicate, and "
                f"{INHOUSE['own_low']} to {INHOUSE['own_high']} points too much of the nuclei's own sex-specific counts. The cause is not known yet.")
THRESHOLD_LIMIT = (f"On one of those {INHOUSE['lanes']} lanes the automatic threshold took a peak of barcodes near 11 counts for the plateau "
                   "of empty wells and returned most barcodes as cells. `--expected-cells` gave the correct threshold there. Look at the "
                   "rank plot (`--plot`) and at the cell count in the report.")
GPU_LIMIT = (f"The output step peaked at {INHOUSE['gpu_low']} to {INHOUSE['gpu_high']} GB of GPU memory on a lane with about "
             f"{INHOUSE['gpu_cells']:,} called nuclei, and one run failed on a 24 GB card. It finished on a card with more memory.")

# ---------------------------------------------------------------- home
write("index.md", f"""---
hide:
  - navigation
  - toc
---

<p class="gl-kicker">Swarup Lab · UCI MIND</p>

# Glymph

<p class="gl-lede">Ambient RNA removal for single-cell and single-nucleus RNA-seq that measures the background instead of inferring it.</p>

[Quickstart](quickstart.md){{ .md-button .md-button--primary }}
[The benchmark](benchmark.md){{ .md-button }}
[Slides (version 0.3.2)](https://github.com/swaruplab/glymph/blob/main/reports/Glymph_overview_dark.pdf){{ .md-button }}
[Code on GitHub](https://github.com/swaruplab/glymph){{ .md-button }}

**Version {GV}** is a release candidate. Read the [known limits](faq.md) before you use it on your own data: on brain nuclei it removes too much.

{stats([(f"{sx}×", "faster per library than CellBender, on the same GPU"),
        (f"{N['err_wins']} of {N['err_total']}", "libraries with truth where Glymph is more accurate per cell"),
        ("3", "platforms: 10x Chromium, BD Rhapsody, Parse Evercode"),
        ("0", "counts added: the output is whole numbers, never above the raw count")])}

## The idea in one paragraph

Every droplet, well or split-pool barcode carries RNA its cell did not make. Existing deep-learning removers infer how much from a
likelihood and priors, and the likelihood cannot pin that amount down. Glymph measures it. A gene that a cell type does not express
is a **silent gene** there: it should read zero, so every count it shows is background. Each library contains thousands of these
internal negative controls. Glymph reads the background off them, per library and per cell, holds it fixed, and lets a small
autoencoder separate expression from background.

{cards([("Measured, not inferred", "The amount of background comes from silent genes, checked against species and genotype truth."),
        ("Fast", f"A median of {dur(N['time_g_median'])} per library on one GPU, against {dur(N['time_c_median'])} for CellBender {CV}."),
        ("Three platforms", "Droplets, microwells and split-pool barcoding, with no vendor cell calls needed."),
        ("Whole counts", "Integers in, integers out. No entry is ever higher than it was.")])}

{fig("percell_error", "Per-cell error of Glymph against CellBender, one point per library",
     "Per-cell error of the estimated background fraction, one point per library with truth. Points under the dashed line are libraries where Glymph is more accurate.")}

## Install

```bash
git clone https://github.com/swaruplab/glymph.git
cd glymph
pip install -e .
glymph run --input raw_feature_bc_matrix.h5 --output sample.h5ad
```

Glymph needs PyTorch and runs on one CUDA GPU; it also runs on CPU. See the [quickstart](quickstart.md).

{take("Measure the background. Do not infer it.")}
""")

# ---------------------------------------------------------------- the idea
write("idea.md", f"""# The idea

<p class="gl-kicker">The gap, and what Glymph does about it</p>

## Every count has three possible sources

A count in the matrix can come from the cell in the partition, from free RNA in the suspension that every partition captures
(**ambient RNA**), or from a molecule that changed barcode during amplification (**swapped reads**). Only the first is biology.
Background is not a rare artifact: published estimates are 3 to 35% of a cell's counts in mouse kidney, with medians of 17% and
35% in nuclei from frozen tissue (Janssen et al. 2023, Genome Biology).

## What was missing

{cards([("Speed", f"The standard tool trains a new model on every library. In our benchmark its median was {dur(N['time_c_median'])} per library on one A30 GPU, and {dur(N['scale_c_160k_s'])} for 160,000 cells."),
        ("A measured amount", f"A flexible model can explain background as expression and fit the data just as well, so priors decide the amount. CellBender removed {pct(N['all_c_ratio'], 0)} of the expected same-species background across {N['all_n']} mixtures."),
        ("More than one platform", "One plateau of empty droplets and one ambient profile per run is a 10x premise. BD Rhapsody and Parse Evercode fall outside it."),
        ("Intact counts", "The faster alternatives return fractional counts or, in one case, counts higher than the raw data.")])}

## Silent genes are built-in negative controls

A gene that a cell type does not express should read zero in those cells. Whatever it does read is background. This is the same
logic as reads of another species in a mixture, or of another genotype in a pooled sample, but it needs no special experiment.

Glymph clusters the cells on principal components of their counts, finds for every cluster the genes whose counts are no more
than background alone explains, and uses the counts on those genes as the measurement. No labels and no marker lists are involved.

## Three amounts, each read off the data

| Amount | What it is |
|---|---|
| Ambient, per partition | A constant amount, in units of what an empty partition holds |
| Ambient, with depth | Ambient RNA that grows with the depth of the cell; nuclei carry it |
| Swapped reads | Proportional to depth, with the average profile of the pool |

In mouse kidney nuclei pooled from three strains, genotypes give the true background of every nucleus. In one library it is a
constant of {K_TRUE[0]} empty-partition levels plus {K_TRUE[1]} per unit of depth. Glymph {GV} measures {K_CONST:.2f} plus
{K_DEPTH:.2f} there from silent genes alone: the same shape. Over the five kidney libraries the total it removes is
{N['kid_g_rot']:.2f} times the true background on average.

## Then every cell gets its own amount

Background is not one number per library. Each cell's own counts on its cluster's silent genes say whether it carries more or
less than the trend, and it gets its own multiplier, shrunk toward the trend when its evidence is thin. The same silent genes
constrain the model: it may not explain counts on them as expression.

One guard goes with that constraint. A cell with far more counts on those genes than background explains is held to it only if the
counts follow the measured background profile and are at most a fifth of the cell. Otherwise the cell expresses those genes
itself, as a rare cell type or a doublet would: it is left alone and flagged.

{take("Every library carries thousands of negative controls. Glymph reads the background off them.")}
""")

# ---------------------------------------------------------------- architecture
write("architecture.md", f"""# Architecture

<p class="gl-kicker">A small autoencoder, calibrated by measurement</p>

## The pipeline

| Step | What happens |
|---|---|
| 1. Read | The whole matrix: cells and empty partitions |
| 2. Priors | Empty level, cell threshold and ambient profile from the depth distribution; a plateau mode for droplets, a knee mode where there is no plateau |
| 3. Train | The autoencoder with its count mixture |
| 4. Measure | Cluster the cells on principal components of the counts, find silent genes, measure the three amounts and a multiplier per cell |
| 5. Refit | Train again briefly with the amounts fixed and silent genes excluded from expression |
| 6. Thin | Remove whole counts, gene by gene, from the entries where background is most probable |

Step 4 is the new part. Everything runs on one GPU, with the library held there as a sparse matrix. The clusters of step 4 do
not depend on the trained model, so two runs of the same code measure the same amounts.

## The model

A variational autoencoder built from fully connected layers. The encoder maps a barcode's counts to a low-dimensional embedding;
the decoder turns the embedding into the cell's own expression profile. The expected counts are

- the cell's own profile, from the decoder,
- plus the ambient profile of its unit, times the measured amount,
- plus the average cell profile of its pool, times the swapped fraction,

with a multinomial likelihood over the genes that have counts. The model is small on purpose: the difficulty is the amount of
background, not the capacity of the network.

## The output rule

For every gene, the number of counts to remove is the expected background of that gene summed over cells. They are taken from the
entries where background is most probable. A false-positive budget ({FPR_TXT} by default) lets a gene give up a little more than
expected, and is the one dial that trades removal against counts kept. The result is an integer matrix in which no entry exceeds
the raw count.

## Three platforms

Platform structure enters as two labels per barcode.

| Platform | Unit (shares ambient RNA) | Pool (amplified together) | Priors from |
|---|---|---|---|
| 10x Chromium | the library | the library | the plateau of empty droplets |
| BD Rhapsody | the cartridge | the cartridge | the knee of the depth distribution, or a plateau of empty wells where the data show one |
| Parse Evercode | the first-round well | the sublibrary | the knee, per sublibrary |

Without vendor cell calls, Glymph's cell count on a BD Rhapsody spleen library is 8,061; the vendor pipeline calls 8,061. The
automatic threshold can also fail: see the [known limits](faq.md).

{take("A small model is enough once the amount of background is no longer its job.")}
""")

# ---------------------------------------------------------------- benchmark
conf = ["cell-line mixtures, other (10x)", "BD Rhapsody", "xenograft skin (10x)"]
allg = ["cell-line mixtures, other (10x)", "cell-line mixtures, tuning (10x)", "BD Rhapsody", "Parse Evercode", "xenograft skin (10x)", "nuclei mixture (10x)"]
kid = summ[summ.scores == "kidney"].set_index("tool")
krows = "\n".join(f"| {LABEL[t]} | {kid.loc[t, 'contam_rmsle']:.3f} | {kid.loc[t, 'contam_kendall']:.2f} | {kid.loc[t, 'removed_over_truth']:.2f} | "
                  f"{pct(kid.loc[t, 'marker_removed_nonpt'], 0)} | {pct(kid.loc[t, 'marker_kept_pt'], 0)} |" for t in LABEL if t in kid.index)
others = ", ".join(LABEL[t] for t in ("cellbender", "scar", "soupx", "decontx", "decontx_bg") if (sp.tool == t).any())
prev_note = f" and Glymph {PV}" if PV else ""
truth_note = ("For the mixtures, a cell's true same-species background is its cross-species counts scaled by the species split of the "
              "background. Here that split is measured inside cells (human RNA in mouse cells against mouse RNA in human cells). The "
              "older extrapolation from the empty partitions is off by up to 2.5 times on some libraries; the tables in the repository "
              "hold both versions.") if MEAS else ""
tradeoff = (f"""## Removal against counts kept

{fig("tradeoff_by_platform", "Removal against counts kept, by platform", "Each line follows a tool's false-positive budget; the ring marks its default. Gold is Glymph, blue is CellBender.")}
""" if N.get("has_tradeoff") else "## Removal and counts kept\n")
noest_txt = "".join(f"- **No estimate on one clean library.** On `{lib}` the silent-gene measurement finds no signal and Glymph falls back to its "
                    f"learned values: {pct(removed(lib, 'glymph'), 0)} of cross-species counts removed against {pct(removed(lib, 'cellbender'), 0)} for CellBender.\n"
                    for lib in NOEST)
write("benchmark.md", f"""# Benchmark

<p class="gl-kicker">54 libraries, three platforms, {len(TOOLS)} tools, measured truth</p>

{stats([("54", "libraries"), ("3", "platforms"), (str(len(TOOLS)), "tools, same GPU model"), (str(N_HELD), "mixtures never used in development")])}

Every tool was run on every library, and every score comes from a truth that does not depend on any tool:

- **27 human and mouse mixtures** (cell lines on 10x, BD Rhapsody and Parse, a nuclei mixture, six xenografts). Every count of the other species is background.
- **5 mouse kidney libraries** pooled from three strains, where genotypes give the background of every cell (Janssen et al. 2023).
- **8 Parse libraries** with one tissue per well, and **14 libraries without truth**, scored on count integrity and marker leakage.

Glymph {GV} is at its default false-positive budget ({FPR_TXT}), CellBender {CV} at its default (1%). Glymph {GV} was run twice
with the same code: the two runs differ by a median of {N['rep_gap_median']} points of cross-species removal, and by at most
{N['rep_gap_max']} points (`{N['rep_gap_max_lib']}`). The outputs of {others}{prev_note} come from earlier runs of this
benchmark on the same libraries and were scored again with the same scripts. Genes that collect reads aligned to the wrong genome,
such as ribosomal RNA on mouse Gm42418, are masked for every tool by a rule that uses raw counts only.

## Speed

{fig("speed_per_library", "Wall time per library for each tool", f"Wall time per library on one A30 GPU (SoupX and DecontX on four CPU cores). Lines are medians over 54 libraries.", "")}

Glymph's median is {dur(N['time_g_median'])} per library and CellBender's {dur(N['time_c_median'])}; the median ratio across
libraries is {sx}. The whole benchmark took Glymph {N['time_g_hours']} GPU-hours and CellBender {N['time_c_hours']}.

{fig("scaling", "Wall time against library size", f"One 20,000-cell library copied one to eight times, on one A30 with 24 GB. Time and memory only, never accuracy. Measured with Glymph {SV}{'' if SV == GV else f'; not repeated for {GV}'}.")}

At 160,000 cells Glymph {SV} takes {dur(N.get('scale_g_160k_s', 0))} with {N.get('scale_g_160k_ram', 0):.0f} GB of memory; CellBender {CV} takes
{dur(N['scale_c_160k_s'])} with {N['scale_c_160k_ram']:.0f} GB.

## Per-cell accuracy

{fig("percell_error", "Per-cell error, Glymph against CellBender", "One point per library with truth. Lower is better; points under the dashed line are libraries where Glymph is more accurate.")}

Glymph has the lower per-cell error on {N['err_wins']} of {N['err_total']} libraries with truth and the higher rank agreement on {N['rank_wins']}.
{truth_note}

{tradeoff}
### Libraries never used in development

{N_HELD} mixtures were never used to choose anything in Glymph. They are the test.

{species_table("held out", conf)}

### All mixtures

{species_table("all", allg)}

## Tissue with genotype truth

Five mouse kidney libraries. Glymph was developed on these, so this is a check and not a test. The two tools are level here.

| Tool | Per-cell error | Rank agreement | Removed / true background | Tubule markers removed from other cell types | Tubule markers kept in tubule cells |
|---|---|---|---|---|---|
{krows}

## Cells that lose more than their background

{fig("stripped_cells", "Cells stripped far beyond their background, per tool", f"Cells that lost more than 10% of their counts when that is more than three times their true background plus three points, over {N['strip_libs']} mixtures and {N['strip_cells']:,} cells with a species truth.")}

Glymph {GV} strips {N['strip_g']} cells this way, CellBender {CV} {N['strip_c']:,}, scAR {N['strip_scar']:,}. Of Glymph's {N['strip_g']},
{STRIP_LIB_N} are on one xenograft library (`{STRIP_LIB}`). {f"Glymph {PV} stripped {N['strip_g1']} in all, so this is a fault that {GV} added on that library." if PV else ""}

## Where Glymph does not win yet

{noest_txt}- **Cells stripped on one xenograft.** On `{STRIP_LIB}`, {STRIP_LIB_N} of {STRIP_LIB_CELLS:,} cells lose far more than their true background.
- **Parse sublibraries.** The sublibraries of a Parse bone marrow experiment disagree about sixfold on the background level.
- **Dirty cells on BD Rhapsody.** About 150 cells of a cell-line mixture that carry 5 to 16% of the other species keep it.
- **Kidney tissue.** With genotype truth the two tools are level (per-cell error {N['kid_g_err']:.3f} against {N['kid_c_err']:.3f}).
  Glymph is not ahead there by the margin seen on mixtures.
- **Own counts kept.** CellBender keeps slightly more of the cells' own counts ({pct(N['conf_c_kept'])} against {pct(N['conf_g_kept'])}
  on the {N_HELD} libraries never seen). Part of that is same-species background it leaves in. On Parse tissue Glymph keeps
  {pct(PARSE_G)} of cluster-specific marker counts in their own cluster, CellBender {pct(PARSE_C)}.
- **Brain nuclei, outside this benchmark.** {NUCLEI_LIMIT}

The full tables, one row per library and tool, are in the repository under `runs/{RUN_ID}/`.
""")

# ---------------------------------------------------------------- quickstart
write("quickstart.md", f"""# Quickstart

## Install

```bash
git clone https://github.com/swaruplab/glymph.git
cd glymph
pip install -e .
```

Requirements: Python 3.10 or newer, PyTorch 2.2 or newer, numpy, scipy, pandas, h5py, anndata. One CUDA GPU is recommended;
a typical library takes one to four minutes there. Glymph also runs on CPU. This is version {GV}, a release candidate:
read the [known limits](faq.md) first.

## Run one library

```bash
glymph run --input raw_feature_bc_matrix.h5 --output sample.h5ad --plot sample.rank.png
```

The input must be the **raw** matrix with every barcode, not the filtered one: Glymph needs the empty partitions.

Inputs it reads: 10x `.h5`, MEX folders (Cell Ranger, STARsolo, BD Rhapsody), BD Rhapsody tables, Parse split-pipe folders,
and `.h5ad`.

After a run, look at the rank plot and at the cell count in `sample.report.json`. If the threshold is wrong, run again with
`--expected-cells`.

## Run many libraries on several GPUs

```bash
glymph batch --manifest libs.tsv --outdir out --devices cuda:0,cuda:1,cuda:2,cuda:3
```

One library per GPU at a time.

## Platform structure

For split-pool data, pass an `.h5ad` whose `obs` says which barcodes share ambient RNA and which were amplified together:

```bash
glymph run --input parse_sublibrary.h5ad --output clean.h5ad --unit-key unit --pool-key pool
```

## What comes out

| Where | What |
|---|---|
| `X` | cleaned integer counts for called cells |
| `layers["raw"]` | the input counts |
| `obs["glymph_background_fraction"]` | the share of each cell's counts removed |
| `obs["glymph_cell_probability"]` | probability that the barcode holds a cell |
| `obs["glymph_doublet_like"]` | cells left alone because they express their cluster's silent genes themselves (a rare cell type or a doublet) |
| `obs["glymph_background_match"]`, `obs["glymph_silent_share"]` | for every cell that was examined: how closely its counts on those genes follow the background profile, and their share of the cell |
| `obsm["X_glymph"]` | the embedding |
| `sample.report.json` | timings, thresholds, the measured amounts and their diagnostics |

## Options worth knowing

| Option | Default | Meaning |
|---|---|---|
| `--fpr` | {FPR:g} | False-positive budget: trades removal against counts kept |
| `--expected-cells` | none | The number of cells you expect; sets the cell threshold where the automatic one fails |
| `--cell-calls` | none | A file with the vendor's called barcodes, used as weak labels |
| `--doublet-match` | 0.5 | A cell with a large excess on its cluster's silent genes is left alone when those counts match the background profile less than this |
| `--doublet-share-max` | 0.2 | ... or when they are more than this share of the cell |
| `--spare-doublets` | off | Leave every such cell alone, whatever its profile |
| `--no-silent-broad` | | Use only genes abundant enough to test one by one |
| `--calib-seeds` | 3 | Clusterings tried for the measurement; the middle estimate is kept |
| `--splice` | off | Nuclei: use `layers["unspliced"]` of an `.h5ad` input as a second negative control |
| `--device` | auto | `cuda:0`, `cpu`, ... |
""")

# ---------------------------------------------------------------- faq
write("faq.md", f"""# Limits and FAQ

Glymph {GV} is a release candidate. These are its known limits and open faults.

## Known limits

- **Brain nuclei: too much is removed.** {NUCLEI_LIMIT}
- **The automatic cell threshold can fail.** {THRESHOLD_LIMIT}
- **GPU memory on large lanes.** {GPU_LIMIT}
{"".join(f"- **A very clean library can give no estimate.** With little background, few genes can be tested as silent. On one clean xenograft library (`{lib}`) the measurement finds no signal; Glymph then falls back to its learned values and removes less ({pct(removed(lib, 'glymph'), 0)} of cross-species counts against {pct(removed(lib, 'cellbender'), 0)} for CellBender). The report says which happened (`swap_calibration`)." + chr(10) for lib in NOEST)}- **Cells stripped on one library.** On one xenograft library {STRIP_LIB_N} of {STRIP_LIB_CELLS:,} cells lose far more than their true
  background ({N['strip_g']} of {N['strip_cells']:,} over all {N['strip_libs']} mixtures).
- **Parse sublibraries.** The sublibraries of a Parse bone marrow experiment disagree about sixfold on the background level.
- **Dirty cells on BD Rhapsody.** About 150 cells of a cell-line mixture that carry 5 to 16% of the other species keep it.
- **Tissue.** On mouse kidney with genotype truth Glymph is level with CellBender {CV}, not ahead of it.
- **A single homogeneous population** has no silent genes. Glymph then keeps the empty-partition level and its learned swapped fraction.
- **It needs the empty partitions.** A matrix of called cells only cannot be run.
- **Rare cell types and doublets.** A cell that sits in a cluster of another kind has many counts on that cluster's silent genes.
  Glymph leaves such a cell alone when those counts do not follow the background profile or are more than a fifth of the cell, and
  flags it (`glymph_doublet_like`); it is still cleaned at the ordinary level. A flagged cell is a rare cell type or a doublet:
  look at it before discarding it. A subtler subtype, with less than a fifth of its counts on such genes, can still lose them.

## Do two runs give the same result?

Nearly. The clusters used for the measurement are built on principal components of the counts, so they are the same in every run.
Across the benchmark two runs differ by a median of {N['rep_gap_median']} points of cross-species removal, and by at most {N['rep_gap_max']}.

## Does it need cell type labels or marker lists?

No. Clusters come from principal components of the counts.

## Does it change counts upward?

Never. The output is the input minus whole counts.

## Which budget should I use?

The default ({FPR_TXT}). A larger `--fpr` removes more and keeps fewer of the cells' own counts.

## How was it tested?

On 54 libraries from three platforms against CellBender, scAR, SoupX and DecontX, with species, genotype and tissue truth.
{N_HELD} libraries were never used in development. See the [benchmark](benchmark.md).

## What is the licence?

MIT. See `LICENSE` in the repository.

## Why "Glymph"?

After the glymphatic system, which clears waste from the brain.
""")
