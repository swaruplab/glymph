"""Cell and background thresholds from the depth distribution alone."""
import numpy as np
import scipy.sparse as sp

from glymph.background import estimate_priors, hazard_dips, higher_peak


def _library(low_tail, empties, cells, seed=0, genes=200, empty=(300, 0.2), cell=(4000, 0.5)):
    """Counts with a tail near 10, empty partitions near 300 and cells near 4,000 counts."""
    rng = np.random.default_rng(seed)
    depth = np.concatenate([rng.lognormal(np.log(10), 0.35, low_tail), rng.lognormal(np.log(empty[0]), empty[1], empties), rng.lognormal(np.log(cell[0]), cell[1], cells)])
    soup, types = rng.dirichlet(np.ones(genes)), rng.dirichlet(np.ones(genes) * 0.2, 5)
    lab = np.r_[np.full(low_tail + empties, -1), rng.integers(0, 5, cells)]
    X = np.vstack([rng.multinomial(int(d), soup if k < 0 else 0.1 * soup + 0.9 * types[k]) for d, k in zip(depth, lab)])
    return sp.csr_matrix(X.astype(np.float32))


def test_plateau_below_the_empty_wells_is_not_used():
    d = estimate_priors(_library(60000, 15000, 3000)).diagnostics
    assert d["rejected_plateau"]["P"] < 20 and 200 < d["rejected_plateau"]["higher_peak"] < 420
    assert 400 < d["cell_threshold"] < 2500 and 2700 < d["n_cells_prior"] < 3400
    assert 200 < d["empty_level"] < 420


def test_ordinary_library_keeps_its_plateau():
    d = estimate_priors(_library(3000, 15000, 3000)).diagnostics
    assert d["threshold_method"] == "plateau" and d["rejected_plateau"] is None and d["warnings"] == []
    assert 250 < d["empty_level"] < 350


def test_warning_when_the_barcode_limit_is_reached():
    d = estimate_priors(_library(3000, 5000, 3000), max_barcodes=1000).diagnostics
    assert any("max_barcodes" in w for w in d["warnings"])


def test_no_peak_between_two_edges_that_touch():
    N = np.random.default_rng(0).lognormal(np.log(300), 0.2, 5000)
    assert higher_peak(N, 200.0, 210.0) is None


def test_empty_wells_close_under_the_cells():
    X = _library(60000, 30000, 20000, empty=(420, 0.42), cell=(1900, 0.45))
    N = np.asarray(X.sum(1)).ravel()
    assert not any(600 < g["T"] < 1800 for g in hazard_dips(N, 5.0))  # no gap there: the valley has to show it
    d = estimate_priors(X).diagnostics
    assert 300 < d["empty_level"] < 550 and 600 < d["cell_threshold"] < 1800 and 13000 < d["n_cells_prior"] < 21000


def test_warning_when_the_valley_is_too_shallow_to_act_on():
    d = estimate_priors(_library(60000, 30000, 40000, empty=(420, 0.42), cell=(2100, 0.5))).diagnostics
    assert d["empty_level"] < 20 and any("cell-free" in w for w in d["warnings"])



def _tissue_library(tail, wells, cells, seed=0, genes=300, shape="cut", width=1.6, well=(200, 0.3), cell=(3000, 0.6)):
    """Nuclei from tissue in wells: a tail of barcodes with about ten counts, wells with a bead and no nucleus, nuclei.

    shape "cut": the table is cut at 10 counts and the tail decays above it as a power law.
    shape "broad": the tail is a broad hump around 12 counts.
    """
    rng = np.random.default_rng(seed)
    low = 10.0 * np.exp(rng.exponential(width, tail)) if shape == "cut" else np.maximum(rng.lognormal(np.log(12), width, tail), 5)
    depth = np.concatenate([low, rng.lognormal(np.log(well[0]), well[1], wells), rng.lognormal(np.log(cell[0]), cell[1], cells)])
    soup, types = rng.dirichlet(np.ones(genes)), rng.dirichlet(np.ones(genes) * 0.2, 5)
    X = np.vstack([rng.multinomial(int(d), soup if i < tail + wells else 0.1 * soup + 0.9 * types[rng.integers(0, 5)]) for i, d in enumerate(depth)])
    return sp.csr_matrix(X.astype(np.float32))


def test_head_of_a_tail_is_not_a_plateau():
    """A peak that implies more cells than empty partitions is the head of a tail. The wells above it are the plateau."""
    d = estimate_priors(_tissue_library(60000, 20000, 3000)).diagnostics
    assert d["rejected_plateau"]["P"] < 20 and d["rejected_plateau"]["cells_per_empty"] > 1
    assert 140 < d["empty_level"] < 280 and 400 < d["cell_threshold"] < 1500 and d["n_cells_prior"] < 9000


def test_gap_under_the_empty_wells_is_not_the_cell_threshold():
    """A tail too broad to read as a plateau leaves the gap under the wells. The wells are found from that gap."""
    d = estimate_priors(_tissue_library(150000, 15000, 3000, shape="broad", width=1.0, well=(150, 0.25), cell=(1500, 0.6))).diagnostics
    assert d["threshold_method"] == "plateau" and d["rejected_plateau"]["gap"] < 100
    assert 110 < d["empty_level"] < 200 and 2500 < d["n_cells_prior"] < 3500
