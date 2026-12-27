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
