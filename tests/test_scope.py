"""The per-cluster gene budget (thinning.scoped_budget): same gene totals as the library budget, placed by cluster."""
import os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from glymph.thinning import gene_budget, scoped_budget, scoped_targets  # noqa: E402


def _library(seed=0, n_cells=400, G=60, K=5):
    t = torch.Generator().manual_seed(seed)
    r = torch.randint(0, n_cells, (20000,), generator=t)
    g = torch.randint(0, G, (20000,), generator=t)
    key = torch.unique(r * G + g)
    r, g = key // G, key % G
    cluster = torch.randint(0, K, (n_cells,), generator=t)
    v = torch.poisson(torch.full((key.numel(),), 2.0), generator=t) + 1.0
    p = torch.rand(key.numel(), generator=t) * 0.6
    return r, g, cluster[r], v, p, n_cells, G, K


def test_scoped_targets_add_up_to_the_gene_target():
    r, g, k, v, p, n, G, K = _library()
    w = v * p
    t = scoped_targets(g, k, w, G, K).view(K, G)
    gene = torch.round(torch.zeros(G, dtype=torch.float64).index_add(0, g, w.double()))
    assert torch.equal(t.sum(0), gene)
    e = torch.zeros(K * G, dtype=torch.float64).index_add(0, k * G + g, w.double()).view(K, G)
    assert bool(((t - e).abs() <= 1.0).all())  # every cluster within one count of its own expected removal


def test_scoped_budget_keeps_gene_totals_and_cluster_shares():
    r, g, k, v, p, n, G, K = _library(1)
    tot = lambda m, idx, size: torch.zeros(size, dtype=torch.float64).index_add(0, idx, m.double())
    lib = gene_budget(g, v, p, G)
    for cell_totals in (False, True):
        m = scoped_budget(g, k, r, v, p, G, K, n, cell_totals=cell_totals)
        assert bool((m >= 0).all()) and bool((m <= v).all()) and torch.equal(m, torch.round(m))
        assert torch.equal(tot(m, g, G), tot(lib, g, G))  # the gene's library total is the one of gene_budget
        e = tot(v * p, k * G + g, K * G)
        assert bool(((tot(m, k * G + g, K * G) - e).abs() <= 1.0).all())


def test_expressing_cluster_gives_up_its_own_background():
    # One gene. Cluster 0 does not express it: 200 cells with 1 count, all background (p = 0.9, expected 180).
    # Cluster 1 expresses it: 200 cells with 50 counts, of which 4% are background (expected 400).
    v = torch.cat([torch.ones(200), torch.full((200,), 50.0)])
    p = torch.cat([torch.full((200,), 0.9), torch.full((200,), 0.04)])
    g = torch.zeros(400, dtype=torch.long); r = torch.arange(400); k = torch.cat([torch.zeros(200), torch.ones(200)]).long()
    lib = gene_budget(g, v, p, 1)
    sc = scoped_budget(g, k, r, v, p, 1, 2, 400, cell_totals=False)
    assert float(lib.sum()) == float(sc.sum()) == 580.0
    assert float(lib[:200].sum()) == 200.0 and float(lib[200:].sum()) == 380.0   # the library budget empties the silent cluster first
    assert float(sc[:200].sum()) == 180.0 and float(sc[200:].sum()) == 400.0     # each cluster gives up what it holds
