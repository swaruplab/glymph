"""Integer output by thinning the observed counts.

Each nonzero entry x has a posterior background share p (from the mixture rates), so
the number of background counts in it is Binomial(x, p). Every estimator below removes
between 0 and x counts from an entry and never adds any, so the denoised matrix is
bounded by the raw matrix by construction.

Estimators
  gene      (default since 0.1.0) per gene, remove round(sum over cells of the expected
            background counts) and give them to the entries where background is most
            probable. See gene_budget below. Gene totals match the model's expectation;
            within a gene the removal goes first to cells where the gene is otherwise
            silent, which is where a background count is most likely to be sitting.
  budget    per barcode, remove round(sum of expected background counts) and
            give them to entries by largest-remainder apportionment. Deterministic,
            integer, and matches each barcode's expected background total. Remainders
            of large native entries compete with single background counts, so on real
            mixtures it left about a third of the known background in (the v0 default).
  sample    one binomial draw per entry. Unbiased per gene and per cell, but random.
  map       per-entry posterior mode, floor((x + 1) * p).
  expected  x * p, not integer. For diagnostics only.

strength scales p before the estimator (1.0 = the model's own estimate).
"""

from __future__ import annotations

import torch

from .sparse import f64_device


def _sum64(n: int, index, w):
    """Float64 sum of w per index. On Apple's GPU, which has no float64, the sum is made on the CPU."""
    dev = f64_device(w.device)
    return torch.zeros(n, device=dev, dtype=torch.float64).index_add(0, index.to(dev), w.to(dev).double())


def _count_sum(n: int, index, c):
    """Sum of the whole counts c per index, exact: float64, or int64 on Apple's GPU."""
    if c.device.type == "mps":
        return torch.zeros(n, device=c.device, dtype=torch.int64).index_add(0, index, c.to(torch.int64))
    return torch.zeros(n, device=c.device, dtype=torch.float64).index_add(0, index, c.double())


def _whole(t, device):
    """A float64 target, ready to compare with _count_sum on `device`.

    On Apple's GPU the sums are int64, and a whole number is above t exactly when it is above floor(t),
    so the target goes there as floor(t) and every comparison gives the same answer as in float64.
    """
    if device.type == "mps":
        return torch.floor(t).to(torch.int64).to(device)
    return t


def _free(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def apportion(r, v, share, n_rows: int, mode: str = "budget", strength: float = 1.0):
    p = (share * strength).clamp(0.0, 1.0)
    expected = v * p
    if mode == "expected":
        return expected
    if mode == "sample":
        dev = v.device
        cpu = dev.type == "mps"  # torch.binomial is not implemented on MPS
        m = torch.binomial(v.cpu() if cpu else v, p.cpu() if cpu else p)
        return m.to(dev)
    if mode == "map":
        return torch.minimum(torch.floor((v + 1.0) * p), v)
    if mode != "budget":
        raise ValueError(mode)

    base = torch.floor(expected)
    frac = expected - base
    zeros = torch.zeros(n_rows, device=v.device, dtype=v.dtype)
    deficit = torch.round(zeros.index_add(0, r, expected)) - zeros.index_add(0, r, base)
    # Order entries by barcode, and within a barcode by descending remainder.
    by_frac = torch.argsort(frac, descending=True)
    order = by_frac[torch.argsort(r[by_frac], stable=True)]
    r_sorted = r[order]
    counts = torch.bincount(r, minlength=n_rows)
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(r.numel(), device=v.device) - first[r_sorted]
    take = (rank < deficit[r_sorted]) & (frac[order] > 0)
    extra = torch.zeros_like(v)
    extra[order[take]] = 1.0
    return torch.minimum(base + extra, v)


def _allowance(g, v, p, n_genes: int, fpr: float, cap):
    """Per-entry false-positive allowance: fpr of the entry's native counts, scaled per gene so that a gene's
    allowance never exceeds cap times its expected background (cap None: no limit)."""
    extra = fpr * v * (1.0 - p)
    if cap is None or fpr <= 0:
        return extra
    bg = _sum64(n_genes, g, v * p)
    ex = _sum64(n_genes, g, extra)
    factor = torch.where(ex > 0, (cap * bg / ex.clamp_min(1e-12)).clamp(max=1.0), torch.ones_like(ex))
    return extra * factor.to(extra.dtype).to(extra.device)[g]


def _limited(g, w, n_genes: int, limit):
    """Per-entry expected removal w, scaled down in the genes whose sum exceeds limit (None: no limit).

    limit[g] is the most background the called cells can hold of gene g, from the calibrated ambient amounts and
    the background profile (api._gene_limit). For a rare gene the posterior cannot do this by itself: the decoder
    underestimates what is seen a handful of times, so those counts look like background, and up to 0.4.0rc3 genes
    with 1 to 3 counts lost 10 to 13% of them where the background accounts for 1 to 3% (2026-12-26).
    """
    if limit is None:
        return w
    s = _sum64(n_genes, g, w)
    f = torch.where(s > 0, (limit.to(s.device).to(s.dtype) / s.clamp_min(1e-12)).clamp(max=1.0), torch.ones_like(s))
    return w * f.to(w.dtype).to(w.device)[g]


def gene_budget(g, v, share, n_genes: int, strength: float = 1.0, fpr: float = 0.0, iters: int = 44, cap=None, limit=None, target=None):
    """Per-gene background budget, allocated to the most probable entries.

    g, v, share: gene index, count and posterior background share of every nonzero entry of
    the called cells. For each gene the number of counts removed is
    R_g = round(sum over cells of v * p). Which entries give them up is the allocation that
    maximises the posterior probability: if the background count in an entry is
    Binomial(v, p), the gain from removing one more count from an entry that has already
    given c is ((v - c) / (c + 1)) * p / (1 - p), which falls as c grows. Taking counts in
    order of that gain until the gene's budget is spent is a water-filling: with threshold t,

        c(t) = min(v, floor((v + 1) * o / (o + t))),   o = p / (1 - p)

    and t is found per gene by bisection so that the total meets R_g. Counts left over after
    the bisection (entries tied at the threshold) go one per entry in order of gain. The
    result is integer, never exceeds v, and reproduces each gene's expected background total.
    This is the same objective as CellBender's knapsack output step, solved in closed form
    plus a bisection instead of a solver.

    fpr adds a false-positive budget, as CellBender's --fpr does (its default is 0.01): each
    gene's budget becomes R_g = round(sum of v * p + fpr * sum of v * (1 - p)), that is, up to
    a share fpr of the gene's native counts may be removed on top of the expected background.
    The extra counts are taken the same way, from the entries where background is most
    probable, so they go first to single counts in cells that barely express the gene. Use 0
    to remove exactly the expected background.

    cap limits that allowance to a share of the gene's expected background. A share of native
    counts is small beside the background of a dirty library and large beside that of a clean
    one: at 1% background, an allowance of 0.4% of native counts is 40% more than the
    background itself (xenograft skin, 2026-11-17: twice the expected same-species background
    removed). With cap = 0.2 a gene never gives up more than 1.2 times its expected background,
    and a gene with no expected background gives up nothing.

    target, when given, is the whole number of counts each gene gives up (float64, as _sum64 returns it); fpr, cap
    and limit are then not used. scoped_budget uses it with one "gene" per cluster and gene.
    """
    p = (share * strength).clamp(1e-6, 1.0 - 1e-6)  # float32-safe: 1 - 1e-9 would round to 1 and give infinite odds
    o = p / (1.0 - p)
    if target is None:
        target = torch.round(_sum64(n_genes, g, _limited(g, v * p + _allowance(g, v, p, n_genes, fpr, cap), n_genes, limit)))
    target = _whole(target, v.device)
    lo = torch.full((n_genes,), -40.0, device=v.device)  # log t: everything removed
    hi = torch.full((n_genes,), 40.0, device=v.device)  # log t: nothing removed
    vp1 = v + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = torch.minimum(torch.floor(vp1 * o / (o + torch.exp(mid)[g])), v)
        over = _count_sum(n_genes, g, c) > target
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    c = torch.minimum(torch.floor(vp1 * o / (o + torch.exp(hi)[g])), v)
    deficit = target - _count_sum(n_genes, g, c)
    gain = torch.where(c < v, (v - c) / (c + 1.0) * o, torch.full_like(v, -1.0))
    by_gain = torch.argsort(gain, descending=True)
    order = by_gain[torch.argsort(g[by_gain], stable=True)]
    g_sorted = g[order]
    counts = torch.bincount(g, minlength=n_genes)
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(g.numel(), device=v.device) - first[g_sorted]
    take = (rank < deficit[g_sorted]) & (gain[order] > 0)
    extra = torch.zeros_like(v)
    extra[order[take]] = 1.0
    return torch.minimum(c + extra, v)


def gene_budget_blocked(g, v, share, n_genes: int, strength: float = 1.0, fpr: float = 0.0, max_entries: int = 20_000_000, cap=None, limit=None):
    """gene_budget over blocks of genes, so peak memory does not grow with the library.

    Each gene's budget is independent of every other gene's, so the allocation can be done for a
    few thousand genes at a time. A library of 2 million barcodes (Parse, 300 million entries)
    ran out of memory on a 24 GB card in the single-pass version; the result is identical.
    If a block still does not fit, it is done on the CPU.
    """
    if g.numel() <= max_entries:
        return gene_budget(g, v, share, n_genes, strength, fpr, cap=cap, limit=limit)
    counts = torch.bincount(g, minlength=n_genes)
    edges, acc, start = [0], 0, 0
    for j, n in enumerate(counts.tolist()):
        if acc > 0 and acc + n > max_entries:
            edges.append(j)
            acc = 0
        acc += n
    edges.append(n_genes)
    out = torch.zeros_like(v)
    for g0, g1 in zip(edges[:-1], edges[1:]):
        idx = torch.nonzero((g >= g0) & (g < g1), as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        lim = None if limit is None else limit[g0:g1]
        try:
            out[idx] = gene_budget(g[idx] - g0, v[idx], share[idx], g1 - g0, strength, fpr, cap=cap, limit=lim)
        except torch.OutOfMemoryError:
            _free(v.device)
            out[idx] = gene_budget((g[idx] - g0).cpu(), v[idx].cpu(), share[idx].cpu(), g1 - g0, strength, fpr, cap=cap, limit=lim).to(v.device)
        del idx
    return out


def gene_cell_budget(g, r, v, share, n_genes: int, n_cells: int, strength: float = 1.0, fpr: float = 0.0,
                     outer: int = 3, iters: int = 40, cap=None, limit=None, target=None, w=None):
    """Gene budget that also keeps each cell's own background total.

    gene_budget fixes how many counts each gene gives up across the library and takes them from
    the entries where background is most probable. Those are mostly in shallow cells, so the
    per-cell totals drift: on the kidney truth set shallow cells lost 1.0 to 1.2 times their
    background and deep cells 0.5 to 0.7 times, although the posterior put about the same number
    of background counts in each. Here every entry's odds are scaled by a factor per cell as well
    as a threshold per gene,

        c = min(v, floor((v + 1) * sigmoid(logit(p) + a_cell - b_gene)))

    and the two sets of factors are found in turn by bisection so that each gene meets its budget
    and each cell its expected background (counts with the same false-positive allowance). The
    last pass is over genes, so gene totals are exact as in gene_budget (ties broken by gain) and
    cell totals are met to within a few counts. Integer, never above v.
    """
    p = (share * strength).clamp(1e-6, 1.0 - 1e-6)
    logit = torch.log(p) - torch.log1p(-p)
    if w is None:
        w = _limited(g, v * p + _allowance(g, v, p, n_genes, fpr, cap), n_genes, limit)  # allowance capped per gene, see gene_budget
    target_g = _whole(torch.round(_sum64(n_genes, g, w)) if target is None else target, v.device)  # target, w: see scoped_budget
    target_c = _whole(_sum64(n_cells, r, w), v.device)
    a = torch.zeros(n_cells, device=v.device)
    b = torch.zeros(n_genes, device=v.device)
    vp1 = v + 1.0

    def counts(a_, b_):
        return torch.minimum(torch.floor(vp1 * torch.sigmoid(logit + a_[r] - b_[g])), v)

    def gene_pass():
        lo = torch.full((n_genes,), -40.0, device=v.device)  # everything removed
        hi = torch.full((n_genes,), 40.0, device=v.device)  # nothing removed
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            over = _count_sum(n_genes, g, counts(a, mid)) > target_g
            lo = torch.where(over, mid, lo)
            hi = torch.where(over, hi, mid)
        return hi

    def cell_pass():
        lo = torch.full((n_cells,), -40.0, device=v.device)  # nothing removed
        hi = torch.full((n_cells,), 40.0, device=v.device)  # everything removed
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            over = _count_sum(n_cells, r, counts(mid, b)) > target_c
            hi = torch.where(over, mid, hi)
            lo = torch.where(over, lo, mid)
        return lo

    b = gene_pass()
    for _ in range(outer):
        a = cell_pass().clamp(-8.0, 8.0)  # a cell's factor may tilt the odds, not override them
        b = gene_pass()
    c = counts(a, b)
    deficit = target_g - _count_sum(n_genes, g, c)
    odds = torch.exp((logit + a[r] - b[g]).clamp(-30.0, 30.0))
    gain = torch.where(c < v, (v - c) / (c + 1.0) * odds, torch.full_like(v, -1.0))
    by_gain = torch.argsort(gain, descending=True)
    order = by_gain[torch.argsort(g[by_gain], stable=True)]
    g_sorted = g[order]
    n_per = torch.bincount(g, minlength=n_genes)
    first = torch.cumsum(n_per, 0) - n_per
    rank = torch.arange(g.numel(), device=v.device) - first[g_sorted]
    take = (rank < deficit[g_sorted]) & (gain[order] > 0)
    extra = torch.zeros_like(v)
    extra[order[take]] = 1.0
    return torch.minimum(c + extra, v)


def scoped_targets(g, k, w, n_genes: int, n_scopes: int):
    """Whole-count targets for every (scope, gene), which add up to each gene's own whole-count target.

    w is the expected removal of every entry, g its gene and k its scope (the cluster of its cell). A gene's target
    is round(sum of w), as in gene_budget. Each scope first gets the whole part of its own expected removal of the
    gene. The counts still missing go one each to the scopes with the largest remainders. Rounding every scope by
    itself would lose the rare genes: 25 clusters that each expect 0.3 counts would give up none, not 7 or 8.
    Returned in float64 on the device of _sum64, index scope * n_genes + gene.
    """
    comp = k * n_genes + g
    e = _sum64(n_scopes * n_genes, comp, w)
    dev = e.device
    gene_of = torch.arange(n_scopes * n_genes, device=dev) % n_genes
    base = torch.floor(e)
    frac = e - base
    missing = torch.round(_sum64(n_genes, g, w)) - torch.zeros(n_genes, device=dev, dtype=torch.float64).index_add(0, gene_of, base)
    by_frac = torch.argsort(frac, descending=True)
    order = by_frac[torch.argsort(gene_of[by_frac], stable=True)]      # by gene, then by falling remainder
    first = torch.arange(n_genes, device=dev) * n_scopes                # every gene has n_scopes slots
    rank = torch.arange(order.numel(), device=dev) - first[gene_of[order]]
    take = (rank < missing[gene_of[order]]) & (frac[order] > 0)
    base[order[take]] += 1.0
    return base


def scoped_budget(g, k, r, v, share, n_genes: int, n_scopes: int, n_cells: int, strength: float = 1.0, fpr: float = 0.0,
                  cap=None, limit=None, cell_totals: bool = True):
    """Gene budget inside every scope (cluster of cells): which cells give up a gene's background counts.

    gene_budget gives a gene one budget for the whole library and takes it from the entries where background is most
    probable. Those entries are in the cell types that do not express the gene. A cell type that does express it
    holds its share of the gene's background too, and keeps nearly all of it: on semi-synthetic libraries with a
    recorded truth, that choice of cells cost more of the gene-equal removal score than the amount removed did
    (0.36 against 0.16 on blood cells, 0.19 against 0.10 on cortex nuclei, 2026-12-26; the library-wide rule of
    CellBender lost 0.38 the same way). Here every cluster gives up its own expected background of the gene, and
    inside the cluster the counts come from the entries where background is most probable. The gene's library total
    is the same as with gene_budget, and so are fpr, cap and limit, which act on the gene as a whole.
    k: cluster of each entry's cell. cell_totals: also keep each cell's expected background (gene_cell_budget).
    """
    p = (share * strength).clamp(1e-6, 1.0 - 1e-6)
    w = _limited(g, v * p + _allowance(g, v, p, n_genes, fpr, cap), n_genes, limit)
    target = scoped_targets(g, k, w, n_genes, n_scopes)
    comp = k * n_genes + g
    if cell_totals:
        return gene_cell_budget(comp, r, v, share, n_scopes * n_genes, n_cells, strength, target=target, w=w)
    return gene_budget(comp, v, share, n_scopes * n_genes, strength, target=target)
