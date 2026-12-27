"""The pull of the constant amount toward the empty-droplet level (kappa_anchor) and the two-pass calibration (0.5.0)."""
import os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from glymph import exclusion  # noqa: E402
from glymph.exclusion import _poisson_plane  # noqa: E402

F = torch.float64


def _plane(depth_sigma, seed=0, n=4000, kappa=1.0, kappa_d=0.5):
    t = torch.Generator().manual_seed(seed)
    a = torch.full((n,), 20.0, dtype=F)
    d = torch.exp(torch.randn(n, generator=t, dtype=F) * depth_sigma)
    Z = torch.stack([a, a * d], dim=1)
    y = torch.poisson(Z @ torch.tensor([kappa, kappa_d], dtype=F), generator=t)
    return y, Z


def _fit(y, Z, anchor=None, start=(0.3, 1.2)):
    lo, hi = torch.tensor([0.1, 0.0], dtype=F), torch.tensor([20.0, 50.0], dtype=F)
    return _poisson_plane(y, Z, torch.ones_like(y), torch.tensor(start, dtype=F), lo, hi, iters=20000, anchor=anchor)


def test_anchor_decides_the_split_where_depth_is_narrow():
    y, Z = _plane(depth_sigma=0.02)
    anchor = (torch.tensor([0.01, 0.0], dtype=F), torch.tensor([1.0, 0.0], dtype=F))
    free, pulled = _fit(y, Z), _fit(y, Z, anchor)
    # the total background is the same with and without the pull; the constant part moves to the empty-droplet level
    assert abs(float((Z @ pulled).sum() / (Z @ free).sum()) - 1.0) < 0.02
    assert abs(float(pulled[0]) - 1.0) < 0.15
    assert abs(float(pulled[0]) - 1.0) < abs(float(free[0]) - 1.0)


def test_weak_anchor_barely_moves_a_split_the_data_fix_and_a_strong_one_does():
    for sigma, kappa, kappa_d in ((0.8, 0.4, 1.0), (0.45, 0.4, 1.0), (0.45, 3.0, 1.0)):
        y, Z = _plane(depth_sigma=sigma, n=5000, kappa=kappa, kappa_d=kappa_d)
        free = _fit(y, Z)
        assert abs(float(free[0]) - kappa) < 0.1 * max(kappa, 1.0)
        weak = _fit(y, Z, (torch.tensor([0.01, 0.0], dtype=F), torch.tensor([1.0, 0.0], dtype=F)))
        strong = _fit(y, Z, (torch.tensor([0.1, 0.0], dtype=F), torch.tensor([1.0, 0.0], dtype=F)))
        assert abs(float(weak[0]) - float(free[0])) < 0.05 * max(kappa, 1.0) + 0.05
        assert abs(float((Z @ weak).sum() / (Z @ free).sum()) - 1.0) < 0.006
        # the reason the default is 0.01 and not 0.1
        assert abs(float(strong[0]) - float(free[0])) > 2.0 * abs(float(weak[0]) - float(free[0]))


def test_two_pass_keeps_the_first_pass_where_the_cluster_reading_applied(monkeypatch):
    calls = []

    def fake(*args, depth_starts=(), kappa_anchor=0.0, **kw):
        calls.append(kappa_anchor)
        if kappa_anchor == 0:
            diag = {"0": {"kappa": 0.7, "kappa_depth": 2.0, "s": 0.01, "envelope": {"applied": True, "spread": 1.8}},
                    "1": {"kappa": 0.2, "kappa_depth": 5.0, "s": 0.01, "envelope": {"applied": False, "spread": 9.0, "reason": "the clusters disagree"}},
                    "2": {"reason": "no silent-gene signal"}}
            return [0.7, 0.2, None], [0.01, 0.01, None], diag, [{"p": "a0"}, {"p": "a1"}, None]
        diag = {"0": {"kappa": 0.9, "kappa_depth": 3.0, "s": 0.01}, "1": {"kappa": 0.95, "kappa_depth": 0.4, "s": 0.02}, "2": {"reason": "no silent-gene signal"}}
        return [0.9, 0.95, None], [0.01, 0.02, None], diag, [{"p": "b0"}, {"p": "b1"}, None]

    monkeypatch.setattr(exclusion, "_silent_budget_retry", fake)
    kappas, swaps, diag, states = exclusion.silent_budget(kappa_anchor=0.01)
    assert calls == [0, 0.01]
    assert kappas == [0.7, 0.95, None] and swaps == [0.01, 0.02, None]
    assert states[0] == {"p": "a0"} and states[1] == {"p": "b1"} and states[2] is None
    assert diag["0"]["anchor"]["used"] is False and diag["1"]["anchor"]["used"] is True
    assert diag["1"]["anchor"]["without"]["kappa"] == 0.2 and diag["1"]["anchor"]["without"]["envelope"]["spread"] == 9.0

    calls.clear()
    kappas, _, diag, _ = exclusion.silent_budget(kappa_anchor=0.0)
    assert calls == [0] and kappas == [0.7, 0.2, None] and "anchor" not in diag["0"]


def test_two_pass_keeps_the_first_pass_where_the_pull_ends_further_from_its_target(monkeypatch):
    # The pull moves the constant amount toward 1.0 and cannot move it away. Pool 0: 1.1 without the pull, 2.1 with
    # it (another clustering seed was kept), so the first pass stays. Pool 1: 0.4 becomes 0.9, the second pass is taken.
    def fake(*args, depth_starts=(), kappa_anchor=0.0, **kw):
        if kappa_anchor == 0:
            return [1.1, 0.4], [0.0, 0.0], {"0": {"kappa": 1.1, "kappa_depth": 2.1, "s": 0.0}, "1": {"kappa": 0.4, "kappa_depth": 3.0, "s": 0.0}}, [{"p": "a0"}, {"p": "a1"}]
        return [2.1, 0.9], [0.0, 0.0], {"0": {"kappa": 2.1, "kappa_depth": 1.2, "s": 0.0}, "1": {"kappa": 0.9, "kappa_depth": 1.0, "s": 0.0}}, [{"p": "b0"}, {"p": "b1"}]

    monkeypatch.setattr(exclusion, "_silent_budget_retry", fake)
    kappas, _, diag, states = exclusion.silent_budget(kappa_anchor=0.01)
    assert kappas == [1.1, 0.9] and states == [{"p": "a0"}, {"p": "b1"}]
    assert diag["0"]["anchor"]["used"] is False and diag["0"]["anchor"]["with"]["kappa"] == 2.1
    assert diag["1"]["anchor"]["used"] is True and diag["1"]["anchor"]["without"]["kappa"] == 0.4
