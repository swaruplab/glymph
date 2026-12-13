"""Checks for Apple silicon: the Apple GPU through PyTorch ("mps") and the MLX training loop.

    python tests/test_apple.py            # prints what it measured
    pytest tests/test_apple.py

Every test is skipped on a machine without an Apple GPU (and the MLX tests without the mlx package).
Like test_smoke.py, this shows the code is wired correctly. It is not evidence of accuracy on real data.
"""

import os
import sys

import types

import numpy as np
import scipy.sparse as sp
import torch

try:
    import pytest
except ImportError:  # run as a script where pytest is not installed: the marks then do nothing
    _keep = lambda *a, **k: (lambda f: f)  # noqa: E731
    pytest = types.SimpleNamespace(mark=types.SimpleNamespace(skipif=_keep, parametrize=_keep))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from glymph import Config, remove_background  # noqa: E402
from glymph.api import pick_train_backend  # noqa: E402
from glymph.background import estimate_priors  # noqa: E402
from glymph.model import GlymphNet  # noqa: E402
from glymph.simulate import simulate  # noqa: E402
from glymph.sparse import DeviceCSR, f64_device  # noqa: E402
from glymph.thinning import gene_budget, gene_cell_budget  # noqa: E402

HAS_MPS = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
try:
    import mlx.core as mx  # noqa: F401

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

needs_mps = pytest.mark.skipif(not HAS_MPS, reason="no Apple GPU")
needs_mlx = pytest.mark.skipif(not (HAS_MPS and HAS_MLX), reason="no Apple GPU or no mlx package")


def test_f64_device():
    assert f64_device("mps").type == "cpu"  # Metal has no float64
    assert f64_device("cpu").type == "cpu"
    assert f64_device("cuda:1") == torch.device("cuda:1")


def test_train_backend_choice():
    assert pick_train_backend("auto", "cpu") == "torch"
    assert pick_train_backend("auto", "cuda:0") == "torch"
    assert pick_train_backend("auto", "mps") == ("mlx" if HAS_MLX else "torch")
    assert pick_train_backend("auto", "mps", likelihood="dirmult") == "torch"  # mlx_fit.py has the multinomial only
    assert pick_train_backend("torch", "mps") == "torch"
    with pytest.raises(ValueError):
        pick_train_backend("jax", "mps")


def _entries(m=200_000, n_genes=300, n_cells=2000):
    g = torch.Generator().manual_seed(0)
    gi = torch.randint(0, n_genes, (m,), generator=g)
    ri = torch.randint(0, n_cells, (m,), generator=g)
    v = torch.poisson(torch.rand(m, generator=g) * 6).clamp_min(1.0)
    v[:200] = 3000.0 + torch.arange(200)  # a few very deep entries
    return gi, ri, v, torch.rand(m, generator=g) ** 3, n_genes, n_cells


@needs_mps
def test_output_stage_on_apple_gpu():
    """The integer sums of the Apple GPU path give every gene the same total as the float64 path."""
    gi, ri, v, share, n_genes, n_cells = _entries()
    for fn in (lambda d: gene_budget(gi.to(d), v.to(d), share.to(d), n_genes, 1.0, 0.003),
               lambda d: gene_budget(gi.to(d), v.to(d), share.to(d), n_genes, 1.0, 0.003, cap=0.2),
               lambda d: gene_cell_budget(gi.to(d), ri.to(d), v.to(d), share.to(d), n_genes, n_cells, 1.0, 0.003)):
        a, b = fn("cpu"), fn("mps").cpu()
        per_gene = lambda m: torch.zeros(n_genes, dtype=torch.float64).index_add(0, gi, m.double())  # noqa: E731
        assert bool((per_gene(a) == per_gene(b)).all())
        assert bool((b == b.round()).all()) and bool((b >= 0).all()) and bool((b <= v).all())
        assert int((a != b).sum()) <= 0.001 * v.numel()  # ties at a threshold can fall to another entry of the gene


def _model_and_library():
    raw, _ = simulate(seed=0)
    X = sp.csr_matrix(raw.X)
    pri = estimate_priors(X, None, None, None, None, None, 5.0, 250_000, seed=0)
    Xa = X[pri.analyzed][:, pri.genes].tocsr()
    Xa.sort_indices()
    csr = DeviceCSR(Xa, torch.device("cpu"))
    torch.manual_seed(0)
    model = GlymphNet(torch.as_tensor(pri.soup), torch.as_tensor(pri.chibar), torch.as_tensor(pri.e_unit), pri.d_loc, pri.d_scale, s_init=0.01, s_max=0.05)
    model.empty_alpha = 7.3
    with torch.no_grad():  # move the zero-initialised heads so that every term of the objective is exercised
        for lin in (model.encoder.y, model.encoder.eps, model.encoder.film):
            lin.weight.normal_(0, 0.02)
    return model, csr, torch.as_tensor(pri.unit), torch.as_tensor(pri.pool), torch.as_tensor(pri.prior_cell_logit)


def mlx_against_torch(calibrated: bool):
    """Same weights, same batch, no sampling: (largest relative ELBO gap, the two losses, worst gradient cosine)."""
    from glymph import mlx_fit as mf

    model, csr, unit, pool, prior = _model_and_library()
    n, G = csr.shape
    if calibrated:  # what api.calibrate_background hands the second phase
        gen = torch.Generator().manual_seed(1)
        model.cell_log_kappa = 0.3 * torch.randn(n, generator=gen)
        model.cell_cluster = torch.randint(0, 7, (n,), generator=gen)
        mask = (torch.rand(7, G, generator=gen) < 0.2).float()
        mask[-1] = 0
        model.silent_mask = mask
        model.log_phi = 0.2 * torch.randn(model.log_chibar.shape, generator=gen)
        model.eps_alpha = 2000.0
    b = torch.randperm(n, generator=torch.Generator().manual_seed(3))[:1024]
    x, nz = csr.dense(b)
    scale = 1.0 / float(csr.data.sum() / n)
    out = model(x, nz, unit[b], pool[b], prior[b], 0.7, sample=False, log_kappa=model.lk(b), cluster=model.sc(b))
    loss = (-out.elbo.mean() - model.global_logprior() / n) * scale
    loss.backward()
    T, F, C = mf.state_from(model, calibrated=False)
    bt = mf.batch_maker(model, csr, unit, pool, prior)(mx.array(b.numpy()))
    e_m, e_t = np.array(mf.elbo({**F, **T}, C, bt, 0.7, False)), out.elbo.detach().numpy()

    def loss_fn(T_):
        W = {**F, **T_}
        pr = (-0.5 * ((W["log_e"] - C["log_e_init"]) / C["e_prior_scale"]) ** 2).sum()
        return (-mf.elbo(W, C, bt, 0.7, False).mean() - pr / n) * scale

    lm, gm = mx.value_and_grad(loss_fn)(T)
    cosines = []
    for name, p in model.named_parameters():
        if p.grad is None or name not in gm or float(p.grad.abs().max()) == 0.0:
            continue
        a, c = p.grad.numpy().ravel().astype(np.float64), np.array(gm[name]).ravel().astype(np.float64)
        cosines.append(float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c))))
    assert bool((np.array(bt["x"]) == x.numpy()).all())  # the batch assembled on the GPU is the PyTorch batch
    return float(np.abs(e_m - e_t).max() / np.abs(e_t).max()), float(loss), float(lm.item()), min(cosines), len(cosines)


@needs_mlx
@pytest.mark.parametrize("calibrated", [False, True])
def test_mlx_objective_is_the_torch_objective(calibrated):
    gap, loss_t, loss_m, cos, n_grads = mlx_against_torch(calibrated)
    assert gap < 1e-4
    assert abs(loss_t - loss_m) < 1e-3 * abs(loss_t)
    assert n_grads >= 20 and cos > 0.999


def run(device, backend):
    raw, truth = simulate(seed=0)
    cfg = Config(target_steps=800, min_epochs=10, device=device, seed=0, train_backend=backend)
    out, rep = remove_background(raw, config=cfg, log=lambda *a: None)
    den, rawc = out.X.toarray(), out.layers["raw"].toarray()
    hit = out.obs_names.intersection(truth["native"].index)
    idx = [out.obs_names.get_loc(b) for b in hit]
    removed = (rawc - den)[idx]
    return {
        "device": rep["device"], "train_backend": rep["train_backend"],
        "max_above_raw": int((den - rawc).max()), "min_value": int(den.min()), "integer": bool(np.array_equal(den, np.round(den))),
        "cell_recall": len(hit) / len(truth["native"].index),
        "background_removed": float(removed.sum() / truth["background"].loc[hit].to_numpy().sum()),
        "ambient_multiplier": rep["swap_calibration"]["kappa_estimate"][0],
        "seconds": round(sum(v for k, v in rep["timings"].items() if k != "calibrate_stats_s"), 1),  # that one is part of calibrate_s
    }


def _check(m):
    assert m["max_above_raw"] <= 0 and m["min_value"] >= 0 and m["integer"]
    assert m["cell_recall"] > 0.98
    assert 0.9 < m["background_removed"] < 1.3
    assert 0.8 < m["ambient_multiplier"] < 1.2


@needs_mps
def test_synthetic_library_on_apple_gpu():
    _check(run("mps", "torch"))


@needs_mlx
def test_synthetic_library_with_mlx_training():
    _check(run("mps", "mlx"))


if __name__ == "__main__":
    if not HAS_MPS:
        raise SystemExit("no Apple GPU on this machine")
    for cal in (False, True):
        if HAS_MLX:
            print("mlx objective against torch,", "second phase:" if cal else "first phase:", mlx_against_torch(cal))
    for dev, backend in [("cpu", "torch"), ("mps", "torch")] + ([("mps", "mlx")] if HAS_MLX else []):
        print(run(dev, backend))
