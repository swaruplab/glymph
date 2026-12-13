"""The two training phases on Apple MLX, as an alternative to the PyTorch loop in api.fit.

Only the training loop runs here (Config.train_backend = "mlx", Apple silicon only). The model
stays a PyTorch module: its weights and buffers are copied into MLX arrays when a phase starts
and the trained weights are copied back when it ends. The calibration between the phases and the
output stage are therefore the same code whichever library trained the network.

The objective is model.GlymphNet.forward term for term, for the multinomial likelihood. Schedule,
gradient clipping, Adam, validation and early stopping follow api.fit. The validation split and
the barcode order of every epoch come from the same seeded PyTorch generator as there. What
differs: the random numbers of the reparameterisation come from MLX's generator, and the term of
the empty-partition depth that does not depend on any parameter (three log-gamma values per
barcode; MLX has no log-gamma) is computed once in float64 with SciPy.
"""

from __future__ import annotations

import math

import numpy as np
import torch

try:
    import mlx.core as mx
    import mlx.nn as mnn
except ImportError as exc:  # pragma: no cover
    raise ImportError("train_backend='mlx' needs the mlx package, which exists for Apple silicon only (pip install mlx)") from exc

LOG2PI = math.log(2.0 * math.pi)
GLOBAL = ("log_e", "logit_s", "log_conc")  # model.GlymphNet.global_parameters


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def peak_memory_gb() -> float:
    return round(mx.get_peak_memory() / 1e9, 3)


class _Library:
    """The arrays of sparse.DeviceCSR as MLX arrays, with the same batch assembly on the GPU."""

    def __init__(self, csr):
        self.shape = csr.shape
        self.indptr = mx.array(_np(csr.indptr))
        self.indices = mx.array(_np(csr.indices))
        self.data = mx.array(_np(csr.data))

    def batch(self, rows):
        """Dense [len(rows), n_genes] float32 batch and its nonzero entries as (local row, column, value)."""
        starts = self.indptr[rows]
        lens = self.indptr[rows + 1] - starts
        first = mx.cumsum(lens) - lens
        total = int(lens.sum().item())
        # local row of every entry: one mark where each row's entries begin, then a running count
        # (rows without entries put their mark on the next row's first entry, or one past the end)
        marks = mx.zeros((total + 1,), dtype=mx.int32).at[first].add(1)
        r = mx.cumsum(marks[:total]) - 1
        pos = mx.arange(total) + (starts - first)[r]
        c, v = self.indices[pos], self.data[pos]
        x = mx.zeros((rows.shape[0], self.shape[1]), dtype=mx.float32)
        x[r, c] = v
        return x, r, c, v


def _lin(W, name, x):
    return x @ W[name + ".weight"].T + W[name + ".bias"]


def _norm(W, name, x, eps: float = 1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) * mx.rsqrt(var + eps) * W[name + ".weight"] + W[name + ".bias"]


def _log_softmax(x):
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def elbo(W, C, bt, kl_weight: float, sample: bool):
    """model.GlymphNet.forward: the per-barcode ELBO of a batch.

    W: weights by their PyTorch state-dict name. C: the model's buffers and scalars. bt: the batch.
    """
    x, r, c, v = bt["x"], bt["r"], bt["c"], bt["v"]
    unit, pool, prior_logit = bt["unit"], bt["pool"], bt["prior"]
    zeros = mx.zeros((x.shape[0],), dtype=mx.float32)

    # encoder (GlymphNet._encode)
    N = mx.maximum(x.sum(axis=1), 1.0)
    ls = C["log_soup"][unit[r], c]
    lc = C["log_chibar"][pool[r], c]
    llr = zeros.at[r].add(v * (lc - ls)) / N
    feats = mx.stack([(mx.log(N) - C["d_loc"]) / C["d_scale"], llr], axis=-1)
    cond = mx.tanh(_lin(W, "soup_enc", C["soup_feat"]))[unit]
    h = _norm(W, "encoder.n1", _lin(W, "encoder.l1", mx.log1p(x)))
    g, b = mx.split(_lin(W, "encoder.film", cond), 2, axis=-1)
    h = mnn.gelu(h * (1.0 + g) + b)
    h = mnn.gelu(_norm(W, "encoder.n2", _lin(W, "encoder.l2", h)))
    h = mx.concatenate([h, feats, cond], axis=-1)
    z_mu, z_lv = mx.split(_lin(W, "encoder.z", h), 2, axis=-1)
    z_lv = mx.clip(z_lv, -10.0, 5.0)
    e2 = _lin(W, "encoder.eps", h)
    eps_m, eps_ls = mx.clip(e2[:, 0], -4.0, 4.0), mx.clip(e2[:, 1], -5.0, 0.5)
    y_logit = prior_logit + _lin(W, "encoder.y", h).squeeze(-1)
    lkap = bt["lkap"] if bt.get("lkap") is not None else C["log_kappa"][pool]
    eps_m = eps_m + lkap  # the encoder predicts the multiplier relative to kappa
    eps_sd = mx.exp(eps_ls)
    if sample:
        z = z_mu + mx.exp(0.5 * z_lv) * mx.random.normal(z_mu.shape)
        eps = mx.exp(eps_m + eps_sd * mx.random.normal(eps_m.shape))
    else:
        z, eps = z_mu, mx.exp(eps_m + 0.5 * eps_sd**2)
    e = mx.exp(W["log_e"])[unit]
    s = (C["s_max"] * mx.sigmoid(W["logit_s"]))[pool]

    # y = 1 (GlymphNet._native, _cell_mixture, _composition)
    hd = mnn.gelu(_norm(W, "decoder.n1", _lin(W, "decoder.l1", mx.concatenate([z, cond], axis=-1))))
    log_chi = _log_softmax(_lin(W, "decoder.out", hd))
    if bt.get("cluster") is not None and C.get("silent_mask") is not None:
        log_chi = _log_softmax(log_chi - 30.0 * C["silent_mask"][bt["cluster"]])
    ls1, lc1 = ls, lc
    if C.get("log_phi") is not None:
        lphi = C["log_phi"][pool[r], c]
        ls1, lc1 = ls + lphi, lc + lphi
    amb = eps * e
    d = mx.maximum(N * (1.0 - s) - amb, C["d_floor"])
    swp = s * N
    tot = d + amb + swp
    lp_nat = log_chi[r, c] + mx.log(d / tot)[r]
    lp_amb = ls1 + mx.log(amb / tot)[r]
    lp_swp = lc1 + mx.log(swp / tot)[r]
    lp1 = mx.logsumexp(mx.stack([lp_nat, lp_amb, lp_swp]), axis=0)
    comp1 = zeros.at[r].add(v * lp1)
    logd = mx.log(d)
    size1 = -logd - math.log(C["d_scale"]) - 0.5 * LOG2PI - 0.5 * ((logd - C["d_loc"]) / C["d_scale"]) ** 2
    size1 = size1 + mx.log1p(-s)

    # y = 0
    lp0 = mx.logaddexp(ls + mx.log1p(-s)[r], lc + mx.log(s)[r])
    comp0 = zeros.at[r].add(v * lp0)
    a0 = C["empty_alpha"]
    mean0 = e / (1.0 - s)
    size0 = bt["lg0"] + a0 * (math.log(a0) - mx.log(a0 + mean0)) + N * (mx.log(mean0) - mx.log(a0 + mean0))
    a = C["eps_alpha"]
    log_rate = math.log(a) - lkap  # Gamma(a, a / kappa): prior mean kappa

    # KL terms
    kl_z = 0.5 * (z_mu**2 + mx.exp(z_lv) - 1.0 - z_lv).sum(axis=1)
    e_logp = a * log_rate - math.lgamma(a) + (a - 1.0) * eps_m - mx.exp(log_rate + eps_m + 0.5 * eps_sd**2)
    entropy = eps_m + 0.5 + eps_ls + 0.5 * LOG2PI
    kl_eps = -entropy - e_logp
    q = mx.sigmoid(y_logit)
    kl_y = q * (mnn.log_sigmoid(y_logit) - mnn.log_sigmoid(prior_logit)) + (1.0 - q) * (
        mnn.log_sigmoid(-y_logit) - mnn.log_sigmoid(-prior_logit)
    )
    return q * (comp1 + size1 - kl_weight * kl_z - kl_eps) + (1.0 - q) * (comp0 + size0) - kl_y


def _loss(T, F, C, bt, kl_weight, n, scale, bg_reward):
    """The training loss of api.fit. T: trainable weights (differentiated); F: the frozen ones."""
    W = {**F, **T}
    prior = (-0.5 * ((W["log_e"] - C["log_e_init"]) / C["e_prior_scale"]) ** 2).sum()  # GlymphNet.global_logprior
    s_mean = (C["s_max"] * mx.sigmoid(W["logit_s"])).mean()
    return (-elbo(W, C, bt, kl_weight, True).mean() - prior / n) * scale - bg_reward * s_mean


B1, B2, ADAM_EPS = 0.9, 0.999, 1e-8  # torch.optim.Adam defaults


def _update(T, M, V, grads, lr, c2, max_norm):
    """One optimizer step: torch.nn.utils.clip_grad_norm_ over every gradient together, then
    torch.optim.Adam (bias-corrected, no weight decay).

    T, M, V: weights and Adam's two moments, by name. grads: the gradients of the weights that move
    in this step. lr[k]: the learning rate of weight k divided by (1 - B1^t). c2[k]: 1 / sqrt(1 - B2^t),
    where t counts the steps weight k has taken. lr, c2 and max_norm are arrays, not Python numbers,
    so that the compiled function is traced once and not once per step."""
    total = mx.sqrt(sum((g * g).sum() for g in grads.values()))
    coef = mx.minimum(max_norm / (total + 1e-6), 1.0)
    To, Mo, Vo = dict(T), dict(M), dict(V)
    for k, g in grads.items():
        g = g * coef
        Mo[k] = B1 * M[k] + (1.0 - B1) * g
        Vo[k] = B2 * V[k] + (1.0 - B2) * (g * g)
        To[k] = T[k] - lr[k] * Mo[k] / (mx.sqrt(Vo[k]) * c2[k] + ADAM_EPS)
    return To, Mo, Vo


def state_from(model, calibrated: bool):
    """(trainable weights, frozen weights, constants) of a model.GlymphNet as MLX arrays."""
    T, F = {}, {}
    for name, p in model.named_parameters():
        if name == "log_e":
            train = bool(p.requires_grad)  # api.remove_background: Config.learn_ambient_level
        elif name == "logit_s":
            train = not calibrated  # the calibrated phase holds the swapped fraction where calibration put it
        elif name == "log_conc":
            train = False  # the dirmult likelihood only
        else:
            train = True
        (T if train else F)[name] = mx.array(_np(p))
    C = {k: mx.array(_np(getattr(model, k))) for k in ("log_soup", "log_chibar", "soup_feat", "log_e_init", "log_kappa")}
    for k in ("silent_mask", "log_phi"):
        t = getattr(model, k)
        C[k] = None if t is None else mx.array(_np(t))
    C.update(d_loc=model.d_loc, d_scale=model.d_scale, d_floor=model.d_floor, s_max=model.s_max,
             e_prior_scale=model.e_prior_scale, eps_alpha=model.eps_alpha, empty_alpha=model.empty_alpha)
    return T, F, C


def batch_maker(model, csr, unit, pool, prior_logit):
    """Returns batch(rows): everything elbo() needs for the given barcode indices (an MLX integer array)."""
    from scipy.special import gammaln

    lib = _Library(csr)
    n = csr.shape[0]
    indptr = _np(csr.indptr)
    # The parameter-free part of the empty-partition depth term, per barcode (see the module text).
    N = np.maximum(np.bincount(np.repeat(np.arange(n), np.diff(indptr)), weights=_np(csr.data).astype(np.float64), minlength=n), 1.0)
    a0 = float(model.empty_alpha)
    lg0 = mx.array((gammaln(N + a0) - gammaln(a0) - gammaln(N + 1.0)).astype(np.float32))
    unit_m, pool_m, prior_m = mx.array(_np(unit)), mx.array(_np(pool)), mx.array(_np(prior_logit))
    lkap_m = None if model.cell_log_kappa is None else mx.array(_np(model.cell_log_kappa))
    clu_m = None if model.cell_cluster is None else mx.array(_np(model.cell_cluster))

    def batch(rows):
        x, r, c, v = lib.batch(rows)
        return {"x": x, "r": r, "c": c, "v": v, "unit": unit_m[rows], "pool": pool_m[rows], "prior": prior_m[rows], "lg0": lg0[rows],
                "lkap": None if lkap_m is None else lkap_m[rows], "cluster": None if clu_m is None else clu_m[rows]}

    return batch


def fit_mlx(model, csr, unit, pool, prior_logit, cfg, log=print, phase: str = "main") -> dict:
    """api.fit on MLX. Reads the model's weights, trains them, and writes them back into the model."""
    if model.likelihood != "multinomial":
        raise NotImplementedError("train_backend='mlx' supports likelihood='multinomial' only")
    calibrated = phase == "calibrated"
    n = csr.shape[0]
    gen = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(n, generator=gen)
    n_val = int(cfg.val_frac * n) if n >= 400 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    bs = min(cfg.batch_size, tr_idx.numel())
    steps_per_epoch = math.ceil(tr_idx.numel() / bs)
    target = cfg.target_steps * (cfg.calib_steps_frac if calibrated else 1.0)
    epochs = int(np.clip(math.ceil(target / steps_per_epoch), cfg.min_epochs, cfg.max_epochs))
    total = epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    kl_steps = 1 if calibrated else max(1, int(cfg.kl_warmup_frac * total))
    scale = 1.0 / float(csr.data.sum() / n)  # nats per UMI
    s_free_at = 0 if calibrated else int(cfg.s_freeze_frac * total)

    mx.random.seed(cfg.seed + (1 if calibrated else 0))
    T, F, C = state_from(model, calibrated)
    batch = batch_maker(model, csr, unit, pool, prior_logit)
    lr_of = {k: cfg.lr * (cfg.global_lr_mult if k in GLOBAL else 1.0) for k in T}
    M = {k: mx.zeros_like(a) for k, a in T.items()}
    V = {k: mx.zeros_like(a) for k, a in T.items()}
    taken = {k: 0 for k in T}  # optimizer steps per weight: the swapped fraction joins later
    # Compiled, the update is one pass over each weight; left as separate operations it costs
    # three times as long as it does here (10 ms against 3 ms for a 37,000-gene library).
    update = mx.compile(_update)
    max_norm = mx.array(10.0)
    value_and_grad = mx.value_and_grad(_loss)

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    def s_mean():
        return float((C["s_max"] * mx.sigmoid({**F, **T}["logit_s"])).mean().item())

    def evaluate(idx):
        tot, W = 0.0, {**F, **T}
        for i in range(0, idx.numel(), 4096):
            tot += float(elbo(W, C, batch(mx.array(idx[i : i + 4096].numpy())), 1.0, False).sum().item())
        return -tot * scale / max(1, idx.numel()) - cfg.bg_reward * s_mean()

    best, best_state, bad, step, history, s_hist = float("inf"), None, 0, 0, [], []
    for ep in range(epochs):
        order = tr_idx[torch.randperm(tr_idx.numel(), generator=gen)].numpy()
        run = 0.0
        for i in range(0, order.size, bs):
            bt = batch(mx.array(order[i : i + bs]))
            loss, grads = value_and_grad(T, F, C, bt, min(1.0, step / kl_steps), n, scale, cfg.bg_reward)
            if step < s_free_at:
                grads.pop("logit_s", None)  # the swapped fraction is held at its start for the first steps
            factor = lr_at(step)
            lr, c2 = {}, {}
            for k in grads:
                t = taken[k] = taken[k] + 1
                lr[k] = mx.array(lr_of[k] * factor / (1.0 - B1**t))
                c2[k] = mx.array(1.0 / math.sqrt(1.0 - B2**t))
            T, M, V = update(T, M, V, grads, lr, c2, max_norm)
            mx.eval(T, M, V, loss)
            step += 1
            run += float(loss.item())
        tr = run / steps_per_epoch
        va = evaluate(val_idx) if n_val else tr
        s_now = s_mean()
        s_hist.append(s_now)
        history.append({"epoch": ep + 1, "train": round(tr, 5), "val": round(va, 5), "s": round(s_now, 5)})
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"[glymph] epoch {ep + 1}/{epochs}  train {tr:.4f}  val {va:.4f}  s {s_now:.4f}  (mlx)")
        k = cfg.patience
        s_moving = cfg.bg_reward > 0 and not calibrated and (
            step < s_free_at or len(s_hist) <= k or abs(s_hist[-1] - s_hist[-1 - k]) > 0.02 * max(s_hist[-1], 1e-6)
        )
        if calibrated:
            best = min(best, va)
        elif step >= max(kl_steps, s_free_at):  # compare epochs once the KL weight is 1 and s is free
            if va < best - 1e-5 or s_moving:
                best, bad = min(best, va), 0
                best_state = dict(T)  # MLX arrays are never changed in place: this is a snapshot
            else:
                bad += 1
                if bad >= cfg.patience:
                    log(f"[glymph] early stop at epoch {ep + 1}")
                    break
    if best_state is not None:
        T = best_state
    with torch.no_grad():
        target_of = dict(model.named_parameters())
        for name, arr in T.items():
            target_of[name].copy_(torch.from_numpy(np.array(arr)))
    model.logit_s.requires_grad_(not calibrated)  # as api.fit leaves it
    model.eval()
    del T, F, C, M, V, batch, update, best_state
    mx.clear_cache()
    return {"epochs_run": len(history), "epochs_planned": epochs, "steps": step, "best_val": best, "history": history}
