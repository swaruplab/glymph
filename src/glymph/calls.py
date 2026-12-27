"""Cell calls below the confident depth, by a test of the barcode's gene mix against the background's (0.5.0).

Up to 0.4.1 a barcode was a cell when the model's posterior said so. Below the depth where barcodes are surely cells
that posterior follows the count prior closely, and on human + mouse mixtures thousands of the barcodes it called had
the species mix of the background (5,289 on one 10x library, CellBender 6). The test here asks the question EmptyDrops
asks, with a directed alternative: is the barcode's gene mix the background's, or the background's plus one of the
library's cell types?

For a cell type c with profile chi_c and the background profile soup, the score of a barcode is the log likelihood
ratio of "cell type c" against "background", one bounded term per molecule:
    S = sum_g x_g t_g,   t_g = log(chi_cg / soup_g) held inside +/- log(call_ratio_max).
Under background alone S has mean N m and variance N v (multinomial), with m and v the mean and variance of t under
soup. Real empty partitions vary more than a multinomial, so the scores are put on the scale of the barcodes that are
surely empty (their median and spread), and the threshold is the larger of call_z and what all but one in a thousand
of those barcodes stay under. The share of the barcode that the cell type holds follows from the same score.

A barcode below the confident depth stays a cell when all three hold:
  its best score is above that threshold                                   (the gene mix is not the background's);
  the cell type holds at least call_share of its counts                    (cell RNA is not a minor part);
  those counts are at least call_size of the cell type's median depth      (a cell, not a fragment of one).

First version (2026-12-26): raw ratios capped at 50 and a spread that grew with depth, fitted on the empty barcodes.
With empties of 25 counts that growth was fitted far too large and the test dropped 10% of the true cells of a BD
Rhapsody mixture; with ratios of up to 50 two molecules of one gene were enough to pass at low depth.
"""

from __future__ import annotations

import torch

from .exclusion import kmeans
from .sparse import f64_device


@torch.no_grad()
def composition_veto(model, csr, unit, pool, prior_logit, confident: float, cfg) -> tuple:
    """Returns (veto [n] bool on csr.device: barcodes the model may not call cells; a record for the report)."""
    device, n = csr.device, csr.shape[0]
    z = torch.zeros(n, model.encoder.z.out_features // 2, device=device)
    prob, tot = torch.zeros(n, device=device), torch.zeros(n, device=device)
    for i in range(0, n, 4096):
        b = torch.arange(i, min(i + 4096, n), device=device)
        x, nz = csr.dense(b)
        post = model.posterior(x, nz, unit[b], pool[b], prior_logit[b], model.lk(b), model.sc(b))
        z[b], prob[b], tot[b] = post.z, post.cell_prob, post.N
    sdev = f64_device(device)
    f64 = torch.float64
    veto = torch.zeros(n, dtype=torch.bool, device=device)
    soup_u = torch.exp(model.log_soup).to(sdev).to(f64)
    record = {}
    for p in range(int(pool.max()) + 1):
        in_p = pool == p
        rows = torch.nonzero(in_p & (prob >= cfg.cell_prob_cutoff) & (tot >= confident), as_tuple=True)[0]
        null = torch.nonzero(in_p & (prior_logit <= -3.0) & (tot >= 5.0), as_tuple=True)[0]
        cand = torch.nonzero(in_p & (prob >= cfg.cell_prob_cutoff) & (tot < confident), as_tuple=True)[0]
        if rows.numel() < 100 or null.numel() < 200 or cand.numel() == 0:
            record[str(p)] = {"applied": False, "confident_cells": int(rows.numel()), "empty_barcodes": int(null.numel()), "barcodes_judged": int(cand.numel())}
            continue
        k = int(max(2, min(cfg.calib_clusters, rows.numel() // 50)))
        lab = kmeans(z[rows], k, seed=cfg.seed)
        Xc = csr.group_sums(rows, lab, k).to(sdev).to(f64)
        chi = Xc / Xc.sum(1, keepdim=True).clamp_min(1.0)
        units = torch.unique(unit[in_p]).to(sdev)
        soup = soup_u[units].mean(0)
        soup = soup / soup.sum()
        cap = float(torch.log(torch.tensor(cfg.call_ratio_max)))
        tt = torch.log((chi / soup.unsqueeze(0)).clamp_min(1e-30)).clamp(-cap, cap)  # [k, G]
        m = tt @ soup
        v = ((tt * tt) @ soup - m * m).clamp_min(1e-9)
        gain = ((chi * tt).sum(1) - m).clamp_min(1e-6)  # what a barcode that is all cell type c adds to S / N
        t32 = tt.to(torch.float32).to(device)
        depth_c = torch.stack([tot[rows][lab == c].median() if bool((lab == c).any()) else tot[rows].median() for c in range(k)]).to(sdev).to(f64)

        def scores(idx):
            S = torch.zeros(idx.numel(), k, dtype=f64, device=sdev)
            for i in range(0, idx.numel(), 4096):
                b = idx[i : i + 4096]
                x, _ = csr.dense(b)
                S[i : i + 4096] = (x @ t32.T).to(sdev).to(f64)
            N = tot[idx].to(sdev).to(f64).clamp_min(1.0).unsqueeze(1)
            return (S - N * m) / torch.sqrt(N * v), (S / N - m) / gain, N

        z0, a0, N0 = scores(null)
        med = z0.median(0).values
        base = (((z0 - med) ** 2).median(0).values / 0.455).clamp_min(1.0)  # spread of the empties over multinomial (0.455: median of chi-square(1)), never under 1
        t0 = ((z0 - med) / torch.sqrt(base)).max(1).values
        thr = max(float(cfg.call_z), float(torch.quantile(t0, 1.0 - cfg.call_alpha)))
        z1, a1, N1 = scores(cand)
        best = ((z1 - med) / torch.sqrt(base)).max(1)
        share = a1.gather(1, best.indices.unsqueeze(1)).squeeze(1)
        own = N1.squeeze(1) * share.clamp(0.0, 1.0)
        ok_z, ok_a, ok_n = best.values >= thr, share >= cfg.call_share, own >= cfg.call_size * depth_c[best.indices]
        keep = ok_z & ok_a & ok_n
        veto[cand[~keep.to(device)]] = True
        q = torch.tensor([0.1, 0.5, 0.9], dtype=f64, device=sdev)
        record[str(p)] = {"applied": True, "confident_cells": int(rows.numel()), "cell_types": k, "empty_barcodes": int(null.numel()),
                          "empty_barcodes_median_depth": float(N0.median()), "threshold": round(thr, 3), "empty_barcodes_over_call_z": int((t0 >= cfg.call_z).sum()),
                          "spread_over_multinomial_median": round(float(torch.sqrt(base).median()), 3),
                          "barcodes_judged": int(cand.numel()), "kept_as_cells": int(keep.sum()), "no_longer_cells": int((~keep).sum()),
                          "failed_score": int((~ok_z).sum()), "failed_share": int((~ok_a).sum()), "failed_size": int((~ok_n).sum()),
                          "failed_size_only": int((ok_z & ok_a & ~ok_n).sum()),
                          "judged_depth_q10_q50_q90": [float(x) for x in torch.quantile(N1.squeeze(1), q)],
                          "kept_depth_q10_q50_q90": [float(x) for x in torch.quantile(N1.squeeze(1)[keep], q)] if int(keep.sum()) else None}
    return veto, record
