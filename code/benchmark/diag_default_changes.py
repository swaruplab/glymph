#!/usr/bin/env python
"""What a new default changes, library by library: two versions, two passes each.

Reads out/<tag>/<library>.report.json for the new version (--new, --new2) and the old one (--old, --old2) and
writes one row per library: the share of counts removed from cells by each pass, the change of the mean, the
spread between the two passes of the old version (the yardstick for "changed"), and what the cluster-by-cluster
reading of the calibration (calib_envelope) did in each pool of the new version: applied or not, the pooled
constant amount, the amounts it set.

    python diag_default_changes.py --config config/datasets.tsv --out out --tsv out/deliverables/default_changes.tsv
"""
import argparse
import csv
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/datasets.tsv")
ap.add_argument("--out", default="out")
ap.add_argument("--new", default="glymph")
ap.add_argument("--new2", default="glymph_rep2")
ap.add_argument("--old", default="glymph_rc2")
ap.add_argument("--old2", default="glymph_rc2_rep2")
ap.add_argument("--tsv", default="")
a = ap.parse_args()


def envelopes(o, found):
    """Every record stored under the key "envelope", in the order of the report."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "envelope" and isinstance(v, dict):
                found.append(v)
            else:
                envelopes(v, found)
    elif isinstance(o, list):
        for v in o:
            envelopes(v, found)
    return found


def load(tag, name):
    p = os.path.join(a.out, tag, f"{name}.report.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def reading(rep):
    """applied pools / pools with a record, and the amounts of the pools where it applied."""
    if rep is None:
        return "", "", ""
    recs = envelopes(rep.get("swap_calibration", {}), [])
    if not recs:
        return "0/0", "", ""
    on = [r for r in recs if r.get("applied")]
    pooled = ",".join(f"{r.get('kappa_pooled', float('nan')):.2f}" for r in recs[:6])
    set_to = ",".join(f"{r['kappa']:.2f}+{r['kappa_depth_lowest_group']:.2f}d (pooled {r['kappa_depth_pooled']:.2f}d)" for r in on[:6])
    return f"{len(on)}/{len(recs)}", pooled, set_to


rows = []
with open(a.config) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        name = row["name"]
        reps = {t: load(t, name) for t in (a.new, a.new2, a.old, a.old2)}
        if all(r is None for r in reps.values()):
            continue
        rem = {t: (None if r is None else r.get("removed_fraction_in_cells")) for t, r in reps.items()}

        def mean(*tags):
            v = [rem[t] for t in tags if rem[t] is not None]
            return sum(v) / len(v) if v else None

        new, old = mean(a.new, a.new2), mean(a.old, a.old2)
        spread_old = abs(rem[a.old] - rem[a.old2]) if rem[a.old] is not None and rem[a.old2] is not None else None
        ap1, pooled1, set1 = reading(reps[a.new])
        ap2, pooled2, set2 = reading(reps[a.new2])
        rows.append({
            "library": name, "platform": row.get("platform", ""), "kind": row.get("kind", ""), "truth": row.get("truth", ""),
            "development": row.get("development", ""),
            "removed_old_1": rem[a.old], "removed_old_2": rem[a.old2], "removed_new_1": rem[a.new], "removed_new_2": rem[a.new2],
            "new_over_old": None if not new or not old else new / old,
            "old_pass_spread": spread_old,
            "reading_applied_pools_1": ap1, "reading_applied_pools_2": ap2,
            "pooled_constant_1": pooled1, "pooled_constant_2": pooled2, "amounts_set_1": set1, "amounts_set_2": set2,
            "version_new": (reps[a.new] or {}).get("version", ""), "version_old": (reps[a.old] or {}).get("version", ""),
        })


def fmt(v):
    return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


cols = list(rows[0].keys())
if a.tsv:
    os.makedirs(os.path.dirname(a.tsv) or ".", exist_ok=True)
    with open(a.tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(fmt(r[c]) for c in cols) + "\n")

applied = [r for r in rows if r["reading_applied_pools_1"][:1] not in ("", "0") or r["reading_applied_pools_2"][:1] not in ("", "0")]
print(f"{len(rows)} libraries; the reading applied in at least one pool of at least one pass on {len(applied)}")
print(f"{'library':24s} {'truth':15s} {'dev':10s} {'old1':>7s} {'old2':>7s} {'new1':>7s} {'new2':>7s} {'new/old':>8s}  applied  pooled constant | amounts set (pass 1)")
for r in rows:
    mark = "*" if r in applied else " "
    print(f"{mark}{r['library']:23s} {r['truth']:15s} {r['development'][:10]:10s} {fmt(r['removed_old_1']):>7s} {fmt(r['removed_old_2']):>7s} "
          f"{fmt(r['removed_new_1']):>7s} {fmt(r['removed_new_2']):>7s} {fmt(r['new_over_old']):>8s}  {r['reading_applied_pools_1']:>4s} {r['reading_applied_pools_2']:>4s}  "
          f"{r['pooled_constant_1'][:30]} | {r['amounts_set_1'][:90]}")
