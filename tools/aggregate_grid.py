#!/usr/bin/env python3
"""Aggregate the per-entry results written by tools/compare_grid.py.

For each model:
  floored ESR      mean over entries of err / max(target energy, FLOOR * mean target energy).
                   The floor matches the trainer's per-window floor (src/engine.cpp), so a quiet
                   window cannot dominate the mean.
  energy-weighted  sum(err) / sum(target energy) over all entries.
  per grid point   floored ESR averaged over the entries at each knob setting (the passes); the median
                   and max across the grid points show how the error is spread over the knob space.

With --baseline, also prints for each other model the grid points where it is lower than the baseline,
and the mean and median paired difference of the per-grid-point floored ESR.

usage: python tools/aggregate_grid.py RESULTS.json [--floor 0.05] [--baseline KEY]
"""
import argparse, json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--baseline", default=None, help="a model key to compare the others against")
    args = ap.parse_args()

    d = json.loads(Path(args.results).read_text())
    combos = [tuple(c) for c in d["combos"]]
    uniq = sorted(set(combos))
    idx = {c: [i for i, cc in enumerate(combos) if cc == c] for c in uniq}
    keys = list(d["per_entry"].keys())

    per_grid = {}
    rows = []
    for k in keys:
        a = np.array(d["per_entry"][k], dtype=float)
        err, en = a[:, 0], a[:, 1]
        floor_level = args.floor * en.mean() + 1e-12
        floored = err / np.maximum(en, floor_level)
        g = np.array([floored[idx[c]].mean() for c in uniq])
        per_grid[k] = g
        rows.append((k, floored.mean(), err.sum() / en.sum(), np.median(g), g.max()))

    print(f"{'model':48s} {'floored':>9s} {'energy-wtd':>11s} {'grid median':>12s} {'grid max':>9s}")
    for k, fl, ew, med, mx in rows:
        print(f"{k:48s} {fl:9.4f} {ew:11.4f} {med:12.4f} {mx:9.3f}")

    if args.baseline:
        if args.baseline not in per_grid:
            raise SystemExit(f"baseline {args.baseline!r} is not in the results")
        base = per_grid[args.baseline]
        print(f"\nversus {args.baseline} (per grid point, {len(uniq)} points):")
        for k in keys:
            if k == args.baseline:
                continue
            diff = per_grid[k] - base
            print(f"  {k}: lower at {(diff < 0).sum()} of {len(uniq)}; "
                  f"paired diff mean {diff.mean():+.4f}, median {np.median(diff):+.4f}")


if __name__ == "__main__":
    main()
