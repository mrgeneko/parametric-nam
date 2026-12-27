#!/usr/bin/env python3
"""Overshoot gate: a model's output against its own training targets, at every trained corner.

WHY. The strict gate's 1.0 V ceiling sits 11% above the loudest training target (the generator normalises the loudest combination
to 0.9 V; see docs/release-criterion.md). That margin is only meaningful if the model stays close to its targets. This gate
measures the model's overshoot directly: for each trained combination and each window of the training excitation, the model's
raw peak is compared with the target's peak in the same window.

WHAT IT NEEDS. A dataset directory from the pipeline (`outputs.npy` = the training targets, one row per combination, aligned to
the excitation; `params.csv` = the knob values per row; `config.json`), the excitation WAV it was built from, and the model. It
works for every training source (ACM, recordings, static NAM files): the targets are whatever the dataset holds.

FAIL when any window with a target peak above --floor has a model peak above --ratio times that target peak.

Usage:
  python overshoot_gate.py --nam MODEL.param.nam --dataset DATASET_DIR --excitation EXCITATION.wav [--ratio 1.2] [--floor 0.05]
Exit status: 0 PASS, 1 FAIL, 2 cannot run.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core_infer  # noqa: E402
from gate_common import load_all_submodels  # noqa: E402

SR = 48000


class GateError(Exception):
    pass


def _window_max(x, n):
    pad = (-len(x)) % n
    if pad:
        x = np.concatenate([x, np.zeros(pad, dtype=x.dtype)])
    return np.abs(x.reshape(-1, n)).max(axis=1)


def _align_lag(model_full, target, max_lag):
    """Lag (samples) that best aligns the target with the model's render, from the first 10 s of one combination."""
    n = min(10 * SR, len(target), len(model_full))
    a = model_full[:n].astype(np.float64)
    b = target[:n].astype(np.float64)
    best, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1, 4):
        if lag >= 0:
            c = np.dot(a[lag:], b[:n - lag])
        else:
            c = np.dot(a[:n + lag], b[-lag:n])
        if c > best:
            best, best_lag = c, lag
    return best_lag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nam", required=True)
    ap.add_argument("--dataset", required=True, help="pipeline dataset dir: outputs.npy, params.csv, config.json")
    ap.add_argument("--excitation", required=True, help="the excitation WAV the dataset was built from (48 kHz)")
    ap.add_argument("--ratio", type=float, default=1.2, help="fail above this multiple of the target window peak (default %(default)s)")
    ap.add_argument("--floor", type=float, default=0.05, help="ignore windows whose target peak is below this (V)")
    ap.add_argument("--rel-floor", type=float, default=0.5, help="also ignore windows below this fraction of their combination's loudest target window (quiet windows give noisy ratios)")
    ap.add_argument("--chunk-s", type=float, default=5.0)
    ap.add_argument("--render-parametric", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ds = Path(args.dataset)
    for f in ("outputs.npy", "params.csv"):
        if not (ds / f).exists():
            print(f"overshoot gate: cannot run: {ds / f} missing", file=sys.stderr)
            return 2
    x, sr = sf.read(args.excitation, dtype="float32")
    if sr != SR:
        print(f"overshoot gate: excitation is {sr} Hz, expected {SR}", file=sys.stderr)
        return 2
    if x.ndim > 1:
        x = x[:, 0]

    submodels = load_all_submodels(args.nam)
    param_names = submodels[0][1]
    engine, core_bin = core_infer.resolve_engine("core", args.render_parametric, None)
    if not core_bin:
        print("overshoot gate: cannot run: no render_parametric binary (core engine required)", file=sys.stderr)
        return 2

    rows = [r for r in csv.DictReader(open(ds / "params.csv", newline="")) if str(r.get("ok", "1")).strip() in ("1", "True", "true", "")]
    targets = np.load(ds / "outputs.npy", mmap_mode="r")
    idx_of = {int(float(r["idx"])): i for i, r in enumerate(rows)} if rows and "idx" in rows[0] else {}
    missing = [p for p in param_names if not rows or p not in rows[0]]
    if missing:
        print(f"overshoot gate: cannot run: params.csv has no column for {missing}", file=sys.stderr)
        return 2
    knob_sets, row_ids = [], []
    for r in rows:
        knob_sets.append([float(r[p]) for p in param_names])
        row_ids.append(int(float(r["idx"])) if "idx" in r else len(row_ids))

    n = int(args.chunk_s * SR)
    tgt_windows = {}
    max_lag = int(0.5 * SR)
    # alignment on the first combination: the dataset may carry a lead-in the excitation does not
    first_tgt = np.asarray(targets[0], dtype=np.float32)
    full_render = _render_full(args.nam, x, knob_sets[0], core_bin)
    lag = _align_lag(full_render, first_tgt, max_lag)

    worst = (0.0, None, None)
    over_count = 0
    checked = 0
    for t, mat_all in enumerate(core_infer.tier_peaks(args.nam, _pad(x, n), knob_sets, args.chunk_s, len(submodels), len(param_names),
                                                       core_bin, None, 2.0, args.workers)):
        tier_name = f"w{submodels[t][2]}"
        tier_worst = 0.0
        for k, row_id in enumerate(row_ids):
            if k not in tgt_windows:
                tgt = np.asarray(targets[k], dtype=np.float32)
                tgt = np.roll(tgt, -lag) if lag else tgt
                tgt_windows[k] = _window_max(tgt[: len(x)], n)
            tw = tgt_windows[k][: mat_all.shape[1]]
            mw = mat_all[k][: len(tw)]
            ok = tw > max(args.floor, args.rel_floor * float(tw.max()))
            if not ok.any():
                continue
            ratio = mw[ok] / tw[ok]
            checked += int(ok.sum())
            over = ratio > args.ratio
            over_count += int(over.sum())
            tier_worst = max(tier_worst, float(ratio.max()))
            j = int(np.argmax(np.where(ok, mw / np.maximum(tw, 1e-9), 0)))
            if mw[j] / max(tw[j], 1e-9) > worst[0]:
                worst = (float(mw[j] / max(tw[j], 1e-9)), (tier_name, row_id, j), (float(mw[j]), float(tw[j])))
        print(f"  tier {tier_name}: worst model/target window ratio {tier_worst:.3f}")

    print(f"alignment lag {lag / SR * 1000:.1f} ms (dataset vs excitation)")
    print(f"windows checked (target above {args.floor} V and {args.rel_floor} x the combination's loudest window): {checked}; above {args.ratio}x target: {over_count}")
    if worst[1] is not None:
        print(f"worst window: tier {worst[1][0]}, combination {worst[1][1]}, window {worst[1][2]}: model {worst[2][0]:.3f} V vs target {worst[2][1]:.3f} V ({worst[0]:.2f}x)")
    if over_count:
        print(f"\nOVERSHOOT GATE: FAIL -- {over_count} window(s) above {args.ratio}x their training target")
        return 1
    print(f"\nOVERSHOOT GATE: PASS -- no window above {args.ratio}x its training target")
    return 0


def _pad(x, n):
    pad = (-len(x)) % n
    return np.concatenate([x, np.zeros(pad, dtype=np.float32)]) if pad else x


def _render_full(nam, x, knobs, core_bin):
    """One continuous render of the excitation at one corner, for alignment only."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        out = Path(td) / "out.wav"
        sf.write(inp, x, SR, subtype="FLOAT")
        cmd = [core_bin, nam, str(inp), str(out), "--knobs", ",".join(f"{v:.9g}" for v in knobs), "--block", "128"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise GateError(f"render for alignment failed: {r.stderr[-200:]}")
        y, _ = sf.read(out, dtype="float32")
        return y[:, 0] if y.ndim > 1 else y


if __name__ == "__main__":
    sys.exit(main())
