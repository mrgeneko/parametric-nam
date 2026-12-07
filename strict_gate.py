#!/usr/bin/env python3
"""Strict runaway gate for a parametric bundle (see docs/release-criterion.md).

Stricter than scan_film_runaway.py in three ways:
  * the output limiter is DISABLED (raw output), so a model cannot pass by relying on it;
  * a window fails if its raw peak exceeds --ceiling (default 1.0), not a multiple of the
    model's own median;
  * it must run on a TRAINED grid (bundle dataset_params.csv, --config, or a config.toml beside
    the .nam). The 0/1 hypercube is refused: it measures extrapolation, not the model.

Every tier and every corner is scanned against every reference clip given. The preprocessing
(sweep high-pass, per-device input level, corner selection) is the same as the release scanner's,
imported from scan_film_runaway.py so the two cannot drift apart.

Usage:
  python strict_gate.py --nam PATH/model.param.nam --reference CLIP_A.wav [--reference CLIP_B.wav ...]
         [--ceiling 1.0] [--chunk-s 5.0] [--batch-size 8] [--config config.toml]

Exit status: 0 = PASS (every window of every tier, corner and clip is at or below the ceiling),
1 = FAIL, 2 = cannot run (no trained grid, unreadable input).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_film_runaway import (SR, load_all_submodels, device_sweep_floor, device_input_level,
                               bundle_grid_corners, full_grid_corners, FALLBACK_SWEEP_FLOOR_HZ)


class GateError(Exception):
    """The gate cannot give a verdict (missing grid, level, or input). Exit status 2, not FAIL."""


def _batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _preprocess(x, nam_path, sweep_floor):
    """Same order as scan_film_runaway.main(): high-pass first, then scale to the device's level."""
    from scipy.signal import butter, sosfilt
    if sweep_floor is None:
        sweep_floor, _ = device_sweep_floor(nam_path)
        if not sweep_floor:
            sweep_floor = FALLBACK_SWEEP_FLOOR_HZ
    if sweep_floor:  # 0 disables the high-pass, as in scan_film_runaway.py
        x = sosfilt(butter(4, sweep_floor, "highpass", fs=SR, output="sos"), x).astype(np.float32)
    ref_peak = float(np.abs(x).max())
    level, src = device_input_level(nam_path)
    if not level:
        raise GateError("no per-device input level (need dataset_config.json beside the .nam, "
                        "or metadata.input_level_dbu)")
    if ref_peak > 0:
        x = (x / ref_peak * level).astype(np.float32)
    return x, sweep_floor, level, src


def _trained_grid(nam_path, param_names, config):
    if config:
        corners, src = full_grid_corners(config, param_names), f"--config {config}"
    else:
        corners = bundle_grid_corners(nam_path, param_names)
        src = "bundle dataset_params.csv (rendered combinations)"
        if corners is None:
            cand = Path(nam_path).parent / "config.toml"
            if cand.exists():
                corners, src = full_grid_corners(str(cand), param_names), f"{cand.name} (intended grid)"
    if not corners:
        raise GateError("no trained grid available (no dataset_params.csv, no "
                         "config.toml beside the .nam, no --config). Refusing to run on the 0/1 "
                        "hypercube: that measures extrapolation, not this model.")
    return corners, src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", required=True)
    ap.add_argument("--reference", action="append", required=True,
                    help="reference clip; repeat for each clip (release gate uses two)")
    ap.add_argument("--ceiling", type=float, default=1.0,
                    help="fail any window whose raw output peak exceeds this (default %(default)s)")
    ap.add_argument("--chunk-s", type=float, default=5.0)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="corners per batched forward call (default %(default)s)")
    ap.add_argument("--config", default=None, help="per-circuit config.toml to use as the trained grid")
    ap.add_argument("--sweep-floor", type=float, default=None, metavar="HZ",
                    help="override the high-pass frequency (default: derived per device)")
    args = ap.parse_args()

    try:
        submodels = load_all_submodels(args.nam)
        param_names = submodels[0][1]
        corners, grid_src = _trained_grid(args.nam, param_names, args.config)
        _, _, _, _ = _preprocess(np.zeros(SR, dtype=np.float32), args.nam, args.sweep_floor)
    except GateError as e:
        print(f"strict gate: cannot run: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # unreadable or malformed bundle
        print(f"strict gate: cannot load {args.nam}: {e}", file=sys.stderr)
        return 2
    print(f"{Path(args.nam).name}: {len(submodels)} tier(s), {len(corners)} trained corners "
          f"from {grid_src}; limiter OFF; ceiling {args.ceiling:g}")

    # Limiter off: raw output. The forward pass returns soft_limit(x, knee, ceiling); ceiling 0 is identity.
    for model, _, _ in submodels:
        model.out_ceiling = 0.0
        model.out_knee = 0.0
    torch.set_num_threads(1)

    failures = []
    for ref in args.reference:
        x, sr = sf.read(ref, dtype="float32")
        if x.ndim > 1:
            x = x[:, 0]
        if sr != SR:
            print(f"strict gate: {ref} is {sr} Hz, expected {SR}", file=sys.stderr)
            return 2
        floor = args.sweep_floor
        x, floor_used, level, src = _preprocess(x, args.nam, floor)
        chunk_n = int(args.chunk_s * SR)
        n_chunks = len(x) // chunk_n
        print(f"\n-- clip {Path(ref).name}: {len(x)/SR:.0f} s, {n_chunks} chunks, "
              f"high-pass {floor_used:g} Hz, input level {level:g} V ({src})")
        for tier_i, (model, _, channels) in enumerate(submodels):
            worst = (-1.0, None, None)
            over = []
            for c in range(n_chunks):
                seg = torch.from_numpy(x[c * chunk_n:(c + 1) * chunk_n]).float()
                for batch in _batched(corners, args.batch_size):
                    B = len(batch)
                    inp = seg.view(1, 1, -1).repeat(B, 1, 1)
                    cond = torch.tensor([vals for _, vals in batch], dtype=torch.float32)
                    with torch.no_grad():
                        pk = model(inp, cond).abs().amax(dim=(1, 2))
                    for i, (label, _) in enumerate(batch):
                        p = float(pk[i])
                        if p > worst[0]:
                            worst = (p, label, c)
                        if p > args.ceiling:
                            over.append((p, label, c))
            tag = f"w{channels}"
            if over:
                over.sort(key=lambda r: -r[0])
                print(f"  tier {tier_i + 1} ({tag}): FAIL -- {len(over)} window(s) over {args.ceiling:g}; "
                      f"worst peak {worst[0]:.3f} at {worst[1]}, t={worst[2]*args.chunk_s:.0f}s")
                for p, label, c in over[:5]:
                    print(f"      peak={p:8.3f}  corner={label}  t={c*args.chunk_s:.0f}-{(c+1)*args.chunk_s:.0f}s")
                failures.append((ref, tag, len(over)))
            else:
                print(f"  tier {tier_i + 1} ({tag}): clean -- worst raw peak {worst[0]:.3f} "
                      f"at {worst[1]}, t={worst[2]*args.chunk_s:.0f}s")

    if failures:
        print(f"\nSTRICT GATE: FAIL -- {sum(n for *_, n in failures)} window(s) over {args.ceiling:g} "
              f"across {len(failures)} tier/clip combination(s)")
        return 1
    print(f"\nSTRICT GATE: PASS -- every window of every tier and corner is at or below {args.ceiling:g} "
          f"with the limiter off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
