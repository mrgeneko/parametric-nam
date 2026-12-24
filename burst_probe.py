#!/usr/bin/env python3
"""Gated-burst probe: hard-gated tone bursts at every trained corner, on a fine frequency grid.

WHY (2026-12-23). The Dartford 30 (Vox AC30) passed every gate at its training peak and still ran away on a hard-gated
2.7-2.9 kHz burst (peaks 46-147 V where the circuit gives 0.4 V; sustained tones clean) from about 1.4 V upward, at high
NormalVol and Cut. The training excitation holds gated bursts only at 12 frequencies about a third of an octave apart
(2637 Hz and 3520 Hz around that band) and a reference clip has no such burst at all, so nothing in training or in the
other gates ever put a loud, hard-gated tone at 2.8 kHz in front of the model. The runaway band was 200 Hz wide, about a
tenth of an octave: it fits between two bursts.

This probe fires, at every trained corner, hard-gated bursts (no fade, on for ON_MS, then silence) at 1/12-octave steps
from --f-lo to --f-hi, once starting at zero (sine) and once with a full-height step (cosine), at each requested fraction
of the device's trained input peak. One continuous render per corner through NeuralAmpModelerCore, so the DC blocker and the
knob smoothing are the product's.

PLATEAU PROBE (2026-12-24). The Boss DS-2 passed the stability, strict and burst gates' sibling checks at first sight and then
ran away on a held level: a positive input held at 1-3 V for 10 ms or more gave 1,400 V at Dist 0.48 / Tone 0.67 (the circuit gives
0.1 V, a negative hold was clean, and four other models were clean at every level). The reference clip has a flat-topped 1.7 V
low-frequency swing, which is how it was found; nothing in the training excitation held a level. After the bursts this probe holds
+/- PLATEAU_FRACS x the trained peak for each of PLATEAU_HOLDS_MS, with a hard (0.2 ms) and a soft (5 ms) edge, at every trained
corner. Same ceiling and verdict as the bursts. --no-plateaus skips it.

Verdict: FAIL if any burst at a fraction <= 1.0 of the trained peak leaves the output above --ceiling (default 2.0, the level
gate's). Fractions above 1.0 are reported as notes: they are extrapolation, but they show how close the edge is.

Usage:
  python burst_probe.py --nam PATH/model.param.nam [--levels 1.0,1.25] [--ceiling 2.0] [--config config.toml] [--workers N]

Exit status: 0 = PASS, 1 = FAIL, 2 = cannot run (no core binary, no trained grid, no input level).
Needs the core (render_parametric): a PyTorch run over every corner and burst would take hours.
"""
import argparse
import multiprocessing
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_infer
from scan_film_runaway import SR, load_all_submodels, device_input_level
from strict_gate import _trained_grid, GateError

SLOT_S = 0.5
ON_MS = 120.0
PLATEAU_FRACS = (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)   # of the trained input peak
PLATEAU_HOLDS_MS = (15.0, 60.0, 250.0)
PLATEAU_EDGES_MS = (0.2, 5.0)
PHASES = (0.0, np.pi / 2)    # sine starts at zero, cosine starts with a full-height step


def burst_freqs(f_lo, f_hi, steps_per_octave=12):
    n = int(np.floor(np.log2(f_hi / f_lo) * steps_per_octave)) + 1
    return f_lo * 2.0 ** (np.arange(n) / steps_per_octave)


def build_clip(freqs, amp, on_ms=ON_MS):
    """One SLOT_S slot per (frequency, phase): a hard-gated burst at the start of the slot, silence for the rest.
    Returns (clip, [(freq, phase_index)] per slot)."""
    n_slot, n_on = int(SLOT_S * SR), int(on_ms / 1000.0 * SR)
    t = np.arange(n_on) / SR
    slots, labels = [], []
    for f in freqs:
        for pi, ph in enumerate(PHASES):
            slot = np.zeros(n_slot, dtype=np.float32)
            slot[:n_on] = (amp * np.sin(2 * np.pi * f * t + ph)).astype(np.float32)
            slots.append(slot)
            labels.append((float(f), pi))
    return np.concatenate(slots), labels


def build_plateau_clip(level, fracs=PLATEAU_FRACS, holds_ms=PLATEAU_HOLDS_MS, edges_ms=PLATEAU_EDGES_MS):
    """One SLOT_S slot per (level, sign, hold, edge): a half-cosine rise over the edge, the level held for the hold, the same fall,
    then silence. Returns (clip, [(signed amplitude V, hold ms, edge ms)] per slot)."""
    n_slot = int(SLOT_S * SR)
    slots, labels = [], []
    for frac in fracs:
        for edge in edges_ms:
            n_e = max(2, int(SR * edge / 1000.0))
            rise = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_e) / n_e))
            for hold in holds_ms:
                for sign in (1.0, -1.0):
                    y = np.concatenate([rise, np.ones(int(SR * hold / 1000.0)), rise[::-1]])
                    slot = np.zeros(n_slot, dtype=np.float32)
                    slot[:len(y)] = (sign * frac * level * y).astype(np.float32)
                    slots.append(slot)
                    labels.append((sign * frac * level, hold, edge))
    return np.concatenate(slots), labels


def probe(nam, corners, amp, freqs, binary, size, workers, gpu_bin=None, tier=0, n_tiers=1, ceiling=2.0, n_params=0, gpu_required=False,
          clip_labels=None):
    """Peak matrix [corner, slot] and the slot labels. With gpu_bin the GPU screens and the core re-renders what is near the ceiling.
    clip_labels: a (clip, labels) pair to use instead of the bursts at `amp`."""
    clip, labels = clip_labels if clip_labels is not None else build_clip(freqs, amp)
    if gpu_bin:
        mats = core_infer.tier_peaks(nam, clip, [vals for _, vals in corners], SLOT_S, n_tiers, n_params, binary, gpu_bin, ceiling,
                                     workers, gpu_required=gpu_required)
        return mats[tier], labels
    mat = core_infer.window_peaks(binary, nam, clip, [vals for _, vals in corners], SLOT_S, size=size, workers=workers)
    return mat, labels


def _auto_workers():
    return max(1, min(16, multiprocessing.cpu_count()))


def summarise(mat, corners, labels, ceiling, top=5):
    """(worst, flagged windows, top rows). A row is (peak, corner label, freq Hz)."""
    over = np.argwhere(mat > ceiling)
    order = np.dstack(np.unravel_index(np.argsort(-mat, axis=None), mat.shape))[0][:top]
    rows = [(float(mat[c, s]), corners[c][0], labels[s][0]) for c, s in order]
    return float(mat.max()), int(len(over)), rows, sorted({labels[s][0] for _, s in over})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nam", required=True)
    ap.add_argument("--levels", default="1.0,1.25",
                    help="burst amplitudes as fractions of the trained input peak; those <= 1.0 decide the verdict "
                         "(default %(default)s)")
    ap.add_argument("--ceiling", type=float, default=2.0, help="raw output peak above which a burst fails (default %(default)s)")
    ap.add_argument("--f-lo", type=float, default=80.0)
    ap.add_argument("--f-hi", type=float, default=6000.0)
    ap.add_argument("--config", default=None, help="per-circuit config.toml to use as the trained grid")
    ap.add_argument("--render-parametric", default=None, metavar="PATH")
    ap.add_argument("--engine", choices=["auto", "gpu", "core"], default="auto",
                    help="core: render_parametric. gpu: pnam-train --scan screens every corner and the core re-renders any near the "
                         "ceiling (the core is still required). auto: the core, or the GPU on a machine with 4 CPUs or fewer")
    ap.add_argument("--pnam-train", default=None, metavar="PATH", help="the pnam-train binary for --engine gpu (default: $PNAM_TRAIN, then PATH)")
    ap.add_argument("--no-plateaus", action="store_true", help="skip the held-level probe (see PLATEAU PROBE above)")
    ap.add_argument("--workers", type=int, default=0, help="render processes (default: the CPU count, at most 16)")
    args = ap.parse_args()

    try:
        binary = core_infer.find_binary(args.render_parametric)
        if not binary:
            raise GateError("needs NeuralAmpModelerCore's render_parametric ($RENDER_PARAMETRIC, PATH, --render-parametric)")
        submodels = load_all_submodels(args.nam)
        param_names = submodels[0][1]
        corners, grid_src = _trained_grid(args.nam, param_names, args.config)
        level, level_src = device_input_level(args.nam)
        if not level:
            raise GateError("no per-device input level (need dataset_config.json beside the .nam)")
    except GateError as e:
        print(f"burst probe: cannot run: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"burst probe: cannot load {args.nam}: {e}", file=sys.stderr)
        return 2

    freqs = burst_freqs(args.f_lo, args.f_hi)
    fracs = [float(v) for v in args.levels.split(",") if v.strip()]
    workers = args.workers if args.workers > 0 else _auto_workers()
    sizes = core_infer.tier_sizes(binary, args.nam, len(submodels), len(param_names))
    engine, _ = core_infer.resolve_engine(args.engine, binary, args.pnam_train)
    gpu_bin = core_infer.find_pnam_train(args.pnam_train) if engine == "gpu" else None
    print(f"{Path(args.nam).name}: {len(submodels)} tier(s), {len(corners)} trained corners from {grid_src}; trained input peak "
          f"{level:g} V ({level_src}); {len(freqs)} frequencies {freqs[0]:.0f}-{freqs[-1]:.0f} Hz at 1/12 octave x 2 phases, "
          f"{ON_MS:g} ms hard-gated; ceiling {args.ceiling:g}; core {binary}")

    failed = False
    for frac in fracs:
        for ti, size in enumerate(sizes):
            mat, labels = probe(args.nam, corners, frac * level, freqs, binary, size, workers, gpu_bin, ti, len(sizes),
                                args.ceiling, len(param_names), args.engine == "gpu")
            worst, n_over, rows, bad_freqs = summarise(mat, corners, labels, args.ceiling)
            decisive = frac <= 1.0 + 1e-9
            tag = f"tier {ti + 1} " if len(sizes) > 1 else ""
            head = f"  {tag}burst at {frac:g} x trained peak ({frac * level:.3g} V): worst raw peak {worst:.3f}"
            if n_over == 0:
                print(head + f" -- clean (nothing above {args.ceiling:g})")
                continue
            print(head + f" -- {n_over} burst(s) above {args.ceiling:g}" + ("" if decisive else "  [note: above the trained level]"))
            for p, lab, f in rows:
                print(f"      peak={p:9.3f}  {f:7.0f} Hz  corner={lab}")
            print(f"      frequencies over the ceiling: {bad_freqs[0]:.0f}-{bad_freqs[-1]:.0f} Hz "
                  f"({len(bad_freqs)} of {len(freqs)} steps)")
            failed = failed or decisive
    if not args.no_plateaus:
        pclip, plabels = build_plateau_clip(level)
        print(f"  held levels: +/- {PLATEAU_FRACS[0]:g}-{PLATEAU_FRACS[-1]:g} x trained peak ({PLATEAU_FRACS[0] * level:.3g}-{level:.3g} V), "
              f"holds {', '.join(f'{h:g}' for h in PLATEAU_HOLDS_MS)} ms, edges {', '.join(f'{e:g}' for e in PLATEAU_EDGES_MS)} ms")
        for ti, size in enumerate(sizes):
            mat, labels = probe(args.nam, corners, 0.0, freqs, binary, size, workers, gpu_bin, ti, len(sizes), args.ceiling,
                                len(param_names), args.engine == "gpu", clip_labels=(pclip, plabels))
            over = np.argwhere(mat > args.ceiling)
            tag = f"tier {ti + 1} " if len(sizes) > 1 else ""
            head = f"  {tag}held level: worst raw peak {float(mat.max()):.3f}"
            if len(over) == 0:
                print(head + f" -- clean (nothing above {args.ceiling:g})")
                continue
            print(head + f" -- {len(over)} hold(s) above {args.ceiling:g}")
            order = np.dstack(np.unravel_index(np.argsort(-mat, axis=None), mat.shape))[0][:5]
            for c, sl in order:
                a_v, hold, edge = labels[sl]
                print(f"      peak={mat[c, sl]:9.3f}  {a_v:+.3g} V held {hold:g} ms (edge {edge:g} ms)  corner={corners[c][0]}")
            print(f"      amplitudes over the ceiling: {sorted({round(labels[sl][0], 3) for _, sl in over})[0]:+.3g} to "
                  f"{sorted({round(labels[sl][0], 3) for _, sl in over})[-1]:+.3g} V")
            failed = True
    if failed:
        print(f"\nBURST PROBE: FAIL -- a hard-gated burst at or below the trained input level leaves the output above {args.ceiling:g}, or a held level does (see above)")
        return 1
    print(f"\nBURST PROBE: PASS -- no gated burst or held level up to the trained input level exceeds {args.ceiling:g} at any trained corner")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
