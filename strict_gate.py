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
         [--ceiling 1.0] [--chunk-s 5.0] [--batch-size 8] [--config config.toml] [--workers N]

The work is split into (clip, tier, slice-of-corners) tasks and run across --workers worker processes
(default: the CPU count, at most 16; 1 runs serially). Workers are separate processes, each loading its own copy
of the model and single-threaded, so the speed-up is
close to linear in workers. The verdict and the printed lines do not depend on the worker count.

--peaks-from FILE reuses the window peaks scan_film_runaway.py --peaks-out saved for the same model, clip, level and corners
(the release runs both gates on the first clip), and computes only the clips and tiers that file does not cover. A file that
does not match on any of those is ignored, with a note, and everything is computed.

Exit status: 0 = PASS (every window of every tier, corner and clip is at or below the ceiling),
1 = FAIL, 2 = cannot run (no trained grid, unreadable input).
"""
import argparse
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_film_runaway import (SR, load_all_submodels, device_sweep_floor, device_input_level,
                               bundle_grid_corners, full_grid_corners, FALLBACK_SWEEP_FLOOR_HZ,
                               peaks_fingerprint, load_peaks)
import core_infer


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


# The job description this process scans against: set directly by main() when running serially, and by
# _init_worker() in each worker process (workers are spawned, not forked: torch has threads by the time
# main() runs, and forking a multi-threaded process can deadlock).
_JOB = {}
DEFAULT_MAX_WORKERS = 16


def _scan_slice(task):
    """Scan corners[lo:hi] of one (clip, tier) over every chunk. Returns (worst, over) with each entry
    (peak, chunk, corner_index, label); the caller merges slices and breaks ties exactly as the serial loop would."""
    ref_i, tier_i, lo, hi = task
    x = _JOB["clips"][ref_i]
    model = _JOB["submodels"][tier_i][0]
    corners, ceiling, bs, chunk_n = _JOB["corners"], _JOB["ceiling"], _JOB["batch"], _JOB["chunk_n"]
    worst, over = None, []
    for c in range(len(x) // chunk_n):
        seg = torch.from_numpy(x[c * chunk_n:(c + 1) * chunk_n]).float()
        for b0 in range(lo, hi, bs):
            batch = corners[b0:min(b0 + bs, hi)]
            inp = seg.view(1, 1, -1).repeat(len(batch), 1, 1)
            cond = torch.tensor([vals for _, vals in batch], dtype=torch.float32)
            with torch.no_grad():
                pk = core_infer.torch_peaks(model(inp, cond))   # the product's DC blocker; non-finite = inf
            for i, (label, _) in enumerate(batch):
                p = float(pk[i])
                entry = (p, c, b0 + i, label)
                if worst is None or p > worst[0] or (p == worst[0] and entry[1:3] < worst[1:3]):
                    worst = entry
                if p > ceiling:
                    over.append(entry)
    return worst, over


def _init_worker(nam, clips, corners, ceiling, batch, chunk_n):
    torch.set_num_threads(1)
    _JOB.update(clips=clips, submodels=load_all_submodels(nam), corners=corners, ceiling=ceiling,
                batch=batch, chunk_n=chunk_n)


def _summarise_matrix(mat, labels, ceiling):
    """The same (worst, over) a _scan_slice over every corner would return, from a saved [corners, chunks] matrix."""
    n_corners, n_chunks = mat.shape
    top = float(np.nanmax(mat))
    cs, idx = np.where(mat.T == top)               # chunk-major: the first (chunk, corner) that reaches the max
    k = min(range(len(cs)), key=lambda j: (int(cs[j]), int(idx[j])))
    worst = (top, int(cs[k]), int(idx[k]), labels[int(idx[k])])
    ii, cc = np.where(mat > ceiling)
    over = [(float(mat[i, c]), int(c), int(i), labels[int(i)]) for i, c in zip(ii, cc)]
    return worst, over


def _reusable_peaks(path, nam, reference, x, floor, chunk_s, labels, n_tiers, engine, ceiling=None):
    """Per-tier matrices from a --peaks-from file if it fits this clip exactly, else None (and why, on stdout)."""
    try:
        meta, saved_labels, mats = load_peaks(path)
    except Exception as e:
        print(f"  note: {path} cannot be read ({e}); computing")
        return None
    want = peaks_fingerprint(nam, reference, x, floor, chunk_s, labels, engine)
    diff = [k for k, v in want.items() if meta.get(k) != v]
    if diff or len(mats) != n_tiers or saved_labels != labels:
        print(f"  note: {path} is for a different {', '.join(diff) or 'tier count or corner list'}; computing")
        return None
    if engine == "gpu" and ceiling is not None:
        # the file's GPU windows below `confirmed_above` were never re-rendered on the core; a stricter ceiling here needs them confirmed
        confirmed = meta.get("confirmed_above")
        if confirmed is None or confirmed > core_infer.GPU_SCREEN_FRACTION * ceiling:
            print(f"  note: {path} was confirmed on the core only above {confirmed if confirmed is not None else 'nothing'}, "
                  f"not the {core_infer.GPU_SCREEN_FRACTION * ceiling:.3g} this ceiling needs; computing")
            return None
    return mats


def _run_tasks(tasks, workers, init_args):
    """Results in task order. workers > 1 uses a pool of spawned processes; one worker or task runs here."""
    if workers > 1 and len(tasks) > 1:
        with multiprocessing.get_context("spawn").Pool(min(workers, len(tasks)), _init_worker, init_args) as pool:
            return pool.map(_scan_slice, tasks, chunksize=1)
    return [_scan_slice(t) for t in tasks]


def _auto_workers():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(DEFAULT_MAX_WORKERS, n))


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
    ap.add_argument("--engine", choices=["auto", "gpu", "core", "torch"], default="auto",
                    help="what runs the model: NeuralAmpModelerCore's render_parametric (the product's own path; faster per core), "
                         "pnam-train --scan on the GPU (screens every corner, the core re-renders any near the ceiling), or PyTorch. "
                         "auto (default): the core when its binary is found, else PyTorch; the GPU first on a machine with 4 CPUs or fewer")
    ap.add_argument("--pnam-train", default=None, metavar="PATH", help="the pnam-train binary for --engine gpu (default: $PNAM_TRAIN, then PATH)")
    ap.add_argument("--render-parametric", default=None, metavar="PATH", help="the render_parametric binary for --engine core")
    ap.add_argument("--peaks-from", default=None, metavar="FILE.npz",
                    help="window peaks saved by scan_film_runaway.py --peaks-out; reused for a clip only when the model, clip, "
                         "level, high-pass, window length and corner list all match (otherwise recomputed)")
    ap.add_argument("--workers", type=int, default=0,
                    help="worker processes (default 0: the CPU count, at most %d; 1: serial). Does not change the verdict"
                         % DEFAULT_MAX_WORKERS)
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

    torch.set_num_threads(1)

    workers = args.workers if args.workers > 0 else _auto_workers()
    clips = []
    for ref in args.reference:
        x, sr = sf.read(ref, dtype="float32")
        if x.ndim > 1:
            x = x[:, 0]
        if sr != SR:
            print(f"strict gate: {ref} is {sr} Hz, expected {SR}", file=sys.stderr)
            return 2
        x, floor_used, level, src = _preprocess(x, args.nam, args.sweep_floor)
        x = core_infer.pad_to_chunks(x, int(args.chunk_s * SR))   # judge the last partial window too
        clips.append((x, floor_used, level, src))
    chunk_n = int(args.chunk_s * SR)
    clip_arrays = [c[0] for c in clips]
    _JOB.update(clips=clip_arrays, submodels=submodels, corners=corners, ceiling=args.ceiling,
                batch=args.batch_size, chunk_n=chunk_n)

    # slices of a few batches each: small enough to balance across workers, big enough to amortise the dispatch
    step = max(args.batch_size, -(-len(corners) // (workers * 3)) // args.batch_size * args.batch_size)
    slices = [(lo, min(lo + step, len(corners))) for lo in range(0, len(corners), step)]
    labels = [lb for lb, _ in corners]
    engine, core_bin = core_infer.resolve_engine(args.engine, args.render_parametric, args.pnam_train)
    gpu_bin = core_infer.find_pnam_train(args.pnam_train) if engine == "gpu" else None
    print(f"inference engine: {engine}" + (f" ({gpu_bin}, confirmed on {core_bin or 'nothing'})" if gpu_bin else f" ({core_bin})" if core_bin else ""))
    by_key, reused = {}, set()
    if args.peaks_from:
        for r, ref in enumerate(args.reference):
            mats = _reusable_peaks(args.peaks_from, args.nam, ref, clips[r][0], clips[r][1], args.chunk_s, labels, len(submodels), engine, args.ceiling)
            if mats is not None:
                for t, mat in enumerate(mats):
                    by_key[(r, t)] = [_summarise_matrix(mat, labels, args.ceiling)]
                reused.add(Path(ref).name)
    if reused:
        print(f"reusing the saved window peaks for: {', '.join(sorted(reused))}")
    if engine in ("core", "gpu"):
        for r in range(len(clips)):
            if all((r, t) in by_key for t in range(len(submodels))):
                continue
            print(f"rendering {Path(args.reference[r]).name}: {len(corners)} corners x {len(submodels)} tier(s) on the {engine}"
                  + (f", {workers} process(es)" if engine == "core" else ""))
            mats = core_infer.tier_peaks(args.nam, clips[r][0], [vals for _, vals in corners], args.chunk_s, len(submodels),
                                         len(param_names), core_bin, gpu_bin, args.ceiling, workers,
                                         gpu_required=args.engine == "gpu")
            for t, mat in enumerate(mats):
                if (r, t) not in by_key:
                    by_key[(r, t)] = [_summarise_matrix(mat, labels, args.ceiling)]
    tasks = [(r, t, lo, hi) for r in range(len(clips)) for t in range(len(submodels)) for lo, hi in slices
             if (r, t) not in by_key]
    if tasks:
        print(f"{len(tasks)} tasks on {min(workers, len(tasks))} worker process(es)")
        results = _run_tasks(tasks, workers, (args.nam, clip_arrays, corners, args.ceiling, args.batch_size, chunk_n))
        for (r, t, _, _), res in zip(tasks, results):
            by_key.setdefault((r, t), []).append(res)

    failures = []
    for ref_i, ref in enumerate(args.reference):
        x, floor_used, level, src = clips[ref_i]
        n_chunks = len(x) // chunk_n
        print(f"\n-- clip {Path(ref).name}: {len(x)/SR:.0f} s, {n_chunks} chunks, "
              f"high-pass {floor_used:g} Hz, input level {level:g} V ({src})")
        for tier_i, (model, _, channels) in enumerate(submodels):
            parts = by_key[(ref_i, tier_i)]
            cands = [w for w, _ in parts if w is not None]
            # the serial loop kept the first strictly-greater peak in (chunk, corner) order
            wp, wc, _, wlabel = max(cands, key=lambda e: (e[0], -e[1], -e[2]))
            over = sorted((e for _, o in parts for e in o), key=lambda e: (-e[0], e[1], e[2]))
            tag = f"w{channels}"
            if over:
                print(f"  tier {tier_i + 1} ({tag}): FAIL -- {len(over)} window(s) over {args.ceiling:g}; "
                      f"worst peak {wp:.3f} at {wlabel}, t={wc*args.chunk_s:.0f}s")
                for p, c, _, label in over[:5]:
                    print(f"      peak={p:8.3f}  corner={label}  t={c*args.chunk_s:.0f}-{(c+1)*args.chunk_s:.0f}s")
                failures.append((ref, tag, len(over)))
            else:
                print(f"  tier {tier_i + 1} ({tag}): clean -- worst raw peak {wp:.3f} "
                      f"at {wlabel}, t={wc*args.chunk_s:.0f}s")

    if failures:
        print(f"\nSTRICT GATE: FAIL -- {sum(n for *_, n in failures)} window(s) over {args.ceiling:g} "
              f"across {len(failures)} tier/clip combination(s)")
        return 1
    print(f"\nSTRICT GATE: PASS -- every window of every tier and corner is at or below {args.ceiling:g} "
          f"with the limiter off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
