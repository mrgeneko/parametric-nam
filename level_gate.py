#!/usr/bin/env python3
"""Level-response gate for a parametric bundle: the check Chainsmith's own analysis effectively runs.

WHY (2026-12-20). The Mark V release passed the stability scan (clean at its trained 0.53 V peak) yet runs away
above ~0.7 V: a 1 kHz sine at -1 dBFS (a 1 V peak, since sample value == volts in this fleet) gives +143 dB RMS. Chainsmith
measures each model with sines from -40 to 0 dBFS, averages the gain at -12/-6/0 dBFS into `gainDB`, and normalizes by it, so that
one blown-up reading dragged the whole model ~40 dB down and made its dynamic range read 148.7 dB (the next highest model: 50.7).
No metadata can correct that; the model has to behave at 1 V. This gate sweeps the same signal through every tier at the
default knobs, the knob extremes and the trained combinations, and fails a model that:
  * EXPANDS: output rises faster than input by more than --max-expansion dB between any two levels (amps compress; a
    runaway expands by tens of dB); or
  * exceeds --ceiling (raw output peak, default 2.0, i.e. +6 dBFS) at any level up to --top-dbfs (default 0 dBFS = 1 V).
It also reports (never fails on) the dynamic range at the default knobs, the Chainsmith-style gainDB, and metadata gaps
(no input_level_dbu, loudness still the -18.0 placeholder).

Usage:  python level_gate.py --nam MODEL.param.nam [--max-combos 64] [--max-expansion 15] [--ceiling 2.0]
Exit status: 0 PASS, 1 FAIL, 2 cannot run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_common import SR, load_all_submodels, bundle_grid_corners, full_grid_corners
import core_infer
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

FREQ_HZ = 1000.5          # the analysis' bin-aligned test tone
STEADY = 2048             # samples measured at the end of each tone
PRIME = 24000             # samples rendered before the measured window
FLOOR_DB = -80.0          # outputs below this are treated as silence (no expansion verdict from them)


def levels(low=-40.0, top=0.0, step=2.0):
    n = int(round((top - low) / step))
    return [low + i * step for i in range(n + 1)]


def _tone(level_db):
    t = np.arange(PRIME + STEADY) / SR
    return (10 ** (level_db / 20) * np.sin(2 * np.pi * FREQ_HZ * t)).astype(np.float32)


def _rms_db(x):
    return float(10 * np.log10((np.asarray(x, dtype=np.float64) ** 2).mean() + 1e-30))


def sweep(model, knob_sets, level_list, batch=8):
    """Returns (out_db[K, L], peak[K, L]): steady-state output RMS (dBFS) and raw peak, per knob set and level."""
    K, L = len(knob_sets), len(level_list)
    out_db, peak = np.zeros((K, L)), np.zeros((K, L))
    for li, lv in enumerate(level_list):
        tone = torch.from_numpy(_tone(lv)).view(1, 1, -1)
        for k0 in range(0, K, batch):
            ks = knob_sets[k0:k0 + batch]
            cond = torch.tensor(ks, dtype=torch.float32)
            with torch.no_grad():
                raw = model(tone.repeat(len(ks), 1, 1), cond)
                y = core_infer.dc_block(raw)[:, 0].numpy()   # the product's DC blocker
                finite = torch.isfinite(raw).all(dim=-1).all(dim=-1).numpy()
            for i in range(len(ks)):
                out_db[k0 + i, li] = _rms_db(y[i, -STEADY:]) if finite[i] else np.inf
                peak[k0 + i, li] = float(np.abs(y[i, -STEADY:]).max()) if finite[i] else np.inf
    return out_db, peak


def sweep_core(binary, nam, size, knob_sets, level_list, workers=4):
    """The core path: one render_parametric process per (knob setting, level), the product's own signal path (the same
    lead-in as core_infer.window_peaks, so the knobs have settled). Returns (out_db[K, L], peak[K, L]) like sweep()."""
    lead = np.zeros(int(core_infer.LEAD_S * SR), dtype=np.float32)
    K, L = len(knob_sets), len(level_list)
    out_db, peak = np.zeros((K, L)), np.zeros((K, L))

    def one(task):
        k, li = task
        with tempfile.TemporaryDirectory(prefix="level_gate_") as td:
            inp, out = Path(td) / "in.wav", Path(td) / "out.wav"
            sf.write(inp, np.concatenate([lead, _tone(level_list[li])]), SR, subtype="FLOAT")
            cmd = [binary, str(nam), str(inp), str(out), "--knobs", ",".join(f"{v:.9g}" for v in knob_sets[k]),
                   "--block", str(core_infer.BLOCK)]
            if size is not None:
                cmd += ["--size", f"{size:.9g}"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                tail = [ln for ln in r.stderr.splitlines() if "kfd" not in ln][-3:]
                raise RuntimeError(f"render_parametric failed at knobs {knob_sets[k]} (exit {r.returncode}): {' | '.join(tail)}")
            y, _ = sf.read(out, dtype="float32")
            y = y[:, 0] if y.ndim > 1 else y
            if len(y) < STEADY:
                raise RuntimeError(f"render_parametric returned {len(y)} samples at knobs {knob_sets[k]}, expected at least {STEADY}")
            tail = y[-STEADY:]
            if not np.isfinite(tail).all():
                return k, li, np.inf, np.inf
            return k, li, _rms_db(tail), float(np.abs(tail).max())

    tasks = [(k, li) for k in range(K) for li in range(L)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for k, li, db, pk in ex.map(one, tasks):
            out_db[k, li], peak[k, li] = db, pk
    return out_db, peak


BLOCK_WINDOWS = 13        # PRIME + STEADY (26048 samples) padded with silence to this many STEADY-sample windows on the GPU


def sweep_gpu(pnam_train, nam, tier, knob_sets, level_list, device="vulkan"):
    """sweep() on pnam-train --scan: every level's tone, padded with silence at its head so that the steady window is the last
    of BLOCK_WINDOWS, back to back in one clip (the network has no recurrence beyond its receptive field, far shorter than a
    block). The steady window's RMS and peak come from two scans of the same clip, tier `tier` (narrowest first)."""
    pad = BLOCK_WINDOWS * STEADY - (PRIME + STEADY)
    clip = np.concatenate([np.concatenate([np.zeros(pad, dtype=np.float32), _tone(lv)]) for lv in level_list])
    chunk_s = STEADY / SR
    rms = core_infer.gpu_peaks(pnam_train, nam, clip, knob_sets, chunk_s, device, "rms")[tier]
    pk = core_infer.gpu_peaks(pnam_train, nam, clip, knob_sets, chunk_s, device, "peak")[tier]
    last = [BLOCK_WINDOWS * i + BLOCK_WINDOWS - 1 for i in range(len(level_list))]
    return 10 * np.log10(rms[:, last].astype(np.float64) ** 2 + 1e-30), pk[:, last].astype(np.float64)


def expansion_db(level_list, out_row):
    """Largest amount by which output grew beyond input growth between any lower and higher level (dB)."""
    worst, where = 0.0, None
    lv = np.asarray(level_list)
    for i in range(len(lv)):
        if out_row[i] < FLOOR_DB:
            continue
        ex = (out_row[i + 1:] - out_row[i]) - (lv[i + 1:] - lv[i])
        if len(ex) and ex.max() > worst:
            j = i + 1 + int(ex.argmax())
            worst, where = float(ex.max()), (lv[i], lv[j])
    return worst, where


def judge(level_list, out_db, peak, labels, max_expansion, ceiling):
    """List of (kind, label, value, detail) failures."""
    fails = []
    for k, label in enumerate(labels):
        ex, where = expansion_db(level_list, out_db[k])
        if ex > max_expansion:
            fails.append(("expansion", label, ex, f"output grows {ex:.1f} dB faster than input between {where[0]:g} and {where[1]:g} dBFS"))
        pk = float(peak[k].max())
        if not pk <= ceiling:
            lvl = level_list[int(peak[k].argmax())]
            fails.append(("ceiling", label, pk, f"raw output peak {pk:.3g} at {lvl:g} dBFS (ceiling {ceiling:g})"))
    return fails


def knob_sets_for(nam_path, param_names, max_combos, config=None):
    """Knob settings to probe, as the RAW knob values the model takes (the core's --knobs, pnam-train --scan corners and the
    network's conditioning input are all the same numbers). Until 2026-12-24 the trained combinations were rescaled to 0..1 by the
    parameters' min and max, and "all min"/"all max" were 0 and 1: for a model trained on 0.1..1.0 that fed knob values BELOW the
    trained range (a combination at the 0.1 edge went in as 0.0), which the DS-2 model turned into 231 V while the core, given the
    real values, gave 0.2 V."""
    P = len(param_names)
    meta = json.loads(Path(nam_path).read_text())["config"]["submodels"][-1]["model"]["config"]["parametric"]["parameters"]
    lo = [float(m["min"]) for m in meta]
    hi = [float(m["max"]) for m in meta]
    mid = [float(m.get("default", (m["min"] + m["max"]) / 2)) for m in meta]
    sets = [("default knobs", mid), ("all min", lo), ("all max", hi)]
    src = "no trained grid found; default and extreme knobs only"
    corners = None
    if config:
        corners, src = full_grid_corners(config, param_names), f"--config {config}"
    else:
        corners = bundle_grid_corners(nam_path, param_names)
        if corners is not None:
            src = "bundle dataset_params.csv"
        elif (Path(nam_path).parent / "config.toml").exists():
            corners, src = full_grid_corners(str(Path(nam_path).parent / "config.toml"), param_names), "config.toml beside the .nam"
    if corners:
        idx = np.unique(np.linspace(0, len(corners) - 1, min(max_combos, len(corners))).round().astype(int))
        for i in idx:
            label, vals = corners[i]
            sets.append((label, [float(v) for v in vals]))
        src = f"{len(idx)} of {len(corners)} trained combinations from {src}"
    return sets, src


def metadata_notes(nam_path):
    m = json.loads(Path(nam_path).read_text()).get("metadata", {})
    notes = []
    if m.get("input_level_dbu") is None:
        notes.append("metadata has no input_level_dbu (Chainsmith skips input calibration for this model)")
    if m.get("loudness") in (None, -18.0):
        notes.append("metadata loudness is the -18.0 placeholder (set it with set_loudness.py, or train with --loudness-ref)")
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", required=True)
    ap.add_argument("--max-combos", type=int, default=64, help="trained combinations to probe, evenly spread (default %(default)s)")
    ap.add_argument("--max-expansion", type=float, default=15.0, help="fail if output outgrows input by more than this many dB (default %(default)s)")
    ap.add_argument("--ceiling", type=float, default=2.0, help="fail if the raw output peak exceeds this (default %(default)s)")
    ap.add_argument("--top-dbfs", type=float, default=0.0, help="loudest probe level; 0 dBFS = 1 V peak (default %(default)s)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--engine", choices=["auto", "core", "gpu", "torch"], default="auto",
                    help="core: render_parametric, the product's own path. gpu: pnam-train --scan (the same network on the Vulkan "
                         "device). torch: PyTorch on the CPU. auto: the core when its binary is found (as the strict and burst gates "
                         "choose), else the GPU on a machine with 4 CPUs or fewer when pnam-train is found, else torch")
    ap.add_argument("--render-parametric", default=None, metavar="PATH", help="the render_parametric binary for --engine core")
    ap.add_argument("--pnam-train", default=None, metavar="PATH", help="the pnam-train binary for --engine gpu (default: $PNAM_TRAIN, then PATH)")
    ap.add_argument("--workers", type=int, default=0, help="render processes for --engine core (default: the CPU count, at most 16)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    try:
        subs = load_all_submodels(a.nam)
        sets, src = knob_sets_for(a.nam, subs[0][1], a.max_combos, a.config)
    except Exception as e:
        print(f"level gate: cannot load {a.nam}: {e}", file=sys.stderr)
        return 2
    ll = levels(top=a.top_dbfs)
    try:
        engine, core_bin = core_infer.resolve_engine(a.engine, a.render_parametric, a.pnam_train)
    except ValueError as e:
        print(f"level gate: {e}", file=sys.stderr)
        return 2
    trainer = core_infer.find_pnam_train(a.pnam_train) if engine == "gpu" else None
    workers = a.workers or min(16, core_infer._cpu_count())
    sizes = None
    if core_bin:
        try:
            sizes = core_infer.tier_sizes(core_bin, a.nam, len(subs), len(subs[0][1]))
        except RuntimeError as e:
            print(f"level gate: {e}", file=sys.stderr)
            return 2
    labels, knobs = [s[0] for s in sets], [s[1] for s in sets]
    print(f"{Path(a.nam).name}: {len(subs)} tier(s), {len(sets)} knob settings ({src}); "
          f"1 kHz sines {ll[0]:g}..{ll[-1]:g} dBFS ({len(ll)} levels; 0 dBFS = 1 V peak)")
    print(f"inference engine: {engine}" + (f" ({core_bin})" if core_bin else ""))
    failed = False
    for ti, (model, _, ch) in enumerate(subs):
        size = sizes[ti] if sizes else None
        if engine == "core":
            out_db, peak = sweep_core(core_bin, a.nam, size, knobs, ll, workers)
        elif trainer:
            try:
                out_db, peak = sweep_gpu(trainer, a.nam, ti, knobs, ll)
            except RuntimeError as e:
                if a.engine == "gpu":
                    print(f"level gate: {e}", file=sys.stderr)
                    return 2
                trainer = None
                if core_bin:
                    print(f"  note: GPU scan failed ({e}); using the core")
                    out_db, peak = sweep_core(core_bin, a.nam, size, knobs, ll, workers)
                else:
                    print(f"  note: GPU scan failed ({e}); using PyTorch")
                    out_db, peak = sweep(model, knobs, ll)
        else:
            out_db, peak = sweep(model, knobs, ll)
        fails = judge(ll, out_db, peak, labels, a.max_expansion, a.ceiling)
        d = out_db[0]
        ref_levels = [l for l in (-12.0, -6.0, 0.0) if l in ll]
        gain = float(np.mean([d[ll.index(l)] - _rms_db(_tone(l)[-STEADY:]) for l in ref_levels])) + 10.88 if ref_levels else float("nan")
        tag = f"tier {ti + 1} (w{ch})"
        print(f"  {tag}: default-knob dynamic range {d.max() - d.min():.1f} dB; Chainsmith-style gainDB {gain:.1f} "
              f"(normalization {-gain:+.1f} dB)")
        if fails:
            failed = True
            by = {}
            for kind, label, val, det in fails:
                by.setdefault(kind, []).append((val, label, det))
            print(f"  {tag}: FAIL -- {len(fails)} finding(s) over {len({f[1] for f in fails})} knob setting(s)")
            for kind, rows in by.items():
                rows.sort(key=lambda r: -r[0])
                for val, label, det in rows[:5]:
                    print(f"      [{kind}] {label}: {det}")
        else:
            print(f"  {tag}: clean -- worst expansion {max(expansion_db(ll, out_db[k])[0] for k in range(len(labels))):.1f} dB, "
                  f"worst raw peak {peak.max():.3g}")
    for n in metadata_notes(a.nam):
        print(f"  note: {n}")
    if failed:
        print(f"\nLEVEL GATE: FAIL -- the model is not well-behaved up to {ll[-1]:g} dBFS (1 V peak); hosts that probe it there "
              "(Chainsmith's analysis) will mis-normalize it or blow it up")
        return 1
    print(f"\nLEVEL GATE: PASS -- compressive and bounded up to {ll[-1]:g} dBFS on every probed knob setting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
