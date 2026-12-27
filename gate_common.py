"""Shared helpers for the release gates (moved from scan_film_runaway.py on 2026-12-25 when the stability scan was removed).

Model reconstruction from a .nam (load_all_submodels), the device's input level and sweep floor, the trained-grid readers
(bundle_grid_corners, full_grid_corners), and the saved-peaks helpers strict_gate.py's --peaks-from uses.
Nothing here decides pass or fail; the gates do.
"""
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from param_train import ParametricA2, parametric_ctor_kwargs
from run_pipeline import load_config
from gen_dataset_from_schx import grid_combinations

SR = 48000


def load_all_submodels(nam_path: str):
    """Every submodel in the container, narrowest first (SlimmableContainer's own storage
    order, ascending by max_value) -- see the module docstring for why ALL of them, not just
    the widest. Returns a list of (model, param_names, channels) tuples, one per tier."""
    d = json.loads(Path(nam_path).read_text())
    subs = d["config"]["submodels"]
    out = []
    for sub in subs:
        channels = sub["model"]["config"]["layers"]
        parametric = sub["model"]["config"]["parametric"]
        param_metas = parametric["parameters"]
        param_names = [p["name"] for p in param_metas]
        weights = sub["model"]["weights"]
        # LoRA rank, cond-encoder width and the FiLM gamma/beta bound are all declared in the
        # parametric block; parametric_ctor_kwargs reads them in one place for every reader.
        # Absent keys mean the plain model, so every older export is unchanged.
        model = ParametricA2(channels=channels, num_params=len(param_names),
                             **parametric_ctor_kwargs(parametric))
        expected = model.weight_count()
        if len(weights) != expected:
            raise SystemExit(f"{nam_path}: weight count mismatch ({len(weights)} vs {expected}) "
                              f"-- export format assumption may not hold for this file")
        model.load_weights(weights)
        model.eval()
        out.append((model, param_names, channels))
    return out


def knob_bounds(nam_path: str, param_names):
    """Each knob's trained (min, max) from the .nam's own parametric metadata, in param_names
    order. The model's conditioning input takes REAL knob values, so the 0/1 hypercube must be
    mapped onto these: probing literal 0.0 when a knob was trained on 0.05..1.0 or 0.1..1.0
    measures extrapolation below the trained range (an Orange that peaks at 0.47 at its real
    minimum read 8,424 at literal 0)."""
    d = json.loads(Path(nam_path).read_text())
    metas = d["config"]["submodels"][0]["model"]["config"]["parametric"]["parameters"]
    by_name = {m["name"]: (float(m["min"]), float(m["max"])) for m in metas}
    return [by_name[n] for n in param_names]


def hypercube_corners(param_names, max_full_corners: int = 512, bounds=None):
    """All-min, all-max, each knob solo-extreme (rest at 0.5), center, PLUS the full
    binary hypercube (every knob independently at 0.0 or 1.0, 2**n corners; all-min/
    all-max are 2 of them, deduped below).

    Used to be solo-only. That missed a real corner: the tweed-style amp's Full shipped blowup
    was two volume knobs at min held SIMULTANEOUSLY with three tone knobs at max -- solo
    holds every OTHER knob at 0.5 (center), never at another extreme, so a mixed
    some-low-some-high corner was never scanned. 2**n is exponential; capped at
    max_full_corners (default 512, up to 9 params) so a many-knob device doesn't silently
    balloon this -- pass a smaller cap (it'll raise) if that's ever hit intentionally.

    bounds: optional per-knob (min, max), same order as param_names. The 0/0.5/1 positions are
    then mapped onto each knob's trained range (labels still say 0/1 = trained min/max).
    Without it the values are the literal 0.0/0.5/1.0, which is outside the trained range
    for any knob whose minimum is above 0 -- see knob_bounds()."""
    corners = _hypercube_corners_unit(param_names, max_full_corners)
    if bounds is None:
        return corners
    return [(label, [lo + v * (hi - lo) for v, (lo, hi) in zip(vals, bounds)])
            for label, vals in corners]


def _hypercube_corners_unit(param_names, max_full_corners):
    n = len(param_names)
    corners = [("all-min", [0.0] * n), ("all-max", [1.0] * n), ("center", [0.5] * n)]
    for i, name in enumerate(param_names):
        lo = [0.5] * n; lo[i] = 0.0
        hi = [0.5] * n; hi[i] = 1.0
        corners.append((f"{name}=0-solo", lo))
        corners.append((f"{name}=1-solo", hi))

    if n:
        n_full = 2 ** n
        if n_full > max_full_corners:
            raise ValueError(f"full hypercube would be {n_full} corners (> max_full_corners="
                             f"{max_full_corners}) for {n} params")
        seen = {tuple(v) for _, v in corners}
        for bits in itertools.product((0.0, 1.0), repeat=n):
            vals = list(bits)
            key = tuple(vals)
            if key in seen:
                continue
            seen.add(key)
            corners.append((",".join(f"{nm}={'1' if b else '0'}"
                                     for nm, b in zip(param_names, bits)), vals))
    return corners


#: Assumed sweep floor when a bundle carries no excitation recipe to derive one from. 40 Hz
#: is the value 13 of the 15 recipe-carrying bundles record (the other two record 80). Chosen
#: over "no filter" because the committed reference is built at 15 Hz on the assumption the
#: scan narrows it per device -- leaving it unfiltered probes below anything in the fleet.
FALLBACK_SWEEP_FLOOR_HZ = 40.0


def device_sweep_floor(nam_path):
    """The lowest frequency this device's excitation deliberately covers, in Hz.

    Returns (floor_hz, source) or (None, None).

    WHY THE PROBE MUST BE HIGH-PASSED PER DEVICE (2026-09-17). build_excitation.py sweeps its
    amplitude-stepped chirps from --chirp-f0 upward; below that the excitation carries only
    whatever incidental content the --sweep-file segment happens to have, at whatever level it
    happens to be. So chirp_f0 is the bottom of the band training deliberately covers, and a
    reference clip reaching below it probes a band the model was never taught -- which reads as
    instability but is just absence of training signal.

    That is not hypothetical: a fixed 20 Hz probe floor made a published Mesa Orange w4 read 341
    on a SUSTAINED 20 Hz tone while being clean from 45 Hz up and clean on real playing, because
    20 Hz sits in the transition band of the 18 Hz capture-chain high-pass. Raising the clip's own
    floor to 40 Hz fixed that -- but 40 is not right either: this fleet already records floors of
    40 AND 80 Hz (marshall-the-guv-nor, proco-rat), and build_excitation.py's default moved to 15
    in 98cbb16. Any single hardcoded number is wrong for part of the fleet in one direction or the
    other, so derive it.

    Reads the bundle's dataset_config.json recipe. Accepts both key spellings: `chirp_f0` (current)
    and `sweep_f0` (pre-c03f54b rename), since published bundles carry a mix.
    """
    cfg_path = Path(nam_path).parent / "dataset_config.json"
    if not cfg_path.exists():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return None, None
    args = ((cfg.get("input") or {}).get("build_recipe") or {}).get("args") or {}
    for key in ("chirp_f0", "sweep_f0"):
        v = args.get(key)
        if v:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if f > 0:
                return f, f"bundle recipe {key}={f:g} Hz"
    return None, None


def device_input_level(nam_path):
    """The peak input level this device was TRAINED at, in volts. Returns (level, source).

    WHY THE SCAN MUST SCALE PER DEVICE (2026-09-17). A reference clip has one absolute
    amplitude, but this fleet's excitations are sized per circuit by the knee+sat95 onset
    metric and span 122x -- 0.44 V for a Mesa RED gain-master, 53.8 V for a 5-knob Orange.
    Running every model against the same raw clip therefore over-drives some and barely
    tickles others. Measured: the bundled 1.5 V reference is 3.4x hot for the RED, whose w4
    median peak reads 2291 instead of 0.569 -- a ~4000x artefact of out-of-distribution level,
    not a property of the model -- while for a 53.8 V device the same clip is 36x too QUIET.
    Scaling restored the check's discrimination: 8 flagged windows vs 222.

    Source order, most authoritative first:
      1. the bundle's dataset_config.json `input.peak` -- the actual excitation the model was
         fit to. Authoritative, and present in every release_run.sh bundle.
      2. the .nam's own metadata.input_level_dbu -> V0dBFS. Works for a bare .nam, but it is a
         DIFFERENT QUANTITY (volts per digital full-scale, read off the .schx's Circuit.Input)
         and param_train._input_level_dbu's own docstring calls it an assumption rather than a
         measurement -- so it is a fallback that warns, not a peer.
    Returns (None, None) when neither is available; the caller then leaves the clip alone.
    """
    cfg_path = Path(nam_path).parent / "dataset_config.json"
    if cfg_path.exists():
        try:
            peak = (json.loads(cfg_path.read_text()).get("input") or {}).get("peak")
            if peak and float(peak) > 0:
                return float(peak), "bundle dataset_config.json input.peak"
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    try:
        meta = json.loads(Path(nam_path).read_text()).get("metadata") or {}
        dbu = meta.get("input_level_dbu")
        if dbu is not None:
            v0dbfs = (0.7746 * (10.0 ** (float(dbu) / 20.0))) * math.sqrt(2.0)
            if v0dbfs > 0:
                return v0dbfs, "metadata.input_level_dbu (ASSUMED nominal, not the training level)"
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return None, None


def bundle_grid_corners(nam_path, param_names):
    """The exact trained combinations, read from the published bundle's own dataset_params.csv.

    WHY THIS IS THE DEFAULT (2026-09-17). The reduced hypercube_corners() set probes every knob
    at literal 0.0/1.0 regardless of what the device was actually trained on -- and most grids
    do not reach those values. Scanning there measures EXTRAPOLATION, not instability, and
    reports it in the same units as a real defect. Measured cost of that confusion on one
    afternoon's fleet scan: a Dumble variant read 43x and a 5-knob Mesa read 47,461x at
    out-of-grid corners, while both are 0/16 and 0/576 across their real grids. Three of nine
    flagged bundles were false alarms on that basis alone.

    A published bundle already carries the answer -- release_run.sh stages dataset_params.csv
    beside the .nam -- so unlike full_grid_corners() this needs no --config and no access to
    the training repo. Returns None when there is no bundle CSV to read (a bare .nam), leaving
    the caller to fall back and SAY SO rather than silently extrapolate.
    """
    csv_path = Path(nam_path).parent / "dataset_params.csv"
    if not csv_path.exists():
        return None
    try:
        with open(csv_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    if not rows or any(n not in rows[0] for n in param_names):
        return None
    out, seen = [], set()
    for r in rows:
        try:
            vals = [float(r[n]) for n in param_names]
        except (TypeError, ValueError):
            return None
        key = tuple(vals)
        if key in seen:
            continue
        seen.add(key)
        out.append((",".join(f"{n}={v:g}" for n, v in zip(param_names, vals)), vals))
    return out or None


def full_grid_corners(config_path, param_names):
    """The FULL Cartesian product of --config's own [knobs] grid -- the exact combinations
    gen_dataset_from_schx.py rendered for training (e.g. 972 for Tweed), not a reduced sample.
    Needs --config because a .nam's own metadata only carries min/max/default per knob
    (config.parametric.parameters), not the discrete grid VALUES actually trained on --
    that's a gen_dataset_from_schx.py/config.toml-level fact this tool has no other way to recover.
    """
    cfg = load_config(Path(config_path))
    knob_ranges = {}
    for entry in cfg.get("ranges", []):
        name, vals = entry.split("=", 1)
        knob_ranges[name.strip()] = [float(v) for v in vals.split(",")]
    missing = [n for n in param_names if n not in knob_ranges]
    if missing:
        raise SystemExit(f"--config's [knobs] is missing {missing} (has: {list(knob_ranges)}) "
                         f"-- the .nam's own parameters are {param_names}")
    combos = grid_combinations(param_names, knob_ranges)  # dicts keyed by param_names already
    return [(",".join(f"{n}={p[n]:g}" for n in param_names), [p[n] for n in param_names])
            for p in combos]
