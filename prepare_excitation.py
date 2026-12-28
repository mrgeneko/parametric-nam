#!/usr/bin/env python3
"""Wire measured saturation onset directly to excitation building -- backend-agnostic
(--backend {livespice,ngspice,ngspice-deck,ltspice-deck}, see render_backends.py). Closes the
manual human-in-the-loop
gap that's existed between find_saturation_point.py and build_excitation.py: until now,
someone had to read an onset number by hand and pick --sweep-peak/--chirp-levels themselves
(this is literally how every existing config's excitation was sized, e.g. the non-midpoint-default pedal's "peak sized
from a direct Gain=0.5-vs-1.0 output-V-vs-input-V sweep" config comment).

NAMING (2026-09-10): --sweep-file (was --real-clip) follows TONE3000's own term for this style
of file (tone3000.com/create/capture calls it a "sweep signal") -- it is often itself a
synthesized capture sweep (e.g. T3K-sweep-v3.wav), not a real-playing recording. build_
excitation.py's OWN internally-generated tones are called "chirps" instead, specifically so
the two concepts (an externally-supplied file vs. an internally-synthesized tone) don't share
a name -- see that module's docstring.

Runs find_saturation_point() at EVERY corner of the knob grid (reusing check_transient_
coverage.py's own _corners() -- the same all-min/all-max/center/solo-extreme/full-hypercube
set that tool checks against, not just one hand-picked knob setting), takes the WORST-CASE
(highest) onset across them, derives --chirp-levels (a staged ramp up to `--margin` x
worst-case onset) and --sweep-peak (a fraction of worst-case onset), and invokes
build_excitation.py with them. Refuses to build (raises) if any corner's onset can't be
determined, rather than silently building against a partial result -- same "refuse to guess"
convention as preflight.py/check_transient_coverage.py.

After building, running check_transient_coverage.py (livespice or --backend ngspice-deck) is
still worth doing as an independent gate before training -- and it is a REAL gate, not a
formality. This tool derives its levels from onset numbers measured at a SET OF PROBED POINTS,
and onset is not monotonic in the knobs, so the grid's true worst corner need not be one of
them: Mesa Dual Rectifier ORANGE's worst (23.177 V, Bass=min with the others centred) is 1.27x
the highest of all 32 hypercube vertices. --sweep-peak-frac (default 1.3) buys headroom
against that; --sample-grid N buys coverage of it. A clean check is expected, not guaranteed --
and both Mesa channels FAILED one on 2026-09-04 against an excitation whose peak was
hand-picked rather than measured at all.

Usage:
  livespice: python prepare_excitation.py --backend livespice \\
      --config ~/work/parametric-nam-models/pedals/DEVICE/config.toml \\
      --sweep-file examples/synthetic-sweep.wav --output ~/work/tmp/DEVICE_excitation.wav

  ngspice:   python prepare_excitation.py --backend ngspice-deck \\
      --pedal-dir ~/work/parametric-devices/pedals --module gen_ocd_ngspice \\
      --range "Gain=0.1,0.5,0.9" --range "Tone=0.2,0.5,0.8" --fixed-params "Volume=1.0" \\
      --sweep-file examples/synthetic-sweep.wav \\
      --output ~/work/tmp/ocd_excitation.wav
"""
import argparse
import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_pipeline import load_config, set_input_line  # noqa: E402
from sizing_inputs import inputs_record  # noqa: E402
import scaffold_checks  # noqa: E402
from check_transient_coverage import resolve_sample_grid, _corners, _sample_interior  # noqa: E402
from cpu_topology import physical_cpu_count  # noqa: E402
from capture_chain import (add_cli_args as _cc_add_cli_args, resolve as _cc_resolve,  # noqa: E402
                           cache_tag)
from find_saturation_point import (find_saturation_point, findpeak_cache_key,  # noqa: E402
                                    cache_findpeak, scratch_dir, _linear_region_top)
from render_backends import (AcmBackend, LiveSpiceBackend, NgspiceBackend, LtspiceBackend,  # noqa: E402
                             NgspiceSchxBackend, parse_conv, conv_cache_tag)


PRE_FIX_METHOD = "pre-2026-09-12/99pct-of-max"


def method_summary(rows) -> str:
    """How this run's onsets were derived, across every probed corner.

    A sizing pass can mix freshly measured corners with cache hits written by older code, so
    this reports a MIXTURE rather than collapsing to the first method found -- claiming an
    internal consistency the run does not have is worse than no field at all. An absent method
    is not "unknown": it identifies the pre-2026-09-12 99%-of-max rule, which is the thing a
    reader most needs to spot.
    """
    seen = sorted({(r.get("method") or PRE_FIX_METHOD) for r in rows}) or [PRE_FIX_METHOD]
    return seen[0] if len(seen) == 1 else "MIXED: " + ", ".join(seen)



def solver_identity(backend_name: str) -> str:
    """A fingerprint of the RENDERER SOURCE REVISION, so onsets measured on different machines
    can be proven comparable before they are merged.

    WHY SOURCE REVISION AND NOT A BINARY HASH. The first version of this hashed the
    livespice_cli executable, which is wrong on a heterogeneous fleet and wrong in a way that
    makes distributed sizing unusable: measured 2026-09-17 across four workers all built from
    the SAME source (livespice-cli 7234f0c, submodule 134d5c07), the binaries hashed to four
    different values -- b39e8050, b6fb0e60, 41bd0bb8, 0bda53ab -- because arm64 Macs and x86
    Linux boxes do not produce identical executables from identical code. A merge gated on
    binary equality would have refused every cross-architecture run, i.e. exactly the runs
    sharding exists for.

    What actually needs to agree is the SOLVER, and that is the git revision of livespice-cli
    plus its LiveSPICE submodule. The submodule is the load-bearing half: enabling
    SimulateCapacitances was unsolvable ("Failed to eliminate differentials from system of
    equations") until it moved to 134d5c0, which adds capacitor currents as system variables.
    Two of five machines in this fleet were on an older build as recently as this month, and a
    single corner measured by such a build silently mis-sizes the whole device -- the merge
    picks ONE number, the worst-case onset, out of every corner measured anywhere.

    Returns a marker rather than raising when the revision cannot be read, so the merge
    REFUSES rather than crashing mid-render after hours of work.
    """
    if backend_name == "acm":
        from render_backends import acm_solver_identity
        return acm_solver_identity()
    if backend_name != "livespice":
        return f"{backend_name}:unidentified"
    import subprocess
    for repo in (Path.home() / "work/livespice-cli", Path("/opt/livespice-cli")):
        if not (repo / ".git").exists():
            continue
        try:
            head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10)
            sub = subprocess.run(["git", "-C", str(repo), "submodule", "status"],
                                 capture_output=True, text=True, timeout=10)
            if head.returncode == 0:
                h = head.stdout.strip()[:12]
                subrev = ""
                for line in sub.stdout.splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2 and "LiveSPICE" in parts[1]:
                        subrev = parts[0].lstrip("+-U")[:12]
                        break
                return f"livespice:{h}+{subrev or 'nosub'}"
        except (OSError, subprocess.SubprocessError):
            continue
    return "livespice:UNKNOWN"


def shard_corners(corners, spec):
    """The [LOW, HIGH] slice of `corners` by index modulo TOTAL -- shard.py's shared contract.

    Deliberately the same modulo striping gen_dataset_from_schx.py uses rather than
    contiguous blocks: corner cost here is wildly uneven (a corner whose sweep starts above
    the saturation onset re-sweeps over a 100x extended range), so contiguous blocks would
    hand one machine a run of slow corners. Striping mixes fast and slow across shards.
    """
    from shard import parse_shard
    low, high, total = parse_shard(spec)
    return [(i, c) for i, c in enumerate(corners) if low <= (i % total) <= high]


def merge_onset_shards(paths):
    """Combine per-shard onset files into one ordered row list, refusing anything incomplete.

    Three assertions, each guarding a way a distributed sizing run goes wrong SILENTLY:
      * solver identity must agree across shards -- see solver_identity().
      * every corner index 0..N-1 must appear EXACTLY once. A missing index means a shard
        died and the worst-case onset is computed from a hole; a duplicate means two shards
        overlapped and the run is not what it claims.
      * the corner TOTAL must agree across shards, so shards from two different grids (a
        config edited mid-run) cannot be stitched together.
    """
    rows, seen, totals, solvers = {}, set(), set(), set()
    for p in paths:
        d = json.loads(Path(p).read_text())
        totals.add(d["corner_total"]); solvers.add(d["solver"])
        for r in d["rows"]:
            i = r["index"]
            if i in seen:
                raise SystemExit(f"corner index {i} appears in more than one shard -- shards "
                                 f"overlap; re-dispatch with disjoint --shard specs")
            seen.add(i); rows[i] = r
    if len(solvers) > 1:
        raise SystemExit(f"shards were measured by DIFFERENT renderer builds ({sorted(solvers)}) "
                         f"-- onsets are not comparable and the worst-case pick would be "
                         f"meaningless. Rebuild every worker to the same revision and re-run.")
    if "livespice:UNKNOWN" in solvers:
        raise SystemExit("could not fingerprint the renderer binary on at least one worker -- "
                         "refusing to merge onsets that cannot be proven comparable.")
    if len(totals) > 1:
        raise SystemExit(f"shards disagree on the corner count ({sorted(totals)}) -- they were "
                         f"measured against different grids; re-dispatch from one config.")
    total = totals.pop()
    gaps = sorted(set(range(total)) - seen)
    if gaps:
        raise SystemExit(f"{len(gaps)} corner(s) missing from the merge (first: {gaps[:8]}) -- "
                         f"a shard did not finish. The worst-case onset would be computed from "
                         f"an incomplete set; re-run the missing shard(s).")
    return [rows[i] for i in range(total)]


# Default for onset pruning (see plan_onset_refinement). On by default since 2026-10-04: a
# replay of 437 floor-limited corners from 13 cached sizing batches (other amps) would have
# skipped the downward extension for 385 of them (88%). The Powerball E645 is the known
# exception -- every one of its corners is floor-limited, so nothing prunes and it costs one
# extra no-extension pass; use --min-start-v (or --sweep-start-v) for that case.
DEFAULT_PRUNE_ONSET_MARGIN = 0.5
# held levels (build_excitation._plateaus), as fractions of the top chirp level: evenly spread, because the chirp ladder is geometric
# and leaves a 9 dB gap just where the Boss DS-2's runaway began (1.0-2.0 V between chirps at 1.07 and 3.0 V)
PLATEAU_FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
# the chirp ladder, as fractions of the margined max onset (passed as --chirp-levels)
CHIRP_LEVEL_FRACS = (0.25, 0.5, 0.75, 1.0)
# When the top chirp is more than this many times the worst onset, the linear ladder above leaves everything between the onset and
# the lowest step unexercised (a 0.75 V first step on a circuit that saturates at 5 mV), so the levels are spaced geometrically from
# the onset up to the top instead, at most LOG_LADDER_STEP apart (a factor, 4 = 12 dB), 4 to 6 levels.
LOG_LADDER_RATIO = 10.0
LOG_LADDER_STEP = 4.0
LOG_LADDER_MAX_LEVELS = 6
# A top chirp under this fraction of the input ceiling is refused unless --allow-low-top is given
LOW_TOP_FRACTION = 0.1


def chirp_ladder(chirp_max, worst):
    """The chirp levels (volts, ascending): the linear 25/50/75/100% ladder, or a geometric one from the worst onset up to the top
    when the top is more than LOG_LADDER_RATIO times the onset."""
    if worst <= 0 or chirp_max / worst <= LOG_LADDER_RATIO:
        return [round(chirp_max * f, 4) for f in CHIRP_LEVEL_FRACS]
    import math
    ratio = chirp_max / worst
    n = min(LOG_LADDER_MAX_LEVELS, max(len(CHIRP_LEVEL_FRACS), math.ceil(math.log(ratio) / math.log(LOG_LADDER_STEP)) + 1))
    return [round(chirp_max * ratio ** (-(n - 1 - i) / (n - 1)), 4) for i in range(n)]


def knee_at_floor(sat):
    """True when a find-peak curve's linear region is NOT resolved: the knee is still at the
    lowest probe, so the true knee lies below the sweep floor. Same test find_saturation_point
    uses to decide whether to extend downward -- computed from the stored curve, so cache
    entries written before this existed classify correctly too."""
    curve = (sat or {}).get("curve")
    if not curve or len(curve) < 2:
        return False
    return _linear_region_top([tuple(p) for p in curve]) == curve[0][0]


def plan_onset_refinement(pass1, margin):
    """Decide which corners need the expensive downward extension after a no-extension pass.

    `pass1` is {corner_index: (onset_v_or_None, sat)}. Returns (floor_idx, refine_idx,
    resolved_max): floor_idx = corners whose knee sits at the sweep floor; resolved_max = the
    highest onset among corners whose knee WAS found inside the sweep (None if there are none);
    refine_idx = the floor-limited corners that still need extending.

    WHY THIS IS SAFE. The excitation is sized from the MAXIMUM onset over all corners. A
    floor-limited corner's pass-1 onset is already a real number (its saturation level lies
    inside the sweep); extension only refines the knee below it. So a floor-limited corner
    whose pass-1 onset is well below the highest resolved onset cannot become the maximum and
    is not extended. `margin` (e.g. 0.5) is the safety factor on that comparison -- extension
    moves the ceiling median a little, so we refine anything within 1/margin of the maximum.
    A corner whose pass-1 onset is None is ALWAYS refined (never pruned on missing data), and
    if no corner is resolved at all there is no maximum to compare to, so every floor-limited
    corner is refined. Never prunes more than the data supports."""
    floor_idx = {i for i, (o, s) in pass1.items() if o is None or knee_at_floor(s)}
    resolved = [o for i, (o, s) in pass1.items() if i not in floor_idx and o is not None]
    resolved_max = max(resolved) if resolved else None
    refine = sorted(i for i in floor_idx
                    if pass1[i][0] is None or resolved_max is None
                    or pass1[i][0] >= margin * resolved_max)
    return floor_idx, refine, resolved_max


def worst_case_onset(backend, identity, cache_extra, knob_ranges, fixed, tmp,
                      peak_max_v=40.0, no_cache=False, full_hypercube=None, quiet=False,
                      lead_silence_s=0.0, max_corners=None, sample_grid=0, capture=None,
                      corner_workers=1, shard=None, emit_onsets=None, backend_name="livespice",
                      min_start_v=1e-9, start_v=0.005,
                      prune_onset_margin=DEFAULT_PRUNE_ONSET_MARGIN):
    """Find the worst-case (highest) saturation onset across every corner of knob_ranges.
    Reuses find_saturation_point.py directly (not check_transient_coverage.check_coverage --
    that function's pass/fail comparison against a transient_peak doesn't apply to this
    direction, only its per-corner onset detection would, so this calls the shared onset-
    finder and corner-generator directly instead of routing through a check meant for a
    different question). Raises if any corner's onset couldn't be determined -- see module
    docstring's "refuse to guess"."""
    corners = _corners(knob_ranges, full_hypercube=full_hypercube, max_corners=max_corners)
    corners = _sample_interior(knob_ranges, corners, sample_grid)
    corner_total = len(corners)
    # SHARDED MODE: measure only this slice and write it out; do NOT size. The worst-case
    # onset is a max over EVERY corner, so a shard sizing from its own slice would produce a
    # confidently wrong peak. Sizing happens once, after --merge-onsets proves the set complete.
    shard_index = None
    if shard:
        picked = shard_corners(corners, shard)
        shard_index = [i for i, _ in picked]
        corners = [c for _, c in picked]
        if not quiet:
            print(f"  shard {shard}: {len(corners)} of {corner_total} corners")
    if not quiet:
        # full_hypercube is now TRI-STATE (None = default/full, False = the deprecated
        # structural-only set, True = legacy callers), so a bare truthiness test mislabels the
        # default path: passing None printed "reduced hypercube set" for a run that had just
        # probed the full 32-vertex cube plus 64 interior points. Caught on the RED re-size,
        # 2026-09-04 -- harmless to the numbers, actively misleading to whoever reads the log.
        if full_hypercube is False:
            kind = "structural-only, DEPRECATED"
        elif sample_grid:
            kind = f"full binary hypercube + {sample_grid} interior grid point(s)"
        elif max_corners is not None:
            kind = f"budgeted, max {max_corners}"
        else:
            kind = "full binary hypercube"
        print(f"  {len(corners)} corners ({kind} set)")
    # CORNER-LEVEL PARALLELISM (2026-09-17). Corners are independent -- the adaptive
    # range-extension inside find_saturation_point() is per-corner and never reads another
    # corner's result -- so they parallelise cleanly. Previously this loop was strictly
    # serial: scaffold_config.py passes --workers to its truncation phase (12 renders at
    # once) and then nothing here, so onset measurement ran ~2 renders deep on a machine
    # with 12 cores. On a 141-corner device (6 knobs: 77 corner + 64 interior) whose every
    # corner needed the 100x range extension, that was ~2 hours.
    #
    # PER-CORNER TMP IS MANDATORY, not tidiness. find_saturation_point()'s sweep names its
    # render files `fp_{i}` from a counter created fresh per call, so two concurrent corners
    # both write fp_0, fp_1, ... If they shared `tmp` they would silently overwrite each
    # other's renders and return onsets measured from the wrong audio -- a wrong EXCITATION
    # PEAK for the device, with nothing failing. Each corner therefore gets its own subdir.
    #
    # Concurrency is a PRODUCT, not a sum: find_saturation_point already fans out its
    # amplitude points (workers=8 by default), so corner_workers x that must stay near the
    # core count or the machine thrashes -- the same workers x batch-size pathology
    # strict_gate.py's --batch-size help documents. Hence sweep workers are divided
    # down as corner_workers rises, keeping the product roughly constant.
    sweep_workers = max(1, 8 // max(1, corner_workers))

    def _measure(idx_label_vals, amp_executor=None, min_start=None, key_suffix=""):
        idx, (label, vals) = idx_label_vals
        params = dict(vals); params.update(fixed)
        # key_suffix keeps a prune pass-1 result (no downward extension) from being served to,
        # or overwriting, a normal full-extension result for the same corner.
        cpath = findpeak_cache_key(identity, params, cache_extra + key_suffix)
        if cpath.exists() and not no_cache:
            sat = json.loads(cpath.read_text())
        else:
            ctmp = Path(tmp) / f"corner_{idx:04d}{key_suffix}" if corner_workers > 1 else tmp
            if corner_workers > 1:
                Path(ctmp).mkdir(parents=True, exist_ok=True)
            sat = find_saturation_point(backend, params, str(ctmp), max_v=peak_max_v,
                                         lead_silence_s=lead_silence_s, capture=capture,
                                         workers=sweep_workers, executor=amp_executor,
                                         min_start_v=(min_start_v if min_start is None else min_start),
                                         start_v=start_v)
            cache_findpeak(cpath, sat)
        return label, params, sat

    def _report(label, sat, done, total):
        onset = sat.get("onset_99pct_input_v") if sat else None
        if not quiet:
            onset_str = "NONE (not reached)" if onset is None else f"{onset:.3f} V"
            prefix = f"  [{done}/{total}]" if corner_workers > 1 else "  "
            print(f"{prefix} {label:16} onset={onset_str:>10}", flush=True)
        return onset

    # Results are REPORTED as they land but STORED by index. Printing on completion keeps a
    # long run legible -- an earlier version collected everything before printing a line,
    # which on a 141-corner device meant no output at all for over an hour. Storing by index
    # keeps `rows` in corner order regardless of completion order, so the artifact and the
    # worst-case pick do not depend on scheduling.
    # FIXED (2026-09-19), was KNOWN OPEN BUG (2026-09-18): this nested-executor path (an outer
    # corner-level ThreadPoolExecutor whose workers each called find_saturation_point(), which
    # spun up its OWN inner ThreadPoolExecutor for the amplitude sweep) was observed to
    # DEADLOCK outright -- not slow, not thrashing, genuinely hung: `sample`'d a stuck process
    # and found the main thread and every worker thread parked in
    # `_PySemaphore_Wait`/`_pthread_cond_wait`, waiting on a semaphore nothing was going to
    # signal. Root-caused 2026-09-19: total subprocess concurrency is IDENTICAL between
    # --corner-workers 1 (safe) and --corner-workers >1 (buggy) -- both peak at 8 renders at
    # once, since sweep_workers = 8 // corner_workers. The one variable that actually differs
    # is whether more than one ThreadPoolExecutor is ever ALIVE, or being CONSTRUCTED, from a
    # non-main worker thread at the same time -- with corner_workers>1, every corner-worker
    # thread used to build its own separate inner pool concurrently, hitting
    # concurrent.futures.thread's process-global bookkeeping (the shared atexit/
    # _threads_queues registration every Executor.__init__/shutdown touches) from multiple
    # threads at once. Fix: build ONE shared amplitude-level pool here, in the main thread,
    # BEFORE any corner-worker thread starts, sized to the same total peak concurrency
    # (corner_workers x sweep_workers) as before, and pass it into every find_saturation_point()
    # call via `executor=` -- see that function's own `executor` docstring. No ThreadPoolExecutor
    # is now ever constructed from a worker thread. --corner-workers 1 is untouched (it never
    # had more than one pool alive to begin with) and remains a safe fallback if this
    # resurfaces in some other shape.
    def _run_pass(items, min_start=None, key_suffix=""):
        """Measure `items` ([(corner_index, corner), ...]); returns {corner_index: (label,
        params, sat, onset)}. One pass is the whole old loop; pruning runs two."""
        out = {}
        if corner_workers > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            amp_pool_size = max(1, corner_workers * sweep_workers)
            with ThreadPoolExecutor(max_workers=amp_pool_size) as amp_ex, \
                 ThreadPoolExecutor(max_workers=corner_workers) as ex:
                futs = {ex.submit(_measure, it, amp_ex, min_start, key_suffix): it[0] for it in items}
                for n, fut in enumerate(as_completed(futs), 1):
                    label, params, sat = fut.result()
                    out[futs[fut]] = (label, params, sat, _report(label, sat, n, len(items)))
        else:
            for n, it in enumerate(items, 1):
                label, params, sat = _measure(it, None, min_start, key_suffix)
                out[it[0]] = (label, params, sat, _report(label, sat, n, len(items)))
        return out

    all_items = list(enumerate(corners))
    pruned_idx = set()
    # Pruning needs (a) the whole corner set in one process -- a shard cannot see the global
    # maximum -- and (b) an extension to skip: if min_start_v >= start_v the sweep never
    # extends downward, so pass 1 would just be the normal run.
    if prune_onset_margin is not None and shard_index is not None:
        if not quiet:
            print("  onset pruning skipped under --shard: it compares each corner to the "
                  "maximum over ALL corners, which one shard cannot see.")
        prune_onset_margin = None
    if prune_onset_margin is not None and min_start_v >= start_v:
        prune_onset_margin = None
    if prune_onset_margin is None:
        res = _run_pass(all_items)
    else:
        # PASS 1: every corner with NO downward extension (min_start = start_v => the
        # extension loop breaks at once). Costs one 20-point sweep per corner.
        if not quiet:
            print(f"  onset pass 1: {len(all_items)} corner(s), no downward extension ...")
        res = _run_pass(all_items, min_start=start_v, key_suffix="|prune-pass1")
        floor_idx, refine_idx, resolved_max = plan_onset_refinement(
            {i: (r[3], r[2]) for i, r in res.items()}, prune_onset_margin)
        pruned_idx = floor_idx - set(refine_idx)
        if not quiet:
            print(f"  pruning: {len(floor_idx)} corner(s) have the knee at the sweep floor; resolved "
                  f"max onset = " + ("none" if resolved_max is None else f"{resolved_max:.4f} V")
                  + f"; extending {len(refine_idx)}, skipping {len(pruned_idx)} (pass-1 onset < "
                  f"{prune_onset_margin:g} x that max, so extension cannot make them the worst case)")
        if refine_idx:
            res.update(_run_pass([(i, corners[i]) for i in refine_idx]))
    results = [res[i] for i in range(len(corners))]


    rows = []
    for ci, (label, params, sat, onset) in enumerate(results):
        rows.append({"corner": label, "params": params, "onset_v": onset,
                     # The input at which this corner's output peaks (its ceiling): what the
                     # chirp ramp must reach to drive the amp to full output.
                     "top_decade_slope": (sat["top_decade_slope"] if sat and "top_decade_slope" in sat
                                          else _top_decade_slope(sat["curve"]) if sat and sat.get("curve") else None),
                     "robust_ceiling_rms": (sat.get("robust_ceiling_rms") if sat else None),
                     "sweep_top_v": (max(a for a, _ in sat["curve"]) if sat and sat.get("curve") else None),
                     # Present only when pruning skipped this corner's downward extension: its
                     # onset is the pass-1 (no-extension) value, deliberately not refined.
                     **({"pruned_unrefined": True} if ci in pruned_idx else {}),
                     # Recorded per corner, not once per run: a sizing pass can mix freshly
                     # measured corners with cache hits, and if those were written by different
                     # code the run is not internally consistent. Better to see the mixture in
                     # the artifact than to infer it later from build dates and plausibility.
                     "knee_v": (sat or {}).get("knee_v"),
                     "method": (sat or {}).get("onset_method"),
                     # Output level (dB) at fixed probe inputs, read off the same sweep curve at no extra cost:
                     # feeds the level-spread and knob-sensitivity checks (scaffold_checks.py).
                     "level_probe": scaffold_checks.level_probe(sat)})
    if emit_onsets:
        for n, r in enumerate(rows):
            r["index"] = shard_index[n] if shard_index is not None else n
        Path(emit_onsets).write_text(json.dumps(
            {"corner_total": corner_total, "solver": solver_identity(backend_name),
             "shard": shard, "rows": rows}, indent=2))
        print(f"wrote {len(rows)} onset row(s) to {emit_onsets} "
              f"(solver {solver_identity(backend_name)}) -- NOT sized; merge with "
              f"--merge-onsets to size once across every shard")
        return None, rows
    missing = [r for r in rows if r["onset_v"] is None]
    if missing:
        raise RuntimeError(
            f"no saturation onset found at corner(s) {[r['corner'] for r in missing]} -- "
            f"refusing to build an excitation against a partial/failed result. "
            f"find_saturation_point already extends the sweep DOWNWARD when it starts above "
            f"the onset, so reaching here means either every render at that corner failed, or "
            f"the onset is below the extension floor. Run the corner directly and look at the "
            f"curve before assuming --peak-max-v (the sweep CEILING) is what needs raising -- "
            f"on a high-gain circuit it is the floor that matters.")
    peaks, why = _peak_check(rows)
    for r, ok, w in zip(rows, peaks, why):
        r["peaks"] = ok
        if not ok:
            print(f"  EXCLUDED {r['corner']}: {w}")
    warns = _plateau_warnings(rows)
    for r in rows:
        if r["peaks"] and r["corner"] in warns:
            r["plateau_warning"] = warns[r["corner"]]
            print(f"  WARNING {r['corner']}: {warns[r['corner']]}")
    kept = [r for r in rows if r["peaks"]]
    if not kept:
        raise RuntimeError("no corner reached a plateau that sizing can trust -- refusing to size")
    worst = max(r["onset_v"] for r in kept)
    return worst, rows


STILL_RISING_SLOPE = 0.05   # log-log slope over the top decade above which the output is still climbing


def _top_decade_slope(curve):
    """Least-squares slope of log(output) on log(input) over the top decade of a saturation curve
    [(in_v, out_rms), ...]. A plateau is ~0; a curve still climbing at the top of the sweep is
    clearly positive. None if fewer than 3 points lie in that decade."""
    if not curve:
        return None
    top = max(a for a, _ in curve)
    pts = [(math.log(a), math.log(r)) for a, r in curve if a >= top / 10 and r > 0]
    if len(pts) < 3:
        return None
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pts) / sxx


PLATEAU_WARN_RATIO = 4.0   # a kept corner whose plateau is this far from the median corner's is warned about


def _plateau_warnings(rows):
    """Warnings (never exclusions) for kept corners whose plateau level is implausibly far from the
    median corner's. A diverged solution sits far above the rest; a genuinely low-output setting sits
    below them, and is still a valid saturation curve (see the Studio City 7222 low cluster)."""
    import statistics
    ceils = [r["robust_ceiling_rms"] for r in rows if r.get("robust_ceiling_rms")]
    if len(ceils) < 3:
        return {}
    med = statistics.median(ceils)
    out = {}
    for r in rows:
        rc = r.get("robust_ceiling_rms")
        if rc and (rc > PLATEAU_WARN_RATIO * med or rc < med / PLATEAU_WARN_RATIO):
            out[r["corner"]] = (f"plateau {rc:.3g} V RMS is outside {PLATEAU_WARN_RATIO:g}x of the median corner "
                                f"({med:.3g} V RMS): kept, but check this setting's curve")
    return out


def _peak_check(rows):
    """Which corners are excluded from sizing? Returns (ok_flags, reasons).

    A corner is rejected only when its output is measured to be still rising over the top decade of
    the sweep (log-log slope above STILL_RISING_SLOPE: it never peaks). A corner with no slope
    diagnostic, or with too few points in that decade to judge, is kept: there is no evidence against
    it. Output level alone is NOT a reason (a corner that saturates lower is a real setting). The
    argmax input is not used: on a plateau it is decided by ripple (find_saturation_point documents
    this). Implausible plateaus are reported by _plateau_warnings, never excluded here."""
    ok, why = [], []
    for r in rows:
        slope = r.get("top_decade_slope")
        if slope is not None and slope > STILL_RISING_SLOPE:
            reason = (f"never peaks: output still rising (log-log slope {slope:.3f} over the top decade "
                      f"of the sweep; plateau judged above {STILL_RISING_SLOPE})")
        else:
            reason = ""
        ok.append(not reason)
        why.append(reason)
    return ok, why

def _parse_ranges(range_args):
    knob_ranges = {}
    for entry in range_args:
        name, vals = entry.split("=", 1)
        knob_ranges[name.strip()] = [float(v) for v in vals.split(",")]
    return knob_ranges


def _parse_fixed(fixed_str):
    fixed = {}
    for kv in filter(None, (s.strip() for s in (fixed_str or "").split(","))):
        k, v = kv.split("="); fixed[k.strip()] = float(v)
    return fixed


def _setup(args):
    """Returns (backend, identity, cache_extra, knob_ranges, fixed, lead_silence_s, label,
    capture) -- `capture` last, resolved from CLI+config (see capture_chain.resolve)."""
    # Resolve from CLI+defaults FIRST so every backend branch has a chain; the livespice
    # branch re-resolves once its config is loaded. Initialising to None instead would
    # silently DISABLE the chain on the deck backends, which never load a config.
    _capture = _cc_resolve(args)
    if args.backend in ("livespice", "acm"):
        is_acm = args.backend == "acm"
        if args.config:
            cfg = load_config(Path(args.config))
            _capture = _cc_resolve(args, cfg)
            schx = str(cfg["schx"])
            oversample = args.oversample or cfg.get("oversample", 2 if is_acm else 8)
            knob_ranges = _parse_ranges(cfg.get("ranges", []))
            fixed = _parse_fixed(cfg.get("fixed_params"))
        else:
            if not args.schx or not args.range:
                sys.exit(f"--backend {args.backend} needs --config, or --schx + --range")
            schx = args.schx
            oversample = args.oversample or (2 if is_acm else 8)
            knob_ranges = _parse_ranges(args.range)
            fixed = _parse_fixed(args.fixed_params)
        if not knob_ranges:
            sys.exit("no [knobs]/--range entries -- nothing to check corners over")
        if is_acm:   # the .acmod beside the schematic is part of what is measured
            oversample = 2 if str(oversample).lower() == "auto" else int(oversample)   # a config says "auto": the onset does not move with the rate, probe at 2x
            from render_backends import require_current_acm_circuit
            require_current_acm_circuit(schx)
            from acm_knobs import acm_steps
            _cfg = cfg if args.config else {}
            steps, speaker = acm_steps(_cfg.get("steps"), knob_ranges), _cfg.get("speaker")
            backend = AcmBackend(schx, oversample=oversample, iterations=args.iterations, steps=steps, speaker=speaker)
            from check_transient_coverage import acm_onset_cache_parts
            identity, cache_extra = acm_onset_cache_parts(
                schx, oversample, args.iterations, args.peak_max_v, args.min_start_v,
                args.sweep_start_v, steps=steps, speaker=speaker, capture=_capture)
        else:
            backend = LiveSpiceBackend(schx, oversample=oversample, iterations=args.iterations)
            identity = Path(schx).read_bytes()
            cache_extra = (f"os={oversample}|it={args.iterations}|maxv={args.peak_max_v}"
                           f"|minv={args.min_start_v}|startv={args.sweep_start_v}"
                           f"|solver={solver_identity('livespice')}") + cache_tag(_capture)
        return backend, identity, cache_extra, knob_ranges, fixed, 0.0, Path(schx).name, _capture
    if args.backend == "ngspice-deck":
        if not (args.pedal_dir and args.module and args.range):
            sys.exit("--backend ngspice-deck needs --pedal-dir, --module, and --range")
        sys.path.insert(0, os.path.abspath(args.pedal_dir))
        mod = importlib.import_module(args.module)
        knob_ranges = _parse_ranges(args.range)
        fixed = _parse_fixed(args.fixed_params)
        backend = NgspiceBackend(mod.build_deck, probe_node=args.probe_node,
                                  maxstep=args.maxstep, parallel_sims=args.parallel_sims)
        identity = Path(mod.__file__).read_bytes()
        # The BACKEND NAME and maxstep must be in this key. Without the name, ngspice-deck and
        # ltspice-deck produced an IDENTICAL one -- same identity (the generator module's bytes)
        # and the same "maxv=..." extra -- so one simulator's onset was served to the other. Not a
        # corner case: docs/backends.md says ltspice-deck exists for a device whose ngspice deck
        # cannot converge, i.e. THE SAME MODULE through both. Without maxstep, the sweep from 3e-6
        # down to 3e-8 that the same doc describes gets the first value's answers back every time.
        #
        # The livespice extra is deliberately NOT changed: it carries "os=..|it=.." which no deck
        # backend emits, so it cannot collide with either, and touching it would invalidate every
        # cached entry in the fleet to fix a bug it does not have.
        cache_extra = (f"backend=ngspice-deck|maxstep={args.maxstep}|maxv={args.peak_max_v}"
                       f"|minv={args.min_start_v}|startv={args.sweep_start_v}"
                       f"|solver={solver_identity('ngspice-deck')}") + cache_tag(_capture)
        return backend, identity, cache_extra, knob_ranges, fixed, args.lead_silence_s, args.module, _capture
    if args.backend == "ltspice-deck":
        if not (args.pedal_dir and args.module and args.range):
            sys.exit("--backend ltspice-deck needs --pedal-dir, --module, and --range")
        sys.path.insert(0, os.path.abspath(args.pedal_dir))
        mod = importlib.import_module(args.module)
        knob_ranges = _parse_ranges(args.range)
        fixed = _parse_fixed(args.fixed_params)
        backend = LtspiceBackend(mod.build_deck, tap=args.probe_node,
                                 maxstep=args.maxstep, parallel_sims=args.parallel_sims,
                                 out_scale=args.out_scale, timeout=args.ltspice_timeout)
        identity = Path(mod.__file__).read_bytes()
        cache_extra = (f"backend=ltspice-deck|maxstep={args.maxstep}|maxv={args.peak_max_v}"
                       f"|minv={args.min_start_v}|startv={args.sweep_start_v}"
                       f"|solver={solver_identity('ltspice-deck')}") + cache_tag(_capture)
        # No lead_silence_s: LTspice's .ic/uic hints replace the need for a cold-start
        # settling lead-in -- see ltspice_spicelib.py's docstring.
        return backend, identity, cache_extra, knob_ranges, fixed, 0.0, args.module, _capture
    if args.backend == "ngspice":
        # Same schx/--config convention as livespice -- this is the GENERIC schx-translated
        # path (ngspice/schx_to_ngspice.py via NgspiceSchxBackend), for a circuit whose .schx
        # exists but whose LiveSPICE render diverges under real signal (e.g. a fuzz pedal with a
        # tight DC-coupled feedback loop -- see its recorded backend verdicts, a .backends.toml
        # or the circuit file's `backend_validity`). Not to be
        # confused with ngspice-deck, which is for a device with NO .schx counterpart at all.
        if args.config:
            cfg = load_config(Path(args.config))
            _capture = _cc_resolve(args, cfg)
            schx = str(cfg["schx"])
            oversample = args.oversample or cfg.get("oversample", 2)
            knob_ranges = _parse_ranges(cfg.get("ranges", []))
            fixed = _parse_fixed(cfg.get("fixed_params"))
            conv = parse_conv(args.conv if args.conv is not None else cfg.get("conv"))
        else:
            if not args.schx or not args.range:
                sys.exit("--backend ngspice needs --config, or --schx + --range")
            schx = args.schx
            oversample = args.oversample or 2
            knob_ranges = _parse_ranges(args.range)
            fixed = _parse_fixed(args.fixed_params)
            conv = parse_conv(args.conv)
        if not knob_ranges:
            sys.exit("no [knobs]/--range entries -- nothing to check corners over")
        backend = NgspiceSchxBackend(schx, oversample=oversample, conv=conv)
        identity = Path(schx).read_bytes()
        # backend=ngspice in the key: without it this would share livespice's "os=..|it=.."
        # extra on the SAME schx identity, serving a raw-node livespice onset to an ngspice
        # caller (or vice versa) -- the exact hazard --backend ngspice-deck's own comment
        # above documents for ngspice-deck vs ltspice-deck. conv_cache_tag guards the same
        # hazard for a device-model override (e.g. a corrected transistor fit): an onset
        # measured under one --conv must not be served to a caller expecting a different one.
        cache_extra = (f"backend=ngspice|os={oversample}|maxv={args.peak_max_v}"
                      f"|minv={args.min_start_v}|startv={args.sweep_start_v}"
                      f"|solver={solver_identity('ngspice')}"
                      + cache_tag(_capture) + conv_cache_tag(conv))
        # lead_silence_s IS needed here, same as ngspice-deck: this is ngspice under the hood
        # (schx_to_ngspice.py's generated .cir, not a hand-written deck, but the same solver),
        # so it has the same cold-start settling behaviour grid_adequacy.py's own --backend
        # ngspice already applies uniformly regardless of which ngspice path it is.
        return (backend, identity, cache_extra, knob_ranges, fixed, args.lead_silence_s,
               Path(schx).name, _capture)
    sys.exit(f"unknown --backend {args.backend!r}")


def build_parser():
    """The command-line parser, shared with check_input_headroom.py so both tools build the
    same backend, identity and cache key from one place (see _setup)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True,
                    choices=["livespice", "acm", "ngspice", "ngspice-deck", "ltspice-deck"])

    # livespice
    ap.add_argument("--config", help="[livespice] per-circuit TOML (same as run_pipeline.py --config)")
    ap.add_argument("--schx", help="[livespice] alternative to --config: circuit file directly")
    ap.add_argument("--oversample", type=int, default=None, help="[livespice] default: config's own, else 8")
    ap.add_argument("--iterations", type=int, default=256, help="[livespice]")

    # ngspice
    ap.add_argument("--pedal-dir", help="[ngspice-deck] directory containing --module, added to sys.path")
    ap.add_argument("--module", help="[ngspice-deck] module exposing build_deck, e.g. gen_ocd_ngspice")
    ap.add_argument("--probe-node", default="OUT", help="[ngspice-deck] node/tap to render and measure")
    ap.add_argument("--maxstep", type=float, default=3e-6, help="[ngspice-deck]")
    ap.add_argument("--parallel-sims", type=int, default=physical_cpu_count(),
                    help="[ngspice-deck] PHYSICAL core count by default (not os.cpu_count()'s "
                         "logical/SMT count) -- see cpu_topology.py's docstring.")
    ap.add_argument("--ltspice-timeout", type=float, default=None,
                    help="[ltspice-deck] per-render wall ceiling in seconds. Default: scales with clip duration AND --parallel-sims (see ltspice_spicelib.default_timeout), deliberately generous because a too-short ceiling does not error -- it reports every render as a convergence failure. On hardware slower than this was tuned on (older CPU, spinning disk, throttled or busy machine) set LTSPICE_TIMEOUT_SCALE=<multiplier> rather than passing a number here per run.")
    ap.add_argument("--lead-silence-s", type=float, default=3.0,
                     help="[ngspice-deck] silence prepended before each saturation-sweep probe tone "
                          "-- see this repo's README ('Known issue: excitation needs a silent "
                          "lead-in')")
    ap.add_argument("--keep-scratch", action="store_true",
                    help="keep this run's intermediate renders instead of deleting them on "
                         "exit (they go to ~/.cache/parametric-nam/prepare_excitation_scratch). For debugging "
                         "a bad render; off by default because these are write-only files "
                         "nothing reads back.")
    ap.add_argument("--out-scale", type=float, default=0.05,
                     help="[ltspice-deck] LTspice .wave output is +/-1V-PCM-bounded -- see "
                          "ltspice_spicelib.py's docstring")

    # shared corner/knob specification (both backends; --config covers this for livespice)
    ap.add_argument("--range", action="append", default=[],
                     help="NAME=v1,v2,... one knob's grid values, used to generate corners "
                          "(repeatable). Required for ngspice; alternative to --config for "
                          "livespice.")
    ap.add_argument("--fixed-params", default="", help="NAME=VAL,... held fixed at every corner")
    ap.add_argument("--no-full-hypercube", action="store_true",
                     help="DEPRECATED, prefer --max-corners. Drops to the structural corners only "
                          "(solo + all-min/all-max/center), which cannot represent a MIXED "
                          "some-knobs-low-others-high corner AT ALL -- the blind spot that shipped "
                          "the tweed blowup and, on 2026-09-04, sized Duke of Tone's excitation "
                          "short at three Gain=lo,Volume=lo corners. Warns when used.")
    ap.add_argument("--sample-grid", type=int, default=None, metavar="N",
                     help="AUTO by default (interior_sample_budget: ~1.5x the corner "
                          "count, capped 64) -- 0 disables. Corners are a HEURISTIC and have "
                          "been shown insufficient twice: Mesa Orange's 5-knob grid had its "
                          "true worst onset 1.27x above every one of 32 vertices, and its "
                          "2-knob Gain x Master grid had an interior cell at 11.18 V against "
                          "a worst CORNER of 1.76 V -- 6.3x. Sizing from corners alone there "
                          "produced an excitation that could not drive 2 of 25 probed cells "
                          "into saturation at all, and the transient gate correctly refused "
                          "the render (2026-09-12). Onset is not monotonic in the knobs, so "
                          "its maximum over the grid need not sit at a vertex; only probing "
                          "the interior MEASURES it. Deterministic, so a sizing run and a "
                          "later coverage check agree.")
    ap.add_argument("--max-corners", type=int, default=None,
                     help="cap the TOTAL corner count, sampling the hypercube deterministically "
                          "when it does not all fit, instead of abandoning it. Use this rather "
                          "than --no-full-hypercube for a many-knob device: same budget, but it "
                          "still reaches mixed corners (a 16-knob config at --max-corners 48 gets "
                          "13 of them; --no-full-hypercube gets 0).")
    ap.add_argument("--peak-max-v", type=float, default=40.0,
                     help="find_saturation_point sweep ceiling -- the 40V default suits an "
                          "amp; lower it (e.g. 3-5) for a small pedal circuit")
    ap.add_argument("--sweep-start-v", type=float, default=0.005,
                     help="find_saturation_point's initial sweep floor (default: %(default)s, "
                          "matching that function's own start_v default). Raise this for a "
                          "circuit with an ACTIVE internal supply whose own ripple floor sits "
                          "ABOVE the default -- --min-start-v alone cannot fix that case, since "
                          "it only bounds downward EXTENSION below this starting point, and "
                          "extension is never reached if the very first probe point is already "
                          "ripple-contaminated. Set above your circuit's own measured near-"
                          "silent output floor (with margin) -- see --min-start-v's help for "
                          "how to measure that floor directly and the Vox AC30 (sag ac) case "
                          "that motivated both flags.")
    ap.add_argument("--min-start-v", type=float, default=1e-9,
                     help="find_saturation_point's downward-extension floor (default: "
                          "%(default)s, matching that function's own default). Raise this for "
                          "a circuit with an ACTIVE internal supply (an AC-driven sag/rectifier "
                          "network, --backend livespice's FRONTEND=ac style) rather than ideal "
                          "DC rails -- such a circuit generates a small amount of its OWN "
                          "output (ripple) completely independent of the input signal, so as "
                          "the sweep extends toward ever-smaller inputs, measured gain "
                          "(output/input) diverges without bound and NEVER finds a genuine "
                          "linear region -- the sweep exhausts every extension decade and "
                          "reports the floor itself as 'the onset', sizing an excitation at "
                          "~0V (silent). Found 2026-09-20 on the Vox AC30 Top Boost (sag ac): "
                          "even after cutting the supply's own ripple ~17x (reservoir caps "
                          "4.7/22uF -> 47/470uF), residual ripple (~0.04V RMS) still triggered "
                          "this at the default 1e-9V floor -- no amount of realistic supply "
                          "filtering makes a truly-AC-coupled circuit's ripple exactly zero, so "
                          "the floor itself needs raising above it, not chased downward "
                          "forever. Set this above your circuit's own measured near-silent "
                          "output floor (with margin) -- a probe at a genuinely tiny input "
                          "(e.g. 1e-6 V) on the ACTUAL circuit tells you that floor directly.")
    _cc_add_cli_args(ap)
    ap.add_argument("--conv", default=None,
                    help="[ngspice] device-model convergence/fidelity overrides key=val,... "
                         "(same format gen_dataset_from_schx.py --conv uses; e.g. "
                         "bjt_vaf=102.207,bjt_rb=173.312 for a real datasheet-fitted "
                         "transistor). Default: --config's own `conv` field.")
    ap.add_argument("--shard", metavar="LOW-HIGH/TOTAL",
                    help="measure only the corners whose index modulo TOTAL falls in "
                         "[LOW, HIGH] -- shard.py's shared contract, same as "
                         "gen_dataset_from_schx.py. Requires --emit-onsets and SKIPS sizing: "
                         "the worst-case onset is a max over EVERY corner, so a shard that "
                         "sized from its own slice would produce a confidently wrong "
                         "excitation peak. Striping (modulo), not contiguous blocks, because "
                         "corner cost is wildly uneven -- a corner whose sweep starts above "
                         "the onset re-sweeps over a 100x extended range.")
    ap.add_argument("--emit-onsets", metavar="PATH",
                    help="write this run's measured onsets as JSON instead of sizing. Carries "
                         "the corner total, each row's GLOBAL corner index, and a fingerprint "
                         "of the renderer binary so --merge-onsets can refuse mismatched work.")
    ap.add_argument("--merge-onsets", nargs="+", metavar="PATH",
                    help="combine --emit-onsets files from every shard, verify completeness "
                         "and solver agreement, then size ONCE from the full set. Refuses on a "
                         "missing or duplicated corner index, a solver-build mismatch, or a "
                         "corner-count disagreement -- each of which would otherwise yield a "
                         "silently mis-sized excitation.")
    ap.add_argument("--corner-workers", type=int, default=None, metavar="N",
                    help="measure this many knob corners concurrently (default: auto, "
                         "physical_cpu_count()//4 capped at 6). Corners are independent, so this is the "
                         "main lever on sizing wall-clock: the loop was serial until "
                         "2026-09-17, which left onset measurement ~2 renders deep on a "
                         "12-core machine and cost ~2h on a 141-corner device. Concurrency is "
                         "a PRODUCT -- find_saturation_point() already fans out its amplitude "
                         "points -- so raising this divides the per-sweep workers down to keep "
                         "the total near the core count. 1 restores the old serial behaviour.")
    ap.add_argument("--no-cache", action="store_true")

    # excitation-building
    ap.add_argument("--input-level-dbu", type=float, default=None,
                    help="override the exported input_level_dbu (default: derived from the schematic's "
                         "V0dBFS; see input_level.py)")
    ap.add_argument("--sweep-file", default=None,
                     help="default: synthesized playing-style material (make_playing_source.py), written beside --output. "
                          "Otherwise the clip passed through to build_excitation.py --sweep-file -- it "
                          "becomes the crest-bearing segment placed at --sweep-peak. Commonly "
                          "TONE3000's standard capture sweep, which is SYNTHESIZED (sweep + "
                          "noise-staircase + blips), not a real-playing recording; a real "
                          "recording works equally well but is not required.")
    ap.add_argument("--output",
                    help="where to write the excitation wav (its .recipe.json sidecar goes "
                         "beside it -- every consumer finds the sidecar by deriving it from "
                         "the wav's own path, so they must stay together). Required unless "
                         "--workspace is given.")
    ap.add_argument("--no-update-config", action="store_true",
                    help="do not point --config's `input` at the excitation just built. Off "
                         "by default: leaving a config naming a superseded excitation is how "
                         "Mesa ORANGE and RED trained against transient content that never "
                         "reached saturation at 6/43 and 4/43 of their corners.")
    ap.add_argument("--workspace", type=Path,
                    help="write the excitation to <workspace>/excitation/excitation.wav, the "
                         "same layout run_pipeline.py --workspace uses. This argument exists "
                         "because --output had no default at all: the measured Mesa RED "
                         "excitation -- the only copy of its 104-corner sizing measurement -- "
                         "was written to /tmp on a worker and came within a cleanup of being "
                         "lost (2026-09-04). A run's excitation belongs with the run.")
    ap.add_argument("--margin", default="auto", metavar="X|auto",
                     help="chirp-levels max = margin x worst-case onset. 'auto' (default): the larger of 2.0x the worst onset "
                          "(past the onset, not just at it, matching this repo's own precedent, e.g. the non-midpoint-default "
                          "pedal's excitation peak sized with headroom past where Gain's own effect saturates) and the input "
                          "ceiling (--input-ceiling-v), so a high-gain circuit whose onset is millivolts is still driven up to "
                          "the ceiling the gates scan to. Before 2026-12-23 the default was a fixed 2.0, and Fuzz Face (onset "
                          "3 mV), Hot Cat 30 (0.35 V) and the 5150 (0.22 V) each needed the margin worked out by hand. A "
                          "number forces that margin.")
    ap.add_argument("--allow-low-top", action="store_true",
                     help="proceed even when the top chirp level is under 10%% of the input ceiling (about 20 dB below it). "
                          "That almost always means a --margin that is too small for a high-gain circuit: the gates scan to "
                          "the ceiling, and the model would never have seen input that loud.")
    ap.add_argument("--input-ceiling-v", type=float, default=3.0, metavar="V",
                     help="the highest input peak the excitation should reach (volts; default 3.0, the cap every December 2026 model was trained to, about +18 dB over a guitar DI; --no-input-ceiling removes it, and with it the default bursts and noise staircase). Sizing normally follows the "
                          "HIGHEST corner onset, so one corner that needs a very hot input (an amp's lowest-Volume corner "
                          "can clip only at 6-10 V) sets the chirps for every corner, driving the high-gain corners "
                          "hundreds of times past their own onset. With a ceiling the chirps and the sweep peak are scaled "
                          "down together (keeping --margin and --sweep-peak-frac in proportion) so the chirps top out at "
                          "the ceiling; corners whose onset is above it simply stay below saturation, as they do in use. "
                          "Recorded in the recipe, and read by check_transient_coverage.py, which then does not require "
                          "those corners to be reached. Pick it from the loudest signal a player can realistically "
                          "deliver (a hot pickup peaks around 1-2 V). Default: none (size from the worst onset)")
    ap.add_argument("--sweep-peak-frac", type=float, default=None,
                     help="default: the source clip is placed at the top chirp level (the input ceiling), so the material "
                          "covers the whole input range; with --no-input-ceiling, 1.3. A number instead sizes --sweep-peak "
                          "as this fraction of worst-case onset (the rule before 2026-12-28: 1.3). Never go BELOW "
                          "1.0: check_transient_coverage.py's own default "
                          "margin requires transient_peak >= onset AT THE WORST CORNER, and the "
                          "worst corner's own onset IS worst-case onset by definition -- any "
                          "fraction below 1.0 guarantees that check fails there, regardless of "
                          "margin or grid, contradicting this tool's own claim that a check run "
                          "afterward should pass cleanly. Lower it only if you deliberately want "
                          "the --sweep-file content to stay short of the worst corner (e.g. to "
                          "match a case where a real player realistically never drives that hard) "
                          "and are prepared for check_transient_coverage.py to FAIL there as a "
                          "correct, expected result, not a bug.\n"
                          "The default is 1.3, and the history is worth knowing. It was 1.0 -- "
                          "sizing EXACTLY at the measured worst onset -- which leaves zero slack "
                          "against a check comparing transient_peak >= onset, so any "
                          "re-measurement at a different oversample, or any corner the sizing run "
                          "did not probe, fails by a hair; Duke of Tone did exactly that on "
                          "2026-09-04 (8.647 V sized, 8.766 V found). 1.02 fixed the hair. It "
                          "does NOT fix the real hazard, which is the measured worst being below "
                          "the TRUE worst: onset is not monotonic in the knobs, so its maximum "
                          "over the grid need not sit at any probed point. Measured the same day "
                          "on Mesa Dual Rectifier ORANGE -- true worst 23.177 V at Bass=min with "
                          "every other knob CENTRED, 1.27x the highest of all 32 hypercube "
                          "vertices (18.232 V). 1.3 covers that observed ratio from vertex data "
                          "alone, at no extra probing cost. It is insurance, not a substitute for "
                          "--sample-grid: a hotter excitation drives every ALREADY-covered corner "
                          "further into saturation, so do not inflate it beyond what the "
                          "non-monotonicity actually demands.")
    ap.add_argument("--sweep-dur", type=float, default=None)
    ap.add_argument("--chirp-f0", type=float, default=None,
                    help="passed through to build_excitation.py (default there: 15 Hz, was "
                         "40 until 2026-09-16). Lower this to extend the chirp's frequency "
                         "floor further -- the tweed-style amp's excitation never chirped "
                         "below 40 Hz, so its trained models had zero supervision for "
                         "sustained near-DC (<20 Hz) input and blew up 8x on a real capture "
                         "sweep's own infrasonic segment at a corner no amount of "
                         "amplitude-only sizing would have caught (see strict_gate.py). "
                         "Sizing (--chirp-levels/--sweep-peak, both amplitude-only) is "
                         "unaffected by this -- confirmed empirically: rebuilding at "
                         "chirp-f0=15 changed output duration/peak/rms by rounding error "
                         "only.")
    ap.add_argument("--chirp-f1", type=float, default=None,
                    help="passed through to build_excitation.py (default there: 12000 Hz)")
    ap.add_argument("--synth-burst-peaks", default=None,
                    help="passed through to build_excitation.py. 'auto' uses the derived "
                         "--chirp-levels, so a broadband instant-attack burst is inserted at "
                         "EVERY level -- the reverse-linear-drive pedal shipped a model that spiked to 12.39 "
                         "peak on a real pick attack because its excitation never showed it a "
                         "stable response to one. Default off, preserving prior behaviour.")
    ap.add_argument("--synth-burst-dur", type=float, default=None,
                    help="passed through to build_excitation.py with --synth-burst-peaks")
    ap.add_argument("--gated-burst-peaks", default=None,
                    help="passed through to build_excitation.py: hard-gated tone bursts (full level from silence, no "
                         "fade-in). 'auto' uses the derived --chirp-levels. See --no-attack-bursts for the default.")
    ap.add_argument("--noise-burst-src", default=None,
                    help="passed through to build_excitation.py: a WAV holding a broadband white-noise staircase to "
                         "insert (make_noise_staircase.py writes a license-free one). Needs --noise-burst-window.")
    ap.add_argument("--noise-burst-window", default=None, metavar="START,END",
                    help="passed through: seconds of --noise-burst-src to extract")
    ap.add_argument("--noise-burst-peak", default=None,
                    help="passed through: peak (V) to rescale the noise window to; 'auto' = the top derived chirp level")
    ap.add_argument("--gated-burst-freqs", default=None,
                    help="passed through to build_excitation.py with --gated-burst-peaks: comma list of tone "
                         "frequencies (Hz); add some above 4 kHz, where the Dumble runaway was triggered")
    ap.add_argument("--gated-burst-on-ms", default=None,
                    help="passed through with --gated-burst-peaks: comma list of on-times (ms)")
    ap.add_argument("--level-envelope-db", default=None, metavar="LO,HI",
                    help="passed through to build_excitation.py: a slow seeded random gain over the SWEEP portion, "
                         "uniform in dB between LO and HI relative to the sweep peak (e.g. -20,0), so each knob setting "
                         "sees the sweep at many levels and not just one. Write it with an equals sign (--level-envelope-db=-20,0), because a value starting with a dash is otherwise read as an option. Keep HI <= 0 under --input-ceiling-v: the "
                         "sweep peak is sized against the cap and a positive HI would exceed it. Chirps and bursts keep "
                         "their fixed levels. Default off (the sweep stays at one level). Untested in training as of "
                         "2026-12-22 (Plexi is the first use).")
    ap.add_argument("--level-envelope-dwell-s", type=float, default=None,
                    help="passed through with --level-envelope-db: mean seconds between new random level targets "
                         "(build_excitation default 4)")
    ap.add_argument("--level-envelope-seed", type=int, default=None,
                    help="passed through with --level-envelope-db (build_excitation default 1)")
    ap.add_argument("--no-input-ceiling", action="store_true",
                    help="size the excitation from the worst onset alone, with no --input-ceiling-v cap. The default hard-attack bursts and white-noise staircase are tied to the cap, so they are omitted too.")
    ap.add_argument("--lf-tone-peaks", default=None, metavar="V,V,..|auto",
                    help="passed through to build_excitation.py: peaks (V) of sustained and gated 30-80 Hz tones. "
                         "Added automatically (at the chirp levels) with the default attack bursts; see --no-lf-tones.")
    ap.add_argument("--no-lf-tones", action="store_true",
                    help="do NOT add the low-frequency tones. By default, when hard-attack bursts are added (see "
                         "--no-attack-bursts), build_excitation.py's sustained and gated 30-80 Hz tones are added at "
                         "every chirp level. They exist because a 5150 Lead model fit the bursts and the noise staircase "
                         "yet ran away on a sustained 30-65 Hz tone no excitation segment held (2026-12-23).")
    ap.add_argument("--mid-tone-peaks", default=None, metavar="V,V,..|auto",
                    help="passed through to build_excitation.py: peaks (V) of sustained 110-1760 Hz tones. "
                         "Added automatically (at the chirp levels of 1 V and above) with the default attack bursts; see --no-mid-tones.")
    ap.add_argument("--no-mid-tones", action="store_true",
                    help="do NOT add the loud mid-frequency tones. By default, when hard-attack bursts are added, "
                         "sustained 110-1760 Hz tones (1.2 s each) are added at the chirp levels of 1 V and above. "
                         "A band-by-amplitude analysis of the Joyo excitation (2026-12-23) found almost no loud "
                         "narrowband energy between 250 Hz and 2 kHz.")
    ap.add_argument("--dense-burst-peaks", default=None, metavar="V,V,..|auto",
                    help="passed through to build_excitation.py: peaks (V) of dense hard-gated 80-6000 Hz bursts at 1/12-octave "
                         "steps. Added automatically at the top two chirp levels with the default attack bursts; see --no-dense-bursts.")
    ap.add_argument("--plateau-peaks", default=None, metavar="V,V,..|auto",
                    help="passed through to build_excitation.py: peaks (V) of held levels (+/- the peak held 15-250 ms). Added "
                         "automatically at 20-100%% of the top chirp level with the default attack bursts; see --no-plateaus.")
    ap.add_argument("--no-plateaus", action="store_true",
                    help="do NOT add the held levels. By default, when hard-attack bursts are added, +/- levels held for 15-250 ms "
                         "are added too: without them a model never sees a constant non-zero input, and the Boss DS-2 ran away "
                         "on one (1,400 V against the circuit's 0.1 V).")
    ap.add_argument("--no-dense-bursts", action="store_true",
                    help="do NOT add the dense gated bursts. By default, when hard-attack bursts are added, a 30 ms hard-gated "
                         "burst at every 1/12 octave from 80 to 6000 Hz is added at the top two chirp levels (about 12 s). The "
                         "12-frequency gated set is a third of an octave apart; the Dartford 30 (Vox AC30, 2026-12-23) ran away "
                         "on 2.7-2.9 kHz bursts that fell between its 2637 and 3520 Hz bursts, and passed every other gate.")
    ap.add_argument("--no-attack-bursts", action="store_true",
                    help="do NOT add hard-attack bursts. By default, when --input-ceiling-v is given and neither "
                         "--synth-burst-peaks nor --gated-burst-peaks is set, both are added at the derived chirp levels "
                         "('auto'): chirps are smooth, so without bursts nothing in the file attacks hard above the sweep "
                         "peak, and transient check refuses the corners whose onset is above it (Joyo American Sound "
                         "2026-12: 31/141). Models trained that way have run away on sharp attacks (JCM900 2026-11, AC30b "
                         "2026-12).")
    ap.add_argument("--no-noise-staircase", action="store_true",
                    help="do NOT add the white-noise staircase. By default, when hard-attack bursts are added (see "
                         "--no-attack-bursts) and no --noise-burst-* option is given, make_noise_staircase.py's 14 s "
                         "instant-onset white-noise staircase is written beside --output and inserted at the top chirp "
                         "level. It is the energy above 4 kHz arriving as a steep edge: the Dumble 124 r2 model, trained "
                         "without it, ran away on that at 1.5-2.2 V; r3, trained from scratch with it, stayed clean to "
                         "3.65 V on the same clips (2026-12-22).")
    ap.add_argument("--excitation-lead-silence-s", type=float, default=3.0,
                     help="--lead-silence-s passed to build_excitation.py itself (distinct "
                          "from --lead-silence-s above, which is for the ngspice sweep probe)")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.no_input_ceiling:
        args.input_ceiling_v = None
    if args.workspace and not args.output:
        d = args.workspace.expanduser() / "excitation"
        d.mkdir(parents=True, exist_ok=True)
        args.output = str(d / "excitation.wav")
        print(f"workspace {args.workspace}: --output {args.output}")
    elif not args.output:
        ap.error("--output is required (or pass --workspace to place it for you)")

    if not args.sweep_file:
        import make_playing_source
        import soundfile as sf
        out = Path(args.output).expanduser()
        source = out.with_name(out.stem + ".playing_source.wav")
        source.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(source), make_playing_source.synthesize(), make_playing_source.SR, subtype="FLOAT")
        args.sweep_file = str(source)
        print(f"no --sweep-file: synthesized playing-style source -> {source}")

    (backend, identity, cache_extra, knob_ranges, fixed, sweep_lead_silence_s, label,
     _capture) = _setup(args)

    if args.merge_onsets:
        # MERGE MODE: every corner was already measured elsewhere. Skip rendering entirely and
        # size from the verified union -- merge_onset_shards() refuses anything incomplete or
        # measured by a divergent solver build, so reaching here means the set is trustworthy.
        rows = merge_onset_shards(args.merge_onsets)
        missing = [r for r in rows if r.get("onset_v") is None]
        if missing:
            raise SystemExit(f"{len(missing)} merged corner(s) have no onset (first: "
                             f"{missing[0].get('corner')}) -- refusing to size around a corner "
                             f"whose saturation was never determined.")
        worst = max(r["onset_v"] for r in rows)
        print(f"merged {len(rows)} corner(s) from {len(args.merge_onsets)} shard file(s); "
              f"worst-case onset: {worst:.4f} V")
    else:
        print(f"finding saturation onset across the knob-grid corners of {label}...")
        tmp = str(scratch_dir("prepare_excitation", args.keep_scratch))
        worst, rows = worst_case_onset(backend, identity, cache_extra, knob_ranges, fixed, tmp,
                                        peak_max_v=args.peak_max_v, no_cache=args.no_cache,
                                        min_start_v=args.min_start_v, start_v=args.sweep_start_v,
                                        prune_onset_margin=DEFAULT_PRUNE_ONSET_MARGIN,
                                        capture=_capture,
                                        corner_workers=(args.corner_workers if args.corner_workers
                                                        else max(1, min(6, physical_cpu_count() // 4))),
                                        shard=args.shard, emit_onsets=args.emit_onsets,
                                        backend_name=args.backend,
                                        full_hypercube=(False if args.no_full_hypercube else None),
                                        max_corners=args.max_corners,
                                        sample_grid=resolve_sample_grid(args.sample_grid, knob_ranges),
                                        quiet=False,
                                        lead_silence_s=sweep_lead_silence_s)
    if worst is None:      # --emit-onsets: this shard's work is written, sizing is not ours
        return 0
    print(f"worst-case onset: {worst:.4f} V (across {len(rows)} corners)")
    _combos = None
    if args.config:
        try:
            _combos = load_config(Path(args.config)).get("random")
        except Exception:
            _combos = None
    check_lines, check_record = scaffold_checks.format_report(rows, knob_ranges, _combos)
    for line in check_lines:
        print(line)
    if args.backend != "ngspice-deck":
        try:
            import numpy as _np
            from find_saturation_point import SR as _SR
            _rtmp = str(scratch_dir("knob_ramp", args.keep_scratch))
            _tone = _np.sin(2 * _np.pi * 200.0 * _np.arange(int(_SR * 2.0)) / _SR).astype(_np.float32)
            _raw = _np.concatenate([_np.zeros(int(_SR * sweep_lead_silence_s), dtype=_np.float32), _tone])
            _n = [0]
            def _level(params, v):
                _n[0] += 1
                tag = f"ramp_{_n[0]}"
                h = backend.prepare_input(_raw, _SR, float(v), _rtmp, tag)
                y = backend.render_many([{"params": {**fixed, **params}, "tag": tag}], h, _rtmp).get(tag)
                if y is None:
                    return None
                if _capture:
                    from capture_chain import capture_chain as _cc
                    y = _cc(_np.asarray(y, dtype=_np.float64), _SR, **_capture)
                st = y[int(_SR * sweep_lead_silence_s) + int(_SR * 1.0):]
                return float(_np.sqrt((st ** 2).mean())) if len(st) else None
            _center = {k: 0.5 * (min(v) + max(v)) for k, v in knob_ranges.items()}
            _centre_onset = next((r["onset_v"] for r in rows if r["corner"] == "center" and r.get("onset_v")), None)
            if _centre_onset is None:
                _on = sorted(r["onset_v"] for r in rows if r.get("onset_v"))
                _centre_onset = _on[len(_on) // 2] if _on else None
            _probes = scaffold_checks.probe_levels(_centre_onset)
            ramp_lines, ramp_record = scaffold_checks.format_ramp_report(
                scaffold_checks.knob_ramp(_level, knob_ranges, _center, probes=_probes),
                scaffold_checks.zero_levels(_level, knob_ranges, _center, _probes))
            ramp_record["probes_v"] = [round(v, 5) for v in _probes]
            for line in ramp_lines:
                print(line)
            check_record["lower_bound_ramp"] = ramp_record
        except Exception as e:      # advisory: never stop a sizing run
            print(f"  lower-bound ramp skipped: {type(e).__name__}: {e}")

    if str(args.margin).strip().lower() == "auto":
        auto_margin = True
        if args.input_ceiling_v is not None and args.input_ceiling_v > 0:
            args.margin = max(2.0, args.input_ceiling_v / worst)
        else:
            args.margin = 2.0
        args.margin = round(args.margin, 4)
    else:
        auto_margin = False
        try:
            args.margin = float(args.margin)
        except ValueError:
            raise SystemExit(f"--margin must be a number or 'auto' (got {args.margin!r})")
    chirp_max = worst * args.margin
    ceiling_scale = 1.0
    if args.input_ceiling_v is not None:
        if args.input_ceiling_v <= 0:
            raise SystemExit("--input-ceiling-v must be positive")
        ceiling_scale = min(1.0, args.input_ceiling_v / chirp_max)
        if ceiling_scale < 1.0:
            n_above = sum(1 for r in rows if r.get("onset_v") is not None and r["onset_v"] > args.input_ceiling_v)
            print(f"input ceiling {args.input_ceiling_v:g} V: the sizing from the worst onset ({chirp_max:.4g} V chirps) is scaled "
                  f"by {ceiling_scale:.4g}; {n_above} of {len(rows)} corner(s) have an onset above the ceiling and will stay "
                  f"below saturation")
        else:
            print(f"input ceiling {args.input_ceiling_v:g} V is above the derived chirp peak ({chirp_max:.4g} V): no change")
    chirp_max *= ceiling_scale
    linear_to_cap = []
    if args.input_ceiling_v is not None:
        # REPORTING ONLY: an onset above the ceiling means the corner stays below saturation for any input the
        # plugin can deliver. It is not a measured clipping level, so say so and show the worst one that does clip.
        linear_to_cap = sorted(r["corner"] for r in rows
                               if r.get("onset_v") is not None and r["onset_v"] > args.input_ceiling_v)
        clipping = [r["onset_v"] for r in rows if r.get("onset_v") is not None and r["onset_v"] <= args.input_ceiling_v]
        if linear_to_cap:
            print(f"linear to the {args.input_ceiling_v:g} V cap: {len(linear_to_cap)} of {len(rows)} corner(s) have no "
                  f"saturation onset below it (their onsets above are search-range values, not clipping levels); worst "
                  f"onset among the corners that DO clip: "
                  f"{max(clipping):.4g} V" if clipping else
                  f"linear to the {args.input_ceiling_v:g} V cap: all {len(rows)} corners")
    if (args.input_ceiling_v is not None and chirp_max < LOW_TOP_FRACTION * args.input_ceiling_v and not args.allow_low_top):
        raise SystemExit(
            f"the top chirp level ({chirp_max:.4g} V) is {20 * __import__('math').log10(args.input_ceiling_v / chirp_max):.0f} dB below "
            f"the {args.input_ceiling_v:g} V input ceiling (margin {args.margin:g}x on a worst onset of {worst:.4g} V). The gates "
            f"scan to the ceiling, so the model would never have seen input that loud. Use --margin auto (the default), a larger "
            f"--margin (about {args.input_ceiling_v / worst:.4g} reaches the ceiling), or --allow-low-top if this is intended.")
    chirp_levels = chirp_ladder(chirp_max, worst)
    if args.sweep_peak_frac is None and args.input_ceiling_v is not None:
        sweep_peak = round(chirp_max, 4)
    else:
        sweep_peak = round(worst * (args.sweep_peak_frac or 1.3) * ceiling_scale, 4)
    # NOTE the default frac is 1.02, not 1.0 -- see --sweep-peak-frac's help for why sizing
    # EXACTLY at the measured worst is too tight to survive a re-measurement.
    print(f"derived: chirp_levels={chirp_levels}  sweep_peak={sweep_peak}  "
          f"(margin={args.margin}x onset{', auto' if auto_margin else ''}"
          f"{'; geometric ladder' if worst > 0 and chirp_max / worst > LOG_LADDER_RATIO else ''})")

    if args.synth_burst_peaks != "auto" or args.gated_burst_peaks != "auto":
        if not (args.input_ceiling_v is not None and not args.no_attack_bursts and not args.synth_burst_peaks and not args.gated_burst_peaks):
            # the default extras (held levels, dense bursts, low and mid tones, noise staircase) ride on the automatic attack bursts
            _why = ("--no-input-ceiling" if args.input_ceiling_v is None else "--no-attack-bursts" if args.no_attack_bursts
                    else "explicit --synth-burst-peaks/--gated-burst-peaks")
            print(f"NOTE: no automatic attack bursts ({_why}), so this excitation has NO held levels, dense gated bursts, low or mid "
                  f"tones: only what you gave it. The release gates probe all of those.")
    if (args.input_ceiling_v is not None and not args.no_attack_bursts
            and not args.synth_burst_peaks and not args.gated_burst_peaks):
        args.synth_burst_peaks = args.gated_burst_peaks = "auto"
        print("hard-attack bursts: synth and gated bursts added at the chirp levels (--no-attack-bursts to omit)")
        if not (args.no_noise_staircase or args.noise_burst_src or args.noise_burst_peak or args.noise_burst_window):
            import make_noise_staircase
            import soundfile as _sf
            src = Path(args.output).with_suffix(".noise_staircase.wav")
            _sf.write(str(src), make_noise_staircase.make(), make_noise_staircase.SR, subtype="FLOAT")
            args.noise_burst_src, args.noise_burst_window, args.noise_burst_peak = str(src), "0,14", "auto"
            print(f"white-noise staircase: {src.name} inserted at the top chirp level (--no-noise-staircase to omit)")

    if args.synth_burst_peaks == args.gated_burst_peaks == "auto" and not args.no_lf_tones and not args.lf_tone_peaks:
        args.lf_tone_peaks = "auto"
        print("low-frequency tones: sustained and gated 30-80 Hz tones added at the chirp levels (--no-lf-tones to omit)")

    if args.synth_burst_peaks == args.gated_burst_peaks == "auto" and not args.no_mid_tones and not args.mid_tone_peaks:
        args.mid_tone_peaks = "auto"
        print("mid-frequency tones: sustained 110-1760 Hz tones added at the chirp levels of 1 V and above (--no-mid-tones to omit)")

    if args.synth_burst_peaks == args.gated_burst_peaks == "auto" and not args.no_plateaus and not args.plateau_peaks:
        args.plateau_peaks = "auto"
        print("held levels: +/- levels held 15-250 ms added at 20-100% of the top chirp level (--no-plateaus to omit)")
    if args.synth_burst_peaks == args.gated_burst_peaks == "auto" and not args.no_dense_bursts and not args.dense_burst_peaks:
        args.dense_burst_peaks = "auto"
        print("dense gated bursts: 30 ms bursts at every 1/12 octave, 80-6000 Hz, added at the top two chirp levels (--no-dense-bursts to omit)")

    build_script = HERE / "build_excitation.py"
    cmd = [sys.executable, str(build_script),
           "--sweep-file", args.sweep_file, "--output", args.output,
           "--sweep-peak", str(sweep_peak),
           "--chirp-levels", ",".join(str(p) for p in chirp_levels),
           "--lead-silence-s", str(args.excitation_lead_silence_s)]
    if args.sweep_dur is not None:
        cmd += ["--sweep-dur", str(args.sweep_dur)]
    if args.chirp_f0 is not None:
        cmd += ["--chirp-f0", str(args.chirp_f0)]
    if args.chirp_f1 is not None:
        cmd += ["--chirp-f1", str(args.chirp_f1)]
    if args.synth_burst_peaks:
        # "auto" mirrors the derived chirp levels, which is what build_excitation.py's own
        # help recommends ("Typically the same list as --chirp-levels") -- so saturation-onset
        # behaviour under a sharp transient is tested at every level rather than only the
        # loudest, which is the gap a single --noise-burst-* segment leaves.
        peaks = (",".join(str(p) for p in chirp_levels)
                 if args.synth_burst_peaks == "auto" else args.synth_burst_peaks)
        cmd += ["--synth-burst-peaks", peaks]
        if args.synth_burst_dur is not None:
            cmd += ["--synth-burst-dur", str(args.synth_burst_dur)]
    if args.lf_tone_peaks:
        cmd += ["--lf-tone-peaks",
                (",".join(str(p) for p in chirp_levels) if args.lf_tone_peaks == "auto" else args.lf_tone_peaks)]
    if args.mid_tone_peaks:
        if args.mid_tone_peaks == "auto":
            loud = [p for p in chirp_levels if p >= 1.0] or [max(chirp_levels)]
            cmd += ["--mid-tone-peaks", ",".join(str(p) for p in loud)]
        else:
            cmd += ["--mid-tone-peaks", args.mid_tone_peaks]
    if args.plateau_peaks:
        if args.plateau_peaks == "auto":
            top = max(chirp_levels)
            cmd += ["--plateau-peaks", ",".join(f"{top * f:.4g}" for f in PLATEAU_FRACTIONS)]
        else:
            cmd += ["--plateau-peaks", args.plateau_peaks]
    if args.dense_burst_peaks:
        if args.dense_burst_peaks == "auto":
            cmd += ["--dense-burst-peaks", ",".join(str(p) for p in sorted(chirp_levels)[-2:])]
        else:
            cmd += ["--dense-burst-peaks", args.dense_burst_peaks]
    if args.gated_burst_peaks:
        gpeaks = (",".join(str(p) for p in chirp_levels)
                  if args.gated_burst_peaks == "auto" else args.gated_burst_peaks)
        cmd += ["--gated-burst-peaks", gpeaks]
        if args.gated_burst_freqs:
            cmd += ["--gated-burst-freqs", args.gated_burst_freqs]
        if args.gated_burst_on_ms:
            cmd += ["--gated-burst-on-ms", args.gated_burst_on_ms]
    if args.noise_burst_src or args.noise_burst_peak:
        if not (args.noise_burst_src and args.noise_burst_window and args.noise_burst_peak):
            raise SystemExit("--noise-burst-src, --noise-burst-window and --noise-burst-peak go together")
        npeak = (str(max(chirp_levels)) if args.noise_burst_peak == "auto" else args.noise_burst_peak)
        cmd += ["--noise-burst-src", args.noise_burst_src, "--noise-burst-window", args.noise_burst_window,
                "--noise-burst-peak", npeak]
    if args.level_envelope_db:
        lo_s, hi_s = args.level_envelope_db.split(",")
        if args.input_ceiling_v is not None and float(hi_s) > 0:
            raise SystemExit(f"--level-envelope-db HI={hi_s} dB would raise the sweep above its sized peak "
                             f"(sized against --input-ceiling-v {args.input_ceiling_v}); use HI <= 0")
        cmd += [f"--level-envelope-db={args.level_envelope_db}"]   # "=" form: a value like -20,0 starts with "-" and argparse would take it for an option
        if args.level_envelope_dwell_s is not None:
            cmd += ["--level-envelope-dwell-s", str(args.level_envelope_dwell_s)]
        if args.level_envelope_seed is not None:
            cmd += ["--level-envelope-seed", str(args.level_envelope_seed)]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # SIZING PROVENANCE. build_excitation.py records WHAT it built (args, source hash, output
    # hash); it cannot record WHY those numbers, because the measurement that justified them
    # happened here. Without this block a later check_transient_coverage.py failure is
    # unexplainable from the artifacts alone: you see sweep_peak=8.6473 and an onset of
    # 8.766 V and cannot tell whether the sizing run simply never probed that corner. That is
    # exactly what happened to Duke of Tone on 2026-09-04 -- sized against the reduced 11-corner
    # set, checked against the full 25, three mixed Gain=lo,Volume=lo corners missed by 0.3-1.4%
    # and nothing on disk said the two runs had used different corner sets.
    recipe_path = Path(args.output).with_suffix(".recipe.json")
    if recipe_path.exists():
        try:
            recipe = json.loads(recipe_path.read_text())
            recipe["sizing"] = {
                "tool": "prepare_excitation.py",
                # HOW the onsets were derived, not just what they were. Without this the only
                # way to tell a stale excitation from a current one is build date plus a guess
                # at whether the peak looks plausible -- which is exactly the forensics a scan
                # of nine devices needed on 2026-09-12, after find_saturation_point's onset rule
                # changed and every recipe on disk looked identical to a current one. A run that
                # mixes methods is reported as such rather than collapsed to the first.
                "onset_method": method_summary(rows),
                "worst_case_onset_v": round(float(worst), 4),
                "corner_count": len(rows),
                # Whether downward extension was skipped for corners that could not be the
                # worst case. None = every corner fully extended (merged shards, which cannot prune).
                "onset_pruning": (None if args.merge_onsets
                                  else {"margin": DEFAULT_PRUNE_ONSET_MARGIN,
                                        "corners_pruned": sum(1 for r in rows
                                                              if r.get("pruned_unrefined"))}),
                "corner_set": ("structural-only (DEPRECATED --no-full-hypercube: cannot represent "
                               "mixed low/high corners)" if args.no_full_hypercube
                               else f"budgeted (--max-corners {args.max_corners})"
                               if args.max_corners is not None else "full binary hypercube"),
                "sweep_peak_frac": args.sweep_peak_frac,
                "chirp_margin": args.margin,
                "chirp_margin_mode": "auto" if auto_margin else "explicit",
                "chirp_ladder": "geometric" if (worst > 0 and chirp_max / worst > LOG_LADDER_RATIO) else "linear",
                "input_ceiling_v": args.input_ceiling_v,
                "ceiling_scale": round(ceiling_scale, 6),
                "linear_to_cap_corners": linear_to_cap,
                "peak_max_v": args.peak_max_v,
                "onsets_v": {r["corner"]: (None if r["onset_v"] is None else round(float(r["onset_v"]), 4))
                             for r in rows},
                # Pre-render knob-space checks (scaffold_checks.py): output level spread across corners, per-knob
                # 1 kHz swing, points per knob axis. Advisory; recorded so a later run can see what was known.
                "knob_space_checks": check_record,
                # The knee (departure from small-signal gain) is a different quantity from the
                # onset (level at which the cell is saturated) -- at Mesa Orange's quietest
                # corner they are 27x apart, 0.053 V against 1.46 V. Recording both makes that
                # visible instead of leaving a future reader to assume one number means the
                # other, which is the conflation that produced the broken rule in the first place.
                "knees_v": {r["corner"]: (None if r.get("knee_v") is None else round(float(r["knee_v"]), 5))
                            for r in rows},
                # WHAT this was sized against: the circuit bytes and the knob grid. Without it a
                # recipe cannot say whether it still matches the config beside it -- Mesa ORANGE
                # and RED trained on a stale excitation (6/43 and 4/43 corners failed) and the
                # only warning was a comment in the config. See sizing_inputs.py.
                "inputs": inputs_record(
                    identity=identity,
                    circuit_kind=("deck-module" if args.backend in ("ngspice-deck", "ltspice-deck")
                                  else "schx"),
                    knob_ranges=knob_ranges, fixed=fixed,
                    sample_grid=resolve_sample_grid(args.sample_grid, knob_ranges),
                    conditions=cache_extra),
            }
            # Input calibration: moved here from preflight.py. The excitation's own peak, the
            # schematic's V0dBFS, and the exported input_level_dbu it implies. Recorded, not gated.
            # Its own guard: a calibration problem must not stop the sizing record from being written.
            try:
                import math
                import numpy as np
                import soundfile as _sf
                from input_level import _schx_input_v0dbfs, _input_level_dbu
                _x, _ = _sf.read(str(args.output), dtype="float32")
                _peak = float(np.max(np.abs(_x))) if _x.size else 0.0
                _schx_path = args.schx if args.schx else (str(load_config(Path(args.config))["schx"]) if args.config else None)
                _v0 = _schx_input_v0dbfs(_schx_path) if _schx_path else None
                if args.input_level_dbu is not None:
                    _dbu, _src = float(args.input_level_dbu), "override (--input-level-dbu)"
                elif _v0 is not None:
                    _dbu, _src = _input_level_dbu(_v0), "schx V0dBFS"
                else:
                    _dbu, _src = None, "unavailable: no V0dBFS in the schematic"
                recipe["input_calibration"] = {
                    "excitation_peak_v": round(_peak, 6),
                    "excitation_peak_dbfs": round(20 * math.log10(_peak + 1e-12), 2),
                    "v0dbfs_volts": _v0,
                    "exported_input_level_dbu": (None if _dbu is None else round(_dbu, 2)),
                    "source": _src,
                }
                print(f"input calibration: excitation peak {_peak:.3f} V ({recipe['input_calibration']['excitation_peak_dbfs']:.1f} dBFS), "
                      f"V0dBFS {_v0} V, exported input_level_dbu {recipe['input_calibration']['exported_input_level_dbu']} dBu ({_src})")
            except Exception as _e:
                print(f"WARNING: input calibration not recorded: {_e}")
            recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
            print(f"recorded sizing provenance into {recipe_path.name} "
                  f"(worst {worst:.4f} V across {len(rows)} corners)")
        except Exception as e:
            print(f"WARNING: could not record sizing provenance into {recipe_path.name}: {e}",
                  file=sys.stderr)
    else:
        print(f"WARNING: {recipe_path.name} not found after build_excitation.py -- sizing "
              f"provenance NOT recorded", file=sys.stderr)

    # Point the config at what we just built. Only scaffold_config.py used to do this, so
    # re-sizing an excitation after grid_adequacy.py settled the real grid left `input` still
    # naming the superseded file -- silently, because both are valid wavs, and the whole
    # reason to re-size is that the old one no longer covers the grid. Mesa ORANGE and RED
    # trained against exactly that stale pointer and failed 6/43 and 4/43 corners.
    if args.config and not args.no_update_config:
        cfg = Path(args.config)
        try:
            cfg.write_text(set_input_line(
                cfg.read_text(), args.output,
                f"sized against this config's grid AS IT WAS -- worst-case onset "
                f"{worst:.4f} V across {len(rows)} corners (see the recipe.json sidecar). "
                f"CHANGING THE GRID INVALIDATES THIS: re-run prepare_excitation.py after "
                f"grid_adequacy.py --apply, or corners the new grid reaches will have no "
                f"transient content"))
            print(f"updated {cfg.name}: input -> {args.output}")
        except Exception as e:
            print(f"WARNING: could not update {cfg.name}'s `input` -- point it at "
                  f"{args.output} by hand: {e}", file=sys.stderr)

    print(f"wrote {args.output} -- built from a measured onset (worst-case {worst:.4f} V "
          f"across {len(rows)} corners), not a guess. For ngspice, render with your "
          f"render_*.py's --absolute flag (no --vin rescaling) to preserve this file's "
          f"intentional multi-level structure; for livespice, run "
          f"check_transient_coverage.py against the same config as an independent gate.")


if __name__ == "__main__":
    main()
