#!/usr/bin/env python3
"""Render-backend adapters for preflight.py / find_saturation_point.py.

WHY THIS EXISTS: preflight.py (LiveSPICE/livespice_cli) and the ngspice hand-deck family
(gen_ocd_ngspice.py and siblings, rendered via ngspice_spicelib.py) used to each carry their
OWN full copy of the knob-check/saturation-sweep logic (~300 lines apiece), differing only in
how a single render actually happens. That's the exact duplication that already caused one
divergence (amps/preflight_jc120.py in the private devices repo silently drifting from
preflight.py) and would only get worse with a third backend (e.g. LTspice). This module is the
one place that difference lives, so preflight.py and find_saturation_point.py can be
genuinely backend-agnostic instead of backend-specific-and-copy-pasted.

CONTRACT a backend implements (two methods, nothing else):

  backend.prepare_input(raw, sr, level_v, scratch, tag) -> input_handle
    Scale `raw` (a mono float array at whatever its own native peak is) so its peak hits
    `level_v` volts, and do whatever one-time setup the backend needs to render against it
    repeatedly (LiveSpice: just write a WAV file, return its path; ngspice: also build the
    XSPICE filesource, return the (sr, t, input_src) tuple ngspice_spicelib.py's render_grid
    needs). Called once per distinct level; the returned handle is reused across many
    knob-param renders at that level.

  backend.render_many(jobs, input_handle, scratch) -> {tag: np.ndarray | None}
    jobs: [{"params": {knob: val, ...}, "tag": str}, ...], all rendered against the SAME
    input_handle (parallelized however suits the backend). Returns raw voltage-scale mono
    audio per tag (at the backend's own samplerate), or None for a render that didn't
    converge.

Adding a third backend (e.g. LTspice) means writing one class implementing these two methods,
not another ~300-line copy of preflight.py's checks.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gen_dataset_from_schx import LIVESPICE_CLI, _run_ngspice  # noqa: E402

from ngspice_spicelib import load_input, render_grid  # noqa: E402
import ltspice_spicelib  # noqa: E402
from acm_knobs import acm_folded_lead_in, acm_knob_args, acm_steps  # noqa: E402,F401
from scipy.io import wavfile  # noqa: E402


def parse_conv(s):
    """"key=val,key2=val2,..." -> dict, the same string format gen_dataset_from_schx.py's
    own --conv has always used. Shared here (not duplicated per-caller) so every tool that
    can render through NgspiceSchxBackend (prepare_excitation.py, preflight.py,
    check_transient_coverage.py, grid_adequacy.py, gen_dataset_from_schx.py, run_pipeline.py)
    parses the same override string identically. Values stay strings -- schx_to_ngspice.py's
    own qty() does the unit conversion at render time (and its own module docstring is the
    unit-suffix authority: uppercase M is MEGA, lowercase m is milli -- the OPPOSITE of
    PSpice's own convention -- so a value copied verbatim from a PSpice .MODEL card must be
    converted to this convention, or written as plain scientific notation, before it reaches
    here)."""
    return dict(kv.split("=", 1) for kv in (s or "").split(",") if "=" in kv)


def conv_cache_tag(conv):
    """Cache-key fragment identifying a device-model override, the same role capture_chain.
    cache_tag() plays for the capture chain: without this, an onset/probe measured under one
    --conv (e.g. a corrected transistor fit) could be served back to a caller expecting the
    generic default, or vice versa."""
    if not conv:
        return ""
    return "|conv=" + ",".join(f"{k}={conv[k]}" for k in sorted(conv))


def describe_subprocess_failure(r: subprocess.CompletedProcess) -> str:
    """One-line, ACTIONABLE description of why a livespice_cli render failed.

    Two call sites (this module's own LiveSpiceBackend and grid_adequacy.py's separate
    inline livespice invocation) used to each just print/group by the LAST LINE of stderr.
    For a .NET unhandled exception that line is `at Foo.Bar() in .../Program.cs:line N` --
    the least informative part of the trace (a stack frame, not the exception itself, which
    is on an earlier line starting "Unhandled exception. System.XxxException: ..."). Worse,
    every crash of that shape shares the same last line regardless of root cause, so
    grid_adequacy's failure-grouping-by-message bucketed genuinely different problems as one.

    Also distinguishes a NEGATIVE returncode (Python's convention for "killed by signal N")
    from a normal nonzero exit. A signal kill -- SIGKILL/-9 especially -- on a healthy render
    command is the signature of the OS (or macOS's Jetsam) killing the process for memory
    pressure, not an application bug; conflating the two sends whoever's debugging looking
    for a code defect that isn't there. Found 2026-09-07: a 9-tube Soldano SLO-100 build
    failed 242/675 grid_adequacy probes at the default 8 parallel workers on a machine
    already swapping heavily (vm_stat: ~58 MB free, tens of millions of swap-ins/outs) from
    a concurrent training run -- dropping to --workers 2 made the failures disappear, which a
    stack-trace-tail message never would have pointed at.
    """
    # getattr, not r.returncode directly: some callers only have a partial mock/result object
    # (e.g. an ngspice failure path with no subprocess involved at all) that carries `.stderr`
    # but not `.returncode` -- that's still a real failure worth describing, just not one this
    # function can classify as a signal kill vs. a normal nonzero exit.
    rc = getattr(r, "returncode", None)
    if rc is not None and rc < 0:
        try:
            sig = signal.Signals(-rc).name
        except ValueError:
            sig = str(-rc)
        return (f"KILLED BY SIGNAL {sig} (rc={rc}) -- not an application error; "
                f"this is the OS terminating the process, almost always memory pressure "
                f"under parallel load (check `vm_stat` free pages / swap activity, and "
                f"whether something else is training/rendering concurrently) rather than a "
                f"circuit or solver bug. Lower --workers before assuming the circuit is broken.")
    lines = [ln for ln in (getattr(r, "stderr", "") or "").strip().splitlines() if ln.strip()]
    reason = "(no stderr)"
    if lines:
        exc_line = next((ln for ln in lines
                          if "Exception" in ln or ln.lower().startswith("unhandled")), None)
        reason = exc_line or lines[-1]
    if rc is None:
        return f"rc=unknown: {reason}"
    if rc == 0:
        return f"rc=0 (process exited cleanly) but produced no readable output: {reason}"
    return f"rc={rc}: {reason}"


class LiveSpiceBackend:
    """Renders via the compiled livespice_cli binary (one subprocess per render)."""

    def __init__(self, schx, oversample=8, iterations=256, workers=None):
        self.schx = schx
        self.oversample = oversample
        self.iterations = iterations
        self.workers = workers

    def prepare_input(self, raw, sr, level_v, scratch, tag):
        peak = float(np.abs(raw).max()) + 1e-12
        scaled = (raw / peak * level_v).astype(np.float32)
        path = f"{scratch}/input_{tag}.wav"
        sf.write(path, scaled, sr, subtype="FLOAT")  # FLOAT: values >1.0 (>1V drive) must survive
        return path

    def _render_one(self, params, in_wav, scratch, tag):
        out = f"{scratch}/pf_{tag}.wav"
        kv = ",".join(f"{k}={v}" for k, v in params.items())
        r = subprocess.run([str(LIVESPICE_CLI), "--input", in_wav, "--output", out,
                             "--circuit", self.schx, "--params", kv,
                             "--oversample", str(self.oversample), "--iterations", str(self.iterations)],
                            capture_output=True, text=True)
        try:
            y, _ = sf.read(out, dtype="float32")
            return y[:, 0] if y.ndim > 1 else y
        except Exception:
            sys.stderr.write(f"[{tag}] {describe_subprocess_failure(r)}\n")
            return None

    def render_many(self, jobs, input_handle, scratch):
        if not jobs:
            return {}
        workers = max(1, min(self.workers or os.cpu_count() or 4, len(jobs)))
        out = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self._render_one, j["params"], input_handle, scratch, j["tag"]): j["tag"]
                    for j in jobs}
            for f in futs:
                out[futs[f]] = f.result()
        return out


def _find_acm_run_exe():
    """$ACM_RUN, else `acm_run` on PATH (the same lookup gen_dataset_from_schx.py's --backend acm uses)."""
    env = os.environ.get("ACM_RUN")
    if env:
        return env
    return shutil.which("acm_run") or "acm_run"


_acm_emitted_support: dict = {}


def acm_emitted_args(exe=None, lib=None) -> list:
    """The acm_run arguments that load emitted solver tables, or [] when none apply.

    The tables are straight-line solver kernels the renderer matches to a circuit by its solver structure (not by name), so one
    library built from a whole table set serves every circuit that has a table; a circuit without one runs the generic kernels
    with the same results, and so does a renderer that does not know `--tables-lib`. `lib` is a library file or a directory of
    libraries (*.dylib, *.so); default $ACM_EMITTED_LIB. Switches are folded into wires, which is how the tables are planned."""
    lib = lib or os.environ.get("ACM_EMITTED_LIB")
    if not lib:
        return []
    exe = str(exe or _find_acm_run_exe())
    if exe not in _acm_emitted_support:
        try:   # acm_run prints its usage when run without arguments
            r = subprocess.run([exe], capture_output=True, text=True, timeout=10)
            _acm_emitted_support[exe] = "--tables-lib" in (r.stdout + r.stderr)
        except (OSError, subprocess.SubprocessError):
            _acm_emitted_support[exe] = False
    if not _acm_emitted_support[exe]:
        return []
    p = Path(lib)
    libs = sorted(p.glob("*.dylib")) + sorted(p.glob("*.so")) if p.is_dir() else ([p] if p.exists() else [])
    if not libs:
        return []
    out = ["--fold-switches"]
    for f in libs:
        out += ["--tables-lib", str(f)]
    return out


def acm_solver_identity() -> str:
    """A fingerprint of the acm renderer (`acm_run --build-info`), for onset caches and shard merges; "acm:unidentified" when it cannot be read."""
    try:
        r = subprocess.run([_find_acm_run_exe(), "--build-info"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return "acm:" + r.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return "acm:unidentified"


# Same threshold as gen_dataset_from_schx.ACM_NEWTON_MAX_FRACTION; probes only warn, the dataset path fails.
ACM_UNCONVERGED_WARN_FRACTION = 1e-5
# A render with a severe unconverged solve, or more unconverged solves than the fraction above, is refused
# (the sample is dropped) instead of returned. ACM_ALLOW_UNCONVERGED=1 restores the old warn-and-keep behaviour.
ACM_ALLOW_UNCONVERGED = os.environ.get("ACM_ALLOW_UNCONVERGED", "") == "1"


def require_current_acm_circuit(schx) -> None:
    """Exit unless the .acmod beside `schx` exists and was converted from this version of it: a probe tool must not size or
    verify against a circuit the dataset generator would refuse."""
    from gen_dataset_from_schx import _acm_circuit_problem
    why = _acm_circuit_problem(str(schx))
    if why:
        raise SystemExit(why)


class AcmBackend:
    """Renders via an acm_run-compatible executable (one subprocess per render) from the .acmod beside the .schx.

    The coverage probes of --backend acm run through this, so the saturation onsets are measured with the
    renderer the dataset will use. A short silent lead-in (acm_run --lead-in, discarded from the output) lets
    the supply settle before the probe tone, as a cold start would otherwise ring into the first cycles."""

    def __init__(self, schx, oversample=2, iterations=256, workers=None, lead_in=2.0, emitted_lib=None, steps=None, speaker=None):
        self.steps = steps or {}   # acm_steps(): probes take the same switch positions as the dataset
        self.speaker = speaker     # ... and the same output
        self.circuit = str(Path(schx).with_suffix(".acmod"))
        self.oversample = oversample
        self.iterations = iterations
        self.workers = workers
        self.lead_in = lead_in
        self.emitted_lib = emitted_lib

    prepare_input = LiveSpiceBackend.prepare_input

    def _render_one(self, params, in_wav, scratch, tag):
        out = f"{scratch}/pf_{tag}.wav"
        args = [_find_acm_run_exe(), self.circuit, in_wav, out, "--prepared", "off", "--os", str(self.oversample),
                "--tol-rel", "1e-4", "--tables", "on", "--resampler", "fir-linear", "--iterations", str(self.iterations)]
        emitted = acm_emitted_args(lib=self.emitted_lib)
        lead_in = acm_folded_lead_in(self.circuit, self.lead_in, "--fold-switches" in emitted)
        if lead_in > 0:
            args += ["--lead-in", f"{lead_in:g}"]
        args += emitted
        metrics = f"{scratch}/pf_{tag}.metrics.json"
        args += ["--metrics", metrics]
        try:
            args += acm_knob_args(self.circuit, params, self.steps, snap=True)
        except ValueError as e:
            raise SystemExit(f"[{tag}] {e}")
        if self.speaker:
            args += ["--output", self.speaker]
        r = subprocess.run(args, capture_output=True, text=True)
        tail = " | ".join((r.stderr or "").strip().splitlines()[-2:])
        detail = f"  [acm_run: {tail[:200]}]" if tail else ""
        if r.returncode != 0:
            sys.stderr.write(f"[{tag}] {describe_subprocess_failure(r)}{detail}\n")
            return None
        try:
            with open(metrics) as f:
                m = json.load(f)
        except (OSError, ValueError):
            m = None
        if m is not None:
            solves = m.get("solves", 0)
            bad = None
            if m.get("divergences", 0) > 0:
                bad = f"{m['divergences']} divergence(s), first at sample {m.get('first_bad_sample')}"
            elif m.get("dc_converged", 1) == 0:
                bad = "DC operating point did not converge"
            elif not ACM_ALLOW_UNCONVERGED and m.get("severe", 0) > 0:
                bad = f"{m['severe']} severe unconverged solve(s), first at sample {m.get('first_bad_sample')}"
            elif not ACM_ALLOW_UNCONVERGED and solves and m.get("unconverged", 0) / solves > ACM_UNCONVERGED_WARN_FRACTION:
                bad = (f"{m['unconverged']}/{solves} Newton solves unconverged "
                       f"({100.0 * m['unconverged'] / solves:.4f}%), first at sample {m.get('first_bad_sample')}")
            if bad:
                sys.stderr.write(f"[{tag}] acm_run render is not trustworthy: {bad}{detail}\n")
                return None
            if solves and m.get("unconverged", 0) / solves > ACM_UNCONVERGED_WARN_FRACTION:
                sys.stderr.write(f"[{tag}] WARNING: {m['unconverged']}/{solves} Newton solves unconverged "
                                 f"({100.0 * m['unconverged'] / solves:.4f}%)\n")
        try:
            y, _ = sf.read(out, dtype="float32")
            return y[:, 0] if y.ndim > 1 else y
        except Exception:
            sys.stderr.write(f"[{tag}] {describe_subprocess_failure(r)}{detail}\n")
            return None

    render_many = LiveSpiceBackend.render_many


class NgspiceBackend:
    """Renders a hand-written ngspice deck via ngspice_spicelib.py's render_grid (spicelib
    driving ngspice with SimRunner/RawRead), for devices whose deck has no .schx counterpart
    at all (typically a real MOSFET, or a feedback loop LiveSPICE's fixed-timestep solver
    can't hold)."""

    def __init__(self, build_deck, probe_node="OUT", maxstep=3e-6, parallel_sims=8):
        self.build_deck = build_deck
        self.probe_node = probe_node
        self.maxstep = maxstep
        self.parallel_sims = parallel_sims

    def prepare_input(self, raw, sr, level_v, scratch, tag):
        wav_path = f"{scratch}/rawinput_{tag}.wav"
        wavfile.write(wav_path, sr, raw.astype(np.float32))
        return load_input(wav_path, level_v, scratch, src_name=f"input_{tag}.src")  # (sr, t, input_src)

    def render_many(self, jobs, input_handle, scratch):
        if not jobs:
            return {}
        sr_, t_, input_src_ = input_handle
        outfiles = {j["tag"]: f"{scratch}/pf_{j['tag']}.wav" for j in jobs}
        rg_jobs = [(j["params"], outfiles[j["tag"]]) for j in jobs]
        peaks = render_grid(self.build_deck, rg_jobs, self.probe_node, sr_, t_, input_src_, scratch,
                             maxstep=self.maxstep, parallel_sims=self.parallel_sims)
        out = {}
        for j in jobs:
            pk = peaks[outfiles[j["tag"]]]
            if pk is None:
                out[j["tag"]] = None
            else:
                _, y16 = wavfile.read(outfiles[j["tag"]])
                # undo render_grid's peak-normalized int16 write -> raw voltage-scale float
                out[j["tag"]] = y16.astype(np.float64) / (0.9 * 32767.0) * pk
        return out


class NgspiceSchxBackend:
    """Renders a .schx circuit through the GENERIC schx-to-ngspice translation path
    (ngspice/schx_to_ngspice.py), for a circuit LiveSPICE's fixed-timestep solver cannot hold
    under real signal (typically a tight, DC-coupled feedback loop -- see e.g. the Arbiter Fuzz
    Face and BD-2/MT-2 docs) but that needs no hand-written deck at all, unlike NgspiceBackend/
    LtspiceBackend above (which exist for a device with NO .schx counterpart, e.g. a real
    MOSFET/BJT LiveSPICE has no model for).

    This is the exact machinery grid_adequacy.py's own --backend "ngspice" already used
    inline (one netlist dump via LIVESPICE_CLI at construction, then gen_dataset_from_schx.
    _run_ngspice per render) -- factored out here so prepare_excitation.py/preflight.py/
    check_transient_coverage.py can share it too, instead of each needing their own copy or,
    worse, silently falling back to LiveSpiceBackend for a circuit LiveSpice cannot render at
    all (see check_transient_coverage.py's check_coverage(), which was exactly that gap).
    """

    def __init__(self, schx, oversample=2, fixed_params=None, param_map=None, conv=None):
        self.schx = schx
        self.oversample = oversample
        self.fixed_params = fixed_params   # "Name=val,..." string, or None -- see _run_ngspice
        self.param_map = param_map         # knob-name -> netlist pot Name, or None (identity)
        # Device-model convergence/fidelity overrides (key=val,... parsed to a dict by
        # parse_conv() below) -- e.g. bjt_vaf/bjt_rb/... for a real datasheet-fitted transistor
        # (see schx_to_ngspice.bjt_model's _BJT_OPTIONAL). MUST reach every tool that renders
        # or measures this circuit identically, or one tool sizes/checks against a different
        # transistor response than what the dataset actually trains on -- the same class of
        # bug capture_chain.py's cache_tag/resolve() exist to prevent for the capture chain.
        self.conv = conv or {}
        self.ng_base = None                # filled lazily, once, on first prepare_input

    def _ensure_netlist(self, scratch):
        if self.ng_base is not None:
            return
        netlist_path = Path(scratch) / "netlist.json"
        r = subprocess.run([str(LIVESPICE_CLI), "--circuit", str(self.schx),
                            "--netlist", str(netlist_path)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not netlist_path.exists():
            sys.exit(f"netlist dump failed for {self.schx}: {r.stderr[:300]}")
        self.ng_base = {
            "netlist": str(netlist_path), "koren": False,
            # ot_damp/ot_snub were hardcoded to the EVH 5150's OT ratio (238:1 into 8ohm)
            # for every circuit rendered through this backend, silently wrong for any other
            # OT ratio (e.g. the SVT's 400:1 into 4ohm). Route them through the same --conv
            # key=val channel every other per-circuit device-model override already uses, so
            # a circuit with a different OT just passes ot_damp=.../ot_snub=... in its own
            # --conv string -- default behavior (and every existing device) is unchanged.
            "ot_damp": self.conv.get("ot_damp", "47k"),
            "ot_snub": self.conv.get("ot_snub", "10n"),
            "nfb_comp": self.conv.get("nfb_comp"),
            "conv": self.conv, "method": "trap", "input_upsample": 1,
            "oversample": self.oversample,
        }

    def prepare_input(self, raw, sr, level_v, scratch, tag):
        self._ensure_netlist(scratch)
        peak = float(np.abs(raw).max()) + 1e-12
        scaled = (raw / peak * level_v).astype(np.float32)
        path = f"{scratch}/rawinput_{tag}.wav"
        sf.write(path, scaled, sr, subtype="FLOAT")  # FLOAT: values >1.0 (>1V drive) must survive
        return {"input_raw": path, "n": len(scaled)}

    def _render_one(self, params, handle, scratch, tag):
        ngp = dict(self.ng_base)
        # keyed per-tag, like grid_adequacy's own choose_oversample precedent -- _filesource
        # caches by upsample factor only, so a shared dir would serve one job's filesource
        # back for a different one.
        ngp.update({"input_raw": handle["input_raw"], "fsrc_dir": f"{scratch}/fs_{tag}"})
        out_wav = Path(scratch) / f"ns_{tag}.wav"
        fail = _run_ngspice(0, params, Path(scratch) / f"ng_{tag}", out_wav, handle["n"],
                            120, self.param_map, self.fixed_params, ngp)
        if fail is not None or not out_wav.exists():
            return None
        y, _ = sf.read(str(out_wav), dtype="float64")
        return y

    def render_many(self, jobs, input_handle, scratch):
        if not jobs:
            return {}
        out = {}
        workers = max(1, min(os.cpu_count() or 4, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self._render_one, j["params"], input_handle, scratch, j["tag"]): j["tag"]
                    for j in jobs}
            for f in futs:
                out[futs[f]] = f.result()
        return out


class LtspiceBackend:
    """Renders a hand-written LTspice deck via ltspice_spicelib.py's render_grid (one LTspice
    subprocess per render), for a device whose ngspice-deck counterpart can't converge on real
    playing content at all -- see ltspice_spicelib.py's own docstring for why (a razor-steep
    tanh-bounded op-amp B-source is a genuine Newton-solver dead end in ngspice, independent of
    timestep; LTspice needs a real op-amp macromodel + .ic/uic hints instead, neither of which
    ngspice's B-source style has room for)."""

    def __init__(self, build_deck, tap="spk", maxstep=3e-6, parallel_sims=8, out_scale=0.05,
                 timeout=None):
        self.build_deck = build_deck
        self.tap = tap
        self.maxstep = maxstep
        self.parallel_sims = parallel_sims
        self.out_scale = out_scale
        # Per-render ceiling, forwarded to render_grid. None keeps its duration-scaled default
        # (DEFAULT_TIMEOUT_S_PER_AUDIO_S = 20 s per audio second), which assumes a render runs
        # at better than ~20x realtime. That is a per-render WALL figure, so it does not account
        # for parallel_sims renders competing for the same cores: on a slow circuit the default
        # can kill every job and report it as "RENDER FAILED", indistinguishable from a genuine
        # convergence failure. Measured on the budget clone pedal, a 10 s probe takes ~129 s
        # alone (inside the 200 s default) but well past it with 8 running concurrently.
        self.timeout = timeout

    def prepare_input(self, raw, sr, level_v, scratch, tag):
        wav_path = f"{scratch}/rawinput_{tag}.wav"
        sf.write(wav_path, raw.astype(np.float32), sr, subtype="FLOAT")
        return ltspice_spicelib.load_input(wav_path, level_v, scratch, src_name=f"input_{tag}.wav")

    def render_many(self, jobs, input_handle, scratch):
        if not jobs:
            return {}
        sr_, dur_s_, wav_path_, in_scale_ = input_handle
        outfiles = {j["tag"]: f"{scratch}/pf_{j['tag']}.wav" for j in jobs}
        rg_jobs = [(j["params"], outfiles[j["tag"]]) for j in jobs]
        peaks = ltspice_spicelib.render_grid(self.build_deck, rg_jobs, self.tap, sr_, dur_s_,
                                             wav_path_, in_scale_, scratch,
                                             maxstep=self.maxstep, parallel_sims=self.parallel_sims,
                                             out_scale=self.out_scale, timeout=self.timeout)
        out = {}
        for j in jobs:
            pk = peaks[outfiles[j["tag"]]]
            if pk is None:
                out[j["tag"]] = None
            else:
                y, _ = sf.read(outfiles[j["tag"]], dtype="float64")
                out[j["tag"]] = y
        return out
