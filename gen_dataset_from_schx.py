#!/usr/bin/env python3
"""
Build a parametric training dataset by simulating a .schx circuit across a knob-combination
grid, one WAV per combination (parallel batch processor for LiveSPICE/ngspice/cpp harnesses).

livespice backend (no code changes needed for new circuits):
    python gen_dataset_from_schx.py --backend livespice \\
        --schx "/path/to/Overdrive Special Preamp.schx" \\
        --knobs volume \\
        --input sweep.wav --output ./training_data

    # List all pots in a schx (omit --knobs):
    python gen_dataset_from_schx.py --backend livespice --schx circuit.schx

cpp backend (--knobs is required -- the harness has its own schematic registry this script
cannot see, so there is no default knob list to fall back to):
    python gen_dataset_from_schx.py --backend cpp --circuit myamp_preamp \\
        --knobs gain,bass,middle,treble,volume \\
        --input sweep.wav --output ./training_data

Output (sharded by 2-digit prefix — ~100 files per dir):
    training_data/
        config.json
        sweep.wav
        params.csv
        sig/00/000000.npy
        ...

Post-processing:
    python gen_dataset_from_schx.py --combine training_data/
        → training_data/outputs.npy   (float32, shape [N_combos, N_samples])
"""

import atexit, argparse, csv, fcntl, hashlib, json, math, os, re, shutil, signal, socket, stat, subprocess, sys, threading, time
import xml.etree.ElementTree as ET

import acm_circuit
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from dataclasses import dataclass
from typing import List

import numpy as np
import soundfile as sf
from shard import parse_shard
from cpu_topology import physical_cpu_count

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "harness/build_o3/harness"


def _find_livespice_cli() -> Path:
    """Resolve THE oracle -- there must be exactly one.

    This repo used to carry its own livespice_cli, a near-copy of the C++ emitter project's. The two
    drifted, as duplicates do: a fix that makes an unknown --params name a hard error (rather than
    silently rendering at the defaults, so that every "swept" combination comes out IDENTICAL and
    the trainer learns the knob does nothing) landed in one copy and not the other. Two tools built
    from one schematic, disagreeing about what the device's knobs ARE -- the same failure the
    emitter's ParamExtractor had.

    So there is now one: mrgeneko/livespice-cli, a small standalone public repo (extracted from
    the emitter project's oracle/ directory, which used to build the identical binary in place --
    see its history if you need the "why here, not there" reasoning). It builds against the mrgeneko/LiveSPICE fork, not
    upstream LiveSPICE as-is, because upstream has physics bugs and an oracle should not inherit
    them: the CenterTapTransformer's ampere-turns equation was missing a factor of 2 (load power came
    out at 2x the power entering the winding), and the pentode computes plate current from the PLATE
    voltage, so it cannot fit datasheet currents or reach real-tube current at low plate voltage.

    The fork's rule: it carries only documented physics fixes, each recorded in its commit history
    and checked against the previous binary, and a change that alters existing behaviour is added
    as an opt-in model switch that is bit-identical by default (Pentode.Model: PlateScaled, the
    original equation, unless a schematic sets Model="Koren"). A schematic that opts in is only
    valid on a livespice_cli built with that switch; an older build ignores the attribute and
    renders it wrongly, so the recorded verdict says "partial" until every render machine has rebuilt.

    What keeps this an oracle is independence from the thing under test, not an unmodified solver:
    the C++ emitter is tested against it, and it is never built from the emitter's own
    sources. This repo has no functional dependency on the emitter itself -- only on this small CLI
    wrapper.

    Order: $LIVESPICE_CLI, then a sibling livespice-cli checkout, then the local legacy copy.
    """
    env = os.environ.get("LIVESPICE_CLI")
    if env:
        return Path(env)

    oracle = HERE.parent / "livespice-cli" / "publish" / "livespice_cli"
    if oracle.exists():
        return oracle

    legacy = HERE / "livespice_cli/publish/livespice_cli"
    if legacy.exists():
        print("warning: using this repo's legacy livespice_cli. The oracle lives in "
              "https://github.com/mrgeneko/livespice-cli -- build it there, or set "
              "$LIVESPICE_CLI.", file=sys.stderr)
        return legacy

    return oracle  # report the path we WANT when it is missing


LIVESPICE_CLI = _find_livespice_cli()


def _find_acm_run() -> Path:
    """The `acm_run`-compatible renderer for --backend acm: $ACM_RUN, else `acm_run` on PATH.

    The contract (flags and outputs this tool relies on) is: `acm_run CIRCUIT.acmod in.wav out.wav
    --prepared off --os N --tol-rel X --tables off --resampler fir-linear --iterations N
    --knob Name=V... [--output NAME] --metrics FILE.json --progress`; it writes a float32 mono wav, prints
    `PROGRESS done/total` lines on stderr and writes a metrics JSON with solves, unconverged, severe,
    divergences, rescues, rescued, max_iterations and dc_converged."""
    env = os.environ.get("ACM_RUN")
    if env:
        return Path(env)
    found = shutil.which("acm_run")
    return Path(found) if found else Path("acm_run")


ACM_RUN = _find_acm_run()
# Transient peak (V) used by the ACM transient gate when there is no recipe sidecar. Corners measured on the
# ADA MP-1 onset at 1.46-2.34 V; the gate checks every corner against this value.
DEFAULT_ACM_TRANSIENT_PEAK_V = 3.0
# Seconds of silence --backend acm runs through the circuit before the input (acm_run --lead-in; discarded from the output, so
# the render stays sample-aligned with the input). A cold start has a settling transient (supply sag, coupling caps): measured on
# a sag/ac amp, ESR against the settled render 0.37 in the first second, 8e-3 in the second, 2e-7 from 2 s; amps with a slow
# supply need longer. When the circuit file has a valid prepared (settled) state the render starts from it with ACM_LEAD_IN_PREPARED_S
# instead: measured 2026-10-09 on four sag/ac amps against a 20 s lead-in, the 6 s lead-in is within 4e-9 ESR, the prepared state
# plus 0.5 s within 3e-10 (the prepared state alone 4e-7, from the mains-phase alignment and the resampler history). Whether a
# file's state is valid is known only to the renderer (the file's hash and measurement version), so it is probed once per circuit
# (_acm_prepared_state_usable) rather than guessed from the file.
ACM_LEAD_IN_S = 6.0
ACM_LEAD_IN_PREPARED_S = 0.5
# --oversample auto decides on the settings the dataset will contain, not on its single worst corner (see choose_oversample)
OVERSAMPLE_SAMPLE_N = 8        # settings drawn evenly from the combinations, beside the knob extremes
OVERSAMPLE_UPPER_MULT = 3.0    # the sampled settings' 90th percentile may be this many times the target
OVERSAMPLE_CORNER_MULT = 10.0  # the worst knob-extreme setting may be this many times the target (a guard against a stiff corner)
ACM_AUTO_LADDER = (1, 2, 3, 4, 6, 8, 16)   # --oversample auto tries these, cheapest first, against a 32x reference
ACM_EMITTED_LIB = None   # --acm-emitted-lib (default $ACM_EMITTED_LIB): emitted solver tables for acm_run, used where a circuit has one (see render_backends.acm_emitted_args)
ACM_STEPS = {}   # --backend acm: circuit parameter name -> (N positions, grid already holds indices), for knobs marked --steps. acm_run takes a switch's position INDEX (0..N-1) as its value, not a 0..1 fraction
ACM_TABLES = "on"   # acm_run --tables: tabulated tube characteristics (1.12-1.20x faster on the fleet's tube amps, output within ESR 4e-6 of the exact equations)


def _acm_circuit_for(schx: str) -> Path:
    """The circuit file --backend acm renders: `schx` itself when it is one, else the same stem with .acmod."""
    return acm_circuit.acmod_path(schx)


def _acm_circuit_problem(schx: str) -> str:
    """"" if the .acmod next to this source was imported from exactly this source, else why not. A `.acmod` given as the
    circuit is its own source: it only has to be readable.

    A stale circuit file would render the OLD circuit and say nothing: it records the schematic's SHA-256
    and that is compared here, at startup, before any render."""
    import hashlib
    acm = _acm_circuit_for(schx)
    if not acm.exists():
        return f"{acm.name} not found next to {Path(schx).name}: import it first (acm_import)"
    try:
        from backend_verdicts import flat_view
        recorded = (flat_view(json.loads(acm.read_text())).get("source") or {}).get("sha256", "")
    except (OSError, ValueError, AttributeError):
        return f"{acm.name} is not readable JSON"
    if acm_circuit.is_acmod(schx):
        return ""
    actual = hashlib.sha256(Path(schx).read_bytes()).hexdigest()
    if recorded != actual:
        return (f"{acm.name} is STALE: it was converted from a different version of {Path(schx).name} "
                f"(recorded sha256 {recorded[:12] or 'none'}, the schematic is {actual[:12]}); convert it again")
    return ""


from acm_knobs import acm_folded_lead_in, acm_knob_args, acm_switch_value  # noqa: E402  (shared with the probes)


def _acm_args(schx: str, input_wav, out_wav, oversample: int, iterations: int, params: str, speaker: str = None,
             metrics=None, progress: bool = True, lead_in: float = 0.0, prepared: bool = False) -> list:
    """The acm_run command line for one render (see _find_acm_run for the contract). prepared: start from the file's prepared state
    (acm_run --prepared auto; it falls back to the DC point when the file has none, which is why the caller probes first)."""
    args = [str(ACM_RUN), str(_acm_circuit_for(schx)), str(input_wav), str(out_wav),
            "--prepared", "auto" if prepared else "off", "--os", str(oversample or 4), "--tol-rel", "1e-4", "--tables", ACM_TABLES,
            "--resampler", "fir-linear", "--iterations", str(iterations or 256)]
    if metrics:
        args += ["--metrics", str(metrics)]
    if progress:
        args += ["--progress"]
    from render_backends import acm_emitted_args
    emitted = acm_emitted_args(ACM_RUN, ACM_EMITTED_LIB)
    lead_in = acm_folded_lead_in(_acm_circuit_for(schx), lead_in, "--fold-switches" in emitted)
    if lead_in > 0:
        args += ["--lead-in", f"{lead_in:g}"]
    args += acm_knob_args(_acm_circuit_for(schx), dict(kv.split("=", 1) for kv in (params or "").split(",") if "=" in kv), ACM_STEPS)
    if speaker:
        args += ["--output", speaker]
    args += emitted
    return args


def renderer_identity(backend: str) -> dict:
    """Which renderer produced a dataset, recorded in config.json (the manifest) so a dataset can be traced to a solver revision.

    name: the backend; version: its revision string, or "unidentified" when it cannot be read; profile: the numerics profile of
    the solver, where the backend has one ("physical" for acm). A dataset is only comparable sample-for-sample with another
    rendered by the same name, version and profile. esr_vs_oracle is null until a validation step fills it (an independent
    renderer's ESR on the same input); the backends here do not compute it themselves."""
    ident = {"name": backend, "version": "unidentified", "profile": None, "esr_vs_oracle": None}
    try:
        if backend == "acm":
            r = subprocess.run([str(ACM_RUN), "--build-info"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                ident["version"] = r.stdout.strip().splitlines()[0]
            ident["profile"] = "physical"
        elif backend == "livespice":
            from prepare_excitation import solver_identity
            ident["version"] = solver_identity("livespice")
            ident["profile"] = "livespice"
    except Exception:
        pass
    return ident


_acm_prepared_cache: dict = {}
_acm_prepared_lock = threading.Lock()


def _acm_prepared_state_usable(schx: str) -> bool:
    """Does the renderer accept this circuit file's prepared state? Probed once per circuit (a render of a few milliseconds of silence
    with --prepared auto, reading prepared_state_used from the metrics), cached for the run. False on any failure, which just means the
    long lead-in is used."""
    key = str(_acm_circuit_for(schx))
    with _acm_prepared_lock:
        if key in _acm_prepared_cache:
            return _acm_prepared_cache[key]
        ok = False
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                probe_in = Path(td) / "probe.wav"
                import soundfile as sf
                sf.write(str(probe_in), np.zeros(256, dtype=np.float32), 48000, subtype="FLOAT")
                metrics = Path(td) / "probe.json"
                r = subprocess.run(_acm_args(schx, probe_in, Path(td) / "probe_out.wav", 2, 64, "", metrics=metrics, progress=False, prepared=True),
                                   capture_output=True, text=True, timeout=600)
                if r.returncode == 0 and metrics.exists():
                    ok = int(json.loads(metrics.read_text()).get("prepared_state_used", 0)) == 1
        except Exception:
            ok = False
        _acm_prepared_cache[key] = ok
        return ok


def _acm_notices(stderr: str, tables_requested: bool = False) -> str:
    """What acm_run said on a render that succeeded: its warnings and notes (a node with no DC path, a stale quality table, prepared
    state or output scale), and emitted tables that matched nothing. Paths are shortened to file names."""
    out = []
    for line in (stderr or "").splitlines():
        line = line.strip()
        if line.startswith(("warning:", "note:")):
            line = re.sub(r"(?:/[^/\s:]+)+/", "", line)
        elif not (tables_requested and line.startswith("emitted: 0 of ")):
            continue
        if line not in out:
            out.append(line)
    return " | ".join(out)[:600]


def _acm_stats(metrics_path) -> dict:
    """acm_run's --metrics file as the stats dict _newton_failure() reads, plus the extras."""
    j = json.loads(Path(metrics_path).read_text())
    return dict(solves=int(j.get("solves", 0)), unconverged=int(j.get("unconverged", 0)), severe=int(j.get("severe", 0)),
                first=int(j.get("first_bad_sample", -1)), last=-1, divergences=int(j.get("divergences", 0)),
                dc_converged=int(j.get("dc_converged", 1)), rescues=int(j.get("rescues", 0)), rescued=int(j.get("rescued", 0)),
                max_iterations=int(j.get("max_iterations", 0)),
                # render cost, for params.csv's proc_time / dsp_load (the livespice path parses these from stdout)
                wall_seconds=float(j.get("wall_seconds", -1.0)), realtime_factor=float(j.get("realtime_factor", 0.0)))


def _acm_table_floor(schx: str, target: float, tol_rel: float = 1e-4) -> int:
    """The lowest oversample the circuit file's own quality table allows at the backend's tolerance: the cheapest ROBUST cell (no divergence, no
    severe unconverged solve, finite) at that tolerance, the default 24-sample filter and this backend's tables setting whose ESR is within
    `target`. The table is worst case over acm_quality's knob plan and the stress signal, so it is more conservative than the auto probe's sampled
    windows at a few settings: the probe once picked 1x for a pedal whose table reads ESR 1.59 at 1x (the HM-2, 2026-10-09). 1 when the file
    has no usable table (no floor)."""
    try:
        from backend_verdicts import flat_view
        d = flat_view(json.loads(_acm_circuit_for(schx).read_text()))
        cells = (d.get("quality") or {}).get("measured", {}).get("cells") or []
    except (OSError, ValueError):
        return 1
    # acm_quality measures the tables axis only at the live preset's tolerance, so at this backend's tolerance the cells are usually the exact-equation
    # ones; the tables move ESR by 1e-10..6e-6, nothing the floor can see, so any tables setting counts. Found on the Deluxe c12q: with the
    # tables setting required, no cell matched, there was no floor and the probe picked 1x where the table reads 1.5e-2.
    at_tol = [c for c in cells if abs(c.get("tol_rel", 0) - tol_rel) < 1e-12 and c.get("fir_half_length", 24) == 24]
    if not at_tol:
        return 1
    if not any(c.get("robust") and c.get("esr", 1e9) <= target for c in at_tol):
        return max(c["oversample"] for c in at_tol) if at_tol else 1   # nothing measured meets the target: start the ladder at the top measured rate
    return min(c["oversample"] for c in at_tol if c.get("robust") and c.get("esr", 1e9) <= target)


def check_oracle(backend: str) -> None:
    """Preflight: does this backend's oracle/harness actually exist? Exits with a
    clear, actionable message (built vs. not built vs. wrong path) if not -- instead
    of letting the first real render fail deep into a run with a raw subprocess
    FileNotFoundError, which is what happens with no check at all (confirmed: this is
    exactly what grid_adequacy.py and run_pipeline.py's own STEP 1 used to hit,
    since neither called this check before this was factored out to be shared).

    Callers: gen_dataset_from_schx.py's own generation path, run_pipeline.py (once, up
    front, covering every step that will need the oracle), grid_adequacy.py."""
    if backend == "cpp" and not HARNESS.exists():
        print(f"Harness not found at {HARNESS}. Build it first.", file=sys.stderr)
        sys.exit(1)
    if backend == "acm" and not (ACM_RUN.exists() or shutil.which(str(ACM_RUN))):
        print(f"ERROR: acm_run not found ({ACM_RUN}). Point $ACM_RUN at an acm_run-compatible renderer.", file=sys.stderr)
        sys.exit(1)
    if backend in ("livespice", "ngspice") and not LIVESPICE_CLI.exists():
        env = os.environ.get("LIVESPICE_CLI")
        print(f"ERROR: livespice_cli not found at {LIVESPICE_CLI}", file=sys.stderr)
        if env:
            print("       ($LIVESPICE_CLI is set to this path -- check it's correct and built)",
                  file=sys.stderr)
        else:
            print("       Clone it (recursively -- it has its own nested submodule) as a "
                  "SIBLING of this repo:", file=sys.stderr)
            print("         git clone --recurse-submodules https://github.com/mrgeneko/livespice-cli",
                  file=sys.stderr)
            print("         cd ../livespice-cli && ./build.sh", file=sys.stderr)
            print("       ...or point $LIVESPICE_CLI at an existing build.", file=sys.stderr)
        sys.exit(1)
    if backend in ("ngspice", "ngspice-deck") and not shutil.which("ngspice"):
        print("ngspice not found on PATH. Install it (e.g. apt install ngspice).", file=sys.stderr)
        sys.exit(1)
    if backend == "ltspice-deck":
        from ltspice_spicelib import LTSPICE_BIN
        if not LTSPICE_BIN.exists():
            env = os.environ.get("LTSPICE_BIN")
            print(f"ERROR: LTspice not found at {LTSPICE_BIN}", file=sys.stderr)
            if env:
                print("       ($LTSPICE_BIN is set to this path -- check it's correct)", file=sys.stderr)
            else:
                print("       Install LTspice XVII, or point $LTSPICE_BIN at its binary "
                      "(Contents/MacOS/LTspice inside the .app bundle).", file=sys.stderr)
            sys.exit(1)


# ---------------------------------------------------------------------------
# Orphan-process safeguard
# Track all live Popen objects so an atexit / SIGTERM handler can kill them.
# Without this, killing the Python process leaves livespice_cli workers
# running as orphans indefinitely.
# ---------------------------------------------------------------------------

_procs_lock = threading.Lock()
_active_procs: set = set()


def _kill_active_procs():
    with _procs_lock:
        for p in list(_active_procs):
            try:
                p.kill()
            except Exception:
                pass


def _sigterm_handler(*_):
    sys.exit(1)  # triggers atexit


atexit.register(_kill_active_procs)
# render_backends imports this module back; when that first happens on a worker thread (the acm oversample prewarm), signal.signal raises ValueError.
if threading.current_thread() is threading.main_thread():
    signal.signal(signal.SIGTERM, _sigterm_handler)


# ---------------------------------------------------------------------------
# schx discovery (livespice backend)
# ---------------------------------------------------------------------------

def check_backend(schx: Path, backend: str, ap) -> None:
    """Refuse a backend that cannot faithfully render this device.

    Which backends work is a fact about the SIMULATOR, not the circuit, so it cannot be derived from
    a .schx. It is declared in the circuit's verdicts (a `<stem>.backends.toml` sidecar or the circuit file's `backend_validity` member) and enforced here. A device with no entry
    is assumed valid -- absence of evidence, not a claim.

    Two kinds of failure, and they deserve different treatment:

      LOUD    the backend throws or refuses. Harmless -- you find out at once, and the combination is
              recorded as failed. The metal-distortion pedal on livespice is this: Circuit.SimulationDiverged near
              t=2.65s, exit 134, no output (its ~250x-gain distortion core is unstable under a fixed
              timestep, and oversample 2 -> 32 does not help). Declared anyway so you learn in two
              seconds instead of after every combination has crashed in turn, and so you are pointed
              at the backend that works.

      SILENT  the backend renders the circuit WRONGLY and says nothing. THIS is what makes the file
              worth enforcing rather than merely writing down. livespice's fixed-timestep BJT solve
              collapses TRANSISTOR GYRATORS to a flat response -- measured ~flat 20 dB where ngspice
              and the real pedal swing 16 dB (200 Hz) to 25 dB (5 kHz). It does not warn and it does
              not fail; it hands back a valid, plausible, FLAT pedal. (Our MT-2 .schx sidesteps this
              by substituting ideal inductors for the gyrators -- which is also why it is an
              APPROXIMATION of the pedal on every backend, and why the schematic itself is worth
              distrusting.)
    """
    # Verdicts come from <stem>.backends.toml beside the .schx (wins when present) or else from
    # the `backend_validity` member of <stem>.acmod beside it (see backend_verdicts.py). Same pattern as the excitation's
    # <stem>.recipe.json -- found by deriving the path from the file we were handed, so there
    # is no registry to locate, no env var to know about, and no device slug or filename to
    # match. The verdicts travel WITH the schematic when it is copied, and work identically for
    # a circuit this project has never seen: write one next to your own .schx and this fires.
    #
    # The devices.toml fallback is GONE (2026-09-04). It reached a verdict through two name
    # indirections -- slug -> registry entry -> .schx filename -- which a bring-your-own-circuit
    # user could never satisfy and a rename broke silently, and it required knowing to set
    # PARAMETRIC_DEVICES, which nobody would. Every verdict it used to serve now lives in a
    # sidecar (or the circuit file); keeping a further lookup path would only let the two drift.
    #
    # ABSENCE IS ANNOUNCED, not silent. A safety check that says nothing when it is doing
    # nothing is worse than no check: someone who believes they are protected gets output
    # identical to someone who is not, and a device that genuinely cannot be rendered on the
    # chosen backend renders "successfully" into a wrong dataset.
    from backend_verdicts import read_backend_verdicts
    if backend == "acm":
        return _check_backend_acm(schx, ap)
    if acm_circuit.is_acm_only(schx):
        ap.error(f"{Path(schx).name}: only --backend acm renders this kind of circuit; {backend!r} needs a .schx")
    spec_all, source, err = read_backend_verdicts(schx)
    if source is None:
        print(f"note: no {schx.stem}.backends.toml beside this .schx and no `backend_validity` "
              f"member in {schx.stem}.acmod -- nothing is checking whether "
              f"{backend!r} can faithfully render it. Record verdicts in one of them (see a "
              f"device repo's docs/backend-validity.md) if you have characterised a backend "
              f"for this circuit.", file=sys.stderr)
        return
    if spec_all is None:
        print(f"note: backend-validity gate INACTIVE -- {source} exists but {err}. "
              f"Nothing is checking whether {backend!r} suits this circuit.",
              file=sys.stderr)
        return
    _lint_backend_sidecar(spec_all, source)
    return _apply_backend_verdict(spec_all, backend, schx.stem, source, ap)


# Backends that may legitimately appear as a key. Not all are renderable by THIS script
# (--backend is cpp/livespice/ngspice); ltspice/*-deck verdicts are recorded for the deck
# tooling, so an unknown key is not by itself an error.
_KNOWN_BACKENDS = ("acm", "livespice", "cpp", "ngspice", "ngspice-deck", "ltspice", "ltspice-deck")
_VERDICT_KEYS = ("valid", "reason")


def _acm_verdict_from_json(schx: Path) -> dict | None:
    """Derive a acm verdict from <stem>.acmod (the measured quality table), or None if absent.

    Unlike the other backends, libacm's validity IS derivable: acm_quality records per-cell robustness
    (finite, no divergences, no severe unconverged steps). Valid if at least one measured cell is
    robust; invalid if cells were measured and none is. A table whose source sha256 no longer
    matches the .schx is reported as stale in the reason (still valid -- the engine imports the
    .schx directly -- but the measured numbers no longer describe it).
    """
    import hashlib
    import json
    cj = schx.with_suffix(".acmod")
    if not cj.exists():
        return None
    try:
        from backend_verdicts import flat_view
        d = flat_view(json.loads(cj.read_text()))
    except Exception as e:
        return {"valid": "partial", "reason": f"{cj.name} failed to parse ({e}); no measured verdict."}
    cells = (d.get("quality") or {}).get("measured", {}).get("cells") or []
    stale = ""
    sha = (d.get("source") or {}).get("sha256")
    try:
        if sha and not acm_circuit.is_acmod(schx) and sha != hashlib.sha256(schx.read_bytes()).hexdigest():
            stale = f" {cj.name} is STALE (source sha256 differs from {schx.name}); import it again."
    except OSError:
        pass
    if not cells:
        return {"valid": True, "reason": f"{cj.name} has no measured cells; imported directly.{stale}"}
    robust = [c for c in cells if c.get("robust")]
    if not robust:
        return {"valid": False,
                "reason": f"none of the {len(cells)} measured cells in {cj.name} is robust "
                          f"(divergence/unconverged/non-finite at every setting).{stale}"}
    return {"valid": True, "reason": f"{len(robust)}/{len(cells)} measured cells robust in {cj.name}.{stale}"}


def _check_backend_acm(schx: Path, ap) -> None:
    """acm verdict: an explicit `acm = {...}` in the sidecar or the circuit file's
    `backend_validity` wins; else derived from <stem>.acmod; else announced as unchecked
    (libacm imports the .schx directly, so absence is not a refusal)."""
    from backend_verdicts import read_backend_verdicts
    specs, source, err = read_backend_verdicts(schx)
    if specs is None:
        specs = {}
        if source is not None:
            print(f"note: {source} {err}; ignoring it for the acm verdict.", file=sys.stderr)
    else:
        _lint_backend_sidecar(specs, source)
    if not specs.get("acm"):
        derived = _acm_verdict_from_json(schx)
        if derived is None:
            print(f"note: no acm verdict for {schx.stem} (no `acm` entry in "
                  f"{source or schx.stem + '.backends.toml'}, no {schx.stem}.acmod) -- assumed valid.",
                  file=sys.stderr)
            return
        specs = dict(specs, acm=derived)
        source = schx.with_suffix(".acmod").name
    return _apply_backend_verdict(specs, "acm", schx.stem, source, ap)


def _lint_backend_sidecar(specs: dict, name: str) -> None:
    """Warn about a sidecar that parses but cannot do its job.

    These files are HAND-WRITTEN -- nothing generates them, because a verdict records what a
    SIMULATOR can and cannot do and that cannot be derived from a .schx. So the failure mode is
    a typo, and both typos are silent in the worst way:

      livespcie = { valid = false }   -> "records no verdict for livespice, assumed valid",
                                         indistinguishable from an uncharacterised device
      livespice = { vaild = false }   -> valid defaults to True, and the reason is printed as
                                         an ordinary approving note, so it looks like the gate
                                         ran and passed the circuit

    The second is nastier: the author's own "this backend is invalid" text is displayed while
    the backend is allowed. Typo-matching rather than unknown-key-rejection, so a legitimate
    key this script does not render (ltspice) is not flagged.
    """
    import difflib
    for key, spec in specs.items():
        if key not in _KNOWN_BACKENDS:
            near = difflib.get_close_matches(key, _KNOWN_BACKENDS, n=1, cutoff=0.8)
            if near:
                print(f"WARNING: {name} declares a backend {key!r}, which looks like a typo for "
                      f"{near[0]!r}. As written this verdict is DEAD -- nothing reads it, and "
                      f"{near[0]!r} is left assumed-valid.", file=sys.stderr)
            continue
        if not isinstance(spec, dict):
            continue
        for k in spec:
            if k not in _VERDICT_KEYS:
                near = difflib.get_close_matches(k, _VERDICT_KEYS, n=1, cutoff=0.7)
                hint = f" (typo for {near[0]!r}?)" if near else ""
                print(f"WARNING: {name} [{key}] has unknown key {k!r}{hint}. Only "
                      f"{', '.join(_VERDICT_KEYS)} are read; if you meant to declare validity, "
                      f"this backend is currently assumed VALID.", file=sys.stderr)
        v = spec.get("valid", True)
        if not (isinstance(v, bool) or (isinstance(v, str) and v.strip().lower() == "partial")):
            print(f"WARNING: {name} [{key}] has valid={v!r}, which is neither true, false nor "
                  f"\"partial\". Any other truthy value is treated as VALID.", file=sys.stderr)


def _apply_backend_verdict(specs: dict, backend: str, label: str, source: str, ap) -> None:
    """Shared by the sidecar and the (deprecated) registry path, so the two cannot diverge."""
    spec = specs.get(backend)
    if not spec:
        print(f"note: {label} records no verdict for --backend {backend} -- assumed valid "
              f"(absence of evidence, not a claim).", file=sys.stderr)
        return
    # THREE states, not two. The registry already uses a third -- ampeg-svt-power-amp declares
    # ngspice = { valid = "partial" } -- but this code only ever did a truthiness test, so
    # "partial" passed as though it were `true`, printing its own reason as an ordinary note.
    # That reason reads "BUT NOT YET USABLE: below ~100 Hz the output is UNPHYSICAL ... 2297 W
    # at 40 Hz ... That is ringing, not output." A backend the registry says is unusable in
    # part of the audio band should not be indistinguishable from one that is simply fine: this
    # file's own header exists to separate LOUD failures from SILENT ones, and a partial
    # backend is the silent kind wearing a note.
    #
    # Still not fatal -- "partial" means usable WITH KNOWN LIMITS, and which limits matter
    # depends on the grid and the excitation, which this gate cannot judge. So: warn, quote the
    # limits, and let the operator decide. Anything else truthy is treated as valid, as before.
    verdict = spec.get("valid", True)
    if isinstance(verdict, str) and verdict.strip().lower() == "partial":
        print(f"WARNING: {label} on {backend} is declared PARTIAL, not valid -- usable "
              f"with known limits, and nothing here can judge whether they matter for your "
              f"grid or excitation. Read this before trusting the dataset:\n"
              f"  {spec.get('reason', '(no reason recorded)')}", file=sys.stderr)
        return
    if verdict:
        if spec.get("reason"):
            print(f"note: {label} on {backend}: {spec['reason']}", file=sys.stderr)
        return

    def _usable(s):
        v = s.get("valid", True)
        return bool(v) and not (isinstance(v, str) and v.strip().lower() == "partial")
    ok = [b for b, s in specs.items() if _usable(s)]
    partial = [b for b, s in specs.items()
               if isinstance(s.get("valid"), str) and s["valid"].strip().lower() == "partial"]
    ap.error(
        f"\n\n  {label} CANNOT be rendered faithfully with --backend {backend}.\n\n"
        f"  {spec.get('reason', '(no reason recorded)')}\n\n"
        f"  Valid backend(s) for this device: {', '.join(ok) if ok else 'NONE RECORDED'}"
        + (f" (plus {', '.join(partial)}: PARTIAL, usable with limits)" if partial else "") + ".\n"
        f"  Declared in {source} — fix it there, not here, if this is wrong.\n")


def parse_schx_controls(schx_path: str) -> dict:
    """Return {normalized_key: control_name} for every CONTROL in the schx.

    A CONTROL IS NOT A COMPONENT, and a dataset must sweep controls.

    A ganged pot is ONE knob with SEVERAL wiper sections, which LiveSPICE models as several
    IPotControl components sharing a GROUP. Upstream's own VST collapses them
    (LiveSPICEVst/SimulationProcessor.cs): a pot with no Group is its own control, named by Name;
    pots WITH a Group become a single control named by the GROUP, whose setter writes PotValue to
    every section. livespice_cli now resolves --params the same way.

    We used to key on Name, and so swept things that are not knobs:

        boutique dual-channel amp   'Clean Master' and 'OD Master' share Group "Master" -- ONE
                     knob, two sections. The shipped dataset swept `clean_master` and left OD
                     Master parked at its default. On the real device those two wipers are on one
                     shaft: that dataset covers a region of the knob space the amp CANNOT REACH,
                     and the model was fitted to it.
        transparent-overdrive pedal its dual-gang Gain is two 100k sections, now Group "Gain".
                     Sweeping them independently means a 2-D grid where the device has ONE axis.

    Combinations are therefore over CONTROLS: one column per knob, written to every section.
    """
    if acm_circuit.is_acm_only(schx_path):   # ngspice / LTspice sources and .acmod files: the knobs are the circuit file's
        return acm_circuit.controls(schx_path)
    tree = ET.parse(schx_path)
    controls = {}
    for comp in tree.getroot().iter("Component"):
        t = comp.get("_Type", "")
        if not any(x in t for x in ("Potentiometer", "VariableResistor", "SPDT", "SP3T", "SP4T", "SP5T")):
            continue
        group = (comp.get("Group") or "").strip()
        name = (comp.get("Name") or "").strip()
        ctrl = group or name           # <- the control
        key = re.sub(r'_+', '_', ctrl.lower().replace(" ", "_"))
        controls[key] = ctrl
    return controls


def parse_schx_pots(schx_path: str) -> dict:
    """Backwards-compat wrapper — returns only pots/variable resistors."""
    return {k: v for k, v in parse_schx_controls(schx_path).items()
            if not any(x in v for x in ("SPDT",))}


def resolve_knobs(knob_keys: List[str], control_map: dict) -> dict:
    """Map user-supplied knob names → exact schx component Names.
    Matching is case-insensitive and ignores extra spaces/hyphens."""
    resolved = {}
    # parse_schx_controls keeps hyphens in its keys; the user side is normalised below, so normalise the map the same way (a control like "RV4-B Ch1 Gain" never matched otherwise)
    lookup = {re.sub(r'_+', '_', key.replace("-", "_")): ctrl for key, ctrl in control_map.items()}
    for k in knob_keys:
        normalized = re.sub(r'_+', '_', k.strip().lower().replace(" ", "_").replace("-", "_"))
        if normalized not in lookup:
            available = ", ".join(sorted(control_map.keys()))
            raise SystemExit(f"Knob '{k}' not found in schx.\nAvailable: {available}")
        resolved[k] = lookup[normalized]
    return resolved


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------

def list_circuits(backend="cpp"):
    """--list prints the circuits built into the cpp harness; the other backends take a .schx via --schx."""
    if backend != "cpp":
        print(f"--list shows the circuits built into the cpp harness; with --backend {backend} pass the circuit as --schx FILE.schx "
              f"(--backend cpp --list to see the harness's own).", file=sys.stderr)
        sys.exit(2)
    check_oracle("cpp")
    subprocess.run([str(HARNESS), "--list"])


def fmt_params(params: dict, param_map: dict = None) -> str:
    """Serialize params dict to 'Name=val,...' string.
    param_map translates user-friendly keys → exact circuit component names. A
    mapped value may be a list of Names (a ganged control, e.g. a dual-gang pot):
    the single knob value is written to every Name in the list."""
    if param_map:
        parts = []
        for k, v in params.items():
            target = param_map.get(k, k)
            if isinstance(target, (list, tuple)):
                parts.extend(f"{n}={v}" for n in target)
            else:
                parts.append(f"{target}={v}")
        return ",".join(parts)
    return ",".join(f"{k}={v}" for k, v in params.items())


# ---------------------------------------------------------------------------
# combination generators
# ---------------------------------------------------------------------------

def grid_combinations(knobs: List[str], values_per_knob: dict) -> List[dict]:
    return [dict(zip(knobs, vs)) for vs in product(*[values_per_knob[k] for k in knobs])]


def random_combinations(knobs: List[str], n: int, seed: int = 0,
                        bounds: dict = None, anchors: bool = True,
                        edge_fraction: float = 0.0) -> List[dict]:
    """N points in the knob hypercube.

    bounds:  {knob: (lo, hi)} per-knob sample range (default (0.0, 1.0)). Lets
             you keep a knob out of a divergent regime (e.g. cap a high-gain
             pot) without dropping it as a variable.
    anchors: if True, deterministically PREPEND boundary points so the extremes
             players actually use are covered (uniform random essentially never
             lands on them): the all-min and all-max corners, plus each knob
             solo at its lo/hi with the others centered. Uniform-random points
             then fill the remainder up to n. Anchors respect `bounds`.
    edge_fraction: share (0..1) of the n points spent on the EDGES of the hypercube, where a
             uniform sample is weakest (in K dimensions almost no uniform point sits at a bound on
             two or more knobs at once, and those multi-knob edges are where a model is least
             constrained). After the anchors: every one of the 2^K corners (if K <= 8 and the
             budget allows), then points with 2 to min(4, K) randomly chosen knobs snapped to their
             lo or hi bound and the rest uniform within bounds. The total is still n.
    """
    import random as rng
    rng.seed(seed)
    bounds = bounds or {}
    lo = {k: float(bounds.get(k, (0.0, 1.0))[0]) for k in knobs}
    hi = {k: float(bounds.get(k, (0.0, 1.0))[1]) for k in knobs}

    combos: List[dict] = []
    if anchors:
        combos.append({k: lo[k] for k in knobs})            # all-min corner
        combos.append({k: hi[k] for k in knobs})            # all-max corner
        for k in knobs:                                    # each knob solo at its extremes
            mid = {kk: (lo[kk] + hi[kk]) / 2 for kk in knobs}
            p_lo = dict(mid); p_lo[k] = lo[k]; combos.append(p_lo)
            p_hi = dict(mid); p_hi[k] = hi[k]; combos.append(p_hi)

    def _key(c):
        return tuple(round(float(c[k]), 12) for k in knobs)
    seen = {_key(c) for c in combos}
    if not 0.0 <= edge_fraction <= 1.0:
        raise ValueError(f"edge_fraction must be within 0..1, got {edge_fraction}")
    n_edge = min(int(round(edge_fraction * n)), max(0, n - len(combos)))
    if n_edge:
        import itertools
        target = len(combos) + n_edge
        if len(knobs) <= 8:                                # every corner of the hypercube
            corners = list(itertools.product((0, 1), repeat=len(knobs)))
            if len(corners) > target - len(combos):        # a budget smaller than 2^K: a spread of corners, not the first few in
                rng.shuffle(corners)                       # product order (every one with the first knobs low; 2026-12-24 review)
            for bits in corners:
                if len(combos) >= target:
                    break
                c = {k: (hi[k] if b else lo[k]) for k, b in zip(knobs, bits)}
                if _key(c) not in seen:
                    combos.append(c); seen.add(_key(c))
        # 2..4 knobs on a bound, the rest uniform. A draw that repeats a setting already in the set is
        # thrown away and drawn again: with few knobs every snapped draw is a corner, and the corners
        # repeat (2026-12-26: a 2-knob, 60-point set held 10 repeats, 50 distinct settings).
        tries = 0
        while len(combos) < target and tries < 1000:
            tries += 1
            kmax = min(4, len(knobs))
            m = rng.randint(min(2, kmax), kmax)
            snapped = set(rng.sample(list(knobs), m))
            c = {k: ((hi[k] if rng.random() < 0.5 else lo[k]) if k in snapped
                     else lo[k] + (hi[k] - lo[k]) * rng.random()) for k in knobs}
            if _key(c) not in seen:
                combos.append(c); seen.add(_key(c))

    tries = 0
    while len(combos) < n:                                  # uniform-random fill within bounds
        c = {k: lo[k] + (hi[k] - lo[k]) * rng.random() for k in knobs}
        tries += 1
        if _key(c) not in seen or tries > 1000:            # uniform draws almost never repeat; the cap is a guard
            combos.append(c); seen.add(_key(c))
    if len(seen) < len(combos):
        raise RuntimeError("sampler produced repeated knob settings")
    return combos[:n]


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------

@dataclass
class Result:
    idx: int
    dsp_load: float = -1.0
    proc_time: float = -1.0
    ok: bool = False
    error: str = ""
    rms: float = 0.0
    peak: float = 0.0
    # What it actually took to make this combination converge. Recorded per row, because
    # "this dataset needed 4x oversampling at high gain" is a property OF THE DATA and the
    # next person deserves to know it without re-deriving it.
    rung: int = 0
    settings: str = ""
    # WHAT THE ORACLE SAID WHILE SUCCEEDING. livespice_cli runs LiveSPICE's own ConsoleLog at
    # MessageType.Warning, and those warnings are emitted on a ZERO exit -- so until now every
    # one was captured into `stderr` and thrown away. The two that matter:
    #     "Failed to find partition initial conditions, simulation may be unstable."
    #     "Warning: Unconnected terminal '<node>'"
    # The first is the solver saying it is not confident in an answer it is about to hand you.
    # The second is a SCHEMATIC defect -- a dangling terminal -- which is a different and
    # arguably worse thing to discover from a trained model rather than from the render.
    # Recorded per row because it is a property of THE DATA: "this combination rendered, but
    # the solver was uneasy at this corner" is exactly what the next person needs.
    warnings: str = ""
    newton_unconverged: int = -1   # unconverged Newton solves in the render (livespice_cli report); -1 = no report


# Single-sample solver-overshoot spike detector (see _finalize_wav). A sample is flagged as a spike
# when it exceeds SPIKE_NEIGHBOR_RATIO x its louder immediate neighbor AND SPIKE_BULK_RATIO x the
# combo's own 99th-percentile |amplitude| (its "normal" ceiling, e.g. the clip rail). Both together:
# the neighbor ratio catches single-sample-ness (real transients span many samples); the bulk ratio
# keeps legitimate transients that ride near the combo's own peak from tripping it. Validated on the
# British-stack amp's sag set: 0 false positives across 1284 clean combos, every clear overshoot
# (>2x the rail) caught. A band-limited waveform physically cannot satisfy both at once, so this is
# a safe hard gate.
SPIKE_NEIGHBOR_RATIO = 3.0
SPIKE_BULK_RATIO = 2.0
# Absolute floor: below this, don't even consider a sample a candidate spike, regardless of the
# ratio checks. Found on the reverse-linear-drive pedal (sweep-v3-declicked.wav, Dist<=0.4/Tone>=0.6): a real,
# smooth, cross-solver-agreeing circuit response to genuine near-Nyquist sweep content (~12kHz,
# only 4 samples/cycle at 48kHz -- confirmed against BOTH the raw pre-decimation ngspice trace
# and an independent emitted-C++ solve, neither of which show any sign of non-
# convergence) peaks at ~0.3-0.38 -- comparable to or below this SAME circuit's own normal
# full-dataset peak range (0.06-1.0 across the 48-combo dataset built on the old sweepv5.wav
# excitation, removed from this repo 2026-08-28 -- see README, "The sweep file"). The ratio checks
# above still flagged it: p99 ("bulk") is a whole-file statistic, and a brief energetic burst in
# an otherwise-quiet 190s sweep doesn't move it much, so 2x bulk is a low bar to clear during
# exactly that burst. A GENUINE solver divergence is not a scale question -- historically it
# blows up to many times ANY circuit's legitimate operating range (an NAM inference divergence
# case examined the same session hit peak=12.39 against a reference peak of 0.46; the docstring's
# original "hundreds of volts against a ~72V rail" framing is the same idea). 2.0 sits comfortably
# above every pedal-class circuit's normal peak (they normalize toward ~1.0) while staying far
# below what an amp/high-voltage circuit's LEGITIMATE peak already is (tens of volts+) -- so it
# changes nothing for those (their real spikes clear 2.0 whether legit-scale or diverged; the
# ratio checks above keep doing the actual discriminating there, exactly as before).
SPIKE_ABS_FLOOR = 2.0


def sig_path(out_dir: Path, idx: int) -> Path:
    return out_dir / "sig" / f"{idx // 100:02d}" / f"{idx:06d}.npy"


def sig_files(out_dir: Path) -> "list[Path]":
    """Every finished render under sig/, in index order. Not sorted(rglob): that is lexicographic on the PATH, so with 10,000 or more
    combinations `sig/100/...` sorts before `sig/11/...` and row i of outputs.npy stops being combination i (the directory is
    `idx // 100:02d`). And not every *.npy: a renderer killed inside np.save leaves `000001.tmp123_456.npy`, whose stem is not an
    integer, which crashed the resume and the collect (2026-12-24 review)."""
    sig = Path(out_dir) / "sig"
    if not sig.exists():
        return []
    return sorted((p for p in sig.rglob("*.npy") if p.stem.isdigit()), key=lambda p: int(p.stem))


def rail_bound(schx_path: str) -> "float | None":
    """Largest output RMS this circuit could physically produce, in wav units. None if unknown.

    EVERY OTHER INTEGRITY CHECK HERE IS SCALE-INVARIANT, and that is not an accident -- crest
    factor is peak/RMS, the spike detector compares a sample to its neighbours and to the
    combination's own p99, and the silence check is a floor. Multiply a whole waveform by
    58,000 and not one of them moves. So the fleet's worst SILENT failure sails through: the
    fuzz pedal renders at exit 0, finite, crest normal, no spikes, RMS 1738 where a correct
    render (confirmed on another backend) is ~0.03.

    A supply rail is the one ABSOLUTE bound available, and it is per-circuit rather than an
    arbitrary number: a circuit cannot SUSTAIN more output than its own supply. Sustained, not
    peak -- inductive kickback and transformer ringing can push a peak past the rail for an
    instant, so this bounds RMS, which nothing physical can.

    Deliberately conservative, and it will miss things:
      * an amp with an output transformer produces output well BELOW its rail (the SVT's
        theoretical ceiling is 49 V rms from a 695 V supply), so a moderately wrong render
        there still passes. This catches catastrophe, not inaccuracy.
      * a circuit with no Rail or VoltageSource component gets no bound at all.
    Measured margins on real renders: Duke 0.2 V against a 9 V rail, Mesa Orange 8.6 V against
    450 V. The failure it catches is 193x over.

    Units: the .schx's Speaker declares V0dBFS, so volts = wav x V0dBFS. Most of this fleet
    uses 1 V, but a few preamps normalise with 100-120 V, and ignoring that would flag them
    wrongly.
    """
    if acm_circuit.is_acm_only(schx_path):
        try:
            return acm_circuit.supply_bound(schx_path)
        except SystemExit:
            return None
    try:
        text = Path(schx_path).read_text()
    except Exception:
        return None
    rails = [abs(float(m.group(1)))
             for m in re.finditer(r'Circuit\.Rail[^/]*?Voltage="(-?[\d.]+)\s*V?"', text)]
    # An amp whose supply is an AC mains source through a rectifier ('(sag ac)' builds) declares that supply as a VoltageSource whose
    # Voltage is an expression such as "495*Sin[314.159265*t] V", not as a Rail. Its peak is the leading number. Without it the only Rail
    # is the bias supply (-38 V), and a 100 W amp that legitimately sustains 40+ V RMS is rejected as "exceeding the supply rail".
    rails += [abs(float(m.group(1)))
              for m in re.finditer(r'Circuit\.VoltageSource[^/]*?Voltage="(-?[\d.]+)', text)]
    if not rails:
        return None
    m = re.search(r'Circuit\.Speaker[^/]*?V0dBFS="(-?[\d.]+)\s*V?"', text)
    v0 = float(m.group(1)) if m else 1.0
    return max(rails) / v0 if v0 > 0 else None


def _trace_line(path: Path, kind: str, idx: int, *fields) -> None:
    """Append one trace line (2026-12-25 duplicate-audio investigation). kind: 'knobs' (the exact knob string sent to the
    renderer), 'raw' (hash of the renderer's own output file, before any processing), 'saved' (hash of the saved samples).
    One file per process, so concurrent workers never write the same file."""
    try:
        d = path.parent.parent.parent / "render_trace"
        d.mkdir(exist_ok=True)
        with open(d / f"{os.getpid()}.csv", "a") as f:
            f.write(",".join([kind, str(idx), *map(str, fields), str(os.getpid()), f"{time.time():.3f}"]) + "\n")
    except OSError:
        pass


# A flagged spike is not always a solver error: the Fender Twin Reverb produces one-sample pulses at its speaker node that are the
# same at a tighter tolerance and in acm_run --reference (2026-12-27). For --backend acm a flagged sample is therefore re-rendered
# in reference mode, and the combination is kept only if the reference shows every flagged sample too.
SPIKE_CONFIRM_FRACTION = 0.85   # the reference must reach this fraction of the flagged value, with the same sign, within +-2 samples
SPIKE_CONFIRM_MAX = 64          # more flagged samples than this is a broken render, not worth confirming
SPIKE_CONFIRM_PREROLL_S = 2.0   # excerpt audio before the flagged sample, so capacitors and supply sag are in their running state
SPIKE_CONFIRM_TAIL_S = 0.25


def _acm_reference_args(args: list, input_wav, out_wav) -> list:
    """The generator's acm_run command turned into a reference render of another input: the same circuit, knobs, output and
    prepared state, without the accuracy settings (they would override --reference)."""
    out = [args[0], args[1], str(input_wav), str(out_wav)]
    rest = iter(args[4:])
    for a in rest:
        if a in ("--os", "--tol-rel", "--tol-abs", "--tables", "--resampler", "--iterations", "--metrics", "--lead-in", "--tables-lib"):
            next(rest)
        elif a != "--progress":
            out.append(a)
    return out + ["--reference"]


def _acm_confirm_spikes(args: list, input_wav, sig, indices, timeout_s: float = 1800.0):
    """(True, note) when a reference render reproduces every flagged sample of sig; (False, why) otherwise. indices are
    positions in sig, which is sample-aligned with input_wav. Any failure to confirm rejects."""
    import tempfile
    if len(indices) > SPIKE_CONFIRM_MAX:
        return False, f"{len(indices)} flagged samples, more than {SPIKE_CONFIRM_MAX}"
    x, sr = sf.read(str(input_wav), dtype="float32")
    pre, tail = int(SPIKE_CONFIRM_PREROLL_S * sr), int(SPIKE_CONFIRM_TAIL_S * sr)
    pending = sorted(int(i) for i in indices)
    with tempfile.TemporaryDirectory() as td:
        seg_in, seg_out = Path(td) / "in.wav", Path(td) / "out.wav"
        while pending:
            start = max(0, pending[0] - pre)
            group = [i for i in pending if i - pending[0] <= sr]   # one excerpt for spikes within a second of each other
            pending = pending[len(group):]
            sf.write(str(seg_in), x[start:group[-1] + tail], sr, subtype="FLOAT")
            try:
                r = subprocess.run(_acm_reference_args(args, seg_in, seg_out), capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return False, "reference render timed out"
            if r.returncode != 0:
                return False, f"reference render failed: {r.stderr.strip()[-200:]}"
            ref, _ = sf.read(str(seg_out), dtype="float32")
            for i in group:
                near = ref[max(0, i - start - 2):i - start + 3]
                value = float(sig[i])
                seen = float(np.max(near * np.sign(value))) if len(near) else 0.0
                if seen < SPIKE_CONFIRM_FRACTION * abs(value):
                    return False, f"sample {i}: {value:.1f} is {seen:.1f} in the reference render"
    return True, f"{len(indices)} flagged sample(s) reproduced by the reference render"


def _finalize_wav(idx, path, out_wav, expected_frames, max_crest, dsp=-1.0, proc_t=-1.0,
                   warmup_s=1.0, rail_rms=None, capture=None, confirm_spikes=None):
    """Read out_wav, run integrity + crest checks, save .npy. Shared by all backends.

    `capture`, if given, is the virtual capture chain's kwargs (see capture_chain.py) --
    the audio-interface input stage a HARDWARE NAM capture goes through and a direct node
    probe skips. Applied AFTER every validity check and BEFORE np.save, deliberately:

      - the checks above (rail bound, crest, solver spikes, silent) ask "did the SIMULATOR
        produce a valid render", which is a question about the raw circuit. Filtering first
        would lower RMS -- on Duke of Tone (Distortion) by 2.2x -- and quietly make the
        absolute rail check more permissive, masking the very divergence it exists to catch.
      - but rms/peak are RECOMPUTED from the filtered signal afterwards, because combine()
        normalises the dataset using `peak` from params.csv. Recording raw stats beside
        filtered data would set output_scale from a peak the stored samples never reach.
    """
    _trace_line(path, "raw", idx, hashlib.sha1(Path(out_wav).read_bytes()).hexdigest())
    sig, sr = sf.read(str(out_wav))
    sig = sig.astype(np.float32)
    if not np.isfinite(sig).all():
        out_wav.unlink(missing_ok=True)
        return Result(idx, error="NaN/Inf in output — solver may have diverged")
    if expected_frames and len(sig) < expected_frames * 0.99:
        out_wav.unlink(missing_ok=True)
        return Result(idx, error=f"truncated: {len(sig)} of {expected_frames} samples")
    # Skip the DC-solver startup transient (~0.5-1s ring before settling, see circuit
    # docs' "Known artifacts") when computing divergence-detection stats, so it doesn't
    # trip a false positive on otherwise-clean, quiet (e.g. low-gain) combinations. The
    # full untrimmed signal is still saved — sample position must stay aligned with
    # sweep.wav, which param_train.py's ParamDataset crops using the same offset.
    warmup_n = int(warmup_s * sr)
    stats_sig = sig[warmup_n:] if len(sig) > warmup_n else sig
    rms = float(np.sqrt(np.mean(stats_sig ** 2)))
    peak = float(np.max(np.abs(stats_sig)))
    if rms < 1e-6:
        out_wav.unlink(missing_ok=True)
        return Result(idx, error=f"silent WAV: RMS={rms:.2e}")
    # Crest factor (peak/RMS) is a scale-invariant divergence detector: clean audio
    # sits <~10, numerical runaway spikes to tens–thousands. Fail those.
    # ABSOLUTE bound, where every check above and below is relative. See rail_bound().
    if rail_rms and rms > rail_rms:
        out_wav.unlink(missing_ok=True)
        return Result(idx, error=f"output exceeds the supply rail: RMS={rms:.4g} > {rail_rms:.4g} "
                                 f"(circuit's own max rail / speaker V0dBFS). A circuit cannot "
                                 f"SUSTAIN more than its supply -- this render is wrong, not loud")
    crest = peak / (rms + 1e-9)
    if max_crest > 0 and crest > max_crest:
        out_wav.unlink(missing_ok=True)
        return Result(idx, error=f"unstable: crest={crest:.0f} > --max-crest {max_crest:g} "
                                 f"(peak={peak:.1f} rms={rms:.2f}) — likely numerical divergence")
    # Isolated single-sample spikes: a band-limited render CANNOT jump to several times its immediate
    # neighbors in one sample. The stiff power-amp Newton solve occasionally overshoots for a single
    # timestep (|hundreds| against a ~72 V rail) then recovers -- a SOLVER ARTIFACT, not real amp
    # behavior, and a poison training target. HARD-FAIL it so the LiveSPICE Newton solve gets fixed at
    # the source rather than the glitch silently entering the dataset. The discriminator is single-
    # sample-ness (a real transient spans many samples, so its neighbors are comparable); the crest
    # check above misses these because one sample barely moves the RMS.
    asig = np.abs(stats_sig)
    neigh = np.maximum(np.concatenate(([0.0], asig[:-1])), np.concatenate((asig[1:], [0.0])))
    bulk = float(np.percentile(asig, 99.0))   # the combo's own "normal" ceiling (e.g. the clip rail)
    spikes = ((asig > SPIKE_NEIGHBOR_RATIO * neigh) & (asig > SPIKE_BULK_RATIO * bulk)
              & (asig > SPIKE_ABS_FLOOR))
    n_spikes = int(spikes.sum())
    confirmed = ""
    if n_spikes and confirm_spikes is not None:
        offset = len(sig) - len(stats_sig)
        ok, note = confirm_spikes(sig, np.flatnonzero(spikes) + offset)
        if ok:
            confirmed, n_spikes = note, 0
        else:
            _trace_line(path, "spike_rejected", idx, note)
    if n_spikes:
        wi = int(np.argmax(np.where(spikes, asig, 0.0)))
        out_wav.unlink(missing_ok=True)
        return Result(idx, error=f"solver spike: {n_spikes} isolated single-sample overshoot(s); "
                                 f"worst |{asig[wi]:.0f}| at sample {wi} (neighbors<={neigh[wi]:.1f}, "
                                 f"p99={bulk:.1f}) — LiveSPICE Newton overshoot, not real")
    warn = []
    if confirmed:
        warn.append(f"spikes-confirmed:{confirmed}")
    if crest > 15:
        warn.append(f"crest:{crest:.0f}")
    if peak <= 2.0:
        clip_frac = float(np.mean(np.abs(stats_sig) > 0.999))
        if clip_frac > 0.01:
            warn.append(f"clipping:{clip_frac*100:.1f}%")
    if capture:
        from capture_chain import capture_chain as _cc
        sig = _cc(sig, sr, **capture)
        _st = sig[warmup_n:] if len(sig) > warmup_n else sig
        rms = float(np.sqrt(np.mean(_st.astype(np.float64) ** 2)))
        peak = float(np.max(np.abs(_st)))
    # Write-to-temp + atomic rename, same convention/reasoning as _filesource() above: a
    # reader (resume-skip's existence check, --combine, a cross-machine rsync mid-collect)
    # must never observe a half-written .npy. A direct np.save(str(path), sig) has no such
    # guarantee -- a killed process (e.g. distribute_pull.py's slow-worker quarantine) can
    # leave a truncated file sitting at the final name, which existence-based resume-skip
    # would then treat as done.
    # np.save APPENDS ".npy" to a string/Path target that doesn't already end in it, so the
    # temp name must carry an explicit ".npy" suffix itself -- passing it a bare ".tmpID"
    # name (like _filesource()'s np.savetxt does) makes np.save silently write to
    # "<name>.tmpID.npy" instead, and the os.replace below would then fail to find "<name>.tmpID".
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}_{threading.get_ident()}.npy")
    np.save(str(tmp), sig)
    os.replace(tmp, path)
    # Trace (2026-12-25): one line per saved render -- combination index, hash of the saved samples, the process and the time --
    # so duplicate audio can be traced to the render that produced it. One file per process: no shared-write races.
    try:
        _trace_line(path, "saved", idx, hashlib.sha1(np.ascontiguousarray(sig).tobytes()).hexdigest())
    except OSError:
        pass
    out_wav.unlink(missing_ok=True)
    return Result(idx, dsp, proc_t, True, " ".join(warn), rms, peak)


def _filesource(raw_wav: Path, up: int, cache_dir: Path) -> str:
    """Write (and cache) the XSPICE filesource for a given input_upsample factor.

    THE FILESOURCE MUST BE A FUNCTION OF input_upsample, and it was not.

    It used to be built ONCE, up front, with the upsample factor baked in -- and `ng` never carried
    the factor at all, so _run_ngspice always read the same prebuilt file. Meanwhile _rungs
    *escalated* input_upsample on every retry. The key it set was never read.

    So THE RETRY LADDER'S input_upsample ESCALATION WAS A COMPLETE NO-OP: rungs 1 and 2 re-rendered
    byte-identically to rung 0 and failed the same way, while the log cheerfully announced
    "escalating to rung 1 ... input_upsample=2". The reverse-linear-drive pedal's entire convergence
    story rests on input_upsample. The one lever that fixes it was disconnected.

    Upsampling matters and is genuinely double-edged: ngspice's
    filesource has no interpolation mode, so it linearly interpolates the (t, v) pairs at whatever
    internal step it needs. Linear interpolation of near-Nyquist content is a crude reconstruction
    that ACCIDENTALLY low-passes it. Proper bandlimited upsampling removes that accidental damping and
    feeds the solver the true, full-amplitude high-frequency content -- which fixes some knob settings
    and breaks others.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fs = cache_dir / f"fsrc_up{up}.txt"
    if fs.exists():
        return str(fs)
    x, sr = sf.read(str(raw_wav))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if up > 1:
        from scipy.signal import resample_poly
        x = resample_poly(x, up, 1).astype(np.float32)
        sr = sr * up
    t = np.arange(len(x)) / sr
    # Write-to-temp + atomic rename: parallel probe renders (choose_oversample /
    # audit_convergence) share a cache dir, and two threads racing the exists()
    # check above must not interleave writes into the same half-written file.
    tmp = fs.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
    np.savetxt(str(tmp), np.column_stack([t, x.astype(np.float32)]), fmt="%.8f %.6f")
    os.replace(tmp, fs)
    return str(fs)


def _run_ngspice_deck(idx, params, out_wav, timeout_s, deck, fixed_params=None):
    """Render one combination through a hand-written per-device deck (a gen_<device>_ngspice.py's
    build_deck/KNOB_NAMES) instead of the generic schx-to-ngspice translation -- for a device
    whose hand-written deck has fixes/topology the generic translator doesn't carry (e.g. the
    Boss OD-3's finite rail impedance, needed for real-audio convergence at low Drive; see
    parametric-devices/pedals/gen_boss_od3_ngspice.py's own "RAIL IMPEDANCE" docstring section).

    Reuses ngspice_spicelib.render_one() -- the SAME primitive render_ngspice_deck.py (ad hoc
    renders) and preflight.py's NgspiceBackend (knob-sanity checks) already use -- so a device's
    fix lives in exactly one deck module and every caller (ad hoc render, preflight, and now real
    dataset generation) sees it identically. `deck` is built once in main() (input loaded once,
    reused across every combination) with keys build_deck/probe_node/sr/t/input_src/tmp/maxstep.

    `fixed_params` (--fixed-params NAME=VAL,...) is merged into `params` before every render,
    same convention as _run_ngspice's ngspice-schx path -- a knob pinned in [fixed] (e.g. a
    volume control excluded from the swept grid) must reach build_deck() as an explicit value,
    not rely on the deck module's own KNOB_DEFAULTS: those two can and do coincide by accident
    (this device's Level default happens to be 0.5, the same value a config might pin it at),
    which would hide this exact gap until someone pinned a knob at a NON-default value and
    silently got the wrong render.

    Returns a failure Result, or None on success. On success `out_wav` is OVERWRITTEN at REAL
    VOLTS before returning: render_one/render_grid write a peak-normalized int16 wav (fine for
    ad hoc listening, but _finalize_wav's rail-bound/crest checks and combine()'s cross-dataset
    normalization both need genuine circuit-output voltage, not an arbitrary per-file scale) --
    same undo-the-normalization formula as render_backends.NgspiceBackend.render_many, so this
    doesn't invent a second, subtly different reconstruction of the same thing.
    """
    if fixed_params:
        params = dict(params)
        for kv in fixed_params.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                params[k.strip()] = float(v)
    from ngspice_spicelib import render_one
    pk = render_one(deck["build_deck"], params, str(out_wav), deck["probe_node"],
                    deck["sr"], deck["t"], deck["input_src"], deck["tmp"],
                    maxstep=deck.get("maxstep", 3e-6), timeout=timeout_s)
    if pk is None:
        return Result(idx, error="ngspice-deck: did not converge at any timestep "
                                 "(maxstep, maxstep/3, maxstep/10 all failed)")
    from scipy.io import wavfile as _wavfile
    out_sr, y16 = _wavfile.read(str(out_wav))
    sig = (y16.astype(np.float64) / (0.9 * 32767.0) * pk).astype(np.float32)
    sf.write(str(out_wav), sig, out_sr, subtype="FLOAT")
    return None


def _run_ngspice(idx, params, path, out_wav, expected_frames, timeout_s,
                 param_map, fixed_params, ng):
    """Translate netlist (baked pots) -> ngspice -> resample to 48k -> out_wav.
    Returns a failure Result, or None on success."""
    import sys as _sys
    _ngdir = str(Path(__file__).resolve().parent / "ngspice")
    if _ngdir not in _sys.path:
        _sys.path.insert(0, _ngdir)
    import schx_to_ngspice as X

    nl = json.load(open(ng["netlist"]))
    pmap = param_map or {}
    pots = {pmap.get(k, k): float(v) for k, v in params.items()}     # knob -> pot Name
    if fixed_params:
        for kv in fixed_params.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                pots[k.strip()] = float(v)
    dur = expected_frames / 48000.0
    csv_path, cir_path = path.with_suffix(".csv"), path.with_suffix(".cir")
    over = int(ng.get("oversample", 1) or 1)
    # the filesource is a FUNCTION of input_upsample, so a rung that raises it actually
    # changes the input the solver sees. It used not to -- see _filesource.
    pwl = (_filesource(Path(ng["input_raw"]), int(ng.get("input_upsample", 1) or 1),
                       Path(ng["fsrc_dir"]))
           if ng.get("input_raw") else ng["input"])
    cir_path.write_text(X.translate(nl, pots=pots, input_pwl=pwl, dur=dur,
                                    csv=str(csv_path), koren=ng.get("koren", False),
                                    ot_damp=ng.get("ot_damp", "47k"), ot_snub=ng.get("ot_snub", "10n"),
                                    nfb_comp=ng.get("nfb_comp"), input_mode="filesource",
                                    oversample=over, conv=ng.get("conv"),
                                    method=ng.get("method", "trap")))
    proc = subprocess.Popen(["ngspice", "-b", str(cir_path)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with _procs_lock:
        _active_procs.add(proc)
    try:
        try:
            proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.communicate()
            return Result(idx, error=f"ngspice timeout after {timeout_s}s")
    finally:
        with _procs_lock:
            _active_procs.discard(proc)
    cir_path.unlink(missing_ok=True)
    # A NEGATIVE returncode is a signal, not a solve: ngspice CRASHED (macOS builds
    # SIGSEGV on filesources >=384k points, and on ~2s clips). Reporting it as
    # "diverged at t~0?" sent a whole afternoon chasing convergence knobs at a bug
    # that was never a convergence bug -- and it must not match the retry ladder's
    # convergence keywords, because every rung crashes identically.
    if proc.returncode is not None and proc.returncode < 0:
        return Result(idx, error=f"ngspice killed by signal {-proc.returncode} "
                                 f"(crash, not a solve failure -- e.g. the macOS "
                                 f"filesource-size segfault)")
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return Result(idx, error="ngspice produced no output (diverged at t~0?)")
    d = np.loadtxt(str(csv_path))
    csv_path.unlink(missing_ok=True)
    if d.ndim < 2 or len(d) < 2:
        return Result(idx, error="ngspice: too few rows (diverged at t~0)")
    ng_t, ng_v = d[:, 0], d[:, 1]
    if ng_t[-1] < dur * 0.99:
        return Result(idx, error=f"ngspice aborted at {ng_t[-1]:.3f}s of {dur:.3f}s (diverged)")
    if over > 1:
        # anti-aliased resample: interp to over*48k uniform, FIR-decimate to 48k.
        # This removes the >24kHz content the amp emits before it folds into audband.
        from scipy.signal import decimate
        grid_hi = np.arange(expected_frames * over) / (48000.0 * over)
        sig_hi = np.interp(grid_hi, ng_t, ng_v)
        sig = decimate(sig_hi, over, ftype="fir", zero_phase=True).astype(np.float32)
        if len(sig) < expected_frames:
            sig = np.pad(sig, (0, expected_frames - len(sig)))
        sig = sig[:expected_frames]
        # THE DECIMATION FILTER CAN RING PAST THE SIGNAL'S OWN PEAK, isolated single-
        # sample overshoots at fast transients -- found on the reverse-linear-drive pedal (Dist=1.0,
        # a guitar pick-attack transient at t=51.6s): sig_hi (the pre-decimate,
        # correctly time-aligned upsampled signal) peaked at 1.007 there, but the
        # FIR-decimated output spiked to 1.074, a single out-of-range sample with
        # smooth ~0.1-0.2 values on both sides -- not a real circuit excursion, an
        # anti-aliasing-filter ringing artifact (confirmed: neither ftype="iir" nor
        # resample_poly avoid it, just reduce it -- ringing near a sharp transient
        # is inherent to lowpass filtering, not a property of the filter design
        # chosen here). A lowpass filter should not synthesize peaks the input to
        # it didn't have, so clip to sig_hi's own peak -- self-referential, no
        # magic constant, and a no-op on the overwhelming majority of renders
        # (verified on the reverse-linear-drive pedal: 4 samples out of 528,000 in the reproducer).
        hi_peak = float(np.max(np.abs(sig_hi)))
        sig = np.clip(sig, -hi_peak, hi_peak)
    else:
        grid = np.arange(expected_frames) / 48000.0    # naive interp (aliases HF)
        sig = np.interp(grid, ng_t, ng_v).astype(np.float32)
    sf.write(str(out_wav), sig, 48000, subtype="FLOAT")
    return None


# ---------------------------------------------------------------------------
# convergence escalation
# ---------------------------------------------------------------------------

# Failures a stiffer solve can actually fix. Anything else -- a bad knob name, a missing file,
# an unknown backend -- will fail identically on every rung, so retrying just burns an hour.
#
# "spike"/"overshoot" were missing until 2026-07-21: _finalize_wav's single-sample-spike detector
# (isolated Newton overshoot, see its own docstring) returns an error string that matched NONE of
# these keywords, so a spike failure was never escalated -- it failed once at the base rung and
# gave up immediately, even though the retry ladder's whole design intent ("failures a stiffer
# solve can actually fix") explicitly covers this exact failure mode, and the British-stack amp's
# sag precedent (internal engineering notes #12) confirms oversample *can* clear these. Found on
# the high-headroom clean amp (sag): the real dataset generation run hard-failed ~87% of its first
# 107 combinations, nearly all on spike errors that had never been given a single retry.
_CONVERGENCE_FAILURE = re.compile(
    r"diverg|NaN|Inf|timestep too small|singular|convergence|no convergence|"
    r"unstable|crest|truncated|timeout|iteration|spike|overshoot|newton:",
    re.IGNORECASE)


# ---- Newton convergence report -------------------------------------------------------------
# livespice_cli prints one line on stderr after every render:
#     newton: solves=9331200 unconverged=101 (0.0011%) severe=100 first_sample=294792 last_sample=441570 ...
# An "unconverged" solve ran out of iterations; "severe" ones were still taking a step of more than a volt
# when they did. Until this existed nothing read the line, so a render with a hundred such solves came
# back as a clean file (it ended up in params.csv's `warnings` column and nowhere else). A render whose
# unconverged fraction is above NEWTON_MAX_FRACTION, or that has ANY severe solve, now FAILS, and the
# retry ladder escalates it like any other convergence failure -- unless more oversample is not
# helping (see _render_with_ladder). --newton-check warn|off restores the old behaviour.
_NEWTON_STATS = re.compile(
    r"newton: solves=(\d+) unconverged=(\d+) \(([\d.]+)%\) severe=(\d+) first_sample=(-?\d+) last_sample=(-?\d+)")
ACM_NEWTON_MAX_FRACTION = 1e-5  # --backend acm default
NEWTON_MAX_FRACTION = 1e-6     # unconverged / solves above this fails the render
NEWTON_CHECK = "fail"          # off | warn | fail
# Per-iteration Newton step limit in volts, passed to livespice_cli --trust-region (0 = off, the default). A step whose
# norm exceeds it is scaled down, direction kept. It is CIRCUIT-SPECIFIC, so it is opt-in per device (`trust_region`
# in a config, or --trust-region V). Measured with livespice_cli at 4x, 9.7 s stress signal:
#   Ampeg SVT preamp, Volume 0.8      : 101 unconverged solves off, 0 at 10 / 30 / 60 V; output unchanged
#                                       (ESR 1.03e-3 against a 16x render either way), so it no longer needs 8x;
#   Ampeg SVT preamp, all knobs up    : 1593 off, 755 at 30 V (it halves them; oversample does not help);
#   Ampeg SVT Full, defaults / V=0.8  : 0 off, 0 at 30 and 100 V;
#   Fender Deluxe Reverb Full (tubes2): 12 off, 1740 at 30 V (WORSE: a power amp's plate steps are legitimately larger);
#   Soldano SLO-100 Crunch Full       : 0 off, 81 at 30 V (WORSE);
#   JCM800 / Tweed preambles, AC30    : 0 either way, output identical to rounding.
# So pick it per circuit, and read the `newton:` report (--newton-check) to see whether it helped.
TRUST_REGION_V = 0.0


def _ls_solver_args() -> list:
    """Solver flags every livespice_cli render of this run shares (probe, audit and dataset renders must agree)."""
    return ["--trust-region", f"{TRUST_REGION_V:g}"] if TRUST_REGION_V > 0 else []


def _parse_newton_stats(stderr: str):
    m = _NEWTON_STATS.search(stderr or "")
    if not m:
        return None
    return dict(solves=int(m.group(1)), unconverged=int(m.group(2)), severe=int(m.group(4)),
                first=int(m.group(5)), last=int(m.group(6)))


def _newton_failure(stats: dict, oversample: int) -> str:
    """The error for a render whose Newton solves failed, or "" if it is clean enough."""
    if not stats or not stats["solves"]:
        return ""
    frac = stats["unconverged"] / stats["solves"]
    if stats["severe"] > 0 or frac > NEWTON_MAX_FRACTION:
        return (f"newton: {stats['unconverged']} unconverged solves ({stats['severe']} severe) of "
                f"{stats['solves']} at oversample {oversample}, from sample {stats['first']} to {stats['last']}")
    return ""


def _is_convergence_failure(err: str) -> bool:
    return bool(err) and bool(_CONVERGENCE_FAILURE.search(err))


def _rungs(backend: str, oversample: int, ng: dict, iterations: int = 256) -> list:
    """Escalating convergence settings, cheapest first.

    We ALREADY KNEW how to fix these -- the reverse-linear-drive pedal needed input_upsample=4,
    the metal-distortion pedal needed diode_cjo damping -- but that knowledge lived only in a
    caller's memory of which flags to pass, and was NEVER REACHED FOR when a render actually
    failed. A failed combination just recorded its error and the run carried on with a hole in
    the dataset.

    So: escalate on failure, and record which rung won.

    The livespice ladder raises --iterations as well as --oversample, which matters more than it
    looks: livespice_cli DEFAULTS TO 8 NEWTON ITERATIONS and 8 is not enough for stiff circuits.
    The mid-hump overdrive pedal needs 45 -- at the default the SOLVER SILENTLY STOPS SHORT and hands back a
    converged-looking answer that is 5.8e-03 wrong. That is not a crash; it is worse, because
    nothing reports it. (The C++ emitter now measures the cap per circuit.)
    """
    if backend == "acm":
        # acm_run's solver already has a line search, a damped rescue pass and junction limiting, so the ladder
        # is only oversample (doubling from the start value, which may be 1, 3 or 6, up to 32x), with 4x the iterations on the last rung.
        rungs, o = [], oversample or 4
        while True:
            rungs.append(dict(oversample=o, iterations=iterations))
            if o >= 32:
                break
            o = min(o * 2, 32)
        rungs[-1] = dict(rungs[-1], iterations=iterations * 4)
        return rungs
    if backend == "livespice":
        os_ = oversample or 2
        # RUNG 0 IS ALREADY 256 ITERATIONS, and that is not paranoia -- it is a bug fix.
        #
        # livespice_cli defaults to 8 Newton iterations and 8 IS NOT ENOUGH for a stiff circuit.
        # The mid-hump overdrive pedal at Drive=0.5 needs 45; below that THE SOLVER SILENTLY STOPS SHORT and
        # hands back a converged-LOOKING answer. Measured against the same render at 256, on the
        # ACTUAL dataset input (sweep60_composite.wav): ESR 7.38e-03. That is -21 dB of error,
        # baked into the training data, with nothing to catch it. It is not a crash, so the retry
        # ladder below cannot save us -- there is no failure to retry.
        #
        # And it is FREE: LiveSPICE breaks out of the Newton loop the moment it converges, so a
        # high ceiling costs nothing where it is not needed. Measured render time, the mid-hump
        # overdrive pedal and Large Muffin, --iterations 8 vs 128: identical to 0.01 s.
        #
        # An under-converged dataset is worse than a failed one. A failed combination is a hole
        # you can see; an under-converged one is a lie you cannot.
        #
        # ESCALATION CEILING: 128. It was raised to 256 on 2026-08-30 to find out whether more
        # oversample would rescue the rectifier amp's Orange Master=1.0 corner, which exhausted
        # os=8/16/32 with identical spikes. That question is now ANSWERED, and the answer is no.
        #
        # Measured on Mesa RED (sag v30) at RD Gain=0.1/Red Master=0.2, 2026-09-14, rendering the
        # same cell at three timesteps:
        #
        #   oversample   8   worst |12| at sample 890319, neighbours <= 3.0, p99 5.7
        #   oversample  64   worst |12| at sample 890319, neighbours <= 3.3, p99 5.7
        #   oversample 128   worst |12| at sample 890319, neighbours <= 3.4, p99 5.7
        #
        # Same sample index, same magnitude, across a 16x range of timestep. This failure class
        # is INVARIANT to oversample, so the upper rungs cannot fix it -- they only cost time:
        # rung 5 alone runs ~32x a normal render, and the ladder burned >2.5 h on that one cell
        # before being killed. docs/livespice-newton-damping-proposal.md reached the same
        # conclusion independently ("oversample 8/16/32 identical; ladder to 256 cannot help")
        # and identifies the cause: the undamped Newton step converges to a DIFFERENT ROOT, which
        # a finer timestep does not address.
        #
        # 128 is kept rather than dropping to 32 because the rungs below it do genuinely rescue
        # ordinary stiffness (the published Orange escalated 18/576 combinations and all of them
        # landed by rung 2). What is removed is only the rung that this measurement shows cannot
        # help, and which costs the most.
        #
        # THE REAL FIX IS CIRCUIT-SIDE. The same cell renders CLEAN at oversample 8 when the
        # triodes carry grid capacitance (SimulateCapacitances + Cgp/Cgk/Cpk, as Soldano and
        # Tweed already do): rms 1.179 / peak 14.355, sitting monotonically between its
        # neighbours (0.965/10.670 and 2.150/20.393). Bounding dV/dt at the grid nodes keeps the
        # Newton iterate in the correct basin. It costs ~5.5x render time.
        rungs, o = [], os_
        while True:
            # `iterations` is the Newton cap for EVERY rung (default 256, settable per device via
            # --iterations / a config's `iterations`): a circuit whose hot corners wander into the
            # wrong root at 256 (Marshall Bluesbreaker at its 7.5 V excitation, 2026-09-26: 3 of 9
            # hot corners ran away at oversample 8 / 256, 0 of 9 at 8 / 1024) is fixed by more
            # iterations at the SAME timestep, which the oversample-only ladder never tried.
            rungs.append(dict(oversample=o, iterations=iterations))
            if o >= 128:
                break
            o *= 2
        return rungs

    if backend == "ngspice":
        # ESCALATE BEYOND THE DEFAULTS, and never repeat one.
        #
        # The ladder used to be written as `max(up, 2), max(up, 4)` etc., which silently COLLAPSES for
        # any circuit whose caller already passes fixed --conv/--method/--input-upsample flags. The
        # reverse-linear-drive pedal, run with input_upsample=4, method=gear AND diode_cjo already
        # set -- every rung came out IDENTICAL, and a failing combination was retried five times with
        # exactly the same settings. A retry ladder that does not escalate is just a slower failure.
        #
        # NOTE `conv` is a DICT here ({"diode_cjo": "100p", ...}), parsed from the k=v,k=v CLI string
        # long before this point -- it is NOT the string it looks like. Treating it as one raised
        # TypeError and took the WHOLE ngspice BACKEND down: every run died building the ladder,
        # before a single combination was rendered.
        base = dict(ng or {})
        out = [dict(base)]

        def escalate(**kw):
            r = dict(out[-1])
            r.update(kw)
            if r != out[-1]:          # only if it actually changes something
                out.append(r)

        # tmax: cheapest-first, tried BEFORE input_upsample. Found on the reverse-linear-drive pedal (Dist<=0.4,
        # Tone>=0.6, sweep-v3-declicked.wav): a "ngspice killed by signal 11" crash at the
        # default tmax (one audio period, 20.8333u) that input_upsample escalation never fixed
        # (measured up to 4x -- no effect, consistent with input_upsample's OWN retirement note
        # elsewhere: it densifies the filesource, it does not change the solver's internal step
        # ceiling). Forcing finer internal steps directly is what fixed it -- 4x (5u) alone
        # already stopped the crash; 8x (2.6u) tried as a second rung for margin. Halving further
        # from here would just keep slowing every combination for one already-fixed corner, so
        # the ladder stops at 8x rather than continuing to escalate blindly.
        c0 = dict(base.get("conv") or {})
        tmax0_s = str(c0.get("tmax") or "20.8333u")
        try:
            tmax0 = float(tmax0_s[:-1]) if tmax0_s.endswith("u") else float(tmax0_s)
        except ValueError:
            tmax0 = 20.8333
        for factor in (4, 8):
            c = dict(out[-1].get("conv") or {})
            c["tmax"] = f"{tmax0 / factor:.4f}u"
            escalate(conv=c)

        up = int(base.get("input_upsample", 1) or 1)
        escalate(input_upsample=up * 2)          # BEYOND the default, not up to it
        escalate(input_upsample=up * 4)

        if base.get("method") != "gear":         # the reverse-linear-drive pedal's fix
            escalate(method="gear")

        c = dict(out[-1].get("conv") or {})      # the metal-distortion pedal's fix
        if "diode_cjo" not in c:
            c["diode_cjo"] = "100p"
            escalate(conv=c)

        return out

    if backend == "cpp":
        os_ = oversample or 2
        return [dict(oversample=os_), dict(oversample=os_ * 2), dict(oversample=os_ * 4)]

    return [dict()]


def _rung_str(rung: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(rung.items()) if v not in (None, "", 0))



def _capture_cfg(args):
    """The virtual capture chain's kwargs, or None when disabled.

    Returned as a plain dict (not a filter object) so it is picklable across the worker
    pool AND so the exact settings can be recorded verbatim in config.json -- a dataset
    has to declare the capture chain it was rendered through, or a later reader cannot
    tell a chained dataset from an unchained one and will silently compare the two.
    """
    from capture_chain import resolve
    return resolve(args)   # no --config here; run_pipeline forwards the flags


# seconds of DC-solver startup transient excluded from the rms/peak/crest divergence-detection stats (it can
# otherwise false-positive --max-crest on quiet, low-gain combinations). The saved .npy is NOT trimmed.
DEFAULT_WARMUP_S = 1.0

def process_one(idx: int, params: dict, out_dir: Path, input_wav: Path,
                backend: str, circuit: str = None, schx: str = None,
                param_map: dict = None, fixed_params: str = None,
                speaker: str = None, expected_frames: int = 0,
                timeout_s: int = 1200, oversample: int = 2,
                max_crest: float = 0.0, ng: dict = None,
                warmup_s: float = 1.0, no_retry: bool = False, rail_rms: float = None,
                start_rung: int = 0, capture: dict = None, iterations: int = 256) -> Result:
    """Render one combination, ESCALATING THE SOLVER when it fails to converge.

    A failed combination used to record its error and be forgotten -- leaving a hole in the
    dataset that only surfaced later as "WARNING: N .npy files but M OK rows". We already knew
    how to fix these (the reverse-linear-drive pedal needed input_upsample=4, the metal-distortion
    pedal needed diode_cjo damping); that
    knowledge was just never reached for automatically.

    start_rung: begin the ladder here instead of at 0. Set from a previous run's params.csv --
    the winning rung is recorded per row precisely so it never has to be rediscovered, and until
    now nothing ever read it back: every re-render paid the full failed-rung ladder again.
    """
    path = sig_path(out_dir, idx)
    if path.exists():
        return Result(idx, ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)

    rungs = [dict()] if no_retry else _rungs(backend, oversample, ng, iterations)
    start = min(max(start_rung, 0), len(rungs) - 1)
    last = None
    prev_newton = None
    for i in range(start, len(rungs)):
        rung = rungs[i]
        os_i = rung.get("oversample", oversample)
        ng_i = ng
        if backend == "ngspice":
            ng_i = rung or ng
        r = _render_once(idx, params, out_dir, input_wav, backend, circuit, schx,
                         param_map, fixed_params, speaker, expected_frames, timeout_s,
                         os_i, max_crest, ng_i, warmup_s,
                         iterations=rung.get("iterations"), rail_rms=rail_rms, capture=capture)
        if r.ok:
            r.rung, r.settings = i, (_rung_str(rung) if i else "")
            if i and i > start:
                print(f"  [{idx}] converged on rung {i}: {_rung_str(rung)}", file=sys.stderr)
            return r
        last = r
        # Newton failures that do not fall as the timestep shrinks are a different class (a wrong root,
        # not a step that was too big): the Ampeg SVT preamp's all-knobs-up corner has 1593 unconverged
        # solves at 4x, 1143 at 8x and 816 at 16x. Climbing the ladder further only buys hours, so stop
        # when the count has not at least halved and say so; the combination stays a visible hole.
        if r.error.startswith("newton:") and r.newton_unconverged >= 0:
            if prev_newton is not None and r.newton_unconverged * 2 > prev_newton:
                r.error += (f" [not escalating: unconverged solves did not halve with oversample "
                            f"({prev_newton} -> {r.newton_unconverged}); the failure does not depend on the timestep]")
                return r
            prev_newton = r.newton_unconverged
        # Only a CONVERGENCE failure is worth another attempt. A bad knob name or a missing file
        # fails identically on every rung; retrying it just burns the clock.
        if not _is_convergence_failure(r.error):
            return r
        # A TIMEOUT is a convergence failure the ladder cannot outrun on backends whose
        # escalation is a finer timestep: rung N+1 renders the same audio at 2x the solver
        # cost against the SAME timeout_s, so if rung N ran out of clock, rung N+1 is
        # guaranteed to -- and a hopeless combination used to burn timeout_s x n_rungs
        # (hours) before failing. ngspice is exempt: its rungs change method/damping at
        # roughly equal solver cost, so a retry there can genuinely win.
        if "timeout" in r.error.lower() and backend in ("livespice", "cpp", "acm"):
            r.error = f"{r.error} [not escalating: higher rungs are strictly slower]"
            return r
        if i + 1 < len(rungs):
            # NEVER truncate mid-number. [:80] used to cut the spike error's sample index in
            # half -- "at sample 5072724" logged as "at sample 50727" -- producing a PLAUSIBLE
            # WRONG NUMBER that reads as a valid early-time index. A whole investigation was run
            # against those phantom indices ("the spikes cluster in the silent gap") before the
            # truncation was spotted. Keep the limit generous and make any cut VISIBLE with an
            # ellipsis, so a mangled value can never masquerade as a real one.
            _err = r.error if len(r.error) <= 200 else r.error[:197] + "..."
            print(f"  [{idx}] {_err} — escalating to rung {i+1}: "
                  f"{_rung_str(rungs[i+1])}", file=sys.stderr)

    if last is not None:
        last.error = f"{last.error} [exhausted {len(rungs)} convergence rungs]"
    return last or Result(idx, error="no rungs")


class _StallTimeout(Exception):
    """Raised when a render stops reporting progress -- distinct from running long."""


# STALL_S is a FLOOR, not the whole rule -- the real threshold adapts to what this render is
# actually doing (see _run_with_stall_detect). A fixed constant would put us back where we
# started: a number that has to be right for every machine, circuit and oversample.
#
# Worst case for a FIXED threshold, computed from the measured 18x-realtime Mesa render:
# a 4096-sample chunk is 0.0853 s of audio, so at the ladder ceiling (oversample 256) on the
# slowest machine in this fleet (2.6x the M4 Pro) one chunk takes ~128 s -- and that is the
# AVERAGE chunk, on operating points that are slow precisely because Newton is thrashing.
# 180 s would have had 1.4x margin. Hence the adaptive rule.
#
# The floor covers the window before any progress arrives: circuit parse, simulation build and
# JIT all happen before the first chunk completes.
STALL_S = 600.0
# Once chunks are landing, allow this multiple of the SLOWEST gap seen so far. Self-tuning: a
# machine or oversample that makes chunks 100x slower raises its own threshold 100x, with no
# per-circuit constant to maintain.
STALL_GAP_MULT = 20.0
# Backstop for a live-lock that keeps emitting progress forever. Deliberately generous: it is
# not the primary mechanism any more, just a last resort.
TOTAL_CEILING_MULT = 20.0


def _run_with_stall_detect(proc, base_timeout_s: float):
    """Read a subprocess to completion, failing on a STALL rather than on total elapsed time.

    Returns (stdout, stderr) like communicate(). Raises _StallTimeout if no PROGRESS line
    arrives for STALL_S, or if the whole render exceeds base_timeout_s * TOTAL_CEILING_MULT.
    Both streams are drained by threads -- reading one at a time deadlocks as soon as the
    other's pipe buffer fills, which for a chatty render happens quickly."""
    import threading
    out_buf, err_buf = [], []
    last_progress = [time.time()]

    max_gap = [0.0]

    def _drain(stream, buf, watch):
        for line in iter(stream.readline, ""):
            buf.append(line)
            if watch and line.startswith("PROGRESS "):
                now = time.time()
                max_gap[0] = max(max_gap[0], now - last_progress[0])
                last_progress[0] = now
        stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf, False), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf, True), daemon=True)
    t_out.start(); t_err.start()
    started = time.time()
    ceiling = base_timeout_s * TOTAL_CEILING_MULT
    def _abort(msg):
        # Kill HERE, not in the caller. The drain threads own both pipes, so a caller doing
        # proc.communicate() after the raise reads a closed fd and dies with
        # "OSError: [Errno 9] Bad file descriptor" -- which turns a clean stall report into a
        # crash. Found by testing the failure path, not the happy one.
        proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        raise _StallTimeout(msg)

    while proc.poll() is None:
        now = time.time()
        allowed = max(STALL_S, STALL_GAP_MULT * max_gap[0])
        if now - last_progress[0] > allowed:
            _abort(f"stalled: no progress for {allowed:.0f}s "
                   f"(slowest chunk so far {max_gap[0]:.1f}s, ran {now - started:.0f}s)")
        if now - started > ceiling:
            _abort(f"exceeded total ceiling {ceiling:.0f}s "
                   f"({TOTAL_CEILING_MULT:g}x the per-rung budget) while still reporting "
                   f"progress -- suspect a live-lock")
        time.sleep(1.0)
    t_out.join(timeout=10); t_err.join(timeout=10)
    return "".join(out_buf), "".join(err_buf)


# livespice_cli prints an informational banner (Input/Format/Circuit/Output) on every run.
# Warnings are anything that is not that -- LiveSPICE's own ConsoleLog at MessageType.Warning.
# The trailing ":" binds to the WHOLE alternation, so listing PROGRESS inside it never
# matched: livespice_cli emits "PROGRESS 4096/7924800", with a space, while the descriptive
# banner lines ("Input:", "Format:") carry a colon. Every render therefore reported its own
# progress output as an oracle warning -- 252 of 252 combinations on Duke of Tone, which is
# exactly the "a signal that fires on every render is not a signal" this filter exists to
# prevent. PROGRESS needs a word boundary, not a colon.
_BANNER = re.compile(r"^\s*(?:(?:Input|Format|Circuit|Output|note):|PROGRESS\b)", re.I)


def _render_error(stderr: str, limit: int = 500) -> str:
    """The USEFUL part of a failed render's stderr, for params.csv and the retry ladder.

    Was `stderr[:500]` -- the HEAD. With --progress, livespice_cli floods stderr with
    "PROGRESS n/total" lines, so on a long render the first 500 chars are ENTIRELY progress
    noise and the actual exception, which arrives last, is discarded.

    That is not just an unreadable error column. `_is_convergence_failure()` decides whether
    to escalate the retry ladder by REGEX-MATCHING this string for diverg|NaN|spike|... , so a
    truncated-away "Circuit.SimulationDiverged" reads as a non-convergence failure and the
    combination is never retried at a higher oversample -- it fails once at rung 0 and gives up.
    Measured on Duke of Tone (Overdrive) 2026-09-06: 16 of 28 combinations diverged, 0 of 16
    carried a convergence keyword, every one recorded rung=0, and the ladder (correctly built as
    32/64/128/256) never ran. Gain>=0.75 needed os=64+ and would have been found automatically.

    So: drop the banner/PROGRESS lines _oracle_warnings already knows how to recognise, then
    keep the TAIL, where the exception and its stack live.
    """
    kept = [ln for ln in (stderr or "").splitlines() if ln.strip() and not _BANNER.match(ln)]
    return ("\n".join(kept) or (stderr or ""))[-limit:]


def _oracle_warnings(stderr: str) -> str:
    """LiveSPICE's own warnings from a SUCCESSFUL render, as one line.

    A zero exit is not silence. `livespice_cli` runs LiveSPICE at MessageType.Warning, and the
    warnings that matter arrive on runs that otherwise succeed:

        "Failed to find partition initial conditions, simulation may be unstable."
            -- the solver saying it is not confident in the answer it is handing you. Duke of
               Tone's three real wiring bugs were each found through this message.
        "Warning: Unconnected terminal '<node>'"
            -- a SCHEMATIC defect, not a solver one, and a worse thing to learn about from a
               trained model than from the render that produced it.

    Deliberately NOT a failure. Some are benign, and promoting a warning to an error would make
    a dataset unbuildable over a deprecated symbol. The point is that it stops being invisible:
    it lands in params.csv next to the combination it happened on.

    NOTE it will not catch every wrong answer. The fuzz pedal renders at exit 0, finite, with
    RMS 1738 where a correct render is ~0.03, and says NOTHING -- LiveSPICE is confident and
    wrong. Warnings catch the cases where the solver knows it struggled; the silent ones still
    need a second backend to disagree.
    """
    if not stderr:
        return ""
    keep = [ln.strip() for ln in stderr.splitlines()
            if ln.strip() and not _BANNER.match(ln)]
    return " | ".join(dict.fromkeys(keep))[:300]


def _report_oracle_warnings(out_dir: Path) -> None:
    """Surface what the oracle warned about on renders that SUCCEEDED.

    These land in params.csv per row, but a column nobody opens is barely better than the
    /dev/null they used to go to -- every warning on every zero-exit render was captured into
    `stderr` and dropped. Summarised here, grouped, with the combination count, because the
    shape matters: one corner warning is a corner to look at, and 600 of 648 warning is a
    circuit to look at.
    """
    csv_path = out_dir / "params.csv"
    if not csv_path.exists():
        return
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return
    groups: dict = {}
    for r in rows:
        w = (r.get("warnings") or "").strip()
        if w:
            groups.setdefault(w, []).append(r.get("idx"))
    if not groups:
        return
    total = sum(len(v) for v in groups.values())
    print(f"\nORACLE WARNINGS on {total}/{len(rows)} combination(s) that otherwise SUCCEEDED.")
    print("  These renders produced output and exited 0 -- the solver simply was not quiet "
          "about it.")
    for w, idxs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        shown = ", ".join(str(i) for i in idxs[:6]) + (" ..." if len(idxs) > 6 else "")
        print(f"  [{len(idxs):>4}] {w[:150]}")
        print(f"         idx: {shown}")
    if any("unstable" in w.lower() for w in groups):
        print("  'simulation may be unstable' means the solver could not find partition initial "
              "conditions. On this fleet that has meant a real wiring defect as often as a stiff "
              "circuit -- worth probing intermediate nodes before trusting these combinations.")
    if any("unconnected" in w.lower() for w in groups):
        print("  'Unconnected terminal' is a SCHEMATIC defect, not a solver one. Fix the .schx.")


def _params_header(knobs: list) -> list:
    """The params.csv column order, defined ONCE.

    There are two writers -- the fresh-file path and the repair path that prepends a header to
    a headerless CSV left by an interrupted run -- and they were two separate literals. Adding
    a column to one would give a repaired file a header narrower than its own rows, which
    nothing downstream would notice until a reader silently mis-associated every field.
    """
    return (["idx"] + list(knobs) +
            ["dsp_load", "proc_time", "rms", "peak", "ok", "error", "rung", "solver",
             "warnings"])


def _render_once(idx: int, params: dict, out_dir: Path, input_wav: Path,
                 backend: str, circuit: str = None, schx: str = None,
                 param_map: dict = None, fixed_params: str = None,
                 speaker: str = None, expected_frames: int = 0,
                 timeout_s: int = 1200, oversample: int = 2,
                 max_crest: float = 0.0, ng: dict = None,
                 warmup_s: float = 1.0, iterations: int = None,
                 rail_rms: float = None, capture: dict = None) -> Result:
    path = sig_path(out_dir, idx)
    out_wav = path.with_suffix(".wav")

    try:
        if backend == "ngspice-deck":
            err = _run_ngspice_deck(idx, params, out_wav, timeout_s, ng or {}, fixed_params)
            return err or _finalize_wav(idx, path, out_wav, expected_frames, max_crest,
                                        warmup_s=warmup_s, rail_rms=rail_rms, capture=capture)

        if backend == "ngspice":
            err = _run_ngspice(idx, params, path, out_wav, expected_frames, timeout_s,
                               param_map, fixed_params, ng or {})
            return err or _finalize_wav(idx, path, out_wav, expected_frames, max_crest,
                                        warmup_s=warmup_s, rail_rms=rail_rms, capture=capture)

        if backend == "cpp":
            args = [str(HARNESS), "--input", str(input_wav), "--output", str(out_wav),
                    "--circuit", circuit, "--params", fmt_params(params)]
        elif backend == "livespice":
            swept = fmt_params(params, param_map)
            all_params = f"{fixed_params},{swept}" if fixed_params else swept
            args = [str(LIVESPICE_CLI), "--input", str(input_wav), "--output", str(out_wav),
                    "--circuit", schx, "--params", all_params, *_ls_solver_args(),
                    # --progress turns the wall-clock timeout into a STALL detector: see
                    # _run_with_stall_detect. Harmless if an older livespice_cli ignores it --
                    # use_stall only engages when the flag is present AND lines arrive, and a
                    # binary that emits none simply falls back to the total-timeout path.
                    "--progress"]
            if speaker:
                args += ["--speaker", speaker]
            if oversample and oversample != 2:
                args += ["--oversample", str(oversample)]
            # livespice_cli DEFAULTS TO 8 NEWTON ITERATIONS, and 8 is not enough for stiff
            # circuits -- the mid-hump overdrive pedal needs 45. Below that the solver stops short and returns
            # a converged-LOOKING answer that is 5.8e-03 wrong, silently. Not a crash: worse.
            if iterations:
                args += ["--iterations", str(iterations)]
        elif backend == "acm":
            swept = fmt_params(params, param_map)
            all_params = f"{fixed_params},{swept}" if fixed_params else swept
            acm_metrics = out_wav.with_suffix(".acm_metrics.json")
            prepared = ACM_LEAD_IN_S > 0 and _acm_prepared_state_usable(schx)   # --acm-lead-in 0 means a cold start, as before
            args = _acm_args(schx, input_wav, out_wav, oversample, iterations, all_params, speaker,
                            metrics=acm_metrics, lead_in=ACM_LEAD_IN_PREPARED_S if prepared else ACM_LEAD_IN_S, prepared=prepared)
            _trace_line(path, "knobs", idx, all_params)
        else:
            return Result(idx, error=f"unknown backend: {backend}")

        # STALL DETECTION rather than a total wall-clock budget, when the backend can report
        # progress. A total timeout has to be GUESSED from oversample, and it gets the guess
        # wrong in both directions: it kills a legitimately slow operating point (the Dual
        # Rectifier's Master=1.0 corner needs far more than the 10x-realtime budget its
        # oversample implies -- 55 of 448 combinations were unrenderable purely because of
        # this), while a genuinely hung render still burns the entire budget before dying.
        # "No progress for STALL_S seconds" needs no knowledge of how long the render SHOULD
        # take, kills a real hang in seconds rather than hours, and removes the reason the
        # retry ladder had to refuse escalation after a timeout (higher rungs are slower, so
        # against a FIXED budget they were guaranteed to fail -- against a stall detector they
        # are not). TOTAL_CEILING stays as a backstop for the one case a stall detector cannot
        # see: a live-lock that keeps emitting chunks forever.
        use_stall = (backend in ("livespice", "cpp", "acm")) and "--progress" in args
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        with _procs_lock:
            _active_procs.add(proc)
        try:
            try:
                if use_stall:
                    stdout, stderr = _run_with_stall_detect(proc, timeout_s)
                else:
                    stdout, stderr = proc.communicate(timeout=timeout_s)
            except _StallTimeout as e:
                # already killed and reaped inside the helper
                return Result(idx, error=str(e))
            except subprocess.TimeoutExpired:
                proc.kill(); proc.communicate()
                return Result(idx, error=f"timeout after {timeout_s}s")
            if proc.returncode != 0:
                return Result(idx, error=_render_error(stderr))
            # Zero exit is NOT silence. Keep whatever the oracle warned about; _finalize_wav
            # threads it onto the Result below.
            warned = _oracle_warnings(stderr)
            nstats = _parse_newton_stats(stderr) if backend == "livespice" else None
            if backend == "acm":
                try:
                    nstats = _acm_stats(acm_metrics)
                except (OSError, ValueError) as e:
                    return Result(idx, error=f"acm_run wrote no usable metrics file: {e}")
                finally:
                    try:
                        acm_metrics.unlink()
                    except OSError:
                        pass
                if nstats["divergences"] or not nstats["dc_converged"]:
                    _r = Result(idx, error=("newton: " + ("start-up DC point did not converge" if not nstats["dc_converged"]
                                                          else f"{nstats['divergences']} diverged samples")
                                            + f" at oversample {oversample}"))
                    _r.newton_unconverged = max(nstats["unconverged"], nstats["divergences"])
                    return _r
                warned = "" if not (nstats["unconverged"] or nstats["rescues"]) else (f"acm: unconverged={nstats['unconverged']} severe={nstats['severe']} rescued={nstats['rescued']}/{nstats['rescues']} "
                          f"max_iterations={nstats['max_iterations']}")
                warned = " | ".join(x for x in (warned, _acm_notices(stderr, "--tables-lib" in args)) if x)
            if nstats and NEWTON_CHECK != "off":
                _nf = _newton_failure(nstats, oversample)
                if _nf and NEWTON_CHECK == "fail":
                    _r = Result(idx, error=_nf)
                    _r.newton_unconverged = nstats["unconverged"]
                    return _r
                if _nf:
                    warned = (_nf + " | " + warned)[:900]
            dsp = proc_t = -1.0
            if backend == "acm" and nstats:   # acm_run's metrics: render seconds and the DSP load as 100 / realtime factor
                proc_t = nstats.get("wall_seconds", -1.0)
                dsp = 100.0 / nstats["realtime_factor"] if nstats.get("realtime_factor", 0) > 0 else -1.0
            for line in stdout.splitlines():
                if "DSP load:" in line:
                    dsp = float(line.split()[2].rstrip("%"))
                if "Processing time" in line:
                    proc_t = float(line.split()[2])
        finally:
            with _procs_lock:
                _active_procs.discard(proc)
        confirm = None
        if backend == "acm":
            confirm = lambda sig, idxs: _acm_confirm_spikes(args, input_wav, sig, idxs)
        res = _finalize_wav(idx, path, out_wav, expected_frames, max_crest, dsp, proc_t,
                            warmup_s=warmup_s, rail_rms=rail_rms, capture=capture, confirm_spikes=confirm)
        res.warnings = warned
        if nstats:
            res.newton_unconverged = nstats["unconverged"]
        return res

    except Exception as e:
        return Result(idx, error=str(e)[:500])


# ---------------------------------------------------------------------------
# combine → single outputs.npy
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_PEAK = 0.9  # normalize the loudest combination to this peak (~-1 dBFS headroom)


def combine_peak_disk_bytes(npy_paths, out_dir: Path, row_bytes: int) -> int:
    """Worst-case extra disk combine() needs on out_dir's device, walking rows in the order
    they're consumed: each row adds row_bytes to outputs.npy, then its source is unlinked.
    A source only gives space back if it's a real file (not a symlink) on out_dir's device."""
    out_dev = os.stat(out_dir).st_dev
    cur = peak = 0
    for p in npy_paths:
        cur += row_bytes
        peak = max(peak, cur)
        st = os.lstat(p)
        if not stat.S_ISLNK(st.st_mode) and st.st_dev == out_dev:
            cur -= st.st_size
    return peak


def latest_rows(rows):
    """One params.csv row per combination idx, the LAST one written winning.

    params.csv is APPEND-ONLY: a retry of a failed combination (the documented recovery --
    "re-run the failed ones", resume-skip renders only what is missing) appends its new row and
    leaves the old failed one in place. Every reader that COUNTS rows or asks "did anything fail"
    must therefore collapse to the latest row per idx first, or a combination that has since
    succeeded still reads as a failure and the recovery path can never pass its own gate
    (2026-09-25: Bluesbreaker combo 12 -- failed at oversample 8, re-rendered fine at 32, and
    both check_missing_combinations and --combine still refused the dataset). "Latest wins" is
    already the rule for rung memory (see main()). A row with no usable idx (a malformed or
    headerless file) is kept as its own entry so it still surfaces as a failure.
    """
    by_idx: dict = {}
    for n, r in enumerate(rows):
        i = r.get("idx")
        key = i.strip() if isinstance(i, str) and i.strip() else ("malformed", n)
        by_idx[key] = r          # re-assignment keeps first-seen position, latest content
    return list(by_idx.values())


def _npy_length(path) -> int:
    """Length of a 1-D .npy file, read from its header. The file is closed before returning."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _, _ = np.lib.format._read_array_header(f, version)
    return int(shape[0]) if shape else 0


def combine(out_dir: Path, output_peak: float = DEFAULT_OUTPUT_PEAK, normalize: bool = True):
    csv_path = out_dir / "params.csv"
    if not csv_path.exists():
        print("params.csv not found", file=sys.stderr)
        sys.exit(1)

    npy_paths = sig_files(out_dir)
    if not npy_paths:
        print("No .npy files found under sig/", file=sys.stderr)
        sys.exit(1)

    sample = np.load(str(npy_paths[0]))
    n_combos, n_samples = len(npy_paths), len(sample)

    # Cross-check .npy count against params.csv OK rows, and read the peak column: a full amp's
    # output node swings to its rail (tens of volts), so the raw render is NOT a sane audio level.
    # Normalize the WHOLE dataset by ONE constant (loudest combo -> output_peak) BEFORE writing
    # outputs.npy, so the model trains toward sane levels instead of raw voltage. One constant, not
    # per-combo: per-combo normalization would flatten the inter-knob loudness (Master/Gain getting
    # louder) that the model must learn. Uses the post-warmup peak from params.csv; glitchy combos
    # have already hard-failed (see _finalize_wav), so they don't inflate the global peak.
    total_rows = 0
    ok_rows = 0
    failed = []
    global_peak = 0.0
    with open(csv_path) as f:
        for r in latest_rows(list(csv.DictReader(f))):
            total_rows += 1
            if r.get("ok") == "1":
                ok_rows += 1
                try:
                    global_peak = max(global_peak, abs(float(r.get("peak", 0.0))))
                except (TypeError, ValueError):
                    pass
            else:
                failed.append((r.get("idx"), r.get("error")))
    # HARD FAIL, not a warning: any combination that didn't succeed (whether it's
    # missing from params.csv entirely, marked ok!=1, or its .npy just isn't there)
    # means the dataset is silently incomplete. This used to warn and write
    # outputs.npy anyway -- a hole in the grid that only surfaces much later, if at
    # all, as an unexplained gap in per-combo ESR results.
    _cfg_path = out_dir / "config.json"
    if _cfg_path.is_file():
        try:
            _want = json.loads(_cfg_path.read_text()).get("combination_count")
        except ValueError:
            _want = None
        if _want and int(_want) != n_combos:
            sys.exit(f"FATAL: config.json says {int(_want)} combinations, but {n_combos} were rendered under sig/ ({total_rows} rows in "
                     f"params.csv). The dataset is short: a worker that was quarantined or never ran leaves its chunks unrendered, "
                     f"and nothing else counts them. Render the missing combinations, then combine.")
    if failed or total_rows != n_combos or ok_rows != n_combos:
        for idx, err in failed:
            print(f"FAILED combination idx={idx}: {err}", file=sys.stderr)
        sys.exit(f"FATAL: dataset generation incomplete -- {total_rows} rows in "
                 f"params.csv ({ok_rows} ok, {len(failed)} failed), {n_combos} .npy files "
                 f"under sig/. Every combination must succeed; re-run the failed ones "
                 f"(or the whole grid) before combining.")

    scale = 1.0
    if normalize:
        if global_peak > 0.0:
            scale = output_peak / global_peak
        else:
            print("WARNING: could not read a positive peak from params.csv — writing RAW output "
                  "(not normalized)", file=sys.stderr)

    # Check lengths BEFORE writing anything: a mismatch here means that combination's render
    # is corrupt (truncated/extended audio), which is exactly the kind of per-combination
    # failure that must hard-stop the pipeline rather than get silently written into
    # outputs.npy (or crash mid-write with a confusing shape-mismatch traceback).
    #
    # Time-gated (not every-N-files) heartbeat: a big grid (the British-stack amp's hot-rod variant's 1944 combos)
    # spends real, silent seconds here, indistinguishable from a hang; a small one shouldn't
    # print anything at all.
    # mmap_mode='r', not a plain np.load: the OUTPUT array below is already disk-backed
    # (open_memmap), but this loop used to fully load and RETAIN every combo in RAM at
    # once via a plain np.load -- n_combos x n_samples x 4 bytes, which for a modest grid
    # (1323 combos, ~40 MB each here) is ~53 GB against 24 GB of physical memory. That's
    # an OOM kill with no traceback: the process just vanishes mid-"loading N/M" heartbeat,
    # indistinguishable from a hung rsync until you check dmesg/vm_stat (found exactly this
    # way, 2026-09-25, combining the AC30 Top Boost's full 1323-combo grid). mmap_mode='r'
    # makes each array a lazy, page-cache-backed view instead of a resident allocation, so
    # this loop's own memory footprint stays flat regardless of grid size; the OS pages
    # each file in on the `arr[i] = sig * scale` read below and can evict under pressure
    # rather than the kernel picking a process to kill.
    print(f"loading {n_combos} .npy file(s) ...", flush=True)
    _t_load, _last_print = time.monotonic(), 0.0
    # Lengths come from each file's header, and the file is closed straight away. Keeping every mmap open at once
    # held one file descriptor per corner, which hit the process limit (256 on macOS) on grids of 257+ combos.
    lengths = []
    for i, p in enumerate(npy_paths, 1):
        lengths.append(_npy_length(p))
        now = time.monotonic()
        if now - _last_print >= 2.0:
            print(f"  {i}/{n_combos} checked ({now - _t_load:.0f}s)", flush=True)
            _last_print = now
    bad_lengths = [(str(p), n) for p, n in zip(npy_paths, lengths) if n != n_samples]
    if bad_lengths:
        for path, count in bad_lengths[:10]:
            print(f"BAD LENGTH: {path}: {count} samples (expected {n_samples})", file=sys.stderr)
        sys.exit(f"FATAL: {len(bad_lengths)} .npy file(s) have the wrong length -- "
                 f"corrupt render(s). Re-run those combinations before combining.")

    # Duplicate-row guard (2026-12-25). Two combinations with different knob settings must never produce bit-identical audio:
    # the Dumble OD124 and Klon calibration datasets did (46 and 12 rows), and the bad rows trained into every model on them.
    # A read-only pass over the renders BEFORE anything is written or deleted: a failure leaves every render in place.
    _by_hash = {}
    for p in npy_paths:
        _h = hashlib.sha1(np.ascontiguousarray(np.load(str(p), mmap_mode='r')).tobytes()).hexdigest()
        _by_hash.setdefault(_h, []).append(int(p.stem))
    _dups = [sorted(v) for v in _by_hash.values() if len(v) > 1]
    if _dups:
        _shown = "; ".join(str(v) for v in _dups[:10])
        sys.exit(f"FATAL: {sum(len(v) for v in _dups)} row(s) in {len(_dups)} group(s) have bit-identical audio "
                 f"(combination indices {_shown}). Distinct knob settings cannot give identical output, so the renders are "
                 f"wrong. Nothing has been written or deleted; re-render those combinations before combining.")

    # Refuse up front if the output can't fit. Without this a full disk kills the process
    # with SIGBUS mid-copy and NO traceback (memmap writes fault on writeback), after
    # p.unlink() below has already deleted the sources of every row copied so far -- those
    # rows are left as silent zeros in outputs.npy (AC30 Top Boost, 2026-09-25: 735 of 1323
    # rows lost that way).
    _peak = combine_peak_disk_bytes(npy_paths, out_dir, n_samples * 4)
    _free = shutil.disk_usage(out_dir).free
    if _free < _peak + (1 << 30):
        sys.exit(f"FATAL: not enough free disk to combine -- the output needs up to "
                 f"{_peak / 2**30:.1f} GiB more than the sources free as they are consumed, "
                 f"plus a 1 GiB margin; {out_dir} has {_free / 2**30:.1f} GiB free. Free space "
                 f"or point the dataset at a bigger volume; nothing has been written or deleted.")

    out_path = out_dir / "outputs.npy"
    arr = np.lib.format.open_memmap(str(out_path), mode="w+",
                                    dtype=np.float32,
                                    shape=(n_combos, n_samples))
    for i, p in enumerate(npy_paths):
        sig = np.load(str(p), mmap_mode='r')   # one file open at a time; released before the next
        arr[i] = sig * scale if scale != 1.0 else sig
        del sig
        p.unlink()
    arr.flush()

    for d in sorted((out_dir / "sig").iterdir()):
        try: d.rmdir()
        except OSError: pass
    try: os.rmdir(out_dir / "sig")
    except OSError: pass

    # Record the applied scale so the dataset's level is reproducible / known downstream.
    if normalize and scale != 1.0:
        cfg_path = out_dir / "config.json"
        try:
            cfg = json.loads(cfg_path.read_text())
            cfg["output_scale"] = scale
            cfg["output_peak_target"] = output_peak
            cfg["raw_global_peak"] = global_peak
            cfg_path.write_text(json.dumps(cfg, indent=2))
        except Exception as e:
            print(f"WARNING: could not record output_scale in config.json: {e}", file=sys.stderr)

    print(f"Wrote {n_combos} × {n_samples} = {n_combos * n_samples // 1_000_000:.0f}M samples → {out_path}")
    print(f"Shape: ({n_combos}, {n_samples}) — OK")
    if normalize and scale != 1.0:
        print(f"Output normalized: raw global peak {global_peak:.2f} → {output_peak} "
              f"(scale ×{scale:.6f}); recorded as output_scale in config.json")
    else:
        print("Output NOT normalized (raw render levels)")


# ---------------------------------------------------------------------------
# post-generation dataset quality checks
# ---------------------------------------------------------------------------



def _file_sha256(path) -> "str | None":
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def render_fingerprint(args, schx, knobs, combos, param_map, steps_map, renderer: dict, input_prov: dict) -> dict:
    """Everything that decides what combination number N sounds like. Resume skips a combination by its number alone, so a run may
    only continue a directory whose fingerprint is its own. Paths and worker counts are left out: they do not change the audio."""
    fp = {"backend": args.backend, "renderer": {k: renderer.get(k) for k in ("name", "version", "profile")},
          "schx_sha256": _file_sha256(schx) if schx else None, "input_audio_sha1": input_prov.get("audio_sha1"),
          "knobs": knobs, "combos_sha256": hashlib.sha256(json.dumps(combos, sort_keys=True).encode()).hexdigest(),
          "param_map": param_map, "steps": steps_map, "fixed_params": args.fixed_params, "speaker": args.speaker,
          "oversample": args.oversample, "iterations": args.iterations, "capture_chain": _capture_cfg(args)}
    if args.backend == "acm":
        lib = ACM_EMITTED_LIB or os.environ.get("ACM_EMITTED_LIB")
        fp["acm"] = {"circuit_sha256": _file_sha256(_acm_circuit_for(schx)), "tables": ACM_TABLES,
                     "lead_in": getattr(args, "acm_lead_in", None), "emitted_tables": bool(lib)}
    elif args.backend in ("livespice", "cpp"):
        fp["solver"] = {"trust_region": getattr(args, "trust_region", 0.0), "circuit": getattr(args, "circuit", None)}
    elif args.backend == "ngspice":
        fp["solver"] = {k: getattr(args, k, None) for k in ("conv", "method", "input_upsample", "koren", "ot_damp", "ot_snub", "nfb_comp")}
    else:
        deck = Path(args.pedal_dir) / f"{args.module}.py" if getattr(args, "pedal_dir", None) else None
        fp["solver"] = {"module_sha256": _file_sha256(deck), "maxstep": args.maxstep, "probe_node": args.probe_node}
    return json.loads(json.dumps(fp))   # as it reads back from config.json


def resume_conflicts(old: dict, fp: dict, config: dict) -> list:
    """Names of the settings in which an existing dataset's config.json (`old`) differs from this run (`fp`, and `config`, the
    config.json it would write). A config.json written before fingerprints is compared on the fields it does record."""
    if "render_fingerprint" in old:
        was = old["render_fingerprint"]
        return sorted(k for k in set(was) | set(fp) if was.get(k) != fp.get(k))
    new = json.loads(json.dumps(config))
    out = [k for k in ("backend", "knobs", "steps", "bounds", "param_map", "fixed_params", "speaker", "oversample", "iterations",
                       "combination_count", "capture_chain") if k in old and old[k] != new.get(k)]
    a, b = (old.get("renderer") or {}).get("version"), (new.get("renderer") or {}).get("version")
    if a and b and a != b:
        out.append("renderer")
    a, b = (old.get("input") or {}).get("audio_sha1"), (new.get("input") or {}).get("audio_sha1")
    if a and b and a != b:
        out.append("input")
    return out


def input_provenance(wav: Path) -> dict:
    """WHICH sweep made this dataset -- identity, not just a path.

    config.json used to record only `input_wav`, a filesystem path. Paths are not identity: they
    point into scratch directories that get cleaned, and they say nothing about content. The cost
    showed up the day the truncation numbers were questioned -- a dataset's sweep.wav could not be
    matched to any known source, so an input a SHIPPED MODEL was trained on had unknown provenance
    and the measurement could not be reproduced.

    It matters more than it looks. Truncation ESR and model ESR are both INPUT-DEPENDENT (a long
    quiet tail shrinks the denominator and inflates the ratio), so a number without its input named
    is not a number. And our sweeps are derived from someone else's recording -- they live in a
    separate private repo precisely because they cannot be redistributed -- so knowing exactly which
    one a dataset used is also a licensing question, not just a reproducibility one.

    The hash is of the AUDIO SAMPLES, not the file bytes: the harness re-encodes to float32, so the
    same audio has a different file hash in every dataset. That is exactly the false negative that
    made a bit-identical copy of sweep60_composite look like an unknown file.
    """
    import hashlib
    x, sr = sf.read(str(wav), dtype="float32")
    mono = x if x.ndim == 1 else x.mean(axis=1)
    d = np.asarray(mono, dtype=np.float32)
    prov = {
        "name": wav.name,
        "path": str(wav),
        "audio_sha1": hashlib.sha1(d.tobytes()).hexdigest(),
        "samplerate": int(sr),
        "frames": int(len(d)),
        "duration_s": round(len(d) / sr, 3),
        "peak": round(float(np.abs(d).max()), 6),
        "rms": round(float(np.sqrt((d.astype(np.float64) ** 2).mean())), 6),
    }
    # BUILD RECIPE: if this excitation was constructed (not the raw licensed source itself --
    # e.g. build_excitation.py's composite/trimmed outputs), it writes a sidecar
    # <stem>.recipe.json next to the WAV recording exactly how (source file + hash, tool git rev,
    # every CLI arg). Embed it here so it rides along automatically into every dataset's
    # config.json -> parametric-nam-models' dataset_config.json, with no per-device wiring.
    # Absent for a raw/underived source (e.g. sweep-v3.wav used directly) -- correctly, since
    # there is no recipe for something that wasn't built.
    #
    # ALWAYS records build_recipe_status, never silently omits. The missing-sidecar case is
    # already hard-gated for the common path (see the transient-coverage gate in main(): no
    # --transient-peak and no sidecar exits 1), but that gate does NOT cover
    # --skip-transient-check, an explicit --transient-peak, --random, or the ngspice/ltspice
    # backends. On those paths a lost sidecar used to leave dataset_config.json with no
    # build_recipe key at all and nothing anywhere saying why -- indistinguishable, after the
    # fact, from a legitimately raw source. A status string costs nothing and makes the two
    # cases tellable apart in the published model dir, months later, with the wav long gone.
    #
    # AND verifies the sidecar actually describes THIS wav. A stale sidecar (excitation
    # rebuilt, old recipe left behind) is strictly worse than a missing one: absence is
    # visible, wrong provenance is invisible and actively misleading -- it would send someone
    # rebuilding from the wrong --sweep-peak, and _transient_peak_from_recipe() reads that
    # same sidecar to decide whether the coverage gate passes. build_excitation.py already
    # records output.audio_sha1 over the same float32 samples hashed above, so this is a free
    # equality check, not new machinery.
    recipe_path = wav.with_suffix(".recipe.json")
    if not recipe_path.exists():
        prov["build_recipe_status"] = (
            f"absent -- no {recipe_path.name} next to the input wav. Correct for a raw/underived "
            f"source; a BUG if this excitation was built by build_excitation.py and its sidecar "
            f"was left behind when the wav moved.")
    else:
        try:
            recipe = json.loads(recipe_path.read_text())
        except Exception as e:
            prov["build_recipe_status"] = f"parse_error -- {recipe_path.name}: {e}"
            prov["build_recipe_error"] = f"{recipe_path.name} exists but failed to parse: {e}"
        else:
            claimed = (recipe.get("output") or {}).get("audio_sha1")
            if claimed and claimed != prov["audio_sha1"]:
                prov["build_recipe_status"] = (
                    f"STALE -- {recipe_path.name} describes audio_sha1 {claimed[:12]}, this wav is "
                    f"{prov['audio_sha1'][:12]}. Recipe NOT embedded; it documents a different "
                    f"build. Rebuild the excitation or delete the stale sidecar.")
                prov["build_recipe_error"] = prov["build_recipe_status"]
                print(f"WARNING: {prov['build_recipe_status']}", file=sys.stderr)
            else:
                prov["build_recipe"] = recipe
                prov["build_recipe_status"] = (
                    "verified -- sidecar output.audio_sha1 matches this wav" if claimed
                    else "embedded -- sidecar has no output.audio_sha1 to verify against")
    if not prov.get("build_recipe"):
        print(f"NOTE: no build recipe embedded for {wav.name} -- {prov['build_recipe_status']}",
              file=sys.stderr)
    return prov



# Probe clips must not start mid-signal. See write_probe_clip.
PROBE_LEAD_S = 1.00          # silence, so the solver can find its operating point.
                             # 1.0 s deliberately: it is the SAME warmup convention gen_dataset_from_schx
                             # already uses (warmup_s=1.0) and that the sweeps themselves open with.
                             # 0.25 s was empirically enough for the reverse-linear-drive pedal, but having two different
                             # "how long until the circuit has settled" constants is how you end up
                             # with one of them quietly wrong.
PROBE_RAMP_S = 0.05          # then ease into the signal instead of stepping into it


def write_probe_clip(sig, sr: int, path, lead_s: float = None) -> int:
    """Write a probe window WITH A QUIET LEAD-IN. Returns the number of lead samples to skip.

    A window cut out of the middle of a sweep starts at whatever amplitude the signal happened to be
    at -- often full scale, mid-chirp. That asks the simulator to jump straight to a large-signal
    solution from an uninitialised state at t=0, and ngspice simply DIVERGES: "diverged at t~0",
    every rung, no output.

    It cost a long detour to find. The reverse-linear-drive pedal failed at Dist=0.2 on an 8 s slice and I blamed, in
    order, the new sweep's chirps, the oversample `auto` had picked, and the retry ladder escalating
    the wrong way. All three were wrong: it failed IDENTICALLY on the old sweep, at every oversample,
    and at every input_upsample. The full 94 s file rendered fine -- because IT BEGINS WITH SILENCE.
    Give the same 8 s slice 250 ms of silence and a 50 ms ramp and it converges.

    The measurement must then SKIP the lead-in, or the probe scores its own warm-up transient.

    `lead_s`: override PROBE_LEAD_S for a circuit whose own settling time genuinely exceeds the
    1.0 s default -- found directly on the MOSFET-clipping pedal (a ~5 s RC network, C10/RVOL2, same one
    build_excitation.py/preflight.py/prepare_excitation.py's --lead-silence-s already exists for).
    Without this, a probe window starting from an under-settled state doesn't just read a biased
    number -- it can render into a DIFFERENT, WRONG quasi-stable DC point depending on tiny
    solver-path differences (confirmed: two renders of the identical knob setting, differing only
    in ngspice's maxstep, got stuck at two different constant DC outputs for seconds, looking like
    a circuit instability until traced back to this). None of the 1.0 s default's existing callers
    are affected -- this parameter is opt-in, per-call.
    """
    import numpy as _np
    lead = int((PROBE_LEAD_S if lead_s is None else lead_s) * sr)
    ramp = int(PROBE_RAMP_S * sr)
    seg = _np.asarray(sig, dtype=_np.float64).copy()
    if ramp and len(seg) > ramp:
        w = 0.5 * (1 - _np.cos(_np.linspace(0, _np.pi, ramp)))
        seg[:ramp] *= w
    out = _np.concatenate([_np.zeros(lead), seg])
    sf.write(str(path), out.astype(_np.float32), sr)
    return lead

def _livespice_batch(schx: str, jobs: list, workers: int = None, speaker: str = None) -> dict:
    """Render many livespice jobs via the oracle's `--jobs` batch mode.

    One livespice_cli process pays ~0.5 s of fixed cost (spawn, assembly load, schx parse,
    input decode, cold-JIT symbolic solve) PER INVOCATION -- which rivals the render itself
    for the probe tools that fire dozens of short-clip renders at one circuit. Batch mode
    pays it once per WORKER instead of once per job: jobs are dealt round-robin into
    `workers` chunks, each chunk runs serially inside one process, chunks run in parallel.
    Same parallelism as one-process-per-job, a fraction of the fixed cost.

    `jobs` entries need input/output/params/oversample/iterations. Returns
    {output_path: None on success | error string}. If the oracle predates `--jobs`
    (sibling checkout not rebuilt), falls back to one process per job, still parallel.
    """
    import tempfile as _tempfile
    if not jobs:
        return {}
    workers = max(1, min(workers or physical_cpu_count() or 4, len(jobs)))
    chunks = [jobs[i::workers] for i in range(workers)]

    def run_chunk(chunk):
        fd, jl = _tempfile.mkstemp(suffix=".jsonl", text=True)
        try:
            with os.fdopen(fd, "w") as f:
                for j in chunk:
                    f.write(json.dumps(j) + "\n")
            a = [str(LIVESPICE_CLI), "--circuit", schx, "--jobs", jl, *_ls_solver_args()]
            if speaker:
                a += ["--speaker", speaker]
            r = subprocess.run(a, capture_output=True, text=True)
            out = {}
            for ln in r.stdout.splitlines():
                m = re.match(r"JOB (\d+) (OK|FAIL) ?(.*)", ln)
                if m:
                    j = chunk[int(m.group(1)) - 1]
                    out[j["output"]] = None if m.group(2) == "OK" else (m.group(3) or "failed")
            if not out and r.returncode != 0:
                return None    # oracle without --jobs support -> caller falls back
            for j in chunk:    # jobs the process never reached (died mid-batch)
                out.setdefault(j["output"],
                               f"batch process died: rc={r.returncode} {r.stderr[-200:]}")
            return out
        finally:
            os.unlink(jl)

    # Heartbeat, not silence: each chunk is ONE opaque, possibly long-running oracle
    # subprocess call (batching many jobs internally) -- ex.map blocks until every chunk
    # finishes with nothing printed in between, easy to mistake for a hang on a real
    # probe/render batch (confirmed directly, more than once, checking `ps`/a profiler
    # to tell the difference). Chunk-level is the finest granularity available here: the
    # oracle's own --jobs stdout isn't streamed, only captured after the process exits,
    # so per-JOB progress isn't visible from this side at all.
    print(f"  rendering {len(jobs)} job(s) across {len(chunks)} worker(s) ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_chunk, c): c for c in chunks}
        chunk_results = []
        for i, fut in enumerate(as_completed(futures), 1):
            chunk_results.append(fut.result())
            print(f"    {i}/{len(chunks)} render batches done", flush=True)

    if any(cr is None for cr in chunk_results):
        # Old oracle. One process per job, the pre-batch behavior.
        def single(j):
            a = [str(LIVESPICE_CLI), "--circuit", schx, "--input", j["input"],
                 "--output", j["output"], "--params", j["params"],
                 "--oversample", str(j["oversample"]), "--iterations", str(j["iterations"]), *_ls_solver_args()]
            if speaker:
                a += ["--speaker", speaker]
            r = subprocess.run(a, capture_output=True, text=True)
            return j["output"], None if r.returncode == 0 else (r.stderr[-200:] or "failed")
        print(f"  oracle predates --jobs batch mode -- falling back to {len(jobs)} "
             f"individual process(es)", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            out = {}
            for i, fut in enumerate(as_completed({ex.submit(single, j): j for j in jobs}), 1):
                k, v = fut.result()
                out[k] = v
                print(f"    {i}/{len(jobs)} renders done", flush=True)
            return out

    res = {}
    for cr in chunk_results:
        res.update(cr)
    return res


def choose_oversample(schx: str, knobs: list, combos: list, input_wav: Path,
                      param_map: dict, fixed_params: str, speaker: str,
                      target: float, probe_s: float = 8.0, n_windows: int = 4,
                      iterations: int = 256, ref_os: int = 32,
                      backend: str = "livespice", ng: dict = None,
                      workers: int = None, rule: str = "typical",
                      sample_n: int = OVERSAMPLE_SAMPLE_N) -> int:
    """MEASURE the oversample this circuit needs. Do not guess it.

    oversample is a DISCRETISATION choice, and it has an error: BDF2's truncation, the gap between
    the simulated circuit and the real one. It is not a bug and it is never zero -- but if it is the
    same size as the ESR of the model you train on the data, YOU ARE FITTING THE ERROR, and a model
    cannot be more right than its target.

    MEASURE IT AGAINST A REFERENCE, NOT AGAINST THE NEXT RUNG UP.
    The tempting cheap estimate is ESR(os, 2*os) -- render twice, diff, done. It is WRONG, and it is
    wrong in the dangerous direction: it UNDERSTATES the error, so you pick too low an oversample and
    ship a contaminated target. The finer render is not the truth; it is merely less wrong. Writing
    e_h for the error at timestep h, what you measure is ||e_h - e_h/2||, not ||e_h||, and the two
    differ by a constant factor because the errors are correlated and largely cancel. Measured on the
    Large Muffin (sweep60_composite, worst corner, whole file, 256 iterations):

        os     ESR vs 2*os (difference)     ESR vs os=32 (reference)     understated by
         2            2.83e-03                     9.33e-03                  3.3x
         4            6.45e-04                     1.98e-03                  3.1x
         8            1.63e-04                     3.70e-04                  2.3x

    So we render a reference at `ref_os` and compare every candidate against THAT.

    Probed at BOTH ENDS of every knob and at both corners -- "all knobs at max" is NOT reliably the
    stiff setting (the reverse-linear-drive pedal's Dist pot is ReverseLinear, so all-max is MINIMUM drive).

    Probed on STRATIFIED WINDOWS spanning the input, with numerator and denominator POOLED across
    them: sum(err) / sum(sig) is exactly the whole-file ESR restricted to the sampled windows, and an
    unbiased estimate of it. Whole-file is the quantity that matters, because that is what the model
    is fitted against and scored on. Probing only the first few seconds understates it (our sweeps
    open quiet); probing only the worst window overstates it. Windows are rendered SEPARATELY and
    never spliced -- a concatenation would manufacture step discontinuities that are not in the
    signal, and the probe would then be measuring its own splice.

    WHAT IS COMPARED WITH THE TARGET (rule="typical", the default). Not the single worst setting: the
    knob extremes are the hardest settings the circuit has, but the dataset is mostly interior settings, and the
    model is fitted and scored on those. Measured on the Hot Cat 30 (3x against 6x, 100 of the 1800
    combinations): median 5.3e-4, 90th percentile 8.5e-4, worst 2.2e-3, while the all-knobs-at-max corner read
    5e-3 at 3x against the 32x reference. Choosing on that corner picked 6x, twice the render time, for an
    error about a tenth of what the model reaches. So three conditions must all hold:
      - the MEDIAN over `sample_n` settings drawn evenly from the combinations is within the target;
      - their 90th percentile is within OVERSAMPLE_UPPER_MULT x the target;
      - the worst knob-extreme setting is within OVERSAMPLE_CORNER_MULT x the target (a guard: a stiff
        corner that is far off is not hidden by a good median).
    rule="worst" restores the old comparison (the single worst setting within the target).
    With fewer than three distinct sampled settings (a tiny grid) the old comparison is used.

    Returns the chosen oversample. WARNS if the error does not fall ~4x per doubling as O(h^2)
    demands: that circuit is not smooth, and oversampling will not fix its dataset.
    """
    import tempfile

    if backend == "acm":
        # acm renders are cheap, and 4 x 2 s windows are too sparse for a calibrated excitation: its error lives in the loud, high-frequency
        # chirps and the hot sweep passages. Measured on the Deluxe (sag ac) with its sized excitation, truncation at 1x: 5.3e-4 from 4 windows
        # (pick: 1x), 1.5e-2 from 8, 1.7e-2 from 16 and 1.4e-2 from 32 x 1 s (pick: 2x); the full 40 s of the actual dataset showed 1.9e-2 at 1x
        # for a random combination. So at least 16 windows (32 s of probe) for this backend.
        probe_s, n_windows = max(probe_s, 32.0), max(n_windows, 16)

    if backend == "ngspice":
        # ngspice is an adaptive-timestep offline solver: a render costs ~10-100x a livespice one, so
        # probe against a nearer reference or `auto` costs more than the dataset.
        ref_os = min(ref_os, 8)

        # FEWER, LONGER WINDOWS -- because NGSPICE SEGFAULTS ON SHORT CLIPS.
        # Measured on the reverse-linear-drive pedal: a 2.00 s clip exits -11 (SIGSEGV) with no output; 3.00 s and up
        # run fine. The probe was cutting 4 windows of 1 s and adding a 1 s lead -- landing on exactly
        # 2 s and crashing every render.
        #
        # It cost hours, because the crash is INVISIBLE. _run_ngspice reports any empty output as
        # "diverged at t~0?", so a SIGSEGV reads as a convergence failure -- and I spent an afternoon
        # chasing convergence knobs (input_upsample up, then down, oversample, fading the clip edges)
        # against a bug that was not a convergence bug at all.
        probe_s = max(probe_s, 8.0)
        n_windows = 2                       # -> 4 s windows, 5 s clips with the lead. Well clear.

    picks = []
    for k in knobs:
        lo, hi = min(p[k] for p in combos), max(p[k] for p in combos)
        for v in (lo, hi):
            picks.append(next(p for p in combos if p[k] == v))
    picks.append(max(combos, key=lambda p: sum(p.values())))
    picks.append(min(combos, key=lambda p: sum(p.values())))
    seen, uniq = set(), []
    for p in picks:
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key); uniq.append(p)
    corner_keys = {tuple(sorted(p.items())) for p in uniq}
    sampled_keys = []
    if rule == "typical" and sample_n > 0 and combos:
        for i in range(sample_n):                       # evenly spaced through the list: deterministic, and the list is random or a grid walk
            p = combos[min(len(combos) - 1, int((i + 0.5) * len(combos) / sample_n))]
            key = tuple(sorted(p.items()))
            if key not in seen:
                seen.add(key); uniq.append(p); sampled_keys.append(key)
    typical_rule = len(sampled_keys) >= 3

    # This is a probe, not a render, so it has to be SHORT -- but which part you probe decides the
    # answer, and both obvious choices are wrong:
    #
    #   the FIRST probe_s seconds   -- our sweeps open quiet, and truncation is O(h^2 * y'') so it
    #                                  lives in the fast, loud passages. Probing the intro understates
    #                                  it badly.
    #   the WORST window            -- overstates it. The quantity that matters is the truncation
    #                                  contribution to the WHOLE-FILE ESR, because that is what the
    #                                  model is fitted against and what its ESR is scored on. A probe
    #                                  peaked on the hardest few seconds reports several times the
    #                                  whole-file figure and buys oversample the circuit does not need
    #                                  (4x the render time for nothing).
    #
    # So: STRATIFIED sample. Several short contiguous windows spanning the file, with the numerator
    # and denominator POOLED across them -- sum(err) / sum(sig), which is exactly the whole-file ESR
    # restricted to the sampled windows, and an unbiased estimate of it. Windows are rendered
    # SEPARATELY and never spliced: a concatenation would manufacture step discontinuities that are
    # not in the signal (an abrupt splice in an earlier sweep is what broke ngspice convergence --
    # see the sweep-files repo), and the probe would then measure its own splice.
    sig, sr = sf.read(str(input_wav))
    total = len(sig)
    win = min(total, int(probe_s * sr) // n_windows or total)
    if total <= win * n_windows:
        starts = [0]
        win = total
    else:
        # evenly spaced windows across the file; each contiguous, each rendered on its own
        # EVENLY-SPACED CENTRES, not endpoints. The old formula i*span/(n-1) puts the first window
        # at t=0 and the last at the very end -- which on our sweeps is 1 s of LEADING SILENCE and the
        # near-silent DECAY TAIL. With n_windows=2 the probe was sampling the two quietest points in
        # the file and reporting a gloriously small error (2.52e-07) that described nothing.
        span = total - win
        starts = [int((i + 0.5) * span / n_windows) for i in range(n_windows)]

    print(f"\n  Choosing oversample (target truncation ESR <= {target:.0e}, "
          f"{len(uniq)} knob settings ({len(sampled_keys)} sampled from the combinations, rule={'typical' if typical_rule else 'worst'}), {len(starts)} x {win / sr:.1f}s windows "
          f"spanning {total / sr:.0f}s):", file=sys.stderr)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        clips = []
        for wi, st in enumerate(starts):
            c = td / f"probe{wi}.wav"
            lead_n = write_probe_clip(sig[st:st + win], sr, c)
            clips.append(c)

        cache = {}

        # THE MEASUREMENT IS BACKEND-AGNOSTIC; ONLY THE RENDERER DIFFERS.
        #
        # oversample means something different on each backend, but in both cases it is a knob whose
        # error is measurable by exactly this procedure -- render at os, render finer, compare:
        #
        #   livespice  a FIXED timestep. oversample sets it directly, so oversample controls BDF2
        #              TRUNCATION: the gap between the simulated circuit and the real one.
        #
        #   ngspice    an ADAPTIVE timestep -- so truncation is handled by the solver's own LTE
        #              control, and this is where I originally (and wrongly) concluded that
        #              oversample did not matter here. It does, for a different reason: it sets the
        #              .tran OUTPUT rate ((1/48kHz)/oversample), and the result is FIR-decimated back
        #              to 48 kHz. So oversample controls ALIASING. A distorting amp emits harmonics
        #              far above 24 kHz, and at oversample=1 there is NO anti-aliasing at all -- every
        #              one of them folds straight into the audio band.
        #
        # Same shape of error, same way to measure it. Refusing `auto` for ngspice was an artificial
        # limit created by hardcoding LIVESPICE_CLI here, not by anything about ngspice.
        failures: dict = {}   # what a probe said -> how often; a failed probe leaves its setting unmeasured at that rate
        failures_lock = threading.Lock()

        def probe_failed(p, os_, why):
            msg = (why or "").strip().splitlines()
            msg = msg[-1][:200] if msg else "no output"
            with failures_lock:
                failures[msg] = failures.get(msg, 0) + 1
                if failures[msg] == 1:
                    print(f"    probe render FAILED at oversample={os_}, {', '.join(f'{k}={x:g}' for k, x in sorted(p.items()))}: "
                          f"{msg}", file=sys.stderr)

        def render(clip, p, os_):
            key = (str(clip), tuple(sorted(p.items())), os_)
            if key in cache:
                return cache[key]
            swept = fmt_params(p, param_map)
            allp = f"{fixed_params},{swept}" if fixed_params else swept
            w = td / f"o{os_}_{abs(hash(key))}.wav"
            v = None

            if backend == "ngspice":
                # THE PROBE MUST RENDER THE SAME WAY THE REAL RUN DOES. It did not: it wrote the clip
                # straight out as a filesource, ignoring input_upsample -- so it measured a circuit
                # fed a DIFFERENT input from the one the dataset would use, chose an oversample on
                # that basis, and the real render then diverged at the value it had picked.
                nlen = int(sf.info(str(clip)).frames)
                ngp = dict(ng or {})
                ngp.update({
                    "input_raw": str(clip),
                    "fsrc_dir": str(td / f"fs_{abs(hash(str(clip)))}"),
                    "oversample": os_,
                })
                fail = _run_ngspice(0, dict(p), td / f"ng_{abs(hash(key))}", w, nlen,
                                    600, param_map, fixed_params, ngp)
                if fail is None and w.exists():
                    d, _ = sf.read(str(w))
                    v = np.asarray(d, dtype=np.float64)
                else:
                    print(f"    probe render FAILED at oversample={os_}, "
                          f"{', '.join(f'{k}={x:g}' for k, x in sorted(p.items()))}: "
                          f"{getattr(fail, 'error', 'no output')}", file=sys.stderr)
            elif backend == "acm":
                mj = w.with_suffix(".json")
                r = subprocess.run(_acm_args(schx, clip, w, os_, iterations, allp, speaker, metrics=mj, progress=False),
                                   capture_output=True, text=True)
                why = r.stderr
                if r.returncode == 0 and w.exists():
                    try:
                        st = _acm_stats(mj)
                    except (OSError, ValueError):
                        st = {"divergences": 0, "dc_converged": 1}
                    if st["divergences"] or not st["dc_converged"]:
                        why = "the solver diverged" if st["divergences"] else "start-up DC point did not converge"
                    else:
                        d, _ = sf.read(str(w))
                        v = np.asarray(d, dtype=np.float64)
                if v is None:
                    probe_failed(p, os_, why)
            else:
                a = [str(LIVESPICE_CLI), "--input", str(clip), "--output", str(w),
                     "--circuit", schx, "--params", allp,
                     "--oversample", str(os_), "--iterations", str(iterations), *_ls_solver_args()]
                if speaker:
                    a += ["--speaker", speaker]
                r = subprocess.run(a, capture_output=True, text=True)
                if r.returncode == 0 and w.exists():
                    d, _ = sf.read(str(w))
                    v = np.asarray(d, dtype=np.float64)

            cache[key] = v
            return v

        # PRE-WARM THE CACHE IN PARALLEL. The measurement loop below reads renders
        # one at a time; rendered serially they use one core while the reference
        # renders alone cost ref_os/2 x a candidate each. All (clip, combo, os)
        # renders at a given rung are independent, so fill the cache first and let
        # the (unchanged) measurement math read it back. Keys are deduped before
        # submission, and each batch completes before the serial loop runs, so the
        # cache dict is never raced. livespice goes through the oracle's --jobs
        # batch mode (fixed cost per worker, not per render); ngspice through a
        # thread pool over render().
        def prewarm(os_list):
            todo, seen_keys = [], set()
            for p in uniq:
                for clip in clips:
                    for o in os_list:
                        key = (str(clip), tuple(sorted(p.items())), o)
                        if key not in cache and key not in seen_keys:
                            seen_keys.add(key)
                            todo.append((clip, p, o))
            if len(todo) <= 1:
                return
            if backend == "livespice":
                jobs, keymap = [], {}
                for clip, p, o in todo:
                    key = (str(clip), tuple(sorted(p.items())), o)
                    w = td / f"o{o}_{abs(hash(key))}.wav"   # same path render() would use
                    swept = fmt_params(p, param_map)
                    allp = f"{fixed_params},{swept}" if fixed_params else swept
                    jobs.append({"input": str(clip), "output": str(w), "params": allp,
                                 "oversample": o, "iterations": iterations})
                    keymap[str(w)] = key
                errs = _livespice_batch(schx, jobs, workers, speaker)
                for wpath, key in keymap.items():
                    v = None
                    if errs.get(wpath) is not None:
                        probe_failed(dict(key[1]), key[2], str(errs[wpath]))
                    if errs.get(wpath) is None and Path(wpath).exists():
                        d, _ = sf.read(wpath)
                        v = np.asarray(d, dtype=np.float64)
                    cache[key] = v
            else:
                with ThreadPoolExecutor(max_workers=workers or physical_cpu_count()) as ex:
                    list(ex.map(lambda j: render(*j), todo))

        prewarm([ref_os])          # the expensive ones, all up front

        prev_d, prev_os = None, None
        # acm: the factors acm_quality measures, cheapest first (1, 2, 3, 4, 6, 8, 16); the others double from 2
        floor_os = _acm_table_floor(schx, target) if backend == "acm" else 1
        if floor_os > 1:
            print(f"  acm: the circuit file's quality table allows no rate below {floor_os}x within ESR {target:g} (robust cells at tolerance 1e-4); starting the ladder there")
        cands = [o for o in ACM_AUTO_LADDER if floor_os <= o < ref_os] if backend == "acm" else [2 ** k for k in range(1, 12) if 2 ** k < ref_os]
        for os_ in cands:
            prewarm([os_])
            # Pool across windows (whole-file ESR estimate), take the WORST knob setting --
            # "all knobs at max" is not reliably the stiff one, so we probed both ends of each.
            worst, worst_at = 0.0, None
            unmeasured = 0
            per_setting = {}
            for p in uniq:
                num = den = 0.0
                for clip in clips:
                    a, b = render(clip, p, os_), render(clip, p, ref_os)
                    if a is None or b is None:
                        continue
                    m = min(len(a), len(b))
                    # SKIP THE LEAD-IN, not a blind 10%. The clips now carry 0.25 s of
                    # silence so ngspice can find its operating point (see write_probe_clip),
                    # and on a 2 s window that lead is 11% -- a flat 10% skip would have let
                    # the warm-up transient into the number the whole probe exists to measure.
                    sk = max(m // 10, lead_n + int(0.02 * sr))
                    num += float(np.sum((a[sk:m] - b[sk:m]) ** 2))
                    den += float(np.sum(b[sk:m] ** 2))
                if any(render(c, p, os_) is None or render(c, p, ref_os) is None for c in clips):
                    unmeasured += 1
                if den > 0:
                    per_setting[tuple(sorted(p.items()))] = num / den
                if den > 0 and num / den >= worst:
                    worst, worst_at = num / den, p

            if worst_at is None:
                # EVERY render failed. Do NOT return the lowest oversample with "truncation
                # 0.00e+00" -- that is a confident, precise-looking number produced by measuring
                # NOTHING, and it is exactly how a silently-wrong dataset gets made. It did: the
                # ngspice probes were diverging, nothing checked the return value, den stayed 0,
                # worst stayed 0.0, and choose_oversample reported a perfect score and picked the
                # minimum.
                raise RuntimeError(
                    f"--oversample auto: EVERY probe render failed at oversample={os_}. "
                    f"Nothing was measured, so there is no answer to give. See the failures above; "
                    f"fix the convergence (or pass an explicit --oversample) rather than trusting a "
                    f"number that was never computed.")

            if unmeasured:
                print(f"    WARNING: at {os_}x, {unmeasured} of {len(uniq)} knob settings have failed probes ({sum(failures.values())} "
                      f"failed render(s) so far): the figure below leaves them out, and the pick is NOT verified for them.", file=sys.stderr)
            # the fall per doubling, whatever the step between the two rates (the error goes as the step squared, so a 2 -> 3 step is worth 2.25x)
            ratio = ((prev_d / worst) ** (1.0 / math.log2(os_ / prev_os))) if (prev_d and worst > 0 and prev_os) else None
            note = f"   (falling {ratio:.1f}x per doubling)" if ratio else ""
            at = ("  at " + ", ".join(f"{k}={v:g}" for k, v in sorted(worst_at.items()))) \
                 if worst_at else ""
            samp = [per_setting[k] for k in sampled_keys if k in per_setting]
            corn = [per_setting[k] for k in corner_keys if k in per_setting]
            if typical_rule and len(samp) >= 3 and corn:
                med, hi, cw = float(np.median(samp)), float(np.percentile(samp, 90)), max(corn)
                meets = med <= target and hi <= OVERSAMPLE_UPPER_MULT * target and cw <= OVERSAMPLE_CORNER_MULT * target
                print(f"    oversample={os_:<3} truncation: median {med:.2e}, 90th pct {hi:.2e} (of {len(samp)} sampled settings); "
                      f"worst knob extreme {cw:.2e}{note}{at}", file=sys.stderr)
                verdict = (f"median {med:.2e} <= {target:.0e}, 90th pct {hi:.2e} <= {OVERSAMPLE_UPPER_MULT:g}x, "
                           f"worst extreme {cw:.2e} <= {OVERSAMPLE_CORNER_MULT:g}x target")
            else:
                meets = worst <= target
                print(f"    oversample={os_:<3} truncation {worst:.2e}{note}{at}", file=sys.stderr)
                verdict = f"truncation {worst:.2e} <= target {target:.0e}"

            if meets:
                print(f"    -> oversample={os_} ({verdict})", file=sys.stderr)
                return os_

            # O(h^2) demands ~4x per doubling. Much less and the circuit is not smooth: oversampling
            # will never get there, so say so rather than silently grinding up to the ceiling.
            if ratio is not None and ratio < 2.0:
                print(f"    *** {schx}: does NOT converge in the timestep -- the error falls only "
                      f"{ratio:.1f}x per doubling, not the ~4x O(h^2) demands.", file=sys.stderr)
                print(f"    *** Something in this circuit is not smooth; oversampling will not fix "
                      f"its dataset. Using {os_ * 2}, but investigate before trusting the model.",
                      file=sys.stderr)
                return os_ * 2

            prev_d, prev_os = worst, os_

    # Nothing below ref_os met the target. We cannot honestly measure ref_os against itself, so this
    # is the ceiling: say the target was not met rather than implying it was.
    print(f"    -> oversample={ref_os} (CEILING: nothing below the reference met "
          f"target {target:.0e}; the truncation at {ref_os} is UNMEASURED here)", file=sys.stderr)
    return ref_os


def audit_convergence(out_dir: Path, knobs: list, combos: list, backend: str,
                      input_wav: Path, schx: str, param_map: dict, fixed_params: str,
                      speaker: str, oversample: int, iterations: int,
                      n_probe: int = 8, workers: int = None,
                      probe_s: float = 8.0, n_windows: int = 4):
    """Is the DATASET converged? The only check that can see it.

    Every other check we run detects DIVERGENCE -- NaN, crest, truncation, timeout -- and those
    are the easy case: the solver blew up and said so. UNDER-CONVERGENCE is the dangerous one. The
    solver stops short of the answer and returns a perfectly plausible waveform: normal RMS, normal
    crest, no NaN. Every check passes. The data is simply WRONG.

    The mid-hump overdrive pedal at Drive=0.5 needs 45 Newton iterations. livespice_cli defaults to 8. On the
    real dataset input the resulting error is ESR 7.38e-03 -- -21 dB -- and it went straight into
    the training set of a shipped model with nothing to catch it.

    THE ONLY WAY TO SEE IT IS TO SOLVE IT HARDER AND COMPARE -- but you must solve the SAME
    EQUATIONS harder, i.e. hold the TIMESTEP FIXED and only raise the iteration count.

    This distinction is the whole design, and getting it wrong makes the audit useless:

      NEWTON UNDER-CONVERGENCE   the solver stopped short of the answer to the equations it was
                                 given. A BUG. Silently wrong. Detect by raising ITERATIONS at a
                                 FIXED timestep: if the answer moves, it had not converged.

      DISCRETIZATION ERROR       BDF2's inherent O(h^2) truncation. NOT a bug, and never zero.
                                 Halving h always changes the answer by ~4x less. Every circuit
                                 has it. Reported as INFO so you can judge whether --oversample is
                                 adequate, but it must NEVER be an error -- an audit that fires on
                                 every circuit is an audit nobody reads.

    (The first cut of this function doubled the oversample too, and duly reported Large Muffin --
    which is Newton-converged at 8 iterations, ESR 0.00e+00 -- as "UNDER-CONVERGED". It was
    measuring the method, not the mistake.)

    We probe the EXTREMES, because that is where stiffness lives -- and where the default knob
    position, which is what everything else checks, would never take us.

    Probed on STRATIFIED WINDOWS, rendered IN PARALLEL. The first version re-rendered the whole
    input up to 24 times, serially, on one core -- right after the dataset render had just used
    every core -- and on a small grid the audit cost rivalled the render itself. Newton
    under-convergence is a property of the solver at a knob setting, not of sweep length, so it is
    measured the same way choose_oversample measures truncation: short windows spanning the file
    (with the write_probe_clip lead-in so the solver does not step into mid-chirp amplitude from
    a cold start), numerator and denominator POOLED across windows. All (setting, variant, window)
    renders are independent and go through one thread pool.
    """
    if backend != "livespice" or not combos:
        return
    import tempfile

    # BOTH ends of every knob, plus both corners. "All knobs at max" is NOT reliably the stiff
    # setting: the reverse-linear-drive pedal's Dist pot is ReverseLinear, so all-max is MINIMUM drive -- and its
    # truncation error is 1.9e-02 at the DEFAULTS and 3.3e-04 at all-max, i.e. 57x worse in the
    # direction we would not have looked. Probe both ends and let the measurement decide.
    picks = []
    for k in knobs:
        lo, hi = min(p[k] for p in combos), max(p[k] for p in combos)
        for v in (lo, hi):
            picks.append(min((p for p in combos if p[k] == v),
                             key=lambda p: abs(sum(p.values()) - sum(combos[0].values()))))
    picks.append(max(combos, key=lambda p: sum(p.values())))   # all-max corner
    picks.append(min(combos, key=lambda p: sum(p.values())))   # all-min corner
    seen, uniq = set(), []
    for p in picks:
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key); uniq.append(p)
    uniq = uniq[:n_probe]

    # Stratified windows across the file, evenly-spaced CENTRES (same reasoning as
    # choose_oversample: endpoints land on the leading silence and the decay tail).
    sig, sr = sf.read(str(input_wav))
    total = len(sig)
    win = min(total, int(probe_s * sr) // n_windows or total)
    if total <= win * n_windows:
        starts = [0]
        win = total
    else:
        span = total - win
        starts = [int((i + 0.5) * span / n_windows) for i in range(n_windows)]

    # SAME timestep, 4x the iterations -> isolates NEWTON convergence.
    # Then same iterations, 2x the timestep -> the discretization error, for INFO only.
    variants = (("base",   oversample,     iterations),
                ("newton", oversample,     iterations * 4),
                ("finer",  oversample * 2, iterations))

    print("  Convergence audit (same timestep, 4x the iterations — did Newton actually converge?):")
    worst, worst_at = 0.0, None
    worst_disc, worst_disc_at = 0.0, None
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        clips, lead_n = [], 0
        for wi, st in enumerate(starts):
            c = td / f"probe{wi}.wav"
            lead_n = write_probe_clip(sig[st:st + win], sr, c)
            clips.append(c)

        # All (setting, variant, window) renders through the oracle's --jobs batch
        # mode: parallel across workers, fixed cost paid per worker, not per render.
        jobs, keymap = [], {}
        for pi, p in enumerate(uniq):
            swept = fmt_params(p, param_map)
            allp = f"{fixed_params},{swept}" if fixed_params else swept
            for tag, os_, it_ in variants:
                for wi in range(len(clips)):
                    w = td / f"a{pi}_{tag}_w{wi}.wav"
                    jobs.append({"input": str(clips[wi]), "output": str(w), "params": allp,
                                 "oversample": os_, "iterations": it_})
                    keymap[str(w)] = (pi, tag, wi)
        errs = _livespice_batch(schx, jobs, workers, speaker)
        outs = {}
        for wpath, k in keymap.items():
            if errs.get(wpath) is None and Path(wpath).exists():
                s, _ = sf.read(wpath)
                outs[k] = np.asarray(s, dtype=np.float64)
            else:
                outs[k] = errs.get(wpath) or "no output"

        for pi, p in enumerate(uniq):
            fails = [v for k, v in outs.items() if k[0] == pi and isinstance(v, str)]
            if fails:
                print(f"    (probe render failed: {fails[0]})")
                continue
            # Pool numerator/denominator across windows: sum(err)/sum(sig) is the
            # whole-file ESR restricted to the sampled windows.
            num_n = den_n = num_d = den_d = 0.0
            for wi in range(len(clips)):
                base = outs[(pi, "base", wi)]
                newton = outs[(pi, "newton", wi)]
                finer = outs[(pi, "finer", wi)]
                m = min(len(base), len(newton), len(finer))
                # SKIP THE LEAD-IN plus a margin, not a dataset-warmup skip: the clips
                # carry write_probe_clip's silence + ramp, and the measurement must not
                # score the solver's own warm-up. Clamped so a short window can never be
                # silently eaten -- the failure mode that once produced an ESR of 2.08.
                sk = max(m // 10, lead_n + int(0.02 * sr))
                if m - sk < 4800:
                    continue
                b = base[sk:m]
                num_n += float(np.sum((b - newton[sk:m]) ** 2))
                den_n += float(np.sum(newton[sk:m] ** 2))
                num_d += float(np.sum((b - finer[sk:m]) ** 2))
                den_d += float(np.sum(finer[sk:m] ** 2))
            if den_n <= 0:
                continue
            esr = num_n / den_n               # THE BUG CHECK: same equations, solved harder
            disc = (num_d / den_d) if den_d > 0 else 0.0   # info: the method's own truncation
            # `worst_at is None or ...`, not `> 0.0`. A PERFECTLY converged circuit gives
            # esr == 0.0 exactly, and a bare `> 0.0` reported "could not probe" on the very
            # circuits that had nothing wrong with them.
            if worst_at is None or esr > worst:
                worst, worst_at = esr, p
            if worst_disc_at is None or disc > worst_disc:
                worst_disc, worst_disc_at = disc, p

    if worst_at is None:
        print("    (could not probe)")
        return
    at = " ".join(f"{k}={worst_at[k]:g}" for k in knobs)
    if worst > 1e-5:
        print(f"    *** UNDER-CONVERGED: ESR {worst:.2e} at [{at}] ***")
        print(f"    Rendered at oversample={oversample}, iterations={iterations}. Solving the SAME")
        print(f"    equations 4x harder MOVES the answer, so Newton stopped short and this dataset")
        print(f"    is WRONG at that setting -- and nothing else would have told you: the RMS is")
        print(f"    normal, the crest is normal, there is no NaN.")
        print(f"    Raise the iteration count and regenerate. See internal engineering notes.")
    else:
        print(f"    OK — worst ESR {worst:.2e} at [{at}] (solving harder does not move it)")
    if worst_disc_at is not None:
        dat = " ".join(f"{k}={worst_disc_at[k]:g}" for k in knobs)
        print(f"    (info) BDF2 truncation at oversample={oversample}: {worst_disc:.2e} at [{dat}]. "
              f"This is the METHOD, not a bug — it shrinks ~4x each time you double --oversample. "
              f"Raise it if you want a tighter model of the circuit.")


# Standard bands for the tone-knob spectral check below -- generic guitar-amp-signal ranges
# (bass/low-mid/mid/high), not circuit-specific. Same bands used for a manual investigation
# (2026-08-11, TAD BF85) that confirmed Bass/Middle were real, just RMS-invisible once the
# signal is saturated -- see the "tone" branch's own comment for why RMS is the wrong metric.
_TONE_BANDS = ((80, 300), (300, 1000), (1000, 3000), (3000, 8000))
_TONE_BAND_LABELS = ["80-300Hz", "300-1000Hz", "1000-3000Hz", "3000-8000Hz"]


def _band_powers(y: np.ndarray, sr: int = 48000, bands=_TONE_BANDS) -> list:
    Y = np.abs(np.fft.rfft(y.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    return [float(np.sum(Y[(freqs >= lo) & (freqs < hi)] ** 2)) for lo, hi in bands]


def run_post_generation_checks(out_dir: Path, knobs: List[str],
                                combos: List[dict], values_per_knob: dict,
                                knob_kind: dict = None):
    knob_kind = knob_kind or {}
    csv_path = out_dir / "params.csv"
    if not csv_path.exists():
        return

    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row.get("ok") == "1" and row.get("rms"):
                try:
                    rows.append({**row, "_rms": float(row["rms"])})
                except ValueError:
                    pass

    if not rows:
        print("\nPost-generation checks: no OK rows with RMS data — skipping")
        return

    print("\nPost-generation checks:")
    any_warn = False

    # 1. Extreme-value audio check: each knob at its min and max must produce audio.
    print("  Extreme-value audio (RMS at min/max of each knob range):")
    for k in knobs:
        if k not in values_per_knob:
            continue
        vals = sorted(values_per_knob[k])
        if len(vals) < 2:
            continue
        for v, label in [(vals[0], "min"), (vals[-1], "max")]:
            group_rms = [r["_rms"] for r in rows if abs(float(r[k]) - v) < 1e-6]
            if not group_rms:
                continue
            median_rms = sorted(group_rms)[len(group_rms) // 2]
            if median_rms < 1e-3:
                print(f"    WARNING {k}={v} ({label}): median RMS={median_rms:.2e} — silent or near-silent")
                any_warn = True
            else:
                print(f"    {k}={v} ({label}): median RMS={median_rms:.4f}  OK")

    # 2. Knob sensitivity check: varying each knob should change the output in some measurable
    # way. Two different metrics depending on --knob-kind (config's own [knob-kind] table):
    #   "level" (default, unspecified) -- overall RMS spread. Right for Volume/Gain/Drive-type
    #     knobs, which are SUPPOSED to change loudness.
    #   "tone" -- per-frequency-band power spread instead. RMS is the WRONG metric for EQ-type
    #     knobs (Treble/Bass/Middle): once the excitation drives the circuit into sustained
    #     saturation (common -- see build_excitation.py), output RMS gets capped by the
    #     clipping ceiling regardless of the PRE-clip tonal balance, so a tone knob that
    #     clearly reshapes the spectrum can still barely move total RMS. Confirmed on TAD BF85
    #     (2026-08-11): Bass/Middle both flagged "no effect" by the RMS check (0.5-0.6% spread)
    #     while a direct per-band spectral comparison showed a real, physically-correct effect
    #     (Bass: +1.4dB in 80-300Hz; Middle: +2.5 to +4.1dB in 300Hz-8kHz) -- a false alarm from
    #     the metric, not a broken knob. Declare a knob "tone" (or the more specific hi/lo/mid --
    #     same vocabulary preflight.py's classify() and scaffold_config.py's auto-tagging
    #     use, see knob_classify.py) in the config to get the right check for it; anything
    #     left unspecified keeps the old RMS-only behavior.
    from knob_classify import TONE_LIKE_KINDS
    print("  Knob sensitivity:")
    tone_knobs = [k for k in knobs if knob_kind.get(k) in TONE_LIKE_KINDS or knob_kind.get(k) == "tone"]
    band_power_cache: dict = {}
    if tone_knobs:
        for r in rows:
            try:
                idx = int(r["idx"])
            except (KeyError, ValueError):
                continue
            p = sig_path(out_dir, idx)
            if not p.exists():
                continue
            try:
                band_power_cache[idx] = _band_powers(np.load(p))
            except Exception:
                pass

    for k in knobs:
        if k not in values_per_knob or len(values_per_knob[k]) < 2:
            continue
        if knob_kind.get(k) in TONE_LIKE_KINDS or knob_kind.get(k) == "tone":
            by_val_band: dict = {}
            for r in rows:
                try:
                    idx = int(r["idx"])
                except (KeyError, ValueError):
                    continue
                if idx not in band_power_cache:
                    continue
                v = round(float(r[k]), 4)
                by_val_band.setdefault(v, []).append(band_power_cache[idx])
            if len(by_val_band) < 2:
                print(f"    {k} (tone): SKIPPED — no per-combination audio found "
                      f"(sig/ already cleaned up?)")
                continue
            n_bands = len(next(iter(by_val_band.values()))[0])
            best_spread, best_band = 0.0, 0
            for bi in range(n_bands):
                mean_by_val = {v: sum(p[bi] for p in plist) / len(plist)
                               for v, plist in by_val_band.items()}
                overall_mean = sum(mean_by_val.values()) / len(mean_by_val)
                spread = ((max(mean_by_val.values()) - min(mean_by_val.values())) / overall_mean
                          if overall_mean > 1e-12 else 0.0)
                if spread > best_spread:
                    best_spread, best_band = spread, bi
            label = _TONE_BAND_LABELS[best_band] if best_band < len(_TONE_BAND_LABELS) else f"band{best_band}"
            if best_spread < 0.01:
                print(f"    WARNING {k} (tone): no band shows >1% power spread (best: {label} "
                      f"{best_spread*100:.2f}%) — knob may have no effect (check param_map name)")
                any_warn = True
            else:
                print(f"    {k} (tone): {label} power spread {best_spread*100:.1f}%  OK")
        else:
            by_val: dict = {}
            for r in rows:
                v = round(float(r[k]), 4)
                by_val.setdefault(v, []).append(r["_rms"])
            mean_by_val = {v: sum(rms_list) / len(rms_list) for v, rms_list in by_val.items()}
            overall_mean = sum(mean_by_val.values()) / len(mean_by_val)
            rms_range = max(mean_by_val.values()) - min(mean_by_val.values())
            rel_range = rms_range / overall_mean if overall_mean > 1e-9 else 0.0
            if rel_range < 0.01:
                print(f"    WARNING {k}: RMS varies only {rel_range*100:.2f}% — knob may have no effect "
                      f"(check param_map name)")
                any_warn = True
            else:
                print(f"    {k}: RMS spread {rel_range*100:.1f}%  OK")

    # 3. Per-combination level outliers. The per-knob-value medians above hide a single near-silent combination: the
    # Dumble OD124 dataset had one corner 30 dB below every other combination (all knobs at their minimum), which no
    # median shows, and the model could not reproduce it (level gate fail, per-combination ESR 20). Compare each
    # combination's own RMS (the `rms` column the render recorded) with the median combination.
    import scaffold_checks
    rms_db = {}
    for r in rows:
        try:
            rms_db[int(r["idx"])] = 20.0 * np.log10(max(r["_rms"], 1e-12))
        except (KeyError, ValueError):
            pass
    med_db, outliers = scaffold_checks.render_outliers(rms_db)
    if outliers:
        any_warn = True
        print(f"  Level outliers: {len(outliers)} combination(s) more than {scaffold_checks.OUTLIER_BELOW_MEDIAN_DB:.0f} dB "
              f"below the median combination ({med_db:.1f} dB RMS); output spans {max(rms_db.values()) - min(rms_db.values()):.0f} dB overall")
        by_idx = {int(r["idx"]): r for r in rows if r.get("idx", "").lstrip("-").isdigit()}
        for idx, db, below in outliers[:8]:
            knobs_txt = ", ".join(f"{k}={float(by_idx[idx][k]):g}" for k in knobs if idx in by_idx and k in by_idx[idx])
            print(f"    WARNING idx {idx}: {db:.1f} dB, {below:.0f} dB below the median ({knobs_txt}) -- the model has to "
                  f"reproduce a near-silent output here; consider a higher lower bound on the knob(s) responsible, or "
                  f"leave this combination out")
    elif med_db is not None:
        print(f"  Level outliers: none (output spans {max(rms_db.values()) - min(rms_db.values()):.0f} dB across {len(rms_db)} combinations)")

    if not any_warn:
        print("  All checks passed.")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def acquire_generation_lock(out_dir: Path):
    """Take an exclusive, non-blocking lock on out_dir for the lifetime of a generation run.

    WHY: two gen_dataset_from_schx generations pointed at one dir corrupt it SILENTLY. params.csv is
    opened in append mode with no lock, so a second run re-logs its resume set as duplicate
    rows; meanwhile the idx-named .npy files (last-writer-wins) look perfect. The dataset then
    passes every render/RMS/convergence check but its params.csv no longer lines up 1:1 with the
    combined outputs.npy -- ParamDataset pairs the i-th row with output row i, so knobs get
    matched to the WRONG audio (and rows past the .npy count run off the end). This is exactly
    the failure that produced 288 duplicate top-gain rows in the British-stack-sag run (two harnesses,
    28 concurrent renders).

    flock is advisory but auto-releases when the fd closes -- process exit, crash, or kill --
    so there is no stale lock to reap. The returned handle MUST stay referenced for the whole
    run (closing/GC'ing it drops the lock); main() holds it until it returns.

    THE LOCK FILE LIVES OUTSIDE out_dir, keyed on its resolved path. It used to live at
    out_dir/.generation.lock, which made mutual exclusion depend on nobody deleting the
    directory -- and `rm -rf out_dir` on a live run is the natural way to clear a shard for a
    restart. flock is held on an INODE, not a path: unlinking the file releases nothing, but
    the next process creates a FRESH inode at the same path and locks it successfully. Two
    generations then run into one directory with no error anywhere, which is the exact silent
    params.csv/.npy desync this function exists to prevent. Measured on the Mesa Orange
    gain/master shard run, 2026-09-12: an orphaned renderer (ppid=1, survived a kill aimed at
    its bash wrapper) kept its lock while `rm -rf shard1` unlinked it, and the replacement run
    started happily alongside it. Outside out_dir, deleting or moving the output cannot release
    a live lock -- the second process is refused, loudly, as designed.
    """
    resolved = str(out_dir.resolve())
    lock_dir = Path.home() / ".cache" / "parametric-nam" / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / (hashlib.sha256(resolved.encode()).hexdigest()[:16] + ".lock")
    fh = open(lock_path, "w")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        sys.exit(
            f"ERROR: another gen_dataset_from_schx is already generating into {out_dir}\n"
            f"       (exclusive lock held on {lock_path}). Two concurrent generations corrupt\n"
            f"       params.csv. Wait for the running one to finish, or use a different --output.\n"
            f"       The holder's pid/host are in that file. Deleting {out_dir} does NOT clear\n"
            f"       this lock (that is deliberate) -- stop the running process instead."
        )
    fh.write(f"pid={os.getpid()}\nhost={socket.gethostname()}\noutput={resolved}\n")
    fh.flush()
    # Breadcrumb inside out_dir so anyone looking at the shard can find the real lock. Purely
    # informational -- deleting it costs nothing, which is the whole point of moving the lock.
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / ".generation.lock.info").write_text(
            f"lock={lock_path}\npid={os.getpid()}\nhost={socket.gethostname()}\n")
    except OSError:
        pass
    return fh


def main():
    global TRUST_REGION_V, NEWTON_CHECK, NEWTON_MAX_FRACTION, ACM_RUN, ACM_LEAD_IN_S, ACM_TABLES, ACM_EMITTED_LIB
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--list",    action="store_true", help="list cpp circuits")
    ap.add_argument("--combine", type=Path,           help="combine sharded .npy files")
    ap.add_argument("--output-peak", type=float, default=DEFAULT_OUTPUT_PEAK,
                    help=f"--combine: normalize the loudest combination to this peak (default "
                         f"{DEFAULT_OUTPUT_PEAK}). ONE constant for the whole dataset, so inter-knob "
                         f"loudness is preserved. Keeps a full amp's raw rail voltage out of the data.")
    ap.add_argument("--no-output-normalize", action="store_true",
                    help="--combine: write the raw render levels instead of normalizing (debug only).")
    ap.add_argument("--backend", choices=["cpp", "livespice", "ngspice", "ngspice-deck", "acm"], default="livespice")
    ap.add_argument("--acm-tables", choices=["on", "off"], default=None,
                    help="--backend acm: tabulated tube characteristics (default on: 1.12-1.20x faster on tube amps, output within ESR 4e-6 of "
                         "the exact equations; exact equations are used outside a table's range). off = the exact equations throughout")
    ap.add_argument("--acm-lead-in", type=float, default=None, metavar="S",
                    help="--backend acm: seconds of silence run through the circuit before the input so the render starts settled "
                         "(discarded from the output; default 6, 0 = start cold like livespice)")
    ap.add_argument("--acm-emitted-lib", type=Path, default=None, metavar="PATH",
                    help="--backend acm: a shared library (or a directory of them) of emitted solver tables for acm_run (default: $ACM_EMITTED_LIB). "
                         "A circuit whose solver structure has a table solves 1.3-1.4x faster with output within the solver tolerance; "
                         "other circuits, and a renderer without --tables-lib, run as before")
    ap.add_argument("--acm-run", type=Path, default=None,
                    help="acm_run-compatible renderer for --backend acm (default: $ACM_RUN, then acm_run on PATH)")
    ap.add_argument("--no-retry", action="store_true",
                    help="Do NOT escalate solver settings when a combination fails to converge. "
                         "By default a failed render is retried with a stiffer solve (more Newton "
                         "iterations, finer timestep, ngspice damping) and the rung that won is "
                         "recorded per row in params.csv. Use this only to see the raw failure.")
    ap.add_argument("--start-rung", type=int, default=0,
                    help="Skip straight to this rung for every combination instead of always "
                         "starting at rung 0. Per-combination rung MEMORY (winning rung read back "
                         "from a previous run's params.csv) already skips ahead automatically; "
                         "this is a GLOBAL floor for combinations with no memory yet -- e.g. a "
                         "high-drive excitation where rung 0/1 almost never converge, so paying for "
                         "them first on every combination is close to pure waste (checked directly "
                         "for the Tweed v5 excitation: 3.6%% converge at rung 0, 76%% need rung 2 -- "
                         "starting at rung 2 measured ~27%% faster overall than escalating from 0).")
    # ngspice backend (offline adaptive-timestep SPICE for stiff/high-gain amps)
    ap.add_argument("--koren", action="store_true",
                    help="ngspice: Koren triode model (softer, for stiff amps) vs exact DempwolfZolzer")
    ap.add_argument("--ot-damp", default="47k", help="ngspice: OT plate-to-plate damper R (heavier=more stable)")
    ap.add_argument("--ot-snub", default="10n", help="ngspice: OT snubber C")
    ap.add_argument("--nfb-comp", default=None, help="ngspice: NFB compensation cap NODE=value (e.g. nNFB=1n)")
    ap.add_argument("--conv", default="", help="ngspice: device convergence overrides key=val,... "
                    "(diode_cjo/diode_tt/bjt_*/jfet_*/tmax/klu; e.g. diode_cjo=100p,tmax=10.4166u). "
                    "tmax caps the max internal solver step; the default is one audio period "
                    "(20.8333u) regardless of oversample — set it SMALLER to force finer steps "
                    "through hard transients (slower). klu=1 opts into the KLU solver — measure "
                    "first; it broke the stiff amp head and was slower on the reverse-linear-drive "
                    "pedal (see schx_to_ngspice.py). "
                    "Auto-set per-circuit if omitted.")
    ap.add_argument("--method", default="", choices=["", "trap", "gear"],
                    help="ngspice: integration method (default trap). Auto-set per-circuit if omitted.")
    ap.add_argument("--input-upsample", type=int, default=0,
                    help="ngspice: upsample the input audio N-fold (bandlimited resample) before "
                         "writing the filesource file. Fixes solver non-convergence on near-Nyquist "
                         "sweep content by giving ngspice's linear interpolation a smoother waveform "
                         "-- unlike --oversample, which only affects the solver step hint and output "
                         "decimation, not the input's actual time resolution. Auto-set per-circuit "
                         "if omitted (0).")

    # livespice backend
    ap.add_argument("--schx",  type=Path, help="the circuit: a .schx (livespice, ngspice, acm). --backend acm also takes an .acmod, "
                               "or a .cir/.net/.sp/.asc with its imported .acmod beside it. Optional "
                               "for ngspice-deck -- not used for rendering there (the hand-written "
                               "deck is), only for the supply-rail bound and config.json metadata "
                               "if you happen to have one for the same device.")
    ap.add_argument("--knobs", help="comma-separated knob names to vary. livespice/ngspice: omit "
                               "to list all pots in the schx. ngspice-deck: omit to list "
                               "--module's KNOB_NAMES; the names given here must match "
                               "KNOB_NAMES exactly (case-sensitive) -- no second name mapping, "
                               "same reasoning as check_backend()'s derive-it-from-the-file design: a name "
                               "translated through two places is a name that can silently drift. "
                               "cpp: required -- the harness has its own schematic registry this "
                               "script cannot see, so there is nothing to default to.")

    # cpp backend
    ap.add_argument("--circuit", help="circuit name (cpp)")

    # ngspice-deck backend (hand-written gen_<device>_ngspice.py deck, not the generic
    # schx-to-ngspice translation -- see render_ngspice_deck.py/preflight.py --backend
    # ngspice-deck, the same convention reused here so a device's fix lives in one deck module
    # and every caller -- ad hoc render, preflight, and dataset generation -- sees it identically)
    ap.add_argument("--pedal-dir", help="ngspice-deck: directory containing --module, added to sys.path")
    ap.add_argument("--module", help="ngspice-deck: module exposing build_deck/KNOB_NAMES, "
                    "e.g. gen_boss_od3_ngspice")
    ap.add_argument("--probe-node", default="OUT",
                    help="ngspice-deck: node/tap to render and measure (default: %(default)s)")
    ap.add_argument("--maxstep", type=float, default=3e-6,
                    help="ngspice-deck: initial max internal solver step (default: %(default)s). "
                    "render_one/render_grid retry at maxstep, maxstep/3, maxstep/10 on their own "
                    "if a round doesn't converge -- this is the STARTING point of that ladder, "
                    "not a fixed value. --oversample does not apply to this backend (there is no "
                    "supersample+decimate step here, unlike the schx-translated ngspice path); "
                    "this is the equivalent knob.")

    ap.add_argument("--gear-make", default="", help="physical gear manufacturer, written into "
                     "the exported .nam's metadata (e.g. --gear-make 'Manufacturer'). "
                     "Falls back to --circuit if omitted.")
    ap.add_argument("--gear-model", default="", help="physical gear model name, written into "
                     "the exported .nam's metadata (e.g. --gear-model 'Model Name'). "
                     "Falls back to --circuit if omitted.")
    ap.add_argument("--gear-type", default="", help="kind of gear being modeled, written into "
                     "the exported .nam's metadata -- e.g. 'pedal', 'amp', 'amp_cab', 'preamp'. "
                     "export_nam() defaults to 'amp' if this is never set anywhere in the "
                     "pipeline, which is wrong for anything that isn't an amp -- always set this "
                     "explicitly for pedals and other non-amp gear.")

    ap.add_argument("--input",   type=Path)
    ap.add_argument("--output",  type=Path, default=HERE / "training_data")
    ap.add_argument("--workers", type=int,  default=physical_cpu_count(),
                    help="concurrent renders. Defaults to PHYSICAL core count (not "
                         "os.cpu_count()'s logical/SMT count) -- benchmarked 2026-09-26 on "
                         "two real SMT machines: throughput peaks at the physical core count "
                         "for this CPU-bound, single-threaded-per-process render workload, "
                         "then drops (or plateaus/noisily fluctuates) past it. See "
                         "cpu_topology.py's docstring for the numbers.")
    ap.add_argument("--shard", metavar="LOW-HIGH/TOTAL",
                    help="Render only combinations whose index modulo TOTAL falls in "
                         "[LOW, HIGH] (inclusive), e.g. --shard 0-15/48. For splitting one "
                         "generation across multiple machines: each machine renders a disjoint "
                         "slice into its OWN --output directory (never point two machines at "
                         "one shared --output -- see acquire_generation_lock's docstring for "
                         "why), then merge each shard's sig/ tree (filenames are the GLOBAL "
                         "index, so merging is filename-safe) and concatenate params.csv bodies "
                         "(one header, then every shard's rows) into one directory. --combine "
                         "is a standalone mode needing nothing but that merged directory -- run "
                         "'gen_dataset_from_schx.py --combine MERGED_DIR', not the original "
                         "render command again. A single machine's own share of TOTAL is "
                         "unaffected by --workers, which controls in-process thread-pool "
                         "concurrency, not which combinations get selected: an even N-way split "
                         "gives worker i the single remainder LOW=HIGH=i out of TOTAL=N; a "
                         "capacity-weighted split (e.g. proportional to each machine's core "
                         "count) gives a faster machine a wider [LOW,HIGH] range out of a "
                         "larger TOTAL instead. Applied AFTER the existing --output resume "
                         "skip, so a shard re-run only renders what that shard is still "
                         "missing, same as any other resume.")
    ap.add_argument("--values",  help="comma-separated sweep values applied to all knobs (default: 0.1,0.3,0.5,0.7)")
    ap.add_argument("--range",        action="append", metavar="KNOB=v1,v2,...",
                                      help="per-knob value override; repeatable (e.g. --range od_master=0.0,0.5,1.0)")
    ap.add_argument("--gang", action="append", metavar="KNOB=Name1,Name2,...",
                    help="ESCAPE HATCH — prefer fixing the schematic. Map one swept knob to several "
                         "pot Names: --gang gain=Gain A,Gain B . The knob is one column in the "
                         "dataset and its value is written to every listed pot. Repeatable. "
                         "This is now redundant when the .schx sets a GROUP on the sections, which "
                         "is how LiveSPICE itself models a ganged pot -- the harness reads Group and "
                         "sweeps CONTROLS, so the ganging needs no flag. Use --gang only for a "
                         "schematic you cannot edit (a vendored one) whose sections were never "
                         "grouped.")
    ap.add_argument("--steps", action="append", metavar="KNOB=N",
                    help="mark a knob as a discrete N-position switch (e.g. --steps a_sym=2). "
                         "Recorded in config.json and exported as a 'steps' hint in the .nam so "
                         "the host renders a stepped control and quantizes to N positions. Set "
                         "--range to the matching values (2 -> 0,1 ; 3 -> 0,0.5,1). With --backend acm "
                         "the fractions are converted to position indices (3 -> 0,1,2); a grid with a value above 1 "
                         "is taken as indices already. Repeatable.")
    ap.add_argument("--fixed-params", help="fixed k=v,... passed to every livespice_cli call (e.g. Rock=1)")
    ap.add_argument("--knob-kind", default=None,
                    help="NAME=kind,... (kind: 'tone' or 'level') for the post-generation knob "
                         "sensitivity check. 'level' (default for any knob not listed) checks "
                         "RMS spread -- right for Volume/Gain/Drive. 'tone' checks per-band "
                         "spectral power spread instead -- RMS is the wrong metric for EQ knobs "
                         "(Treble/Bass/Middle) once the signal is saturated, see the check's own "
                         "comment. From a config's [knob-kind] table.")
    ap.add_argument("--gate-only", action="store_true",
                    help="run the transient/saturation coverage gate and EXIT (0 pass, 1 fail) "
                         "without rendering anything. For distributed runs: the gate's answer "
                         "depends only on (schx, excitation, knob ranges, oversample), so every "
                         "worker computing it independently is pure duplication -- measured at "
                         "~2.7 h EACH on a 43-corner Mesa grid, ~11 machine-hours across a "
                         "4-worker fleet, before any worker rendered a single combination. Run "
                         "this once, then pass --skip-transient-check to the workers.")
    ap.add_argument("--skip-transient-check", action="store_true",
                    help="skip the pre-generation transient/saturation coverage gate (livespice "
                         "backend only). See internal engineering notes: this refuses to "
                         "start generation if the excitation's transient-bearing content never "
                         "reaches saturation at some knob-grid corner (checked via "
                         "check_transient_coverage.py against the full min/max hypercube "
                         "corner set) -- exactly the gap that under-covered the tweed-style amp's "
                         "mixed low-volume/high-tone corner and produced a real ~100x blowup "
                         "there (the solo-only corner set this check used to run missed it "
                         "entirely -- see check_transient_coverage.py's _corners() docstring).")
    ap.add_argument("--transient-peak", type=float, default=None,
                    help="excitation's transient-bearing --sweep-file segment peak, in volts at "
                         "V0dBFS=1 (auto-read from <input>.recipe.json if omitted -- see "
                         "build_excitation.py's --sweep-peak). Required for the transient "
                         "check unless a recipe sidecar exists.")
    ap.add_argument("--skip-rail-check", action="store_true",
                    help="skip the supply-rail bound on output RMS. That bound is the ONLY "
                         "absolute check here -- crest factor, the spike detector and the "
                         "silence floor are all scale-invariant, so a uniformly-wrong render "
                         "(the fuzz pedal's RMS 1738 where correct is 0.03) passes every one of "
                         "them. Skip only if your .schx declares rails that are not the output "
                         "stage's supply.")
    ap.add_argument("--transient-margin", type=float, default=1.0,
                    help="transient check: require transient-peak >= per-corner onset * this "
                         "(default 1.0 = must just reach onset)")
    ap.add_argument("--sweep-start-v", type=float, default=0.005,
                    help="find_saturation_point's initial sweep floor for the transient gate "
                         "(default: %(default)s). Raise for a circuit with an ACTIVE internal "
                         "supply (an AC-driven sag/rectifier network) whose own ripple floor "
                         "sits above the default -- otherwise this gate silently re-derives a "
                         "near-0V floor artifact, making its 'OK' verdict a false pass. MUST "
                         "match whatever values sized the excitation being checked (see "
                         "prepare_excitation.py's own --sweep-start-v/--min-start-v help for "
                         "the full story, the Vox AC30 Top Boost sag-ac case).")
    ap.add_argument("--min-start-v", type=float, default=1e-9,
                    help="find_saturation_point's downward-extension floor for the transient "
                         "gate (default: %(default)s). See --sweep-start-v above -- both are "
                         "needed together and must match the values used to size the "
                         "excitation being checked.")
    ap.add_argument("--defaults", help="per-knob DEFAULT value, k=v,... (in trained units). "
                    "Recorded in the .nam's parameters[].default so a bake with no --params "
                    "uses the circuit's real default position, not the range midpoint "
                    "(e.g. a pedal whose controls don't center at noon).")
    ap.add_argument("--iterations", type=int, default=256,
                    help="livespice: Newton iteration cap for every rung of the retry ladder (default 256). "
                         "Raise it for a circuit whose hot corners converge to a wrong root at 256 -- more "
                         "iterations at the same timestep, which the oversample ladder never tries.")
    ap.add_argument("--trust-region", type=float, default=0.0, metavar="V",
                    help="livespice: limit each Newton step to a norm of V volts (livespice_cli --trust-region); default 0 = off, "
                         "settable per device as `trust_region` in a config. Circuit-specific: it took the Ampeg SVT "
                         "preamp's 4x render from 101 unconverged solves to 0 (output unchanged) but made a Deluxe Reverb "
                         "full amp go from 12 to 1740 -- see the TRUST_REGION_V comment in gen_dataset_from_schx.py.")
    ap.add_argument("--newton-check", choices=["off", "warn", "fail"], default="fail",
                    help="livespice: what to do with livespice_cli's unconverged-solve report. fail (default): a render "
                         "with any severe unconverged solve, or an unconverged fraction above --newton-max-fraction, "
                         "fails and the ladder escalates it; warn: record it in `warnings` and keep the render; off: ignore.")
    ap.add_argument("--newton-max-fraction", type=float, default=None, metavar="F",
                    help="unconverged / solves above which a render fails under --newton-check fail (default 1e-6; 1e-5 for --backend acm, whose solver rescues and limits its own hard steps: a fleet-wide count over 127 circuits showed isolated unconverged solves up to ~3e-6 that a higher oversample did not remove)")
    ap.add_argument("--oversample", default="2",
                    help="livespice_cli oversampling (default 2), or 'auto' to MEASURE it. "
                         "oversample is a DISCRETISATION choice and it has an error -- BDF2's "
                         "truncation, the gap between the simulated circuit and the real one. At the "
                         "default of 2 that error EQUALS OR EXCEEDS the ESR of the model trained on "
                         "the data for most of our fleet (the boutique dual-channel amp 6.1x the "
                         "model ESR, the British-stack amp's hot-rod variant 3.6x, Large Muffin "
                         "1.0x, the non-midpoint-default pedal 1.0x) -- the target is wronger than "
                         "the model, and "
                         "capacity is being spent fitting it. 'auto' climbs 2/4/8/16 until the "
                         "truncation measured against a converged reference is under --trunc-target, "
                         "probing both ends of every knob. See internal engineering notes and "
                         "measure_truncation.py.")
    ap.add_argument("--trunc-target", type=float, default=None,
                    help="With --oversample auto: the truncation ESR to get under (default 1e-3 for every backend; "
                         "with --backend acm the ladder is 1/2/3/4/6/8/16). "
                         "Rule of thumb: ~10x BELOW the model ESR you are chasing, so the target is "
                         "not the limiting factor. A model cannot be more right than its target.")
    ap.add_argument("--oversample-rule", choices=["typical", "worst"], default="typical",
                    help="With --oversample auto: what is compared with the target. 'typical' (default): the median of settings sampled "
                         "from the combinations, their 90th percentile within 3x, and the worst knob extreme within 10x. 'worst': the "
                         "single worst setting, which is pessimistic for the dataset the model is fitted on (the old rule).")
    ap.add_argument("--timeout-mult", type=float, default=1.0,
                    help="Scale the auto-computed per-combination timeout (default 1.0 = unscaled, "
                         "e.g. 100s audio at oversample 8 -> 4000s). The timeout is not there because "
                         "a stuck render is expected to hang forever -- it's a circuit-breaker so one "
                         "slow-converging operating point can't stall the whole batch indefinitely; "
                         "some real corners (e.g. a very low-gain amp setting) can be a genuine "
                         "20-40x slower than typical without ever actually diverging. Raise this "
                         "(e.g. 2.0-3.0) to retry combinations that timed out but were plausibly just "
                         "slow, not stuck -- confirm with a direct timed re-render first.")
    ap.add_argument("--check-settings", action="store_true",
                    help="render nothing: exit 3 when --output's config.json records other settings than these (a renderer-only "
                         "difference just warns). For a pipeline that is about to reuse a combined dataset.")
    ap.add_argument("--accept-changed-settings", action="store_true",
                    help="resume a dataset directory although its settings differ from this run's (the differing names are recorded "
                         "as mixed_settings in config.json). Only when the difference cannot change the audio.")
    ap.add_argument("--speaker",      help="speaker name to capture (e.g. S1, S2); default: sum all speakers")
    ap.add_argument("--random",  type=int,  help="N random combinations instead of grid")
    ap.add_argument("--bounds",  action="append", metavar="KNOB=lo,hi",
                    help="per-knob sample range under --random (repeatable; default 0,1). "
                         "e.g. --bounds Lead Pre=0,0.9 to keep a hot gain pot out of a "
                         "divergent regime.")
    ap.add_argument("--no-anchors", action="store_true",
                    help="under --random, skip the deterministic boundary/corner anchor "
                         "points (by default they are prepended so knob extremes are covered)")
    ap.add_argument("--edge-fraction", type=float, default=0.2, metavar="F",
                    help="under --random, spend this share (0..1) of the N points on the hypercube "
                         "edges: all 2^K corners, then points with 2-4 knobs snapped to a bound and "
                         "the rest uniform. Default 0.2 (run_pipeline's 2026-12 recipe; the Orange retrain's bound-corner runaway was fixed with 0.2); 0 = uniform only, plus the anchors. The total "
                         "stays N.")
    ap.add_argument("--max-crest", type=float, default=50.0,
                    help="fail (exclude) any combination whose output crest factor "
                         "(peak/RMS) exceeds this — catches numerical divergence that "
                         "RMS/length checks miss. Clean audio is <~10; high-gain solver "
                         "runaway is tens–thousands. 0 disables. (default: %(default)s)")
    ap.add_argument("--no-capture-chain", action="store_true",
                    help="Skip the virtual capture chain (see capture_chain.py). A hardware "
                         "NAM capture is recorded through an audio interface whose input stage "
                         "rolls off below ~20 Hz; probing a simulated node directly skips that, "
                         "so targets can carry sub-audio no real capture contains AND that NAM's "
                         "~132 ms receptive field cannot model. Duke of Tone (Distortion) 2026-09-10: "
                         "64%% of target energy below 19 Hz, and BOTH this repo's trainer and the "
                         "official upstream nam-full plateaued near ESR 0.5. On by default; pass "
                         "this only to reproduce a pre-2026-09-10 dataset bit-for-bit.")
    ap.add_argument("--capture-hp-hz", type=float, default=None,
                    help="Virtual capture chain corner (default: capture_chain.DEFAULT_CORNER_HZ, "
                         "derived as -0.5 dB at 20 Hz for a typical converter spec).")
    ap.add_argument("--capture-order", type=int, default=None,
                    help="Virtual capture chain filter order (default: "
                         "capture_chain.DEFAULT_ORDER).")
    ap.add_argument("--seed",    type=int,  default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.acm_run:
        ACM_RUN = args.acm_run
        # child processes (probe, gate, excitation steps) read $ACM_RUN, not this flag
        os.environ["ACM_RUN"] = str(args.acm_run)
    if args.acm_lead_in is not None:
        ACM_LEAD_IN_S = max(0.0, args.acm_lead_in)
    if args.acm_tables is not None:
        ACM_TABLES = args.acm_tables
    if args.acm_emitted_lib:
        ACM_EMITTED_LIB = str(args.acm_emitted_lib)
    if args.trunc_target is None:
        args.trunc_target = 1e-3   # the same target for every backend (acm was 6e-3 from 2026-10-08 to 2026-10-09)
    NEWTON_CHECK = args.newton_check
    NEWTON_MAX_FRACTION = args.newton_max_fraction if args.newton_max_fraction is not None else (ACM_NEWTON_MAX_FRACTION if args.backend == "acm" else NEWTON_MAX_FRACTION)
    TRUST_REGION_V = max(0.0, args.trust_region)

    if args.list:
        return list_circuits(args.backend)
    if args.combine:
        return combine(args.combine, output_peak=args.output_peak,
                       normalize=not args.no_output_normalize)

    # ------------------------------------------------------------------
    # Resolve knobs and circuit identity
    # ------------------------------------------------------------------
    param_map = None
    schx = None

    if args.backend in ("livespice", "ngspice", "acm"):
        if not args.schx:
            ap.error(f"--schx is required for --backend {args.backend}")
        if not args.schx.exists():
            ap.error(f"schx not found: {args.schx}")
        schx = str(args.schx)
        if args.backend == "acm":
            _why = _acm_circuit_problem(schx)
            if _why:
                ap.error(_why)
        check_backend(args.schx, args.backend, ap)
        control_map = parse_schx_controls(schx)

        if not args.knobs:
            print(f"Controls in {args.schx.name}:")
            for k, v in sorted(control_map.items()):
                print(f"  {k:<30s}  (exact name: {v!r})")
            sys.exit(0)

        knob_keys = [k.strip() for k in args.knobs.split(",")]

        # Parse --gang: map a swept knob -> list of exact ganged pot Names.
        def _norm(s):
            return re.sub(r'_+', '_', s.strip().lower().replace(" ", "_").replace("-", "_"))
        exact_names = set(control_map.values())
        gang_map = {}
        for spec in (args.gang or []):
            key, _, names = spec.partition("=")
            key = key.strip()
            targets = []
            for t in (n.strip() for n in names.split(",") if n.strip()):
                if t in exact_names:
                    targets.append(t)
                elif _norm(t) in control_map:
                    targets.append(control_map[_norm(t)])
                else:
                    ap.error(f"--gang target '{t}' not found in schx {args.schx.name}")
            if not targets:
                ap.error(f"--gang '{spec}' lists no valid pot Names")
            gang_map[key] = targets

        # Build param_map: ganged knobs -> list of Names; others -> single exact Name.
        param_map = {}
        for k in knob_keys:
            if k in gang_map:
                param_map[k] = gang_map[k]
            else:
                param_map[k] = resolve_knobs([k], control_map)[k]
        knobs = knob_keys
        circuit_label = args.schx.stem

    elif args.backend == "ngspice-deck":
        if not (args.pedal_dir and args.module):
            ap.error("--pedal-dir and --module are required for --backend ngspice-deck")
        sys.path.insert(0, os.path.abspath(args.pedal_dir))
        import importlib
        deck_mod = importlib.import_module(args.module)
        if not hasattr(deck_mod, "build_deck") or not hasattr(deck_mod, "KNOB_NAMES"):
            ap.error(f"{args.module} must expose build_deck() and KNOB_NAMES")

        if not args.knobs:
            print(f"Knobs in {args.module}: {', '.join(deck_mod.KNOB_NAMES)}")
            sys.exit(0)

        knob_keys = [k.strip() for k in args.knobs.split(",")]
        unknown = [k for k in knob_keys if k not in deck_mod.KNOB_NAMES]
        if unknown:
            ap.error(f"--knobs {unknown} not in {args.module}.KNOB_NAMES: {deck_mod.KNOB_NAMES} "
                     f"(case-sensitive, no name mapping for this backend -- see --knobs help)")
        knobs = knob_keys
        circuit_label = args.module
        # OPTIONAL, and NOT used for rendering (the hand-written deck is) -- only for the
        # supply-rail bound (rail_bound()) and config.json metadata, if this device happens to
        # also have a .schx (e.g. one used for the generic-backend path or knob discovery).
        if args.schx:
            if not args.schx.exists():
                ap.error(f"schx not found: {args.schx}")
            schx = str(args.schx)
            check_backend(args.schx, args.backend, ap)

    else:  # cpp
        if not args.circuit:
            ap.error("--circuit is required for --backend cpp")
        if not args.knobs:
            ap.error("--knobs is required for --backend cpp (the harness has its own schematic "
                     "registry this script cannot see, so there is no default knob list)")
        knobs = [k.strip() for k in args.knobs.split(",")]
        circuit_label = args.circuit

    if not args.input:
        ap.error("--input <wav> is required")

    in_wav = Path(args.input)
    if not in_wav.exists():
        ap.error(f"input WAV not found: {in_wav}")

    # ------------------------------------------------------------------
    # Generate combinations
    # ------------------------------------------------------------------
    if args.random:
        bounds = {}
        for b in (args.bounds or []):
            if "=" not in b:
                ap.error(f"--bounds must be KNOB=lo,hi (got: {b!r})")
            kname, vstr = b.split("=", 1)
            kname = kname.strip()
            if kname not in knobs:
                ap.error(f"--bounds knob '{kname}' not in --knobs list: {knobs}")
            parts = vstr.split(",")
            if len(parts) != 2:
                ap.error(f"--bounds must be KNOB=lo,hi (got: {b!r})")
            bounds[kname] = (float(parts[0]), float(parts[1]))
        combos = random_combinations(knobs, args.random, args.seed,
                                    bounds=bounds, anchors=not args.no_anchors,
                                    edge_fraction=args.edge_fraction)
    else:
        global_vals = [float(v) for v in args.values.split(",")] if args.values else [0.1, 0.3, 0.5, 0.7]
        values_per_knob = {k: global_vals for k in knobs}
        if args.range:
            for r in args.range:
                if "=" not in r:
                    ap.error(f"--range must be KNOB=v1,v2,... (got: {r!r})")
                kname, vstr = r.split("=", 1)
                kname = kname.strip()
                if kname not in values_per_knob:
                    ap.error(f"--range knob '{kname}' not in --knobs list: {knobs}")
                values_per_knob[kname] = [float(v) for v in vstr.split(",")]
        combos = grid_combinations(knobs, values_per_knob)

    # Parse --steps: mark knobs as discrete N-position switches (metadata for exporter/host).
    steps_map = {}
    for spec in (args.steps or []):
        if "=" not in spec:
            ap.error(f"--steps must be KNOB=N (got: {spec!r})")
        kname, nstr = spec.split("=", 1)
        kname = kname.strip()
        if kname not in knobs:
            ap.error(f"--steps knob '{kname}' not in knobs list: {knobs}")
        try:
            n = int(nstr)
        except ValueError:
            ap.error(f"--steps count must be an integer (got: {nstr!r})")
        if n < 2:
            ap.error(f"--steps count must be >= 2 (got: {n})")
        steps_map[kname] = n
    ACM_STEPS.clear()
    for kname, n in steps_map.items():
        tgt = (param_map or {}).get(kname, kname)
        idx = any(c.get(kname, 0) > 1.0 for c in combos)
        for t in (tgt if isinstance(tgt, (list, tuple)) else [tgt]):
            ACM_STEPS[t] = (n, idx)
    if args.backend == "acm":   # every knob value the run will render, checked once, before anything is probed or rendered
        try:
            _fixed = dict(kv.strip().split("=", 1) for kv in (args.fixed_params or "").split(",") if "=" in kv)
            acm_knob_args(_acm_circuit_for(schx), _fixed, ACM_STEPS)
            for k in knobs:
                tgt = (param_map or {}).get(k, k)
                for t in (tgt if isinstance(tgt, (list, tuple)) else [tgt]):
                    for v in sorted({c[k] for c in combos if k in c}):
                        acm_knob_args(_acm_circuit_for(schx), {t: v}, ACM_STEPS)
        except ValueError as e:
            ap.error(str(e))

    wav_info = sf.info(str(in_wav))
    audio_frames = wav_info.frames
    sr = wav_info.samplerate
    # --oversample auto: MEASURE it, before anything downstream depends on the number.
    # A guessed oversample is a guessed target, and the model can only ever be as right as
    # the target it is fitted to. See choose_oversample() and internal engineering notes.
    if args.check_settings:   # compare only: no probes, no coverage gate
        args.skip_transient_check = True
        if str(args.oversample).strip().lower() == "auto":   # what auto picked then is what is compared now
            try:
                args.oversample = json.loads((Path(args.output) / "config.json").read_text())["oversample"]
            except (OSError, ValueError, KeyError):
                args.oversample = 2
    _auto_os = str(args.oversample).strip().lower() == "auto"
    if _auto_os:
        if args.backend == "cpp":
            ap.error("--oversample auto does not apply to --backend cpp: the emitted C++ inherits "
                     "whatever oversample it was BUILT with. Re-emit it, or measure on the "
                     "livespice/ngspice backend and rebuild.")
        if args.backend == "ngspice-deck":
            ap.error("--oversample auto does not apply to --backend ngspice-deck: there is no "
                     "supersample+decimate step in this path (unlike the schx-translated ngspice "
                     "backend) for it to measure. Use --maxstep to control solver fidelity.")
        if args.backend in ("livespice", "acm"):
            args.oversample = choose_oversample(
                schx, knobs, combos, in_wav, param_map, args.fixed_params,
                args.speaker, args.trunc_target, backend=args.backend,
                workers=args.workers, rule=args.oversample_rule)
            _auto_os = False
        else:
            # ngspice needs `ng` (netlist + filesource + convergence settings), which is not built
            # yet. Hold a placeholder and resolve below, once it exists.
            args.oversample = 1
    else:
        try:
            args.oversample = int(args.oversample)
        except ValueError:
            ap.error(f"--oversample must be an integer or 'auto' (got {args.oversample!r})")
        if args.backend == "ngspice-deck" and args.oversample != 2:
            print(f"note: --oversample {args.oversample} has no effect on --backend ngspice-deck "
                  f"(recorded in config.json, but unused for rendering) -- use --maxstep instead.",
                  file=sys.stderr)

    # 10x realtime at the default 2x oversample; scale up with oversample since
    # sim cost is ~proportional to it (e.g. 32x -> ~160x audio length).
    timeout_s = max(120, int(audio_frames / sr * 10 * max(1, args.oversample / 2) * args.timeout_mult))
    if args.backend in ("ngspice", "ngspice-deck"):
        # ngspice adaptive sim can run ~5-50x realtime on stiff amps; be generous
        # (a divergent combo aborts near t=0 anyway, so this mainly guards hangs).
        timeout_s = max(600, int(audio_frames / sr * 120 * args.timeout_mult))

    bytes_per_combo = audio_frames * 4  # float32
    total_bytes = bytes_per_combo * len(combos) + in_wav.stat().st_size  # npy + sweep.wav copy
    avail_bytes = shutil.disk_usage(args.output.parent if not args.output.exists() else args.output).free

    def fmt_bytes(n):
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if n < 1024 or unit == "TB":
                return f"{n:.1f} {unit}"
            n /= 1024

    print(f"Backend:      {args.backend}")
    print(f"Circuit:      {circuit_label}")
    print(f"Knobs:        {', '.join(knobs)}")
    if steps_map:
        print(f"Stepped:      {steps_map}")
    if param_map:
        for k, v in param_map.items():
            print(f"  {k} → {v!r}")
    print(f"Input:        {in_wav}")
    if args.fixed_params:
        print(f"Fixed params: {args.fixed_params}")
    if args.speaker:
        print(f"Speaker:      {args.speaker}")
    print(f"Combinations: {len(combos)}")
    if not args.random:
        for k in knobs:
            vals = values_per_knob[k]
            print(f"  {k}: {vals}")
    print(f"Workers:      {args.workers}")
    # Do not print the placeholder as if it were the answer. On ngspice, `auto` cannot resolve until
    # the netlist and filesource exist (they need out_dir, which a dry run must not create), so it is
    # measured at run time -- unlike livespice, which resolves before this line.
    _os_disp = "auto (measured after the netlist dump)" if _auto_os else args.oversample
    print(f"Timeout:      {timeout_s}s per combination ({audio_frames/sr:.0f}s audio × 10 × os/2, oversample={_os_disp})")
    print(f"Disk est:     {fmt_bytes(total_bytes)} needed  ({fmt_bytes(avail_bytes)} free on target)")
    print()

    if args.dry_run:
        for i, p in enumerate(combos[:5]):
            print(f"  [{i:06d}] {p}")
        if len(combos) > 5:
            print(f"  ... and {len(combos) - 5} more")
        return

    # ------------------------------------------------------------------
    # Transient/saturation coverage gate (see internal engineering notes).
    # Hard-fails BEFORE the (slow, expensive) generation run starts if the excitation's
    # transient-bearing content never reaches saturation at some knob-grid corner --
    # exactly the gap that under-covered the tweed-style amp and produced the FiLM/LeakyReLU
    # runaway there, found only after a full ~16h training run. Only supported for the
    # livespice backend (preflight.py's find_saturation_point is livespice_cli-only).
    # ------------------------------------------------------------------
    # --backend acm runs the same gate, with the onsets measured by the same acm_run-compatible renderer as the dataset
    # (check_coverage_acm), on a few corners at a time.
    # A --shard worker is one chunk of a run that was already gated once, before dispatch (gate_config.py's
    # sidecar check). Re-running a ~40-minute corner sweep per chunk would repeat that cost for every chunk
    # (64 here), so the gate runs only on an unsharded run.
    if not args.skip_transient_check and args.backend in ("livespice", "acm") and not args.shard:
        from check_transient_coverage import (check_coverage, check_coverage_acm, _transient_peak_from_recipe,
                                              _ceiling_from_recipe, interior_sample_budget as _interior_budget)
        transient_peak = args.transient_peak
        if transient_peak is None:
            transient_peak = _transient_peak_from_recipe(in_wav)
        if transient_peak is None and args.backend == "acm":
            # No sidecar and no flag: the ACM gate still measures every corner's onset, so a default
            # that is too low fails the check loudly instead of passing silently.
            transient_peak = DEFAULT_ACM_TRANSIENT_PEAK_V
            print(f"Transient check: no --transient-peak and no sidecar; using the default "
                  f"{transient_peak:g} V (pass --transient-peak to set it).", file=sys.stderr)
        if transient_peak is None:
            print(f"Transient check: SKIPPED -- no --transient-peak given and no "
                  f"{in_wav.with_suffix('.recipe.json').name} sidecar found. Pass --transient-peak "
                  f"explicitly (the value used for build_excitation.py's --sweep-peak), or "
                  f"--skip-transient-check to proceed unchecked.", file=sys.stderr)
            sys.exit(1)
        # The corner box the gate checks. A grid run's box is its --range values. A random run
        # samples inside --bounds, so its box is the bounds themselves (default 0,1 per knob, as
        # random_combinations uses): the gate's corners are then the extremes its samples can reach.
        # Without this, a random run with no --range would check the default 0.1-0.7 box instead.
        if args.random:
            gate_values = {}
            for k in knobs:
                lo, hi = bounds.get(k, (0.0, 1.0))
                gate_values[k] = [lo, (lo + hi) / 2.0, hi]
        else:
            gate_values = values_per_knob
        fixed_kv = {}
        for kv in filter(None, (s.strip() for s in (args.fixed_params or "").split(","))):
            k, v = kv.split("="); fixed_kv[k.strip()] = float(v)
        # SAMPLE THE GRID INTERIOR, matching what sized the excitation. The sizing path
        # (scaffold_config -> prepare_excitation --sample-grid) probes interior points because
        # onset is NOT monotonic in the knobs: Mesa Dual Rectifier ORANGE's true worst onset
        # sits at Bass=min with every OTHER knob CENTRED, 1.27x the highest of all 32 hypercube
        # vertices. This gate used to probe corners ONLY, which made the VERIFIER weaker than
        # the sizer that fed it -- an excitation sized against 104 points was re-checked against
        # 40, so the gate could pass something the sizing step would have caught. A gate weaker
        # than its own input is worse than no gate, because it reads as confirmation.
        sample_grid = _interior_budget(len(knobs))
        # SAME capture chain the render below will use: this gate compares each corner's
        # saturation onset against the excitation's transient peak, and an onset measured on
        # the raw node is not the onset of the signal that actually becomes the target.
        _gate = check_coverage_acm if args.backend == "acm" else check_coverage
        _gate_extra = dict(corner_workers=4, steps=dict(ACM_STEPS), speaker=args.speaker) if args.backend == "acm" else {}
        # the input ceiling prepare_excitation.py sized the excitation to (its recipe records it): corners that only
        # saturate above it are covered once the excitation reaches it. acm only, like the gate itself
        if args.backend == "acm":
            _gate_extra["input_ceiling_v"] = _ceiling_from_recipe(in_wav)
        result = _gate(schx, gate_values, fixed_kv,
                       args.oversample, transient_peak, margin=args.transient_margin,
                       sample_grid=sample_grid, capture=_capture_cfg(args),
                       min_start_v=args.min_start_v, start_v=args.sweep_start_v, **_gate_extra)
        print()
        if not result["ok"]:
            print("Transient check FAILED -- refusing to start generation (--skip-transient-check "
                  "to override). See the per-corner report above.", file=sys.stderr)
            sys.exit(1)
        if args.gate_only:
            print("Transient check PASSED (--gate-only: not rendering). Workers can now run with "
                  "--skip-transient-check.")
            sys.exit(0)
    elif args.gate_only:
        print("--gate-only needs the gate to actually run, but it was skipped "
              "(--skip-transient-check, --random, or a non-livespice backend).", file=sys.stderr)
        sys.exit(2)

    check_oracle(args.backend)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Refuse to start if another generation already owns this dir (see acquire_generation_lock).
    # Held for the whole run; keep the handle referenced so the lock isn't released early.
    _gen_lock = acquire_generation_lock(out_dir)

    # ngspice backend: dump the authoritative netlist once + write the input as an
    # XSPICE-filesource file (time,raw-sample; V0dBFS applied by the translator).
    ng = None
    if args.backend == "ngspice":
        netlist_path = out_dir / "netlist.json"
        r = subprocess.run([str(LIVESPICE_CLI), "--circuit", schx, "--netlist", str(netlist_path)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not netlist_path.exists():
            print(f"netlist dump failed: {r.stderr[:300]}", file=sys.stderr)
            sys.exit(1)
        insig, _isr = sf.read(str(in_wav))
        if insig.ndim > 1:
            insig = insig.mean(axis=1)
        _conv_str = args.conv or ""
        _method = args.method or "trap"
        _input_up = args.input_upsample or 1
        conv = dict(kv.split("=", 1) for kv in _conv_str.split(",") if "=" in kv)
        fsrc = out_dir / "input_fsrc.txt"
        fsrc_sr = sr  # NOTE: local to the filesource write -- `sr` itself (48kHz)
                      # drives output frame-count/timeout logic elsewhere and must
                      # not be mutated by upsampling the ngspice INPUT only.
        if _input_up > 1:
            # filesource has no explicit interpolation setting -> ngspice linearly
            # interpolates between our (t, v) points at whatever internal step it
            # needs. Near-Nyquist content in a 48kHz file makes that a genuinely bad
            # approximation (sharp slope-discontinuity "kinks" every sample), which
            # can stress the solver into non-convergence regardless of knob setting
            # or device model tuning -- verified: bumping device capacitances/tmax
            # only ever relocated the failure to a different knob combination,
            # never eliminated the underlying cause. Upsampling with a proper
            # bandlimited (polyphase FIR) resampler before writing the filesource
            # gives the solver a much smoother waveform to interpolate, fixing it
            # at the source. 2x was already sufficient in testing; use a modest
            # factor for margin, not the largest one that happens to work.
            from scipy.signal import resample_poly
            insig = resample_poly(insig, _input_up, 1).astype(np.float32)
            fsrc_sr = sr * _input_up
        _t = np.arange(len(insig)) / fsrc_sr
        np.savetxt(str(fsrc), np.column_stack([_t, insig]), fmt="%.8f %.6f")
        ng = {"netlist": str(netlist_path), "input": str(fsrc), "koren": args.koren,
              "ot_damp": args.ot_damp, "ot_snub": args.ot_snub, "nfb_comp": args.nfb_comp,
              "oversample": args.oversample, "conv": conv, "method": _method,
              # the RAW input + the factor, so a retry rung that raises input_upsample actually
              # rebuilds the filesource instead of silently reusing the old one
              "input_raw": str(in_wav), "input_upsample": _input_up,
              "fsrc_dir": str(out_dir / "fsrc")}
        if _auto_os:
            args.oversample = choose_oversample(
                schx, knobs, combos, in_wav, param_map, args.fixed_params,
                args.speaker, args.trunc_target, backend="ngspice", ng=ng,
                workers=args.workers, rule=args.oversample_rule)
            ng["oversample"] = args.oversample
            timeout_s = max(600, int(audio_frames / sr * 120 * max(1, args.oversample / 2) * args.timeout_mult))

        print(f"ngspice: netlist + filesource input ready ({'Koren' if args.koren else 'DempwolfZolzer'} "
              f"tubes, method={_method}, ot_damp={args.ot_damp}, oversample={args.oversample}x + anti-alias"
              f"{', input_upsample='+str(_input_up)+'x' if _input_up > 1 else ''}"
              f"{', conv='+_conv_str if _conv_str else ''})", file=sys.stderr)

    elif args.backend == "ngspice-deck":
        # Loaded ONCE and reused across every combination -- same convention as every
        # render_*.py/render_ngspice_deck.py already uses (load_input, then many build_deck
        # calls against the same (sr, t, input_src)), not re-read/re-written per combination.
        # ABSOLUTE-VOLTS mode (vin=None): this dataset's excitation is already built at the
        # fleet's V0dBFS=1V convention (prepare_excitation.py et al) with deliberately
        # different-level segments -- see ngspice_spicelib.load_input()'s own docstring for why
        # rescaling by the file's own peak here would be wrong, same reasoning as
        # render_ngspice_deck.py's --absolute.
        tmp_dir = out_dir / "ngspice_deck_scratch"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        from ngspice_spicelib import load_input as _deck_load_input
        _sr_d, _t_d, _input_src_d = _deck_load_input(str(in_wav), None, str(tmp_dir),
                                                      src_name="input.src")
        ng = {"build_deck": deck_mod.build_deck, "probe_node": args.probe_node,
              "sr": _sr_d, "t": _t_d, "input_src": _input_src_d, "tmp": str(tmp_dir),
              "maxstep": args.maxstep}
        print(f"ngspice-deck: {args.module}.build_deck ready (probe_node={args.probe_node}, "
              f"maxstep={args.maxstep:g})", file=sys.stderr)

    # Effective per-knob sampled range (min/max actually seen across combos).
    # Recorded so the exported .nam declares the true trained domain per knob
    # — e.g. a tone pot swept only 0.15..0.85 must not advertise 0..1 to the
    # host, or it would send out-of-domain values the model never saw.
    knob_bounds = {k: [min(p[k] for p in combos), max(p[k] for p in combos)]
                   for k in knobs}

    # Per-knob declared default (optional). Keyed by knob name, in trained units;
    # validated against the swept range so a default can't fall outside it.
    knob_defaults = {}
    for kv in (args.defaults or "").split(","):
        if "=" not in kv:
            continue
        kname, vstr = kv.split("=", 1)
        kname = kname.strip()
        if kname not in knobs:
            ap.error(f"--defaults knob '{kname}' not in --knobs list: {knobs}")
        val = float(vstr)
        lo, hi = knob_bounds[kname]
        if not (lo - 1e-9 <= val <= hi + 1e-9):
            ap.error(f"--defaults {kname}={val} is outside its swept range [{lo}, {hi}]")
        knob_defaults[kname] = val

    config = {
        "backend": args.backend,
        "renderer": renderer_identity(args.backend),
        "circuit": circuit_label,
        "schx": schx,
        "knobs": knobs,
        "steps": steps_map,
        "bounds": knob_bounds,
        "defaults": knob_defaults,
        "oversample": args.oversample,
        "iterations": args.iterations,
        "param_map": param_map,
        "fixed_params": args.fixed_params,
        "speaker": args.speaker,
        "input_wav": str(in_wav),
        "input": input_provenance(in_wav),
        "combination_count": len(combos),
        # "values" is the per-knob grid, so it is only meaningful in grid mode (no --random). In random mode the
        # combos come from random_combinations(); "sampling" records what was actually done.
        **({"values": args.values or "0.1,0.3,0.5,0.7"} if not args.random else {}),
        "sampling": ({"mode": "random", "n": args.random, "seed": args.seed,
                      "anchors": not args.no_anchors, "bounds": knob_bounds,
                      **({"edge_fraction": args.edge_fraction} if args.edge_fraction else {})}
                     if args.random else {"mode": "grid", "values": args.values or "0.1,0.3,0.5,0.7"}),
        "workers": args.workers,
        "gear_make": args.gear_make or circuit_label,
        "gear_model": args.gear_model or circuit_label,
        "gear_type": args.gear_type or "amp",
        "capture_chain": _capture_cfg(args),
        **({"pedal_dir": str(args.pedal_dir), "probe_node": args.probe_node,
            "maxstep": args.maxstep} if args.backend == "ngspice-deck" else {}),
    }
    fingerprint = render_fingerprint(args, schx, knobs, combos, param_map, steps_map, config["renderer"], config["input"])
    cfg_path = out_dir / "config.json"
    try:
        old = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        old = None
    if args.check_settings:
        if old is None:
            print(f"NOTE: no readable config.json in {out_dir}: its settings cannot be checked.", file=sys.stderr)
            sys.exit(0)
        changed = resume_conflicts(old, fingerprint, config)
        if set(changed) - {"renderer"}:
            print(f"SETTINGS DIFFER: {out_dir} was rendered with other settings ({', '.join(changed)}).", file=sys.stderr)
            sys.exit(3)
        if changed:
            print(f"WARNING: {out_dir} was rendered by another renderer build.", file=sys.stderr)
        sys.exit(0)
    rendered = bool(sig_files(out_dir))
    if rendered and old is None:
        print(f"WARNING: {out_dir} holds renders but no readable config.json: they are kept, and nothing can check what made them.",
              file=sys.stderr)
    elif rendered:
        changed = resume_conflicts(old, fingerprint, config)
        if changed and not args.accept_changed_settings:
            ap.error(f"{out_dir} holds renders made with other settings ({', '.join(changed)}). Resume keeps a combination by its "
                     "number, so they would stay in the dataset under the new settings. Use another --output, delete its sig/ and "
                     "params.csv to render again, or pass --accept-changed-settings if the difference cannot change the audio.")
        mixed = sorted(set(old.get("mixed_settings", [])) | set(changed))
        if mixed:
            config["mixed_settings"] = mixed
        if "render_fingerprint" not in old and not changed:
            print("NOTE: this dataset predates render fingerprints; its recorded settings match, but the circuit file and the exact "
                  "knob values cannot be checked.", file=sys.stderr)
    config["render_fingerprint"] = fingerprint
    cfg_path.write_text(json.dumps(config, indent=2))
    from capture_chain import describe as _cc_describe
    print(f"  {_cc_describe(_capture_cfg(args))}")

    (out_dir / "sweep.wav").write_bytes(in_wav.read_bytes())

    csv_path = out_dir / "params.csv"
    # "fresh" used to mean bare existence -- if a stale/partial params.csv from an interrupted
    # earlier run (different excitation/config, or killed before writing a single row) already
    # sat in this dataset dir, existence alone was true and the header got silently skipped
    # forever. Every later row then landed in a file with NO header, and any downstream
    # csv.DictReader (e.g. run_pipeline.py's check_missing_combinations) silently misreads the
    # first DATA row as the header -- every dict key becomes garbage, no error until something
    # tries r['idx'] and KeyErrors. (2026-08-02: hit exactly this on the stiff amp head's v30 dataset --
    # a killed first attempt left a headerless params.csv the resumed run appended onto.)
    #
    # Check content, not just existence, and REPAIR in place if headerless (append-mode alone
    # would land a new header AFTER the stale rows, not fix the ordering) -- read what's there,
    # rewrite with the header first, so old rows survive and a fresh DictReader downstream works.
    fresh = True
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, newline="") as _f:
            first_line = _f.readline()
            existing_body = first_line + _f.read()
        fresh = not first_line.startswith("idx,")
        if fresh:
            print(f"WARNING: {csv_path} exists but has no header (stale/interrupted prior run?) "
                  f"-- repairing in place (prepending the header, keeping existing rows)",
                  file=sys.stderr)
            header = ",".join(_params_header(knobs))
            csv_path.write_text(header + "\n" + existing_body)
            fresh = False  # header now written by the repair above; append normally from here
    csv_fh = open(csv_path, "a", newline="")
    csv_w = csv.writer(csv_fh)
    if fresh:
        # `rung` / `solver` say WHAT IT TOOK to converge this combination. That is a property of
        # the DATA, not of the run: "high gain needed 4x oversampling" is exactly what the next
        # person needs and would otherwise have to rediscover.
        csv_w.writerow(_params_header(knobs))

    existing = {int(p.stem) for p in sig_files(out_dir)}
    to_run = [(i, p) for i, p in enumerate(combos) if i not in existing]
    print(f"Resume: {len(existing)} done, {len(to_run)} remaining")

    if args.shard:
        try:
            _low, _high, _total = parse_shard(args.shard)
        except ValueError as e:
            ap.error(str(e))
        _before = len(to_run)
        to_run = [(i, p) for i, p in to_run if _low <= (i % _total) <= _high]
        print(f"Shard {args.shard}: this machine renders {len(to_run)}/{_before} of the "
              f"remaining combinations. Once every shard is done, merge each shard's sig/ "
              f"tree (filename-safe -- names are the global index) and concatenate "
              f"params.csv bodies into one directory, then run "
              f"'gen_dataset_from_schx.py --combine MERGED_DIR' against it.")

    # RUNG MEMORY. The winning rung is recorded per row in params.csv because "high gain needed
    # 4x oversampling" is a property of the data -- but nothing ever read it back, so a re-render
    # (shards deleted after --combine, a --no-retry run redone, a regeneration) started every
    # combination at rung 0 and paid the full failed-rung ladder again. If a combination that
    # still needs rendering has an ok row with rung > 0, start its ladder there. (Appended
    # duplicate rows are read in order, so the latest row for an idx wins.)
    prev_rungs = {}
    if not fresh and not args.no_retry:
        with open(csv_path) as _f:
            for _row in csv.DictReader(_f):
                try:
                    _i, _r = int(_row["idx"]), int(_row.get("rung") or 0)
                except (KeyError, TypeError, ValueError):
                    continue
                if _row.get("ok") == "1":
                    prev_rungs[_i] = _r
    prev_rungs = {i: r for i, r in prev_rungs.items() if r > 0}
    _remembered = prev_rungs.keys() & {i for i, _ in to_run}
    if _remembered:
        print(f"Rung memory: {len(_remembered)} combinations start at their previously-winning rung")
    print()

    # FAIL-FAST on a SYSTEMIC error. A real convergence failure varies with the knob
    # setting (different combinations stress the solver differently) -- the retry ladder
    # in process_one already chews through it per-combination. If the first several
    # completions ALL fail with the IDENTICAL error text, that is not per-combination
    # noise; it is a config problem (bad --fixed-params/--knobs name, wrong --circuit,
    # wrong --backend...) that will fail every remaining combination the same way. Found
    # the hard way: a wrong-case fixed-param name ran an entire batch to its cryptic
    # per-combination error, one line at a time, before anyone noticed it was the same
    # line every time.
    FAIL_FAST_N = min(10, len(to_run))
    t0 = time.time()
    done = 0
    fail_errors = []
    ok_seen = False
    aborted = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process_one, i, p, out_dir, in_wav,
                        args.backend, args.circuit, schx, param_map,
                        args.fixed_params, args.speaker, audio_frames, timeout_s,
                        args.oversample, args.max_crest, ng,
                        warmup_s=DEFAULT_WARMUP_S, no_retry=args.no_retry,
                        rail_rms=(None if args.skip_rail_check else rail_bound(schx)),
                        start_rung=max(args.start_rung, prev_rungs.get(i, 0)),
                        capture=_capture_cfg(args), iterations=args.iterations): i
            for i, p in to_run
        }
        for f in as_completed(futs):
            idx = futs[f]
            r = f.result()
            done += 1
            elapsed = time.time() - t0
            eta = (len(to_run) - done) * elapsed / done
            finish = time.strftime("%H:%M", time.localtime(time.time() + eta))
            p = combos[idx]
            row = ([idx] + [p[k] for k in knobs] +
                   [r.dsp_load, r.proc_time, f"{r.rms:.6f}", f"{r.peak:.6f}", int(r.ok), r.error,
                    r.rung, r.settings, r.warnings])
            csv_w.writerow(row)
            csv_fh.flush()
            status = "OK" if r.ok else "FAIL"
            extra = f"  [{r.error}]" if r.error else ""
            print(f"[{done:>4}/{len(to_run)}] {done/len(to_run)*100:>5.1f}%  "
                  f"combo_{idx:06d}  {status}  "
                  f"DSP={r.dsp_load:.1f}%  elapsed={elapsed:.0f}s  ETA ~{finish}{extra}")

            if r.ok:
                ok_seen = True
            else:
                fail_errors.append(r.error)
            if (not ok_seen and len(fail_errors) >= FAIL_FAST_N
                    and len(set(fail_errors)) == 1):
                aborted = True
                for fut in futs:
                    fut.cancel()
                print(
                    "\n" + "#" * 72 + "\n"
                    f"# ABORTING: the first {len(fail_errors)} combinations all failed with the\n"
                    "# IDENTICAL error below. A real convergence problem varies with the knob\n"
                    "# setting; this looks SYSTEMIC instead -- a bad knob/fixed-param name, the\n"
                    "# wrong --circuit/--schx, or the wrong --backend -- and would fail the\n"
                    f"# remaining {len(to_run) - done} combination(s) the exact same way. Fix the\n"
                    "# config and re-run rather than grinding through the rest for this.\n"
                    "#\n"
                    f"# error: {fail_errors[0]}\n"
                    + "#" * 72, file=sys.stderr)
                break

    csv_fh.close()
    if aborted:
        sys.exit(1)
    total = time.time() - t0
    ok = len(sig_files(out_dir))
    print(f"\nDone: {ok}/{len(combos)} files in {total:.0f}s "
          f"({total / max(len(combos), 1) * 1000:.0f} ms/combo)")

    knob_kind = {}
    if args.knob_kind:
        for kv in args.knob_kind.split(","):
            if "=" in kv:
                name, kind = kv.split("=", 1)
                knob_kind[name.strip()] = kind.strip()
    run_post_generation_checks(out_dir, knobs, combos, values_per_knob if not args.random else {},
                                knob_kind=knob_kind)

    # Is the DATASET converged? Every other check detects DIVERGENCE (the solver blew up and said
    # so). This is the only one that can see UNDER-convergence -- the solver stopping short and
    # returning a plausible, wrong waveform that passes every RMS/crest/NaN check we have.
    # Probe at the settings the DATASET WAS ACTUALLY RENDERED WITH -- rung 0 -- not at some
    # hardcoded ideal. An audit that checks different settings than the data was made with is
    # auditing nothing: it happily passed a dataset rendered at 8 iterations because it was
    # probing at 256.
    _rung0 = _rungs(args.backend, args.oversample, ng)[0]
    audit_convergence(out_dir, knobs, combos, args.backend, in_wav, schx, param_map,
                      args.fixed_params, args.speaker,
                      _rung0.get("oversample", args.oversample),
                      _rung0.get("iterations", 8), workers=args.workers)

    _report_oracle_warnings(out_dir)

    if fail_errors:
        # exit 0 here made a chunk with failed combinations look finished: distribute_pull counted it OK and never requeued it, and the
        # run reported success while --combine later refused the dataset (2026-12-24 review)
        print(f"\nFAILED: {len(fail_errors)} of {len(to_run)} combination(s) did not render (first error: {fail_errors[0]}). "
              f"Exiting non-zero; a re-run renders only the missing ones.", file=sys.stderr)
        sys.exit(1)
    print(f"\nPost-process with:  python gen_dataset_from_schx.py --combine {out_dir}")


if __name__ == "__main__":
    main()
