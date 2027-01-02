#!/usr/bin/env python3
"""
Dataset generation → combine → training pipeline.

Streams real-time timestamped output from each step and logs everything
to <dataset-dir>/pipeline.log (or --log).

Steps auto-skip when their outputs already exist; use --force-generate
to wipe and regenerate, or --skip-*/--only-* for manual control.

Example — full boutique dual-channel amp clean pipeline:
    python run_pipeline.py \\
        --workspace ~/work/tmp/amp_clean \\
        --backend livespice \\
        --schx "$HOME/work/parametric-devices/amps/Boutique Dual-Channel Amp Preamp.schx" \\
        --knobs volume,mid,treble,middle,bass,clean_master \\
        --range volume=0.1,0.3,0.5,0.7,0.9 \\
        --range mid=0.0,1.0 \\
        --range treble=0.2,0.4,0.6,0.8 \\
        --range middle=0.2,0.4,0.6,0.8 \\
        --range bass=0.2,0.4,0.6,0.8 \\
        --range clean_master=0.1,0.3,0.5,0.7,0.9 \\
        --fixed-params "Rock=0" \\
        --speaker S1 \\
        --input my_device_excitation.wav \\
        --mmap --epochs 200
"""

import argparse, csv, functools, hashlib, importlib.util, json, math, os, platform, re, shutil, subprocess, sys, time, tomllib
from capture_chain import add_cli_args as _cc_add_cli_args, resolve as _cc_resolve
import cpu_trainer
import release_summary
import train_ledger as tl
from cpu_topology import physical_cpu_count
from datetime import datetime
from pathlib import Path

HERE    = Path(__file__).resolve().parent
PYTHON  = sys.executable
BATCH   = HERE / "gen_dataset_from_schx.py"

# Every fleet config used --target-steps 25000, which via the nominal-450-epoch formula
# implied 52-61 steps/epoch on every grid size; 50 is a round restatement of that.
# param_train.py owns the derivation (it alone knows n_combos AND the val-split
# floor); this constant only seeds the flag forwarded to it.
DEFAULT_STEPS_PER_EPOCH = 50
TRAIN   = HERE / "param_train.py"

from gen_dataset_from_schx import check_oracle, latest_rows

# argparse dests whose config values are filesystem paths (argparse's type=Path is
# only applied to CLI strings, not to set_defaults values, so we convert here).
_CONFIG_PATH_DESTS = {"dataset_dir", "nam_output", "checkpoint_dir", "release_dir",
                      "log", "schx", "input", "resume", "workspace", "pedal_dir", "pnam_train"}


# Where each artifact lands under --workspace. A run produces files from four different
# scripts (gen_dataset_from_schx, param_train, export_checkpoint, the release step); before
# this, each needed its own path flag and NOTHING checked that the five agreed with each
# other. The excitation is here too: it has no default output path at all, which is how a
# measured Mesa RED excitation -- the only copy of its 104-corner sizing measurement -- came
# to be sitting in /tmp on a worker (2026-09-04).
WORKSPACE_LAYOUT = {
    "dataset_dir":    "dataset",
    "checkpoint_dir": "checkpoints",
    "release_dir":    "release",
    "log":            "pipeline.log",
    # nam_output is named after the workspace itself, not a fixed "model.param.nam" --
    # these files get copied out and shared, and four devices' worth of identically-named
    # model.param.nam in a downloads folder is useless.
}


def gate_check_outcome(config, ok: bool, msg: str, require_gate: bool) -> "tuple[str, bool]":
    """Decides the log line and whether to abort for a gate_config.py --verify result. Pure and
    separate from the verify_gate() call itself (tested in test_gate_config.py) so the WARN-vs-
    ABORT decision here is testable without running the rest of main().

    WARN-ONLY is the current default (2026-09-28) -- see docs/implementation-roadmap.md item 3.
    The eventual plan is to refuse by default, the way the removed grid check used to abort;
    --require-gate opts a run into that behavior early without waiting for the default to change.
    """
    if ok:
        return f"gate check: OK -- {msg}", False
    if require_gate:
        return (f"ERROR: gate check failed ({msg}) -- aborting (--require-gate). Run "
                f"`gate_config.py --config {config}`, or drop --require-gate."), True
    return (f"WARNING: gate check: {msg} -- continuing without it (warn-only for now; see "
            f"docs/implementation-roadmap.md item 3). Run `gate_config.py --config {config}` to "
            f"close this, pass --require-gate to abort on it instead, or --skip-gate-check to "
            f"silence this message."), False


# ---------------------------------------------------------------------------
# Fleet mode for STEP 2 (docs/implementation-roadmap.md item 9, config-gate-proposal.md's
# "Should run_pipeline.py decide shard-vs-local" section). --workers/--inventory delegate
# generation to distribute_pull.py's own scheduling instead of running single-machine --
# NOT a second copy of that scheduling logic: host resolution reuses gate_config.py's
# resolve_fleet_hosts/repo_dir_for_host (the same functions its own fleet mode uses, item 8),
# and the config expansion reuses distribute_pull.py's own gen_args_from_config by passing
# --config straight through rather than re-deriving gen_cmd's ~40 flags a second time.
# ---------------------------------------------------------------------------
PIPELINE_FLEET_WORK_ROOT = "~/.cache/parametric-nam/pipeline-fleet"   # ON EACH WORKER -- a
                                                                       # scratch dir separate
                                                                       # from gate_config.py's
                                                                       # own gate-fleet namespace


def fleet_generate_command(config: Path, dataset_dir, hosts: "list[str]",
                           repo_dirs: "dict[str, str]", chunks: "int | None",
                           chunk_size: "int | None",
                           inventory: "Path | None" = None) -> "list[str]":
    """The distribute_pull.py --tool gen_dataset invocation for fleet-mode STEP 2.

    --output is a NAMESPACED REMOTE scratch dir per worker (not tied to this controller's own
    --workspace layout at all -- a worker's home directory, and therefore what `dataset_dir`
    would even mean there, has nothing to do with this run). --collect is the LOCAL
    `dataset_dir` STEP 3 already expects to find results in, unchanged either way generation
    ran. --no-combine keeps combine a single code path (STEP 3, run once, always) regardless
    of whether STEP 2 ran single-machine or fleet. --skip-gate-check: this invocation's own
    gate check (STEP 2's preamble, above) already ran once for this whole pipeline run;
    distribute_pull.py re-checking it a second time would be redundant, not safer.
    """
    worker_flags = []
    for h in hosts:
        worker_flags += ["--worker", f"{h}:{repo_dirs[h]}"]
    cmd = [PYTHON, str(HERE / "distribute_pull.py"), "--tool", "gen_dataset",
           "--config", str(config), "--output", f"{PIPELINE_FLEET_WORK_ROOT}/{config.stem}",
           "--collect", str(dataset_dir), "--no-combine", "--skip-gate-check", *worker_flags]
    if chunks is not None:
        cmd += ["--chunks", str(chunks)]
    if chunk_size is not None:
        cmd += ["--chunk-size", str(chunk_size)]
    if inventory:
        cmd += ["--inventory", str(inventory)]     # per-host user/address/port/key (ssh_target.py)
    return cmd


def apply_workspace(args) -> "list[str]":
    """Fill any unset output path from --workspace. Returns the names it defaulted.

    An explicit flag ALWAYS wins -- a dataset is the one artifact routinely parked on another
    disk (Duke's is 7.99 GB), so --workspace must not make that impossible. This only fills
    Nones, which is also why it runs AFTER the config merge: a path in the config counts as
    explicit, exactly as it does for every other flag.
    """
    if args.workspace is None:
        return []
    ws = args.workspace.expanduser()
    filled = []
    for dest, rel in WORKSPACE_LAYOUT.items():
        if getattr(args, dest, None) is None:
            setattr(args, dest, ws / rel)
            filled.append(dest)
    if getattr(args, "nam_output", None) is None:
        args.nam_output = ws / f"{ws.name}.param.nam"
        filled.append("nam_output")
    return filled


def stale_dataset_reasons(dataset_dir, input_path, ranges) -> "list[str]":
    """Why the dataset in `dataset_dir` is not the one this config would render, from its own config.json: the excitation file's audio
    hash and the knob bounds it was drawn from. `--stages train` (or `combine,train`) used to train on whatever dataset was there: an
    excitation or a [knobs] range edited since the render was silently ignored (2026-12-24 review). Empty when it matches or when the
    dataset records nothing to compare."""
    import hashlib
    import json
    import numpy as np
    d = Path(dataset_dir) / "config.json"
    if not d.is_file():
        return []
    try:
        rec = json.loads(d.read_text())
    except ValueError:
        return []
    reasons = []
    want = (rec.get("input") or {}).get("audio_sha1")
    if want and input_path and Path(input_path).expanduser().is_file():
        import soundfile as sf
        x, _ = sf.read(str(Path(input_path).expanduser()), dtype="float32")
        mono = np.asarray(x if x.ndim == 1 else x.mean(axis=1), dtype=np.float32)
        have = hashlib.sha1(mono.tobytes()).hexdigest()
        if have != want:
            reasons.append(f"the excitation {Path(input_path).name} has changed since the dataset was rendered "
                           f"(audio sha1 {have[:10]} now, {want[:10]} then)")
    from pipeline_config import _parse_knob_list
    rng = _parse_knob_list(ranges)
    for name, b in (rec.get("bounds") or {}).items():
        if name in rng and b and (abs(min(rng[name]) - float(b[0])) > 1e-9 or abs(max(rng[name]) - float(b[1])) > 1e-9):
            reasons.append(f"{name}: the dataset was drawn from {b[0]:g}..{b[1]:g}, the config's range is "
                           f"{min(rng[name]):g}..{max(rng[name]):g}")
    return reasons


def guard_workspace_reuse(args, config_text: "str | None", force: bool) -> None:
    """Refuse to run a DIFFERENT config into an existing workspace.

    A workspace is per-run, so the mistake it has to prevent is aiming a second, different
    run at the first one's directory and overwriting its checkpoints and model. Re-running
    the SAME config is not that -- it is a resume after a crash or an interrupted train, and
    is already handled (generation skips when outputs.npy exists; --force-generate redoes
    it). So the test is the config's own text, not whether the directory is empty: the
    permissive case stays permissive and only the destructive one stops.

    With no --config there is nothing to compare, so nothing is claimed and nothing blocks.
    """
    if args.workspace is None or config_text is None:
        return
    ws = args.workspace.expanduser()
    stamp = ws / "config.toml"
    if stamp.exists() and stamp.read_text() != config_text and not force:
        sys.exit(
            f"ERROR: {ws} already holds a run built from a DIFFERENT config.\n"
            f"  Its {stamp.name} does not match the --config you passed.\n"
            f"  A workspace is per-run: use a new --workspace so the existing run "
            f"survives,\n  or pass --force-workspace to overwrite it in place.")
    # Always (re)stamp, including after --force-workspace. Leaving the old stamp in place
    # would make the workspace claim a config it no longer holds -- and the NEXT run would
    # then compare against the wrong one, so a single --force would silently disarm the
    # guard from that point on.
    ws.mkdir(parents=True, exist_ok=True)
    stamp.write_text(config_text)


def set_input_line(text: str, wav: "Path | str", note: str = "") -> str:
    """Point a config's top-level `input` at `wav`, returning the new config TEXT.

    Shared by scaffold_config.py (which builds a first excitation from the PLACEHOLDER grid)
    and prepare_excitation.py (which re-sizes it once grid_adequacy.py has settled the real
    grid). Only the scaffold used to do this, so the re-size step left the config still
    pointing at the excitation it had just superseded -- silently, since both are valid wavs.
    That is how the Mesa RED config came to carry the comment "`input` is deliberately UNSET
    below. prepare_excitation.py writes it", describing something no code did.

    In-place line splice, not a TOML round-trip: these configs are mostly hand-written
    commentary explaining WHY each value is what it is (see any device config), and
    parse -> dict -> re-serialize would delete all of it. Same reasoning as
    grid_adequacy.write_knobs.

    Handles the key being ABSENT, which scaffold's _replace_line did not -- a config whose
    excitation has not been built yet legitimately has no `input` line at all, and that is
    exactly the config this function is most often called on. It is inserted after `schx`,
    keeping the two paths that define a render adjacent.
    """
    line = f'input      = "{wav}"'
    if note:
        line += f"   # {note}"
    # Replace the key AND any indented comment-continuation lines belonging to it, so a stale
    # multi-line explanation of the previous excitation does not outlive the value.
    pat = re.compile(r"^input[ \t]*=.*\n(?:[ \t]+#.*\n?)*", re.MULTILINE)
    if pat.search(text):
        return pat.sub(lambda _m: line + "\n", text, count=1)
    schx = re.compile(r"^schx[ \t]*=.*\n(?:[ \t]+#.*\n?)*", re.MULTILINE)
    m = schx.search(text)
    if m:
        return text[:m.end()] + line + "\n" + text[m.end():]
    return line + "\n" + text


def load_config(path: Path) -> dict:
    """Load a per-circuit TOML config into a dict keyed by argparse `dest`.

    A config captures a circuit's reusable *recipe* declaratively so the pipeline
    stays generic (one run_pipeline.py, one config file per circuit). CLI flags
    override anything here (config is loaded via set_defaults).

    Scalars map by name (hyphens or underscores both accepted: `crop-len` or
    `crop_len`). Structured tables expand to the flat flags:
      [knobs]      NAME = [v1, v2, ...] -> --knobs NAME,...  + one --range per knob
      [fixed]      NAME = value         -> --fixed-params NAME=value,...
      [defaults]   NAME = value         -> --defaults NAME=value,... (baked-tone default)
      [knob-boost] NAME = mult          -> --knob-boost NAME=mult,... (FiLM gradient
                                           boost for a knob whose audible effect is
                                           small relative to others -- generic over
                                           any knob name, not circuit-specific)
      [knob-kind]  NAME = kind          -> --knob-kind NAME=kind,... (which metric
                                           gen_dataset_from_schx.py's post-generation
                                           sensitivity check uses for this knob, AND
                                           which knobs it holds low while checking an
                                           EQ knob's direction -- see knob_classify.py.
                                           kind is "hi"/"lo"/"mid" (an EQ/tone knob --
                                           checked by per-band spectral power spread,
                                           since RMS is the wrong metric for an EQ knob
                                           once the signal is saturated), "drive" (gain/
                                           distortion), or "rms" (volume/level, also the
                                           default for anything unlisted). The legacy
                                           "tone" value still works as an alias for the
                                           tone-detection path here, but doesn't carry
                                           enough information for
                                           drive-knob detection -- prefer hi/lo/mid/
                                           drive/rms going forward. scaffold_config.py
                                           auto-guesses this table from each knob's name;
                                           always review its guesses by hand)
    `widths = [3, 4, 8]` becomes the "3,4,8" string --widths expects.
    """
    import pipeline_config   # the one loader; this name is kept for existing callers
    return pipeline_config.load(path).to_flat()


def ts():
    return datetime.now().strftime("%H:%M:%S")



def fmt_dur(secs):
    """Human-readable duration, e.g. 2h 38m 1s / 3m 12s / 19s."""
    secs = int(round(secs))
    h, m, s = secs // 3600, (secs % 3600) // 60, secs % 60
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def log(msg, fh):
    line = f"[{ts()}] {msg}\n"
    print(line, end="", flush=True)
    fh.write(line)
    fh.flush()


def section(title, fh):
    bar = "=" * 64
    msg = f"\n{bar}\n[{ts()}] {title}\n{bar}\n"
    print(msg, flush=True)
    fh.write(msg)
    fh.flush()


def stream_lines(cmd, fh):
    """Run cmd, timestamp and tee each output line to stdout and fh, and log the command.
    Returns (exit code, wall-clock seconds). The caller decides what an exit code means."""
    log(f"CMD: {' '.join(str(c) for c in cmd)}", fh)
    fh.write("\n")
    fh.flush()
    _t = time.time()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    for line in proc.stdout:
        out = f"[{ts()}] {line.rstrip(chr(10))}\n"
        print(out, end="", flush=True)
        fh.write(out)
        fh.flush()
    proc.wait()
    return proc.returncode, time.time() - _t


def stream_run(cmd, fh, label):
    """Run cmd as a pipeline step: any nonzero exit aborts the pipeline. Returns the seconds taken."""
    rc, dur = stream_lines(cmd, fh)
    if rc != 0:
        log(f"ERROR: {label} exited with code {rc} — aborting pipeline.", fh)
        sys.exit(rc)
    log(f"{label} finished OK ({fmt_dur(dur)}).", fh)
    return dur


def inhibitor_prefix():
    """Command prefix that keeps the machine awake for the whole pipeline.

    macOS → `caffeinate -i`; Linux → `systemd-inhibit` (when available).
    Returns [] when no inhibitor is available for this platform.
    """
    system = platform.system()
    if system == "Darwin":
        return ["caffeinate", "-i"]
    if system == "Linux":
        exe = shutil.which("systemd-inhibit")
        if exe:
            return [exe,
                    "--what=sleep:idle",
                    "--who=run_pipeline.py",
                    "--why=NAM dataset generation / training",
                    "--mode=block"]
    return []


def self_inhibit(no_inhibit):
    """Re-exec this script once under a sleep inhibitor so a single lock
    covers the entire run — including the idle gap between generation and
    training. A guard env var prevents an infinite re-exec loop; if the
    inhibitor is unavailable or exec fails, we fall through and run normally.
    """
    if no_inhibit or os.environ.get("PIPELINE_INHIBITED"):
        return
    prefix = inhibitor_prefix()
    if not prefix:
        return
    os.environ["PIPELINE_INHIBITED"] = "1"
    argv = prefix + [PYTHON, str(Path(__file__).resolve())] + sys.argv[1:]
    try:
        os.execvp(prefix[0], argv)
    except OSError as e:
        print(f"[warn] could not start sleep inhibitor ({e}); "
              f"running without it.", file=sys.stderr)


# ---------------------------------------------------------------------------
# release folder
# ---------------------------------------------------------------------------

def nam_variant(output, tag):
    """Sibling .param.nam path carrying a tag (mirrors param_train.nam_variant)."""
    name = output.name
    if name.endswith(".param.nam"):
        return output.with_name(f"{name[:-len('.param.nam')]}.{tag}.param.nam")
    return output.with_name(f"{output.stem}_{tag}{output.suffix}")


def acm_file_for(schx):
    """The .acmod the acm backend renders: the path itself when given a .acmod, else the same stem with .acmod."""
    p = Path(schx)
    return p if p.suffix.lower() == ".acmod" else p.with_suffix(".acmod")


def git_rev(path):
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _torch_probe():
    """(python, torch, hip, accelerator) from ONE interpreter launch that imports torch, cached so
    the release's environment block and the training accelerator line share it. Any failure
    reads as "?" / "unknown" rather than stopping the run."""
    code = ("import sys,torch\n"
            "print(sys.version.split()[0]); print(torch.__version__); print(getattr(torch.version,'hip',None))\n"
            "if torch.cuda.is_available():\n"
            "    print(torch.cuda.get_device_name(0))\n"
            "elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():\n"
            "    print('Apple GPU (MPS/Metal)')\n"
            "else:\n"
            "    print('CPU only (no GPU)')\n")
    try:
        r = subprocess.run([PYTHON, "-c", code], capture_output=True, text=True, timeout=120)
        lines = r.stdout.strip().split("\n")
        if r.returncode == 0 and len(lines) >= 4:
            return tuple(lines[:4])
    except Exception:
        pass
    return ("?", "?", "?", "unknown")


def env_info():
    py, tv, hip, _ = _torch_probe()
    return [py, tv, hip]


def hw_info(probe_torch=True):
    """(cpu_model, logical_cores, accelerator) — best-effort, cross-platform
    (Linux /proc/cpuinfo, macOS sysctl; GPU/MPS via the venv's torch)."""
    system = platform.system()
    cpu = platform.processor() or platform.machine() or "unknown"
    try:
        if system == "Linux":
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        elif system == "Darwin":
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                cpu = r.stdout.strip()
    except Exception:
        pass

    if not probe_torch:
        return cpu, physical_cpu_count(), "none (CPU trainer)"

    gpu = _torch_probe()[3]
    return cpu, physical_cpu_count(), gpu


def pnam_accelerator(device):
    """What pnam-train (--trainer cpu, despite the name) trains on. Only --device vulkan uses a GPU; cpu and auto mean
    the CPU. The GPU's name comes from the venv's torch when it can see one: pnam-train does not print it."""
    if device != "vulkan":
        return "none (CPU trainer)"
    name = _torch_probe()[3]
    if "MPS" in name:          # torch's name for the Apple GPU; record_run.py would file the run under mps
        name = "Apple GPU"
    elif name == "unknown" or name.startswith("CPU only"):
        name = "GPU"
    return f"{name} (Vulkan, pnam-train)"


def portable(p) -> str:
    """Rewrite an absolute path into an env-anchored one, so a generated reproduce.sh RUNS.

    They did not. Every archived reproduce.sh baked in the absolute paths of whatever machine made
    it -- `REPO="/home/someuser/work/..."`, `INPUT="/Volumes/DATA/work/sweep120s.wav"` -- so a script
    whose entire purpose is reproducibility could not be run anywhere but the one box that wrote it,
    and in one case pointed at an input file that has since been PURGED for licensing.

    Anchor to the sibling repos and $HOME instead, each overridable, so the script works on any
    machine with the standard layout and on machines without it too.
    """
    s = str(p)
    for base, var in (
        (HERE,                              "${PARAMETRIC_NAM:-$HOME/work/parametric-nam}"),
        (HERE.parent / "parametric-devices", "${PARAMETRIC_DEVICES:-$HOME/work/parametric-devices}"),
        (HERE.parent / "sweep-files",        "${SWEEP_FILES:-$HOME/work/sweep-files}"),
        (HERE.parent / "livespice-cli",      "${LIVESPICE_CLI_REPO:-$HOME/work/livespice-cli}"),
        (Path.home(),                        "$HOME"),
    ):
        b = str(base)
        if s == b:
            return var
        if s.startswith(b + os.sep):
            return var + s[len(b):]
    return s


def trainer_steps_per_epoch(trainer, requested, derived):
    """The --steps-per-epoch value to hand the trainer.

    The C++ CPU trainer (pnam-train) takes its epoch length from this flag directly and does not
    derive it, so it must get the count the pipeline DERIVED (`derived`, from _derive_repeats),
    not the request. Handing it the request ran 50 steps per epoch where 357 were planned.
    param_train.py derives repeats from the request itself, so it keeps the request."""
    if trainer == "cpu" and derived:
        return int(derived)
    return int(round(requested))


def _derive_repeats(steps_per_epoch, n_combos, batch_size, val_split, fh=None):
    """repeats needed to hit `steps_per_epoch`, floored so the val split stays per-combination.

    `steps_per_epoch` may be fractional -- the deprecated --target-steps alias passes
    target_steps/450 unrounded so existing configs derive exactly the repeats they used to.

    Returns (repeats, achieved_steps_per_epoch). The two differ whenever the floor binds, and
    the caller is told -- which is the point. The floor exists because a 5% split over a large
    grid at low repeats holds out well under one item per combination; but it also means the
    request CANNOT be honoured above ~165 combos at the fleet's settings, and until now that
    divergence was silent. Mesa Orange asked for 52 steps/epoch and ran 171, so its SGDR cycles
    were 3.3x longer than --restart-period 50 was calibrated for, and nothing said so.
    """
    exact = steps_per_epoch * batch_size / max(1, n_combos * (1 - val_split))
    repeats = max(1, round(exact))
    floor = max(1, round(1 / val_split)) if val_split > 0 else 1
    if repeats < floor:
        achieved = math.ceil(n_combos * floor * (1 - val_split) / batch_size)
        if fh is not None:
            log(f"  NOTE: --steps-per-epoch {steps_per_epoch} needs repeats "
                f"{repeats}, below the {floor} that keeps the {val_split:g} val split "
                f"per-combination. Holding repeats={floor}: ACHIEVED {achieved} steps/epoch, "
                f"{achieved/steps_per_epoch:.1f}x the request (so an SGDR cycle is that much "
                f"longer than --restart-period implies).", fh)
        return floor, achieved
    return repeats, math.ceil(n_combos * repeats * (1 - val_split) / batch_size)


def _toml_scalar(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v))   # a TOML basic string (paths and text)


def config_only_settings(args, repeats=None) -> str:
    """The config-only settings this run used, as a config.toml. A run made without a config file
    still needs these to reproduce, and their flags are gone, so reproduce.sh points at this file.
    `repeats` is the DERIVED value (see main), which is what the run trained with."""
    import pipeline_config
    lines, tables = [], []
    for key in sorted(pipeline_config.CONFIG_ONLY):
        if key == "input_level_dbu":
            continue   # no code reads it, and a run never set it from the command line
        v = repeats if (key == "repeats" and repeats is not None) else getattr(args, key, None)
        if v is None:
            continue
        if key in ("defaults", "knob_boost"):
            # kept as 'name=value,...' text for the flags; written back as a table
            entries = []
            for item in str(v).split(","):
                if "=" in item:
                    name, val = item.split("=", 1)
                    try:
                        val = float(val)
                    except ValueError:
                        val = val.strip()
                    entries.append(f"{json.dumps(name.strip())} = {_toml_scalar(val)}")
            if entries:
                tables.append((key.replace("_", "-"), entries))
            continue
        lines.append(f"{key.replace('_', '-')} = {_toml_scalar(v)}")
    out = ["# Settings a run made without a config file used (they have no command-line flag).",
           "# reproduce.sh reads this file. Written by run_pipeline.py."] + lines
    for name, entries in tables:
        out += ["", f"[{name}]"] + entries
    return "\n".join(out) + "\n"


def reproduce_command(args, repeats=None, have_config=False):
    """Reconstruct a one-shot run_pipeline.py command from parsed args.

    PREFERS --config. When the run was driven by a config.toml (copied into the release
    beside this script), the reproduce command just points at that copy instead of
    re-expanding it into flags. Re-expansion is where this script silently stopped
    reproducing anything: `--target-steps` had no branch here at all, so it was dropped,
    and `--repeats` emitted args.repeats -- the raw CLI default of 1 -- rather than the
    value DERIVED from target-steps. Mesa Orange's published bundle records `--repeats 1`
    for a run that actually trained at 20, and the config's own comment warns that
    repeats=1 on a small grid gives 1-2 gradient steps per epoch and a false plateau.

    `repeats` is the DERIVED value from main(); falls back to args.repeats only when a
    caller has none to give.
    """
    trainer = getattr(args, "trainer", "cpu")
    # --workspace is mandatory; it may have come from the command line, so always repeat it.
    ws = getattr(args, "workspace", None)
    workspace = [f'    --workspace      "{portable(ws)}"'] if ws is not None else []
    if have_config:
        # The config sits next to this script in the release; $0 makes it location-independent.
        # --trainer is always written: the default is cpu, and a reproduce script must not depend on it.
        extra = [f'    --trainer        {trainer}']
        return " \\\n".join([
            'HIP_VISIBLE_DEVICES=0 "$PY" run_pipeline.py',
            '    --config         "$(cd "$(dirname "$0")" && pwd)/config.toml"',
            *workspace,
            f'    --dataset-dir    "{portable(args.dataset_dir)}"',
            f'    --nam-output     "{portable(args.nam_output)}"',
            f'    --checkpoint-dir "{portable(args.checkpoint_dir)}"',
            *extra,
        ])
    c = ['HIP_VISIBLE_DEVICES=0 "$PY" run_pipeline.py \\',
         # the settings that are config-only (no flag) travel in this file, written beside this script
         '    --config         "$(cd "$(dirname "$0")" && pwd)/reproduce.config.toml" \\',
         f'    --dataset-dir    "{portable(args.dataset_dir)}" \\',
         f'    --nam-output     "{portable(args.nam_output)}" \\',
         f'    --checkpoint-dir "{portable(args.checkpoint_dir)}" \\',
         f'    --backend {args.backend} \\']
    c += [line + ' \\' for line in workspace]
    c.append(f'    --trainer {trainer} \\')
    if trainer == "cpu" and getattr(args, "pnam_train", None):
        c.append(f'    --pnam-train "{portable(args.pnam_train)}" \\')
    if args.schx:          c.append(f'    --schx "{portable(args.schx)}" \\')
    # QUOTED: knob names routinely contain spaces ("OR Gain", "Or Master"), so an
    # unquoted list makes bash split one flag into five. Every published bundle with a
    # spaced knob name carries this broken line; the --range lines below were already quoted.
    if args.oversample != "2": c.append(f'    --oversample {args.oversample} \\')
    if getattr(args, "iterations", 256) != 256: c.append(f'    --iterations {args.iterations} \\')
    if getattr(args, "acm_run", None): c.append(f'    --acm-run "{portable(args.acm_run)}" \\')
    if args.knobs:         c.append(f'    --knobs "{args.knobs}" \\')
    if args.random:        c.append(f'    --random {args.random} \\')
    if args.random:        c.append(f'    --edge-fraction {getattr(args, "edge_fraction", 0.0) or 0.0:g} \\')
    for r in (args.ranges or []):  c.append(f'    --range "{r}" \\')
    for b in (args.bounds or []):  c.append(f'    --bounds "{b}" \\')
    for g in (args.gang or []):    c.append(f'    --gang "{g}" \\')
    for s in (args.steps or []):   c.append(f'    --steps "{s}" \\')
    if args.fixed_params:  c.append(f'    --fixed-params "{args.fixed_params}" \\')
    if args.input:         c.append(f'    --input "{portable(args.input)}" \\')
    if args.widths:        c.append(f'    --widths {args.widths} \\')
    if not args.mmap:      c.append('    --no-mmap \\')
    if per_tier_clip_on(args):    c.append('    --per-tier-clip \\')
    elif multi_tier(args):        c.append('    --no-per-tier-clip \\')  # an explicit opt-out
    if getattr(args, "no_miopen", False): c.append('    --no-miopen \\')
    epochs_part = f'--epochs {args.epochs}'
    if args.epochs == 0:
        # restart-mult and restart-max-period are config-only now: the generated config carries them
        epochs_part += f' --restart-period {args.restart_period}'
    if getattr(args, "target_steps", 0):
        c.append(f'    --target-steps {args.target_steps} \\')
    # repeats is config-only now: the generated config carries the derived value
    c.append(f'    {epochs_part} '
             f'--crop-len {args.crop_len} --batch-size {args.batch_size} --lr {args.lr}')
    return "\n".join(c)


def run_post_train_checks(release_dir, fh) -> int:
    """post_train_checks.py on the release folder; its output goes to the console and the pipeline log."""
    if not any(Path(release_dir).glob("*.param.nam")):
        log("post-training checks skipped: the release folder has no model", fh)
        return 0
    log("post-training checks (gates, then the circuit comparison; --no-checks skips them) ...", fh)
    proc = subprocess.Popen([PYTHON, str(HERE / "post_train_checks.py"), "--release-dir", str(release_dir)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        log("    " + line.rstrip(), fh)
    return proc.wait()


def build_release(args, fh, timings=None, repeats=None):
    """Assemble a durable release folder next to the model: the best-full and
    best-lite .param.nam files, the schematic, the full ESR history, dataset
    params, a provenance manifest (with per-step timing + hardware), and a
    replication script."""
    nam_out = args.nam_output
    stem = nam_out.name[:-len(".param.nam")] if nam_out.name.endswith(".param.nam") else nam_out.stem
    release_dir = args.release_dir or (nam_out.parent / f"{stem}_release")
    release_dir.mkdir(parents=True, exist_ok=True)
    section("RELEASE — assembling durable folder", fh)
    log(f"Release folder: {release_dir}", fh)

    # --- copy model files (every per-tier export, plus the composite, primary) ---
    # Glob rather than a hardcoded ("best_full", "best_lite") tuple -- that
    # silently dropped any middle tier (e.g. "best_w5") for 3+-width slimmable
    # models, even though param_train.py exports one .param.nam per tier
    # regardless of tier count. nam_out.stem strips only the LAST suffix
    # (".nam"), so match by prefix instead of relying on Path.stem twice.
    # ".optimal" (param_train.py's live composite export, updated whenever any
    # tier improves) is a separate pattern, not "best_*" -- included here too so
    # the release folder doesn't miss an artifact already sitting in checkpoint_dir.
    prefix = nam_out.name[:-len(".param.nam")] if nam_out.name.endswith(".param.nam") else nam_out.stem
    for pat in (f"{prefix}.best_*.param.nam", f"{prefix}.optimal.param.nam"):
        for src in sorted(nam_out.parent.glob(pat)):
            shutil.copy2(src, release_dir / src.name)
            log(f"  + {src.name}", fh)
    if nam_out.exists():
        shutil.copy2(nam_out, release_dir / nam_out.name)

    # --- schematic, metrics, dataset params ---
    if args.schx and args.schx.exists():
        shutil.copy2(args.schx, release_dir / args.schx.name)
        log(f"  + {args.schx.name}", fh)
        cmj = acm_file_for(args.schx)
        if args.backend == "acm" and cmj.exists() and cmj.name != args.schx.name:   # the circuit file the acm backend renders; without it the bundle cannot be reproduced
            shutil.copy2(cmj, release_dir / cmj.name)
            log(f"  + {cmj.name}", fh)
    metrics = args.checkpoint_dir / "metrics.csv"
    if metrics.exists():
        shutil.copy2(metrics, release_dir / "metrics.csv")
    for src in sorted(args.checkpoint_dir.glob("per_combo_esr_w*.csv")):
        shutil.copy2(src, release_dir / src.name)
    for fn in ("config.json", "params.csv"):
        src = args.dataset_dir / fn
        if src.exists():
            shutil.copy2(src, release_dir / f"dataset_{fn}")

    # --- parse ESRs from metrics.csv ---
    # Columns are val_esr_<wlabel> per tier, in ascending-width order (see param_train.py's
    # tier_labels()/wlabel) -- e.g. val_esr_lite,val_esr_w5,val_esr_full for widths [3,5,8], or
    # just val_esr_w5,val_esr_w8 for widths [5,8] (no "lite"/"full" alias when a tier isn't the
    # historical 3ch/8ch endpoint). Checkpoint files/dict keys still use the positional lite/full
    # role names for back-compat regardless of what the column is called -- first tier is always
    # "lite", last is always "full", middles keep their literal width label -- so the CSV column
    # (display) and the file-role suffix (nam_variant tag) can differ and must be matched by
    # POSITION, not by hardcoding "val_esr_full"/"val_esr_lite" (that only ever matched a [3,*,8]
    # run and KeyError'd on anything else, e.g. the stiff amp head's [5,8] run this was found on).
    tiers = []  # list of (role_suffix, display_label, best_row)
    final = None
    if metrics.exists():
        rows = list(csv.DictReader(open(metrics)))
        if rows:
            final = rows[-1]
            esr_cols = [c for c in rows[0].keys() if c.startswith("val_esr_")]
            for i, col in enumerate(esr_cols):
                disp = col[len("val_esr_"):]
                if len(esr_cols) == 1:
                    role = "full"
                elif i == 0:
                    role = "lite"
                elif i == len(esr_cols) - 1:
                    role = "full"
                else:
                    role = disp
                best = min(rows, key=lambda r: float(r[col]))
                tiers.append((role, disp, best))

    def esr_row(label, fname, disp, row):
        if row is None:
            return f"| `{fname}` | — | — | not produced |"
        return f"| `{fname}` | {row['epoch']} | {float(row[f'val_esr_{disp}']):.4f} | {label} |"

    esr_lines = [
        "| File | Epoch | ESR | Notes |",
        "|------|------:|----:|-------|",
    ]
    for role, disp, best in tiers:
        note = "ship this" if role == "full" else f"{disp}-optimal"
        esr_lines.append(esr_row(note, nam_variant(nam_out, f"best_{role}").name, disp, best))
    esr_table = "\n".join(esr_lines) if tiers else "(metrics.csv not found)"

    # --- timing + hardware ---
    def _tline(label, key):
        if timings and key in timings:
            return f"- {label}: {fmt_dur(timings[key])}"
        return f"- {label}: (skipped or cached — not re-run this pass)"
    timing_md = "\n".join([
        _tline("Generate dataset", "generate"),
        _tline("Combine", "combine"),
        _tline("Train (this pass)", "train"),
    ])
    # Training time across every segment of this model (stops and resumes included).
    _segs = tl.load_segments(Path(args.workspace))
    if not _segs and timings and "train" in timings:
        _segs = [{"seconds": timings["train"], "exit": 0, "accelerator": "unknown"}]
    timing_md += "\n" + "\n".join(tl.manifest_lines(_segs, fmt_dur))
    if timings:
        timing_md += f"\n- **Total (timed steps)**: {fmt_dur(sum(timings.values()))}"
    cpu_path = getattr(args, "trainer", "cpu") == "cpu"
    cpu, cores, gpu = hw_info(probe_torch=not cpu_path)

    # --- provenance ---
    if cpu_path:
        on_gpu = getattr(args, "device", None) == "vulkan"
        if on_gpu:
            gpu = pnam_accelerator(args.device)
        env_line = (f"- Python {platform.python_version()}; training by {cpu_trainer.BINARY} "
                    f"(C++, {'Vulkan GPU' if on_gpu else 'CPU'}), PyTorch not used for training")
        skipped_md = "\n\n## Not produced by the CPU trainer path\n" + "\n".join(f"- {s}" for s in cpu_trainer.SKIPPED_STEPS)
    else:
        py, tv, hip = env_info()
        env_line = f"- Python {py}, PyTorch {tv} (HIP {hip})"
        skipped_md = ""
    repo_rev = git_rev(HERE)
    schx_repo_rev = git_rev(args.schx.parent) if args.schx and args.schx.suffix.lower() != ".acmod" else None
    acm_file = acm_file_for(args.schx) if args.schx else None
    acm_sha = (hashlib.sha256(acm_file.read_bytes()).hexdigest()
               if args.backend == "acm" and acm_file is not None and acm_file.exists() else None)
    circuit_line = (f"- Circuit file: `{acm_file.name}` sha256 `{acm_sha}`"
                    + ("" if args.schx.suffix.lower() == ".acmod" else " (from the schematic's .acmod)")
                    if acm_sha else "")
    knob_spec = args.knobs or "(none)"
    ranges = "; ".join(args.ranges or []) or (args.values or "(default)")
    if not tiers:
        best_line = "(metrics.csv not found)"
    else:
        parts = [f"best-{disp} ESR {float(row[f'val_esr_{disp}']):.4f} @ ep{row['epoch']}"
                 for _role, disp, row in tiers]
        best_line = "; ".join(parts)

    widths_desc = args.widths or "8"   # both trainers' default

    renderer_line = ""
    try:
        _rj = json.loads((args.dataset_dir / "config.json").read_text()).get("renderer") or {}
        if _rj.get("name") and _rj.get("name") != "cpp":
            renderer_line = f"\n- Renderer: {_rj.get('name')} {_rj.get('version')} (profile {_rj.get('profile') or 'n/a'})"
            if _rj.get("name") == "acm":
                renderer_line += f", circuit file `{args.schx.with_suffix('.acmod').name}`"
            _o = _rj.get("esr_vs_oracle")
            if _o:
                _cab = (f", after a {_o['cabinet_hz']:g} Hz cabinet low-pass {_o['esr_cabinet_median']:.2e}"
                        if _o.get("esr_cabinet_median") is not None and _o.get("cabinet_hz") else "")
                renderer_line += (f"\n- Checked against {_o['oracle']} ({_o['oracle_version']}): ESR median {_o['esr_median']:.2e}{_cab} "
                                  f"({_o['n']} combinations, {_o['seconds']:g} s)")
    except Exception:
        pass
    manifest = f"""# {(args.circuit or stem)} — parametric NAM run manifest

Auto-generated by run_pipeline.py. Provenance + parameters to replicate this model.

## Models (one SlimmableContainer, widths [{widths_desc}])
{esr_table}

Full per-epoch ESR history: `metrics.csv`.

## Timing (this run)
{timing_md}

## Hardware
- CPU: {cpu} ({cores} logical cores)
- Accelerator: {gpu}

## Environment
{env_line}
- Repo `parametric-nam` @ {repo_rev}
- Schematic repo @ {schx_repo_rev or '(none)'}
- Schematic: `{args.schx.name if args.schx and args.schx.suffix.lower() != ".acmod" else '(none: circuit file only)' if args.schx else '(cpp backend)'}`
{circuit_line}{renderer_line}
- Input: `{args.input}`

## Dataset
- Backend: {args.backend}   Circuit: {args.circuit or (args.schx.stem if args.schx else '?')}
- Knobs: {knob_spec}
- Values/ranges: {ranges}
- Fixed params: {args.fixed_params or '(none)'}
- Speaker: {args.speaker or '(none)'}

## Training
- slimmable ({args.widths or '8'}ch), FiLM conditioning
- epochs {args.epochs}, repeats {args.repeats}, crop_len {args.crop_len}, batch {args.batch_size}, lr {args.lr}, seed {args.seed}
- {best_line}{skipped_md}

## Replicate
Run `./reproduce.sh`.
"""
    (release_dir / "MANIFEST.md").write_text(manifest)

    have_config = False
    if getattr(args, "config", None) and Path(args.config).exists():
        try:
            shutil.copy(str(args.config), str(release_dir / "config.toml"))
            have_config = True
            log(f"  + config.toml (from {args.config})", fh)
        except Exception as e:
            log(f"  WARNING: could not copy config.toml ({e}); "
                f"reproduce.sh will fall back to expanded flags", fh)

    if not have_config:
        (release_dir / "reproduce.config.toml").write_text(config_only_settings(args, repeats))
        log("  + reproduce.config.toml (config-only settings this run used)", fh)

    repro = f"""#!/usr/bin/env bash
# Replicate this model (generate dataset + train). Auto-generated.
set -euo pipefail
REPO="${{PARAMETRIC_NAM:-$HOME/work/parametric-nam}}"
PY="$REPO/.venv/bin/python"
cd "$REPO"

{reproduce_command(args, repeats=repeats, have_config=have_config)}
"""
    # The config belongs IN the dated bundle, not at device level. A device dir holds ONE
    # config.toml but many runs (marshall-jcm800-2203-preamp: 6), so it can describe at most
    # one of them and is silently wrong for the rest. Copied here it is frozen with the models
    # it produced -- and reproduce.sh then POINTS at it rather than re-expanding it, which is
    # what used to lose --target-steps.
    repro_path = release_dir / "reproduce.sh"
    repro_path.write_text(repro)
    repro_path.chmod(0o755)
    release_summary.write(release_dir)          # post_train_checks.py rewrites it once CHECKS.md exists

    log(f"Release folder ready: {release_dir}", fh)
    return release_dir


# ---------------------------------------------------------------------------
# missing-combination gate
# ---------------------------------------------------------------------------

def check_missing_combinations(dataset_dir: Path, fh, allow_missing: bool) -> None:
    """Stop the pipeline if any requested combination failed to generate.

    A SPICE convergence failure isn't just "one fewer training example" -- it can
    indicate a real problem with the circuit or with how well the solver's
    settings cover the parameter space (see the reverse-linear-drive pedal case: two failures at
    Dist=0.6, a non-boundary value, turned out to be a fixable convergence gap in
    the ngspice BJT model, not incidental flakiness). It's also load-bearing for
    correctness: ParamDataset indexes outputs.npy by each sample's position in the
    sorted list of successes, so a gap changes what every later index refers to.
    Default is to stop and require a human to look, via --allow-missing-combos.
    """
    config_path, params_path = dataset_dir / "config.json", dataset_dir / "params.csv"
    if not config_path.exists() or not params_path.exists():
        return  # nothing generated yet under this path (e.g. fresh --skip-generate)
    expected = json.loads(config_path.read_text()).get("combination_count")
    if expected is None:
        return
    with open(params_path, newline="") as f:
        # Latest row per idx: params.csv is append-only, so a combination that failed and was
        # then re-rendered successfully has BOTH rows -- see latest_rows().
        rows = latest_rows(list(csv.DictReader(f)))
    failed = [r for r in rows if r.get("ok") != "1"]
    if len(rows) - len(failed) >= expected and not failed:
        return
    skip_cols = {"idx", "dsp_load", "proc_time", "rms", "peak", "ok", "error"}
    lines = [f"{len(failed)} of {expected} combinations failed to generate "
             f"(only {len(rows) - len(failed)} succeeded):"]
    for r in failed:
        knobs = ", ".join(f"{k}={v}" for k, v in r.items() if k not in skip_cols)
        # r.get, not r['idx'] -- a malformed/headerless params.csv (gen_dataset_from_schx.py now repairs
        # this case in place, but defend here too) makes every dict key garbage instead of raising
        # cleanly; report what's missing rather than crashing on it.
        lines.append(f"  idx={r.get('idx', '?')}  {knobs}  -> {r.get('error', '?')}")
    body = "\n".join(lines)
    if allow_missing:
        log(f"WARNING: proceeding with missing combinations (--allow-missing-combos):\n{body}", fh)
    else:
        log(f"ERROR: {body}\n"
            "A SPICE convergence failure can indicate a real circuit/solver issue -- "
            "investigate before training on an incomplete grid. Pass --allow-missing-combos "
            "to proceed anyway once you've confirmed it's expected.", fh)
        sys.exit(1)


def _check_display_metadata(config_path):
    """Refuse a [titles] or [display-order] table that cannot be written, before training starts.
    Whether each name is a control of the model is only known once the model exists, so that is
    checked when the titles are written (after training)."""
    import pipeline_config
    import display_metadata
    cfg = pipeline_config.load(config_path)
    display_metadata.validate_titles(cfg.titles)
    display_metadata.validate_display_order(cfg.display_order)


def _apply_display_metadata(args, fh):
    """Write the device config's [titles] and [display-order] into every .nam this run wrote
    (the output and its variants). See display_metadata.py."""
    import pipeline_config
    import display_metadata
    cfg = pipeline_config.load(args.config)
    if not cfg.titles and not cfg.display_order:
        return
    for nam in display_metadata.nams_for_output(args.nam_output):
        summary = display_metadata.apply_to_nam(nam, cfg.titles, cfg.display_order)
        log(f"  + display metadata in {nam.name}: {summary['titled']} titles, "
            f"{summary['ordered']} display-order entries, in {summary['lists']} parameter list(s)", fh)


def multi_tier(args):
    """True when --widths names more than one tier (a slimmable container)."""
    widths = getattr(args, "widths", None)
    return bool(widths) and len([w for w in str(widths).split(",") if w.strip()]) > 1


def per_tier_clip_on(args):
    """Whether the trainer gets --per-tier-clip: the explicit setting (command line or config) if
    there is one, otherwise on for a multi-tier run. See --per-tier-clip's help for why."""
    explicit = getattr(args, "per_tier_clip", None)
    return bool(explicit) if explicit is not None else multi_tier(args)


def cpu_lr_gamma(args, epochs):
    """The cpu trainer's per-epoch decay. An explicit --lr-gamma wins. Otherwise the rate falls to 1/100 of --lr at the
    LAST epoch, whatever the epoch count: a fixed gamma with a longer run spends most of it at a rate too small to learn
    (0.993 over 3000 epochs ended at ESR 0.54-0.69 where cosine reached 0.023-0.035, 2026-12-28). --recipe legacy keeps
    its fixed 0.993."""
    if args.lr_gamma is not None:
        return args.lr_gamma
    if getattr(args, "recipe", None) == "legacy":
        return 0.993
    return round(0.01 ** (1.0 / int(epochs)), 6)


def recipe_epochs(recipe, epochs, derived_spe, epochs_explicit):
    """2027-01 and later are a budget of epochs x steps_per_epoch steps. A large grid forces more steps per epoch than it asks for
    (the val split needs them), so it gets proportionally fewer epochs: the same total, over the whole cosine."""
    r = RECIPES.get(recipe) or {}
    want = r.get("steps_per_epoch")
    if not want or epochs_explicit or not derived_spe or derived_spe <= want:
        return epochs
    return math.ceil(r["epochs"] * want / derived_spe)


def build_train_cmd(args, dataset_dir, epochs, steps_per_epoch_arg):
    """The training invocation: param_train.py, or pnam-train (--trainer cpu), which takes the same option names;
    main() has already refused the options it lacks. Pulled out of main() so the
    flag-forwarding logic (easy to silently break when adding a new pipeline flag -- see the
    --amp comment below for a real incident) is directly testable without running an actual
    dataset-gen + train pipeline."""
    cpu = getattr(args, "trainer", "cpu") == "cpu"
    head = [args.pnam_train_bin] if cpu else [PYTHON, TRAIN]
    # The cpu trainer has one schedule: exponential decay per epoch (no cycles, no restarts). The
    # torch trainer still uses cosine-with-restarts until its own phase lands.
    schedule = (["--lr-gamma", cpu_lr_gamma(args, epochs)] if cpu else
                ["--restart-period", args.restart_period,
                 "--restart-mult", args.restart_mult,
                 "--restart-decay", args.restart_decay])
    train_cmd = [
        *head,
        "--dataset",         dataset_dir,
        "--output",          args.nam_output,
        "--checkpoint-dir",  args.checkpoint_dir,
        "--epochs",          epochs,    # derived from target-steps unless explicit
        *schedule,
        "--batch-size",      args.batch_size,
        "--lr",              args.lr,
        "--crop-len",        args.crop_len,
        # repeats is NOT passed: param_train.py derives it from --steps-per-epoch, because it
        # is the only component that knows both n_combos and the val-split floor. Deriving it
        # here too is what made the two disagree (handed 6, trained at 20). An EXPLICIT
        # --repeats is still forwarded, below.
        "--steps-per-epoch", steps_per_epoch_arg,
        "--mrstft-weight",   args.mrstft_weight,
        "--val-split",       args.val_split,
        "--val-passes",      args.val_passes,
        "--device",          args.device,
        "--seed",            args.seed,
    ]
    if getattr(args, "repeats_explicit", False) and args.repeats:
        train_cmd += ["--repeats", args.repeats]   # explicit override wins over the derivation
    # Only when explicitly passed -- omitting it lets param_train.py apply its own default
    # cap and its own auto-disable rule, which is the single source of truth. `0` is a
    # meaningful explicit value (opt out), so test against None, not truthiness.
    if not cpu and getattr(args, "restart_max_period", None) is not None:
        train_cmd += ["--restart-max-period", args.restart_max_period]
    # Same pass-through rule, and for a sharper reason: param_train.py chooses BETWEEN these
    # two rules based on whether the cap is active, so forwarding either unconditionally
    # (as --stale-cycles was until 2026-09-16) overrides that choice and reinstates the rule
    # that would have stopped 14 of 41 real runs early.
    if getattr(args, "stale_cycles", None) is not None:
        train_cmd += ["--stale-cycles", args.stale_cycles]
    if getattr(args, "stale_epochs", None) is not None:
        train_cmd += ["--stale-epochs", args.stale_epochs]
    if args.widths:              train_cmd += ["--widths", args.widths]
    # Only when asked for, so a pnam-train built before these options still runs the default recipe.
    if getattr(args, "optimizer", None):                train_cmd += ["--optimizer", args.optimizer]
    if getattr(args, "weight_decay", None) is not None: train_cmd += ["--weight-decay", args.weight_decay]
    if not args.mmap:             train_cmd.append("--no-mmap")
    if args.resume:              train_cmd += ["--resume", args.resume]
    # ALWAYS forward --amp explicitly. The old `if args.amp != "off"` guard assumed
    # param_train.py's own default matches "off" when the flag is omitted -- it doesn't
    # (param_train.py --amp also defaults to "fp16"), so a caller's explicit --amp off
    # request silently fell through to fp16 instead, with nothing reporting the mismatch.
    # See the 2026-07-31 boutique-amp incident: this crashed training with an MPS/GradScaler
    # TypeError that --amp off was specifically meant to avoid.
    train_cmd += ["--amp", args.amp]
    if args.init_from:           train_cmd += ["--init-from", args.init_from]
    # cpu trainer only: write a measured `loudness` (output RMS at all knobs 0.5 on the reference clip) instead of the -18.0 placeholder.
    # Forwarded only to builds that have the option; an older binary keeps the placeholder (set_loudness.py patches those afterwards).
    _lref = HERE / "reference" / "loudness_reference.wav"
    if cpu and _lref.exists() and cpu_trainer.supports_option(args.pnam_train_bin, "--loudness-ref"):
        train_cmd += ["--loudness-ref", str(_lref)]
    if args.knob_boost:          train_cmd += ["--knob-boost", args.knob_boost]
    if per_tier_clip_on(args):   train_cmd.append("--per-tier-clip")
    if getattr(args, "no_miopen", False): train_cmd.append("--no-miopen")
    if args.clip_norm != 1.0:    train_cmd += ["--clip-norm", args.clip_norm]
    # Divergence guard: off unless rollback_factor > 0 (a config key). Forwarded whole, so a config that sets a
    # sub-option (rollback_patience, ...) without the factor is not silently half-applied: they only matter with it.
    # getattr: tests build args as a bare namespace; absent means off.
    if (getattr(args, "rollback_factor", 0.0) or 0.0) > 0:
        train_cmd += ["--rollback-factor", str(args.rollback_factor),
                      "--rollback-lr-scale", str(getattr(args, "rollback_lr_scale", 0.5)),
                      "--rollback-every", str(getattr(args, "rollback_every", 25)),
                      "--rollback-patience", str(getattr(args, "rollback_patience", 1)),
                      "--max-rollbacks", str(getattr(args, "max_rollbacks", 5))]
        if getattr(args, "rollback_lr_recover", 0):
            train_cmd += ["--rollback-lr-recover", str(args.rollback_lr_recover)]
    # Guard extras that only pnam-train has (main() refuses them for --trainer torch); each is forwarded only when set.
    _owner = {"stress_val_combos": "stress_val_windows", "stress_factor": "stress_val_windows",
              "learn_fraction": "learn_failures", "export_gate_keep": "export_gate_factor",
              "best_gate_scan_every": "best_gate_factor", "best_gate_max_watch": "best_gate_factor", "watch_combos": "best_gate_factor",
              "best_gate_warmup": "best_gate_factor", "best_gate_give_up": "best_gate_factor", "best_gate_lr_relax": "best_gate_factor",
              "plateau_arm_epoch": "plateau_gain"}
    for key, flag in CPU_GUARD_EXTRAS:
        v = getattr(args, key, None)
        if v and (key not in _owner or getattr(args, _owner[key], None)):
            train_cmd += [flag] if v is True else [flag, str(v)]
    # cpu trainer only: stop when the best ESR gains less than this fraction over the plateau window (pnam-train
    # 7d05414 and later). An older binary has no such option: it is not forwarded and the run goes the full epochs.
    _pg = getattr(args, "plateau_gain", 0) or 0
    if cpu and _pg > 0:
        _bin = getattr(args, "pnam_train_bin", None)
        if _bin and cpu_trainer.supports_option(_bin, "--plateau-gain"):
            train_cmd += ["--plateau-gain", str(_pg)]
        else:
            print(f"note: this pnam-train has no --plateau-gain; plateau_gain = {_pg} is not applied (the run goes the full epochs)")
    if args.spectral_norm:       train_cmd.append("--spectral-norm")
    if args.lora_rank:           train_cmd += ["--lora-rank", str(args.lora_rank)]
    # getattr: tests build args as a bare namespace; absent means off, same as 0.
    if getattr(args, "cond_hidden", None) is not None:
        train_cmd += ["--cond-hidden", str(args.cond_hidden)]
    # An older pnam-train has no --optimizer: it runs its own AdamW, and says so here rather than refusing the run.
    if cpu and "--optimizer" in train_cmd and not cpu_trainer.supports_option(args.pnam_train_bin, "--optimizer"):
        for flag in ("--optimizer", "--weight-decay"):
            if flag in train_cmd:
                i = train_cmd.index(flag)
                del train_cmd[i:i + 2]
        print("note: this pnam-train has no --optimizer; it trains with AdamW (rebuild nam-trainer for the recipe's Adam)")
    return train_cmd


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

# Divergence-guard options of the cpu trainer with no param_train.py counterpart: (config key, pnam-train flag). A
# companion value (the stress combination count, the factor, the learned-crop share, the snapshot count) is forwarded
# only with the option it belongs to, so a stray value is not silently half-applied.
CPU_GUARD_EXTRAS = (
    ("stress_val_windows", "--stress-val-windows"), ("stress_val_combos", "--stress-val-combos"),
    ("stress_factor", "--stress-factor"), ("step_skip_factor", "--step-skip-factor"),
    ("rollback_spike_steps", "--rollback-spike-steps"), ("snapshot_calm_epochs", "--snapshot-calm-epochs"),
    ("snapshot_keep", "--snapshot-keep"), ("learn_failures", "--learn-failures"),
    ("learn_fraction", "--learn-fraction"), ("trace_weights", "--trace-weights"),
    ("rollback_reset_epochs", "--rollback-reset-epochs"), ("export_gate_factor", "--export-gate-factor"),
    ("export_gate_keep", "--export-gate-keep"), ("best_gate_factor", "--best-gate-factor"),
    ("best_gate_scan_every", "--best-gate-scan-every"), ("best_gate_max_watch", "--best-gate-max-watch"),
    ("watch_combos", "--watch-combos"), ("best_gate_warmup", "--best-gate-warmup"),
    ("best_gate_give_up", "--best-gate-give-up"), ("best_gate_lr_relax", "--best-gate-lr-relax"),
    ("gate_energy_floor", "--gate-energy-floor"), ("plateau_arm_epoch", "--plateau-arm-epoch"),
)

# Named training recipes: defaults that sit between the parser's own defaults and a config. A config, and then a
# command-line flag, still override every value. "2026-12" is what the December retrains established
# (docs/runaway-failures-2026-12.md) and is the default for every run, with or without a config. "legacy" is the
# behaviour before it (every guard off, lr 3e-4, 100 epochs, edge-fraction 0, oversample 2), kept as an explicit
# `recipe = "legacy"` for comparisons; older bundles' reproduce.sh now train with the new recipe unless their config says
# so (decided 2026-12-22: exact re-training of old runs is not a goal). steps-per-epoch is not part of a
# recipe: it is derived from the grid. The guard and gate values are pnam-train options; a --trainer torch run drops the
# ones it does not have instead of refusing them, unless a config or flag set them explicitly.
RECIPES = {
    "legacy": {},
    "2026-12": {
        # schedule: 1e-3 decaying to 1e-5 over 800 epochs (lr_gamma is derived from epochs), ended early by the plateau stop
        "epochs": 800, "lr": 1e-3, "batch_size": 64, "crop_len": 48000, "plateau_gain": 0.025,
        # dataset: a fifth of the random draws on the knob bounds; the oversample measured against a 32x reference
        "edge_fraction": 0.2, "oversample": "auto",
        # divergence guard
        "rollback_factor": 5.0, "rollback_every": 5, "max_rollbacks": 10,
        # a single bad validation epoch does not trigger a rollback (3 in a row do), and each learning-rate cut is undone after
        # 10 calm epochs: before 2026-12-23 one-epoch spikes cost a permanent x0.5 each (Joyo ran at 27% of its schedule)
        "rollback_patience": 3, "rollback_lr_recover": 10,
        "stress_val_windows": 8, "stress_val_combos": 32, "stress_factor": 5, "step_skip_factor": 20,
        "snapshot_calm_epochs": 2, "snapshot_keep": 3, "learn_failures": 32, "learn_fraction": 0.1,
        # gates: a best must keep watched combinations in bounds, and the export must pass the per-combination gate
        "export_gate_factor": 20, "export_gate_keep": 8,
        "best_gate_factor": 20, "best_gate_scan_every": 25, "best_gate_max_watch": 64, "best_gate_warmup": 100,
        "best_gate_give_up": 50, "best_gate_lr_relax": 4, "gate_energy_floor": 0.01,
    },
}
# 2027-01 (2026-12-28): the guards and gates of 2026-12 with the training settings of docs/level-policy-findings.md. Cosine
# to zero (lr_gamma 0) over 3000 epochs x 27 steps, Adam at the same decay as before. The plateau stop is off: it would end a
# cosine run before the rate has come down. Not compared head to head with 2026-12; `recipe = "2026-12"` still selects it.
RECIPES["2027-01"] = {**RECIPES["2026-12"], "epochs": 3000, "lr": 3e-4, "lr_gamma": 0.0, "batch_size": 32, "crop_len": 24000,
                      "steps_per_epoch": 27, "optimizer": "adam", "weight_decay": 1e-5, "plateau_gain": 0}
# 2027-02 (2026-12-31): 2027-01 with three times the training steps. Across several amps, 3x lowered the median per-setting
# ESR by about a third to a half for three times the training time (docs/scripts.md). Longer than 3x has not been compared.
RECIPES["2027-02"] = {**RECIPES["2027-01"], "epochs": 9000}
# 2027-03 (2027-01-02): 2027-02 with twice the training steps, six times 2027-01's. Continuing finished 3x models further
# lowered their error again by half or more (docs/training-length.md); one single 6x run has not been compared with that.
RECIPES["2027-03"] = {**RECIPES["2027-02"], "epochs": 18000}
DEFAULT_RECIPE = "2027-03"   # used when the config has no `recipe` key, and when there is no config


# Defaults for the settings that are config-only (their command-line flags were removed; see
# docs/pipeline-flags-review.md). Each equals the default the flag had, so a run that sets nothing
# behaves exactly as it did. A config value overrides these.
CONFIG_ONLY_DEFAULTS = {
    "val_split": 0.05, "val_passes": 4, "clip_norm": 1.0, "lora_rank": 0, "mrstft_weight": 0.1,
    "rollback_factor": 0.0, "rollback_lr_scale": 0.5, "rollback_every": 25, "rollback_patience": 1,
    "rollback_lr_recover": 0, "max_rollbacks": 5,
    "stress_val_windows": 0, "stress_val_combos": 0, "stress_factor": 0, "step_skip_factor": 0,
    "rollback_spike_steps": 0, "snapshot_calm_epochs": 0, "snapshot_keep": 0, "learn_failures": 0,
    "learn_fraction": 0, "trace_weights": False, "rollback_reset_epochs": 0, "export_gate_factor": 0, "export_gate_keep": 0,
    "best_gate_factor": 0, "best_gate_scan_every": 0, "best_gate_max_watch": 0, "watch_combos": None,
    "best_gate_warmup": 0, "best_gate_give_up": 0, "best_gate_lr_relax": 0, "gate_energy_floor": 0, "plateau_arm_epoch": 0,
    "plateau_gain": 0, "recipe": None, "allow_raw_input": False,
    "repeats": 1, "restart_decay": 0.97, "restart_max_period": None, "restart_mult": 2,
    "stale_cycles": None, "stale_epochs": None, "speaker": None, "defaults": None, "knob_boost": None,
    "nfb_comp": None, "ot_damp": "47k", "ot_snub": "10n", "koren": False, "newton_check": "fail",
    "trust_region": 0.0, "max_crest": 50.0, "method": "", "trunc_target": None, "start_rung": 0,
    "oracle_check": 0, "acm_tables": None, "acm_lead_in": None, "acm_emitted_lib": None,
    "no_anchors": False, "edge_fraction": 0.0, "values": None, "input_upsample": 0, "accept_changed_settings": False,
    "amp": "off", "circuit": None,
    "transient_margin": 1.0, "transient_peak": None, "skip_transient_check": False,
    "allow_missing_combos": False,
}


def reject_removed_flags(argv):
    """Refuse a command-line flag that was removed, with what to use instead. Before argparse, so
    the user gets the replacement rather than 'unrecognized arguments'."""
    import pipeline_config
    for tok in argv:
        flag = tok.split("=", 1)[0]
        if flag in pipeline_config.REMOVED_FLAGS:
            sys.exit(f"run_pipeline.py: {flag} was removed: {pipeline_config.REMOVED_FLAGS[flag]}")


def raw_input_problem(args):
    """Why this run's `input` must not be rendered as it is, or None. The training input must be an excitation built by
    prepare_excitation.py or build_excitation.py (they write <stem>.recipe.json beside it): a raw sweep or DI has no
    measured sizing, no input cap, and none of the hard-attack bursts or white-noise staircase, which is how the
    December 2026 runaways got into models (docs/runaway-failures-2026-12.md). `allow_raw_input = true` overrides."""
    inp = getattr(args, "input", None)
    if not inp or getattr(args, "allow_raw_input", False):
        return None
    sidecar = Path(inp).with_suffix(".recipe.json")
    if sidecar.exists():
        return None
    return (f"input {inp} has no {sidecar.name} beside it, so it is a raw signal, not a training excitation. Build one "
            f"first: python prepare_excitation.py --backend <backend> --config <config.toml> --sweep-file {inp} "
            f"--output <device>_excitation.wav (or scaffold_config.py --all-in-one), and set `input` to it. "
            f"To render the raw file anyway, set allow_raw_input = true in the config.")


def build_parser():
    """The command-line parser. Shared with pipeline_config.py, which takes its set of valid
    config keys from this parser, so a key the pipeline accepts is always a key a config can set."""
    ap = argparse.ArgumentParser(
        description="Generate dataset, combine, and train a parametric NAM model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- pipeline control ---
    g = ap.add_argument_group("pipeline")
    g.add_argument("--config",         type=Path, default=None,
                   help="TOML per-circuit config (knobs/ranges/fixed/schx/input/widths/"
                        "hyperparams). CLI flags override it. See "
                        "parametric-nam-models/<category>/<device-id>/config.toml.")
    g.add_argument("--workspace",      type=Path, default=None,
                   help="MANDATORY (on the CLI or in --config): the ONE directory holding "
                        "everything this run produces, so nothing a run produces has no "
                        "default home (see WORKSPACE_LAYOUT) -- the gap that once lost the "
                        "only copy of a measured excitation's sizing to /tmp. A workspace is "
                        "PER RUN, not per circuit: point a second run at a second directory "
                        "and the first stays intact. Any of --dataset-dir/--checkpoint-dir/"
                        "--nam-output/--release-dir/--log still wins over the layout "
                        "individually, so you can put the dataset on a different disk.")
    # These three may come from --config OR the CLI; validated after parsing.
    g.add_argument("--dataset-dir",    type=Path, default=None,
                   help="Dataset directory (generation output / training input)")
    g.add_argument("--nam-output",     type=Path, default=None,
                   help="Output .param.nam path")
    g.add_argument("--checkpoint-dir", type=Path, default=None,
                   help="Directory for epoch checkpoints and metrics.csv")
    g.add_argument("--log",            type=Path, default=None,
                   help="Log file (default: <dataset-dir>/pipeline.log)")
    g.add_argument("--force-workspace", action="store_true",
                   help="allow reusing a --workspace that holds a run from a different "
                        "config, overwriting it")
    g.add_argument("--force-generate", action="store_true",
                   help="Re-run generation even if outputs.npy already exists")
    g.add_argument("--stages", default="generate,combine,train,release", metavar="STAGES",
                   help="which stages to run, comma-separated: generate, combine, train, release. "
                        "Default: all four. Replaces --skip-generate/--skip-combine/--skip-train/"
                        "--release-only/--no-release (rejected with the new form).")
    g.add_argument("--release-dir",    type=Path, default=None,
                   help="Durable release folder (default: <nam-output>_release)")
    g.add_argument("--no-checks",      action="store_true",
                   help="Do not run post_train_checks.py (gates and circuit comparison) after the release stage")
    g.add_argument("--no-inhibit", "--no-caffeinate", dest="no_inhibit",
                   action="store_true",
                   help="Don't hold a sleep inhibitor for the run "
                        "(caffeinate on macOS, systemd-inhibit on Linux; "
                        "inhibiting is on by default)")

    # --- generation (gen_dataset_from_schx.py) ---
    g = ap.add_argument_group("generation")
    g.add_argument("--backend",      choices=["cpp", "livespice", "acm", "ngspice", "ngspice-deck"], default="livespice")
    g.add_argument("--conv",         default="",
                   help="ngspice: device-model convergence/fidelity overrides key=val,... "
                        "(diode_cjo/diode_tt/bjt_*/jfet_*/tmax/klu; e.g. bjt_vaf=102.207,"
                        "bjt_rb=173.312 for a real datasheet-fitted transistor). Forwarded to "
                        "gen_dataset_from_schx.py -- see its own --conv help.")
    g.add_argument("--schx",         type=Path, help="Path to .schx (livespice, ngspice, acm; acm also: .acmod, or .cir/.asc with its .acmod; optional "
                   "metadata-only for ngspice-deck -- see gen_dataset_from_schx.py's --schx help)")
    g.add_argument("--gear-make",    default="", help="Gear manufacturer, written into the exported .nam's metadata "
                   "(forwarded to gen_dataset_from_schx.py; falls back to the circuit name).")
    g.add_argument("--gear-model",   default="", help="Gear model name, written into the exported .nam's metadata "
                   "(forwarded to gen_dataset_from_schx.py; falls back to the circuit name).")
    g.add_argument("--gear-type",    default="", help="Kind of gear, written into the exported .nam's metadata -- "
                   "'pedal', 'amp', 'amp_cab', 'preamp'. Forwarded to gen_dataset_from_schx.py, which "
                   "defaults to 'amp' when it is empty, so set it for every pedal (config: gear_type = \"pedal\").")
    g.add_argument("--pedal-dir",    type=Path,
                   help="ngspice-deck: directory containing --module, added to sys.path. Same "
                        "convention as render_ngspice_deck.py --backend ngspice-deck, "
                        "so a device's hand-written deck fix (e.g. the Boss OD-3's rail impedance) "
                        "lives in one module every caller shares.")
    g.add_argument("--module",       help="ngspice-deck: module exposing build_deck/KNOB_NAMES, "
                        "e.g. gen_boss_od3_ngspice")
    g.add_argument("--probe-node",   default="OUT",
                   help="ngspice-deck: node/tap to render and measure (default: %(default)s)")
    g.add_argument("--maxstep",      type=float, default=3e-6,
                   help="ngspice-deck: initial max internal solver step (default: %(default)s). "
                        "Equivalent of --oversample for this backend -- see "
                        "gen_dataset_from_schx.py --maxstep help.")
    g.add_argument("--knobs",        help="Comma-separated knob names")
    g.add_argument("--input",        type=Path, help="Input sweep WAV")
    g.add_argument("--workers",      type=int,  default=physical_cpu_count(),
                   help="parallel renders; defaults to the PHYSICAL core count, the same default as gen_dataset_from_schx.py (not the SMT/logical count)")
    g.add_argument("--range",        action="append", metavar="KNOB=v1,v2,...",
                   dest="ranges",    help="Per-knob value list (repeatable)")
    g.add_argument("--iterations",   type=int, default=256,
                   help="livespice Newton iteration cap for every retry rung (default 256). Forwarded to "
                        "gen_dataset_from_schx.py --iterations; settable per device as `iterations` in a config.")
    g.add_argument("--acm-run", type=Path, default=None, dest="acm_run", metavar="PATH",
                   help="acm: the acm_run-compatible renderer (default: $ACM_RUN, then acm_run on PATH). Forwarded to gen_dataset_from_schx.py "
                        "--acm-run and exported as $ACM_RUN for the coverage and sizing steps; settable per device as `acm_run` in a config.")
    g.add_argument("--oversample",   type=str, default="2",
                   help="oversampling factor, or 'auto' to measure the truncation-error-minimizing "
                        "value per circuit (ngspice and livespice both supported -- see "
                        "gen_dataset_from_schx.py --oversample auto). Default 2; high-gain amps need more "
                        "for stability, e.g. the stiff amp head's Lead full circuit = 32.")
    g.add_argument("--random",       type=int, metavar="N",
                   help="N random combinations instead of a grid (for high knob counts)")
    g.add_argument("--bounds",       action="append", metavar="KNOB=lo,hi",
                   dest="bounds", help="Per-knob sample range under --random (repeatable)")
    _cc_add_cli_args(g)
    g.add_argument("--gang",         action="append", metavar="KNOB=Name1,Name2,...")
    g.add_argument("--steps",        action="append", metavar="KNOB=N")
    g.add_argument("--fixed-params", help="Fixed k=v,... for every combination")
    g.add_argument("--knob-kind", default=None,
                   help="NAME=kind,... (kind: 'tone' or 'level') -- which metric the "
                        "post-generation knob-sensitivity check uses. From [knob-kind] in "
                        "--config; see load_config()'s own docstring.")
    g.add_argument("--timeout-mult", type=float, default=1.0,
                   help="Scale gen_dataset_from_schx.py's auto-computed per-combination timeout "
                        "(default: %(default)s). Some circuits have a genuine, reproducible "
                        "solver slowdown at specific corners (e.g. the stiff amp head's family at low "
                        "Lead Pre, ~20-40x slower without ever actually diverging) -- set this "
                        "per-circuit via `timeout-mult = N` in --config once measured, rather "
                        "than discovering it from a failed run and re-running with the flag. "
                        "Forwarded to gen_dataset_from_schx.py.")

    # --- training (param_train.py) ---
    g = ap.add_argument_group("training")
    g.add_argument("--epochs",         type=int,   default=100,
                   help="Training epochs, or 0 = open-ended (run until touch <ckpt>/STOP)")
    g.add_argument("--restart-period", type=int,   default=50,
                   help="Open-ended SGDR restart period in epochs (--trainer torch only; the cpu "
                        "trainer uses --lr-gamma)")
    g.add_argument("--lr-gamma", type=float, default=None,
                   help="cpu trainer: exponential learning-rate decay per epoch (lr *= gamma). Default: the rate reaches "
                        "1/100 of --lr at the last epoch (0.99426 for 800 epochs); --recipe legacy uses 0.993. Set it to "
                        "resume a run with a different --epochs.")
    g.add_argument("--batch-size",     type=int,   default=16)
    g.add_argument("--lr",             type=float, default=3e-4)
    g.add_argument("--optimizer",      choices=["adamw", "adam"], default=None,
                   help="Trainer's optimizer (default: its own, AdamW). adam adds the weight decay to the gradient.")
    g.add_argument("--weight-decay",   type=float, default=None, help="Trainer's weight decay (default: its own, 1e-5)")
    g.add_argument("--crop-len",       type=int,   default=44100)
    g.add_argument("--widths",         type=str,   default=None,
                   help="Slimmable channel widths, e.g. '3,4,8' (default 4,8)")
    g.add_argument("--mmap",           action="store_true", default=True,
                   help="Memory-map the training dataset (default on -- see param_train.py --help). "
                        "Use --no-mmap to force a full RAM load instead.")
    g.add_argument("--no-mmap",        action="store_false", dest="mmap")
    g.add_argument("--resume",         type=Path,  default=None)
    g.add_argument("--device",         default="auto")
    g.add_argument("--steps-per-epoch", type=int, default=DEFAULT_STEPS_PER_EPOCH,
                   help="Gradient steps per epoch; `repeats` is DERIVED to hit it. This is what "
                        "actually needs to be held constant across grids of different sizes, "
                        "because with SGDR it sets the length of a restart cycle "
                        "(steps/cycle = this × --restart-period). Default %(default)s — not a new "
                        "number: every config in the fleet used --target-steps 25000, which through "
                        "its nominal-450-epoch formula implied 52-61 steps/epoch on every grid. "
                        "0 = off (use --repeats).")
    g.add_argument("--target-steps",   type=int, default=0,
                   help="DEPRECATED alias for --steps-per-epoch; converted as "
                        "target_steps/450. It was never a budget in open-ended mode (epochs=0 has "
                        "no horizon), so the 'total steps' it named did not exist -- it reached "
                        "`repeats` through an invented 450-epoch schedule. What it really set was "
                        "steps/epoch. Kept so existing configs behave identically.")
    # The input-headroom step is gone (the transient-coverage gate inside generation tests the same thing at the
    # grid's corners and stops the run). Its two flags are still accepted so old commands and configs keep working.
    g.add_argument("--release-on-hold", action="store_true",
                   help="build the release folder even when the training report says HOLD (a failed export gate, a non-finite "
                        "loss, ...). By default a HOLD run is not packaged.")
    g.add_argument("--skip-gate-check", action="store_true",
                   help="don't check for a gate_config.py sidecar at all (see docs/config-gate-"
                        "proposal.md, docs/implementation-roadmap.md item 3). Default is WARN "
                        "and continue when the sidecar is missing or stale -- this flag silences "
                        "that message entirely, e.g. for a backend/config gate_config.py cannot "
                        "meaningfully gate.")
    g.add_argument("--require-gate", action="store_true",
                   help="ABORT instead of warning when gate_config.py's sidecar is missing or "
                        "stale. Opt-in for now (2026-09-28) -- warn-only is the default while "
                        "the gate is adopted; this is expected to become the default later, per "
                        "docs/implementation-roadmap.md item 3. Run `gate_config.py --config "
                        "<config>` to produce a current sidecar.")
    g.add_argument("--fleet-workers", metavar="host1,host2,...",
                   help="fleet mode (docs/implementation-roadmap.md item 9): STEP 2 dataset "
                        "generation dispatches via distribute_pull.py across these hosts "
                        "instead of rendering single-machine. Requires --config (this reuses "
                        "distribute_pull.py's own --config expansion, not a second copy of "
                        "it). NOT --workers -- that flag already means this pipeline's own "
                        "single-machine render concurrency (--workers N, forwarded to "
                        "gen_dataset_from_schx.py). Mirrors gate_config.py's --workers flag in "
                        "spirit (a plain host list); --fleet-workers wins if both this and "
                        "--inventory are given.")
    g.add_argument("--inventory", nargs="?", const="__DEFAULT__", default=None, metavar="PATH",
                   help="fleet mode: use every host fleet_inventory.py's --probe-hosts wrote "
                        "here instead of an explicit --workers list. PATH is optional -- a "
                        "bare --inventory means fleet_inventory.py's own default "
                        "(~/.config/parametric-nam/fleet.toml). See --workers.")
    g.add_argument("--fleet-chunks", type=int, default=None, metavar="N",
                   help="fleet mode: distribute_pull.py's own --chunks (default: its own "
                        "default, 64). See docs/scripts.md's distribute_pull.py section for "
                        "picking a value coprime with your knob-axis sizes.")
    g.add_argument("--fleet-chunk-size", type=int, default=None, metavar="N",
                   help="fleet mode: distribute_pull.py's own --chunk-size (per-item dispatch "
                        "when 1 -- see per-item-sharding-proposal.md). Default: the legacy "
                        "--chunks-based path, unchanged, same as distribute_pull.py itself.")
    g.add_argument("--seed",           type=int,   default=42)
    g.add_argument("--trainer",        choices=["torch", "cpu"], default="cpu",
                   help="cpu (default): pnam-train, the standalone C++ CPU trainer. It writes .ckpt checkpoints and "
                        "writes no per-combination ESR. A run it cannot do is refused before anything starts, and "
                        "is never handed to torch automatically. Despite the name it trains on the GPU with --device vulkan. "
                        "torch: param_train.py, needed for --device mps/cuda, --no-miopen, --amp, widths over 32, "
                        "and .pt checkpoints. "
                        "Settable as `trainer` in a config.")
    g.add_argument("--pnam-train",     type=Path, default=None, metavar="PATH",
                   help="cpu trainer: the pnam-train binary (default: $PNAM_TRAIN, then pnam-train on PATH); "
                        "settable as `pnam_train` in a config.")
    g.add_argument("--no-miopen",      action="store_true",
                   help="ROCm only: train without MIOpen convolutions (see param_train.py --help). "
                        "Forwarded to param_train.py.")
    g.add_argument("--per-tier-clip",  action=argparse.BooleanOptionalAction, default=None,
                   help="Slimmable only: clip_grad_norm_ each tier's own parameters "
                        "separately instead of one joint call over every tier combined. "
                        "Default: on when --widths names more than one tier, off for one tier "
                        "(where the two are the same). Joint clipping lets one tier's gradient "
                        "norm set the others' step size: it froze a full tier for the rest of a "
                        "run and was part of a narrower tier's runaway (docs/known-issues.md). "
                        "--no-per-tier-clip restores the joint clip of NAM's own "
                        "PackedLightningModule. Forwarded to the trainer.")
    g.add_argument("--init-from",      type=Path,  default=None,
                   help="Weights-only warm start from a previous run's best.pt (fresh "
                        "optimizer/schedule/bests). Forwarded to param_train.py.")
    g.add_argument("--spectral-norm",  action="store_true",
                   help="Lipschitz-bound every A2Layer's conv/mixin/l1x1 -- see "
                        "internal engineering notes ('A2'). Default off. "
                        "Forwarded to param_train.py.")
    g.add_argument("--cond-hidden",    type=int,   default=None,
                   help="Hidden units of the knob-conditioning encoder MLP placed before every FiLM "
                        "layer. Default: 8 for 3+ knobs, off (0) below that; 0 forces it off. Exports as "
                        "parametric schema_version 3, which the NAM core reads from 0a998e2 on. Forwarded "
                        "to param_train.py; also settable as `cond-hidden = N` in --config.")

    # Load --config (if any) into defaults BEFORE parsing, so CLI flags override it.
    _pre = argparse.ArgumentParser(add_help=False)
    ap.set_defaults(**CONFIG_ONLY_DEFAULTS)
    ap._config_keys = set()   # the keys the config file set (main() uses them to tell explicit values)
    _pre.add_argument("--config", type=Path)
    _cfg_ns, _ = _pre.parse_known_args()
    flat = {}
    if _cfg_ns.config is not None:
        if not _cfg_ns.config.exists():
            ap.error(f"--config not found: {_cfg_ns.config}")
        flat = load_config(_cfg_ns.config)
    recipe = flat.get("recipe") or DEFAULT_RECIPE
    if recipe not in RECIPES:
        ap.error(f"recipe {recipe!r} is not one of {', '.join(sorted(RECIPES))}")
    ap.set_defaults(**RECIPES[recipe], recipe=recipe)
    ap._recipe_keys = set(RECIPES[recipe])
    ap.set_defaults(**flat)
    ap._config_keys = set(flat)

    return ap


def _register_run_record(args, log_path, state):
    """Record this training run in docs/run-log (record_run.py) when the process exits, whether or not it finished.
    Never raises: a recording problem must not cost a training run."""
    import atexit
    if os.environ.get("PNAM_NO_RUN_RECORD"):   # the test suite sets this; so can a user who does not want a log
        return

    def _record():
        try:
            import record_run
            kind = "finetune" if getattr(args, "init_from", None) else ("resume" if getattr(args, "resume", False) else "fresh")
            record_run.main(["--checkpoint-dir", str(args.checkpoint_dir), "--dataset-dir", str(args.dataset_dir),
                             "--log", str(log_path), "--kind", kind,
                             "--status", "finished" if state.get("done") else "stopped-or-failed"])
        except BaseException as e:   # includes SystemExit from argparse
            print(f"note: run record not written ({e})", file=sys.stderr)
    atexit.register(_record)


_run_state = {}


def main():
    reject_removed_flags(sys.argv[1:])
    ap = build_parser()
    args = ap.parse_args()
    # Bound unconditionally so every downstream reader has a value. It is REASSIGNED below
    # when target-steps derives it; without this initialiser the derived value is unbound on
    # paths that skip that branch (--release-only, target-steps unset), and build_release
    # would have to guess -- which is how reproduce.sh came to record args.repeats (the CLI
    # default of 1) for runs that actually trained at 20.
    repeats = args.repeats

    # LoRA training is disabled -- see param_train.py's gate and the README status note.
    # Checked here too so a pipeline run fails immediately instead of after dataset work.
    if getattr(args, 'lora_rank', 0) and os.environ.get('PARAMETRIC_NAM_ALLOW_LORA') != '1':
        sys.exit("--lora-rank is disabled: LoRA has not paid off on shipped ESR (see the "
                 "README's 'LoRA-style knob conditioning' status note). Prefer widening a "
                 "tier. Set PARAMETRIC_NAM_ALLOW_LORA=1 to override for an ablation.")

    if getattr(args, "trainer", "cpu") == "cpu":
        # The cpu trainer has no restart cycles. Open-ended runs (--epochs 0) exist only to drive
        # the SGDR schedule, and the restart-only settings would be silently ignored, so refuse them.
        if args.epochs == 0:
            ap.error("--epochs 0 (open-ended) needs the restart schedule, which the cpu trainer no "
                     "longer has. Give a fixed --epochs, or use --trainer torch.")
        restart_keys = {"restart_period", "restart_mult", "restart_decay", "restart_max_period"}
        cli_restart = {k for k in restart_keys
                       if any(a == "--" + k.replace("_", "-") or a.startswith("--" + k.replace("_", "-") + "=")
                              for a in sys.argv[1:])}
        config_restart = restart_keys & set(getattr(ap, "_config_keys", set()))
        if cli_restart or config_restart:
            names = sorted(cli_restart | config_restart)
            ap.error(f"{', '.join(n.replace('_', '-') for n in names)}: the cpu trainer uses exponential "
                     f"decay (--lr-gamma). Remove these settings, or use --trainer torch.")

    # --stages picks the stages to run. The pipeline below reads its skip flags, derived here.
    stages = {x.strip() for x in args.stages.split(",") if x.strip()}
    unknown = stages - {"generate", "combine", "train", "release"}
    if unknown:
        ap.error(f"--stages: unknown stage(s) {sorted(unknown)}; choose from generate, combine, train, release")
    args.skip_generate = "generate" not in stages
    args.skip_combine = "combine" not in stages
    args.skip_train = "train" not in stages
    args.no_release = "release" not in stages
    if not args.skip_generate:
        _raw = raw_input_problem(args)
        if _raw:
            ap.error(_raw)

    # Did the USER pass --epochs / --repeats on the command line, or did they merely come from the
    # config's defaults? target-steps derives both, but an explicit flag must always win over a
    # derivation -- otherwise you cannot override it, and a silently-ignored flag is worse than none.
    _cli = set(sys.argv[1:])
    args.epochs_explicit  = any(a == "--epochs"  or a.startswith("--epochs=")  for a in _cli)
    args.repeats_explicit = "repeats" in ap._config_keys   # --repeats is config-only now
    args.trainer_explicit = any(a == "--trainer" or a.startswith("--trainer=") for a in _cli)

    # Everything the CPU trainer cannot do is refused here, before any dataset work.
    if args.trainer not in ("torch", "cpu"):   # argparse does not check a value that came from the config
        ap.error(f"trainer must be torch or cpu, not {args.trainer!r}")
    if args.trainer == "torch":
        # cpu-only values that came from the recipe (not from the config or a flag) are dropped, not refused
        for k in ({k for k, _f in CPU_GUARD_EXTRAS} | {"plateau_gain"}) & getattr(ap, "_recipe_keys", set()):
            if k not in ap._config_keys:
                setattr(args, k, CONFIG_ONLY_DEFAULTS.get(k, 0))
        _cpu_only = [k for k, _f in CPU_GUARD_EXTRAS if getattr(args, k, None)]
        if getattr(args, "plateau_gain", 0):
            _cpu_only.append("plateau_gain")
        if _cpu_only:
            ap.error("these config keys exist only for the cpu trainer (pnam-train), and param_train.py (--trainer torch) "
                     "does not have them: " + ", ".join(_cpu_only))
    if args.trainer == "cpu" and not args.skip_train:
        refused = cpu_trainer.unsupported_options(args)
        if refused:
            ap.error("the cpu trainer (pnam-train) cannot do this run:\n  " + "\n  ".join(refused)
                     + "\nThere is no automatic fallback. To train with param_train.py instead, "
                       "pass --trainer torch.")
        try:
            args.pnam_train_bin = cpu_trainer.find_binary(args.pnam_train)
        except ValueError as e:
            ap.error(str(e))


    # --workspace is MANDATORY (2026-09-10) -- not enforced via argparse's own required=True,
    # which checks presence in argv and would reject a workspace set via --config even though
    # config values count as explicit everywhere else in this file (see _CONFIG_PATH_DESTS).
    # This runs before apply_workspace() so the error names the actual missing flag rather
    # than cascading into "missing --dataset-dir/--nam-output/--checkpoint-dir" below.
    if args.workspace is None:
        ap.error("missing required --workspace (set on the CLI or in --config) -- every run "
                 "must land in one directory holding its dataset/checkpoints/release/log, so "
                 "nothing (e.g. a measured excitation's sizing) ends up parked in a scratch "
                 "location and lost")

    # --workspace fills whatever the CLI and config between them left unset, so it runs
    # before the required-args check and cannot mask an explicit path.
    _filled = apply_workspace(args)
    if args.config:
        _check_display_metadata(args.config)
    guard_workspace_reuse(args, args.config.read_text() if args.config else None,
                          args.force_workspace)
    if _filled:
        print(f"workspace {args.workspace}: "
              + ", ".join("--" + f.replace("_", "-") for f in sorted(_filled)))

    # dataset-dir/nam-output/checkpoint-dir are required but may arrive via --config.
    _missing = [n for n in ("dataset_dir", "nam_output", "checkpoint_dir")
                if getattr(args, n) is None]
    if _missing:
        ap.error("missing required " + ", ".join("--" + m.replace("_", "-") for m in _missing)
                 + " (set on the CLI, in --config, or via --workspace)")

    # Keep the machine awake for the whole pipeline (may run for hours).
    # Re-execs under caffeinate / systemd-inhibit before any work begins.
    self_inhibit(args.no_inhibit)

    dataset_dir  = args.dataset_dir
    outputs_npy  = dataset_dir / "outputs.npy"
    sig_dir      = dataset_dir / "sig"
    log_path     = args.log or (dataset_dir / "pipeline.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "a") as fh:
        t0 = time.time()
        header = (f"\n{'#'*64}\n"
                  f"Pipeline started {datetime.now().isoformat()}\n"
                  f"Dataset : {dataset_dir}\n"
                  f"NAM out : {args.nam_output}\n"
                  f"Ckpt dir: {args.checkpoint_dir}\n"
                  f"{'#'*64}\n")
        print(header, flush=True)
        fh.write(header)
        fh.flush()

        timings = {}  # step -> wall seconds (absent = skipped)

        # ------------------------------------------------------------------
        # Step 2: Generate
        # ------------------------------------------------------------------
        run_generate = not args.skip_generate
        verify_reuse = False
        if args.skip_generate and not args.accept_changed_settings:
            _stale = stale_dataset_reasons(dataset_dir, args.input, args.ranges)
            if _stale:
                sys.exit("ERROR: the dataset in " + str(dataset_dir) + " is not the one this config describes:\n  - "
                         + "\n  - ".join(_stale) + "\n  Re-render it (--stages generate,...), or pass --accept-changed-settings "
                         "to train on it anyway.")
        if run_generate and not args.force_generate:
            if outputs_npy.exists() and not sig_dir.exists():
                log("SKIP generate: outputs.npy exists and no sig/ dir found. "
                    "Use --force-generate to redo.", fh)
                run_generate = False
                verify_reuse = not args.accept_changed_settings and (dataset_dir / "config.json").exists()

        # ------------------------------------------------------------------
        # Gate check: has gate_config.py verified this circuit/grid/excitation recently?
        #
        # WARN-ONLY for now (2026-09-28) -- see docs/implementation-roadmap.md item 3. The
        # eventual plan is to REFUSE by default the way the removed grid check used to abort;
        # today this only warns, so existing invocations that never adopted gate_config.py keep
        # working unchanged. --require-gate opts a run into the future behavior early.
        # Local import: gate_config.py itself imports FROM this module (load_config, git_rev),
        # so importing it at module load time here would be circular.
        # ------------------------------------------------------------------
        if run_generate and args.config and not args.skip_gate_check:
            from gate_config import verify_gate
            try:
                ok, gate_msg = verify_gate(args.config)
            except Exception as e:   # never let the gate check itself crash a render
                ok, gate_msg = False, f"gate check raised {type(e).__name__}: {e}"
            line, abort = gate_check_outcome(args.config, ok, gate_msg, args.require_gate)
            log(line, fh)
            if abort:
                sys.exit(2)

        # Oracle check: generation needs it,
        # and all are about to start if run_generate is still true here. Check before
        # any of them, not after the first render fails deep into one -- confirmed
        # that's a raw subprocess FileNotFoundError with no useful message otherwise.
        if run_generate:
            if args.backend == "acm" and getattr(args, "acm_run", None):
                os.environ["ACM_RUN"] = str(args.acm_run)   # the coverage and sizing steps find the renderer the same way
                import gen_dataset_from_schx as _gen
                _gen.ACM_RUN = args.acm_run                 # and check_oracle below, which reads the module's own copy
            if args.backend == "acm" and getattr(args, "acm_emitted_lib", None):
                os.environ["ACM_EMITTED_LIB"] = str(args.acm_emitted_lib)   # the coverage and sizing probes load the same tables
            check_oracle(args.backend)

        # NOTE: the transient/saturation-coverage check (check_transient_coverage.py) is NOT a
        # separate step here -- it already runs automatically inside gen_dataset_from_schx.py's
        # own STEP 2 generation (gated by --skip-transient-check/--transient-peak/
        # --transient-margin, all forwarded below), so adding another call here would just run it
        # twice. See gen_dataset_from_schx.py's own transient-check block for the real gate.

        if run_generate or verify_reuse:
            section("STEP 1 / 3 — Dataset Generation", fh)

            if (args.fleet_workers or args.inventory) and not verify_reuse:
                # Fleet mode (docs/implementation-roadmap.md item 9): delegate to
                # distribute_pull.py's own scheduling instead of the ~40-flag single-machine
                # gen_cmd below. Requires --config -- this reuses distribute_pull.py's own
                # --config expansion (gen_args_from_config), not a second copy of gen_cmd.
                if not args.config:
                    log("ERROR: --fleet-workers/--inventory needs --config -- fleet-mode "
                        "generation dispatches via distribute_pull.py --config, which has no "
                        "equivalent for hand-typed flags here. Pass --config, or drop the "
                        "fleet flags to render single-machine.", fh)
                    sys.exit(2)
                from gate_config import resolve_fleet_hosts, fleet_context
                hosts = resolve_fleet_hosts(args.fleet_workers, args.inventory)
                # configure=False: this process runs no ssh itself, it only builds the command
                fleet = fleet_context(hosts, args.inventory, configure=False)
                repo_dirs = fleet["repo_dirs"]
                log(f"fleet mode: dispatching generation across {', '.join(hosts)} via "
                    f"distribute_pull.py (see PIPELINE_FLEET_WORK_ROOT for each worker's "
                    f"scratch dir)", fh)
                gen_cmd = fleet_generate_command(args.config, dataset_dir, hosts, repo_dirs,
                                                 args.fleet_chunks, args.fleet_chunk_size,
                                                 fleet["inventory"])
            else:
                gen_cmd = [
                    PYTHON, BATCH,
                    "--backend", args.backend,
                    "--output",  dataset_dir,
                    "--workers", args.workers,
                ]
                if args.schx:          gen_cmd += ["--schx",         args.schx]
                if args.circuit:       gen_cmd += ["--circuit",      args.circuit]
                if args.gear_make:     gen_cmd += ["--gear-make",    args.gear_make]
                if args.gear_model:    gen_cmd += ["--gear-model",   args.gear_model]
                if args.gear_type:     gen_cmd += ["--gear-type",    args.gear_type]
                if args.pedal_dir:     gen_cmd += ["--pedal-dir",    args.pedal_dir]
                if args.module:        gen_cmd += ["--module",       args.module]
                if args.probe_node != "OUT": gen_cmd += ["--probe-node", args.probe_node]
                if args.maxstep != 3e-6: gen_cmd += ["--maxstep",    args.maxstep]
                if args.knobs:         gen_cmd += ["--knobs",        args.knobs]
                if args.input:         gen_cmd += ["--input",        args.input]
                if args.values:        gen_cmd += ["--values",       args.values]
                if args.fixed_params:  gen_cmd += ["--fixed-params", args.fixed_params]
                if args.knob_kind:     gen_cmd += ["--knob-kind",    args.knob_kind]
                if args.skip_transient_check: gen_cmd += ["--skip-transient-check"]
                if args.transient_peak is not None: gen_cmd += ["--transient-peak", args.transient_peak]
                if args.transient_margin != 1.0: gen_cmd += ["--transient-margin", args.transient_margin]
                if args.timeout_mult != 1.0: gen_cmd += ["--timeout-mult", args.timeout_mult]
                if args.speaker:       gen_cmd += ["--speaker",      args.speaker]
                if args.koren:         gen_cmd += ["--koren"]
                if args.ot_damp != "47k": gen_cmd += ["--ot-damp", args.ot_damp]
                if args.ot_snub != "10n": gen_cmd += ["--ot-snub", args.ot_snub]
                if args.nfb_comp:      gen_cmd += ["--nfb-comp",    args.nfb_comp]
                if args.conv:          gen_cmd += ["--conv",        args.conv]
                if args.method:        gen_cmd += ["--method",      args.method]
                if args.input_upsample: gen_cmd += ["--input-upsample", args.input_upsample]
                if args.oversample != "2": gen_cmd += ["--oversample", args.oversample]
                if args.iterations != 256: gen_cmd += ["--iterations", str(args.iterations)]
                if getattr(args, "trust_region", 0.0): gen_cmd += ["--trust-region", f"{args.trust_region:g}"]
                if getattr(args, "newton_check", "fail") != "fail": gen_cmd += ["--newton-check", args.newton_check]
                if args.trunc_target is not None: gen_cmd += ["--trunc-target", args.trunc_target]
                if getattr(args, "acm_run", None): gen_cmd += ["--acm-run", args.acm_run]
                if getattr(args, "acm_lead_in", None) is not None: gen_cmd += ["--acm-lead-in", f"{args.acm_lead_in:g}"]
                if getattr(args, "acm_tables", None): gen_cmd += ["--acm-tables", args.acm_tables]
                if getattr(args, "acm_emitted_lib", None): gen_cmd += ["--acm-emitted-lib", args.acm_emitted_lib]
                if args.random:        gen_cmd += ["--random",       args.random]
                if args.no_anchors:    gen_cmd += ["--no-anchors"]
                # always forwarded: the generator's own default (0.2) is the 2026-12 recipe's, so a legacy 0 must be explicit
                gen_cmd += ["--edge-fraction", f"{getattr(args, 'edge_fraction', 0.0) or 0.0:g}"]
                if args.max_crest != 50.0: gen_cmd += ["--max-crest", args.max_crest]
                if args.start_rung:    gen_cmd += ["--start-rung",   args.start_rung]
                # Forward the capture chain EXPLICITLY. run_pipeline reads config.toml via
                # set_defaults, so a per-device override lands in `args` here -- but the renderer
                # is a separate process with its own defaults, so an override must be passed or it
                # is silently dropped. --no-capture-chain likewise cannot be expressed by omission,
                # since the renderer defaults the chain ON. See capture_chain.resolve().
                _chain = _cc_resolve(args)
                if _chain is None:
                    gen_cmd += ["--no-capture-chain"]
                else:
                    gen_cmd += ["--capture-hp-hz", _chain["corner_hz"],
                                "--capture-order",  _chain["order"]]
                for r in (args.ranges or []):
                    gen_cmd += ["--range", r]
                import pipeline_config
                _bounds, _bounds_problems = pipeline_config.reconcile_bounds(args.ranges, args.bounds, args.random)
                if _bounds_problems:
                    sys.exit("config: " + "; ".join(_bounds_problems))
                for b in _bounds:
                    gen_cmd += ["--bounds", b]
                for g in (args.gang or []):
                    gen_cmd += ["--gang", g]
                for s in (args.steps or []):
                    gen_cmd += ["--steps", s]
                if args.accept_changed_settings: gen_cmd += ["--accept-changed-settings"]
            if verify_reuse:
                reuse = subprocess.run([str(x) for x in gen_cmd] + ["--check-settings"], capture_output=True, text=True)
                log((reuse.stderr or "").strip() or "outputs.npy matches these settings.", fh)
                if reuse.returncode == 3:
                    log("ERROR: not reusing outputs.npy. Use another --workspace/--dataset-dir, --force-generate to render again, "
                        "or --accept-changed-settings to use it as it is.", fh)
                    sys.exit(3)
                if reuse.returncode != 0:
                    log("WARNING: the settings of the existing outputs.npy could not be checked (see above); reusing it.", fh)
            else:
                timings["generate"] = stream_run(gen_cmd, fh, "Generation")

        check_missing_combinations(dataset_dir, fh, args.allow_missing_combos)

        # ------------------------------------------------------------------
        # Step 3: Combine
        # ------------------------------------------------------------------
        run_combine = not args.skip_combine
        if run_combine and not sig_dir.exists():
            if outputs_npy.exists():
                log("SKIP combine: sig/ dir gone and outputs.npy exists — already combined.", fh)
            else:
                log("ERROR: sig/ dir not found and no outputs.npy — "
                    "did generation complete?", fh)
                sys.exit(1)
            run_combine = False

        if run_combine:
            section("STEP 2 / 3 — Combine", fh)
            timings["combine"] = stream_run([PYTHON, BATCH, "--combine", dataset_dir], fh, "Combine")

        # Optional: compare the finished dataset with an independent renderer and record the ESR in its manifest (oracle_check.py).
        # Not run when the dataset was rendered by the oracle itself (nothing to compare).
        if getattr(args, "oracle_check", 0) and args.backend != "livespice" and Path(dataset_dir, "outputs.npy").exists():
            section("Oracle check", fh)
            stream_run([PYTHON, str(HERE / "oracle_check.py"), "--dataset", dataset_dir, "--n", str(args.oracle_check)], fh, "Oracle check")

        # ------------------------------------------------------------------
        # Step 4: Train
        # ------------------------------------------------------------------
        if not args.skip_train:
            section("STEP 3 / 3 — Training", fh)
            _register_run_record(args, log_path, _run_state)

            # ------------------------------------------------------------------
            # THE TRAINING BUDGET IS A DERIVED QUANTITY, AND IT WAS INVISIBLE.
            #
            # ParamDataset has len() = n_combos * repeats, and every item is a fresh random crop. So:
            #
            #     total gradient steps = epochs * n_combos * repeats * (1 - val_split) / batch_size
            #
            # It depends on n_combos. Which means CHANGING THE KNOB GRID SILENTLY CHANGES HOW LONG THE
            # MODEL TRAINS, and nobody was watching. Two ways that already bit:
            #
            #   - Regridding Large Muffin from 14x9=126 to 12x5=60 HALVED its budget (24,300 steps ->
            #     11,700). The resulting model would have looked worse and the regrid would have been
            #     blamed, inverting the truth.
            #   - repeats=30 was copied into every config, so the budget is a side-effect of how many
            #     knobs a circuit happens to have: Large Muffin got ~11.7k steps and the British-stack
            #     amp's hot-rod variant (9x6x6x6 = 1944 combos) got ~369k. A 30x spread, chosen by nobody.
            #
            # So: derive it, print it, and let a config ask for a budget directly (target-steps)
            # rather than back into one via repeats.
            # ------------------------------------------------------------------
            n_combos, audio_s, sr = 0, 0.0, 48000
            try:
                with open(Path(dataset_dir) / "params.csv") as f:
                    n_combos = len(latest_rows(list(csv.DictReader(f))))   # not raw rows: a retried combo has two
                dcfg = json.loads((Path(dataset_dir) / "config.json").read_text())
                audio_s = float(dcfg.get("input", {}).get("duration_s") or 0.0)
                sr = int(dcfg.get("input", {}).get("samplerate") or 48000)
            except Exception:
                pass

            repeats, epochs = int(args.repeats), int(args.epochs)

            # OPEN-ENDED (epochs=0) has NO horizon, so a step budget is meaningless: SGDR cycles the
            # LR down and restarts, and you stop when the best-per-cycle curve flattens. That is the
            # ONLY honest way to find the budget, because a fixed cosine-to-zero run always ends at
            # its best BY CONSTRUCTION and so can never tell you whether more would have helped.
            #
            # `repeats` still has to come from somewhere. Derive it as the fixed-mode rule would with
            # a nominal 450-epoch schedule, which keeps steps/epoch (and therefore the length of an
            # SGDR cycle) the same across grids of wildly different sizes.
            # --target-steps is a DEPRECATED alias: it was never a budget in open-ended mode
            # (epochs=0 has no horizon), and reached `repeats` through an invented 450-epoch
            # schedule. Convert it to the quantity it was really setting.
            steps_per_epoch = args.steps_per_epoch
            derived_spe = None   # steps/epoch derived from the grid (fixed-epoch branch); see trainer_steps_per_epoch
            if args.target_steps:
                # NOT rounded: 25000/450 = 55.56, and rounding to 56 shifts repeats by one
                # on small grids. Keeping the float makes the alias bit-identical to the old
                # behaviour for every existing config.
                steps_per_epoch = args.target_steps / 450.0
                log(f"  NOTE: --target-steps {args.target_steps} is deprecated; "
                    f"read as --steps-per-epoch {steps_per_epoch:.1f}. It was never a budget in "
                    f"open-ended mode -- see run_pipeline.py --steps-per-epoch.", fh)
            if epochs == 0 and steps_per_epoch:
                # param_train.py sets epoch length from --steps-per-epoch via the train
                # sampler, independent of n_combos and repeats -- so the request is honoured
                # EXACTLY on every grid and there is nothing to derive here any more. This
                # used to call _derive_repeats and print a number the floor then overrode.
                spe = int(steps_per_epoch)
                log(f"OPEN-ENDED (epochs=0): no step budget — SGDR runs until you stop it. "
                    f"repeats {repeats} → {spe} steps/epoch, restart every "
                    f"{args.restart_period} epochs ({spe * args.restart_period:,} steps/cycle).", fh)
                log(f"  Watch the BEST val ESR PER CYCLE. When two consecutive cycles fail to "
                    f"improve it, that is the budget — measured under the loss you are ACTUALLY "
                    f"training with. Stop with: touch {args.checkpoint_dir}/STOP", fh)

            if (not args.target_steps) and epochs > 0 and steps_per_epoch \
                    and n_combos and not args.repeats_explicit:
                # FIXED-EPOCH without a budget: derive repeats from steps/epoch the same way
                # open-ended does. A real horizon exists here, so --target-steps still has a
                # meaning in this branch (below) and keeps its budget logic -- but a run that
                # only set --steps-per-epoch must not silently fall through to repeats=1.
                repeats, spe = _derive_repeats(steps_per_epoch, n_combos, args.batch_size,
                                                args.val_split, fh)
                derived_spe = spe
                fitted = recipe_epochs(args.recipe, epochs, spe,
                                       "epochs" in getattr(ap, "_config_keys", set())
                                       or any(a == "--epochs" or a.startswith("--epochs=") for a in sys.argv[1:]))
                if fitted != epochs:
                    log(f"recipe {args.recipe}: {spe} steps/epoch here, so {fitted} epochs instead of {epochs} "
                        f"(the same total steps)", fh)
                    epochs = fitted
                log(f"--steps-per-epoch {steps_per_epoch} → repeats {repeats} "
                    f"({spe} steps/epoch × {epochs} epochs = {spe*epochs:,} steps)", fh)

            if args.target_steps and n_combos and epochs > 0:
                # WHICH VARIABLE IS DERIVED MATTERS, and the obvious choice is wrong.
                #
                # `epochs` is NOT a budget quantity -- it is the LR SCHEDULE LENGTH. CosineAnnealingLR
                # uses T_max=epochs and steps once per epoch, so epochs decides how finely the LR
                # anneals and how many validation/checkpoint opportunities there are. Derive it from
                # the budget and a big grid destroys it: the British-stack amp's hot-rod variant has 1944 combinations, so
                # a data-derived repeats=94 gives 2569 steps/epoch and epochs = 24300/2569 = NINE.
                # Nine points on the cosine curve, nine chances to checkpoint a best model.
                #
                # So `epochs` stays a knob (schedule granularity) and `repeats` is derived. repeats is
                # the right free variable anyway: it is a pure virtual multiplier with no meaning of
                # its own, whereas epochs and batch_size both mean something.
                repeats_f = (args.target_steps * args.batch_size
                             / max(1, epochs * n_combos * (1 - args.val_split)))
                if not args.repeats_explicit:
                    repeats = max(1, round(repeats_f))

                if repeats_f < 1 and not args.epochs_explicit:
                    # The grid alone already exceeds the budget at repeats=1. Shorten the schedule
                    # rather than silently overspend -- and say so.
                    steps_ep = math.ceil(n_combos * 1 * (1 - args.val_split) / args.batch_size)
                    epochs = max(1, math.ceil(args.target_steps / max(1, steps_ep)))
                    log(f"  NOTE: {n_combos} combos exceed the budget at repeats=1 — holding repeats=1 "
                        f"and shortening the schedule to {epochs} epochs.", fh)

                log(f"--target-steps {args.target_steps:,} → repeats {repeats} "
                    f"(epochs {epochs} = the LR schedule length, not a budget knob)", fh)

                if audio_s:
                    crop_s = args.crop_len / sr
                    per_ep = 1.0 - (1.0 - min(1.0, crop_s / audio_s)) ** repeats
                    total_crops = epochs * repeats
                    log(f"  audio coverage: {repeats} crops/combo/epoch → ~{per_ep:.0%} of each "
                        f"combination's {audio_s:.0f}s per epoch; {total_crops:,} crops/combo over the "
                        f"run ({total_crops / max(1, audio_s / crop_s):.0f}× its length)", fh)

            if n_combos and epochs > 0:
                items = n_combos * repeats
                steps_ep = math.ceil(items * (1 - args.val_split) / args.batch_size)
                total = steps_ep * epochs
                log(f"TRAINING BUDGET: {n_combos} combos × {repeats} repeats = {items:,} items/epoch  →  "
                    f"{steps_ep} steps/epoch × {epochs} epochs = {total:,} GRADIENT STEPS", fh)
                # RF = sum((k-1)*d over the 23 layers) + (head 16-tap - 1) + 1 = 6,347 samples.
                # The long-quoted 2,483 figure matched no version of the kernel/dilation lists.
                log(f"  crop {args.crop_len} samples ({args.crop_len/sr:.1f}s) vs a 6347-sample "
                    f"(132 ms) receptive field — {args.crop_len/6347:.1f}× it, so the model can see "
                    f"its own context (the crop's first RF samples have zero left-context)", fh)
                if not args.target_steps:
                    log(f"  NOTE: the budget DEPENDS ON THE GRID (steps ∝ n_combos). Change the knob "
                        f"grid and this number moves silently. Prefer target-steps.", fh)

            trainer_spe = trainer_steps_per_epoch(args.trainer, steps_per_epoch, derived_spe)
            if args.trainer == "cpu" and derived_spe and trainer_spe != int(round(steps_per_epoch)):
                log(f"  steps/epoch for the CPU trainer: {trainer_spe} (derived from the grid; the request "
                    f"{steps_per_epoch} would have run {int(round(steps_per_epoch))})", fh)
            train_cmd = build_train_cmd(args, dataset_dir, epochs, trainer_spe)
            # Say which trainer and device were chosen, so an auto device is never silent.
            if args.trainer == "cpu":
                where = ("trains on the GPU through Vulkan" if args.device == "vulkan"
                         else "means the CPU (--device vulkan trains on the GPU)")
                log(f"  trainer: cpu (pnam-train {args.pnam_train_bin}); device {args.device} {where}", fh)
            else:
                log(f"  trainer: torch (param_train.py); device {args.device} "
                    f"(auto = cuda, else mps; with neither, torch refuses to run)", fh)
            _accel = pnam_accelerator(args.device) if args.trainer == "cpu" else hw_info()[2]
            with tl.training_segment(Path(args.workspace), trainer=args.trainer,
                                    accelerator=_accel, resume=args.resume):
                timings["train"] = stream_run(train_cmd, fh, "Training")

        if args.trainer == "cpu":
            log("CPU trainer: these are SKIPPED (not produced): " + "; ".join(cpu_trainer.SKIPPED_STEPS) + ".", fh)

        if not args.skip_train and getattr(args, "config", None):
            _apply_display_metadata(args, fh)

        # ------------------------------------------------------------------
        # ------------------------------------------------------------------
        # Training report: the export gate, per-combination ESR and scan results, read BEFORE the run is called done
        # (train_report.py's docstring has the Orange FAC3 story). Advisory: a failure to build it never stops the pipeline.
        # ------------------------------------------------------------------
        if not args.skip_train and log_path:
            try:
                import train_report
                fh.flush()
                _rep, _label = train_report.build(log_path, expect_gate=args.trainer != "torch")   # param_train.py has no export gate
                _run_state["hold"] = _label == "HOLD"
                section(f"Training report: {_label}", fh)
                log(_rep, fh)
                Path(log_path).with_name("train_report.txt").write_text(_rep + "\n")
                if _label == "HOLD":
                    log("TRAINING REPORT SAYS HOLD: do not start the release gates until the reasons above are understood."
                        + ("" if args.release_on_hold else " The release folder is NOT built (--release-on-hold builds it anyway)."), fh)
            except Exception as e:      # advisory
                log(f"(training report not produced: {type(e).__name__}: {e})", fh)

        # ------------------------------------------------------------------
        # Release folder (durable copy of models + provenance)
        # ------------------------------------------------------------------
        # Outside the `skip_train` gate so --stages release (or a plain re-run after training
        # already finished) can rebuild the release folder without re-training — e.g. after
        # fixing a bug in build_release() itself, which used to require burning another full
        # training run just to re-reach this step.
        if not args.no_release and "hold" not in _run_state and log_path and Path(log_path).is_file():
            try:     # --stages release alone: judge the log of the run being packaged
                import train_report
                _run_state["hold"] = train_report.build(log_path, expect_gate=args.trainer != "torch")[1] == "HOLD"
            except Exception as e:
                log(f"(training report not produced for the release check: {type(e).__name__}: {e})", fh)
        if not args.no_release and _run_state.get("hold") and not args.release_on_hold:
            log("release folder skipped: the training report says HOLD (a failed export gate exports the model anyway, so a "
                "HOLD model must not be packaged as a result). Read the report above, then --stages release --release-on-hold "
                "to build it regardless.", fh)
        elif not args.no_release:
            try:
                release_dir = build_release(args, fh, timings, repeats=repeats)
            except Exception as e:
                release_dir = None
                log(f"WARNING: release folder build failed ({e}); "
                    f"models are still in place.", fh)
            if release_dir and not args.no_checks:
                _run_state["checks_failed"] = run_post_train_checks(release_dir, fh) != 0

        _run_state["done"] = True
        elapsed = time.time() - t0
        h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
        footer = f"\n{'#'*64}\nPipeline complete in {h}h {m}m {s}s\n{'#'*64}\n"
        print(footer, flush=True)
        fh.write(footer)
    if _run_state.get("checks_failed"):
        sys.exit(3)     # trained and packaged, but a gate did not pass: see CHECKS.md in the release folder


if __name__ == "__main__":
    main()
