"""run_pipeline.py --trainer cpu: train with `pnam-train`, a standalone C++ command-line trainer, instead of
param_train.py. It takes param_train.py's option names, reads the same dataset folder and writes the same
.param.nam files, metrics.csv and end-of-run reports. Its checkpoints are its own format, and a few options are
not implemented.
"""
import os
import shutil
import subprocess
from pathlib import Path

BINARY = "pnam-train"
ENV_VAR = "PNAM_TRAIN"
MIN_CROP_LEN = 2048
MAX_WIDTH = 32

# What tooling here does with a run's checkpoints that does not work on a pnam-train run.
# release_run.sh and checkpoint_infer.py read the trainer's .ckpt checkpoints, so they work on these runs.
SKIPPED_STEPS = (
    "export_checkpoint.py (it reads PyTorch .pt checkpoints; the trainer writes its own .param.nam files)",
)


def find_binary(explicit=None) -> str:
    """--pnam-train (or `pnam_train` in the config), else $PNAM_TRAIN, else pnam-train on PATH. A path that was
    given and does not work is an error, never a reason to fall back to another binary."""
    given, source = (explicit, "--pnam-train") if explicit else (os.environ.get(ENV_VAR), f"${ENV_VAR}")
    if given:
        path = shutil.which(os.path.expanduser(str(given)))
        if not path:
            raise ValueError(f"{source}: no executable at {given}")
    else:
        path = shutil.which(BINARY)
        if not path:
            raise ValueError(f"--trainer cpu needs {BINARY}: pass --pnam-train PATH, set ${ENV_VAR}, or put it on PATH")
    path = str(Path(path).resolve())
    try:
        r = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"{path} does not run: {e}")
    if r.returncode != 0:
        raise ValueError(f"{path} --help exited with code {r.returncode}: {r.stderr.strip()}")
    return path


_HELP_CACHE = {}


def supports_option(binary, flag) -> bool:
    """Whether this pnam-train build lists `flag` in its --help (older builds refuse unknown options, so an optional flag is
    only forwarded to builds that have it)."""
    if binary not in _HELP_CACHE:
        try:
            r = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=60)
            _HELP_CACHE[binary] = r.stdout + r.stderr
        except (OSError, subprocess.TimeoutExpired):
            _HELP_CACHE[binary] = ""
    return flag in _HELP_CACHE[binary]


def unsupported_options(args) -> "list[str]":
    """One line per requested option that pnam-train cannot honour."""
    out = []
    flags = (("lora_rank", "--lora-rank"), ("no_miopen", "--no-miopen"))
    for dest, name in flags:
        if getattr(args, dest, None):
            out.append(f"{name} is not implemented")
    if args.amp != "off":
        out.append(f"--amp {args.amp}: only off")
    # vulkan: pnam-train's GPU tier (a binary built with -DPNAM_GPU=ON; one built without it refuses the flag itself)
    if args.device not in ("auto", "cpu", "vulkan"):
        out.append(f"--device {args.device}: use auto, cpu or vulkan")
    if args.widths:
        widths = [w.strip() for w in str(args.widths).split(",") if w.strip()]
        if not all(w.isdigit() and 1 <= int(w) <= MAX_WIDTH for w in widths):
            out.append(f"--widths {args.widths}: widths from 1 to {MAX_WIDTH}")
    if args.crop_len < MIN_CROP_LEN:
        out.append(f"--crop-len {args.crop_len}: at least {MIN_CROP_LEN}")
    steps = args.target_steps / 450.0 if args.target_steps else args.steps_per_epoch
    if round(steps or 0) < 1:
        out.append("--steps-per-epoch must be at least 1")
    for dest, name in (("resume", "--resume"), ("init_from", "--init-from")):
        value = getattr(args, dest, None)
        if value and str(value).endswith(".pt"):
            out.append(f"{name} {value}: it cannot read PyTorch checkpoints (its own are .ckpt)")
    return out
