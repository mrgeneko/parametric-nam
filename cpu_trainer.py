"""run_pipeline.py --trainer cpu: train with `pnam-train`, a standalone C++ command-line trainer, instead of
param_train.py. It takes param_train.py's option names, reads the same dataset folder and writes the same
.param.nam files and metrics.csv. Its checkpoints are its own format, and it implements only part of the options.
"""
import os
import shutil
import subprocess
from pathlib import Path

BINARY = "pnam-train"
ENV_VAR = "PNAM_TRAIN"
MIN_CROP_LEN = 2048

# What param_train.py does at the end of a run, or what tooling here does with its checkpoints, that a
# pnam-train run does not provide.
SKIPPED_STEPS = (
    "per-combination ESR report (per_combo_esr_*.csv)",
    "parameter sensitivity check",
    "export round-trip check",
    "release_run.sh staging, export_checkpoint.py and checkpoint_infer.py (they read PyTorch .pt checkpoints)",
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


def unsupported_options(args) -> "list[str]":
    """One line per requested option that pnam-train cannot honour."""
    out = []
    flags = (("knob_boost", "--knob-boost (or a [knob-boost] table)"), ("per_tier_clip", "--per-tier-clip"),
             ("spectral_norm", "--spectral-norm"), ("lora_rank", "--lora-rank"), ("cond_hidden", "--cond-hidden"),
             ("init_from", "--init-from"), ("param_sensitivity", "--param-sensitivity"), ("no_miopen", "--no-miopen"))
    for dest, name in flags:
        if getattr(args, dest, None):
            out.append(f"{name} is not implemented")
    if args.amp != "off":
        out.append(f"--amp {args.amp}: only off")
    if args.device not in ("auto", "cpu"):
        out.append(f"--device {args.device}: it runs on the CPU only")
    if args.widths:
        widths = {w.strip() for w in str(args.widths).split(",") if w.strip()}
        if widths != {"4", "8"}:
            out.append(f"--widths {args.widths}: only 4,8")
    if args.crop_len < MIN_CROP_LEN:
        out.append(f"--crop-len {args.crop_len}: at least {MIN_CROP_LEN}")
    steps = args.target_steps / 450.0 if args.target_steps else args.steps_per_epoch
    if round(steps or 0) < 1:
        out.append("--steps-per-epoch must be at least 1")
    if args.resume and str(args.resume).endswith(".pt"):
        out.append(f"--resume {args.resume}: it cannot read PyTorch checkpoints (its own are .ckpt)")
    return out
