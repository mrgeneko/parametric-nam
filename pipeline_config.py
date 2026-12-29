#!/usr/bin/env python3
"""The one loader for a device config (device.config.toml).

Step 1 of docs/config-workflow-plan.md. This module is the only place that parses the TOML; the
callers switch to it in step 2. Until then it is tested for parity with run_pipeline.load_config,
so switching changes nothing about what a config means.

What it does that the old loader did not:
  - an unknown key is an error, naming the key and the nearest valid one. The old loader passed
    any key through, so a misspelling (or a key from another tool, such as `ranges` or `bounds`)
    was silently ignored until something failed later.
  - the valid keys are listed explicitly (CONFIG_KEYS), and a test keeps that list in step with the
    pipeline's parser, so a config cannot set a key the pipeline does not know.

What it keeps: the same keys (hyphens or underscores), the same tables ([knobs], [fixed],
[defaults], [knob-boost], [knob-kind]), and the same flat dict from to_flat(), which is what the
callers already consume.
"""
import copy
import difflib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

TABLES = ("knobs", "fixed", "defaults", "knob-boost", "knob-kind", "titles", "display-order")


class ConfigError(ValueError):
    """A config that cannot be used as written. The message names the file and the key."""


# Every key a device config may set, as the pipeline's argparse destination name (hyphens in the
# config map to underscores). Written out, not read from the parser: once a flag is removed it is
# still a config key if it is config-only, and a list that followed the parser would lose it.
# test_pipeline_config.py keeps this list and the parser in step: a new flag must be added here or
# to CLI_ONLY, and an entry here must be a flag or listed in CONFIG_ONLY.
CONFIG_KEYS = frozenset({
    # the device and its signal chain
    "schx", "input", "backend", "conv", "gear_make", "gear_model", "gear_type",
    "pedal_dir", "module", "probe_node", "maxstep", "oversample", "iterations", "ranges",
    "knobs", "bounds", "random", "fixed_params", "knob_kind", "steps",
    "gang", "acm_run", "capture_order", "capture_hp_hz", "no_capture_chain",
    # the dataset and the training recipe
    "widths", "cond_hidden", "steps_per_epoch", "epochs", "batch_size", "crop_len", "lr", "optimizer", "weight_decay", "seed",
    "restart_period", "lr_gamma", "target_steps", "spectral_norm", "per_tier_clip", "mmap", "no_miopen",
    "init_from", "resume", "timeout_mult",
    # the gate and the checks
    "skip_gate_check", "require_gate", "no_checks",
    # fleet
    "fleet_workers", "fleet_chunks", "fleet_chunk_size", "inventory",
    # run-control (a run, not the device)
    "config", "workspace", "force_workspace", "force_generate", "dataset_dir", "nam_output", "checkpoint_dir",
    "release_dir", "log", "trainer", "device", "workers", "pnam_train", "no_inhibit",
})

# Keys that exist only in a config: the command-line flag was removed (see
# docs/pipeline-flags-review.md). They take their defaults from run_pipeline.CONFIG_ONLY_DEFAULTS.
CONFIG_ONLY = frozenset({
    "input_level_dbu",  # accepted, no code reads it yet (input_level.py documents it)
    "val_split", "val_passes", "clip_norm", "lora_rank", "mrstft_weight", "repeats",
    "restart_decay", "restart_max_period", "restart_mult", "stale_cycles", "stale_epochs",
    "speaker", "defaults", "knob_boost", "nfb_comp", "ot_damp", "ot_snub", "koren",
    "newton_check", "trust_region", "max_crest", "method", "trunc_target", "start_rung",
    "oracle_check", "acm_tables", "acm_lead_in", "acm_emitted_lib", "no_anchors", "edge_fraction", "values",
    "input_upsample", "accept_changed_settings", "amp", "circuit", "transient_margin",
    "transient_peak", "skip_transient_check",
    "allow_missing_combos",
    # divergence guard (param_train.py and pnam-train take the same names as flags)
    "rollback_factor", "rollback_lr_scale", "rollback_every", "rollback_patience", "rollback_lr_recover",
    "max_rollbacks",
    # divergence-guard extras that only the cpu trainer (pnam-train) has
    "stress_val_windows", "stress_val_combos", "stress_factor", "step_skip_factor", "rollback_spike_steps",
    "snapshot_calm_epochs", "snapshot_keep", "learn_failures", "learn_fraction", "trace_weights",
    "rollback_reset_epochs", "export_gate_factor", "export_gate_keep",
    "best_gate_factor", "best_gate_scan_every", "best_gate_max_watch", "watch_combos",
    "best_gate_warmup", "best_gate_give_up", "best_gate_lr_relax", "gate_energy_floor",
    # the stop rule and the named defaults (run_pipeline.RECIPES)
    "plateau_gain", "plateau_arm_epoch", "recipe", "allow_raw_input",
})

# Command-line options that are settable only from the command line (not from a config).
CLI_ONLY = frozenset({"stages", "release_on_hold"})   # release_on_hold: a per-run override of the HOLD block, never a standing config setting

# Config keys that were removed. A config that still sets one is an error that says what to do.
REMOVED_KEYS = {
    "skip_generate": "is no longer a config key: pass --stages on the command line (see --help)",
    "skip_combine": "is no longer a config key: pass --stages on the command line (see --help)",
    "skip_train": "is no longer a config key: pass --stages on the command line (see --help)",
    "release_only": "is no longer a config key: pass --stages on the command line (see --help)",
    "no_release": "is no longer a config key: pass --stages on the command line (see --help)",
    "skip_film_runaway_check": "was removed 2026-12-25 with the post-training runaway scan (docs/release-criterion.md); delete this line",
    "film_reference": "was removed 2026-12-25 with the post-training runaway scan (docs/release-criterion.md); delete this line",
}

# Command-line flags that were removed, with what to use instead. run_pipeline rejects these before
# parsing, with this message, instead of an unrecognised-argument error.
_STAGE_HINT = {
    "--skip-generate": "--stages combine,train,release",
    "--skip-combine": "--stages generate,train,release",
    "--skip-train": "--stages generate,combine,release",
    "--release-only": "--stages release",
    "--no-release": "--stages generate,combine,train",
}
REMOVED_FLAGS = {
    "--skip-film-runaway-check": "was removed 2026-12-25 with the post-training runaway scan (docs/release-criterion.md)",
    "--film-reference": "was removed 2026-12-25 with the post-training runaway scan (docs/release-criterion.md)",
}
for _dest, _flags in {"skip_generate": ["--skip-generate"], "skip_combine": ["--skip-combine"], "skip_train": ["--skip-train"], "release_only": ["--release-only"], "no_release": ["--no-release"], "val_split": ["--val-split"], "val_passes": ["--val-passes"], "clip_norm": ["--clip-norm"], "lora_rank": ["--lora-rank"], "mrstft_weight": ["--mrstft-weight"], "repeats": ["--repeats"], "restart_decay": ["--restart-decay"], "restart_max_period": ["--restart-max-period"], "restart_mult": ["--restart-mult"], "stale_cycles": ["--stale-cycles"], "stale_epochs": ["--stale-epochs"], "speaker": ["--speaker"], "defaults": ["--defaults"], "knob_boost": ["--knob-boost"], "nfb_comp": ["--nfb-comp"], "ot_damp": ["--ot-damp"], "ot_snub": ["--ot-snub"], "koren": ["--koren"], "newton_check": ["--newton-check"], "trust_region": ["--trust-region"], "max_crest": ["--max-crest"], "method": ["--method"], "trunc_target": ["--trunc-target"], "start_rung": ["--start-rung"], "oracle_check": ["--oracle-check"], "acm_tables": ["--acm-tables"], "acm_lead_in": ["--acm-lead-in"], "acm_emitted_lib": ["--acm-emitted-lib"], "no_anchors": ["--no-anchors"], "values": ["--values"], "input_upsample": ["--input-upsample"], "accept_changed_settings": ["--accept-changed-settings"], "amp": ["--amp"], "circuit": ["--circuit"], "transient_margin": ["--transient-margin"], "transient_peak": ["--transient-peak"], "skip_transient_check": ["--skip-transient-check"], "skip_film_runaway_check": ["--skip-film-runaway-check"], "film_reference": ["--film-reference"], "allow_missing_combos": ["--allow-missing-combos"]}.items():
    for _f in _flags:
        REMOVED_FLAGS[_f] = (f"use {_STAGE_HINT[_f]}" if _f in _STAGE_HINT else
                             f"set `{_dest}` in the device's config.toml (it is no longer a command-line option)")


def valid_keys() -> frozenset:
    """Every key a config may set. The loader uses this; it does not read the parser."""
    return CONFIG_KEYS | CONFIG_ONLY


def _path_dests() -> "set[str]":
    import run_pipeline
    return set(run_pipeline._CONFIG_PATH_DESTS)


@dataclass
class PipelineConfig:
    path: Path
    scalars: dict = field(default_factory=dict)      # dest -> value (hyphens already underscores)
    knobs: dict = field(default_factory=dict)        # name -> [values]
    fixed: dict = field(default_factory=dict)        # name -> value
    defaults: dict = field(default_factory=dict)
    knob_boost: dict = field(default_factory=dict)
    knob_kind: dict = field(default_factory=dict)
    titles: dict = field(default_factory=dict)        # name -> "text" or {locale: "text"}; see display_metadata.py
    display_order: dict = field(default_factory=dict) # name -> int
    raw: dict = field(default_factory=dict)          # the validated TOML as written, unchanged

    @property
    def schx(self):
        return self.scalars.get("schx")

    @property
    def input(self):
        return self.scalars.get("input")

    @property
    def backend(self):
        return self.scalars.get("backend")

    def to_flat(self) -> dict:
        """The flat dict run_pipeline.load_config returns: scalars as they are, plus each table
        written as the comma-separated string the matching flag expects."""
        out = dict(self.scalars)
        if self.knobs:
            out["knobs"] = ",".join(self.knobs.keys())
            out["ranges"] = [f"{name}=" + ",".join(str(x) for x in vals)
                             for name, vals in self.knobs.items()]
        if self.fixed:
            out["fixed_params"] = ",".join(f"{name}={val}" for name, val in self.fixed.items())
        if self.defaults:
            out["defaults"] = ",".join(f"{name}={val}" for name, val in self.defaults.items())
        if self.knob_boost:
            out["knob_boost"] = ",".join(f"{name}={mult}" for name, mult in self.knob_boost.items())
        if self.knob_kind:
            out["knob_kind"] = ",".join(f"{name}={kind}" for name, kind in self.knob_kind.items())
        return out


def load(path) -> PipelineConfig:
    """Parse and check a device config. Raises ConfigError for an unknown key or table, or a
    table whose value is not a table."""
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    as_written = copy.deepcopy(raw)
    valid = valid_keys()
    paths = _path_dests()

    tables = {}
    for name in TABLES:
        if name in raw:
            if not isinstance(raw[name], dict):
                raise ConfigError(f"{path}: `{name}` must be a [{name}] table")
            tables[name] = raw.pop(name)
    for name, value in raw.items():
        if isinstance(value, dict):
            near = difflib.get_close_matches(name, TABLES, n=1)
            hint = f" (did you mean [{near[0]}]?)" if near else ""
            raise ConfigError(f"{path}: unknown table [{name}]{hint}")

    scalars = {}
    for key, value in raw.items():
        dest = key.replace("-", "_")
        if dest == "knobs":
            raise ConfigError(f"{path}: `{key}` is not a scalar: list the knobs in a [knobs] table")
        if dest in REMOVED_KEYS:
            raise ConfigError(f"{path}: `{key}` {REMOVED_KEYS[dest]}")
        if dest not in valid:
            near = difflib.get_close_matches(dest, sorted(valid), n=1)
            hint = f" (did you mean `{near[0].replace('_', '-')}`?)" if near else ""
            raise ConfigError(f"{path}: unknown key `{key}`{hint}")
        if dest == "widths" and isinstance(value, list):
            value = ",".join(str(x) for x in value)
        elif dest in paths and value is not None:
            value = Path(str(value)).expanduser()
        scalars[dest] = value

    return PipelineConfig(
        path=path,
        scalars=scalars,
        knobs=tables.get("knobs", {}),
        fixed=tables.get("fixed", {}),
        defaults=tables.get("defaults", {}),
        knob_boost=tables.get("knob-boost", {}),
        knob_kind=tables.get("knob-kind", {}),
        titles=tables.get("titles", {}),
        display_order=tables.get("display-order", {}),
        raw=as_written,
    )


def load_raw(path) -> dict:
    """The validated config as the TOML wrote it (hyphenated keys, tables as dicts). For the tools
    that read the file's own spelling; the same key check applies as for load()."""
    return load(path).raw


def _parse_knob_list(items):
    out = {}
    for it in items or []:
        name, _, vals = str(it).partition("=")
        out[name.strip()] = [float(v) for v in vals.split(",") if v.strip()]
    return out


def reconcile_bounds(ranges, bounds, random_n):
    """(bounds to forward as `--bounds`, problems). With `random = N` the generator draws every combination from --bounds
    (default 0..1 per knob) and never reads --range, while the gate, the sizing and the checks work from the `[knobs]` min and max, so
    a config with `random` and no `bounds` trained a different box than the one it was checked on (a Dumble Master of [0.2, 1.0]
    was drawn over 0..1, zero included; 2026-12-24 review). A knob with no bound gets its `[knobs]` min/max; a bound that disagrees with
    them, or names a knob that does not exist (a typo), is a problem. Without `random` the bounds are only passed through."""
    given = [str(b) for b in (bounds or [])]
    if not random_n or not ranges:
        return given, []
    rng, bnd = _parse_knob_list(ranges), _parse_knob_list(given)
    problems, out = [], list(given)
    for name, vals in rng.items():
        lo, hi = min(vals), max(vals)
        if name not in bnd:
            out.append(f"{name}={lo:g},{hi:g}")
        elif len(bnd[name]) != 2 or abs(bnd[name][0] - lo) > 1e-9 or abs(bnd[name][1] - hi) > 1e-9:
            problems.append(f"bounds {name}={','.join(f'{v:g}' for v in bnd[name])} differs from its [knobs] range {lo:g}..{hi:g}: "
                            f"a random run is drawn from the bounds, but the gate and every check use the range")
    for name in bnd:
        if name not in rng:
            problems.append(f"bounds names {name!r}, which is not a knob in [knobs] ({', '.join(rng)})")
    return out, problems
