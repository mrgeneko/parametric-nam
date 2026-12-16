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

TABLES = ("knobs", "fixed", "defaults", "knob-boost", "knob-kind")


class ConfigError(ValueError):
    """A config that cannot be used as written. The message names the file and the key."""


# Every key a device config may set, as the pipeline's argparse destination name (hyphens in the
# config map to underscores). Written out, not read from the parser: once a flag is removed it is
# still a config key if it is config-only, and a list that followed the parser would lose it.
# test_pipeline_config.py keeps this list and the parser in step: a new flag must be added here or
# to CLI_ONLY, and an entry here must be a flag or listed in CONFIG_ONLY.
CONFIG_KEYS = frozenset({
    # the device and its signal chain
    "schx", "input", "circuit", "backend", "conv", "amp", "gear_make", "gear_model", "gear_type",
    "pedal_dir", "module", "probe_node", "maxstep", "oversample", "iterations", "method",
    "input_upsample", "koren", "nfb_comp", "ot_damp", "ot_snub", "newton_check", "trust_region",
    "max_crest", "start_rung", "trunc_target", "oracle_check", "no_anchors", "values", "ranges",
    "knobs", "bounds", "random", "fixed_params", "defaults", "knob_boost", "knob_kind", "steps",
    "gang", "speaker", "acm_run", "acm_tables", "acm_lead_in", "acm_emitted_lib",
    "accept_changed_settings", "allow_missing_combos",
    "capture_order", "capture_hp_hz", "no_capture_chain",
    # the dataset and the training recipe
    "widths", "cond_hidden", "steps_per_epoch", "epochs", "batch_size", "crop_len", "lr", "seed",
    "val_split", "val_passes", "clip_norm", "lora_rank", "mrstft_weight", "repeats",
    "restart_period", "restart_mult", "restart_max_period", "restart_decay", "stale_cycles",
    "stale_epochs", "target_steps", "spectral_norm", "per_tier_clip", "mmap", "no_miopen",
    "init_from", "resume", "timeout_mult",
    # the gate and the checks
    "transient_peak", "transient_margin", "skip_transient_check", "film_reference",
    "skip_film_runaway_check", "skip_gate_check", "require_gate",
    # fleet
    "fleet_workers", "fleet_chunks", "fleet_chunk_size", "inventory",
    # run-control (a run, not the device)
    "config", "workspace", "force_workspace", "force_generate", "skip_generate", "skip_combine",
    "skip_train", "release_only", "no_release", "dataset_dir", "nam_output", "checkpoint_dir",
    "release_dir", "log", "trainer", "device", "workers", "pnam_train", "no_inhibit",
})

# Keys that exist only in a config (no command-line flag). input_level_dbu is a measured input level
# that overrides the one derived from the schematic. The DOD 250 config sets it; input_level.py
# documents it, but no code reads it yet, so setting it has no effect today.
CONFIG_ONLY = frozenset({"input_level_dbu"})

# Flags deliberately not settable from a config. Empty until a flag is decided to be CLI-only.
CLI_ONLY = frozenset()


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
        raw=as_written,
    )


def load_raw(path) -> dict:
    """The validated config as the TOML wrote it (hyphenated keys, tables as dicts). For the tools
    that read the file's own spelling; the same key check applies as for load()."""
    return load(path).raw
