#!/usr/bin/env python3
"""The one loader for a device config (device.config.toml).

Step 1 of docs/config-workflow-plan.md. This module is the only place that parses the TOML; the
callers switch to it in step 2. Until then it is tested for parity with run_pipeline.load_config,
so switching changes nothing about what a config means.

What it does that the old loader did not:
  - an unknown key is an error, naming the key and the nearest valid one. The old loader passed
    any key through, so a misspelling (or a key from another tool, such as `ranges` or `bounds`)
    was silently ignored until something failed later.
  - the valid keys are the pipeline's own parser destinations (run_pipeline.build_parser), so the
    config cannot set anything the pipeline does not accept, and does not need a second list.

What it keeps: the same keys (hyphens or underscores), the same tables ([knobs], [fixed],
[defaults], [knob-boost], [knob-kind]), and the same flat dict from to_flat(), which is what the
callers already consume.
"""
import difflib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

TABLES = ("knobs", "fixed", "defaults", "knob-boost", "knob-kind")


class ConfigError(ValueError):
    """A config that cannot be used as written. The message names the file and the key."""


def _valid_dests() -> "dict[str, str]":
    """dest -> the flag it comes from, read from the pipeline's own parser. Imported lazily:
    run_pipeline imports this module's callers, and the parser is the single source of truth."""
    import run_pipeline
    out = {}
    for a in run_pipeline.build_parser()._actions:
        if a.dest and a.dest != "help":
            out[a.dest] = (a.option_strings[-1] if a.option_strings else a.dest)
    return out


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
    valid = _valid_dests()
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
            near = difflib.get_close_matches(dest, list(valid), n=1)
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
    )
