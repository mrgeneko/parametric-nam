"""Display titles and display order for a parametric model's controls, written into the .nam.

The controls' order in a .nam's parameter list is the order of the knob vector that the model is
conditioned on, so it cannot be changed without changing what the model computes. Display order is
therefore a separate field, `display_order`, that readers may sort by. `title` is the label to show,
either a string or a table of locale -> string. Neither field changes the conditioning, and neither
replaces the parameter's `name`, which is the identifier the tools match on.

Both fields are optional. A .nam without them behaves exactly as before. They can be added to a model
that was trained earlier (backfill), by rewriting the file. The file's content hash changes as a
result, so do it once per model, before presets or bundles refer to it.

Config (device config.toml):

    [titles]
    Ch3Gain = "Gain"                                  # a string is the English title
    Ch3Treble = { en = "Treble", es = "Agudos" }      # or one title per locale; `en` is required

    [display-order]
    Ch3Gain = 1
    Ch3Treble = 2
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

FALLBACK_LOCALE = "en"


class DisplayMetadataError(ValueError):
    """Titles or display order that cannot be written as written. The message names the knob."""


def validate_titles(titles: dict) -> dict:
    """Check the [titles] table. Returns it unchanged if valid."""
    for name, value in titles.items():
        if isinstance(value, str):
            if not value.strip():
                raise DisplayMetadataError(f"title for `{name}` is empty")
        elif isinstance(value, dict):
            if FALLBACK_LOCALE not in value:
                raise DisplayMetadataError(
                    f"title for `{name}` has locales {sorted(value)} but no `{FALLBACK_LOCALE}` entry; "
                    f"`{FALLBACK_LOCALE}` is the fallback for every other locale")
            for loc, text in value.items():
                if not isinstance(loc, str) or not loc.strip():
                    raise DisplayMetadataError(f"title for `{name}`: locale names must be non-empty text")
                if not isinstance(text, str) or not text.strip():
                    raise DisplayMetadataError(f"title for `{name}` in locale `{loc}` is empty or not text")
        else:
            raise DisplayMetadataError(f"title for `{name}` must be a string or a table of locale strings")
    return titles


def validate_display_order(order: dict) -> dict:
    """Check the [display-order] table: integers, unique among the knobs that have one."""
    seen = {}
    for name, value in order.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise DisplayMetadataError(f"display order for `{name}` must be an integer")
        if value in seen:
            raise DisplayMetadataError(f"display order {value} is given to both `{seen[value]}` and `{name}`")
        seen[value] = name
    return order


def _parameter_lists(doc):
    """Every `parametric.parameters` list in the document: one per submodel of a container, or one
    for a single model."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            par = node.get("parametric")
            if isinstance(par, dict) and isinstance(par.get("parameters"), list):
                found.append(par["parameters"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(doc)
    return found


def apply_to_document(doc: dict, titles: dict, display_order: dict) -> dict:
    """Write the titles and display order into a loaded .nam document (in place). Returns a summary."""
    validate_titles(titles)
    validate_display_order(display_order)
    lists = _parameter_lists(doc)
    if not lists:
        raise DisplayMetadataError("this .nam has no parametric parameter list: nothing to title")
    summary = {"lists": len(lists), "titled": 0, "ordered": 0}
    for params in lists:
        names = {p.get("name") for p in params if isinstance(p, dict)}
        for name in list(titles) + list(display_order):
            if name not in names:
                raise DisplayMetadataError(
                    f"`{name}` is not a control of this model (its controls are {sorted(n for n in names if n)})")
        for p in params:
            name = p.get("name")
            if name in titles:
                value = titles[name]
                p["title"] = value if isinstance(value, str) else dict(value)
                summary["titled"] += 1
            if name in display_order:
                p["display_order"] = int(display_order[name])
                summary["ordered"] += 1
    return summary


def apply_to_nam(path, titles: dict, display_order: dict) -> dict:
    """Rewrite one .nam file in place, atomically. The weights and everything else are unchanged."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    summary = apply_to_document(doc, dict(titles or {}), dict(display_order or {}))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    summary["file"] = str(path)
    return summary


def nams_for_output(nam_output) -> list:
    """The .nam files a run wrote next to its --nam-output: the output itself and its variants
    (run.param.nam, run.best_full.param.nam, ...)."""
    nam_output = Path(nam_output)
    stem = nam_output.name[: -len(".param.nam")] if nam_output.name.endswith(".param.nam") else nam_output.stem
    pattern = str(nam_output.parent / f"{glob.escape(stem)}*.param.nam")
    return sorted(Path(p) for p in glob.glob(pattern))
