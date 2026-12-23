"""What this repo needs to know about a circuit, read from its `.acmod` (no project imports).

`--backend acm` accepts, as the circuit: a `.schx`, an ngspice netlist (`.cir`/`.net`/`.sp`) or LTspice schematic (`.asc`) with
the imported `<stem>.acmod` beside it, or the `.acmod` itself. A `.schx` is still read as XML where it always was; for the other
forms the knob names, supply voltage and input level come from here."""
import json
import re
from pathlib import Path

# the circuit forms that only the acm backend renders
ACM_ONLY_SUFFIXES = (".acmod", ".cir", ".net", ".sp", ".asc")


def is_acm_only(path) -> bool:
    return Path(path).suffix.lower() in ACM_ONLY_SUFFIXES


def is_acmod(path) -> bool:
    return Path(path).suffix.lower() == ".acmod"


def acmod_path(path) -> Path:
    """The circuit file for `path`: itself when it is one, else the `.acmod` beside the source."""
    return Path(path) if is_acmod(path) else Path(path).with_suffix(".acmod")


def read_circuit(path) -> dict:
    """The `circuit` section of the circuit file for `path` (a version 1 file is the section itself). Raises SystemExit."""
    acm = acmod_path(path)
    try:
        doc = json.loads(acm.read_text(encoding="utf-8"))
        circuit = doc.get("circuit", doc)
        if doc.get("version") == 3:   # controls are a list of their own there, named by id
            circuit = dict(circuit, parameters=[{"name": control_name(c)} for c in (doc.get("controls") or {}).get("list", [])])
        return circuit
    except FileNotFoundError:
        raise SystemExit(f"{acm.name} not found: import the circuit first (acm_import {Path(path).name} {acm.name})")
    except (OSError, ValueError, AttributeError) as e:
        raise SystemExit(f"{acm.name} cannot be read: {e}")


def control_name(c: dict) -> str:
    """The name of a version 3 control: the one it had before its file was converted (the last alias), else its id."""
    return (c.get("aliases") or [c["id"]])[-1]


def controls(path) -> dict:
    """{normalized_key: control name}, as parse_schx_controls returns for a .schx. A control is a circuit parameter: ganged
    pots and the switches of one group are already one parameter in the file."""
    out = {}
    for p in read_circuit(path).get("parameters", []):
        out[re.sub(r"_+", "_", p["name"].lower().replace(" ", "_"))] = p["name"]
    return out


def supply_bound(path) -> "float | None":
    """The largest supply voltage in wav units (volts / the output's v0dbfs), or None when the circuit declares no source."""
    c = read_circuit(path)
    peaks = []
    for d in c.get("devices", []):
        if d.get("type") != "vsource":
            continue
        dc = float(d.get("value") or 0.0)
        if d.get("sine"):
            peaks.append(abs(dc) + abs(float(d["sine"].get("amplitude", 0.0))))
        elif d.get("pulse"):
            peaks += [abs(float(d["pulse"].get(k, 0.0))) for k in ("v1", "v2")]
        elif d.get("pwl"):
            peaks += [abs(float(v)) for _, v in d["pwl"].get("points", [])]
        else:
            peaks.append(abs(dc))
    v0 = float((c.get("output") or {}).get("v0dbfs") or 1.0)
    return max(peaks) / v0 if peaks and max(peaks) > 0 and v0 > 0 else None


def input_v0dbfs(path) -> "float | None":
    """Volts a digital sample of 1.0 maps to at the circuit's input, or None."""
    try:
        v = (read_circuit(path).get("input") or {}).get("v0dbfs")
    except SystemExit:
        return None
    return float(v) if v else None
