"""How a knob value becomes an `acm_run --knob` argument: shared by the dataset generator and every probe (no project imports)."""
import json
import os

def acm_switch_value(v: float, n: int, indices: bool = False) -> float:
    """The position index acm_run wants for a stepped knob value. Normally the value is a fraction along the switch (3 positions:
    0, 0.5, 1 -> 0, 1, 2), the form the trained model sees. indices: the knob's whole grid is already position indices (it holds
    a value above 1, as 0, 1, 2 does); then the value is only range-checked."""
    x = v if indices else v * (n - 1)
    i = round(x)
    if not 0 <= i < n or abs(x - i) > 1e-6:
        raise ValueError(f"stepped value {v:g} is not a position of a {n}-position switch")
    return float(i)


def acm_steps(specs, ranges: dict = None) -> dict:
    """{knob: (N positions, grid already holds indices)} from "KNOB=N" specs (--steps, a config's `steps`) and the swept values."""
    if isinstance(specs, str):
        specs = [specs]
    out = {}
    for spec in specs or []:
        name, _, n = str(spec).partition("=")
        name = name.strip()
        out[name] = (int(n), any(float(v) > 1.0 for v in (ranges or {}).get(name, [])))
    return out


_acm_controls_cache: dict = {}


def acm_circuit_controls(circuit) -> dict:
    """{control name: number of switch positions, or 0 for a pot} of a .acmod; {} when it cannot be read (acm_run then reports that)."""
    try:
        key = (str(circuit), os.stat(circuit).st_mtime_ns)
        if key not in _acm_controls_cache:
            with open(circuit, encoding="utf-8") as f:
                doc = json.load(f)
            c = doc.get("circuit", doc)
            devices = {d.get("name"): d for d in c.get("devices", [])}
            if doc.get("version") == 3:   # a control answers to its id and to each alias (acm_run takes either)
                named = [(n, p) for p in (doc.get("controls") or {}).get("list", []) for n in [p["id"], *p.get("aliases", [])]]
            else:
                named = [(p["name"], p) for p in c.get("parameters", [])]
            out = {}
            for name, p in named:
                sw = p.get("switches") or []
                nodes = devices.get(sw[0], {}).get("nodes", []) if sw else []
                out[name] = len(nodes) - 1 if len(nodes) >= 3 else 0
            _acm_controls_cache[key] = out
        return _acm_controls_cache[key]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


# With emitted tables the switches are folded into wires, built at their SAVED positions; a --knob that moves one is crossfaded in
# over the first samples. Measured on a three-position switch, no lead-in: ESR 3.9 over the first 20 ms, 2e-9 with 0.5 s or more.
ACM_SWITCH_SETTLE_S = 0.5


def acm_folded_lead_in(circuit, lead_in: float, folded: bool) -> float:
    if folded and any(acm_circuit_controls(circuit).values()):
        return max(lead_in, ACM_SWITCH_SETTLE_S)
    return lead_in


def acm_knob_args(circuit, params: dict, steps: dict = None, snap: bool = False) -> list:
    """The `--knob Name=V` arguments for one render. Stepped knobs (see acm_steps) become position indices, and every value is
    checked against the circuit (snap: a probe, which sweeps 0.2/0.5/0.8, takes a switch's nearest position instead): acm_run itself silently clamps a pot to 0..1 and rounds a switch, which would put audio under a
    knob label that does not describe it. Raises ValueError."""
    controls = acm_circuit_controls(circuit)
    out = []
    for name, raw in params.items():
        v = float(raw)
        stepped = (steps or {}).get(name)
        n = controls.get(name)
        if stepped:
            count, indices = stepped
            if snap and not indices:
                v = round(min(max(v, 0.0), 1.0) * (count - 1)) / (count - 1)
            v = acm_switch_value(v, count, indices)
        elif snap and n:
            if 0 <= v <= 1:   # a probe's fraction on a switch nobody marked: along the switch
                v = float(round(v * (n - 1)))
                stepped = True
        if n == 0 and not -1e-9 <= v <= 1 + 1e-9:
            raise ValueError(f"knob {name}={v:g} is outside 0..1")
        if n and (abs(v - round(v)) > 1e-6 or not 0 <= round(v) < n):
            raise ValueError(f"knob {name}={v:g}: {name} is a {n}-position switch, so the value must be a position 0..{n - 1}; "
                             f"mark it with --steps {name}={n} to give fractions along the switch")
        out += ["--knob", f"{name}={v:g}" if stepped else f"{name}={raw}"]
    return out
