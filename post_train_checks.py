#!/usr/bin/env python3
"""Post-training checks on a release folder: the strict, level and burst gates, then the model against the circuit at and
above its trained input peak. run_pipeline.py runs this after its release stage.

The gates decide pass or fail. The circuit comparison only reports (no limit has been calibrated for it): it is the one
check that sees a model overshooting above the level it was trained at, which the gates do not compare with the circuit
(docs/level-policy-findings.md).

Writes CHECKS.md into the folder, and GATES_FAILED if a gate did not pass (a gate that could not run is not a pass).

Usage:
  python post_train_checks.py --release-dir DIR [--nam FILE] [--no-circuit]

Exit status: 0 = every gate passed, 1 = a gate failed or could not run.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core_infer
import release_summary

SR = 48000
CLIP_S = 20                      # seconds of playing per level: enough chords and notes, short enough to render
LEVELS = (("trained peak", 1.0), ("+3 dB", 10 ** (3 / 20)), ("+6 dB", 10 ** (6 / 20)))
SETTINGS = 8                     # knob settings compared with the circuit
NOTE_RATIO = 1.5                 # a model peak this far above the circuit's is pointed out, not failed


def find_model(release_dir: Path) -> Path:
    for pattern in ("*optimal.param.nam", "*.param.nam"):
        found = sorted(release_dir.glob(pattern))
        if found:
            return found[0]
    raise FileNotFoundError(f"no .param.nam in {release_dir}")


def run_gates(nam: Path, binary) -> dict:
    """{gate: (verdict, lines)} where verdict is PASS, FAIL or NOT RUN."""
    refs = [HERE / "reference" / "film_runaway_reference.wav", HERE / "reference" / "film_runaway_reference_v2.wav"]
    cmds = {
        "strict": [HERE / "strict_gate.py", "--nam", nam, "--reference", refs[0], "--reference", refs[1]],
        "level": [HERE / "level_gate.py", "--nam", nam],
        "burst and held level": [HERE / "burst_probe.py", "--nam", nam, "--render-parametric", binary or ""],
    }
    out = {}
    for name, cmd in cmds.items():
        if name == "burst and held level" and not binary:
            out[name] = ("NOT RUN", ["no render_parametric"])
            continue
        r = subprocess.run([sys.executable, *map(str, cmd)], capture_output=True, text=True)
        lines = [l.strip() for l in r.stdout.splitlines() if l.strip().startswith("tier ") or "cannot run" in l]
        verdict = {0: "PASS", 1: "FAIL"}.get(r.returncode, "NOT RUN")
        if verdict == "NOT RUN" or (verdict == "FAIL" and "FAIL" not in r.stdout):   # a crash exits 1 too
            verdict, lines = "NOT RUN", lines or (r.stderr.strip().splitlines() or ["no output"])[-3:]
        out[name] = (verdict, lines[:8])
        print(f"  {name}: {verdict}", flush=True)
    return out


def align_knob_names(release_dir: Path, nam: Path) -> None:
    """Give dataset_params.csv the model's knob names when only their case differs. The gates match by exact name."""
    path = release_dir / "dataset_params.csv"
    if not path.is_file():
        return
    config = json.loads(nam.read_text())["config"]
    if "submodels" in config:
        config = config["submodels"][0]["model"]["config"]
    names = {p["name"].lower(): p["name"] for p in config.get("parametric", {}).get("parameters", [])}
    header, sep, rest = path.read_text().partition("\n")
    aligned = ",".join(names.get(c.strip().lower(), c) for c in header.rstrip("\r").split(","))
    if aligned != header.rstrip("\r"):
        path.write_text(aligned + sep + rest)
        print(f"  renamed dataset_params.csv columns to the model's knob names: {aligned}", flush=True)


def compare_with_circuit(release_dir: Path, nam: Path, binary) -> str:
    """Markdown table of model peak and ESR against the circuit, or one line saying why there is none."""
    cfg_path = release_dir / "dataset_config.json"
    if not cfg_path.is_file() or not binary:
        return "Not compared: " + ("no dataset_config.json" if binary else "no render_parametric") + "."
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("backend") != "acm":
        return f"Not compared: only the acm backend is supported here (this dataset used {cfg.get('backend')})."
    schx = Path(cfg.get("schx") or "")
    if not schx.is_file():
        schx = release_dir / schx.name
    if not schx.is_file():
        return "Not compared: the circuit file is not available."
    peak = float(cfg["input"]["peak"])
    knobs = cfg["knobs"]
    bounds = cfg.get("bounds") or {}
    names = [(cfg.get("param_map") or {}).get(k, k) for k in knobs]

    import make_playing_source       # seed 2: not the material a default excitation was built from (seed 1)
    clip = make_playing_source.synthesize(seed=2)[:CLIP_S * SR].astype(np.float64)
    clip /= np.abs(clip).max()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gap = np.zeros(SR // 2)
        parts, spans, pos = [], [], 0
        for label, gain in LEVELS:
            parts += [gap, clip * peak * gain]
            spans.append((label, pos + len(gap), pos + len(gap) + len(clip)))
            pos += len(gap) + len(clip)
        sf.write(tmp / "test.wav", np.concatenate(parts).astype(np.float32), SR, subtype="FLOAT")
        chain = cfg.get("capture_chain")
        gen = [sys.executable, HERE / "gen_dataset_from_schx.py", "--backend", "acm", "--schx", schx,
               "--input", tmp / "test.wav", "--output", tmp / "ref", "--knobs", ",".join(names),
               "--random", SETTINGS, "--no-anchors", "--skip-transient-check", "--edge-fraction", "0.25", "--seed", "1",
               "--oversample", cfg["oversample"], "--iterations", cfg.get("iterations", 256)]
        for k, n in zip(knobs, names):
            lo, hi = bounds.get(k, (0.0, 1.0))
            gen += ["--bounds", f"{n}={lo},{hi}"]
        if cfg.get("fixed_params"):
            gen += ["--fixed-params", cfg["fixed_params"]]
        gen += (["--capture-hp-hz", chain["corner_hz"], "--capture-order", chain["order"]] if chain else ["--no-capture-chain"])
        for cmd in (gen, [sys.executable, HERE / "gen_dataset_from_schx.py", "--combine", tmp / "ref"]):
            r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
            if r.returncode != 0:
                return "Not compared: the circuit render failed: " + (r.stderr.strip().splitlines() or ["no output"])[-1]

        ref_cfg = json.loads((tmp / "ref" / "config.json").read_text())
        ref = np.load(tmp / "ref" / "outputs.npy", mmap_mode="r")
        rows = sorted(csv.DictReader(open(tmp / "ref" / "params.csv")), key=lambda r: int(r["idx"]))
        n_tiers = len((json.loads(nam.read_text()).get("config") or {}).get("submodels") or [1])
        sizes = core_infer.tier_sizes(binary, nam, n_tiers, len(knobs))
        results = {}                                          # (tier, level) -> [(esr, peak ratio), ...]
        for i, row in enumerate(rows):
            target = np.asarray(ref[i], dtype=np.float64) / ref_cfg["output_scale"]
            values = ",".join(row[n] for n in names)
            for tier, size in enumerate(sizes):
                cmd = [binary, str(nam), str(tmp / "test.wav"), str(tmp / "model.wav"), "--knobs", values]
                subprocess.run(cmd + (["--size", str(size)] if size is not None else []), check=True, capture_output=True)
                model = sf.read(tmp / "model.wav", dtype="float64")[0] / cfg["output_scale"]
                for label, a, b in spans:
                    t, m = target[a:b], model[a:b]
                    results.setdefault((tier, label), []).append(
                        (np.sum((t - m) ** 2) / np.sum(t ** 2), np.abs(m).max() / np.abs(t).max()))

    lines = [f"{len(rows)} knob settings, {CLIP_S} s of synthesized playing per level, trained input peak {peak:g} V.", "",
             "| Input | Tier | Mean ESR | Worst model peak / circuit peak |", "|---|---|---|---|"]
    for label, _ in LEVELS:
        for tier in range(len(sizes)):
            values = results[tier, label]
            worst = max(p for _, p in values)
            flag = " **(overshoot)**" if worst > NOTE_RATIO else ""
            lines.append(f"| {label} | {tier + 1} | {np.mean([e for e, _ in values]):.4f} | {worst:.2f}x{flag} |")
    return "\n".join(lines)


def report(gates: dict, circuit: str, nam: Path) -> str:
    out = [f"# Post-training checks: {nam.name}", "", "## Gates", "", "| Gate | Result |", "|---|---|"]
    out += [f"| {name} | {verdict} |" for name, (verdict, _) in gates.items()]
    for name, (verdict, lines) in gates.items():
        if lines:
            out += ["", f"{name}:", "```", *lines, "```"]
    out += ["", "## Against the circuit", "", circuit, ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release-dir", type=Path, required=True)
    ap.add_argument("--nam", type=Path, help="the model to check (default: the folder's optimal .param.nam)")
    ap.add_argument("--no-circuit", action="store_true", help="gates only")
    ap.add_argument("--no-analysis", action="store_true", help="skip ERROR_ANALYSIS.md")
    args = ap.parse_args()
    nam = args.nam or find_model(args.release_dir)
    binary = core_infer.find_binary()
    print(f"post-training checks on {nam}", flush=True)
    align_knob_names(args.release_dir, nam)
    gates = run_gates(nam, binary)
    circuit = "Skipped (--no-circuit)."
    if not args.no_circuit:
        try:
            circuit = compare_with_circuit(args.release_dir, nam, binary)
        except Exception as e:                  # report only: it must not hide the gate verdicts
            circuit = f"Not compared: {type(e).__name__}: {e}"
    print(circuit, flush=True)
    (args.release_dir / "CHECKS.md").write_text(report(gates, circuit, nam))
    if not (args.no_circuit or args.no_analysis):
        try:                                    # report only, like the comparison above
            import error_analysis
            path = error_analysis.write(args.release_dir, f"{args.release_dir.resolve().parent.name} {args.release_dir.resolve().name}",
                                        error_analysis.from_release(args.release_dir, nam, binary))
            print(f"error analysis: {path}", flush=True)
        except Exception as e:
            print(f"error analysis not made: {type(e).__name__}: {e}", flush=True)
    release_summary.write(args.release_dir)
    bad = [name for name, (verdict, _) in gates.items() if verdict != "PASS"]
    marker = args.release_dir / "GATES_FAILED"
    if bad:
        marker.write_text(f"did not pass: {', '.join(bad)}. See CHECKS.md.\n")
    elif marker.exists():
        marker.unlink()
    print(f"gates {'did not pass: ' + ', '.join(bad) if bad else 'passed'}; report: {args.release_dir / 'CHECKS.md'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
