#!/usr/bin/env python3
"""Where a trained model differs from what it was trained on: by frequency, phase, delay, level, distortion and time.

The analysis needs only two functions that map an input (volts) to an output, the reference and the model, so it works for
any modeler. From the command line:

  error_analysis.py --release-dir RELEASE                     a parametric .nam release folder against its circuit
  error_analysis.py --ref-cmd 'sim {in} {out}' --model-cmd 'render m.json {in} {out}' --input-peak 1.0 --out-dir DIR
                                                              any pair of renderers (out: a wav, or raw float32)
  error_analysis.py --table RELEASE_OR_DIR ...                one row per earlier analysis, to compare training runs

It writes ERROR_ANALYSIS.md (read the Findings first) and error_analysis.json. It reports and never fails a model.
"""
import argparse
import csv
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import linalg, signal

HERE = Path(__file__).resolve().parent
SR = 48000
GAP = 0.5                                   # silence between test signals, s
PLAY_LEVELS = (("playing, quiet", 0.1), ("playing, medium", 0.3), ("playing, trained peak", 1.0))
FREQS = (30, 40, 50, 60, 70, 82, 90, 100, 110, 120, 140, 170, 220, 330, 500, 1000, 2000, 4000, 8000)
THD_FREQS = (82, 220, 1000)
TONE_LEVELS = (("small signal", 0.01), ("medium", 0.3), ("loud", 1.0))   # x trained input peak
BANDS = (20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 16000, 24000)
FIR = 4097                                  # taps (long enough for a sharp low resonance) of the best-single-filter test


def playing(seconds: float) -> np.ndarray:
    sys.path.insert(0, str(HERE))
    import make_playing_source              # seed 2: a default excitation is built from seed 1
    clip = make_playing_source.synthesize(seed=2)[:int(seconds * SR)].astype(np.float64)
    return clip / np.abs(clip).max()


def signals(peak: float, clip: np.ndarray = None) -> dict:
    """{name: input in volts}. `clip` is the playing material, normalised to 1."""
    clip = playing(8) if clip is None else clip
    out = {name: clip * peak * level for name, level in PLAY_LEVELS}
    t = np.arange(int(0.7 * SR)) / SR
    fade = np.minimum(1.0, t / 0.02)
    for label, level in TONE_LEVELS:
        for f in FREQS:
            out[f"sine {f} {label}"] = peak * level * np.sin(2 * np.pi * f * t) * fade
    t = np.arange(3 * SR) / SR
    out["held note"] = peak * np.sin(2 * np.pi * 220 * t) * np.minimum(1.0, t / 0.005)
    x = 0.02 * peak * np.sin(2 * np.pi * 1000 * t)
    loud = (t >= 0.5) & (t < 1.5)
    x[loud] = peak * np.sin(2 * np.pi * 220 * t[loud])
    out["burst then quiet"] = x
    return out


def join(sig: dict):
    """One signal with silence before each part, and {name: (first, end)}."""
    gap, parts, spans, pos = np.zeros(int(GAP * SR)), [], {}, 0
    for name, x in sig.items():
        parts += [gap, x]
        spans[name] = (pos + len(gap), pos + len(gap) + len(x))
        pos += len(gap) + len(x)
    return np.concatenate(parts), spans


def _ac(a):
    return signal.sosfiltfilt(signal.butter(2, 20, "hp", fs=SR, output="sos"), a)


def esr(model, ref) -> float:
    return float(np.sum((model - ref) ** 2) / (np.sum(ref ** 2) + 1e-30))


def _db(a, b) -> float:
    return float(20 * np.log10((a + 1e-12) / (b + 1e-12)))


def _best_filter(model, ref):
    """The model output through the best FIR_-tap linear filter towards the reference (least squares)."""
    half, n = FIR // 2, len(model)
    auto = signal.fftconvolve(model, model[::-1])[n - 1:n - 1 + FIR].copy()
    shifted = np.concatenate([np.zeros(half), ref])             # keeps the end of the reference in the fit
    padded = np.concatenate([model, np.zeros(half)])
    cross = signal.fftconvolve(shifted, padded[::-1])[n + half - 1:n + half - 1 + FIR]
    auto[0] *= 1 + 1e-6
    h = linalg.solve_toeplitz(auto, cross)
    return signal.fftconvolve(model, h)[half:half + n]


def _delay(model, ref) -> float:
    """Samples by which the model lags the reference (negative: leads), to 1/16 sample."""
    n = min(len(model), 5 * SR)
    u, v = signal.resample_poly(model[:n], 16, 1), signal.resample_poly(ref[:n], 16, 1)
    xc = signal.correlate(u, v, "full", "fft")
    mid, reach = len(v) - 1, 16 * 40
    return float((np.argmax(xc[mid - reach:mid + reach + 1]) - reach) / 16)


def _harmonics(a, f0):
    a = a[-SR // 2:]
    spec = np.fft.rfft(a * np.hanning(len(a))) * 4 / len(a)
    step = SR / len(a)
    out = []
    for k in range(1, 11):
        at = int(round(f0 * k / step))
        if f0 * k >= 0.48 * SR:
            break
        near = spec[at - 2:at + 3]
        out.append(near[np.argmax(np.abs(near))])
    return np.array(out)


def analyze(sig: dict, ref: dict, model: dict) -> dict:
    """Numbers for one knob setting. All three are {name: array}, in volts."""
    ref = {k: _ac(v) for k, v in ref.items()}
    model = {k: _ac(v) for k, v in model.items()}
    r = {"signals": {}, "bands": [], "response": {}, "distortion": [], "time": {}}
    for name in [n for n, _ in PLAY_LEVELS] + ["held note", "burst then quiet"]:
        m, y = model[name], ref[name]
        gain = float(m @ y / (m @ m + 1e-30))
        r["signals"][name] = {"esr": esr(m, y), "level_db": _db(m.std(), y.std()), "esr_after_gain": esr(gain * m, y),
                              "esr_after_filter": esr(_best_filter(m, y), y), "peak_ratio": float(np.abs(m).max() / (np.abs(y).max() + 1e-30))}
    m, y = model["playing, trained peak"], ref["playing, trained peak"]
    r["delay_samples"] = _delay(m, y)
    f, pmy = signal.csd(m, y, SR, nperseg=8192)
    _, pmm = signal.welch(m, SR, nperseg=8192)
    _, pyy = signal.welch(y, SR, nperseg=8192)
    _, pee = signal.welch(y - m, SR, nperseg=8192)
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        s = (f >= lo) & (f < hi)
        h = pmy[s].sum() / (pmm[s].sum() + 1e-30)
        r["bands"].append({"lo": lo, "hi": hi, "signal_share": float(pyy[s].sum() / pyy.sum()), "error_share": float(pee[s].sum() / (pee.sum() + 1e-30)),
                           "level_db": float(10 * np.log10((pmm[s].sum() + 1e-30) / (pyy[s].sum() + 1e-30))), "phase_deg": float(np.degrees(np.angle(h)))})
    for label, _ in TONE_LEVELS:
        rows = []
        for f0 in FREQS:
            name = f"sine {f0} {label}"
            a, b = _harmonics(ref[name], f0), _harmonics(model[name], f0)
            rows.append({"hz": f0, "gain_db": _db(abs(b[0]), abs(a[0])), "phase_deg": float(np.degrees(np.angle(b[0] / (a[0] + 1e-30))))})
            if f0 in THD_FREQS:
                thd = lambda h: float(np.sqrt(np.sum(np.abs(h[1:]) ** 2)) / (abs(h[0]) + 1e-30))
                r["distortion"].append({"level": label, "hz": f0, "ref_thd": thd(a), "model_thd": thd(b)})
        r["response"][label] = rows
    rms = lambda a, at: float(a[int(at * SR):int(at * SR) + SR // 50].std())
    droop = lambda a: _db(rms(a, 2.9), rms(a, 0.02))
    after = lambda a, at: _db(rms(a, at), rms(a, 0.3))
    r["time"] = {"held_droop_db": {"ref": droop(ref["held note"]), "model": droop(model["held note"])},
                 "recovery_db": [{"after_ms": ms, "ref": after(ref["burst then quiet"], 1.5 + ms / 1000), "model": after(model["burst then quiet"], 1.5 + ms / 1000)}
                                 for ms in (5, 20, 50, 100, 300)]}
    return r


def findings(r: dict) -> list:
    """Plain statements about what is off, worst first. Thresholds are for attention, not pass or fail."""
    out = []
    play = r["signals"]["playing, trained peak"]
    for label, rows in r["response"].items():
        worst = max(rows, key=lambda x: abs(x["gain_db"]))
        if abs(worst["gain_db"]) >= 1.5:
            out.append((abs(worst["gain_db"]), f"Frequency response ({label}): {worst['gain_db']:+.1f} dB at {worst['hz']} Hz."))
        worst = max(rows, key=lambda x: abs(x["phase_deg"]))
        if abs(worst["phase_deg"]) >= 20:
            out.append((abs(worst["phase_deg"]) / 15, f"Phase ({label}): {worst['phase_deg']:+.0f} degrees at {worst['hz']} Hz."))
    band = max(r["bands"], key=lambda b: b["error_share"])
    if band["error_share"] >= 0.4 and band["error_share"] > 2 * band["signal_share"]:
        out.append((3 * band["error_share"], f"{100 * band['error_share']:.0f}% of the error is at {band['lo']}-{band['hi']} Hz, which holds {100 * band['signal_share']:.0f}% of the signal."))
    if play["esr"] > 1e-4 and play["esr_after_filter"] < 0.6 * play["esr"]:
        out.append((4 * (1 - play["esr_after_filter"] / play["esr"]), f"A linear filter would take ESR from {play['esr']:.4f} to {play['esr_after_filter']:.4f}: much of the error is tone, not distortion."))
    if play["esr"] > 1e-4 and play["esr_after_gain"] < 0.7 * play["esr"]:
        out.append((2.0, f"Output level is off by {play['level_db']:+.2f} dB."))
    if abs(r["delay_samples"]) >= 0.5:
        out.append((abs(r["delay_samples"]) * 3, f"Delay: the model is {r['delay_samples']:+.2f} samples from the reference."))
    for label, _ in TONE_LEVELS:
        rows = [d for d in r["distortion"] if d["level"] == label]
        worst = max(rows, key=lambda d: abs(d["model_thd"] - d["ref_thd"]))
        diff = worst["model_thd"] - worst["ref_thd"]
        if abs(diff) >= 0.03 and abs(diff) >= 0.2 * worst["ref_thd"]:
            out.append((abs(diff) * 20, f"Distortion ({label}): {'too much' if diff > 0 else 'too little'} at {worst['hz']} Hz, THD {100 * worst['model_thd']:.1f}% against {100 * worst['ref_thd']:.1f}%."))
    d = r["time"]["held_droop_db"]
    if abs(d["model"] - d["ref"]) >= 0.5:
        out.append((abs(d["model"] - d["ref"]) * 2, f"Held note: level falls {-d['model']:.1f} dB, the reference {-d['ref']:.1f} dB (supply sag or bias shift)."))
    worst = max(r["time"]["recovery_db"], key=lambda x: abs(x["model"] - x["ref"]))
    if abs(worst["model"] - worst["ref"]) >= 1.0:
        out.append((abs(worst["model"] - worst["ref"]), f"Recovery after a loud burst: {worst['model']:+.1f} dB at {worst['after_ms']} ms, the reference {worst['ref']:+.1f} dB."))
    return [text for _, text in sorted(out, key=lambda x: -x[0])]


def markdown(title: str, results: list) -> str:
    """results: [(setting description, analyze() result)], shown in detail for the worst setting."""
    results = sorted(results, key=lambda x: -x[1]["signals"]["playing, trained peak"]["esr"])
    name, r = results[0]
    out = [f"# Error analysis: {title}", "", "## Findings", ""]
    out += [f"- {t}" for t in findings(r)] or ["- Nothing above the reporting thresholds."]
    out += ["", f"Shown for the worst of {len(results)} knob setting(s): {name or 'the model has no knobs'}.", ""]
    if len(results) > 1:
        out += ["| Knob setting | ESR at trained peak | First finding |", "|---|---|---|"]
        out += [f"| {n} | {x['signals']['playing, trained peak']['esr']:.4f} | {(findings(x) or ['-'])[0]} |" for n, x in results]
        out += [""]
    out += ["## By signal", "", "| Signal | ESR | Level dB | ESR after one gain | ESR after best filter | Peak model/reference |", "|---|---|---|---|---|---|"]
    out += [f"| {k} | {v['esr']:.4f} | {v['level_db']:+.2f} | {v['esr_after_gain']:.4f} | {v['esr_after_filter']:.4f} | {v['peak_ratio']:.2f} |" for k, v in r["signals"].items()]
    out += ["", f"## By frequency (playing at the trained peak; delay {r['delay_samples']:+.2f} samples)", "", "| Hz | Share of signal | Share of error | Level dB | Phase deg |", "|---|---|---|---|---|"]
    out += [f"| {b['lo']}-{b['hi']} | {100 * b['signal_share']:.1f}% | {100 * b['error_share']:.1f}% | {b['level_db']:+.2f} | {b['phase_deg']:+.0f} |" for b in r["bands"]]
    labels = list(r["response"])
    out += ["", "## Sine response, model minus reference (dB / degrees)", "", "| Hz | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for i, f in enumerate(FREQS):
        out.append(f"| {f} | " + " | ".join(f"{r['response'][l][i]['gain_db']:+.1f} / {r['response'][l][i]['phase_deg']:+.0f}" for l in labels) + " |")
    out += ["", "## Distortion (THD)", "", "| Level | Hz | Reference | Model |", "|---|---|---|---|"]
    out += [f"| {d['level']} | {d['hz']} | {100 * d['ref_thd']:.1f}% | {100 * d['model_thd']:.1f}% |" for d in r["distortion"]]
    d = r["time"]["held_droop_db"]
    out += ["", "## Over time", "", f"Held 220 Hz note, level from the attack to 2.9 s: reference {d['ref']:+.2f} dB, model {d['model']:+.2f} dB.", "",
            "| After a loud burst | Reference dB | Model dB |", "|---|---|---|"]
    out += [f"| {x['after_ms']} ms | {x['ref']:+.2f} | {x['model']:+.2f} |" for x in r["time"]["recovery_db"]]
    return "\n".join(out) + "\n"


def write(out_dir: Path, title: str, results: list) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(json.dumps({"title": title, "settings": [{"setting": n, **r} for n, r in results]}, indent=1) + "\n")
    path = out_dir / "ERROR_ANALYSIS.md"
    path.write_text(markdown(title, results))
    return path


def _command_renderer(template: str):
    def render(x, tmp: Path):
        sf.write(tmp / "in.wav", x.astype(np.float32), SR, subtype="FLOAT")
        out = tmp / "out.wav"
        out.unlink(missing_ok=True)
        subprocess.run([a.replace("{in}", str(tmp / "in.wav")).replace("{out}", str(out)) for a in shlex.split(template)], check=True, capture_output=True)
        if out.read_bytes()[:4] == b"RIFF":
            return sf.read(out, dtype="float64")[0]
        return np.fromfile(out, np.float32).astype(np.float64)
    return render


def from_commands(ref_cmd: str, model_cmd: str, peak: float, model_scale: float = 1.0) -> list:
    sig = signals(peak)
    x, spans = join(sig)
    with tempfile.TemporaryDirectory() as tmp:
        ref = _command_renderer(ref_cmd)(x, Path(tmp))
        model = _command_renderer(model_cmd)(x, Path(tmp)) * model_scale
    cut = lambda a: {k: a[i:j] for k, (i, j) in spans.items()}
    return [("", analyze(sig, cut(ref), cut(model)))]


def from_release(release_dir: Path, nam: Path = None, binary=None, settings: int = 4) -> list:
    """[(knob setting, analysis)] for a parametric .nam release folder, its largest tier against its circuit."""
    sys.path.insert(0, str(HERE))
    import core_infer
    cfg = json.loads((release_dir / "dataset_config.json").read_text())
    nam = nam or next(iter(sorted(release_dir.glob("*optimal.param.nam")) or sorted(release_dir.glob("*.param.nam"))), None)
    binary = binary or core_infer.find_binary()
    if nam is None or not binary:
        raise RuntimeError("no .param.nam in the folder" if nam is None else "no render_parametric")
    schx = Path(cfg.get("schx") or "")
    if not schx.is_file():
        schx = release_dir / schx.name
    if not schx.is_file():
        raise RuntimeError("the circuit file is not available")
    knobs, bounds = cfg["knobs"], cfg.get("bounds") or {}
    names = [(cfg.get("param_map") or {}).get(k, k) for k in knobs]
    sig = signals(float(cfg["input"]["peak"]))
    x, spans = join(sig)
    cut = lambda a: {k: a[i:j] for k, (i, j) in spans.items()}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sf.write(tmp / "test.wav", x.astype(np.float32), SR, subtype="FLOAT")
        chain = cfg.get("capture_chain")
        gen = [sys.executable, HERE / "gen_dataset_from_schx.py", "--backend", cfg["backend"], "--schx", schx, "--input", tmp / "test.wav",
               "--output", tmp / "ref", "--knobs", ",".join(names), "--random", settings, "--no-anchors", "--skip-transient-check",
               "--edge-fraction", "0.25", "--seed", "1", "--oversample", cfg["oversample"]]
        if cfg["backend"] == "acm":
            gen += ["--iterations", cfg.get("iterations", 256)]
        for k, n in zip(knobs, names):
            lo, hi = bounds.get(k, (0.0, 1.0))
            gen += ["--bounds", f"{n}={lo},{hi}"]
        if cfg.get("fixed_params"):
            gen += ["--fixed-params", cfg["fixed_params"]]
        gen += (["--capture-hp-hz", chain["corner_hz"], "--capture-order", chain["order"]] if chain else ["--no-capture-chain"])
        for cmd in (gen, [sys.executable, HERE / "gen_dataset_from_schx.py", "--combine", tmp / "ref"]):
            r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("the circuit render failed: " + (r.stderr.strip().splitlines() or ["no output"])[-1])
        scale = json.loads((tmp / "ref" / "config.json").read_text())["output_scale"]
        ref = np.load(tmp / "ref" / "outputs.npy", mmap_mode="r")
        rows = sorted(csv.DictReader(open(tmp / "ref" / "params.csv")), key=lambda r: int(r["idx"]))
        n_tiers = len((json.loads(nam.read_text()).get("config") or {}).get("submodels") or [1])
        size = core_infer.tier_sizes(binary, nam, n_tiers, len(knobs))[-1]
        results = []
        for i, row in enumerate(rows):
            cmd = [str(binary), str(nam), str(tmp / "test.wav"), str(tmp / "model.wav"), "--knobs", ",".join(row[n] for n in names)]
            subprocess.run(cmd + (["--size", str(size)] if size is not None else []), check=True, capture_output=True)
            model = sf.read(tmp / "model.wav", dtype="float64")[0] / cfg["output_scale"]
            label = ", ".join(f"{n}={float(row[n]):.2g}" for n in names)
            results.append((label, analyze(sig, cut(np.asarray(ref[i], dtype=np.float64) / scale), cut(model))))
    return results


def table(paths: list) -> str:
    out = ["| Run | Worst ESR at trained peak | After best filter | Delay | First finding |", "|---|---|---|---|---|"]
    for p in paths:
        for f in sorted(Path(p).rglob("error_analysis.json")):
            d = json.loads(f.read_text())
            r = max(d["settings"], key=lambda s: s["signals"]["playing, trained peak"]["esr"])
            s = r["signals"]["playing, trained peak"]
            out.append(f"| {d['title']} | {s['esr']:.4f} | {s['esr_after_filter']:.4f} | {r['delay_samples']:+.2f} | {(findings(r) or ['-'])[0]} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release-dir", type=Path)
    ap.add_argument("--nam", type=Path)
    ap.add_argument("--settings", type=int, default=4, help="knob settings analyzed for a release")
    ap.add_argument("--ref-cmd")
    ap.add_argument("--model-cmd")
    ap.add_argument("--input-peak", type=float, help="trained input peak in volts, with --ref-cmd")
    ap.add_argument("--model-scale", type=float, default=1.0, help="multiplies the model command's output")
    ap.add_argument("--title")
    ap.add_argument("--out-dir", type=Path, help="default: the release folder")
    ap.add_argument("--table", nargs="+", type=Path)
    a = ap.parse_args()
    if a.table:
        print(table(a.table))
        return 0
    if a.release_dir:
        results = from_release(a.release_dir, a.nam, settings=a.settings)
        out_dir, title = a.out_dir or a.release_dir, a.title or f"{a.release_dir.resolve().parent.name} {a.release_dir.resolve().name}"
    elif a.ref_cmd and a.model_cmd and a.input_peak and a.out_dir:
        results = from_commands(a.ref_cmd, a.model_cmd, a.input_peak, a.model_scale)
        out_dir, title = a.out_dir, a.title or a.out_dir.name
    else:
        ap.error("give --release-dir, or --ref-cmd, --model-cmd, --input-peak and --out-dir, or --table")
    path = write(out_dir, title, results)
    print(path.read_text().split("## By signal")[0])
    print(f"full report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
