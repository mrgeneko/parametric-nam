"""Tests for strict_gate.py: the limiter-off, trained-grid, ceiling-based release gate."""
import csv
import json
import sys

import numpy as np
import pytest
import soundfile as sf

import strict_gate
from test_scan_film_runaway import _write_nam

SR = 48000


def _bundle(tmp_path, with_grid=True):
    path, _ = _write_nam(tmp_path, lora_rank=0, widths=(4,), num_params=2)
    if with_grid:
        with open(path.parent / "dataset_params.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["knob0", "knob1"])
            for a in (0.2, 0.8):
                for b in (0.3, 0.9):
                    w.writerow([a, b])
    (path.parent / "dataset_config.json").write_text(json.dumps({"input": {"peak": 2.0}}))
    rng = np.random.default_rng(0)
    clip = path.parent / "clip.wav"
    sf.write(clip, (0.5 * rng.standard_normal(12 * SR)).astype(np.float32), SR)
    return path, clip


def _run(monkeypatch, nam, clip, *extra):
    if "--engine" not in extra:
        extra = (*extra, "--engine", "torch")     # the synthetic test models are not real .nam files for the core
    argv = ["strict_gate.py", "--nam", str(nam), "--reference", str(clip), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    return strict_gate.main()


def test_passes_when_ceiling_is_far_above_output(tmp_path, monkeypatch, capsys):
    nam, clip = _bundle(tmp_path)
    assert _run(monkeypatch, nam, clip, "--ceiling", "1e9") == 0
    out = capsys.readouterr().out
    assert "STRICT GATE: PASS" in out and "limiter OFF" in out


def test_fails_when_any_window_exceeds_ceiling(tmp_path, monkeypatch, capsys):
    nam, clip = _bundle(tmp_path)
    assert _run(monkeypatch, nam, clip, "--ceiling", "1e-9") == 1
    out = capsys.readouterr().out
    assert "STRICT GATE: FAIL" in out and "FAIL" in out


def test_refuses_the_hypercube_without_a_trained_grid(tmp_path, monkeypatch, capsys):
    nam, clip = _bundle(tmp_path, with_grid=False)
    assert _run(monkeypatch, nam, clip, "--ceiling", "1e9") == 2
    assert "Refusing to run on the 0/1 hypercube" in capsys.readouterr().err


def test_reads_the_trained_grid_from_the_bundle(tmp_path):
    nam, _ = _bundle(tmp_path)
    corners, src = strict_gate._trained_grid(str(nam), ["knob0", "knob1"], None)
    assert len(corners) == 4
    assert "dataset_params.csv" in src


# ---------------------------------------------------------------- worker processes

def _many_corner_bundle(tmp_path, n=23):
    """A bundle whose grid is larger than one slice, so several slices (and several workers) are exercised."""
    nam, clip = _bundle(tmp_path)
    with open(nam.parent / "dataset_params.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["knob0", "knob1"])
        for i in range(n):
            w.writerow([round(0.05 + 0.9 * i / (n - 1), 4), round(0.95 - 0.8 * i / (n - 1), 4)])
    return nam, clip


def _verdict_lines(out):
    """The printed lines that carry the verdict, without the line that names the worker count."""
    return [ln for ln in out.splitlines() if "worker process" not in ln]


@pytest.mark.parametrize("ceiling", ["1e-9", "0.05"])
def test_workers_do_not_change_the_output(tmp_path, monkeypatch, capsys, ceiling):
    nam, clip = _many_corner_bundle(tmp_path)
    codes, outs = [], []
    for w in ("1", "2"):
        codes.append(_run(monkeypatch, nam, clip, "--ceiling", ceiling, "--batch-size", "2", "--workers", w))
        outs.append(_verdict_lines(capsys.readouterr().out))
    assert codes[0] == codes[1]
    assert outs[0] == outs[1]


def test_one_worker_runs_in_this_process(tmp_path, monkeypatch, capsys):
    nam, clip = _many_corner_bundle(tmp_path)
    def no_pool(*a, **k):
        raise AssertionError("a pool was started for --workers 1")
    monkeypatch.setattr(strict_gate.multiprocessing, "get_context", no_pool)
    assert _run(monkeypatch, nam, clip, "--ceiling", "1e9", "--workers", "1") == 0
    assert "1 worker process" in capsys.readouterr().out


def test_workers_default_to_the_cpu_count_capped(monkeypatch):
    monkeypatch.setattr(strict_gate.os, "sched_getaffinity", lambda _: set(range(32)), raising=False)
    assert strict_gate._auto_workers() == strict_gate.DEFAULT_MAX_WORKERS
    monkeypatch.setattr(strict_gate.os, "sched_getaffinity", lambda _: {0, 1}, raising=False)
    assert strict_gate._auto_workers() == 2


# ---------------------------------------------------------------- reusing the stability scan's peaks

import scan_film_runaway


def _scan(monkeypatch, nam, clip, out, *extra):
    monkeypatch.setattr(sys, "argv", ["scan_film_runaway.py", "--nam", str(nam), "--reference", str(clip),
                                      "--peaks-out", str(out), "--workers", "1", "--engine", "torch", *extra])
    return scan_film_runaway.main()


def _lines(out):
    return [ln for ln in out.splitlines() if ln.strip().startswith(("tier", "STRICT")) or "-- clip" in ln]


@pytest.mark.parametrize("ceiling", ["1e9", "1e-9", "0.05"])
def test_reused_peaks_give_the_same_verdict_as_computing(tmp_path, monkeypatch, capsys, ceiling):
    nam, clip = _many_corner_bundle(tmp_path)
    peaks = tmp_path / "peaks.npz"
    _scan(monkeypatch, nam, clip, peaks)
    capsys.readouterr()
    code_a = _run(monkeypatch, nam, clip, "--ceiling", ceiling, "--workers", "1")
    computed = _lines(capsys.readouterr().out)
    code_b = _run(monkeypatch, nam, clip, "--ceiling", ceiling, "--workers", "1", "--peaks-from", str(peaks))
    out = capsys.readouterr().out
    assert code_a == code_b
    assert _lines(out) == computed
    assert "reusing the saved window peaks" in out
    assert "tasks on" not in out            # nothing was recomputed


def test_a_peak_file_for_another_model_is_ignored(tmp_path, monkeypatch, capsys):
    nam, clip = _many_corner_bundle(tmp_path)
    peaks = tmp_path / "peaks.npz"
    _scan(monkeypatch, nam, clip, peaks)
    other = tmp_path / "other"; other.mkdir()
    nam2, clip2 = _many_corner_bundle(other)
    nam2.write_bytes(nam2.read_bytes() + b" ")          # a different file, same grid and clip
    capsys.readouterr()
    _run(monkeypatch, nam2, clip2, "--ceiling", "1e9", "--workers", "1", "--peaks-from", str(peaks))
    out = capsys.readouterr().out
    assert "different nam_sha256" in out and "reusing" not in out and "tasks on" in out


def test_a_peak_file_for_another_clip_is_ignored(tmp_path, monkeypatch, capsys):
    nam, clip = _many_corner_bundle(tmp_path)
    peaks = tmp_path / "peaks.npz"
    _scan(monkeypatch, nam, clip, peaks)
    clip2 = tmp_path / "clip2.wav"
    sf.write(clip2, (0.4 * np.random.default_rng(5).standard_normal(12 * SR)).astype(np.float32), SR)
    capsys.readouterr()
    _run(monkeypatch, nam, clip2, "--ceiling", "1e9", "--workers", "1", "--peaks-from", str(peaks))
    out = capsys.readouterr().out
    assert "reference_sha256" in out and "reusing" not in out


def test_an_unreadable_peak_file_falls_back_to_computing(tmp_path, monkeypatch, capsys):
    nam, clip = _many_corner_bundle(tmp_path)
    bad = tmp_path / "bad.npz"; bad.write_bytes(b"not an npz")
    assert _run(monkeypatch, nam, clip, "--ceiling", "1e9", "--workers", "1", "--peaks-from", str(bad)) == 0
    assert "cannot be read" in capsys.readouterr().out


# ---------------------------------------------------------------- NeuralAmpModelerCore engine (a stand-in render_parametric)

import core_infer

FAKE = '''#!{py}
import sys, numpy as np, soundfile as sf
a = sys.argv[1:]
nam, inp, out = a[0], a[1], a[2]
knobs = [float(v) for v in a[a.index("--knobs") + 1].split(",")]
if "--size" in a:
    print("slimmable size ratio=%s  allowed sizes=[0.5,1]" % a[a.index("--size") + 1], file=sys.stderr)
x, sr = sf.read(inp, dtype="float32")
gain = 2.0 * knobs[0] * (0.5 if "--size" in a and float(a[a.index("--size") + 1]) < 1 else 1.0)
y = (x * gain).astype(np.float32)
y[: int(0.3 * sr)] = 99.0           # the knob-smoothing ramp: the head of every render, which must not count
if knobs[0] > 0.99:
    y[int(3 * sr)] = float("nan")   # a blow-up
sf.write(out, y, sr, subtype="FLOAT")
'''


@pytest.fixture
def fake_core(tmp_path):
    p = tmp_path / "render_parametric"
    p.write_text(FAKE.format(py=sys.executable))
    p.chmod(0o755)
    return str(p)


def test_core_window_peaks_skip_the_lead_in_and_match_the_expected_gain(tmp_path, fake_core):
    x = (0.25 * np.sin(np.arange(12 * SR) * 0.01)).astype(np.float32)
    mat = core_infer.window_peaks(fake_core, "m.nam", x, [(0.2, 0.0), (0.4, 0.0)], 5.0, workers=2)
    assert mat.shape == (2, 3)                                    # 12 s of 5 s windows -> 2 whole + the 2 s tail, judged (padded)
    for row, k in zip(mat, (0.2, 0.4)):
        for c in range(2):
            want = np.abs(x[c * 5 * SR:(c + 1) * 5 * SR]).max() * 2 * k
            assert row[c] == pytest.approx(want, rel=1e-5)        # the 99.0 ramp was dropped


def test_core_treats_a_non_finite_output_as_an_infinite_peak(tmp_path, fake_core):
    x = np.full(12 * SR, 0.1, dtype=np.float32)
    mat = core_infer.window_peaks(fake_core, "m.nam", x, [(1.0, 0.0), (0.5, 0.0)], 5.0, workers=1)
    assert np.isinf(mat[0, 0]) and np.isfinite(mat[1]).all()      # the nan landed at 3 s of the clip


def test_core_tier_sizes(tmp_path, fake_core):
    assert core_infer.tier_sizes(fake_core, "m.nam", 1, 2) == [None]
    assert core_infer.tier_sizes(fake_core, "m.nam", 2, 2) == [0.5, 1.0]
    with pytest.raises(RuntimeError):
        core_infer.tier_sizes(fake_core, "m.nam", 3, 2)


def test_engine_selection(monkeypatch, fake_core, tmp_path):
    assert core_infer.resolve_engine("torch") == ("torch", None)
    monkeypatch.setenv("RENDER_PARAMETRIC", fake_core)
    assert core_infer.resolve_engine("auto") == ("core", str(__import__("pathlib").Path(fake_core).resolve()))
    monkeypatch.setenv("RENDER_PARAMETRIC", str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        core_infer.resolve_engine("auto")                         # a path that was given and does not work is an error
    monkeypatch.delenv("RENDER_PARAMETRIC")
    monkeypatch.setattr(core_infer, "find_binary", lambda explicit=None: None)
    assert core_infer.resolve_engine("auto") == ("torch", None)
    with pytest.raises(ValueError):
        core_infer.resolve_engine("core")


def test_strict_gate_on_the_core_engine(tmp_path, monkeypatch, capsys, fake_core):
    nam, clip = _many_corner_bundle(tmp_path)
    monkeypatch.setenv("RENDER_PARAMETRIC", fake_core)
    monkeypatch.setattr(strict_gate.core_infer, "tier_sizes", lambda *a, **k: [None])
    assert _run(monkeypatch, nam, clip, "--engine", "core", "--ceiling", "1e9", "--workers", "2") == 0
    assert "inference engine: core" in capsys.readouterr().out
    assert _run(monkeypatch, nam, clip, "--engine", "core", "--ceiling", "1e-9", "--workers", "2") == 1
    assert "STRICT GATE: FAIL" in capsys.readouterr().out


def test_peaks_from_another_engine_are_not_reused(tmp_path, monkeypatch, capsys, fake_core):
    nam, clip = _many_corner_bundle(tmp_path)
    peaks = tmp_path / "peaks.npz"
    _scan(monkeypatch, nam, clip, peaks)                          # saved by the torch engine
    monkeypatch.setenv("RENDER_PARAMETRIC", fake_core)
    monkeypatch.setattr(strict_gate.core_infer, "tier_sizes", lambda *a, **k: [None])
    capsys.readouterr()
    _run(monkeypatch, nam, clip, "--engine", "core", "--ceiling", "1e9", "--workers", "2", "--peaks-from", str(peaks))
    out = capsys.readouterr().out
    assert "different engine" in out and "reusing" not in out


# ---------------------------------------------------------------- the gpu engine (a stand-in pnam-train --scan)

FAKE_SCAN = '''#!{py}
import sys, numpy as np, soundfile as sf
a = sys.argv[1:]
if "--scan" not in a:
    sys.exit(2)
def arg(n): return a[a.index(n) + 1]
if {fail}:
    print("Vulkan: no device", file=sys.stderr); sys.exit(1)
x, sr = sf.read(arg("--clip"), dtype="float32")
rows = [[float(v) for v in ln.split(",")] for ln in open(arg("--corners")).read().split() if ln]
chunk = int(round(float(arg("--chunk-s")) * sr)); n = len(x) // chunk
out = np.zeros(({tiers}, len(rows), n), dtype=np.float32)
for t, tier_gain in enumerate((0.5, 1.0)[2 - {tiers}:]):
    for i, k in enumerate(rows):
        y = (x * 2.0 * k[0] * tier_gain * {skew}).astype(np.float32)
        if k[0] > 0.99:
            y[int(3 * sr)] = float("nan")
        for w in range(n):
            seg = np.abs(y[w * chunk:(w + 1) * chunk])
            out[t, i, w] = np.inf if not np.isfinite(seg).all() else seg.max()
np.save(arg("--out"), out)
'''


def _fake_scan(tmp_path, skew=0.99, fail=False, tiers=2, name="pnam-train"):
    p = tmp_path / name
    p.write_text(FAKE_SCAN.format(py=sys.executable, skew=skew, fail=fail, tiers=tiers))
    p.chmod(0o755)
    return str(p)


def test_gpu_peaks_read_the_scan_file(tmp_path):
    x = (0.25 * np.sin(np.arange(12 * SR) * 0.01)).astype(np.float32)
    mat = core_infer.gpu_peaks(_fake_scan(tmp_path, skew=1.0), "m.nam", x, [(0.2, 0.0), (0.4, 0.0)], 5.0)
    assert mat.shape == (2, 2, 3)                                  # 2 whole windows + the padded tail
    assert mat[1, 1, 0] == pytest.approx(np.abs(x[:5 * SR]).max() * 2 * 0.4, rel=1e-5)
    assert mat[0, 1, 0] == pytest.approx(mat[1, 1, 0] * 0.5, rel=1e-5)


def test_gpu_peaks_report_a_failed_scan(tmp_path):
    x = np.zeros(12 * SR, dtype=np.float32)
    with pytest.raises(RuntimeError, match="no device"):
        core_infer.gpu_peaks(_fake_scan(tmp_path, fail=True), "m.nam", x, [(0.2, 0.0)], 5.0)


def test_screen_and_confirm_replaces_only_the_corners_near_the_ceiling(tmp_path, fake_core):
    x = np.full(12 * SR, 0.25, dtype=np.float32)
    knobs = [(0.2, 0.0), (0.4, 0.0), (0.6, 0.0)]             # core peaks (tier 2) 0.1, 0.2, 0.3; the fake GPU reads 1% low
    notes = []
    mats = core_infer.tier_peaks("m.nam", x, knobs, 5.0, 2, 2, fake_core, _fake_scan(tmp_path), ceiling=0.3, workers=1,
                                 log=notes.append)
    assert len(mats) == 2
    assert mats[1][0, 0] == pytest.approx(0.1 * 0.99, rel=1e-4)       # below 0.8 x ceiling = 0.24: the GPU's number stands
    assert mats[1][1, 0] == pytest.approx(0.2 * 0.99, rel=1e-4)
    assert mats[1][2, 0] == pytest.approx(0.3, rel=1e-4)              # above it: re-rendered, now the core's exact number
    assert any("1 of 3 corners" in n for n in notes)


def test_a_blow_up_on_the_gpu_is_confirmed_on_the_core(tmp_path, fake_core):
    x = np.full(12 * SR, 0.1, dtype=np.float32)
    with pytest.raises(RuntimeError, match="tier"):                   # the scan wrote two tiers for a one-tier model
        core_infer.tier_peaks("m.nam", x, [(1.0, 0.0)], 5.0, 1, 2, fake_core, _fake_scan(tmp_path), workers=1)
    mats = core_infer.tier_peaks("m.nam", x, [(1.0, 0.0), (0.5, 0.0)], 5.0, 2, 2, fake_core, _fake_scan(tmp_path), workers=1,
                                 log=lambda *_: None)
    assert np.isinf(mats[1][0, 0]) and np.isfinite(mats[1][1]).all()


def test_auto_falls_back_to_the_core_when_the_gpu_scan_fails(tmp_path, fake_core):
    x = np.full(12 * SR, 0.1, dtype=np.float32)
    bad = _fake_scan(tmp_path, fail=True)
    notes = []
    mats = core_infer.tier_peaks("m.nam", x, [(0.2, 0.0)], 5.0, 2, 2, fake_core, bad, gpu_required=False, log=notes.append)
    assert mats[1][0, 0] == pytest.approx(0.1 * 2 * 0.2, rel=1e-5) and any("GPU scan failed" in n for n in notes)
    with pytest.raises(RuntimeError):
        core_infer.tier_peaks("m.nam", x, [(0.2, 0.0)], 5.0, 2, 2, fake_core, bad, gpu_required=True)


def test_gpu_without_a_core_uses_the_gpu_numbers(tmp_path):
    x = np.full(12 * SR, 0.1, dtype=np.float32)
    notes = []
    mats = core_infer.tier_peaks("m.nam", x, [(0.2, 0.0)], 5.0, 2, 2, None, _fake_scan(tmp_path, skew=1.0), log=notes.append)
    assert mats[1][0, 0] == pytest.approx(0.04, rel=1e-5) and any("not confirmed" in n for n in notes)


def test_engine_selection_with_the_gpu(monkeypatch, fake_core, tmp_path):
    scan = _fake_scan(tmp_path)
    assert core_infer.resolve_engine("gpu", fake_core, scan) == ("gpu", str(__import__("pathlib").Path(fake_core).resolve()))
    monkeypatch.delenv("PNAM_TRAIN", raising=False)
    _which = __import__("shutil").which
    monkeypatch.setattr(core_infer.shutil, "which", lambda n: None if n == "pnam-train" else _which(n))
    with pytest.raises(ValueError):
        core_infer.resolve_engine("gpu", fake_core)
    with pytest.raises(ValueError):
        core_infer.find_pnam_train(str(tmp_path / "missing"))
    monkeypatch.undo()
    monkeypatch.setenv("PNAM_TRAIN", scan)
    monkeypatch.setenv("RENDER_PARAMETRIC", fake_core)
    monkeypatch.setattr(core_infer, "_cpu_count", lambda: 12)
    assert core_infer.resolve_engine("auto", fake_core)[0] == "core"          # a strong CPU: the core, not the GPU
    monkeypatch.setattr(core_infer, "_cpu_count", lambda: 3)
    assert core_infer.resolve_engine("auto", fake_core)[0] == "gpu"           # a weak one: the GPU first
    monkeypatch.delenv("PNAM_TRAIN")
    monkeypatch.setattr(core_infer.shutil, "which", lambda n: None if n == "pnam-train" else _which(n))
    assert core_infer.resolve_engine("auto", fake_core)[0] == "core"          # no pnam-train: the core


def test_strict_gate_on_the_gpu_engine(tmp_path, monkeypatch, capsys, fake_core):
    nam, clip = _many_corner_bundle(tmp_path)
    scan = _fake_scan(tmp_path, skew=1.0, tiers=1)
    monkeypatch.setenv("RENDER_PARAMETRIC", fake_core)
    monkeypatch.setenv("PNAM_TRAIN", scan)
    monkeypatch.setattr(strict_gate.core_infer, "tier_sizes", lambda *a, **k: [None])
    assert _run(monkeypatch, nam, clip, "--engine", "gpu", "--ceiling", "1e9", "--workers", "2") == 0
    assert "inference engine: gpu" in capsys.readouterr().out
    assert _run(monkeypatch, nam, clip, "--engine", "gpu", "--ceiling", "1e-9", "--workers", "2") == 1
    assert "STRICT GATE: FAIL" in capsys.readouterr().out
