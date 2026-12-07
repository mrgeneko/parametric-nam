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
