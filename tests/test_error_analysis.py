"""error_analysis finds the fault that was put into a synthetic model."""
import numpy as np
from scipy import signal

import error_analysis as ea

SIG = ea.signals(1.0, clip=np.clip(np.random.default_rng(1).standard_normal(3 * ea.SR) / 3, -1, 1))


def amp(x):
    return np.tanh(2 * x)


def peak_filter(x, f0, q, db):
    a, w = 10 ** (db / 40), 2 * np.pi * f0 / ea.SR
    alpha = np.sin(w) / (2 * q)
    return signal.lfilter([1 + alpha * a, -2 * np.cos(w), 1 - alpha * a], [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a], x)


def run(ref, model):
    return ea.analyze(SIG, {k: ref(v) for k, v in SIG.items()}, {k: model(v) for k, v in SIG.items()})


def test_identical_model_has_no_findings():
    r = run(amp, amp)
    assert ea.findings(r) == []
    assert r["signals"]["playing, trained peak"]["esr"] < 1e-12


def test_missing_resonance_is_located():
    r = run(lambda x: peak_filter(amp(x), 100, 4, 9), amp)
    text = " ".join(ea.findings(r))
    assert "at 100 Hz" in text and "linear filter" in text


def test_delay_and_level_are_reported():
    r = run(amp, lambda x: 1.3 * np.concatenate([np.zeros(3), amp(x)[:-3]]))
    assert abs(r["delay_samples"] - 3) < 0.1
    assert any("Delay" in t for t in ea.findings(r))
    assert abs(r["signals"]["playing, trained peak"]["level_db"] - 2.28) < 0.1


def test_report_and_table(tmp_path):
    r = run(amp, lambda x: np.clip(2 * x, -0.9, 0.9))
    ea.write(tmp_path, "toy", [("Drive=0.5", r)])
    assert "Distortion" in (tmp_path / "ERROR_ANALYSIS.md").read_text()
    assert "| toy |" in ea.table([tmp_path])
