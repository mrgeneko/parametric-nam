"""check_input_headroom: the saturation probe goes through prepare_excitation's shared setup and
cache, and the verdict is the excitation peak against the onset. Backend and sweep are stubbed
here (the real renderer is not needed to test the wiring and the verdict)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import check_input_headroom as cih  # noqa: E402
import find_saturation_point as fsp  # noqa: E402
import prepare_excitation as pe  # noqa: E402


@pytest.fixture
def wav(tmp_path):
    import numpy as np
    import soundfile as sf
    p = tmp_path / "exc.wav"
    sf.write(str(p), np.array([0.0, 0.5, -1.0, 0.25], dtype=np.float32), 48000, subtype="FLOAT")
    return p   # peak 1.0 V


def _config(tmp_path, wav):
    c = tmp_path / "amp.config.toml"
    c.write_text(f'schx = "{tmp_path / "amp.acmod"}"\ninput = "{wav}"\nbackend = "acm"\n'
                 f'oversample = 2\n\n[knobs]\nGain = [0.0, 1.0]\n')
    return c


def _run(monkeypatch, tmp_path, wav, onset, *extra):
    seen = {}
    def fake_setup(args):
        seen["backend"], seen["oversample"] = args.backend, args.oversample
        return ("BK", b"id", "extra", {"Gain": [0.0, 1.0]}, {"Mode": 1.0}, 0.0, "amp", None)
    def fake_sat(backend, params, tmp, **kw):
        seen["params"] = dict(params)
        return {"onset_99pct_input_v": onset, "ceiling_rms": 1.0, "ceiling_at_input_v": 2.0, "curve": []}
    monkeypatch.setattr(pe, "_setup", fake_setup)
    monkeypatch.setattr(fsp, "find_saturation_point", fake_sat)
    monkeypatch.setattr(fsp, "findpeak_cache_key", lambda *a: tmp_path / "miss.json")
    monkeypatch.setattr(fsp, "cache_findpeak", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["check_input_headroom.py", "--config",
                                      str(_config(tmp_path, wav)), *extra])
    return cih.main(), seen


def test_excitation_reaching_the_onset_is_ok(monkeypatch, tmp_path, wav, capsys):
    rc, seen = _run(monkeypatch, tmp_path, wav, onset=1.0)
    assert rc == 0 and "OK" in capsys.readouterr().out
    assert seen["backend"] == "acm" and seen["params"] == {"Gain": 0.5, "Mode": 1.0}


def test_excitation_well_under_the_onset_warns(monkeypatch, tmp_path, wav, capsys):
    rc, _ = _run(monkeypatch, tmp_path, wav, onset=2.0)     # 1.0 / 2.0 = 50% < 80% margin
    assert rc == 1 and "WARN" in capsys.readouterr().out


def test_no_onset_in_range_is_reported_not_scored(monkeypatch, tmp_path, wav, capsys):
    rc, _ = _run(monkeypatch, tmp_path, wav, onset=None)
    assert rc == 1 and "no saturation onset" in capsys.readouterr().out
