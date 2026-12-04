"""The release chart's circuit curve must come from the renderer the dataset was made with."""
import json
import sys

import numpy as np
import pytest
import soundfile as sf

import gen_dataset_from_schx as gen
import plot_tone_response as chart


@pytest.mark.parametrize("backend,expected", [("acm", "acm"), ("cm", "acm"), ("livespice", "livespice"),
                                              (None, "livespice"), ("ngspice", None), ("ngspice-deck", None), ("capture", None)])
def test_overlay_backend_follows_the_dataset(backend, expected):
    assert chart.overlay_backend({"backend": backend} if backend else {}) == expected


def test_acm_settings_maps_names_snaps_switches_and_keeps_fixed_params():
    params = chart.acm_settings({"gain": 0.25, "mode": 0.4}, "Level=1.0", {"gain": "Drive", "mode": "Mode"}, {"Mode": (3, False)})
    assert params == "Level=1.0,Drive=0.25,Mode=0.5"
    assert chart.acm_settings({"mode": 1.4}, "", {"mode": "Mode"}, {"Mode": (3, True)}) == "Mode=1"


@pytest.fixture
def circuit(tmp_path, monkeypatch):
    """A schematic with a current .acmod and a stub acm_run that records its command line."""
    schx = tmp_path / "amp.schx"
    schx.write_text("<Schematic/>")
    (tmp_path / "amp.acmod").write_text(json.dumps({
        "source": {"sha256": gen._file_sha256(schx)},
        "circuit": {"parameters": [{"name": "Drive"}]}}))
    stub = tmp_path / "acm_run"
    stub.write_text(f"""#!{sys.executable}
import json, sys, shutil
a = sys.argv[1:]
if a:
    open({str(tmp_path / 'argv.json')!r}, 'w').write(json.dumps(a))
    shutil.copy(a[1], a[2])
    if '--metrics' in a:
        open(a[a.index('--metrics') + 1], 'w').write(json.dumps({{'divergences': 0, 'dc_converged': 1, 'severe': 0}}))
""")
    stub.chmod(0o755)
    for name in ("ACM_RUN", "ACM_TABLES"):
        monkeypatch.setattr(gen, name, getattr(gen, name))
    monkeypatch.setattr(gen, "ACM_STEPS", dict(gen.ACM_STEPS))
    monkeypatch.setattr(gen, "ACM_EMITTED_LIB", None)
    monkeypatch.setattr(gen, "_acm_prepared_state_usable", lambda schx: False)
    monkeypatch.delenv("ACM_EMITTED_LIB", raising=False)
    return schx, stub, tmp_path


def test_render_acm_uses_the_datasets_settings(circuit):
    schx, stub, tmp = circuit
    cfg = {"backend": "acm", "render_fingerprint": {"acm": {"tables": "off"}}}
    chart.setup_acm(str(stub), str(schx), cfg)
    wav = tmp / "sweep.wav"
    sf.write(wav, np.zeros(64, dtype=np.float32), 48000, subtype="FLOAT")
    y = chart.render_acm(str(schx), str(wav), "Drive=0.5", "S1", 4, 128, str(tmp))
    argv = json.loads((tmp / "argv.json").read_text())
    assert len(y) == 64
    for flag, value in (("--os", "4"), ("--iterations", "128"), ("--tables", "off"), ("--output", "S1"),
                        ("--resampler", "fir-linear"), ("--knob", "Drive=0.5")):
        assert argv[argv.index(flag) + 1] == value


def test_a_stale_circuit_file_gives_no_overlay(circuit):
    schx, stub, _ = circuit
    schx.write_text("<Schematic edited='yes'/>")
    with pytest.raises(RuntimeError, match="STALE"):
        chart.setup_acm(str(stub), str(schx), {"backend": "acm"})
