"""Setup renders nothing and never overwrites an edited config; grid_adequacy builds its own probe input when needed."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import grid_adequacy
import scaffold_config as sc


@pytest.fixture
def setup(tmp_path, monkeypatch):
    schx = tmp_path / "amp.schx"
    schx.write_text("<Schematic/>")
    wav = tmp_path / "sweep.wav"
    sf.write(wav, np.zeros(4800, dtype="float32"), 48000)
    rendered = []
    monkeypatch.setattr(sc, "parse_schx_controls", lambda p: {"gain": "Gain", "tone": "Tone"})
    monkeypatch.setattr(sc, "_prepare_excitation", lambda *a, **k: rendered.append("excitation") or False)
    monkeypatch.setattr(sc, "_measure_oversample", lambda *a, **k: rendered.append("oversample") or (4, "measured"))

    def run(*extra, backend="acm"):
        monkeypatch.setattr(sys, "argv", ["scaffold_config.py", "--schx", str(schx), "--backend", backend,
                                          "--input", str(wav), "--output", str(tmp_path / "c.toml"), *extra])
        sc.main()
        return tmp_path / "c.toml"

    return run, rendered, wav


@pytest.mark.parametrize("backend", ["acm", "livespice"])
def test_setup_sizes_the_excitation_by_default(setup, capsys, backend):
    run, rendered, wav = setup
    config = run(backend=backend)
    assert rendered == ["excitation"]          # sizing is the default now (step 4 of the plan)
    assert str(wav) in config.read_text()      # the fixture's sizing fails, so input stays on the raw clip
    assert "failed or produced no output" in capsys.readouterr().out
    if backend == "livespice":
        assert "NOT MEASURED" in config.read_text()


@pytest.mark.parametrize("backend", ["acm", "livespice"])
def test_skip_prepare_excitation_renders_nothing_and_prints_the_command(setup, capsys, backend):
    run, rendered, wav = setup
    config = run("--skip-prepare-excitation", backend=backend)
    assert rendered == []
    assert str(wav) in config.read_text()
    assert "prepare_excitation.py" in capsys.readouterr().out
    assert not config.with_suffix(".sized.json").exists()


def test_a_successful_sizing_records_the_grid_it_used(setup, monkeypatch):
    run, rendered, wav = setup
    import scaffold_config as sc2

    def sized(config, sweep, out, *a, **k):
        out.write_bytes(b"x")
        return True
    monkeypatch.setattr(sc2, "_prepare_excitation", sized)
    config = run(backend="acm")
    import json
    rec = json.loads(config.with_suffix(".sized.json").read_text())
    assert rec["knobs"] == ["Gain", "Tone"]
    assert set(rec["grid"]) == {"Gain", "Tone"} and all(len(v) >= 2 for v in rec["grid"].values())
    assert rec["backend"] == "acm" and rec["excitation"].endswith("_excitation.wav")


def test_all_in_one_keeps_the_old_behaviour(setup):
    run, rendered, _ = setup
    run("--all-in-one", backend="livespice")
    assert rendered == ["oversample", "excitation"]


def test_an_edited_config_is_not_overwritten(setup):
    run, _, _ = setup
    config = run()
    config.write_text("# my edits\n")
    with pytest.raises(SystemExit, match="not overwriting"):
        run()
    assert config.read_text() == "# my edits\n"
    run("--force")
    assert "my edits" not in config.read_text()


def test_provisional_excitation_leaves_the_config_alone(tmp_path, monkeypatch):
    config = tmp_path / "c.toml"
    config.write_text('input = "sweep.wav"\n')
    sweep = tmp_path / "sweep.wav"
    sf.write(sweep, np.zeros(4800, dtype="float32"), 48000)
    calls = []

    def fake(cmd):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--output") + 1])
        Path(cmd[cmd.index("--config") + 1]).write_text("repointed")
        out.write_bytes(b"x")
        out.with_suffix(".recipe.json").write_text("{}")
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(grid_adequacy.subprocess, "run", fake)
    wav = grid_adequacy.provisional_excitation(config, "acm", sweep)
    assert wav.name == "c_provisional_excitation.wav"
    assert config.read_text() == 'input = "sweep.wav"\n'
    assert sorted(p.name for p in tmp_path.glob(".*")) == []
    assert grid_adequacy.provisional_excitation(config, "acm", sweep) == wav and len(calls) == 1
