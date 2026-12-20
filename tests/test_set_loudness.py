"""set_loudness.py rewrites only the loudness metadata (container and every submodel), never the weights."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import set_loudness as sl


def test_patch_changes_only_loudness(tmp_path, monkeypatch):
    nam = tmp_path / "m.param.nam"
    d = {"metadata": {"loudness": -18.0, "gain": 0.5, "name": "x"},
         "config": {"submodels": [{"model": {"metadata": {"loudness": -18.0}, "weights": [0.1, 0.2]}},
                                  {"model": {"metadata": {"loudness": -18.0}, "weights": [0.3]}}]},
         "weights": [0.1]}
    nam.write_text(json.dumps(d))
    monkeypatch.setattr(sl, "measure", lambda p, r=None: -11.25)
    old, new = sl.patch(nam, backup=True)
    assert (old, new) == (-18.0, -11.25)
    e = json.loads(nam.read_text())
    assert e["metadata"]["loudness"] == -11.25 and e["metadata"]["gain"] == 0.5
    assert [s["model"]["metadata"]["loudness"] for s in e["config"]["submodels"]] == [-11.25, -11.25]
    assert e["config"]["submodels"][0]["model"]["weights"] == [0.1, 0.2] and e["weights"] == [0.1]
    assert json.loads((tmp_path / "m.param.nam.orig").read_text())["metadata"]["loudness"] == -18.0


def test_dry_run_leaves_file(tmp_path, monkeypatch):
    nam = tmp_path / "m.param.nam"
    nam.write_text(json.dumps({"metadata": {"loudness": -18.0}, "config": {"submodels": []}}))
    before = nam.read_text()
    monkeypatch.setattr(sl, "measure", lambda p, r=None: -9.0)
    assert sl.patch(nam, dry_run=True) == (-18.0, -9.0)
    assert nam.read_text() == before


def test_supports_option_reads_help(tmp_path):
    import cpu_trainer
    exe = tmp_path / "fake-train"
    exe.write_text("#!/bin/sh\necho 'usage: --loudness-ref WAV --epochs N'\n")
    exe.chmod(0o755)
    assert cpu_trainer.supports_option(str(exe), "--loudness-ref")
    assert not cpu_trainer.supports_option(str(exe), "--no-such-flag")
