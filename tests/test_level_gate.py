"""level_gate.py: a compressive model passes; one that runs away near 1 V (the Mark V failure) fails."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import level_gate as lg
import pytest


class _Amp(torch.nn.Module):
    """tanh saturation: compressive at every level."""
    def forward(self, x, cond):
        return torch.tanh(20 * x)


class _Runaway(torch.nn.Module):
    """Well-behaved until the input peak passes 0.6, then explodes (the Mark V signature)."""
    def forward(self, x, cond):
        pk = x.abs().amax(dim=-1, keepdim=True)
        return torch.tanh(20 * x) * torch.where(pk > 0.6, torch.full_like(pk, 1e4), torch.ones_like(pk))


def _run(model):
    ll = lg.levels()
    out, peak = lg.sweep(model, [[0.5], [0.0], [1.0]], ll)
    return ll, out, peak, lg.judge(ll, out, peak, ["a", "b", "c"], 15.0, 2.0)


def test_compressive_model_passes():
    ll, out, peak, fails = _run(_Amp())
    assert fails == []
    assert out[0].max() - out[0].min() < 40


def test_runaway_model_fails_on_expansion_and_ceiling():
    ll, out, peak, fails = _run(_Runaway())
    kinds = {f[0] for f in fails}
    assert kinds == {"expansion", "ceiling"}
    assert out[0].max() - out[0].min() > 90


def test_silence_does_not_count_as_expansion():
    ll = lg.levels()
    row = np.full(len(ll), -200.0); row[-1] = -10.0
    assert lg.expansion_db(ll, row)[0] == 0.0


# ---------------------------------------------------------------- the gpu engine (a stand-in pnam-train --scan)

FAKE_SCAN = '''#!{py}
import sys, numpy as np, soundfile as sf
a = sys.argv[1:]
def arg(n): return a[a.index(n) + 1]
x, sr = sf.read(arg("--clip"), dtype="float32")
rows = [[float(v) for v in ln.split(",")] for ln in open(arg("--corners")).read().split() if ln]
chunk = int(round(float(arg("--chunk-s")) * sr)); n = len(x) // chunk
out = np.zeros((1, len(rows), n), dtype=np.float32)
for i, k in enumerate(rows):
    y = x.astype(np.float64) * 3.0 * k[0]
    for w in range(n):
        seg = y[w * chunk:(w + 1) * chunk]
        out[0, i, w] = np.sqrt((seg ** 2).mean()) if arg("--stat") == "rms" else np.abs(seg).max()
np.save(arg("--out"), out)
'''


def test_sweep_gpu_reads_the_steady_window_of_every_level(tmp_path):
    import sys
    p = tmp_path / "pnam-train"
    p.write_text(FAKE_SCAN.format(py=sys.executable))
    p.chmod(0o755)
    ll = [-40.0, -20.0, 0.0]
    out_db, peak = lg.sweep_gpu(str(p), "m.nam", 0, [[0.5], [1.0]], ll)
    assert out_db.shape == peak.shape == (2, 3)
    for ki, k in enumerate((0.5, 1.0)):
        for li, lv in enumerate(ll):
            tail = lg._tone(lv)[-lg.STEADY:].astype(np.float64) * 3.0 * k
            assert out_db[ki, li] == pytest.approx(10 * np.log10((tail ** 2).mean()), abs=1e-3)
            assert peak[ki, li] == pytest.approx(np.abs(tail).max(), rel=1e-4)


def test_level_gate_refuses_gpu_without_pnam_train(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PNAM_TRAIN", raising=False)
    monkeypatch.setattr(lg.core_infer.shutil, "which", lambda n: None)
    assert lg.main(["--nam", str(tmp_path / "x.nam"), "--engine", "gpu"]) == 2


def test_knob_sets_are_the_raw_values_inside_the_trained_range(tmp_path):
    """A model trained on 0.1..1.0 takes knob values 0.1..1.0, not 0..1: the gate must not hand it 0.0 for its lowest edge."""
    import json
    nam = tmp_path / "m_optimal.param.nam"
    params = [{"name": "Dist", "min": 0.1, "max": 1.0, "default": 0.55}, {"name": "Tone", "min": 0.2, "max": 0.9, "default": 0.5}]
    nam.write_text(json.dumps({"config": {"submodels": [{"model": {"config": {"parametric": {"parameters": params}}}}]}}))
    (tmp_path / "dataset_params.csv").write_text("idx,Dist,Tone\n0,0.1,0.2\n1,0.55,0.5\n2,1.0,0.9\n")
    sets, src = lg.knob_sets_for(str(nam), ["Dist", "Tone"], 64)
    got = {label: vals for label, vals in sets}
    assert got["all min"] == [0.1, 0.2] and got["all max"] == [1.0, 0.9] and got["default knobs"] == [0.55, 0.5]
    trained = [vals for label, vals in sets if label not in ("default knobs", "all min", "all max")]
    assert trained == [[0.1, 0.2], [0.55, 0.5], [1.0, 0.9]]
    assert min(min(v) for v in trained) >= 0.1


def test_core_sweep_reads_the_steady_tail_at_every_level_and_knob(tmp_path):
    # the stand-in renderer multiplies its input by 2 x knob, so a linear gain must show the level one-for-one
    from test_strict_gate import FAKE
    p = tmp_path / "render_parametric"
    p.write_text(FAKE.format(py=sys.executable))
    p.chmod(0o755)
    levels_ = [-20.0, -10.0]
    knobs = [[0.2], [0.5]]
    out_db, peak = lg.sweep_core(str(p), tmp_path / "m.nam", None, knobs, levels_, workers=2)
    assert out_db.shape == (2, 2) and peak.shape == (2, 2)
    for k, kv in enumerate(knobs):
        for li, lv in enumerate(levels_):
            want = lg._rms_db(lg._tone(lv)[-lg.STEADY:]) + 20 * np.log10(2 * kv[0])
            assert out_db[k, li] == pytest.approx(want, abs=0.05)
