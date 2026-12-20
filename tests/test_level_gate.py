"""level_gate.py: a compressive model passes; one that runs away near 1 V (the Mark V failure) fails."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import level_gate as lg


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
