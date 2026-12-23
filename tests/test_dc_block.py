"""core_infer.dc_block: the PyTorch gates must end every model in the product's 20 Hz DC blocker."""
import numpy as np
import pytest
import torch

import core_infer

SR = core_infer.SR
A = 1.0 - 2.0 * np.pi * 20.0 / SR


def _reference(x):
    y, xp, yp = np.zeros(len(x)), 0.0, 0.0
    for i, v in enumerate(np.asarray(x, dtype=np.float64)):
        yp = v - xp + A * yp
        xp = v
        y[i] = yp
    return y


def test_matches_the_one_pole_recursion_the_core_runs():
    x = np.random.default_rng(1).normal(size=2000).astype(np.float32)
    assert np.allclose(core_infer.dc_block(x), _reference(x), atol=1e-5)


def test_a_constant_decays_to_zero_and_the_first_sample_passes_through():
    y = core_infer.dc_block(np.full(SR * 2, 0.25, dtype=np.float32))
    assert y[0] == pytest.approx(0.25) and abs(y[-1]) < 1e-3


def test_torch_and_numpy_agree_along_the_last_axis():
    x = np.random.default_rng(2).normal(size=(3, 1, 500)).astype(np.float32)
    t = core_infer.dc_block(torch.from_numpy(x))
    assert isinstance(t, torch.Tensor) and t.shape == (3, 1, 500)
    assert np.allclose(t.numpy(), core_infer.dc_block(x), atol=1e-5)


def test_a_dc_offset_moves_a_peak_the_way_the_5150_window_did():
    # 30 Hz tone riding on a small offset: removing the offset changes the peak, which is why the gates cannot skip the blocker
    t = np.arange(SR * 3) / SR
    x = (0.9 * np.sin(2 * np.pi * 30 * t) + 0.04).astype(np.float32)
    assert np.abs(core_infer.dc_block(x)[SR:]).max() != pytest.approx(np.abs(x[SR:]).max(), rel=1e-3)


def test_find_binary_takes_the_newest_candidate_not_the_first(tmp_path, monkeypatch):
    import os
    old = tmp_path / "old" / "render_parametric"
    new = tmp_path / "new" / "render_parametric"
    for p, t in ((old, 1_000_000), (new, 2_000_000)):
        p.parent.mkdir()
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
        os.utime(p, (t, t))
    monkeypatch.delenv(core_infer.ENV_VAR, raising=False)
    monkeypatch.setattr(core_infer.shutil, "which", lambda *_a, **_k: None)
    monkeypatch.setattr(core_infer, "_candidates", lambda: iter([old, new]))
    assert core_infer.find_binary() == str(new.resolve())
