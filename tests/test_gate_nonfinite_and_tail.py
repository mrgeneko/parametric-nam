"""Gate gaps found in the 2026-12-24 review: a non-finite output on a PyTorch path must be an infinite peak (NaN > ceiling is False,
so it used to pass), and the clip's last partial window must be judged (floor(len/chunk) dropped up to a window of it).
See core_infer.torch_peaks, core_infer.pad_to_chunks, level_gate.judge."""
import numpy as np
import pytest
import torch

import core_infer
import level_gate
from core_infer import SR
from tests.test_strict_gate import fake_core  # noqa: F401  (the stand-in render_parametric fixture)


def test_pad_to_chunks_rounds_up_with_silence_and_keeps_whole_clips():
    x = np.ones(10, dtype=np.float32)
    y = core_infer.pad_to_chunks(x, 4)
    assert len(y) == 12 and y[:10].tolist() == [1.0] * 10 and y[10:].tolist() == [0.0, 0.0]
    assert core_infer.pad_to_chunks(x[:8], 4) is not None and len(core_infer.pad_to_chunks(x[:8], 4)) == 8


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_torch_peaks_make_a_non_finite_sample_an_infinite_peak(bad):
    out = torch.zeros(3, 1, 2000)
    out[1, 0, 500] = bad                       # row 1 overflows, rows 0 and 2 are quiet
    out[2, 0, 100] = 0.5
    pk = core_infer.torch_peaks(out)
    assert torch.isinf(pk[1]) and float(pk[0]) < 1e-6 and 0.4 < float(pk[2]) < 0.6


def test_torch_peaks_of_a_finite_output_are_the_dc_blocked_peak():
    t = np.arange(4800) / SR
    out = torch.from_numpy((0.7 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)).view(1, 1, -1)
    assert float(core_infer.torch_peaks(out)[0]) == pytest.approx(0.7, rel=0.02)


def test_the_level_gate_fails_a_non_finite_peak_and_a_nan_peak():
    levels = [-30.0, -20.0, -10.0]
    out_db = np.array([[-40.0, -30.0, -20.0]] * 2)
    peak = np.array([[0.1, 0.2, np.nan], [0.1, 0.2, np.inf]])
    fails = level_gate.judge(levels, out_db, peak, ["nan", "inf"], 3.0, 2.0)
    assert {f[1] for f in fails if f[0] == "ceiling"} == {"nan", "inf"}


def test_core_window_peaks_judge_the_last_partial_window(tmp_path, fake_core):   # noqa: F811
    x = np.zeros(int(SR * 11.0), dtype=np.float32)
    x[int(SR * 10.5)] = 0.4                    # inside the 1 s that floor(11 / 5) = 2 windows would drop
    mat = core_infer.window_peaks(fake_core, "m.nam", x, [(1.0, 0.0)], 5.0, workers=1)
    assert mat.shape == (1, 3) and mat[0, 2] == pytest.approx(0.8, rel=1e-3)   # gain 2.0 * knob 1.0... stand-in's x * gain


def test_gpu_peaks_confirmed_only_above_a_higher_ceiling_are_not_reused_at_a_lower_one(tmp_path, capsys):
    import strict_gate
    from scan_film_runaway import peaks_fingerprint, save_peaks
    nam = tmp_path / "m.nam"; nam.write_text("{}")
    ref = tmp_path / "r.wav"; ref.write_bytes(b"x")
    x = np.ones(100, dtype=np.float32)
    mats = [np.zeros((2, 3))]
    for confirmed, ceiling, reused in ((2.4, 1.0, False), (0.8, 1.0, True), (None, 1.0, False), (2.4, 3.0, True)):
        f = tmp_path / "p.npz"
        save_peaks(str(f), mats, str(nam), str(ref), x, 15.0, 5.0, ["a", "b"], "gpu", confirmed_above=confirmed)
        got = strict_gate._reusable_peaks(str(f), str(nam), str(ref), x, 15.0, 5.0, ["a", "b"], 1, "gpu", ceiling)
        assert (got is not None) == reused, (confirmed, ceiling)
    save_peaks(str(f), mats, str(nam), str(ref), x, 15.0, 5.0, ["a", "b"], "core")
    assert strict_gate._reusable_peaks(str(f), str(nam), str(ref), x, 15.0, 5.0, ["a", "b"], 1, "core", 1.0) is not None
