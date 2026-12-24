"""burst_probe.py: the frequency grid, the clip layout, and the verdict arithmetic. The renders themselves need the core
and are exercised by release_run.sh; here a fake peak matrix stands in for them.

See burst_probe.py.
"""
import numpy as np
import pytest

from burst_probe import (ON_MS, PLATEAU_EDGES_MS, PLATEAU_FRACS, PLATEAU_HOLDS_MS, SLOT_S, SR, build_clip, build_plateau_clip,
                         burst_freqs, summarise)


def test_grid_is_a_twelfth_of_an_octave_from_80_to_6000():
    f = burst_freqs(80.0, 6000.0)
    assert f[0] == 80.0 and f[-1] <= 6000.0 < f[-1] * 2 ** (1 / 12)
    assert np.allclose(f[1:] / f[:-1], 2 ** (1 / 12))


def test_clip_has_one_slot_per_frequency_and_phase_and_hard_gates_each_burst():
    freqs = burst_freqs(100.0, 400.0)
    clip, labels = build_clip(freqs, 1.5)
    n_slot, n_on = int(SLOT_S * SR), int(ON_MS / 1000 * SR)
    assert len(labels) == 2 * len(freqs) and len(clip) == n_slot * len(labels)
    for i in range(len(labels)):
        slot = clip[i * n_slot:(i + 1) * n_slot]
        assert np.all(slot[n_on:] == 0)
        assert np.abs(slot[:n_on]).max() == pytest.approx(1.5, rel=1e-3)
    # sine starts at zero, cosine starts with a full-height step
    assert abs(clip[0]) < 1e-6 and clip[n_slot] == pytest.approx(1.5, rel=1e-6)


def test_summarise_counts_bursts_over_the_ceiling_and_names_the_worst():
    corners = [("a", [0.1]), ("b", [0.9])]
    labels = [(100.0, 0), (100.0, 1), (200.0, 0), (200.0, 1)]
    mat = np.array([[0.5, 0.6, 0.7, 0.4], [0.5, 9.0, 2.5, 0.4]])
    worst, n_over, rows, bad = summarise(mat, corners, labels, 2.0)
    assert worst == 9.0 and n_over == 2 and bad == [100.0, 200.0]
    assert rows[0] == (9.0, "b", 100.0)


def test_summarise_is_clean_when_nothing_exceeds_the_ceiling():
    worst, n_over, _, bad = summarise(np.full((1, 2), 1.9), [("a", [0.5])], [(100.0, 0), (100.0, 1)], 2.0)
    assert n_over == 0 and bad == [] and worst == pytest.approx(1.9)


def test_plateau_clip_has_one_slot_per_level_sign_hold_and_edge_and_holds_the_level_flat():
    clip, labels = build_plateau_clip(3.0)
    n_slot = int(SLOT_S * SR)
    assert len(labels) == len(PLATEAU_FRACS) * 2 * len(PLATEAU_HOLDS_MS) * len(PLATEAU_EDGES_MS)
    assert len(clip) == len(labels) * n_slot
    for k, (amp, hold, edge) in enumerate(labels):
        slot = clip[k * n_slot:(k + 1) * n_slot]
        assert np.abs(slot).max() == pytest.approx(abs(amp), rel=1e-4)
        assert np.sign(slot[np.abs(slot).argmax()]) == np.sign(amp)
        held = np.flatnonzero(np.abs(slot) > abs(amp) * 0.999)
        assert len(held) >= int(SR * hold / 1000.0) - 2                   # the level is held for the whole hold
        assert np.abs(slot[int(SR * (hold + 2 * edge) / 1000.0) + 4:]).max() == 0.0   # then silence to the end of the slot


def test_plateau_levels_reach_the_trained_peak_in_both_signs():
    clip, labels = build_plateau_clip(2.5)
    amps = sorted({round(a, 6) for a, _, _ in labels})
    assert amps[0] == pytest.approx(-2.5) and amps[-1] == pytest.approx(2.5)
    assert min(abs(a) for a in amps) == pytest.approx(PLATEAU_FRACS[0] * 2.5)
