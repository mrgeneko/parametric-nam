"""shorten_sweep.py keeps the blocks that differ, not a prefix."""
import numpy as np

import shorten_sweep as s

SR = 48000


def _sweep():
    """40 s: 10 s of quiet low tone, 10 s loud high tone, 10 s noise, 10 s quiet low tone again."""
    t = np.arange(10 * SR) / SR
    rng = np.random.default_rng(0)
    return np.concatenate([0.05 * np.sin(2 * np.pi * 110 * t), 0.6 * np.sin(2 * np.pi * 5000 * t),
                           0.2 * rng.standard_normal(10 * SR), 0.05 * np.sin(2 * np.pi * 110 * t)]).astype(np.float32)


def test_selection_covers_every_distinct_section_where_a_prefix_cannot():
    x = _sweep()
    f = s.block_features(x, SR, 2.0)
    kept = s.select_blocks(f, 8)                                   # 16 s of 40 s
    sections = {j // 5 for j in kept}                              # 5 blocks per 10 s section
    assert {1, 2} <= sections                                      # the loud-tone and noise sections are kept
    assert s.coverage(f, kept)[2] < s.coverage(f, list(range(8)))[2]


def test_join_is_continuous_and_has_no_gap(tmp_path):
    x = _sweep()
    f = s.block_features(x, SR, 2.0)
    kept = s.select_blocks(f, 8)
    y, runs = s.join_blocks(x, SR, 2.0, kept, 25.0)
    assert abs(len(y) / SR - 16.0) < 0.1 * len(runs)               # one crossfade per join shortens it a little
    assert np.isfinite(y).all() and np.abs(y).max() <= np.abs(x).max() * 1.05
