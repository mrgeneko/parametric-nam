"""combine() must not hold one open file per corner.

Regression: combine() kept every np.load(mmap_mode='r') array alive at once, so each corner held
a file descriptor. A grid of 257+ corners then failed with "Too many open files" under the
256-descriptor default on macOS, after all 729 renders had finished (7-knob dataset, 2026-12-11).

The test runs combine() in a subprocess with the soft descriptor limit set to 256 and a grid
of 300 corners, so it fails on the old code and passes on the fix.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
N_COMBOS = 300
N_SAMPLES = 64

SCRIPT = r"""
import resource, sys
from pathlib import Path
resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
sys.path.insert(0, sys.argv[1])
import gen_dataset_from_schx as g
g.combine(Path(sys.argv[2]), output_peak=0.9, normalize=True)
"""


def _make_dataset(root: Path):
    sig = root / "sig"
    rows = ["idx,ok,peak,error"]
    for i in range(N_COMBOS):
        d = sig / f"{i // 100:02d}"
        d.mkdir(parents=True, exist_ok=True)
        data = np.full(N_SAMPLES, (i + 1) * 0.01, dtype=np.float32)
        np.save(d / f"{i:06d}.npy", data)
        rows.append(f"{i},1,{(i + 1) * 0.01:.4f},")
    (root / "params.csv").write_text("\n".join(rows) + "\n")
    (root / "config.json").write_text(json.dumps({}))


def test_combine_handles_more_corners_than_descriptor_limit(tmp_path):
    _make_dataset(tmp_path)
    proc = subprocess.run([sys.executable, "-c", SCRIPT, str(REPO), str(tmp_path)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]

    out = np.load(tmp_path / "outputs.npy", mmap_mode="r")
    assert out.shape == (N_COMBOS, N_SAMPLES)
    # Normalized so the loudest corner (peak N_COMBOS * 0.01) lands on output_peak 0.9.
    scale = 0.9 / (N_COMBOS * 0.01)
    expected = np.array([(i + 1) * 0.01 * scale for i in range(N_COMBOS)], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(out[:, 0]), expected, rtol=1e-5)
    assert not list((tmp_path / "sig").rglob("*.npy")), "source files should be consumed"


def test_npy_length_reads_header_only(tmp_path):
    sys.path.insert(0, str(REPO))
    import gen_dataset_from_schx as g
    p = tmp_path / "x.npy"
    np.save(p, np.zeros(12345, dtype=np.float32))
    assert g._npy_length(p) == 12345
