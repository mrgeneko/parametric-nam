"""Integration test: the real pnam-train, on a small generated dataset.

Skipped unless a real pnam-train is found (PNAM_TRAIN, or pnam-train on PATH) and it sits next to pnam-toy-dataset,
which generates the toy dataset. Both come from mrgeneko/parametric-nam-cpu-trainer (see docs/scripts.md).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import cpu_trainer


def _real_binary():
    env = os.environ.get("PNAM_TRAIN")
    path = Path(os.path.expanduser(env)) if env else Path(shutil.which("pnam-train") or "")
    if not path.is_file() or not os.access(path, os.X_OK):
        return None
    toy = path.parent / "pnam-toy-dataset"
    return (path, toy) if toy.is_file() and os.access(toy, os.X_OK) else None


_BINS = _real_binary()
pytestmark = pytest.mark.skipif(_BINS is None, reason="needs a real pnam-train and pnam-toy-dataset (see docs/scripts.md)")

TRAIN_FLAGS = [
    "--epochs", "2", "--steps-per-epoch", "5", "--crop-len", "2048", "--holdout-frac", "0",
    "--val-split", "0.2", "--val-passes", "2", "--widths", "4", "--cond-hidden", "8", "--threads", "1",
]


def test_find_binary_accepts_the_real_trainer():
    assert cpu_trainer.find_binary(str(_BINS[0])) == str(_BINS[0].resolve())


def test_real_trainer_writes_model_metrics_and_split(tmp_path):
    binary, toy = _BINS
    dataset = tmp_path / "data"
    subprocess.run([str(toy), str(dataset)], check=True, capture_output=True, timeout=300)

    ck = tmp_path / "ck"
    ck.mkdir()
    out = tmp_path / "model.param.nam"
    r = subprocess.run(
        [str(binary), "--dataset", str(dataset), "--output", str(out), "--checkpoint-dir", str(ck), *TRAIN_FLAGS],
        capture_output=True, text=True, timeout=900,
    )
    assert r.returncode == 0, r.stderr[-2000:]

    assert out.is_file() and out.stat().st_size > 0
    metrics = (ck / "metrics.csv").read_text().splitlines()
    assert metrics[0].startswith("epoch") and len(metrics) >= 3
    assert "val_esr" in metrics[0]

    import json
    split = json.loads((ck / "val_split.json").read_text())
    assert split["val_passes"] == 2
    assert len(split["val_combos"]) > 0
    assert all(len(c["starts"]) == 2 for c in split["val_combos"])
