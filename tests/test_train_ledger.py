"""Training-time ledger: segments accumulate across stops and resumes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_ledger as tl  # noqa: E402


def _fmt(secs):
    secs = int(round(secs))
    return f"{secs // 3600}h {(secs % 3600) // 60}m {secs % 60}s"


def test_missing_ledger_is_empty(tmp_path):
    assert tl.load_segments(tmp_path) == []
    assert tl.total_seconds([]) is None
    assert tl.manifest_lines([], _fmt) == ["- **Total training time**: unknown (no timed training segment recorded)"]


def test_segments_accumulate_across_stop_and_resume(tmp_path):
    # fresh start, stopped; resumed; stopped again; resumed to completion
    with tl.training_segment(tmp_path, trainer="cpu", accelerator="none (CPU trainer)") as s:
        s["x"] = 1
    with tl.training_segment(tmp_path, trainer="cpu", accelerator="none (CPU trainer)", resume="ck/latest.ckpt"):
        pass
    with tl.training_segment(tmp_path, trainer="cpu", accelerator="none (CPU trainer)", resume="ck/latest.ckpt"):
        pass
    segs = tl.load_segments(tmp_path)
    assert len(segs) == 3
    assert [s["resume_from"] for s in segs] == [None, "ck/latest.ckpt", "ck/latest.ckpt"]
    assert all(s["exit"] == 0 for s in segs)
    total = tl.total_seconds(segs)
    assert total == pytest.approx(sum(s["seconds"] for s in segs), abs=0.01)
    lines = tl.manifest_lines(segs, _fmt)
    assert lines[0].startswith("- **Total training time**: ") and lines[0].endswith("(3 segments)")
    assert len(lines) == 4  # total + one line per segment
    assert "resumed from ck/latest.ckpt" in lines[2]


def test_failed_segment_is_recorded_and_reraised(tmp_path):
    with pytest.raises(SystemExit):
        with tl.training_segment(tmp_path, trainer="cpu", accelerator="x"):
            raise SystemExit(3)
    segs = tl.load_segments(tmp_path)
    assert len(segs) == 1 and segs[0]["exit"] == 3 and segs[0]["seconds"] is not None


def test_interrupted_segment_is_recorded_and_reraised(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with tl.training_segment(tmp_path, trainer="torch", accelerator="Apple GPU (MPS/Metal)"):
            raise KeyboardInterrupt()
    segs = tl.load_segments(tmp_path)
    assert len(segs) == 1 and segs[0]["exit"] == "KeyboardInterrupt"


def test_failed_segments_count_toward_no_total_but_keep_their_time(tmp_path):
    # a segment with no recorded duration does not break the total
    tl.append_segment(tmp_path, {"seconds": None, "exit": 1, "accelerator": "x"})
    tl.append_segment(tmp_path, {"seconds": 60.0, "exit": 0, "accelerator": "x"})
    assert tl.total_seconds(tl.load_segments(tmp_path)) == 60.0


def test_single_segment_manifest_line_has_no_per_segment_list(tmp_path):
    tl.append_segment(tmp_path, {"started": "t", "seconds": 90.0, "exit": 0, "accelerator": "x", "resume_from": None})
    lines = tl.manifest_lines(tl.load_segments(tmp_path), _fmt)
    assert lines == ["- **Total training time**: 0h 1m 30s (1 segment)"]
