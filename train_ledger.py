"""Training-time ledger: one record per training segment, kept in the workspace.

A model can be trained in several segments: a run is stopped (STOP file, Ctrl-C, a crash, a
reboot) and later resumed with --resume, possibly many times. Each training launch appends one
segment to <workspace>/train_segments.json, so the total training time and the hardware it ran on
can be reported for the whole model, not just the last segment.
"""
import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

LEDGER_NAME = "train_segments.json"


def ledger_path(workspace):
    return Path(workspace) / LEDGER_NAME


def load_segments(workspace):
    """All recorded segments, oldest first. Missing or unreadable ledger -> []."""
    p = ledger_path(workspace)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    return data.get("segments", []) if isinstance(data, dict) else []


def append_segment(workspace, segment):
    """Append one segment. The write is atomic (temp file, then rename), so an interrupted
    write cannot leave a truncated ledger behind."""
    segs = load_segments(workspace)
    segs.append(segment)
    p = ledger_path(workspace)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"segments": segs}, indent=2) + "\n")
    tmp.replace(p)


@contextmanager
def training_segment(workspace, *, trainer, accelerator, resume=None):
    """Time one training launch and record it, whether it finishes, fails, or is interrupted.

    `exit` is 0 on success, the exit code on sys.exit, or the exception name otherwise.
    The exception is re-raised unchanged."""
    seg = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "trainer": trainer,
        "accelerator": accelerator,
        "resume_from": str(resume) if resume else None,
        "seconds": None,
        "exit": None,
    }
    t0 = time.time()
    try:
        yield seg
        seg["exit"] = 0
    except SystemExit as e:
        seg["exit"] = e.code if e.code is not None else 0
        raise
    except BaseException as e:  # KeyboardInterrupt, crashes
        seg["exit"] = type(e).__name__
        raise
    finally:
        seg["seconds"] = round(time.time() - t0, 1)
        append_segment(workspace, seg)


def total_seconds(segments):
    """Sum of recorded segment durations, or None when there are no timed segments."""
    timed = [s["seconds"] for s in segments if isinstance(s.get("seconds"), (int, float))]
    return sum(timed) if timed else None


def manifest_lines(segments, fmt_dur):
    """Markdown lines for the release manifest's training-time section."""
    total = total_seconds(segments)
    n = len(segments)
    if total is None:
        return ["- **Total training time**: unknown (no timed training segment recorded)"]
    plural = "" if n == 1 else "s"
    lines = [f"- **Total training time**: {fmt_dur(total)} ({n} segment{plural})"]
    if n > 1:
        for i, s in enumerate(segments, 1):
            dur = fmt_dur(s["seconds"]) if isinstance(s.get("seconds"), (int, float)) else "unknown"
            how = f"resumed from {s['resume_from']}" if s.get("resume_from") else "fresh start"
            lines.append(f"  - segment {i}: {s.get('started', '?')}, {dur}, {how}, "
                         f"exit {s.get('exit')}, on {s.get('accelerator', 'unknown')}")
    return lines
