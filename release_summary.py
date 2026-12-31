#!/usr/bin/env python3
"""Write SUMMARY.md into a release folder: what the model was trained on, its error over the trained knob settings and
the result of the post-training checks. Reads only files already in the folder; what is not there is "not recorded".

  python release_summary.py DIR [DIR ...]

run_pipeline.py writes it with the release folder, and post_train_checks.py rewrites it after CHECKS.md.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

NONE = "not recorded"


def trained_settings(folder: Path):
    """Knob settings rendered for training, from dataset_params.csv (rows that failed to render are not counted)."""
    path = folder / "dataset_params.csv"
    if not path.exists():
        return None
    with open(path, newline="") as fh:
        return sum(1 for row in csv.DictReader(fh) if row.get("ok", "1") not in ("0", "False", "false"))


def combo_stats(path: Path):
    """Statistics of one per_combo_esr_w*.csv: knob columns, then esr."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return None
    knobs, data = rows[0][:-1], [(float(r[-1]), r[:-1]) for r in rows[1:] if r]
    esr = np.array([e for e, _ in data])

    def at(pick):
        _, values = pick(data, key=lambda d: d[0])
        return ", ".join(f"{k}={float(v):.3g}" for k, v in zip(knobs, values))

    return {"count": len(data), "best": esr.min(), "mean": esr.mean(), "median": np.median(esr),
            "p90": np.percentile(esr, 90), "worst": esr.max(), "best_at": at(min), "worst_at": at(max)}


def section(text: str, title: str):
    """The body of one "## title" section of CHECKS.md, or None."""
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else None


def summary(folder: Path) -> str:
    n = trained_settings(folder)
    out = [f"# Release summary: {folder.name}", "",
           f"Knob settings trained on: {n if n is not None else NONE}", "",
           "## Error over the trained knob settings (ESR, lower is better)", ""]
    files = sorted(folder.glob("per_combo_esr_w*.csv"), key=lambda p: int(re.search(r"w(\d+)", p.name).group(1)))
    stats = [(int(re.search(r"w(\d+)", p.name).group(1)), combo_stats(p)) for p in files]
    stats = [(w, s) for w, s in stats if s]
    if not stats:
        out.append(f"Per-setting error: {NONE}.")
    else:
        out += ["| Width | Settings scored | Best | Mean | Median | 90th percentile | Worst |", "|---:|---:|---:|---:|---:|---:|---:|"]
        out += [f"| {w} | {s['count']} | {s['best']:.4f} | {s['mean']:.4f} | {s['median']:.4f} | {s['p90']:.4f} | {s['worst']:.4f} |"
                for w, s in stats]
        out.append("")
        for w, s in stats:
            out += [f"- Width {w}, best at: {s['best_at']}", f"- Width {w}, worst at: {s['worst_at']}"]
    checks = folder / "CHECKS.md"
    text = checks.read_text(errors="replace") if checks.exists() else ""
    gates = section(text, "Gates")
    out += ["", "## Post-training checks", ""]
    if gates is None:
        out.append(f"Gates: {NONE}.")
    else:
        out += [line for line in gates.splitlines() if line.startswith("|")]
        # each gate's own lines: the strict gate's worst raw output peak (how far a runaway goes) and the knob settings
        for name, body in re.findall(r"^([^\n|`]+):\n```\n(.*?)^```", gates, re.M | re.S):
            out += ["", f"{name}:"] + [f"- {line}" for line in dict.fromkeys(body.strip().splitlines())]
    circuit = section(text, "Against the circuit")
    out += ["", "### Against the circuit", "", circuit if circuit else f"{NONE.capitalize()}."]
    return "\n".join(out) + "\n"


def write(folder) -> Path:
    path = Path(folder) / "SUMMARY.md"
    path.write_text(summary(Path(folder)))
    return path


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    for folder in sys.argv[1:]:
        print(write(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
