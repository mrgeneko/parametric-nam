"""Tests for tools/aggregate_grid.py: the floored and energy-weighted definitions, on hand-checkable data."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _run(results: dict, *extra) -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "r.json"
        p.write_text(json.dumps(results))
        out = subprocess.run([sys.executable, str(TOOLS / "aggregate_grid.py"), str(p), *extra],
                             capture_output=True, text=True, check=True)
        return out.stdout


def _row(stdout: str, key: str) -> list[float]:
    line = next(l for l in stdout.splitlines() if l.split()[:1] == [key])
    return [float(x) for x in line.split()[1:]]


def test_energy_weighted_and_floored_on_a_small_grid():
    # two grid points, two passes each. Entry = [error energy, target energy].
    combos = [[0.0], [0.0], [1.0], [1.0]]
    model = [[1.0, 10.0], [1.0, 10.0], [4.0, 4.0], [0.0, 1.0]]
    res = {"combos": combos, "knob_order": ["k"], "per_entry": {"m": model}}
    out = _run(res, "--floor", "0")
    fl, ew, _, _ = _row(out, "m")
    # floor 0: per-window ESR is err/energy -> 0.1, 0.1, 1.0, 0.0; mean 0.3
    assert fl == pytest.approx(0.3)
    # energy-weighted: total err 6 over total energy 25
    assert ew == pytest.approx(6.0 / 25.0)


def test_floor_limits_a_quiet_window():
    # the first window has almost no target energy; the floor, 0.05 x the mean target energy, bounds its ESR
    combos = [[0.0], [1.0]]
    quiet, loud = [1e-6, 1e-6], [1.0, 10.0]
    res = {"combos": combos, "knob_order": ["k"], "per_entry": {"m": [quiet, loud]}}
    fl, _, _, _ = _row(_run(res), "m")
    mean_energy = (quiet[1] + loud[1]) / 2
    quiet_floored = quiet[0] / (0.05 * mean_energy + 1e-12)
    loud_floored = loud[0] / max(loud[1], 0.05 * mean_energy)
    assert quiet[0] / quiet[1] == pytest.approx(1.0)      # unfloored, the quiet window scores 1.0
    assert quiet_floored < 0.01                            # floored, it does not
    assert fl == pytest.approx((quiet_floored + loud_floored) / 2, abs=5e-5)   # printed to 4 decimals


def test_baseline_reports_paired_difference():
    combos = [[0.0], [1.0]]
    res = {"combos": combos, "knob_order": ["k"],
           "per_entry": {"base": [[1.0, 1.0], [1.0, 1.0]], "better": [[0.5, 1.0], [0.5, 1.0]]}}
    out = _run(res, "--floor", "0", "--baseline", "base")
    assert "better: lower at 2 of 2" in out
    assert "paired diff mean -0.5000" in out
