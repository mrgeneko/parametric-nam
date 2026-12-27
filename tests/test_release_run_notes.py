"""release_run.sh must write down which gates ran (2026-12-24 review): the *_NOTE strings it assigns used to go nowhere, so a
--skip-stability bundle looked like a fully gated one, and a failed gate left a complete bundle with no marker."""
import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "release_run.sh"


def test_the_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_every_gate_note_that_is_assigned_is_written_into_the_manifest():
    text = SCRIPT.read_text()
    assigned = set(re.findall(r"^\s*([A-Z]+_NOTE)=", text, re.M)) - {"COMPOSITE_NOTE"}
    assert {"STRICT_NOTE", "LEVEL_NOTE", "BURST_NOTE", "ENGINE_NOTE"} <= assigned  # STABILITY_NOTE removed with the scan (2026-12-25)
    section = text[text.index("## Gate results"):]
    for name in assigned:
        assert f"${{{name}:-" in section, f"{name} is assigned but never written to MANIFEST.md"


def test_a_failed_gate_marks_the_staged_bundle_and_the_best_snapshots_are_declared_ungated():
    text = SCRIPT.read_text()
    assert "GATES_FAILED" in text and "trap 'rc=$?" in text
    assert "NOT scanned or gated" in text


def test_a_level_gate_crash_is_not_reported_as_a_level_gate_failure():
    text = SCRIPT.read_text()
    assert 'grep -q "LEVEL GATE: FAIL" "$LEVEL_OUT"' in text
