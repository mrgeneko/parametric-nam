"""Properties scaffold_config.py's placeholder-grid generation and TOML-splice helpers
must have. The grid math encodes real, empirically-found density needs (see README's
scaffold_config.py section): a gain/volume knob's audible character changes fastest near the
bottom of its range, and a second point just below max stabilizes that grid cell -- these
tests lock in the actual numbers, not just "some grid comes out."

See scaffold_config.py.
"""
import numpy as np
import pytest

from scaffold_config import (
    DEFAULT_GRID_POINTS,
    _format_knob_kind,
    _format_knobs,
    _grid_for_kind,
    _replace_line,
    _replace_table,
)


class TestToneKnobGrid:
    """hi/lo/mid: still evenly spaced (no observed need for endpoint density), but narrowed
    to [0.2, 0.8] -- the fully-CCW/CW extremes rarely hold a tone stack's interesting
    behavior."""

    @pytest.mark.parametrize("kind", ["hi", "lo", "mid"])
    def test_narrowed_range(self, kind):
        pts = _grid_for_kind(kind, 3)
        assert pts[0] == 0.2
        assert pts[-1] == 0.8

    @pytest.mark.parametrize("kind", ["hi", "lo", "mid"])
    def test_evenly_spaced(self, kind):
        pts = _grid_for_kind(kind, 5)
        gaps = np.diff(pts)
        assert np.allclose(gaps, gaps[0]), "tone knob grid must stay evenly spaced"

    def test_point_count_matches_grid_points(self):
        assert len(_grid_for_kind("hi", 4)) == 4

    def test_minimum_two_points(self):
        assert len(_grid_for_kind("hi", 1)) == 2, "n_points < 2 must still give a usable grid"


class TestGainVolumeKnobGrid:
    """drive/rms: NOT evenly spaced -- fixed density anchors at the bottom (where a gain
    knob's character changes fastest) and a stabilizing point just below the top, on top of
    a --grid-points evenly-spaced baseline across the full [0.1, 1.0] range."""

    @pytest.mark.parametrize("kind", ["drive", "rms"])
    def test_required_anchors_present(self, kind):
        pts = _grid_for_kind(kind, 3)
        for anchor in (0.1, 0.15, 0.25, 0.50, 0.75, 0.90, 1.0):
            assert anchor in pts, f"{kind} grid missing required anchor {anchor}: {pts}"

    @pytest.mark.parametrize("kind", ["drive", "rms"])
    def test_range_is_point_one_to_one(self, kind):
        pts = _grid_for_kind(kind, 3)
        assert pts[0] == 0.1, "gain/volume grid starts at 0.1, not 0.0"
        assert pts[-1] == 1.0

    @pytest.mark.parametrize("kind", ["drive", "rms"])
    def test_sorted_ascending_no_duplicates(self, kind):
        pts = _grid_for_kind(kind, 5)
        assert pts == sorted(pts)
        assert len(pts) == len(set(pts))

    def test_larger_grid_points_adds_real_middle_coverage(self):
        """A larger --grid-points should add genuine middle-of-range points, not just
        repeat the fixed anchors -- otherwise --grid-points would be a no-op for this kind."""
        small = _grid_for_kind("drive", 3)
        large = _grid_for_kind("drive", 9)
        assert len(large) > len(small)

    def test_default_matches_documented_seven_point_anchor_set(self):
        """At or below DEFAULT_GRID_POINTS, drive/rms returns exactly its 7 fixed anchors --
        no baseline linspace point gets unioned in. Denser than the old 6-point default now
        that --shard makes a denser default grid affordable (see _grid_for_kind's docstring)."""
        expected = [0.1, 0.15, 0.25, 0.50, 0.75, 0.90, 1.0]
        assert _grid_for_kind("drive", 3) == expected
        assert _grid_for_kind("drive", DEFAULT_GRID_POINTS) == expected
        assert _grid_for_kind("drive", 2) == expected, "below-default should still be exactly the anchors"


class TestUnclassifiedKnobGrid:
    """No role match: legacy behavior, evenly spaced full [0, 1] range."""

    def test_full_range(self):
        pts = _grid_for_kind(None, 3)
        assert pts[0] == 0.0
        assert pts[-1] == 1.0

    def test_evenly_spaced(self):
        pts = _grid_for_kind(None, 5)
        gaps = np.diff(pts)
        assert np.allclose(gaps, gaps[0])


class TestFormatKnobs:
    def test_one_line_per_knob_with_correct_grid(self):
        lines = _format_knobs(["Gain", "Treble"], 3)
        assert len(lines) == 2
        assert "Gain" in lines[0] and "[0.1, 0.15, 0.25, 0.5, 0.75, 0.9, 1.0]" in lines[0]
        assert "Treble" in lines[1] and "[0.2, 0.5, 0.8]" in lines[1]

    def test_names_aligned_to_widest(self):
        lines = _format_knobs(["Gain", "ReallyLongKnobName"], 3)
        eq_positions = [ln.index("=") for ln in lines]
        assert eq_positions[0] == eq_positions[1], "TOML assignment columns should line up"


class TestFormatKnobKind:
    def test_known_name_writes_live_assignment(self):
        lines = _format_knob_kind(["Gain"])
        assert lines[0].startswith("Gain")
        assert '"drive"' in lines[0]
        assert "guessed from name" in lines[0]

    def test_unknown_name_is_commented_out(self):
        lines = _format_knob_kind(["Zorp"])
        assert lines[0].lstrip().startswith("#")
        assert "UNCONFIRMED" in lines[0]

    def test_mixed_known_and_unknown(self):
        lines = _format_knob_kind(["Gain", "Zorp", "Treble"])
        assert not lines[0].lstrip().startswith("#")
        assert lines[1].lstrip().startswith("#")
        assert not lines[2].lstrip().startswith("#")


class TestReplaceTable:
    """The splice helper that writes [knobs]/[knob-kind] into a config template. Its own
    boundary-finding regex only scans the EXISTING template content to know what to cut --
    the NEW body_lines are inserted verbatim, so a commented-out line among otherwise-live
    assignments (exactly what an UNCONFIRMED knob-kind entry looks like) must not corrupt
    the splice. This is the property that made mixing commented/live lines in
    _format_knob_kind's output safe -- tested directly, not just inferred."""

    TEMPLATE = (
        "intro line\n"
        "[knobs]\n"
        "Knob1 = [0.0, 0.5, 1.0]\n"
        "Knob2 = [0.0, 0.5, 1.0]\n"
        "\n"
        "[fixed]\n"
        "# comment\n"
    )

    def test_replaces_existing_table_body(self):
        out = _replace_table(self.TEMPLATE, "knobs", ["Gain = [0.1, 1.0]"])
        assert "Gain = [0.1, 1.0]" in out
        assert "Knob1" not in out
        assert "Knob2" not in out

    def test_preserves_surrounding_content(self):
        out = _replace_table(self.TEMPLATE, "knobs", ["Gain = [0.1, 1.0]"])
        assert out.startswith("intro line\n")
        assert "[fixed]" in out
        assert "# comment" in out

    def test_commented_line_in_new_body_does_not_corrupt_splice(self):
        body = ["Gain = [0.1, 1.0]", "# Zorp = \"UNCONFIRMED\"   # unrecognized", "Treble = [0.2, 0.8]"]
        out = _replace_table(self.TEMPLATE, "knobs", body)
        for line in body:
            assert line in out
        assert "[fixed]" in out, "content after the table must survive intact"

    def test_missing_header_raises(self):
        with pytest.raises(ValueError):
            _replace_table(self.TEMPLATE, "nonexistent-table", ["x = 1"])


class TestReplaceLine:
    TEMPLATE = "schx       = \"placeholder.schx\"\ninput      = \"sweep.wav\"\n"

    def test_replaces_matching_line(self):
        out = _replace_line(self.TEMPLATE, "schx", 'schx       = "real.schx"')
        assert 'schx       = "real.schx"' in out
        assert "placeholder.schx" not in out

    def test_leaves_other_lines_untouched(self):
        out = _replace_line(self.TEMPLATE, "schx", 'schx       = "real.schx"')
        assert 'input      = "sweep.wav"' in out

    def test_missing_key_raises(self):
        with pytest.raises(ValueError):
            _replace_line(self.TEMPLATE, "nonexistent", "x = 1")


# --------------------------------------------------------- interior sampling budget
#
# Corners are a heuristic. Mesa Dual Rectifier ORANGE's true worst saturation onset
# (23.177 V, at Bass=min with every OTHER knob at its CENTRE grid value) is 1.27x the
# highest of all 32 hypercube vertices, because onset is not monotonic in the knobs. The
# scaffold now asks prepare_excitation.py to probe the grid interior too, rather than
# relying on --sweep-peak-frac's headroom to cover a gap it never measures.

from scaffold_config import _interior_sample_budget


def test_budget_scales_with_the_corner_set_it_supplements():
    # ~1.5x the corner count: meaningfully better coverage for roughly 1.5x the probe time
    # sizing already pays, not an open-ended bill.
    for n in (2, 3, 4):
        corners = 2 * n + 3 + 2 ** n
        assert _interior_sample_budget(n) == int(corners * 1.5)


def test_budget_is_capped_so_a_many_knob_device_does_not_balloon():
    # 2**n grows without bound; a full amp's onset sweep is ~50s, so an uncapped budget
    # would quietly turn one device's sizing into an hour-plus.
    assert _interior_sample_budget(8) == 64
    assert _interior_sample_budget(12) == 64


def test_four_knob_pedal_gets_the_budget_duke_was_rechecked_with():
    assert _interior_sample_budget(4) == 40


def test_zero_knobs_asks_for_nothing():
    assert _interior_sample_budget(0) == 0


# ------------------------------------------- LOUD backend failure, measured rather than asserted
#
# The scaffold already renders the circuit (measure_truncation at 2/4/8 against a 32 reference),
# so it is better placed than any other tool to DISCOVER that a backend cannot hold it. It used
# to catch every exception, blame it on a possibly-unbuilt oracle, and downgrade to a placeholder
# oversample -- so it could watch the MT-2 diverge and still write backend = "livespice" without
# comment. A divergence is an observation, not an opinion, so the sidecar it justifies is
# generated, not hand-written.

import tomllib
from pathlib import Path

import scaffold_config as sc


@pytest.mark.parametrize("err", [
    "Circuit.SimulationDiverged near t=2.65s",
    "output contains NaN",
    "no convergence after 50 iterations",
])
def test_a_divergence_is_distinguished_from_a_setup_failure(err):
    assert sc._is_convergence_failure(err)


@pytest.mark.parametrize("err", [
    "no such file or directory: livespice_cli",
    "permission denied",
])
def test_a_missing_oracle_is_not_read_as_a_backend_verdict(err):
    # Blaming a setup problem on the circuit would be worse than the bug this replaced.
    assert not sc._is_convergence_failure(err)


def test_generated_sidecar_is_valid_toml_declaring_the_backend_invalid(tmp_path):
    schx = tmp_path / "Stiff Pedal.schx"
    stub = sc._sidecar_stub(schx, "livespice", "Circuit.SimulationDiverged near t=2.65s (exit 134)")
    d = tomllib.loads(stub)
    assert d["livespice"]["valid"] is False
    assert "SimulationDiverged" in d["livespice"]["reason"]


def test_generated_sidecar_records_that_it_was_measured_and_asks_for_review(tmp_path):
    # It must not read as a settled verdict: a divergence can be a probe artefact, and the
    # cheapest thing to rule out first is too-few Newton iterations reading as stiffness.
    stub = sc._sidecar_stub(tmp_path / "P.schx", "livespice", "diverged")
    assert "REVIEW BEFORE COMMITTING" in stub
    assert "iterations" in stub
    assert "Generated by scaffold_config.py" in stub


def test_generated_sidecar_is_accepted_by_the_gate_that_will_read_it(tmp_path):
    # The two halves must agree: a file the scaffold writes has to be one check_backend
    # enforces, and one the sidecar lint passes without warnings.
    import io
    import contextlib
    import gen_dataset_from_schx as g

    schx = tmp_path / "Stiff Pedal.schx"
    schx.write_text("<Schematic/>")
    schx.with_suffix(".backends.toml").write_text(
        sc._sidecar_stub(schx, "livespice", "Circuit.SimulationDiverged near t=2.65s"))

    class _Ap:
        def __init__(self): self.errors = []
        def error(self, m): self.errors.append(m); raise SystemExit(2)

    ap, err = _Ap(), io.StringIO()
    with pytest.raises(SystemExit):
        with contextlib.redirect_stderr(err):
            g.check_backend(schx, "livespice", ap)
    assert "CANNOT be rendered faithfully" in ap.errors[0]
    assert "WARNING" not in err.getvalue(), "the generated file must lint clean"


# ---- recording a divergence in the circuit file (backend_validity member) ----------------------

_V2_TEXT = ('{\n "format": "audio-circuit-modeler.circuit",\n "version": 2,\n'
            ' "name": "P \\u00e9",\n "circuit": {"devices": [1, 2]},\n'
            ' "extra": {\n  "public_name": "x"\n },\n "tail": 1.50\n}\n')


def _diverged(tmp_path, text=_V2_TEXT, **flags):
    schx = tmp_path / "P.schx"
    schx.write_text("<Schematic/>")
    cf = schx.with_suffix(".acmod")
    cf.write_bytes(text.encode("utf-8"))
    sc._report_divergence(schx, "livespice", "Circuit.SimulationDiverged near t=2.65s", False, **flags)
    return cf


def test_divergence_reports_json_and_leaves_the_circuit_file_alone(tmp_path, capsys):
    cf = _diverged(tmp_path)
    out = capsys.readouterr().out
    assert cf.read_bytes().decode() == _V2_TEXT
    assert "extra.backend_validity" in out and "--write-backend-validity" in out
    assert '"valid": false' in out and "SimulationDiverged" in out


def test_write_backend_validity_changes_only_that_member(tmp_path):
    import json
    cf = _diverged(tmp_path, write_validity=True)
    new = cf.read_bytes().decode()
    bv = json.loads(new)["extra"]["backend_validity"]
    assert bv["livespice"]["valid"] is False and "SimulationDiverged" in bv["livespice"]["reason"]
    # Removing the added member text gives back the original bytes exactly.
    added = new.index(',\n  "backend_validity"')
    end = new.index("\n }", added)
    assert new[:added] + new[end:] == _V2_TEXT
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_write_backend_validity_v3_goes_in_extra(tmp_path, capsys):
    import json
    text = _V2_TEXT.replace('"version": 2', '"version": 3')
    assert "extra.backend_validity" in (_diverged(tmp_path, text=text), capsys.readouterr().out)[1]
    cf = _diverged(tmp_path, text=text, write_validity=True)
    d = json.loads(cf.read_text(encoding="utf-8"))
    assert "backend_validity" not in d
    assert d["extra"]["backend_validity"]["livespice"]["valid"] is False and d["extra"]["public_name"] == "x"


def test_write_backend_validity_v3_keeps_an_existing_verdict(tmp_path, capsys):
    text = '{"version": 3, "extra": {"backend_validity": {"livespice": {"valid": true}}}}'
    cf = _diverged(tmp_path, text=text, write_validity=True)
    assert cf.read_text() == text and "left untouched" in capsys.readouterr().out


def test_write_backend_validity_v1_flat_and_keeps_other_entries(tmp_path):
    import json
    text = ('{"version": 1, "name": "P",\n "backend_validity": {"ngspice": {"valid": true}},\n'
            ' "z": [1, 2]}')
    cf = _diverged(tmp_path, text=text, write_validity=True)
    d = json.loads(cf.read_text())
    assert d["backend_validity"]["ngspice"] == {"valid": True}
    assert d["backend_validity"]["livespice"]["valid"] is False
    assert d["z"] == [1, 2] and d["name"] == "P"


def test_write_backend_validity_does_not_replace_an_existing_verdict(tmp_path, capsys):
    text = '{"version": 2, "extra": {"backend_validity": {"livespice": {"valid": true}}}}'
    cf = _diverged(tmp_path, text=text, write_validity=True)
    assert cf.read_text() == text and "left untouched" in capsys.readouterr().out


def test_sidecar_present_beats_the_circuit_file_in_the_report(tmp_path, capsys):
    schx = tmp_path / "P.schx"
    schx.write_text("<Schematic/>")
    schx.with_suffix(".backends.toml").write_text("")
    cf = schx.with_suffix(".acmod")
    cf.write_text(_V2_TEXT)
    sc._report_divergence(schx, "livespice", "diverged", False, write_validity=True)
    assert cf.read_text() == _V2_TEXT


def test_written_member_is_enforced_by_the_gate(tmp_path):
    import contextlib, io
    import gen_dataset_from_schx as g
    cf = _diverged(tmp_path, write_validity=True)

    class _Ap:
        errors = []
        def error(self, m): self.errors.append(m); raise SystemExit(2)

    ap, err = _Ap(), io.StringIO()
    with pytest.raises(SystemExit), contextlib.redirect_stderr(err):
        g.check_backend(cf.with_suffix(".schx"), "livespice", ap)
    assert "CANNOT be rendered faithfully" in ap.errors[0] and "WARNING" not in err.getvalue()


def test_default_input_is_a_generated_synthetic_sweep(tmp_path):
    """No --input: the scaffold builds the deterministic synthetic signal itself (no download)."""
    import soundfile as sf
    import scaffold_config as sc
    p = tmp_path / "synthetic-sweep.wav"
    assert sc.ensure_synthetic_sweep(p) == p
    info = sf.info(str(p))
    assert info.samplerate == 48000 and 189 < info.duration < 192
    mtime = p.stat().st_mtime_ns
    sc.ensure_synthetic_sweep(p)                      # reused, not rebuilt
    assert p.stat().st_mtime_ns == mtime


def test_a_knob_name_with_a_dot_is_quoted_so_it_does_not_become_a_table():
    import tomllib
    import scaffold_config as sc
    assert sc._toml_key("Gain.2") == '"Gain.2"' and sc._toml_key("Lead-Pre_2") == "Lead-Pre_2"
    parsed = tomllib.loads(f"[knobs]\n{sc._toml_key('Gain.2')} = [0.1, 1.0]\n")
    assert parsed == {"knobs": {"Gain.2": [0.1, 1.0]}}
