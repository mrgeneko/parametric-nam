"""scaffold_checks.py: the pre-render knob-space checks (level spread, knob swing, points per axis) and the post-render
level-outlier check. Pure functions over saturation curves and per-combination levels; nothing is rendered."""
import math

import scaffold_checks as sc


def _curve(gain, ceiling):
    """A saturating 1 kHz curve: output = min(gain * v, ceiling), log-spaced inputs 0.005..20 V."""
    vs = [0.005 * (4000 ** (i / 19)) for i in range(20)]
    return [(v, min(gain * v, ceiling)) for v in vs]


def _row(label, params, gain, ceiling):
    sat = {"curve": _curve(gain, ceiling), "ceiling_rms": ceiling}
    return {"corner": label, "params": params, "level_probe": sc.level_probe(sat)}


def test_output_at_interpolates_log_log_and_never_extrapolates():
    curve = [(0.01, 0.01), (1.0, 1.0)]                       # unity gain
    assert math.isclose(sc.output_at(curve, 0.1), 0.1, rel_tol=1e-9)
    assert sc.output_at(curve, 0.001) is None and sc.output_at(curve, 5.0) is None
    assert sc.output_at([(1.0, 1.0)], 1.0) is None


def test_level_spread_flags_the_near_silent_corner_and_names_it():
    rows = [_row("c%d" % i, {"A": i}, 10.0, 5.0) for i in range(8)]
    rows.append(_row("all-min", {"A": 99}, 0.001, 0.0005))   # ~ 60 dB below the others at 0.5 V in
    ls = sc.level_spread(rows)
    assert ls["spread_db"] > 40
    assert [f["corner"] for f in ls["flagged"]] == ["all-min"]
    assert ls["flagged"][0]["below_median"] >= sc.WARN_BELOW_MEDIAN_DB


def test_level_spread_quiet_when_corners_agree():
    rows = [_row("c%d" % i, {"A": i}, 10.0 + i, 5.0) for i in range(6)]
    assert sc.level_spread(rows)["flagged"] == []
    assert sc.level_spread(rows[:2]) is None                # too few corners to judge


def test_knob_swings_pairs_corners_and_marks_tone_knobs():
    ranges = {"Volume": [0.1, 1.0], "Treble": [0.1, 1.0], "Dummy": [0.1, 1.0]}
    rows = []
    for v in (0.1, 1.0):
        for t in (0.1, 1.0):
            for d in (0.1, 1.0):
                gain = 1.0 * (10 if v == 1.0 else 1)           # Volume: a 20 dB swing; the others do nothing
                rows.append(_row("v%s t%s d%s" % (v, t, d), {"Volume": v, "Treble": t, "Dummy": d}, gain, 5.0))
    sw = sc.knob_swings(rows, ranges)
    assert sw["Volume"]["swing_db"] >= 19 and not sw["Volume"]["tone"]
    assert sw["Dummy"]["swing_db"] == 0.0 and not sw["Dummy"]["tone"]
    assert sw["Treble"]["tone"]


def test_report_warns_on_inert_knob_but_not_on_tone_knob():
    ranges = {"Volume": [0.1, 1.0], "Treble": [0.1, 1.0], "Dummy": [0.1, 1.0]}
    rows = []
    for v in (0.1, 1.0):
        for t in (0.1, 1.0):
            for d in (0.1, 1.0):
                rows.append(_row("c", {"Volume": v, "Treble": t, "Dummy": d}, 10.0 if v == 1.0 else 1.0, 5.0))
    lines, record = sc.format_report(rows, ranges)
    text = "\n".join(lines)
    assert "Dummy" in text and "WARNING barely moves" in text
    assert "tone knob" in text                              # Treble is reported, not judged
    assert "knob_swing_db" in record


def test_dimension_note_matches_the_observed_split():
    assert sc.dimension_note(4) is None                      # 500 combinations = 4.7 points per axis
    assert sc.dimension_note(5) is None                      # 3.5
    assert sc.dimension_note(7, 562) is not None             # the 5150: 2.5
    assert "8 knobs" in sc.dimension_note(8)
    assert math.isclose(sc.points_per_axis(1000, 8), 1000 ** 0.125)


def test_render_outliers_finds_only_the_lone_quiet_combination():
    levels = {i: -14.0 - (i % 5) for i in range(40)}        # -14 .. -18 dB
    levels[40] = -65.6                                       # the Dumble all-min corner
    med, flagged = sc.render_outliers(levels)
    assert [i for i, _, _ in flagged] == [40]
    assert flagged[0][2] > 45
    assert sc.render_outliers({i: -14.0 for i in range(40)})[1] == []
    assert sc.render_outliers({0: -14.0, 1: -60.0}) == (None, [])   # too few to judge


def test_post_generation_check_reports_a_lone_quiet_combination(tmp_path, capsys):
    """gen_dataset_from_schx.run_post_generation_checks: the per-knob-value medians hide one near-silent combination;
    the per-combination check names it."""
    import csv
    from gen_dataset_from_schx import run_post_generation_checks
    rows = []
    for i in range(30):
        rows.append(dict(idx=i, Gain=0.1 + 0.03 * i, Vol=0.1 + 0.02 * (i % 7), ok=1, rms=0.20 + 0.01 * (i % 3)))
    rows.append(dict(idx=30, Gain=0.1, Vol=0.1, ok=1, rms=0.002))      # 40 dB under the rest, above the old 1e-3 floor
    with open(tmp_path / "params.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    values = {"Gain": sorted({round(r["Gain"], 4) for r in rows}), "Vol": sorted({round(r["Vol"], 4) for r in rows})}
    run_post_generation_checks(tmp_path, ["Gain", "Vol"], [], values)
    out = capsys.readouterr().out
    assert "Level outliers: 1 combination" in out and "idx 30" in out


def test_knob_ramp_flags_a_cliff_near_the_lower_bound_and_suggests_a_bound():
    # Master: level collapses toward the bound (20*log10(x)); Level: gentle 6 dB; both on [0.05, 1].
    def fn(p, v):
        return 0.5 * p["Master"] ** 2 * (0.5 + 0.5 * p["Level"])
    ramps = sc.knob_ramp(fn, {"Master": [0.05, 1.0], "Level": [0.05, 1.0]}, {"Master": 0.5, "Level": 0.5})
    analysis, combined = sc.ramp_analysis(ramps)
    analysis.pop("__combined_probe_v__")
    assert analysis["Master"]["cliff"] and not analysis["Level"]["cliff"]
    assert analysis["Master"]["drop_below_mid_db"] > 20
    lines, rec = sc.format_ramp_report(ramps)
    assert any("WARNING steep drop" in l and "Master" in l for l in lines)
    assert rec["combined_floor_db"] == combined
    sug = sc.suggest_lower_bound(analysis["Master"]["curve"])
    assert sug is not None and sug > 0.05


def test_knob_ramp_tolerates_failed_renders():
    ramps = sc.knob_ramp(lambda p, v: None, {"A": [0.1, 1.0]}, {"A": 0.5})
    assert sc.ramp_analysis(ramps) == ({"__combined_probe_v__": None}, 0.0)


def test_probe_levels_scale_to_onset_and_fall_back():
    assert sc.probe_levels(0.5) == (0.025, 0.075, 0.25)
    assert sc.probe_levels(None) == sc.RAMP_PROBE_V == (0.001, 0.003, 0.01)
    assert sc.probe_levels(0.005) == sc.RAMP_PROBE_V          # a floor-limited onset must not collapse the ladder


def test_zero_gap_is_reported_for_a_knob_that_goes_silent_at_zero():
    def fn(p, v):                                   # Volume: output ~ Volume^2, silent at 0
        return max(0.5 * p["Volume"] ** 2, 1e-7)
    kr, c = {"Volume": [0.1, 1.0]}, {"Volume": 0.55}
    ramps = sc.knob_ramp(fn, kr, c, probes=(0.01,))
    zeros = sc.zero_levels(fn, kr, c, (0.01,))
    lines, rec = sc.format_ramp_report(ramps, zeros)
    assert rec["knobs"]["Volume"]["zero_gap_db"] > sc.RAMP_ZERO_WARN_DB
    assert any("note" in l and "at 0 the circuit" in l and "plugin/host" in l for l in lines)
    assert not any("WARNING" in l and "at 0 the circuit" in l for l in lines)
    assert sc.zero_levels(fn, {"Volume": [0.0, 1.0]}, c, (0.01,)) == {}      # range already reaches 0
