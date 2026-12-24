"""pipeline_config.reconcile_bounds: with `random = N` the generator draws from --bounds (default 0..1) and ignores [knobs], so a config
with random and no bounds trained a different box than the one it was gated on (2026-12-24 review)."""
from pipeline_config import reconcile_bounds

RANGES = ["Master=0.2,0.6,1.0", "Treble=0.1,0.55,1.0"]


def test_a_random_run_with_no_bounds_gets_the_knob_ranges_not_zero_to_one():
    out, problems = reconcile_bounds(RANGES, [], 1800)
    assert problems == [] and out == ["Master=0.2,1", "Treble=0.1,1"]


def test_bounds_that_match_the_ranges_are_kept_and_nothing_is_added():
    given = ["Master=0.2,1.0", "Treble=0.1,1.0"]
    out, problems = reconcile_bounds(RANGES, given, 1800)
    assert out == given and problems == []


def test_bounds_wider_than_the_range_are_a_problem():
    _, problems = reconcile_bounds(RANGES, ["Master=0.0,1.0", "Treble=0.1,1.0"], 300)
    assert len(problems) == 1 and "Master" in problems[0] and "differs" in problems[0]


def test_a_bound_for_a_knob_that_does_not_exist_is_a_problem_a_typo():
    _, problems = reconcile_bounds(RANGES, ["Mastr=0.2,1.0"], 300)
    assert any("Mastr" in p and "not a knob" in p for p in problems)


def test_without_random_the_bounds_are_passed_through_untouched():
    assert reconcile_bounds(RANGES, ["Master=0.0,1.0"], 0) == (["Master=0.0,1.0"], [])
    assert reconcile_bounds(RANGES, [], None) == ([], [])


def test_knob_names_with_spaces_are_kept():
    out, _ = reconcile_bounds(["Lead Pre=0.2,0.5,0.8"], [], 10)
    assert out == ["Lead Pre=0.2,0.8"]
