"""The knob-encoder default: off below 3 knobs, 8 for 3-6 knobs, 32 for 7+ knobs."""
from param_train import default_cond_hidden


def test_one_and_two_knobs_default_to_no_encoder():
    assert default_cond_hidden(1) == 0
    assert default_cond_hidden(2) == 0


def test_three_to_six_knobs_default_to_size_eight():
    assert default_cond_hidden(3) == 8
    assert default_cond_hidden(6) == 8


def test_seven_or_more_knobs_default_to_size_thirty_two():
    assert default_cond_hidden(7) == 32
    assert default_cond_hidden(12) == 32
