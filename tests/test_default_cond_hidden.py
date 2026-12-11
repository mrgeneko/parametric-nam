"""The knob-encoder default: size 8 for 3+ knobs, off below that."""
from param_train import default_cond_hidden


def test_one_and_two_knobs_default_to_no_encoder():
    assert default_cond_hidden(1) == 0
    assert default_cond_hidden(2) == 0


def test_three_or_more_knobs_default_to_size_eight():
    assert default_cond_hidden(3) == 8
    assert default_cond_hidden(6) == 8
