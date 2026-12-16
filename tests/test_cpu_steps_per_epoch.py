"""The CPU trainer must run the steps/epoch the pipeline derived, not the request.

Regression: the Mark V run (2026-12-16) derived 357 steps/epoch for 1200 combinations x 20 repeats,
logged it, and then ran 50 per epoch, because the request was what reached pnam-train. That is 14% of
the planned gradient steps.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_pipeline as rp  # noqa: E402


def test_markv_derivation_is_357_steps_per_epoch():
    assert rp._derive_repeats(50, 1200, 64, 0.05) == (20, 357)


def test_cpu_trainer_gets_the_derived_steps():
    assert rp.trainer_steps_per_epoch("cpu", 50, 357) == 357


def test_torch_trainer_keeps_the_request_because_param_train_derives_from_it():
    assert rp.trainer_steps_per_epoch("torch", 50, 357) == 50


def test_cpu_without_a_derived_value_falls_back_to_the_request():
    assert rp.trainer_steps_per_epoch("cpu", 50, None) == 50


def test_fractional_request_is_rounded_as_before():
    assert rp.trainer_steps_per_epoch("torch", 55.56, None) == 56
