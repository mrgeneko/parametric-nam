"""export_checkpoint.py --state: omitted, it exports the best weights when the checkpoint has them (the default 'model' on a latest.pt was
the LAST epoch's weights), and a missing or None state is a clear error rather than an AttributeError (2026-12-24 review)."""
import re
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "export_checkpoint.py").read_text()


def test_state_defaults_to_the_best_weights_when_present():
    assert 'ap.add_argument("--state", default=None' in SRC
    assert 'args.state = "best_state" if ck.get("best_state") else "model"' in SRC


def test_an_unusable_state_is_a_clean_exit_not_an_attribute_error():
    m = re.search(r"if not ck.get\(args.state\):\s+raise SystemExit", SRC)
    assert m is not None
