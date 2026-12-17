"""The ACM onset cache key is built in one place, so sizing and the transient check share cache entries."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check_transient_coverage as ctc  # noqa: E402
from find_saturation_point import findpeak_cache_key  # noqa: E402


def _device(tmp_path):
    schx = tmp_path / "dev.schx"
    schx.write_bytes(b"circuit")
    schx.with_suffix(".acmod").write_bytes(b"acmod")
    return schx


def test_same_arguments_give_the_same_cache_file(tmp_path):
    schx = _device(tmp_path)
    a = ctc.acm_onset_cache_parts(schx, 3, 256, 40.0, 1e-9, 0.005, steps=None, speaker=None)
    b = ctc.acm_onset_cache_parts(schx, 3, 256, 40.0, 1e-9, 0.005, steps={}, speaker=None)
    params = {"Treble": 0.5}
    assert findpeak_cache_key(a[0], params, a[1]) == findpeak_cache_key(b[0], params, b[1])


def test_a_different_oversample_gives_a_different_cache_file(tmp_path):
    schx = _device(tmp_path)
    a = ctc.acm_onset_cache_parts(schx, 3, 256, 40.0, 1e-9, 0.005)
    b = ctc.acm_onset_cache_parts(schx, 4, 256, 40.0, 1e-9, 0.005)
    params = {"Treble": 0.5}
    assert findpeak_cache_key(a[0], params, a[1]) != findpeak_cache_key(b[0], params, b[1])


def test_both_call_sites_use_the_shared_helper():
    # Guards against the two keys drifting apart again: each side must call the helper.
    transient = (ROOT / "check_transient_coverage.py").read_text(encoding="utf-8")
    sizing = (ROOT / "prepare_excitation.py").read_text(encoding="utf-8")
    assert transient.count("acm_onset_cache_parts(") == 2   # definition is not a call; the transient call + the def's own name
    assert "from check_transient_coverage import acm_onset_cache_parts" in sizing
    assert "backend=acm|os=" not in transient and "backend=acm|steps=" not in sizing
