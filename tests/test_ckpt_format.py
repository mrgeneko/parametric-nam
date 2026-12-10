"""Tests for ckpt_format.py, the shared reader for the two checkpoint formats."""
import json
import struct

import pytest

import ckpt_format as cf


def _write_cpp(path, header: dict, blob: bytes = b"\x00" * 16) -> None:
    body = json.dumps(header).encode()
    path.write_bytes(cf.PNAM_CKPT_MAGIC + struct.pack("<Q", len(body)) + body + blob)


def test_detect_format_uses_the_magic_not_the_name(tmp_path):
    p = tmp_path / "renamed.bin"          # a C++ checkpoint with a surprising name
    _write_cpp(p, {"widths": [4], "args": {}})
    assert cf.detect_format(p) == cf.FORMAT_CPP


def test_detect_format_treats_pt_as_torch_without_opening_it(tmp_path):
    p = tmp_path / "best.pt"
    p.write_bytes(b"not really a torch file")   # never opened by detect_format
    assert cf.detect_format(p) == cf.FORMAT_TORCH


def test_detect_format_rejects_unknown_files(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    with pytest.raises(cf.CheckpointError):
        cf.detect_format(p)


def test_read_cpp_header_round_trip(tmp_path):
    p = tmp_path / "best.ckpt"
    header = {"widths": [3, 5, 8], "args": {"output": "/x/run.param.nam", "seed": 60}}
    _write_cpp(p, header)
    h = cf.read_cpp_header(p)
    assert h == header
    assert cf.cpp_widths(h) == [3, 5, 8]
    assert cf.cpp_args(h)["seed"] == 60


def test_read_cpp_header_rejects_bad_magic(tmp_path):
    p = tmp_path / "best.ckpt"
    p.write_bytes(b"NOTPNAM!" + b"\x00" * 32)
    with pytest.raises(cf.CheckpointError, match="bad magic"):
        cf.read_cpp_header(p)


def test_read_cpp_header_rejects_truncated_header(tmp_path):
    p = tmp_path / "best.ckpt"
    p.write_bytes(cf.PNAM_CKPT_MAGIC + struct.pack("<Q", 500) + b'{"widths": [4]}')
    with pytest.raises(cf.CheckpointError, match="truncated"):
        cf.read_cpp_header(p)


@pytest.mark.parametrize("widths, labels", [
    ([4], ["full"]),
    ([8], ["full"]),
    ([3, 8], ["lite", "full"]),
    ([3, 5, 8], ["lite", "w5", "full"]),
    ([2, 4, 6, 8], ["lite", "w4", "w6", "full"]),
])
def test_tier_labels(widths, labels):
    assert cf.tier_labels(widths) == labels


def test_tier_width_maps_label_to_width():
    assert cf.tier_width([3, 5, 8], "w5") == 5
    assert cf.tier_width([3, 5, 8], "lite") == 3
    assert cf.tier_width([3, 5, 8], "full") == 8
    with pytest.raises(ValueError):
        cf.tier_width([3, 5, 8], "w4")


def test_tier_labels_rejects_empty_widths():
    with pytest.raises(ValueError):
        cf.tier_labels([])


@pytest.mark.parametrize("widths", [[4], [3, 8], [3, 5, 8], [2, 4, 6, 8]])
def test_tier_labels_match_param_train(widths):
    """The C++ path and the torch path must name tiers identically, or release_run.sh and
    checkpoint_infer.py would look for different files for the same run."""
    pytest.importorskip("torch")
    from param_train import SlimmableParametricA2
    assert cf.tier_labels(widths) == SlimmableParametricA2(1, widths=widths).tier_labels()
