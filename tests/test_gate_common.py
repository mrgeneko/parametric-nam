"""Tests for gate_common.py's model-reconstruction path (moved from the removed scan's tests, 2026-12-25).

Had zero test coverage before -- not even for its pre-existing (non-LoRA) behavior. The gap
that actually mattered: load_all_submodels() reconstructed every submodel with lora_rank=0
regardless of what the export declared, so a LoRA-tagged model would hit the weight_count()
mismatch guard and refuse to load at all -- the mandatory safety sweep (see internal
engineering notes on the LoRA-conditioning plan) couldn't run against a LoRA model.
"""
import json

import torch

from gate_common import load_all_submodels
from param_train import SlimmableParametricA2


def _write_nam(tmp_path, lora_rank, widths=(4, 8), num_params=2, seed=0, cond_hidden=0):
    torch.manual_seed(seed)
    model = SlimmableParametricA2(num_params=num_params, widths=list(widths),
                                  lora_rank=lora_rank, cond_hidden=cond_hidden).eval()
    for p in model.parameters():
        p.data = p.data + 0.05 * torch.randn_like(p)
    config = {"param_names": [f"knob{i}" for i in range(num_params)]}
    nam = model.export_nam(config, {"version": "0.7.0"}, sample_rate=48000, input_audio=None)
    path = tmp_path / "model.param.nam"
    path.write_text(json.dumps(nam))
    return path, model


def test_load_all_submodels_film_only(tmp_path):
    path, _ = _write_nam(tmp_path, lora_rank=0)
    submodels = load_all_submodels(str(path))
    assert [ch for _, _, ch in submodels] == [4, 8]
    for model, param_names, _ in submodels:
        assert param_names == ["knob0", "knob1"]
        assert all(layer.lora is None for layer in model.layers)


def test_load_all_submodels_lora(tmp_path):
    """The actual regression: before the fix, this raised SystemExit (weight count
    mismatch) for any LoRA-tagged export -- the safety sweep couldn't run at all."""
    path, _ = _write_nam(tmp_path, lora_rank=3)
    submodels = load_all_submodels(str(path))
    assert [ch for _, _, ch in submodels] == [4, 8]
    for model, _, _ in submodels:
        assert all(layer.lora is not None and layer.lora.rank == 3 for layer in model.layers)


def test_load_all_submodels_lora_matches_live_model(tmp_path):
    """Not just 'doesn't crash' -- the reconstructed model must be numerically identical
    to the model that was actually exported, same bar as the export/round-trip tests."""
    path, original = _write_nam(tmp_path, lora_rank=3)
    submodels = load_all_submodels(str(path))

    x = torch.randn(1, 1, 4096)
    cond = torch.tensor([[0.2, 0.9]])
    with torch.no_grad():
        y_original = original(x, cond)
    for (model, _, _), y_src in zip(submodels, y_original):
        with torch.no_grad():
            y_loaded = model(x, cond)
        torch.testing.assert_close(y_loaded, y_src, atol=0.0, rtol=0.0)


def test_load_all_submodels_cond_encoder_matches_live_model(tmp_path):
    """Same regression shape as LoRA, one schema later: a --cond-hidden export
    (schema_version 3, "type":"film+cond") carries extra encoder weights at the head of the
    flat list, so a plain-FiLM reconstruction fails the weight count and the safety sweep
    can't run on exactly the models the conditioning work produces. The hidden width is
    declared under config.parametric.cond_encoder and must be read back, and the rebuilt
    model must be bit-identical to the exported one."""
    path, original = _write_nam(tmp_path, lora_rank=0, cond_hidden=5)
    submodels = load_all_submodels(str(path))
    assert [ch for _, _, ch in submodels] == [4, 8]
    for model, _, _ in submodels:
        assert model.cond_enc is not None and model.cond_hidden == 5

    x = torch.randn(1, 1, 4096)
    cond = torch.tensor([[0.2, 0.9]])
    with torch.no_grad():
        y_original = original(x, cond)
    for (model, _, _), y_src in zip(submodels, y_original):
        with torch.no_grad():
            y_loaded = model(x, cond)
        torch.testing.assert_close(y_loaded, y_src, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# --config auto-discovery (main()'s corner-set selection)
#
# Motivated by a real miss: scanning a published Tweed model with no --config at all
# (the natural way to invoke this tool by hand) silently used the reduced hypercube corner
# set and came back clean, while the FULL trained grid (--config) found a real 8-9x FiLM/
# LeakyReLU runaway at an interior grid point no hypercube vertex reaches. Auto-discovering
# a config.toml next to --nam (every release bundle ships one) makes the full grid the
# default without requiring the caller to remember --config.
# ---------------------------------------------------------------------------
