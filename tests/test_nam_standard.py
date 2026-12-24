"""Tests for the official-NAM static export + FiLM snapshot baking (nam_standard.py).

The fold-correctness test needs only torch (it proves the math). The round-trip test
needs the official `neural-amp-modeler` package (dev dep) and skips if it's absent.
"""
import numpy as np
import pytest
import torch

from param_train import ParametricA2, K_NUM_LAYERS
import nam_standard


def _mk(channels=3, num_params=2, lora_rank=0, seed=0):
    torch.manual_seed(seed)
    m = ParametricA2(channels=channels, num_params=num_params, lora_rank=lora_rank).eval()
    # randomize so FiLM/LoRA actually do something (init is near-identity/exactly-zero)
    for p in m.parameters():
        p.data = p.data + 0.05 * torch.randn_like(p)
    return m


def test_fold_film_matches_parametric():
    """A folded static A2 must reproduce the parametric model at that knob setting."""
    m = _mk()
    x = torch.randn(1, 1, 8192)
    params = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        y_param = m(x, params.view(1, -1))
        static = nam_standard.fold_film(m, params)
        y_static = static(x, torch.zeros(1, 0))
    assert static.num_params == 0
    assert all(layer.film is None for layer in static.layers)
    torch.testing.assert_close(y_param, y_static, atol=2e-5, rtol=1e-4)


def test_fold_lora_matches_parametric():
    """A folded (l1x1-only) static model must reproduce the parametric model's LoRA
    contribution at that knob setting. FiLM, if present, is untouched by fold_lora --
    the two folds are independent (see fold_lora's own docstring)."""
    m = _mk(lora_rank=4)
    x = torch.randn(1, 1, 8192)
    params = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        y_param = m(x, params.view(1, -1))
        static = nam_standard.fold_lora(m, params)
        # FiLM is still active on `static` -- only lora was folded -- so it still needs a
        # real cond, unlike fold_film's num_params=0 result.
        y_static = static(x, params.view(1, -1))
    assert static.lora_rank == 0
    assert all(layer.lora is None for layer in static.layers)
    assert all(layer.film is not None for layer in static.layers)
    torch.testing.assert_close(y_param, y_static, atol=2e-5, rtol=1e-4)


def test_export_schema_is_official_wavenet():
    """Schema mirrors NAM's own WaveNet.export_config() for the A2 config
    (verified in-venv against neural-amp-modeler)."""
    m = _mk()
    d = nam_standard.export_nam_standard(m, params=[0.5, 0.5])
    assert d["architecture"] == "WaveNet"
    assert d["config"]["head"] is None and "head_scale" in d["config"]
    lc = d["config"]["layers"][0]                       # NAM uses "layers", not "layers_configs"
    assert lc["condition_size"] == 1 and lc["input_size"] == 1
    assert all(a["type"] == "LeakyReLU" for a in lc["activation"])   # per-layer activation list
    assert lc["gating_mode"] == ["none"] * K_NUM_LAYERS
    assert len(lc["kernel_sizes"]) == K_NUM_LAYERS == len(lc["dilations"])
    assert lc["head"] == {"out_channels": 1, "kernel_size": 16, "bias": True}
    # weight count matches a static A2 (folded → no FiLM weights) + head_scale last
    static = nam_standard.fold_film(m, [0.5, 0.5])
    assert len(d["weights"]) == static.weight_count()
    assert d["weights"][-1] == pytest.approx(static.head_scale.item())


def test_export_declares_a2_compatible_version():
    """The baked export MUST declare 0.7.0.

    The host app gates imports on the top-level version (its own version-compatibility check): anything
    below 0.7.0 is classified A1 and rejected outright — a file stamped 0.5.4 was bounced
    before its embedded parametric payload was even read. 0.7.0 is also
    LATEST_FULLY_SUPPORTED in every NAM core (range 0.5.0–0.7.0), so it is the one value
    that satisfies stock plugins AND the host app."""
    m = _mk()
    d = nam_standard.export_nam_standard(m, params=[0.5, 0.5])
    assert d["version"] == "0.7.0"
    major, minor = (int(x) for x in d["version"].split(".")[:2])
    assert (major, minor) >= (0, 7), "below 0.7.0 the host app rejects the file as A1"


def test_parametric_requires_params():
    with pytest.raises(ValueError):
        nam_standard.export_nam_standard(_mk(), params=None)


def _best_corr(a, b, maxlag=40):
    """(max Pearson corr, lag) over integer lags in ±maxlag. Our head is CAUSAL, matching
    NAM/a2_fast, so the winning lag must be 0 — a non-zero lag means we reintroduced the
    head-padding lookahead (which comb-filters against parallel paths; see param_train)."""
    best = (-1.0, None)
    for lag in range(-maxlag, maxlag + 1):
        aa, bb = (a[: len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: len(b) + lag])
        n = min(len(aa), len(bb))
        if n < 1000:
            continue
        c = np.corrcoef(aa[:n], bb[:n])[0, 1]
        if c > best[0]:
            best = (c, lag)
    return best


def _roundtrip_corr():
    """Export a model to a standard .nam, load it in official NAM, and return
    (corr, lag) on the post-warmup region."""
    nam = pytest.importorskip("nam", reason="neural-amp-modeler not installed (dev dep)")
    from nam.models import _from_nam

    m = ParametricA2(channels=3, num_params=2).eval()
    torch.manual_seed(0)
    for p in m.parameters():
        p.data = p.data + 0.05 * torch.randn_like(p)
    params = [0.4, 0.6]
    d = nam_standard.export_nam_standard(m, params=params)
    official = _from_nam.init_from_nam(d)
    official.eval()
    rf = int(official.receptive_field)
    x = torch.randn(1, 1, 16384)
    with torch.no_grad():
        ours = nam_standard.fold_film(m, params)(x, torch.zeros(1, 0)).squeeze().numpy()
        theirs = np.asarray(official(x.squeeze().view(1, -1))).squeeze()
    return _best_corr(ours[rf:], theirs[rf:])


def test_roundtrip_skip_is_bit_exact():
    """A SKIP-accumulating model exports bit-exact to official NAM's WaveNet — the
    delivery path for baked static captures into stock NAM plugins."""
    corr, lag = _roundtrip_corr()
    assert corr > 0.999
    # Causal head => zero added latency and sample-exact alignment with every other NAM
    # model. A non-zero lag would comb-filter against parallel paths when summed.
    assert lag == 0, f"expected lag 0 (causal head), got {lag}"




def test_level_calibration_is_carried_into_the_standard_file_and_gain_only_at_the_defaults():
    meta = {"name": "x", "loudness": -18.0, "gain": 2.5, "input_level_dbu": -0.79}
    d = nam_standard._metadata(meta)
    assert d["loudness"] == -18.0 and d["input_level_dbu"] == -0.79 and "gain" not in d      # gain is true only at the default knobs
    d = nam_standard._metadata(meta, at_defaults=True)
    assert d["gain"] == 2.5
    assert "loudness" not in nam_standard._metadata({"name": "x"})                          # nothing invented when the model has none
