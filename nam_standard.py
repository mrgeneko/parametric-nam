#!/usr/bin/env python3
"""Serialize A2 models to the OFFICIAL Neural Amp Modeler .nam format.

Our "A2" is NAM's standard config (kernel sizes / dilations / LeakyReLU-non-gated /
condition_size=1 / widths all match `nam/train/_resources/config_model_packed.json`).
A **static** (no-FiLM) A2 is therefore literally a standard NAM WaveNet and exports as
a stock-loadable ``"WaveNet"`` .nam.

A **parametric** A2 (A2 + FiLM knob-conditioning) is host-app-internal — standard NAM
plugins have no runtime knob input. To deliver a specific tone to a standard plugin we
**bake** the knob setting: FiLM is affine (``gamma*h + beta``) over the layer's linear
ops, so freezing the knobs folds gamma/beta *exactly* into ``conv.weight/bias`` and
``mixin.weight`` — yielding an identical static A2. No retrain; works offline on an
already-trained model. See internal engineering notes.
"""
from __future__ import annotations
import copy
import datetime

import torch

from param_train import (ParametricA2, SlimmableParametricA2,
                         K_KERNEL_SIZES, K_DILATIONS, K_HEAD_KERNEL,
                         K_NUM_LAYERS, K_LEAKY_SLOPE)

# .nam FILE-FORMAT version (NAM's namespace, not ours — our parametric block versions itself
# separately via config.parametric.schema_version).
#
# Must be "0.7.0", not an older value:
#   - the host app gates imports on it (its own version-compatibility check): anything
#     below 0.7.0 is classified A1 and REJECTED ("A1 NAM models are not supported"). A baked
#     file stamped 0.5.4 was bounced before its embedded parametric payload was even read.
#   - 0.7.0 is LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION in every core we checked (our own
#     fork, upstream, and the one NeuralAmpModelerPlugin ships), whose supported range is
#     0.5.0–0.7.0. So 0.7.0 is fully supported by stock plugins too — it is the one value that
#     satisfies both ends.
# param_train's parametric export already emits 0.7.0; this keeps the baked export consistent.
NAM_VERSION = "0.7.0"


def fold_film(model: ParametricA2, params) -> ParametricA2:
    """Deep-copy `model`, fold its FiLM at `params`, and remove it → a static A2 whose
    output equals the parametric model at that knob setting.

    `params` is an ordered vector/list of length model.num_params (caller maps knob
    names → order). A model that is already static (num_params==0) is returned as-is.
    """
    m = copy.deepcopy(model).eval()
    if m.num_params == 0:
        return m
    knobs = torch.as_tensor(params, dtype=torch.float32).view(1, -1)
    if knobs.shape[1] != m.num_params:
        raise ValueError(f"expected {m.num_params} params, got {knobs.shape[1]}")
    with torch.no_grad():
        # Through ParametricA2.cond(), never the raw knobs: a --cond-hidden model's FiLM
        # layers were trained on the ENCODED vector, and gamma_beta() on raw knobs would
        # be a shape error at best and silently wrong gamma/beta at worst.
        cond = m.cond(knobs)
        for layer in m.layers:
            if layer.film is None:
                continue
            # Via FiLM.gamma_beta(), NOT a reimplemented affine step -- this used to
            # independently recompute gamma/beta inline here, duplicating FiLM.forward()'s
            # formula. That divergence is exactly what let an unbounded-gamma investigation
            # (internal engineering notes) find gamma bounded in training but NOT
            # in what actually got baked and shipped. One shared implementation now.
            gamma, beta = layer.film.gamma_beta(cond)
            gamma, beta = gamma.squeeze(0), beta.squeeze(0)   # [C], [C]
            g = gamma.view(-1, 1, 1)
            # h = conv(x) + mixin(inp);  film(h) = gamma*h + beta
            layer.conv.weight.mul_(g)
            layer.conv.bias.mul_(gamma).add_(beta)
            layer.mixin.weight.mul_(g)
            layer.film = None
    # The encoder has nothing left to feed once FiLM is folded (fold_lora, if it runs after
    # this, is told the knobs are gone by num_params == 0 and skips its own cond lookup).
    m.cond_enc = None
    m.cond_hidden = 0
    m.num_params = 0
    return m


def fold_lora(model: ParametricA2, params) -> ParametricA2:
    """Deep-copy `model`, fold its LoRA delta at `params` into l1x1, and remove it — a
    static A2 whose l1x1 output equals the parametric model's l1x1+lora sum at that knob
    setting.

    Simpler than fold_film() above: LoRA's delta = A(cond) @ (B(cond) @ x) is already
    linear in the SAME x that l1x1(x) is linear in (both act on post_act, and LoRA
    contributes no bias-like term independent of x) — so at a FIXED cond, A(cond)/B(cond)
    collapse to plain fixed (channels x rank)/(rank x channels) matrices, and folding is
    just `l1x1.weight += A_cond @ B_cond`. No bias adjustment needed, unlike fold_film's
    gamma*bias+beta. Independent of fold_film/FiLM: LoRA acts strictly after FiLM in the
    layer (on post_act, i.e. after the LeakyReLU FiLM's own output feeds into), so the two
    folds don't interact and can run in either order (or independently) on the same model.

    `params` is an ordered vector/list of length model.num_params. A model with no LoRA
    (lora_rank==0, including FiLM-only models) is returned as-is.
    """
    m = copy.deepcopy(model).eval()
    if m.lora_rank == 0:
        return m
    knobs = torch.as_tensor(params, dtype=torch.float32).view(1, -1)
    if knobs.shape[1] != m.num_params:
        raise ValueError(f"expected {m.num_params} params, got {knobs.shape[1]}")
    with torch.no_grad():
        cond = m.cond(knobs)   # encoded when a CondEncoder exists -- see fold_film()
        for layer in m.layers:
            if layer.lora is None:
                continue
            lora = layer.lora
            # Same batched reshape LoRA.delta() itself uses, squeezed to drop the
            # batch=1 dim -- one shared reshape convention, not a second one invented here.
            A = lora.net_A(cond).view(1, lora.channels, lora.rank).squeeze(0)  # (C, R)
            B = lora.net_B(cond).view(1, lora.rank, lora.channels).squeeze(0)  # (R, C)
            delta_w = A @ B                                                    # (C, C)
            layer.l1x1.weight.add_(delta_w.view_as(layer.l1x1.weight))
            layer.lora = None
    m.lora_rank = 0
    return m


def _wavenet_config(channels: int, head_scale: float) -> dict:
    """Official NAM WaveNet `config` for our A2 at a given width — mirrors exactly
    what NAM's `WaveNet.export_config()` emits for the A2 config (verified in-venv)."""
    n = K_NUM_LAYERS
    film_off = lambda: {"active": False, "shift": True, "groups": 1}
    layer = {
        "input_size": 1,
        "condition_size": 1,
        "head": {"out_channels": 1, "kernel_size": K_HEAD_KERNEL, "bias": True},
        "channels": channels,
        "kernel_sizes": list(K_KERNEL_SIZES),
        "dilations": list(K_DILATIONS),
        "activation": [{"type": "LeakyReLU", "negative_slope": K_LEAKY_SLOPE}
                       for _ in range(n)],
        "bottleneck": channels,
        "head1x1": {"active": False, "out_channels": 1, "groups": 1},
        "layer1x1": {"active": True, "groups": 1},
        "groups_input": 1,
        "groups_input_mixin": 1,
        "conv_pre_film": film_off(), "conv_post_film": film_off(),
        "input_mixin_pre_film": film_off(), "input_mixin_post_film": film_off(),
        "activation_pre_film": film_off(), "activation_post_film": film_off(),
        "layer1x1_post_film": film_off(), "head1x1_post_film": film_off(),
        "gating_mode": ["none"] * n,
        "secondary_activation": [None] * n,
        "slimmable": None,
    }
    return {"layers": [layer], "head": None, "head_scale": head_scale}


def _wavenet_dict(a2: ParametricA2) -> dict:
    """architecture/config/weights for a STATIC A2 (num_params must be 0)."""
    if a2.num_params != 0:
        raise ValueError("fold FiLM first (use fold_film / pass params=)")
    return {
        "architecture": "WaveNet",
        "config": _wavenet_config(a2.channels, a2.head_scale.item()),
        "weights": a2.export_weights(),   # NAM weight order; FiLM-free since static
    }


def _metadata(meta: dict | None, at_defaults: bool = False) -> dict:
    """The standard file's metadata. Level calibration is carried over from the parametric model, which wrote it (2026-12-24 review: it
    was dropped, so a stock plugin played every baked tone uncalibrated): `input_level_dbu` and `loudness` describe the device and the
    target, so they always copy; `gain` was measured at the model's DEFAULT knobs and is only true there, so it is copied only when the
    baked setting is the default one (`at_defaults`)."""
    n = datetime.datetime.now()
    meta = dict(meta or {})
    level = {k: meta[k] for k in ("loudness", "input_level_dbu") if meta.get(k) is not None}
    if at_defaults and meta.get("gain") is not None:
        level["gain"] = meta["gain"]
    return {**level,
        "date": {"year": n.year, "month": n.month, "day": n.day,
                 "hour": n.hour, "minute": n.minute, "second": n.second},
        "name": meta.get("name", ""),
        "modeled_by": meta.get("modeled_by", ""),
        "gear_make": meta.get("gear_make", ""),
        "gear_model": meta.get("gear_model", ""),
        "gear_type": meta.get("gear_type", "amp"),
        "tone_type": meta.get("tone_type", ""),
    }


def _resolve(a2: ParametricA2, params) -> ParametricA2:
    if a2.num_params == 0:
        return a2
    if params is None:
        raise ValueError("model is parametric — pass params=<knob vector> to bake a setting")
    return fold_film(a2, params)


def export_nam_standard(model, params=None, *, width: int | None = None,
                        sample_rate: int = 48000, metadata: dict | None = None, at_defaults: bool = False) -> dict:
    """Official NAM .nam dict for `model` (ParametricA2 or SlimmableParametricA2).

    params : None if already static; else an ordered knob vector to bake FiLM at.
    width  : for a slimmable model, pick one tier → single "WaveNet" (default: widest).
             Pass width=0 / a sentinel to emit the full multi-tier "SlimmableContainer".
    """
    md = _metadata(metadata, at_defaults)

    if isinstance(model, SlimmableParametricA2):
        if width != "all":
            # default: deliver ONE tier as a plain WaveNet (the tone-delivery case)
            target = model.widths[-1] if width is None else width
            a2 = next((m for m in model.submodels if m.channels == target), None)
            if a2 is None:
                raise ValueError(f"width {target} not in {model.widths}")
            wn = _wavenet_dict(_resolve(a2, params))
            return {"version": NAM_VERSION, **wn, "sample_rate": sample_rate, "metadata": md}
        # multi-tier SlimmableContainer (each tier baked at the same setting)
        subs, n = [], len(model.submodels)
        for i, a2 in enumerate(model.submodels):
            subs.append({"max_value": 1.0 if i == n - 1 else round((i + 1) / n, 6),
                         "model": _wavenet_dict(_resolve(a2, params))})
        return {"version": NAM_VERSION, "architecture": "SlimmableContainer",
                "config": {"submodels": subs}, "weights": [],
                "sample_rate": sample_rate, "metadata": md}

    wn = _wavenet_dict(_resolve(model, params))
    return {"version": NAM_VERSION, **wn, "sample_rate": sample_rate, "metadata": md}
