#!/usr/bin/env python3
"""
param_train.py — Train a parametric A2 + FiLM Neural Amp Modeler.

Loads a dataset produced by gen_dataset_from_schx.py, trains an A2 architecture
with FiLM conditioning on knob parameters, and exports a .param.nam file
loadable by the C++ ParametricWaveNet subclass.

Usage:
  python param_train.py --dataset /path/to/dataset --output model.param.nam
"""

import argparse, copy, csv, datetime, faulthandler, json, math, os, shutil, signal, sys, time, warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as apply_spectral_norm

from per_combo_esr import compute_per_combo_esr, summarize as summarize_per_combo_esr, write_csv as write_per_combo_esr_csv

# ---------------------------------------------------------------------------
# Hang watchdog. 2026-07-21: MPS training on this fleet has hung silently
# (no exception, no error) at the epoch boundary -- observed in both the
# checkpoint save's .cpu() device copy AND the next epoch's first backward
# pass, via manual `sample <pid>` stack traces (a slow, live-only diagnostic).
# This arms a timer before each such operation and cancels it on success; if
# an operation doesn't return in time, faulthandler dumps every thread's
# Python-level traceback to <ckpt-or-cwd>/watchdog.log -- so a recurrence is
# caught automatically, unattended, instead of needing a human to `sample` it
# during the narrow window before the next kill/relaunch.
_watchdog_file = None


def _watchdog_open(ckpt_dir):
    global _watchdog_file
    path = (ckpt_dir if ckpt_dir is not None else Path(".")) / "watchdog.log"
    _watchdog_file = open(path, "a")
    print(f"Hang watchdog armed -- stalls dump to {path}", file=sys.stderr)


def _watchdog_arm(label: str, timeout: float = 45.0):
    if _watchdog_file is None:
        return
    _watchdog_file.write(f"\n--- watchdog armed for {label!r} at "
                          f"{datetime.datetime.now().isoformat()} (timeout {timeout}s) ---\n")
    _watchdog_file.flush()
    faulthandler.dump_traceback_later(timeout, exit=False, file=_watchdog_file)


def _watchdog_disarm():
    if _watchdog_file is None:
        return
    faulthandler.cancel_dump_traceback_later()

# ---------------------------------------------------------------------------
# A2 architecture constants (num layers / kernel sizes / dilations / LeakyReLU) — match
# C++ a2_fast.h and NAM's A2 config.
#
# HEAD — SKIP-ONLY (migrated 2026-07; see internal engineering notes):
#   * The head reads the SUM of every layer's post-activation — the standard WaveNet skip
#     connections that NAM, nam_wavenet.metal, the static a2_fast path and every stock NAM
#     plugin already compute. It is the only head that exports faithfully to stock plugins
#     (corr 1.0; the old residual head scored 0.31), and it costs no accuracy.
#   * The legacy "residual" head (head reads the final residual) was a host-app-only
#     convention. It is GONE — one head, no mode to choose. Models carrying it are REJECTED
#     on load (check_parametric_schema), never silently played: residual weights under a skip
#     head produce garbage with no error.
#   * The head is CAUSAL. It used to be padding=K//2, which let output[n] peek 7 samples into
#     the future — information a real amp does not have, and a 7-sample misalignment against
#     every other (causal) NAM capture.
# Models self-describe via config.parametric.{head_mode:"skip", schema_version}.
# ---------------------------------------------------------------------------
K_NUM_LAYERS = 23
K_HEAD_KERNEL = 16
K_LEAKY_SLOPE = 0.01

# Schema version of OUR config["parametric"] block — independent of the .nam file's
# top-level "version" (0.7.0), which is NAM's FILE-FORMAT version and belongs to NAM
# (bumping it would make loaders report the file unsupported). This one versions the
# parametric extension so future changes can't be silently misread.
#   0 = pre-versioning (implicit): no schema_version, no head_mode => legacy residual model,
#       which is REJECTED (the residual head no longer exists).
#   1 = declares "head_mode": "skip".
#   2 = adds an optional per-layer LoRA weight block (see the LoRA class) -- ONLY exported
#       when lora_rank>0 (export_nam() picks this per-model, see K_PARAM_SCHEMA_VERSION_LORA
#       below); a non-LoRA export still declares 1, unchanged, so every existing reader stays
#       fully compatible with the common case.
# Readers MUST fail loudly on a version they don't know rather than guess — guessing
# a conditioning/head change produces wrong audio with no error.
K_PARAM_SCHEMA_VERSION = 1
# The version a LoRA-enabled export declares. Deliberately NOT folded into
# K_PARAM_SCHEMA_VERSION (check_parametric_schema's own max-accepted value, checked by
# nam_infer.py/bake_nam.py/ab_realtime_playback.py) until those readers are updated to actually
# reconstruct lora_rank from a checkpoint/config before calling load_weights() -- bumping the
# accepted max without also fixing reconstruction would let a LoRA export past the schema
# check into a model built with lora_rank=0, and _load_weight_block's flat-iterator consumption
# would desync for every layer from there on: exactly the "silently misread the model" failure
# schema_version exists to prevent, just relocated to Python instead of caught here. Until then,
# an unmodified reader correctly (loudly) rejects a schema_version=2 file as newer than it
# understands -- see check_parametric_schema.
K_PARAM_SCHEMA_VERSION_LORA = 2
#   3 = adds a knob-conditioning ENCODER (see the CondEncoder class) in front of every FiLM
#       layer: cond = [knobs, tanh(MLP(knobs))], so gamma/beta are no longer affine in knob
#       position. ONLY exported when cond_hidden>0; its weights sit FIRST in the flat weight
#       list (control path before audio path), declared under config.parametric.cond_encoder.
#       PROTOTYPE (2026-11-03): no C++ reader yet -- the fork rejects it loudly, as it should.
K_PARAM_SCHEMA_VERSION_COND = 3
#   4 = adds a BOUND on FiLM's gamma and/or beta (declared under config.parametric.film_bound):
#       gamma = 1 + G*tanh((raw - 1)/G), beta = B*tanh(raw/B). Computed at CONTROL rate from the
#       knobs, so it costs nothing per sample, but a reader that ignores it would apply the raw
#       unbounded gamma and produce wrong audio -- hence a version bump, not an optional key.
#       ONLY exported when gamma_bound>0 or beta_bound>0 (2026-11-04: the lite tier of the
#       encoder run reached |gamma| 26 and ran away on a loud transient; see scan_film_runaway.py).
K_PARAM_SCHEMA_VERSION_BOUND = 4
#   5 = adds an OUTPUT LIMITER (config.parametric.output_limit {"knee": k, "ceiling": L}), the last
#       op after the head: y' = y for |y| <= k, else sign(y)*(k + (L-k)*tanh((|y|-k)/(L-k))).
#       Identity (slope 1, continuous) up to the knee, so audio inside the trained range is
#       untouched; |y'| < L whatever the network does. Per-sample but a handful of flops on ONE
#       value, and a reader that ignores it would pass a runaway straight through -- hence a
#       version bump. knee comes from the TRAINING DATA's own peak (the circuit's rail, or a
#       recording's loudest sample), never a spec sheet. ONLY exported when ceiling > 0.
K_PARAM_SCHEMA_VERSION_LIMIT = 5
# Hidden layers in the encoder MLP (num_params -> hidden -> hidden). Fixed for the prototype
# so the export declares one shape; recorded in the .nam so a reader can refuse anything else.
K_COND_DEPTH = 2


def check_parametric_schema(par: dict, source: str = ".param.nam",
                            max_version: int = K_PARAM_SCHEMA_VERSION) -> int:
    """Reject any model we cannot faithfully run. SKIP-ONLY.

    Two hard failures, never a guess — guessing a head silently produces wrong audio:
      * schema_version newer than we understand;
      * head_mode other than "skip". An ABSENT head_mode means a pre-tagging model, which is
        residual by definition. Residual weights under a skip head give garbage (corr ~0.3),
        so we refuse rather than run them.
    """
    v = int(par.get("schema_version", 0))
    if v > max_version:
        raise SystemExit(
            f"{source}: parametric schema_version {v} is newer than this build supports "
            f"(max {max_version}). Upgrade parametric-nam — proceeding would "
            f"silently misread the model and produce wrong audio.")
    head_mode = par.get("head_mode", "residual")
    if head_mode != "skip":
        raise SystemExit(
            f"{source}: this model uses the legacy '{head_mode}' head and is no longer "
            f"supported. Parametric models are skip-only; the residual head was removed. Its "
            f"weights would produce garbage under a skip head, so it is rejected rather than "
            f"run. Retrain it, or re-download a current model.")
    return v

def parametric_ctor_kwargs(par: dict) -> dict:
    """ParametricA2 constructor kwargs recoverable from an exported config["parametric"] block.
    One place for every reader (nam_infer, ab_realtime_playback, scan_film_runaway) to rebuild a
    model's STRUCTURE, so a new export feature cannot be added to some readers and forgotten in
    others -- the failure mode that left three readers rejecting or misbuilding the encoder
    models until 2026-11-04."""
    fb = par.get("film_bound") or {}
    return dict(lora_rank=int((par.get("lora") or {}).get("rank", 0)),
                cond_hidden=int((par.get("cond_encoder") or {}).get("hidden", 0)),
                gamma_bound=float(fb.get("gamma", 0.0)),
                beta_bound=float(fb.get("beta", 0.0)),
                out_knee=float((par.get("output_limit") or {}).get("knee", 0.0)),
                out_ceiling=float((par.get("output_limit") or {}).get("ceiling", 0.0)),
                act_bound=float(par.get("activation_bound", 0.0)))


def overshoot_penalty(pre: torch.Tensor, ceiling: float) -> torch.Tensor:
    """Hinge on the PRE-limiter output above the ceiling. The limiter's forward value is bounded
    by the ceiling, so the loss cannot see how far a raw output overshoots; this supplies that."""
    return F.relu(pre.float().abs() - ceiling).pow(2).mean()


def soft_limit(y: torch.Tensor, knee: float, ceiling: float, ste: bool = False) -> torch.Tensor:
    """Identity for |y| <= knee; above it a tanh knee that saturates at `ceiling`. Slope is 1 at
    the knee (C1), so nothing inside the trained range moves. ceiling <= 0 disables.

    ste=True (training only): the FORWARD value is the exact limiter, but the BACKWARD pass treats
    it as the identity. A true tanh knee has ~zero gradient far above the knee, and a freshly
    initialised tier whose raw output lands there (the full tier on 2 V training audio averaged
    |y| = 2.2 against a 0.9 knee; summed gradient 0.005 vs 324 for the lite tier) can never learn
    its way back -- Run F's full tier sat at ESR 267.3314 from epoch 1. With the straight-through
    gradient the loss still pulls an over-range raw output down toward the target."""
    if ceiling <= 0:
        return y
    span = ceiling - knee
    a = y.abs()
    out = torch.sign(y) * (a.clamp(max=knee) + span * torch.tanh((a - knee).clamp(min=0.0) / span))
    return y + (out - y).detach() if ste else out


# Gradient steps per epoch when `repeats` is derived. 50 is a round restatement of what the
# fleet already ran: every config used --target-steps 25000, which through run_pipeline's
# nominal-450-epoch formula implied 52-61 steps/epoch on every grid size.
DEFAULT_STEPS_PER_EPOCH = 50

K_KERNEL_SIZES = [
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    15, 15,
    6, 6, 6, 6, 6, 6, 6,
]

K_DILATIONS = [
    1, 3, 7, 17, 41, 101, 239,
    1, 3, 7, 17, 41, 101, 239,
    1, 13,
    1, 3, 7, 17, 41, 101, 239,
]

# The A2 stack's receptive field, COMPUTED from the layer geometry above rather than
# written down. It was written down once, as "2483 samples / 52 ms", and that number was
# wrong by 2.5x -- it reached the template config, this repo's docs and a test assertion,
# and every piece of analysis that reasoned from it (2026-09-11). A dilated stack's
# receptive field is 1 + sum((kernel-1) * dilation), which is 6332 samples / 131.9 ms at
# 48 kHz. The slowest periodicity resolvable inside one window is sr/RF ~ 7.6 Hz: content
# whose state evolves more slowly than that is structurally invisible to the model, which
# is the premise capture_chain.py rests on.
RECEPTIVE_FIELD_SAMPLES = 1 + sum((k - 1) * d for k, d in zip(K_KERNEL_SIZES, K_DILATIONS))


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class FiLM(nn.Module):
    """Feature-wise Linear Modulation: gamma * x + beta.

    gamma_beta() is the ONE place this formula is computed -- forward() (training/live
    inference) and nam_standard.fold_film() (baking) both call it. fold_film() used to
    reimplement this affine step inline, independently of FiLM; that silent duplication
    is exactly the kind of two-place divergence worth avoiding, so both now share this
    method instead.
    """
    def __init__(self, channels: int, cond_dim: int, gamma_bound: float = 0.0,
                 beta_bound: float = 0.0):
        super().__init__()
        # 0 = unbounded (every pre-2026-11-04 model). >0 = soft ceiling: gamma stays inside
        # (1-G, 1+G) and beta inside (-B, B), with slope 1 through the identity point so a
        # small-modulation model is numerically unchanged by it.
        self.gamma_bound = float(gamma_bound)
        self.beta_bound = float(beta_bound)
        self.net = nn.Linear(cond_dim, 2 * channels)
        # Small NON-zero weight so the knob modulates from step 0. A pure-zero init
        # leaves FiLM at identity for ALL cond, and it then under-learns subtle /
        # level-invariant knob effects (the stiff amp head's gain knob changes tone but not
        # level — exactly that case), producing a near-dead knob. Bias still starts
        # near-identity: gamma≈1, beta≈0.
        nn.init.normal_(self.net.weight, std=0.1)
        nn.init.zeros_(self.net.bias)
        self.net.bias.data[:channels].fill_(1.0)

    def gamma_beta(self, cond: torch.Tensor):
        params = self.net(cond)
        gamma, beta = params.chunk(2, dim=-1)
        if self.gamma_bound > 0:
            gamma = 1.0 + self.gamma_bound * torch.tanh((gamma - 1.0) / self.gamma_bound)
        elif self.gamma_bound < 0:
            # POSITIVE-ONLY bound (experimental, 2026-11-27): gamma in (0, 1+G), G = |bound|.
            # A scaled sigmoid through gamma=1 at raw=1 with slope 1 there, like the tanh form.
            # Motivation: in failing runs ~60% of the late-layer runaway was a NEGATIVE gamma
            # flipping a negative pre-activation positive (tmp/film_check/flip_source.py).
            G = -self.gamma_bound
            gamma = (1.0 + G) * torch.sigmoid((1.0 + G) / G * (gamma - 1.0) - math.log(G))
        if self.beta_bound > 0:
            beta = self.beta_bound * torch.tanh(beta / self.beta_bound)
        return gamma, beta

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.gamma_beta(cond)
        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)
        return gamma * x + beta


class LoRA(nn.Module):
    """Low-rank knob-conditioned weight update: delta_x = A(cond) @ (B(cond) @ x).

    An alternative/addition to FiLM for a layer's l1x1: FiLM only ever rescales/shifts
    l1x1's FIXED output via a diagonal per-channel affine transform -- it can never change
    what l1x1 actually computes. LoRA lets the knob genuinely change that computation, via
    a low-rank (rank << channels) additive update to l1x1's effective weight -- conceptually
    W_eff = W_l1x1 + A@B -- applied here as two small matmuls on the SAME input l1x1
    consumes, never materializing the full (channels x channels) delta. See internal
    engineering notes ("LoRA-style knob conditioning") for the motivation (the >3-knob ESR
    ceiling, and a chainsmith zippering report both traced to FiLM's rescale-only ceiling)
    and the exact formula this must match bit-for-bit against the C++ inference side.

    delta() is the ONE place this formula is computed -- forward() and (once it exists)
    nam_standard.fold_lora() both must call it, mirroring FiLM.gamma_beta()'s own
    single-source-of-truth discipline (see FiLM's docstring for the bug class that
    discipline avoids).
    """
    def __init__(self, channels: int, cond_dim: int, rank: int):
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.net_A = nn.Linear(cond_dim, channels * rank)
        self.net_B = nn.Linear(cond_dim, rank * channels)
        # Zero-init net_A (weight AND bias): delta() == 0 for ANY cond, ANY net_B, at step 0,
        # so enabling LoRA never perturbs a model that would otherwise train identically to
        # LoRA-off. net_B gets FiLM's own small-nonzero init so gradients reach net_A via the
        # chain rule through B from the first step -- net_A's own gradient is nonzero even
        # though its zero-init OUTPUT contributes nothing to delta() at step 0.
        nn.init.zeros_(self.net_A.weight)
        nn.init.zeros_(self.net_A.bias)
        nn.init.normal_(self.net_B.weight, std=0.1)
        nn.init.zeros_(self.net_B.bias)

    def delta(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        A = self.net_A(cond).view(b, self.channels, self.rank)
        B = self.net_B(cond).view(b, self.rank, self.channels)
        Bx = torch.bmm(B, x)      # (b, rank, T)
        return torch.bmm(A, Bx)   # (b, channels, T)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.delta(x, cond)


class CondEncoder(nn.Module):
    """Knob-conditioning encoder: params -> [params, tanh(MLP(params))].

    Every FiLM layer is nn.Linear(cond_dim, 2*channels) on whatever `cond` it is handed.
    Without this, cond IS the raw knob vector, so every gamma/beta in the stack is an
    AFFINE function of knob position -- but the circuit's response to a knob is anything
    but (audio-taper pots, a diode clipper's threshold, a power stage saturating past
    0.75). The backbone has to absorb all of that curvature. Measured on the JCM900 2100
    (3 knobs, 343 combos, 2026-11-03): per-combo ESR flat from 0.1 to 0.5 on every knob,
    then rising 1.5-2x to 1.0. LoRA widened the AUDIO path per layer but its A/B were
    also linear in the raw knobs, so the knob map stayed affine -- consistent with it not
    helping.

    This runs ONCE per parameter change, not per sample: the plugin evaluates a tiny MLP
    in the control path and hands the existing per-layer FiLM the same gamma/beta vectors
    it consumes today. The audio inner loop is untouched.

    CONCAT, not replace: the raw knobs stay as the first num_params columns of cond, so
    (a) the affine path FiLM has today is still there verbatim, the MLP only ADDS features,
    and (b) --knob-boost's per-knob column hooks still address the right columns. The MLP's
    final tanh bounds the added features to [-1, 1], a direct guard against the FiLM/
    LeakyReLU runaway that a richer knob map could otherwise feed (LoRA made that ~7x worse).

    forward() is the ONE place this is computed -- ParametricA2.cond() (training/inference)
    and nam_standard.fold_film()/fold_lora() (baking) all go through it, same single-source
    discipline as FiLM.gamma_beta() and LoRA.delta().
    """
    def __init__(self, num_params: int, hidden: int, depth: int = K_COND_DEPTH):
        super().__init__()
        self.num_params = num_params
        self.hidden = hidden
        self.depth = depth
        layers = []
        d = num_params
        for i in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.SiLU() if i < depth - 1 else nn.Tanh())
            d = hidden
        self.net = nn.Sequential(*layers)

    @property
    def out_dim(self) -> int:
        return self.num_params + self.hidden

    @property
    def linears(self) -> list:
        """The Linear stages in forward order -- the export/load weight order."""
        return [m for m in self.net if isinstance(m, nn.Linear)]

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        return torch.cat([params, self.net(params)], dim=-1)


def parse_knob_boost(spec: str) -> dict[str, float]:
    """Parse '--knob-boost' syntax: 'NAME=mult,NAME2=mult2,...' -> {NAME: mult}."""
    boosts: dict[str, float] = {}
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        name, sep, mult = tok.partition("=")
        if not sep:
            raise SystemExit(f"--knob-boost: bad entry {tok!r} (want NAME=mult)")
        boosts[name.strip()] = float(mult)
    return boosts


def register_knob_boost_hooks(model: nn.Module, param_names: list[str],
                              boosts: dict[str, float]) -> int:
    """Scale the backward-pass gradient flowing into specific knobs' FiLM
    conditioning columns, in every FiLM layer of the model.

    FiLM.net is nn.Linear(cond_dim, 2*channels): its weight matrix has one
    INPUT column per knob (column i is entirely and only responsible for knob
    param_names[i]'s contribution to that layer's gamma/beta). With --cond-hidden the
    raw knobs are still columns 0..num_params-1 (CondEncoder CONCATs, it doesn't replace),
    so the hook still lands on the right column; the encoder's own columns, which mix
    every knob, are left alone. Registering a
    gradient hook on that column lets one knob's conditioning pathway learn
    faster without touching the loss function (which stays an honest,
    unweighted measure of fit quality) or any other knob's learning rate --
    unlike --film-lr-mult, which boosts the whole conditioning vector at once.
    Generic over any knob name / any device: this has no mid-hump-overdrive-, Drive-, or
    circuit-specific logic, it only needs a name present in param_names.
    """
    col_mult: dict[int, float] = {}
    for name, mult in boosts.items():
        if name not in param_names:
            raise SystemExit(f"--knob-boost: unknown knob {name!r}; "
                             f"dataset knobs are {param_names}")
        col_mult[param_names.index(name)] = mult

    def make_hook(cols: dict[int, float]):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            for col, mult in cols.items():
                g[:, col] *= mult
            return g
        return hook

    n = 0
    for module in model.modules():
        if isinstance(module, FiLM):
            module.net.weight.register_hook(make_hook(col_mult))
            n += 1
    return n


class A2Layer(nn.Module):
    """Single A2 dilated conv layer with optional FiLM.

    spectral_norm: constrains conv/mixin/l1x1's spectral norm (Lipschitz bound) via
    PyTorch's parametrization system -- see internal engineering notes ("A2"),
    the fix that actually addresses the traced blow-up mechanism (unbounded gain
    compounding through these three stages across the 23-layer residual stack).
    Default False: existing checkpoints/training runs are unaffected until opted in.
    Applying it to ALL THREE stages (not just conv/l1x1) matters -- omitting `mixin`
    (the direct 1x1 injection of the raw audio input) leaves an unbounded parallel
    path into the residual stream that the other two bounds don't cover.

    NOTE: while spectral_norm is applied (see enable_spectral_norm() below), `.weight` on
    these three submodules is a COMPUTED property (from the parametrization's `weight_orig`/
    power-iteration buffers), not a plain leaf Parameter -- code that does `.weight.data.
    copy_(...)` or in-place `.weight.mul_(...)` on them (state-dict loading, nam_standard.
    fold_film()) will silently target the wrong thing. ParametricA2.export_nam() strips this
    back to a plain already-bounded weight via _bake_spectral_norm() before either ever runs.

    Construction ALWAYS builds plain conv/mixin/l1x1 -- spectral_norm wrapping, if wanted, is
    applied via a SEPARATE, later call to enable_spectral_norm(), not here. Why: spectral_norm's
    power-iteration buffers (`_u`/`_v`) are randomly initialized, consuming extra draws from the
    shared global RNG stream. Wrapping inline here would shift every LATER layer's (and, for
    SlimmableParametricA2, every later TIER's) weight initialization relative to an otherwise-
    identical unconstrained run with the same seed -- confirmed empirically (2026-08-02):
    with spectral_norm applied inline, `head.weight` differed between two SlimmableParametricA2
    instances built with identical torch.manual_seed() calls, purely because of this. Deferring
    the wrap to after ALL of a model's raw modules exist (see ParametricA2.enable_spectral_norm()
    and SlimmableParametricA2.__init__) makes every real parameter's initial value bit-identical
    to an unconstrained run with the same seed, isolating A2's actual training-time effect from
    an accidental initialization-lottery difference in side-by-side comparisons.
    """
    def __init__(self, channels: int, kernel_size: int, dilation: int, cond_dim: int,
                lora_rank: int = 0, gamma_bound: float = 0.0, beta_bound: float = 0.0,
                act_bound: float = 0.0):
        super().__init__()
        # act_bound S > 0: soft saturation of the layer's pre-activation after FiLM,
        # h -> S*tanh(h/S) (identity for small h). Caps the late-layer runaway at its source
        # (pre-activations reached hundreds-thousands and flipped sign). 0 = off (every earlier model).
        self.act_bound = float(act_bound)
        # EXPLICIT causal left-pad, not Conv1d(padding=...) + crop. The old form padded
        # BOTH sides (Conv1d has no one-sided padding), computed `pad` extra trailing
        # samples, cropped them off with a slice that produced a NON-CONTIGUOUS tensor,
        # and then needed a .contiguous() copy of the entire [B, C, T] activation per
        # layer per direction -- gigabytes of pure memcpy per step at batch 64, and the
        # non-contiguous intermediate was the suspected trigger for the 2026-07-21 MPS
        # backward-pass hangs. F.pad(x, (pad, 0)) + an unpadded conv yields exactly T
        # already-contiguous samples, numerically identical (left-pad + crop-to-T IS the
        # causal left-pad), and removes the hang trigger at the source. (Verified
        # bit-equal on CPU against the pad-then-crop form; state-dict layout unchanged --
        # padding is not a parameter.)
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.mixin = nn.Conv1d(1, channels, 1, bias=False)
        self.l1x1 = nn.Conv1d(channels, channels, 1)
        self.film = (FiLM(channels, cond_dim, gamma_bound, beta_bound)
                     if cond_dim > 0 else None)
        # Independently toggleable from film -- a layer can have neither, either, or
        # both active. See LoRA's own docstring for why this is additive to l1x1
        # specifically, not a replacement for FiLM's own (earlier, pre-activation) role.
        self.lora = LoRA(channels, cond_dim, lora_rank) if (cond_dim > 0 and lora_rank > 0) else None

    def enable_spectral_norm(self):
        """Wrap conv/mixin/l1x1 with spectral_norm. Call ONLY after every raw module this
        model will ever have already exists -- see the class docstring."""
        self.conv = apply_spectral_norm(self.conv)
        self.mixin = apply_spectral_norm(self.mixin)
        self.l1x1 = apply_spectral_norm(self.l1x1)

    def forward(self, x: torch.Tensor, inp_audio: torch.Tensor, cond: torch.Tensor):
        """Returns (residual_out, post_activation). post_activation is the pre-layer1x1
        LeakyReLU output = the 'skip' term NAM/a2_fast accumulate into the head."""
        h = self.conv(F.pad(x, (self.pad, 0)))
        h = h + self.mixin(inp_audio)
        if self.film is not None:
            h = self.film(h, cond)
        if self.act_bound > 0:
            h = self.act_bound * torch.tanh(h / self.act_bound)
        post_act = F.leaky_relu(h, K_LEAKY_SLOPE)
        residual_out = x + self.l1x1(post_act)
        if self.lora is not None:
            residual_out = residual_out + self.lora(post_act, cond)
        return residual_out, post_act


_DBU_0_RMS_VOLTS = 0.7746  # 0dBu reference (sqrt(0.6W * 600ohm), per NAM's own calibration docs)

# input_level_dbu we EXPORT is DERIVED from the schx Input V0dBFS (dBu of a full-scale sine:
# 20*log10((V0dBFS/sqrt(2))/0.7746)). The derivation itself is correct -- what was wrong was
# V0dBFS: our pedals shipped at 0.1V (amps at 0.03-0.05V), ~20 dB below the LiveSPICE ecosystem
# convention of 1V (verified across upstream + 4 community repos, ~270/282 schx). That is why
# input_level_dbu came out ~-20.8 dBu and a calibrating host over-drove every model ~13-33 dB
# (the host app: inputCalibrationGain_dB = userInterfaceCal_dBu - input_level_dbu). With the schx
# corrected to V0dBFS=1V the derivation yields ~-0.8 dBu, which matches the empirically-tuned
# value and gives a Scarlett 2i2 (+12.5 dBu) the correct ~+13 dB makeup. So the fix is: keep
# deriving from V0dBFS, and set V0dBFS to the 1V convention per device. A device captured on
# real gear may still override with a measured level via config["input_level_dbu"].
# See internal engineering notes and LESSONS #20.


def _schx_input_v0dbfs(schx_path) -> "float | None":
    """Read a .schx's Circuit.Input V0dBFS (volts a digital sample of 1.0 maps to -- see
    schx_to_ngspice.py's Input handling), for computing input_level_dbu at export time.
    Returns None if the file is missing, unparseable, or has no Input component -- the
    metadata field is simply omitted rather than exported wrong."""
    if not schx_path:
        return None
    try:
        root = ET.parse(str(schx_path)).getroot()
    except (ET.ParseError, OSError):
        return None
    for el in root.iter("Element"):
        comp = el.find("Component")
        if comp is None:
            continue
        if "Circuit.Input" not in (comp.get("_Type") or ""):
            continue
        raw = comp.get("V0dBFS")
        if not raw:
            continue
        try:
            return float(raw.split()[0])
        except (ValueError, IndexError):
            return None
    return None


def _input_level_dbu(v0dbfs_volts: float) -> float:
    """NAM's input_level_dbu: dBu RMS of a 1kHz sine at 0dBFS peak (see NAM's calibration
    docs, which describe MEASURING this on a real interface: disconnect from the gear,
    play a 0dBFS 1kHz sine, and read the analog output voltage with a multimeter). V0dBFS
    is a peak-referenced volts-per-digital-sample scale (schx_to_ngspice.py), so a 1kHz
    sine at digital peak 1.0 has RMS = V0dBFS/sqrt(2) -- the arithmetic here is identical
    to NAM's own formula, but the INPUT to it is not a measurement. There is no physical
    interface anywhere in this (ngspice/livespice) pipeline -- V0dBFS is the schx author's
    ASSUMED nominal input level for the circuit, not anything measured. It's a plausible
    stand-in (the reverse-linear-drive pedal's 0.1V is a commonly-cited "typical guitar pickup output" figure,
    not an arbitrary constant) but its provenance has not been verified per-schx against a
    documented source -- treat the exported input_level_dbu as an assumption a host's
    calibration UI can act on, not a measured calibration reference."""
    rms = v0dbfs_volts / math.sqrt(2)
    return 20.0 * math.log10(rms / _DBU_0_RMS_VOLTS)


class ParametricA2(nn.Module):
    """A2 (LeakyReLU, mixed kernels) with FiLM conditioning on knob params.

    Architecture matches the C++ A2FastModel with additional FiLM layers
    for parametric knob control.
    """
    def __init__(self, channels: int, num_params: int, spectral_norm: bool = False,
                lora_rank: int = 0, cond_hidden: int = 0, gamma_bound: float = 0.0,
                beta_bound: float = 0.0, out_knee: float = 0.0, out_ceiling: float = 0.0,
                act_bound: float = 0.0):
        super().__init__()
        if out_ceiling > 0 and not out_ceiling > out_knee > 0:
            raise ValueError(f"output limiter needs 0 < knee < ceiling, got {out_knee}, {out_ceiling}")
        self.out_knee = float(out_knee)
        self.out_ceiling = float(out_ceiling)
        self.channels = channels
        self.num_params = num_params
        self.lora_rank = lora_rank
        self.cond_hidden = cond_hidden
        self.gamma_bound = float(gamma_bound)
        self.beta_bound = float(beta_bound)
        self.act_bound = float(act_bound)
        # Recorded so export_nam()'s _bake_spectral_norm() knows whether there's
        # anything to strip -- see internal engineering notes ("A2").
        self.spectral_norm = False   # set True by enable_spectral_norm() below, if requested
        # Built BEFORE rechannel/layers so its RNG draws land first, in the same position
        # its weights take in the export order (control path first). Per-tier, not shared
        # across a SlimmableParametricA2: each tier exports as a self-contained submodel.
        self.cond_enc = (CondEncoder(num_params, cond_hidden)
                         if (num_params > 0 and cond_hidden > 0) else None)
        cond_dim = self.cond_enc.out_dim if self.cond_enc is not None else num_params
        self.rechannel = nn.Conv1d(1, channels, 1, bias=False)
        self.layers = nn.ModuleList([
            A2Layer(channels, K_KERNEL_SIZES[i], K_DILATIONS[i], cond_dim, lora_rank=lora_rank,
                    gamma_bound=gamma_bound, beta_bound=beta_bound, act_bound=act_bound)
            for i in range(K_NUM_LAYERS)
        ])
        # CAUSAL head: no built-in padding; we left-pad K-1 in forward(). A centered
        # `padding=K_HEAD_KERNEL // 2` (the old behavior) makes output[n] read inputs
        # [n-8, n+7] — i.e. 7 samples of LOOKAHEAD, which a real amp does not have. NAM and
        # a2_fast use a strictly causal head ([n-15, n]), so the same weights played there
        # come out 7 samples late. That constant offset is inaudible on its own, but it
        # comb-filters against any causally-aligned parallel path (dry blend, a second amp,
        # another NAM capture) with a first null near 3.4 kHz. Causal = 0 added latency and
        # bit-alignment with the whole NAM ecosystem. Weight shapes are unchanged.
        self.head = nn.Conv1d(channels, 1, K_HEAD_KERNEL)
        self.head_scale = nn.Parameter(torch.tensor(1.0))
        # Applied LAST, after every raw module above already exists -- see A2Layer's docstring
        # for why (spectral_norm's extra RNG draws must not land between other parameters'
        # initialization). Standalone-construction convenience only: SlimmableParametricA2
        # does NOT rely on this (it always passes spectral_norm=False here and calls
        # enable_spectral_norm() itself afterward, once, across ALL tiers -- see its __init__).
        if spectral_norm:
            self.enable_spectral_norm()

    def enable_spectral_norm(self):
        """Wrap every layer's conv/mixin/l1x1 with spectral_norm. Call only after every raw
        module this instance will ever have already exists (see A2Layer.enable_spectral_norm())."""
        for layer in self.layers:
            layer.enable_spectral_norm()
        self.spectral_norm = True

    def cond(self, params: torch.Tensor) -> torch.Tensor:
        """The conditioning vector every FiLM/LoRA layer sees for raw knob vector `params`:
        the encoder's output when one exists, else `params` itself. The ONE entry point --
        forward() here and the folds in nam_standard.py all call it, so no caller can hand a
        FiLM layer raw knobs that it was trained to see encoded."""
        return self.cond_enc(params) if self.cond_enc is not None else params

    def forward(self, audio: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        x = self.rechannel(audio)
        inp_audio = audio
        cond = self.cond(params)
        # SKIP head: reads the SUM of every layer's post-activation — the standard WaveNet
        # skip connections that NAM, a2_fast and every stock plugin compute.
        skip = None
        for layer in self.layers:
            x, post_act = layer(x, inp_audio, cond)
            skip = post_act if skip is None else skip + post_act
        head_in = skip
        # Causal: left-pad K-1 so output[n] reads only [n-(K-1), n] — no lookahead.
        # The unpadded conv over T + (K-1) samples yields exactly T outputs, so the old
        # trailing crop + .contiguous() were a no-op slice plus a full-tensor copy.
        head_in = F.pad(head_in, (K_HEAD_KERNEL - 1, 0))
        x = self.head(head_in)
        x = x * self.head_scale
        if self.training and self.out_ceiling > 0:
            self._pre_limit = x
        return soft_limit(x, self.out_knee, self.out_ceiling, ste=self.training)

    def weight_count(self) -> int:
        """Total flat float count for .nam export matching C++ order."""
        total = 0
        if self.cond_enc is not None:
            for lin in self.cond_enc.linears:
                total += lin.weight.numel() + lin.bias.numel()
        total += self.rechannel.weight.numel()
        for layer in self.layers:
            total += layer.conv.weight.numel()
            total += layer.conv.bias.numel()
            total += layer.mixin.weight.numel()
            total += layer.l1x1.weight.numel()
            total += layer.l1x1.bias.numel()
            if layer.film is not None:
                total += layer.film.net.weight.numel()
                total += layer.film.net.bias.numel()
            if layer.lora is not None:
                total += layer.lora.net_A.weight.numel()
                total += layer.lora.net_A.bias.numel()
                total += layer.lora.net_B.weight.numel()
                total += layer.lora.net_B.bias.numel()
        total += self.head.weight.numel()
        total += self.head.bias.numel()
        total += 1  # head_scale
        return total

    def _export_weight_block(self) -> list[float]:
        """C++ weight order — Conv layers: out_ch→in_ch→tap (r-major)."""
        w = []
        # Control path first: encoder Linears in forward order, each weight (out, in)
        # row-major then bias -- the same per-Linear convention FiLM.net uses below.
        if self.cond_enc is not None:
            for lin in self.cond_enc.linears:
                w.extend(lin.weight.detach().flatten().tolist())
                w.extend(lin.bias.detach().flatten().tolist())
        w.extend(self.rechannel.weight.detach().flatten().tolist())
        for layer in self.layers:
            w.extend(layer.conv.weight.detach().flatten().tolist())
            w.extend(layer.conv.bias.detach().flatten().tolist())
            w.extend(layer.mixin.weight.detach().flatten().tolist())
            w.extend(layer.l1x1.weight.detach().flatten().tolist())
            w.extend(layer.l1x1.bias.detach().flatten().tolist())
            if layer.film is not None:
                w.extend(layer.film.net.weight.detach().flatten().tolist())
                w.extend(layer.film.net.bias.detach().flatten().tolist())
            if layer.lora is not None:
                w.extend(layer.lora.net_A.weight.detach().flatten().tolist())
                w.extend(layer.lora.net_A.bias.detach().flatten().tolist())
                w.extend(layer.lora.net_B.weight.detach().flatten().tolist())
                w.extend(layer.lora.net_B.bias.detach().flatten().tolist())
        w.extend(self.head.weight.detach().flatten().tolist())
        w.extend(self.head.bias.detach().flatten().tolist())
        w.append(self.head_scale.detach().item())
        return w

    def _load_weight_block(self, it):
        """Consume flat iterator in C++ order, populate weights in-place."""
        if self.cond_enc is not None:
            for lin in self.cond_enc.linears:
                lin.weight.data.copy_(
                    torch.tensor([next(it) for _ in range(lin.weight.numel())]).view_as(lin.weight))
                lin.bias.data.copy_(
                    torch.tensor([next(it) for _ in range(lin.bias.numel())]).view_as(lin.bias))
        self.rechannel.weight.data.copy_(
            torch.tensor([next(it) for _ in range(self.channels)]).view_as(self.rechannel.weight))
        # FiLM/LoRA input width is the ENCODED cond width (num_params + cond_hidden when an
        # encoder exists), not num_params -- read it off the module rather than assuming.
        cond_dim = self.cond_enc.out_dim if self.cond_enc is not None else self.num_params
        for layer in self.layers:
            C = self.channels
            K = layer.conv.weight.shape[-1]
            layer.conv.weight.data.copy_(
                torch.tensor([next(it) for _ in range(K * C * C)]).view_as(layer.conv.weight))
            layer.conv.bias.data.copy_(
                torch.tensor([next(it) for _ in range(C)]).view_as(layer.conv.bias))
            layer.mixin.weight.data.copy_(
                torch.tensor([next(it) for _ in range(C)]).view_as(layer.mixin.weight))
            layer.l1x1.weight.data.copy_(
                torch.tensor([next(it) for _ in range(C * C)]).view_as(layer.l1x1.weight))
            layer.l1x1.bias.data.copy_(
                torch.tensor([next(it) for _ in range(C)]).view_as(layer.l1x1.bias))
            if layer.film is not None:
                np_ = cond_dim
                layer.film.net.weight.data.copy_(
                    torch.tensor([next(it) for _ in range(2 * C * np_)]).view_as(layer.film.net.weight))
                layer.film.net.bias.data.copy_(
                    torch.tensor([next(it) for _ in range(2 * C)]).view_as(layer.film.net.bias))
            if layer.lora is not None:
                np_ = cond_dim
                R = layer.lora.rank
                layer.lora.net_A.weight.data.copy_(
                    torch.tensor([next(it) for _ in range(C * R * np_)]).view_as(layer.lora.net_A.weight))
                layer.lora.net_A.bias.data.copy_(
                    torch.tensor([next(it) for _ in range(C * R)]).view_as(layer.lora.net_A.bias))
                layer.lora.net_B.weight.data.copy_(
                    torch.tensor([next(it) for _ in range(R * C * np_)]).view_as(layer.lora.net_B.weight))
                layer.lora.net_B.bias.data.copy_(
                    torch.tensor([next(it) for _ in range(R * C)]).view_as(layer.lora.net_B.bias))
        self.head.weight.data.copy_(
            torch.tensor([next(it) for _ in range(K_HEAD_KERNEL * self.channels)]).view_as(self.head.weight))
        self.head.bias.data.copy_(
            torch.tensor([next(it) for _ in range(1)]).view_as(self.head.bias))
        self.head_scale.data.copy_(torch.tensor(next(it)))

    def export_weights(self) -> list[float]:
        return self._export_weight_block()

    def load_weights(self, weights: list[float]):
        self._load_weight_block(iter(weights))

    def _bake_spectral_norm(self) -> "ParametricA2":
        """Build a fresh, plain (non-parametrized) copy of this model with conv/mixin/
        l1x1's CURRENT computed (already spectral-norm-bounded) weights baked in as
        ordinary leaf Parameters -- see internal engineering notes ("A2"). Must
        run before anything reads `.weight` as a plain leaf tensor: `_export_weight_block()`
        (below), `nam_standard.fold_film()`'s in-place `.mul_()`, and `load_weights()`'s
        reconstruction from exported floats all assume that shape.

        NOT `copy.deepcopy(self)` + `remove_parametrizations(..., leave_parametrized=True)`:
        confirmed empirically that stripping a parametrization off a deep copy of a
        spectral_norm-wrapped Conv1d corrupts the ORIGINAL module too (`is_parametrized`
        still reports True for it, but its next forward() raises `AttributeError: ...
        has no attribute 'weight'` anyway) -- a torch.nn.utils.parametrize internals
        quirk, not something we can rely on. Building fresh and copying computed VALUES
        only ever *reads* the live model (confirmed side-effect-free), so a model
        mid-training keeps working normally (and can still be resumed/optimized) after
        an intermediate export.
        """
        if not self.spectral_norm:
            return self
        baked = ParametricA2(self.channels, self.num_params, spectral_norm=False,
                             cond_hidden=self.cond_hidden, gamma_bound=self.gamma_bound,
                             beta_bound=self.beta_bound, out_knee=self.out_knee,
                             out_ceiling=self.out_ceiling)
        with torch.no_grad():
            if self.cond_enc is not None:
                baked.cond_enc.load_state_dict(self.cond_enc.state_dict())
            baked.rechannel.weight.copy_(self.rechannel.weight)
            baked.head.weight.copy_(self.head.weight)
            baked.head.bias.copy_(self.head.bias)
            baked.head_scale.copy_(self.head_scale)
            for src, dst in zip(self.layers, baked.layers):
                dst.conv.weight.copy_(src.conv.weight)
                dst.conv.bias.copy_(src.conv.bias)
                dst.mixin.weight.copy_(src.mixin.weight)
                dst.l1x1.weight.copy_(src.l1x1.weight)
                dst.l1x1.bias.copy_(src.l1x1.bias)
                if src.film is not None:
                    dst.film.net.weight.copy_(src.film.net.weight)
                    dst.film.net.bias.copy_(src.film.net.bias)
        return baked

    def export_nam(self, config: dict, metadata: dict, sample_rate: int,
                   input_audio: "np.ndarray | None" = None) -> dict:
        # Rebinding the local `self` (not mutating the instance) so every existing
        # line below transparently reads/exports from the baked copy when this model
        # was trained with spectral_norm=True; a no-op (returns self) otherwise.
        self = self._bake_spectral_norm()
        weights = self.export_weights()

        # Compute gain: run at default knobs (all 0.5), target -18 dBFS output.
        # gain is the scalar the plugin multiplies output by for level normalisation.
        gain = 1.0
        if input_audio is not None:
            device = next(self.parameters()).device
            clip = input_audio[:sample_rate * 10]  # 10 s is enough for RMS
            with torch.no_grad():
                inp = torch.from_numpy(clip).float().unsqueeze(0).unsqueeze(0).to(device)
                params = torch.full((1, self.num_params), 0.5, device=device)
                out = self(inp, params)
            out_rms = float(out.squeeze().cpu().pow(2).mean().sqrt().item())
            target_rms = 10 ** (-18.0 / 20.0)
            if out_rms > 1e-8:
                gain = float(target_rms / out_rms)

        # input_level_dbu: derived from the schx Input V0dBFS (see the module comment near
        # _DBU_0_RMS_VOLTS). Correct only when V0dBFS follows the 1V ecosystem convention
        # (then ~-0.8 dBu). A device captured on real gear may override with a measured value
        # via config["input_level_dbu"]. Omitted if the schx has no readable Input V0dBFS.
        override = config.get("input_level_dbu")
        if override is not None:
            input_level_dbu = float(override)
        else:
            v0dbfs = _schx_input_v0dbfs(config.get("schx"))
            input_level_dbu = _input_level_dbu(v0dbfs) if v0dbfs else None

        param_map = config.get("param_map") or {}
        bounds = config.get("bounds", {})
        defaults = config.get("defaults", {}) or {}
        steps_map = config.get("steps", {}) or {}
        param_defs = []
        for name in config.get("param_names", []):
            lo, hi = bounds.get(name, [0.0, 1.0])
            lo, hi = float(lo), float(hi)
            # Declared default: the circuit's real default knob position (used by
            # bake_nam when no --params is given). Falls back to the range midpoint
            # only if the circuit doesn't declare one — midpoint is wrong for many
            # controls (e.g. a non-midpoint-default pedal's don't center at noon).
            dflt = defaults.get(name)
            dflt = float(dflt) if dflt is not None else round((lo + hi) / 2, 4)
            entry = {
                "name": param_map.get(name, name).strip(),
                "min": lo, "max": hi, "default": dflt,
            }
            # Discrete switch metadata (from --steps at dataset-generation time), for
            # readers (NeuralAmpModelerCore's DSPParamDef.steps) that render an N-position
            # selector instead of a continuous knob. Omitted for ordinary continuous knobs.
            steps = int(steps_map.get(name, 0) or 0)
            if steps >= 2:
                entry["steps"] = steps
            param_defs.append(entry)
        has_lora = self.lora_rank > 0
        has_cond = self.cond_enc is not None
        has_bound = self.gamma_bound != 0 or self.beta_bound > 0
        has_limit = self.out_ceiling > 0
        if has_limit:
            schema_version = K_PARAM_SCHEMA_VERSION_LIMIT
        elif has_bound:
            schema_version = K_PARAM_SCHEMA_VERSION_BOUND
        elif has_cond:
            schema_version = K_PARAM_SCHEMA_VERSION_COND
        elif has_lora:
            schema_version = K_PARAM_SCHEMA_VERSION_LORA
        else:
            schema_version = K_PARAM_SCHEMA_VERSION
        parametric_config = {
            # "type" used to be write-only (exported, read by nothing) -- NeuralAmpModelerCore's
            # fast-path dispatch (a2_fast.cpp's is_parametric_a2_shape()) now reads it to decide
            # whether a model is safe for the hand-optimized fast path ("film" only) or must fall
            # through to the slower but LoRA-aware generic path ("film+lora"). Absent/"film"
            # defaults to fast-path-eligible, so every pre-existing export is unaffected.
            # "+cond" is appended whenever an encoder exists: a2_fast's is_parametric_a2_shape()
            # only fast-paths exactly "film", so an encoder model falls to the generic path,
            # which (until a reader exists) rejects schema_version 3 loudly.
            "type": ("film+lora" if has_lora else "film") + ("+cond" if has_cond else "")
                    + ("+bound" if has_bound else "") + ("+limit" if has_limit else ""),
            "schema_version": schema_version,
            "condition_size": self.num_params,
            # Always "skip" — the one head we support. Declared so readers can REJECT
            # legacy residual/untagged models instead of silently playing garbage.
            "head_mode": "skip",
            "film_layers": [f"layer_{i}" for i in range(K_NUM_LAYERS)],
            "parameters": param_defs,
        }
        if has_lora:
            # Model-wide rank (l1x1-only scope, one rank for every layer -- see the LoRA
            # class docstring). Per-layer ranks aren't supported yet; if that changes, this
            # becomes a list, not a scalar, and needs another schema_version bump.
            parametric_config["lora"] = {"rank": self.lora_rank}
        if has_cond:
            # Enough for a reader to rebuild the control-path MLP exactly and to REFUSE a
            # shape it doesn't implement, rather than guess. Weights are the first
            # sum(out*in + out) floats of the flat list, in forward order.
            parametric_config["cond_encoder"] = {
                "hidden": self.cond_enc.hidden,
                "depth": self.cond_enc.depth,
                "hidden_activation": "silu",
                "output_activation": "tanh",
                "output": "concat",           # cond = [params, mlp(params)]
                "cond_size": self.cond_enc.out_dim,
            }
        if has_bound:
            parametric_config["film_bound"] = {
                "gamma": self.gamma_bound,    # gamma = 1 + G*tanh((raw-1)/G); 0 = unbounded;
                                              # <0 = positive-only sigmoid form (Python readers only)
                "beta": self.beta_bound,      # beta  = B*tanh(raw/B);         0 = unbounded
            }
        if self.act_bound > 0:
            parametric_config["activation_bound"] = self.act_bound  # h = S*tanh(h/S) after FiLM
        if has_limit:
            parametric_config["output_limit"] = {
                "knee": self.out_knee,         # identity for |y| <= knee
                "ceiling": self.out_ceiling,   # |y| < ceiling always; tanh knee between
            }
        layer_config = {
            "layers": self.channels,
            "head_scale": self.head_scale.item(),
            "parametric": parametric_config,
        }
        now = datetime.datetime.now()
        nam_metadata = {
            "date": {
                "year": now.year, "month": now.month, "day": now.day,
                "hour": now.hour, "minute": now.minute, "second": now.second,
            },
            "loudness": -18.0,
            "gain": gain,
            "input_level_dbu": input_level_dbu,
            "name": config.get("name", config.get("circuit", "")),
            "modeled_by": config.get("modeled_by", ""),
            "gear_make": config.get("gear_make", ""),
            "gear_model": config.get("gear_model", config.get("circuit", "")),
            "gear_type": config.get("gear_type", "amp"),
            "tone_type": config.get("tone_type", ""),
        }
        # Strip empty strings so absent fields don't clutter the file
        nam_metadata = {k: v for k, v in nam_metadata.items() if v != "" and v is not None}
        return {
            "version": metadata.get("version", "0.7.0"),
            "architecture": "ParametricWaveNet",
            "config": layer_config,
            "weights": weights,
            "metadata": nam_metadata,
            "sample_rate": sample_rate,
        }


# ---------------------------------------------------------------------------
# Slimmable model (A2 Lite 4ch + A2 Full 8ch, trained jointly)
# ---------------------------------------------------------------------------

K_LITE_CHANNELS = 4
K_FULL_CHANNELS = 8
K_DEFAULT_WIDTHS = [K_LITE_CHANNELS, K_FULL_CHANNELS]   # 2-tier default


def parse_widths(spec) -> list[int]:
    """'3,4,8' -> [3,4,8]; None/'' -> the default [4,8]. Sorted, de-duplicated,
    ascending (narrowest first = the 'lite' tier, widest last = the 'full' tier).
    A single width ('5' -> [5]) is allowed: it trains ONE tier, exported as a
    1-submodel container (see SlimmableParametricA2 for how the single tier maps
    to the `full` role). Useful for training an extra width to later splice into
    an existing container with merge_tiers.py."""
    if not spec:
        return list(K_DEFAULT_WIDTHS)
    if isinstance(spec, (list, tuple)):
        vals = list(spec)
    else:
        vals = [int(x) for x in str(spec).split(",") if x.strip()]
    ws = sorted(set(int(w) for w in vals))
    if not ws:
        raise ValueError(f"--widths needs at least one channel count, got {ws}")
    return ws


class SlimmableParametricA2(nn.Module):
    """N independent ParametricA2 models (one per channel width) trained jointly,
    exported as one SlimmableContainer whose submodels are selected at runtime by
    ascending `max_value` breakpoints.

    Tiers are ordered ascending by width: index 0 = narrowest (the 'lite' tier),
    index -1 = widest (the 'full' tier). Default widths [4, 8] (max_value 0.5 / 1.0);
    pass `--widths 3,8` to reproduce the original 2-tier convention exactly.
    """
    def __init__(self, num_params: int, widths=None, spectral_norm: bool = False,
                lora_rank: int = 0, cond_hidden: int = 0, gamma_bound: float = 0.0,
                beta_bound: float = 0.0, out_knee: float = 0.0, out_ceiling: float = 0.0,
                act_bound: float = 0.0):
        super().__init__()
        self.out_knee = float(out_knee)
        self.out_ceiling = float(out_ceiling)
        self.act_bound = float(act_bound)
        self.widths = parse_widths(widths)
        self.num_params = num_params
        self.cond_hidden = cond_hidden
        self.gamma_bound = float(gamma_bound)
        self.beta_bound = float(beta_bound)
        # spectral_norm is DELIBERATELY NOT passed here (always False per-tier) -- see below.
        # lora_rank, unlike spectral_norm, IS passed straight through per-tier at construction
        # time: LoRA's net_A/net_B are freshly constructed modules (like conv/mixin/film),
        # not a later wrap of an already-existing module, so they carry none of spectral_norm's
        # RNG-draw-order sensitivity -- no deferred enable_lora() call needed.
        # cond_hidden likewise: CondEncoder is a fresh module built inside each tier's
        # constructor, so it has no deferred-enable step either.
        kw = dict(spectral_norm=False, lora_rank=lora_rank, cond_hidden=cond_hidden,
                  gamma_bound=gamma_bound, beta_bound=beta_bound, out_knee=out_knee,
                  out_ceiling=out_ceiling, act_bound=act_bound)
        # Endpoints keep the attribute names `lite`/`full` so state-dict keys stay
        # `lite.*` / `full.*` regardless of the actual widths chosen -- a 2-tier model
        # stays structurally compatible with old 2-tier checkpoints for resume /
        # export_checkpoint as long as `--widths` matches what that checkpoint was
        # trained with (tensor shapes are width-dependent; the key names are not). Any
        # middle tiers live in `mid` (empty ModuleList when widths has just 2 entries).
        if len(self.widths) == 1:
            # A single width is not really "slimmable": build ONE submodel under the
            # `full` role (widest == only tier) so it saves as best.pt / `full.` state
            # keys and exports as a 1-submodel container. `lite` is absent.
            self.lite = None
            self.full = ParametricA2(self.widths[0], num_params, **kw)
            self.mid = nn.ModuleList()
        else:
            self.lite = ParametricA2(self.widths[0], num_params, **kw)
            self.full = ParametricA2(self.widths[-1], num_params, **kw)
            self.mid = nn.ModuleList(ParametricA2(w, num_params, **kw) for w in self.widths[1:-1])
        # spectral_norm applied HERE, in one pass across every tier, only after every tier's raw
        # modules already exist -- see A2Layer's docstring (internal engineering notes,
        # "A2"). Each ParametricA2 above was built with spectral_norm=False specifically so this
        # is the ONLY point any spectral_norm-related RNG draw happens; doing it per-tier during
        # construction (the old behavior) would shift the LATER tiers' raw weight initialization
        # relative to an otherwise-identical unconstrained run with the same seed -- confirmed
        # empirically (2026-08-02): `full.head.weight` differed between two SlimmableParametricA2
        # instances built with identical torch.manual_seed() calls, purely from this ordering.
        if spectral_norm:
            self.enable_spectral_norm()

    def enable_spectral_norm(self, skip_tiers=None):
        """Wrap every tier's conv/mixin/l1x1 with spectral_norm. Call only after every raw
        module across every tier already exists -- see A2Layer.enable_spectral_norm(). Also
        the entry point for the --init-from clip-then-fine-tune retrofit path: apply this
        AFTER loading an old (unconstrained) checkpoint's weights, not before, so the initial
        clip uses the trained weights rather than requiring load_state_dict() to match an
        already-wrapped (and therefore differently-keyed) state dict.

        skip_tiers: labels (from tier_labels()) to leave COMPLETELY untouched -- not just
        excluded from later gradient updates (that's --freeze-tiers' job), but never
        reparametrized at all. The bug this closes: spectral_norm's parametrization clips
        a layer's weight the moment it is wrapped, using the just-loaded values as input --
        that happens regardless of requires_grad, so a tier meant to stay bit-identical to a
        shipped checkpoint (--freeze-tiers) was silently being clipped anyway, before a
        single training step. Measured on a real case: a 'frozen' tier's peak output moved
        -9% to +30% across knob corners from the wrap alone, all before training began, on a
        SEPARATE case up to ~4000x. requires_grad_(False) alone never catches this since the
        parameter tensors it protects don't exist until wrapping already happened."""
        skip = set(skip_tiers or ())
        for label, m in zip(self.tier_labels(), self.submodels):
            if label in skip:
                continue
            m.enable_spectral_norm()

    @property
    def submodels(self):
        """All tiers in ascending-width order."""
        if self.lite is None:                 # single-width: only the `full` tier exists
            return [self.full]
        return [self.lite, *self.mid, self.full]

    def forward(self, audio: torch.Tensor, params: torch.Tensor):
        return [m(audio, params) for m in self.submodels]   # ascending by width

    # --- tier addressing -----------------------------------------------------
    def tier_labels(self) -> list[str]:
        """Endpoints keep role names (lite/full) so existing tooling — metrics
        columns, best-checkpoint filenames, release naming — keeps working;
        middle tiers are labeled by width (e.g. 'w4')."""
        n = len(self.widths)
        if n == 1:
            return ["full"]          # single width lives under the `full` role
        labels = []
        for i, w in enumerate(self.widths):
            if i == 0:
                labels.append("lite")
            elif i == n - 1:
                labels.append("full")
            else:
                labels.append(f"w{w}")
        return labels

    def max_values(self) -> list[float]:
        n = len(self.widths)
        return [round((i + 1) / n, 6) for i in range(n)]   # last == 1.0

    def tier_state_prefix(self, i: int) -> str:
        """State-dict key prefix for the i-th tier (ascending width): the
        endpoints live under 'lite.'/'full.', middle tiers under 'mid.<k>.'."""
        n = len(self.widths)
        if n == 1:
            return "full."           # single width lives under the `full` role
        if i == 0:
            return "lite."
        if i == n - 1:
            return "full."
        return f"mid.{i - 1}."

    def export_nam(self, config: dict, metadata: dict, sample_rate: int,
                   input_audio: "np.ndarray | None" = None) -> dict:
        subs = [m.export_nam(config, metadata, sample_rate, input_audio)
                for m in self.submodels]
        full_nam = subs[-1]   # widest tier supplies the container-level metadata
        return {
            "version": metadata.get("version", "0.7.0"),
            "architecture": "SlimmableContainer",
            "config": {
                "submodels": [
                    {"max_value": mv, "model": s}
                    for mv, s in zip(self.max_values(), subs)
                ]
            },
            "weights": [],
            "metadata": {
                **{k: v for k, v in full_nam["metadata"].items()
                   if k not in ("gain",)},
                "gain": full_nam["metadata"]["gain"],
            },
            "sample_rate": sample_rate,
        }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ParamDataset(torch.utils.data.Dataset):
    """Loads dataset produced by gen_dataset_from_schx.py (livespice backend).

    Expected directory structure:
        dataset/
            sweep.wav        — input audio used during capture
            outputs.npy      — float32 [N_combos, N_samples] (run --combine first)
            params.csv       — idx, knob1, ..., ok, error columns
            config.json      — must contain a "knobs" list
    """
    LOUD_PEAK = 1.0

    def __init__(self, dataset_dir: str, crop_len: int = 48000, repeats: int = 1,
                 mmap: bool = False, holdout_frac: float = 0.0, loud_frac: float = 0.0):
        self.dir = Path(dataset_dir)
        self.loud_frac = float(loud_frac)
        with open(self.dir / "config.json") as f:
            self.config = json.load(f)
        self.param_names = self.config["knobs"]
        self.config["param_names"] = self.param_names  # alias for export_nam
        self.num_params = len(self.param_names)
        self.crop_len = crop_len
        self.repeats = repeats
        self.holdout_frac = float(holdout_frac)

        # Load input sweep AT ITS NATIVE LEVEL -- no RMS rescaling.
        #
        # This used to rescale the whole clip (and, in __getitem__, the target by the SAME
        # scalar) so the file's overall RMS hit a fixed -18dBFS. That is only a valid operation
        # for a LINEAR system: circuit_output(k*x) == k*circuit_output(x) is generally FALSE for
        # a nonlinear distortion/clipping circuit, so any k != 1 taught the network a
        # mathematically wrong input/output relationship at the rescaled level -- outputs.npy
        # was rendered from the ORIGINAL unscaled file, not a k-times-louder one.
        #
        # It also silently broke on high-crest-factor input. The old sweepv5/v6 (synthetic, sweep-tone-
        # dominated, crest factor ~11-12dB, peak-normalized to 0.9 by their own build process)
        # happen to scale DOWN under -18dBFS RMS and stay safe. sweep-v3.wav (NAM's/TONE3000's
        # standard capture sweep -- itself a synthesized sweep+noise-staircase, not a real-playing
        # recording, despite the high crest factor -- crest factor ~21.8dB, native peak already
        # 0.967) scales UP 1.65x under the same formula, pushing its peak to 1.55 -- past 0dBFS in
        # float terms, and (combined with the linear-rescale error above) a plausible root cause
        # of the "unexpected noise, including low frequencies, at loud input levels" reported on
        # two real device retrains: the network trained overwhelmingly around whatever level
        # -18dBFS RMS happened to rescale each file to, with no host-side input calibration to
        # match it back at
        # inference (see the host app's updateInputCalibrationGain -- inert unless the
        # .nam declares an input_level, which export_nam below has never written).
        #
        # k=1 has no such failure mode, for any file, by construction: the input the network
        # trains on is EXACTLY the input that produced the stored target.
        inp_raw, _ = sf.read(str(self.dir / "sweep.wav"))
        if inp_raw.ndim > 1:
            inp_raw = inp_raw.mean(axis=1)
        self.inp = inp_raw.astype(np.float32)

        # Load combined outputs — fully into RAM (fast, high memory) or mmap (low memory, SSD-speed)
        out_path = self.dir / "outputs.npy"
        if not out_path.exists():
            raise FileNotFoundError(
                f"outputs.npy not found. Run first:\n"
                f"  python gen_dataset_from_schx.py --combine {self.dir}"
            )
        if mmap:
            print(f"  Memory-mapping outputs.npy (mmap mode) ...", file=sys.stderr, flush=True)
            self.outputs = np.load(str(out_path), mmap_mode="r")
        else:
            print(f"  Loading outputs.npy into RAM ...", file=sys.stderr, flush=True)
            self.outputs = np.load(str(out_path))

        # Load params.csv — successful rows only, ordered by combination idx.
        # outputs.npy (built by gen_dataset_from_schx.py --combine) is COMPACTED: row i
        # is the i-th surviving .npy in sorted-filename order, not row `idx`. If
        # any combination failed, the raw CSV `idx` has gaps and is no longer a
        # valid row index -- use the post-sort enumeration position instead.
        rows = []
        with open(self.dir / "params.csv", newline="") as f:
            for row in csv.DictReader(f):
                if int(row["ok"]) == 1:
                    rows.append(row)
        rows.sort(key=lambda r: int(r["idx"]))
        self.samples = [
            (i, {n: float(r[n]) for n in self.param_names})
            for i, r in enumerate(rows)
        ]

        self._build_holdout()
        self._check_output_diversity()

    def _check_output_diversity(self) -> None:
        """Spot-check a sample of output pairs for accidental duplicates."""
        if len(self.samples) < 2:
            return
        rng = np.random.default_rng(42)
        check = rng.choice(len(self.samples), size=min(20, len(self.samples)), replace=False)
        for i in range(len(check)):
            for j in range(i + 1, len(check)):
                idx_i = self.samples[int(check[i])][0]
                idx_j = self.samples[int(check[j])][0]
                if np.abs(self.outputs[idx_i] - self.outputs[idx_j]).max() < 1e-7:
                    warnings.warn(
                        f"Outputs {idx_i} and {idx_j} are identical "
                        f"— dataset may be invalid. Check param_map names "
                        "in gen_dataset_from_schx.py match circuit component names."
                    )

    def __len__(self):
        return len(self.samples) * self.repeats

    def __getitem__(self, idx):
        return self.item_at(idx % len(self.samples), None)

    def sig_len_for(self, real_idx: int) -> int:
        """Usable signal length for one combo -- what a crop start is drawn against."""
        combo_idx, _ = self.samples[real_idx]
        return min(len(self.inp), self.outputs[combo_idx].shape[0])

    HOLDOUT_BLOCKS = 8

    def _build_holdout(self):
        """Reserve ~holdout_frac of the recording as HOLDOUT_BLOCKS equal blocks spread evenly
        through the source-sweep segment of a build_excitation.py excitation. The lead silence,
        pads and the appended chirps/bursts are never held out: the chirps are what teach the
        model where the output stops increasing. Training crops are drawn only from the gaps
        between blocks, so no training crop overlaps a validation window."""
        sig_len = int(min(len(self.inp), self.outputs.shape[1]))
        self.holdout_blocks = []
        if self.holdout_frac > 0:
            region = (0, sig_len)
            br = (self.config.get("input") or {}).get("build_recipe")
            if br and br.get("source") and br.get("args"):
                sr = int(br["source"].get("samplerate", 48000))
                r0 = int(round(float(br["args"].get("lead_silence_s") or 0) * sr))
                n = int(br["source"]["frames"])
                if br["args"].get("sweep_dur"):
                    n = min(n, int(sr * float(br["args"]["sweep_dur"])))
                region = (r0, min(r0 + n, sig_len))
            else:
                print("  WARNING: dataset has no build_recipe, so holdout blocks span the WHOLE "
                      "recording and may include chirps; pass --holdout-frac 0 to disable.",
                      file=sys.stderr)
            nb = self.HOLDOUT_BLOCKS
            blk = int(sig_len * self.holdout_frac) // nb
            slice_len = (region[1] - region[0]) // nb
            if blk < self.crop_len or blk > slice_len:
                raise ValueError(
                    f"--holdout-frac {self.holdout_frac} gives {nb} blocks of {blk} samples, "
                    f"which must fit between crop_len {self.crop_len} and the {slice_len}-sample "
                    f"slices of the source-sweep region {region}")
            for i in range(nb):
                lo = region[0] + i * slice_len + (slice_len - blk) // 2
                self.holdout_blocks.append((lo, lo + blk))
        gaps, pos = [], 0
        for lo, hi in self.holdout_blocks:
            gaps.append((pos, lo))
            pos = hi
        gaps.append((pos, sig_len))
        self._train_gaps = [(a, b) for a, b in gaps if b - a > self.crop_len]
        self._train_cum = np.cumsum([b - a - self.crop_len for a, b in self._train_gaps])

        self._loud_starts = None
        if self.loud_frac > 0:
            from scipy.ndimage import maximum_filter1d
            peak = maximum_filter1d(np.abs(self.inp), size=self.crop_len,
                                    origin=-(self.crop_len // 2))
            loud = np.flatnonzero(peak >= self.LOUD_PEAK)
            ok = np.zeros(len(self.inp), dtype=bool)
            for a, b in self._train_gaps:
                ok[a:b - self.crop_len + 1] = True
            self._loud_starts = loud[ok[loud]]
            if len(self._loud_starts) == 0:
                raise ValueError(f"--loud-crop-frac {self.loud_frac} but no training window "
                                 f"reaches input peak {self.LOUD_PEAK}")

    def _draw_train_start(self) -> int:
        if self._loud_starts is not None and np.random.rand() < self.loud_frac:
            return int(self._loud_starts[np.random.randint(len(self._loud_starts))])
        r = np.random.randint(0, int(self._train_cum[-1]))
        g = int(np.searchsorted(self._train_cum, r, side="right"))
        return self._train_gaps[g][0] + r - (int(self._train_cum[g - 1]) if g else 0)

    def item_at(self, real_idx: int, start):
        """One (input, target, params) crop for combo `real_idx`. `start=None` draws a RANDOM
        crop (the historical behaviour, used for training); an int pins the window, which is
        how FixedWindowVal makes every validation epoch score the same audio."""
        combo_idx, params = self.samples[real_idx]

        inp = self.inp
        out_row = self.outputs[combo_idx]          # mmap row view — not materialized yet

        sig_len = min(len(inp), out_row.shape[0])
        if sig_len > self.crop_len:
            if start is None:
                start = self._draw_train_start()
            start = min(int(start), sig_len - self.crop_len)
            inp = inp[start:start + self.crop_len]
            out = out_row[start:start + self.crop_len].astype(np.float32)
        else:
            pad = self.crop_len - sig_len
            inp = np.pad(inp[:sig_len], (0, pad))
            out = np.pad(out_row[:sig_len].astype(np.float32), (0, pad))

        inp_t = torch.from_numpy(inp.copy()).float().unsqueeze(0)
        out_t = torch.from_numpy(out.copy()).float().unsqueeze(0)
        params_t = torch.tensor([params[n] for n in self.param_names]).float()
        return inp_t, out_t, params_t


class FixedWindowVal(torch.utils.data.Dataset):
    """Validation view whose crop windows are FIXED, so every epoch scores the same audio.

    ParamDataset re-crops randomly on every __getitem__ call, including for the val split, so
    two validations of IDENTICAL weights differ: on deluxe_tubes2_c12q_v2 the 11 epochs with
    lr < 1e-8 (weights unchanged) read w8 ESR 0.0084 .. 0.0179 (~26% CV), 2026-10-05. The
    "new best if lower" rule then picks the luckiest crop draw, and the saved best ESR is
    optimistic. With fixed windows an ESR difference between epochs is a WEIGHT difference,
    which makes taking the lowest ESR the right rule. NAM's own trainer validates on fixed
    windows for the same reason.

    One item per val index (grouped_random_split keeps >=1 val sample for EVERY knob combo, so
    every combo is scored every epoch). `passes` windows per item, each its own deterministic
    start drawn from (seed, combo index, pass); validate() calls set_pass(k) before pass k, so
    --val-passes N means N different but FIXED windows per combo, not N identical readings.
    """
    def __init__(self, dataset: "ParamDataset", indices, seed: int = 0, passes: int = 1):
        self.dataset = dataset
        self.indices = list(indices)
        self.seed = int(seed)
        self.passes = max(1, int(passes))
        self.current_pass = 0
        self._starts = {}                    # (real_idx, pass) -> start, drawn once

    def set_pass(self, k: int):
        self.current_pass = int(k) % self.passes

    def window_start(self, real_idx: int, k: int):
        ds = self.dataset
        span = ds.sig_len_for(real_idx) - ds.crop_len
        if span <= 0:
            return 0
        key = (real_idx, k)
        if key not in self._starts:
            rng = np.random.default_rng([self.seed, int(real_idx), int(k)])
            if ds.holdout_blocks:
                b_lo, b_hi = ds.holdout_blocks[int(rng.integers(0, len(ds.holdout_blocks)))]
                self._starts[key] = b_lo + int(rng.integers(0, b_hi - b_lo - ds.crop_len))
            else:
                self._starts[key] = int(rng.integers(0, span))
        return self._starts[key]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        real_idx = self.indices[i] % len(self.dataset.samples)
        return self.dataset.item_at(real_idx, self.window_start(real_idx, self.current_pass))


# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------

def grouped_random_split(n_samples: int, n_groups: int, val_split: float, seed: int):
    """Splits a repeats-expanded dataset into train/val indices, guaranteeing every real
    knob combo keeps at least one training example, and (once it has 2+ repeats) at least
    one val example too.

    A plain `torch.utils.data.random_split` over the full repeats-expanded index range
    treats every (combo, repeat) pair as independent, so at low `--repeats` (worst case,
    `--repeats 1`) it can send a combo's ONLY example entirely to val -- that combo then
    trains on nothing while every other combo trains fine, and nothing reports it. Grouping
    by combo (index % n_groups, matching ParamDataset.__getitem__'s `real_idx = idx %
    len(self.samples)`) and splitting each group independently makes that impossible.

    Uses `ceil`, not `round`, for each group's val count: `round` needs
    `count * val_split >= 0.5` before it contributes anything to val at all (and Python's
    round-half-to-even makes that threshold itself unreliable right at .5), so a group
    could sit at 0 val examples for a wide range of `count`. `ceil(count * val_split)` is
    >= 1 for ANY count >= 1 and val_split > 0, so every group with room (count >= 2)
    reliably gets both sides represented -- at the cost of overshooting the requested
    val_split at low --repeats (e.g. count=2 forces a 50% split for that group, not 5%).
    See main()'s min_repeats_for_split for keeping that overshoot small.

    A group of size 1 has no room: giving it any val share would empty its train side, so
    it is kept entirely in train. If EVERY group is size 1 (--repeats 1), n_val degrades to
    0 for the whole dataset -- validation disappears rather than silently starving specific
    combos.
    """
    if n_groups <= 0 or n_samples == 0 or val_split <= 0:
        return list(range(n_samples)), []
    g = torch.Generator().manual_seed(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for group in range(n_groups):
        members = list(range(group, n_samples, n_groups))
        count = len(members)
        n_val_g = min(math.ceil(count * val_split), max(0, count - 1))
        if n_val_g == 0:
            train_idx.extend(members)
            continue
        perm = torch.randperm(count, generator=g).tolist()
        val_idx.extend(members[i] for i in perm[:n_val_g])
        train_idx.extend(members[i] for i in perm[n_val_g:])
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

# (fft, hop, win) per resolution — shared by mrstft_loss and ParamLoss._stft_mags.
_MRSTFT_RESOLUTIONS = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]

# Hann windows cached per (length, device). torch.hann_window used to be allocated
# INSIDE every torch.stft call — 12-24 fresh GPU tensors per training step.
_HANN_CACHE: dict = {}


def _hann(win: int, device) -> torch.Tensor:
    key = (win, str(device))
    w = _HANN_CACHE.get(key)
    if w is None:
        w = _HANN_CACHE[key] = torch.hann_window(win, device=device)
    return w


_STFT_MAG_EPS = 1e-8  # matches auraloss's STFTLoss default `eps`


def _stft_mags(x: torch.Tensor) -> list:
    """The three MRSTFT magnitude spectra of [B, 1, T] audio. Clamped to sqrt(eps) at the
    source (matching auraloss's `x_mag = sqrt(clamp(real**2+imag**2, min=eps))`) so a
    log-magnitude loss downstream never sees log(0)."""
    mags = []
    for fft, hop, win in _MRSTFT_RESOLUTIONS:
        s = torch.stft(x.squeeze(1), fft, hop, win, _hann(win, x.device), return_complex=True)
        mags.append(torch.sqrt(torch.clamp(s.real**2 + s.imag**2, min=_STFT_MAG_EPS)))
    return mags


def _mrstft_combine(p_mags: list, t_mags: list) -> torch.Tensor:
    """Spectral convergence + log-magnitude L1 per resolution, averaged across
    resolutions -- matches auraloss's MultiResolutionSTFTLoss DEFAULT weights (w_sc=1.0,
    w_log_mag=1.0, w_lin_mag=0.0 -- the official NAM trainer's own default, vendored
    from auraloss). We used to compute ONLY the raw-linear-magnitude L1 term, i.e.
    exactly the one component auraloss disables by default.

    Both components are scale-invariant, unlike a raw-linear-magnitude L1: spectral
    convergence is a Frobenius-norm RATIO (scale cancels top and bottom); log-magnitude
    L1 is invariant to a uniform gain k on both signals because log(k*x) - log(k*y) =
    log(x) - log(y) (the log(k) terms cancel). That matters here specifically because
    ParamDataset no longer forces every dataset to a shared reference RMS (see
    internal engineering notes #18) -- each device now trains at its own native level, and a
    scale-DEPENDENT loss term would silently carry a different effective weight per
    device depending on how loud that device's own data happens to be. ESR (the other
    term in ParamLoss) was already scale-invariant by construction; this closes the gap
    on MRSTFT so it doesn't undermine that."""
    total = torch.tensor(0.0, device=p_mags[0].device)
    for pm, tm in zip(p_mags, t_mags):
        sc = torch.norm(tm - pm, p="fro") / torch.norm(tm, p="fro")
        log_mag = F.l1_loss(torch.log(pm), torch.log(tm))
        total = total + sc + log_mag
    return total / len(p_mags)


def mrstft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT loss -- see _mrstft_combine for the actual formula."""
    return _mrstft_combine(_stft_mags(pred), _stft_mags(target))


def pre_emphasis(x: torch.Tensor, coef: float) -> torch.Tensor:
    """First-order high-pass.

    NAM's trainer offers this (`pre_emph_coef` + `pre_emph_weight`) but it is OFF BY DEFAULT, and
    there it is an extra *MSE* term. Do not cite it as precedent for applying it to ESR.

    Distortion character lives in the harmonics. Un-emphasised, the loss is dominated by
    low-frequency fundamental energy, which is the easy part."""
    if coef <= 0.0:
        return x
    return x[..., 1:] - coef * x[..., :-1]


def esr_per_example(pred: torch.Tensor, target: torch.Tensor, floor: float) -> torch.Tensor:
    """Error-to-signal ratio, normalised PER EXAMPLE, then averaged.

    NOTE, and heed it -- NAM's own trainer carries this warning:

        "Be careful when computing ESR on minibatches! The average ESR over a minibatch of data
         is not the same as the ESR of all of the same data calculated at once (because of the
         denominator). (Hint: think about what happens if one item in the minibatch is all
         zeroes...)"

    That is a direct warning about this function. And it bites us *precisely where we care*: the
    crops we are trying to upweight -- the fading tails -- ARE the near-silent ones. A 0.5 s crop
    at RMS 0.09 has energy ~194, but a crop deep in a decay tail has energy ~0.02, and a silent
    one has ~0. An absolute epsilon does not save you: it is negligible for the loud crops and
    useless for the quiet ones.

    So the denominator is floored RELATIVE TO THE BATCH: no example may be normalised by less than
    `floor` times the batch's mean energy. A silent crop then contributes a bounded amount instead
    of an unbounded one, while a genuinely quiet-but-real crop is still counted at full weight.

    Why depart from NAM's plain MSE at all -- see below. Short version: NAM is a STATIC modeller.
    One device, one knob setting, one input level. It has no combinations, so the cross-setting
    energy bias that motivates this simply does not exist for it, and MSE is a perfectly good
    objective there. Our problem is parametric: 126 combinations spanning a 70x ENERGY range. That
    is a different optimisation problem and it needs a different objective. The justification is
    our own measurement (internal engineering notes), NOT an appeal to NAM.

    This is the whole point. Plain MSE is an ABSOLUTE error, so a crop's influence on the
    gradient is proportional to its ENERGY — which has two consequences we measured on
    Large Muffin and both of them are bad:

      * ACROSS the knob grid, output RMS spans 0.090 .. 0.755 — a 70x ENERGY ratio. Under MSE
        the loudest 8% of combinations take 28% of the gradient and the quietest half get 17%.
        The parametric model neglects the quiet settings, which drags its average ESR above a
        static model's. It was never only a capacity problem.

      * WITHIN a combination, a decaying note's tail is worth nothing. On the most distorted
        Large Muffin setting, windows below -40 dB of peak are 8.2% of the DURATION and 0.00% of
        the GRADIENT. That is the reverse-linear-drive pedal's bug: as a note fades, the model drops the
        distortion, because staying dirty down there earns it nothing.

    Dividing by each example's own energy makes every combination, and every crop, count
    equally -- by construction."""
    num = ((pred - target) ** 2).sum(dim=(1, 2))
    den = (target ** 2).sum(dim=(1, 2))
    den = torch.clamp(den, min=floor * den.mean().detach() + 1e-12)
    return (num / den).mean()


class ParamLoss(nn.Module):
    """ESR (per-example) + MRSTFT, with optional pre-emphasis.

    `--loss mse` restores the old absolute-error behaviour, for A/B only. It is not a good
    objective: we REPORT ESR but used to TRAIN on MSE, so the metric and the objective
    disagreed about what mattered."""

    def __init__(self, mrstft_weight: float = 0.1, kind: str = "esr",
                 pre_emph: float = 0.85, floor: float = 0.05):
        super().__init__()
        self.mrstft_weight = mrstft_weight
        self.kind = kind
        self.pre_emph = pre_emph
        self.floor = floor

    def precompute(self, target: torch.Tensor) -> dict:
        """Target-side loss terms, computed ONCE per batch and shared across tiers.

        A slimmable step calls the criterion once per tier against the SAME target;
        without this, the target's pre-emphasis and its three STFTs are recomputed
        per tier — up to ~37% of the MRSTFT work duplicated on a 4-tier run. The
        target carries no autograd graph, so the cached tensors are plain constants
        and reusing them across sequential per-tier backward passes is safe."""
        return {"t_pre": pre_emphasis(target, self.pre_emph) if self.kind == "esr" else None,
                "t_mags": _stft_mags(target)}

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                cache: dict = None) -> torch.Tensor:
        if self.kind == "esr":
            p = pre_emphasis(pred, self.pre_emph)
            t = cache["t_pre"] if cache is not None else pre_emphasis(target, self.pre_emph)
            main = esr_per_example(p, t, self.floor)
        else:
            main = F.mse_loss(pred, target)
        t_mags = cache["t_mags"] if cache is not None else _stft_mags(target)
        p_mags = _stft_mags(pred)
        mrstft = sum(F.l1_loss(pm, tm) for pm, tm in zip(p_mags, t_mags)) / len(p_mags)
        return main + self.mrstft_weight * mrstft


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, criterion, device, clip_norm=1.0,
                epoch: int = 0, total_epochs: int = 0, log_interval: int = 10,
                amp_dtype=None, scaler=None, per_tier_clip=False, guard_stats=None,
                overshoot_weight=0.0):
    """One epoch. Two deliberate structural choices, both numerically identical to
    the naive form:

    NO PER-STEP HOST SYNC. `total_loss += loss.item()` forced a full MPS queue
    drain every step, making the loop strictly alternate CPU batch-prep / GPU
    compute (with num_workers=0 they are the same thread's turns). The loss is
    accumulated as an on-device tensor and .item() happens only at the
    log_interval print — which sits INSIDE the armed watchdog region, so a wedged
    GPU queue still gets caught: the blocking sync happens under a 45 s timer at
    most log_interval steps after the wedge.

    PER-TIER FORWARD+BACKWARD for slimmable models. Tiers share no weights and
    the joint loss is an unweighted sum, so sum-then-backward and sequential
    per-tier backward produce identical gradients (modulo fp reduction order).
    Sequential frees each tier's activation graph before the next tier's forward
    runs, so peak memory is ~the LARGEST tier instead of the SUM of tiers — the
    sum is what forced 4-tier runs down to batch 32 on a 48 GB M4 Pro (Jetsam,
    internal engineering notes §12).

    GRAD CLIPPING: --per-tier-clip (default off) switches between one joint
    clip_grad_norm_ call over every tier's parameters combined, vs a separate call
    per tier over just that tier's own parameters. Joint clipping means a tier
    with much larger gradients can dominate the shared norm and set the *other*
    tier's effective step size almost entirely — measured directly on a live
    [5,6]-width mid-hump-overdrive-pedal run: the wider tier's mean grad norm was ~5x the narrower
    tier's (96% of the combined squared norm from 58% of the combined parameter
    count), and the joint clip triggered on every sampled step. NAM's own
    PackedLightningModule has the identical joint-clip shape (no per-submodel
    override found in its source), so this isn't a bug relative to upstream —
    just an untested lever. optimizer.step() still happens once per step either
    way, over whichever clip result each tier's grads end up with."""
    import contextlib
    model.train()
    slimmable = isinstance(model, SlimmableParametricA2)
    can_cache = isinstance(criterion, ParamLoss)

    # --amp: autocast wraps ONLY the model forward. The prediction is cast back to
    # fp32 before the criterion, so ESR/MRSTFT — including the near-silent tails
    # the loss is specifically designed to weight — are always scored in fp32.
    def fwd(m, x, p):
        if amp_dtype is None:
            return m(x, p)
        with torch.autocast(device_type=device, dtype=amp_dtype):
            pred = m(x, p)
        return pred.float()

    def bwd(loss):
        (scaler.scale(loss) if scaler is not None else loss).backward()

    def step_loss_for(m, x, p, target, cache):
        pred = fwd(m, x, p)
        loss = criterion(pred, target, cache) if cache is not None else criterion(pred, target)
        if overshoot_weight > 0 and m.out_ceiling > 0:
            loss = loss + overshoot_weight * overshoot_penalty(m._pre_limit, m.out_ceiling)
            m._pre_limit = None
        return loss

    total_loss = torch.zeros((), device=device)
    # Windowed separately from total_loss: total_loss is the epoch-cumulative sum
    # returned below (and written to metrics.csv) and must stay untouched. Without
    # this, a single nan/inf step anywhere in the epoch poisons total_loss for
    # every remaining log line of that epoch (nan + anything = nan), making one
    # isolated, correctly-skipped overflow look like a sustained breakdown. This
    # window resets every log_interval steps so a bad step only contaminates the
    # one print it actually happened in.
    window_loss = torch.zeros((), device=device)
    window_start = 0
    for step, (inp, out, params) in enumerate(loader):
        _watchdog_arm(f"epoch {epoch} step {step}")
        inp, out, params = inp.to(device), out.to(device), params.to(device)
        optimizer.zero_grad()
        if slimmable:
            cache = criterion.precompute(out) if can_cache else None
            step_loss = torch.zeros((), device=device)
            for m in model.submodels:
                loss = step_loss_for(m, inp, params, out, cache)
                # --freeze-tiers: a fully-frozen tier's loss has no grad_fn (every
                # input is a non-trainable leaf), so .backward() would raise "does
                # not require grad". Still scored (visible in step_loss/logging)
                # for monitoring, just not backpropagated.
                if any(p.requires_grad for p in m.parameters()):
                    bwd(loss)
                step_loss += loss.detach()
        else:
            loss = step_loss_for(model, inp, params, out, None)
            bwd(loss)
            step_loss = loss.detach()
        if scaler is not None:
            scaler.unscale_(optimizer)   # so clip_grad_norm_ sees true gradients
        # --skip-nonfinite-grad (guard_stats is a dict): clip_grad_norm_ returns the pre-clip
        # norm, so a non-finite one is visible here. Such a step is DROPPED (no optimizer
        # step), not clipped: an infinite norm scales every gradient by zero, which leaves
        # every tier with a no-op update, and Adam's momentum would still move the weights.
        # Costs one host sync per step, only when the guard is on.
        max_norm = clip_norm if clip_norm > 0 else float("inf")
        if clip_norm > 0 or guard_stats is not None:
            if per_tier_clip and slimmable:
                norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm)
                         for m in model.submodels]
            else:
                norms = [torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)]
            if guard_stats is not None and not bool(torch.isfinite(torch.stack(norms)).all()):
                guard_stats["skipped"] = guard_stats.get("skipped", 0) + 1
                optimizer.zero_grad()
                _watchdog_disarm()     # step_loss is not added: a non-finite one would poison the epoch mean
                continue
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        total_loss += step_loss
        window_loss += step_loss
        if log_interval > 0 and (step + 1) % log_interval == 0:
            window_n = step + 1 - window_start
            scale_str = f"  scale={scaler.get_scale():.0f}" if scaler is not None else ""
            print(f"  [{epoch:3d}/{total_epochs}] step {step+1}/{len(loader)}  "
                  f"loss={window_loss.item()/window_n:.6f}{scale_str}", file=sys.stderr, flush=True)
            window_loss = torch.zeros((), device=device)
            window_start = step + 1
        _watchdog_disarm()
    return total_loss.item() / len(loader)


class DivergenceGuard:
    """--rollback-factor: restore the last healthy weights when a tier's validation ESR jumps.

    Seed 43 of the JCM900 limiter run lost its lite tier twice (epochs 1512 and 1806): the
    ESR went 0.035 -> 0.07 -> 0.19 -> 200+ and never came back, and the joint gradient clip
    then froze the full tier for the rest of the run. A rollback keeps the epochs that
    were still good. A tier is DIVERGED when its val ESR is non-finite or exceeds
    `factor` x its own best so far; HEALTHY when every tier is within HEALTHY_RATIO x its
    best. A snapshot (model + optimizer, host copies) is refreshed every `every` epochs, but
    only while healthy. Each rollback scales the learning rate by `lr_scale` (the cosine
    scheduler works from the live group lr, so the cut persists), and at most
    `max_rollbacks` are taken, after which the run continues as before."""
    HEALTHY_RATIO = 1.5

    def __init__(self, factor, lr_scale=0.5, every=25, max_rollbacks=5, patience=1, recover_after=0):
        self.factor, self.lr_scale = float(factor), float(lr_scale)
        self.every, self.max_rollbacks = int(every), int(max_rollbacks)
        self.patience, self.recover_after = max(1, int(patience)), int(recover_after)
        self.snap, self.snap_epoch, self.rollbacks = None, None, 0
        self.bad_streak, self.cuts, self.clean_epochs = 0, 0, 0

    @property
    def enabled(self):
        return self.factor > 0

    def diverged(self, esr_by, best_esr):
        if not self.enabled:
            return []
        out = []
        for lbl, e in esr_by.items():
            b = best_esr.get(lbl)
            if not math.isfinite(e) or (b is not None and math.isfinite(b) and e > self.factor * b):
                out.append(lbl)
        return out

    def healthy(self, esr_by, best_esr):
        return all(math.isfinite(e) and (not math.isfinite(best_esr.get(l, float("inf")))
                                         or e <= self.HEALTHY_RATIO * best_esr[l])
                   for l, e in esr_by.items())

    def maybe_snapshot(self, epoch, model, optimizer, esr_by, best_esr):
        if not self.enabled or not self.healthy(esr_by, best_esr):
            return False
        if self.snap is not None and epoch - self.snap_epoch < self.every:
            return False
        self.snap = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                     "opt": copy.deepcopy(_opt_state_cpu(optimizer))}
        self.snap_epoch = epoch
        return True

    def should_rollback(self, esr_by, best_esr):
        """(diverged tiers, trigger). A NON-FINITE ESR triggers at once; a jump beyond
        factor x best must persist for `patience` consecutive epochs, so a one-epoch
        validation spike is ignored (seed 43's epoch-1056 spike lasted one epoch and may
        have been noise, yet cost 14 epochs and half the learning rate for the rest of the
        run). The F2 collapse stayed above the threshold from epoch 1513 on."""
        bad = self.diverged(esr_by, best_esr)
        if not bad:
            self.bad_streak = 0
            return bad, False
        self.clean_epochs = 0
        self.bad_streak += 1
        immediate = any(not math.isfinite(esr_by[l]) for l in bad)
        return bad, immediate or self.bad_streak >= self.patience

    def maybe_recover_lr(self, optimizer):
        """Undo ONE learning-rate cut after `recover_after` consecutive epochs with no
        divergence signal (0 = never). Call once per epoch when nothing diverged. Returns
        True when a cut was undone."""
        if not self.enabled or self.recover_after <= 0 or self.cuts <= 0:
            return False
        self.clean_epochs += 1
        if self.clean_epochs < self.recover_after:
            return False
        for g in optimizer.param_groups:
            g["lr"] /= self.lr_scale
        self.cuts -= 1
        self.clean_epochs = 0
        return True

    def can_rollback(self):
        return self.enabled and self.snap is not None and self.rollbacks < self.max_rollbacks

    def rollback(self, model, optimizer):
        """Restore the snapshot and cut the learning rate. Returns the epoch it was taken at."""
        model.load_state_dict(self.snap["model"])
        optimizer.load_state_dict(copy.deepcopy(self.snap["opt"]))
        dev = next(model.parameters()).device
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(dev)
        self.rollbacks += 1
        self.cuts += 1
        self.bad_streak, self.clean_epochs = 0, 0
        for g in optimizer.param_groups:
            g["lr"] *= self.lr_scale
        return self.snap_epoch


def _opt_state_cpu(optimizer):
    sd = optimizer.state_dict()
    st = {k: {kk: (vv.detach().cpu().clone() if isinstance(vv, torch.Tensor) else vv)
              for kk, vv in v.items()} for k, v in sd["state"].items()}
    return {"state": st, "param_groups": copy.deepcopy(sd["param_groups"])}


def validate(model, loader, criterion, device, val_passes: int = 1):
    """Returns (mean_val_loss, esr_per_tier) where esr_per_tier is a list of ESRs
    in ascending-width order (len = #tiers; a single-element list for a plain,
    non-slimmable model).

    ESR here is per-example — each example normalised by its OWN target energy,
    then averaged across the batch — with the same floor `criterion` trains
    against (falls back to ParamLoss's own default, 0.05, for callers that pass a
    plain criterion with no `.floor`, e.g. export_checkpoint.py's verification
    step). This matches both NAM's own official esr() (nam/models/losses.py:
    per-example mean over the sample axis, THEN mean over the batch axis — NOT a
    single ratio over the whole batch at once) and this codebase's own training
    objective (esr_per_example). No pre-emphasis here, unlike the training loss:
    pre-emphasis is a loss-SHAPING choice specific to this codebase, not part of
    NAM's esr() definition, and every other circuit's published ESR_RECORD.md
    already reports plain (non-pre-emphasised) ESR -- changing that would make
    this circuit's numbers incomparable to its own history and to every other one.

    Previously this used a plain batch-aggregate ratio (sum of squared error over
    the WHOLE batch / sum of target energy over the whole batch), which is neither
    of the above: a batch's ratio is dominated by whichever examples in it happen
    to be loudest, so the reported number (and therefore best-checkpoint
    selection) could vary by tens of percent from one random crop draw to the
    next, independent of actual model quality -- see param_train.py's own
    esr_per_example() docstring ("the reverse-linear-drive pedal's bug") for why training's loss
    already avoided this; validate() just never got the same fix.

    val_passes repeats the ENTIRE val_loader this many times, averaging every pass
    into the same running total. ParamDataset re-crops randomly on every single
    __getitem__ call (see its own docstring), so iterating the same loader again
    draws genuinely different random windows, not the same ones twice -- this is
    real additional coverage, not a wasted repeat. NAM's own trainer never needed
    this: its Dataset uses fixed, non-random sample windows (checked directly,
    nam/data.py), so its validation is already fully deterministic epoch to epoch.
    This codebase's parametric extension (many knob combinations, each covered via
    randomly-cropped repeats) is what introduces the noise val_passes averages
    down -- increasing it trades epoch wall-clock time for a less noisy reading
    (variance falls roughly as 1/val_passes, i.e. std roughly as 1/sqrt(val_passes)
    for independent draws), which matters most for best-checkpoint selection
    (see the plain "if new < best: save" rule below in the training loop, which
    has no other noise-smoothing of its own -- NAM's own PackedBestCheckpoint uses
    the identical rule, checked directly, so there was no existing technique to
    borrow; making the input to that rule less noisy is the mitigation available
    without changing the selection rule itself).
    """
    model.eval()
    slimmable = isinstance(model, SlimmableParametricA2)
    can_cache = isinstance(criterion, ParamLoss)
    floor = getattr(criterion, "floor", 0.05)
    total_loss = 0.0
    esr_sums = None
    n = 0
    with torch.no_grad():
        for _pass in range(max(1, val_passes)):
            if hasattr(loader.dataset, "set_pass"):
                loader.dataset.set_pass(_pass)     # FixedWindowVal: pass k = its own fixed windows
            for inp, out, params in loader:
                inp, out, params = inp.to(device), out.to(device), params.to(device)
                if slimmable:
                    preds = model(inp, params)                        # list, ascending width
                    cache = criterion.precompute(out) if can_cache else None
                    total_loss += sum(criterion(p, out, cache) if can_cache
                                      else criterion(p, out) for p in preds).item()
                    e = [esr_per_example(p, out, floor).item() for p in preds]
                else:
                    pred = model(inp, params)
                    total_loss += criterion(pred, out).item()
                    e = [esr_per_example(pred, out, floor).item()]
                esr_sums = e if esr_sums is None else [a + b for a, b in zip(esr_sums, e)]
                n += 1
    if not n:
        raise RuntimeError(
            "validation produced no batches -- the val DataLoader is empty. Almost always "
            "drop_last discarding a val split smaller than one batch; lower --batch-size or "
            "enlarge the split.")
    return total_loss / n, [s / n for s in esr_sums]


# ---------------------------------------------------------------------------
# Parameter sensitivity check
# ---------------------------------------------------------------------------

def param_sensitivity(model: ParametricA2, device: str,
                      sweep: np.ndarray, n_steps: int = 11) -> dict:
    """Sweep each knob from 0→1, measure output change.

    Returns dict of {param_name: max_output_diff}.
    If any diff is below threshold, the model may not have learned
    parametric behavior.
    """
    model.eval()
    inp = torch.from_numpy(sweep).float().unsqueeze(0).unsqueeze(0).to(device)
    results: dict[str, float] = {}
    with torch.no_grad():
        ref_params = torch.full((1, model.num_params), 0.5, device=device)
        ref_out = model(inp, ref_params)
        for pi in range(model.num_params):
            max_diff = 0.0
            for step in range(n_steps):
                p = step / (n_steps - 1)
                params = torch.full((1, model.num_params), 0.5, device=device)
                params[0, pi] = p
                out = model(inp, params)
                diff = (out - ref_out).abs().max().item()
                max_diff = max(max_diff, diff)
            results[f"param_{pi}"] = max_diff
    return results


# ---------------------------------------------------------------------------
# Graceful-stop signalling (for open-ended --epochs 0 training)
# ---------------------------------------------------------------------------

_STOP_REQUESTED = False


def _request_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[stop] signal received — finishing current epoch, then saving and exiting.",
          file=sys.stderr, flush=True)


def should_stop(ckpt_dir) -> bool:
    """True if a stop was requested via SIGINT/SIGTERM or a STOP sentinel file
    in the checkpoint dir. Consumes the STOP file so a later resume won't
    immediately re-trigger."""
    if _STOP_REQUESTED:
        return True
    if ckpt_dir is not None and (ckpt_dir / "STOP").exists():
        try:
            (ckpt_dir / "STOP").unlink()
        except OSError:
            pass
        print("[stop] STOP file found — finishing up and exiting.", file=sys.stderr, flush=True)
        return True
    return False


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def nam_variant(output: Path, tag: str) -> Path:
    """Sibling .param.nam path carrying a tag.

    model.param.nam + "best_lite" -> model.best_lite.param.nam
    """
    name = output.name
    if name.endswith(".param.nam"):
        base = name[: -len(".param.nam")]
        return output.with_name(f"{base}.{tag}.param.nam")
    return output.with_name(f"{output.stem}_{tag}{output.suffix}")


def export_nam_state(model, state, dataset, path: Path, device):
    """Export `state`'s weights to a .param.nam at `path`, then restore the
    model's current weights (so training can continue untouched)."""
    current = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.to(device)
    nam = model.export_nam(dataset.config, {"version": "0.7.0"}, sample_rate=48000,
                           input_audio=dataset.inp)
    path.write_text(json.dumps(nam, separators=(",", ":")))
    model.load_state_dict(current)
    model.to(device)


def export_composite_nam(model, best_state: dict, dataset, path: Path, device):
    """Splice each tier's OWN best-epoch weights (already in best_state, no disk I/O)
    into one composite SlimmableContainer and export it -- the same "optimal" artifact
    release_run.sh's compose step / export_checkpoint.py --compose build from checkpoint
    FILES after the fact, done here directly from what's already in memory during
    training. Same cost class as export_nam_state (called once per improving tier
    already, every epoch): tensor copies and one state_dict load, no forward pass, no
    disk read -- the splice below is the only new work, and it's just dict assignment.
    Restores the model's current weights afterward so training continues untouched.

    Caller's job, not this function's: skip calling this when any tier is still
    missing a best_state entry (composing needs all of them) -- see the call site."""
    current = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    labels = model.tier_labels()
    composite = {k: v.clone() for k, v in current.items()}
    for i, lbl in enumerate(labels):
        pref = model.tier_state_prefix(i)
        for k, v in best_state[lbl].items():
            if k.startswith(pref):
                composite[k] = v.clone() if hasattr(v, "clone") else v
    model.load_state_dict(composite)
    model.to(device)
    nam = model.export_nam(dataset.config, {"version": "0.7.0"}, sample_rate=48000,
                           input_audio=dataset.inp)
    path.write_text(json.dumps(nam, separators=(",", ":")))
    model.load_state_dict(current)
    model.to(device)


def resolve_device(requested: str) -> str:
    """"auto" -> cuda, else mps, else HARD FAIL; anything else (including an explicit
    "cpu") passes through unchanged.

    CPU training isn't "slow", it's realistically infeasible: a real device grid runs
    into hundreds/thousands of combinations and tens of thousands of gradient steps
    (see README: System Requirements), and letting --device auto silently land on cpu
    just queues a run that will never finish -- a warning that's easy to miss in
    scrollback isn't enough of a guard against that. So auto refuses outright when no
    GPU is available. An EXPLICIT --device cpu is a deliberate choice (e.g. debugging
    a few steps on a laptop, not a real run) and is honored as asked, no refusal --
    that's the escape hatch for anyone who genuinely wants it anyway."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    sys.exit(
        "\n" + "#" * 64 + "\n"
        "# ERROR: no GPU detected (torch.cuda/mps both unavailable) -- refusing to\n"
        "# start. A real training run has tens of thousands of gradient steps; CPU-\n"
        "# only training is not realistically feasible for one (see README: System\n"
        "# Requirements), not just slow. If a GPU IS present, check your torch\n"
        "# install matches it (CUDA/ROCm/MPS wheel, not the CPU-only default).\n"
        "# To proceed on CPU anyway (e.g. a short debugging run, not a real one),\n"
        "# pass --device cpu explicitly instead of --device auto.\n"
        + "#" * 64)


def verify_export_round_trip(nam_data: dict, model, num_params: int, device,
                             test_inp=None, test_params=None) -> list[tuple[str, float]]:
    """Reconstruct each exported submodel from its OWN weights list (the same
    ParametricA2(...).load_weights() path any real reader uses) and diff its forward pass
    against the live in-memory submodel it was exported from. Returns [(tier_label,
    max_diff), ...]; a real export/reload bug shows up as a large, non-tiny max_diff for the
    affected tier(s), not necessarily an exception.

    Pulled out of main() so this exact check -- including the lora_rank threading fix -- is
    directly testable, not just exercised as a side effect of running a real training pipeline."""
    if test_inp is None:
        test_inp = torch.randn(1, 1, 8192, device=device)
    if test_params is None:
        test_params = torch.rand(1, num_params, device=device)
    results = []
    # Pair each exported submodel with its SOURCE tier by ascending width. (Both
    # nam_data["config"]["submodels"] and model.submodels are width-ascending, and
    # tier_labels() matches that order.) Earlier this hardcoded ["lite","full"],
    # which for 3+ tiers mislabeled and compared the wrong pair (e.g. the 4ch export
    # vs the 8ch model) — a false WARN that also never tested the widest tier.
    for sm_data, lbl, src in zip(nam_data["config"]["submodels"],
                                 model.tier_labels(), model.submodels):
        ch = sm_data["model"]["config"]["layers"]
        # lora_rank from the SOURCE submodel (src.lora_rank) -- without this, a LoRA-trained
        # model reconstructs m2 as lora_rank=0, so load_weights() consumes each layer's extra
        # lora.net_A/net_B weights as if they belonged to the NEXT layer's conv/mixin/l1x1,
        # corrupting every downstream layer. Not caught by a hard error (load_weights doesn't
        # validate weight count) -- silently produces a real but wrong forward pass, which is
        # exactly what surfaced as a large-but-finite round-trip WARN instead of a crash.
        # cond_hidden for the same reason: without it m2 has no encoder, so the encoder's
        # leading weights would be consumed as rechannel/conv weights and every FiLM
        # layer would be built num_params wide instead of num_params + cond_hidden.
        m2 = ParametricA2(ch, num_params, lora_rank=src.lora_rank, cond_hidden=src.cond_hidden,
                          gamma_bound=src.gamma_bound, beta_bound=src.beta_bound,
                          out_knee=src.out_knee, out_ceiling=src.out_ceiling,
                          act_bound=src.act_bound)
        m2.load_weights(sm_data["model"]["weights"])
        m2.to(device)
        with torch.no_grad():
            o1 = src(test_inp, test_params)
            o2 = m2(test_inp, test_params)
        results.append((lbl, (o1 - o2).abs().max().item()))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

#: Default ceiling for SGDR cycle growth under --restart-mult > 1, in epochs. 1200 is the
#: largest cycle length that still showed a live tail when every mult=2 run's metrics.csv
#: was replayed (2026-09-15, 7 runs / 29 cycles) -- see --restart-max-period's help text
#: and docs/scaling-training.md for the measurement and for why capping tighter is wrong.
DEFAULT_RESTART_MAX_PERIOD = 1200


def resolve_restart_max_period(requested, restart_period, restart_mult):
    """Resolve --restart-max-period's effective value. Returns (value, notice, error).

    `requested` is None when the flag was not passed (take the default) and an int when it
    was (honor it exactly, 0 meaning opt out). Distinguishing those two matters for both
    branches below: neither should fire on a config the user did not actually ask for.

    The default is ON (1200) because uncapped geometric growth has a measured failure mode
    -- cycles of 2400/4800 epochs wasting up to 30%% of their length -- and because it
    bounds --stale-cycles, whose patience is otherwise unbounded in epoch terms under
    mult>1. `0` opts out and restores the historical uncapped behavior exactly.
    """
    if requested is None:
        # Not passed. A default ceiling at or below the user's own starting period would
        # silently pin T_i at that period and turn an explicitly requested --restart-mult
        # into a no-op. Refuse to do that from a default: disable the cap and say so. The
        # user asked for those cycle lengths; a value they never typed should not override
        # that, only an explicit --restart-max-period should.
        if restart_period >= DEFAULT_RESTART_MAX_PERIOD:
            return 0, (f"--restart-period {restart_period} is at or above the default "
                       f"--restart-max-period ceiling ({DEFAULT_RESTART_MAX_PERIOD}), which "
                       f"would pin every cycle to {restart_period} epochs and make "
                       f"--restart-mult {restart_mult} a no-op. Leaving cycle growth "
                       f"UNCAPPED. Pass --restart-max-period explicitly to set one."), None
        return DEFAULT_RESTART_MAX_PERIOD, None, None
    if requested == 0:
        return 0, None, None                      # explicit opt-out
    if requested < restart_period:
        return None, None, (
            f"--restart-max-period ({requested}) is below --restart-period "
            f"({restart_period}): the cap can only stop cycle GROWTH, not shrink the "
            f"starting cycle. Lower --restart-period instead.")
    # Explicitly set at mult=1 is harmless but certainly not what the caller intended;
    # only say so when they actually typed it (--restart-max-period, that is -- this branch
    # only reaches at all when it was passed). restart_mult==1 no longer means "the default"
    # since 2026-09-20 (--restart-mult itself now defaults to 2) -- it means the caller
    # explicitly opted back into flat cycles, which is exactly when this no-op warning is
    # most worth surfacing, not less.
    if restart_mult == 1:
        return requested, (f"--restart-max-period {requested} is a no-op at --restart-mult 1 "
                           f"(cycles never grow past --restart-period {restart_period})."), None
    return requested, None, None


#: Epoch-counted plateau patience used when SGDR cycle length is capped. Originally set to
#: 1500 (2026-09-16) via max(1500, 1.25 * max_period) -- see git history -- chosen so that
#: at the max_period=1200 default, patience > cap guaranteed any stopping window spanned a
#: complete cycle (trough included), defusing the cosine-tail artifact. Lowered to a FLAT
#: 750 (2026-09-20) and decoupled from max_period on request, after re-checking the 41-run
#: drought distribution (longest ever followed by improvement: 1164 epochs, the 4-knob Joyo
#: run at its knob-count ESR ceiling; next worst 664; everything else <= 303) -- 750 sits
#: strictly between those two, so it does not expose any of the other 40 runs, only the one
#: outlier, whose exact forfeited ESR gain was never measured (no --stale-epochs value in
#: [665, 1163] was simulated against real data). KNOWN REGRESSION: since this is no longer
#: coupled to max_period, patience (750) sits BELOW the 1200 max_period default, so the
#: trough-coverage guarantee resolve_stale_rules() used to provide is GONE -- a stop can
#: now fire mid-cycle, before that cycle's own LR trough, for any run whose cycle has grown
#: (via --restart-mult > 1) past 750 epochs. NO LONGER INERT BY DEFAULT (2026-09-20):
#: --restart-mult itself now defaults to 2, so a default run's cycles WILL grow past 750
#: (the 800-epoch cycle, the 5th restart) before the 1200 max_period cap flattens them --
#: only an explicit --restart-mult 1 keeps cycle length pinned to --restart-period and
#: reliably under 750.
DEFAULT_STALE_EPOCHS = 750


def resolve_stale_rules(stale_cycles, stale_epochs, max_period):
    """Resolve the two plateau-stop defaults. Returns (stale_cycles, stale_epochs, notice).

    Either argument is None when not passed (take the default) and an int when passed
    (honor it exactly, 0 meaning disabled).

    WHY THE DEFAULT FLIPPED (2026-09-16). --stale-cycles 3 was the default and
    --stale-epochs 0 (off). Simulating both rules against 41 distinct runs' own cycle
    structures and improvement timelines showed the cycle rule is not merely wasteful but
    UNSAFE: it would have fired early on 14 of 41 runs, in the worst case (a distortion
    pedal run, 2026-07-19) stopping at epoch 3198 when that run went on minting new bests
    until 9321 -- forfeiting a 2.615x better model. --stale-epochs 1500 fired early on
    none of them. The old default was not wrong so much as under-sampled: it generalised
    from a single replayed run, and the cycle rule's patience in EPOCH terms swings wildly
    with --restart-period x --restart-mult, which is exactly what makes it hard to reason
    about. An epoch count is directly interpretable.

    Note the two rules are OR'd (whichever fires first stops the run), so simply switching
    --stale-epochs on while leaving --stale-cycles at 3 would change nothing in precisely
    those 14 dangerous cases -- the cycle rule still fires first. The epoch rule has to
    REPLACE it, which is why this disables --stale-cycles rather than merely adding to it.

    The swap is gated on the cycle cap being active. --stale-epochs' own help warns it is
    not immune to the cosine-tail artifact (a new best tends to land near each LR trough,
    so a pure epoch counter can fire mid-cycle during a high-LR stretch that would have
    found a best at the next trough). A cap USED TO make that impossible when patience was
    kept > max_period (see git history for the 1.25x-coupled formula this replaced): with
    every cycle <= max_period and patience > max_period, any window of `stale_epochs`
    consecutive epochs necessarily spanned at least one complete cycle, trough included.

    KNOWN REGRESSION (2026-09-20): patience is now DEFAULT_STALE_EPOCHS flat (750),
    decoupled from max_period on request, to shorten the default plateau wait below the
    1500 the 1.25x coupling forced at the standard max_period=1200. This DROPS the
    trough-coverage guarantee above -- 750 < 1200, so a run whose cycle has grown (via
    --restart-mult > 1) past 750 epochs can now stop mid-cycle. Inert at the default
    --restart-mult 1, where cycle length is just --restart-period and is typically far
    under 750; only load-bearing risk for a deliberately-growing-cycle run. See
    DEFAULT_STALE_EPOCHS's own comment for the drought-distribution evidence behind 750
    specifically (it clears the 41-run dataset's second-worst real drought, 664 epochs,
    with margin, and only forfeits the one 1164-epoch outlier that 1500 was sized to
    cover).

    With no cap, cycles grow without bound, no epoch-counted rule has a trough-coverage
    guarantee at all, and the historical cycle-counted default is still the safer rule --
    so keep it.
    """
    notice = None
    if max_period > 0:
        if stale_epochs is None:
            stale_epochs = DEFAULT_STALE_EPOCHS
        if stale_cycles is None:
            stale_cycles = 0
    else:
        # Uncapped: no trough-coverage guarantee, so keep the historical rule.
        if stale_epochs is None:
            stale_epochs = 0
        if stale_cycles is None:
            stale_cycles = 3
            notice = ("cycle growth is uncapped, so --stale-cycles 3 stays the plateau rule "
                      "(an epoch-counted stop can fire mid-cycle without a cap to guarantee "
                      "it spans an LR trough). Pass --stale-epochs explicitly to add one.")
    if stale_cycles == 0 and stale_epochs == 0:
        notice = ("both plateau rules are disabled (--stale-cycles 0 --stale-epochs 0) -- this "
                  "run will train until you touch the STOP file or it is killed.")
    return stale_cycles, stale_epochs, notice


def cap_sgdr_cycle(scheduler, max_period):
    """Clamp a CosineAnnealingWarmRestarts cycle length (T_i) to `max_period` epochs.

    Implements --restart-max-period: stops --restart-mult's geometric growth at a fixed
    ceiling, after which every cycle stays that length (mult effectively reverts to 1).

    Direct assignment to T_i is safe because the bare scheduler.step() branch -- the ONLY
    one this file ever reaches, see restore_scheduler_on_resume's docstring -- is purely
    incremental (T_cur += 1; on wrap, T_cur %= T_i and T_i *= T_mult). It never re-derives
    T_i from last_epoch, so a clamped T_i is stable and self-perpetuating. torch's OTHER
    branch, step(epoch), DOES recompute T_i as T_0 * T_mult**n with no knowledge of any
    cap and would silently undo this -- which is why this is a clamp applied at known
    points rather than a constructor argument.

    The max(T_cur + 1, ...) floor is NOT optional. get_lr() computes
    eta_min + (base_lr - eta_min) * (1 + cos(pi * T_cur / T_i)) / 2, so a T_i clamped
    BELOW a mid-cycle T_cur pushes the cosine argument past pi and drives LR below
    eta_min -- outright negative for T_cur/T_i in (1, 2), which ascends the loss instead
    of descending it. Callers that clamp at a cycle boundary (T_cur == 0) can never hit
    that; a --resume that newly introduces or lowers the cap mid-cycle can, and the floor
    gives it the same behavior restore_scheduler_on_resume already chose for a changed
    --restart-mult: the in-flight cycle keeps its length, the cap applies at the next
    boundary.

    Returns True if T_i actually changed (callers on the resume path must then refresh the
    LR already pushed into the param groups).
    """
    if max_period <= 0 or getattr(scheduler, "T_i", None) is None:
        return False
    capped = max(scheduler.T_cur + 1, min(scheduler.T_i, max_period))
    if capped == scheduler.T_i:
        return False
    scheduler.T_i = capped
    return True


#: Default --restart-lr-floor: restart an SGDR cycle early once its LR would fall below this.
#: 1e-6 on measured data (2026-10-05, 6 completed cycles of 400+ epochs on 3 runs): the epochs
#: below 1e-6 are 4.3% of a cycle (up to 5.8% at 1200) and the cycle's best smoothed ESR never
#: landed below 1e-6 (it sat at 3e-6..5e-5, median 1e-5) -- smoothed ESR already equals the
#: cycle's final level by then. 1e-5 would save 14-19% but clips the region where long cycles
#: put their best (3.5e-6 on the 1200-epoch cycle), so it is deliberately NOT the default.
DEFAULT_RESTART_LR_FLOOR = 1e-6

#: Early restart is skipped when the cycle's peak LR is below this multiple of the floor. The
#: peak decays (--restart-decay) toward the floor over a long run; without this guard the LR
#: would fall under the floor within a few epochs of every restart and the schedule would
#: degenerate into back-to-back restarts.
RESTART_FLOOR_MIN_RATIO = 10.0


def early_restart_at_floor(scheduler, optimizer, floor):
    """Restart the SGDR cycle NOW if the LR just set for the next epoch is below `floor`.

    Call right after scheduler.step(), before anything consumes the new LR. Forces exactly the
    wrap CosineAnnealingWarmRestarts.step() performs at a cycle's natural end (T_cur -> 0,
    T_i *= T_mult) and pushes the peak LR into the param groups, so everything downstream that
    keys off `T_cur == 0` -- restart decay, the max-period cap, cycle checkpoints, the stale
    rule -- treats it as an ordinary restart, and resume needs no new state (T_cur/T_i are
    already saved).

    Returns (completed_epochs, nominal_T_i, lr_before) when it restarted, else None.
    `completed_epochs` is how long the cycle ACTUALLY ran (shorter than T_i), which is what the
    decay scaling should use.

    No-ops: floor <= 0; not a SGDR scheduler; the cycle just restarted on its own (T_cur == 0);
    LR still at/above the floor; or the cycle's peak is within RESTART_FLOOR_MIN_RATIO of the
    floor (see that constant).
    """
    if floor is None or floor <= 0 or getattr(scheduler, "T_cur", None) is None:
        return None
    if scheduler.T_cur == 0:
        return None
    lr_now = optimizer.param_groups[0]["lr"]
    if lr_now >= floor or scheduler.base_lrs[0] < RESTART_FLOOR_MIN_RATIO * floor:
        return None
    completed, nominal = int(scheduler.T_cur), scheduler.T_i
    scheduler.T_cur = 0
    scheduler.T_i = scheduler.T_i * scheduler.T_mult
    for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
        group["lr"] = base                       # get_lr() at T_cur == 0 is exactly the peak
    scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
    return completed, nominal, lr_now


def restart_decay_factor(completed_cycle_len, restart_period, restart_decay):
    """Ceiling-decay factor for a just-finished SGDR cycle, scaled by its length.

    `restart_decay` is the decay factor per `restart_period`-worth of epochs, raised to the
    power of how many of those the completed cycle actually spanned. This keeps the
    PER-EPOCH decay rate constant as --restart-mult grows cycle lengths, instead of the
    same flat per-restart factor firing less and less often as cycles get longer -- at
    --restart-mult 1 (cycle length always == restart_period) this is identical to applying
    `restart_decay` flat at every restart, the historical behavior.
    """
    return restart_decay ** (completed_cycle_len / restart_period)


def restore_scheduler_on_resume(scheduler, optimizer, ckpt, open_ended, make_scheduler,
                                max_period=0):
    """Reconstruct `scheduler` to match a resumed checkpoint's true position.

    CosineAnnealingLR (fixed --epochs > 0) -- unchanged from before this fix. Direct
    last_epoch construction is exact for THIS scheduler (no T_cur/T_i concept to get out
    of sync); confirmed reconstructing via -1 + explicit .step(epoch) instead is NOT
    numerically identical here (~0.06% LR difference -- torch's own "closed form vs
    chainable form" distinction, see its step() deprecation warning), so deliberately not
    touched here.

    CosineAnnealingWarmRestarts (open-ended, --epochs 0) -- ITS constructor does NOT
    replay restart history when given a raw last_epoch: torch's source sets
    self.T_cur = last_epoch and self.T_i = T_0 directly, with no attempt to re-derive
    which cycle that absolute epoch actually falls in. That is fine at last_epoch < T_0
    (a fresh-ish run) but nonsensical once training has passed its first cycle (T_cur ends
    up far bigger than T_i). Left uncorrected, this "heals" itself only by accident: since
    param_train.py always calls the bare scheduler.step() (no epoch arg -- the ONLY call
    site that has the correct closed-form re-derivation is the explicit-epoch step(epoch)
    branch, never reached in the training loop), the naive T_cur/T_i increment-and-wrap
    logic needs several epochs of spurious wrap-arounds before T_cur < T_i again --
    confirmed empirically 2026-09-01 on a real resume at epoch 2499: 5 bogus wraps in 5
    epochs, LR bouncing 0.5/0.86/0.32/0.91/0.35x eta_max before settling into an arbitrary
    ~1600-epoch cycle nobody asked for. Every --resume past the first cycle hit this, not
    just one that also changes --restart-mult; it was just never visible enough to notice
    before.

    New-format checkpoints (scheduler_T_cur/T_i present, saved by this fixed version)
    restore the exact position directly, no re-derivation needed -- this also gives the
    sensible behavior when --restart-mult is CHANGED on resume: keep the current cycle's
    position/length exactly as it was, apply the new mult only once this cycle completes,
    not retroactively. Old checkpoints (saved before this fix existed) fall back to
    torch's OWN correct closed-form formula (the explicit-epoch step(epoch) branch,
    confirmed numerically exact for CosineAnnealingWarmRestarts -- unlike CosineAnnealingLR
    above, its custom step() has no separate "closed form" path to diverge from) -- exact
    for any run that never changed --restart-mult mid-training, which covers every
    checkpoint from before this fix existed to change it. Not exact for a checkpoint
    produced mid-transient by the bug itself (arbitrary T_cur/T_i at that moment,
    unrecoverable) -- a one-time, already-incurred imprecision on the first upgrade.

    Returns the scheduler to use (may be a new instance).
    """
    if not (ckpt is not None and "scheduler_last_epoch" in ckpt):
        return scheduler
    if not open_ended:
        return make_scheduler(ckpt["scheduler_last_epoch"])
    if ckpt.get("scheduler_T_cur") is not None and ckpt.get("scheduler_T_i") is not None:
        scheduler.T_cur = ckpt["scheduler_T_cur"]
        scheduler.T_i = ckpt["scheduler_T_i"]
        scheduler.last_epoch = ckpt["scheduler_last_epoch"]
        # --restart-max-period applied to a checkpoint saved before the cap existed, or by
        # a run that had it off / set higher. No LR refresh needed here: get_lr() below
        # runs after this, off the already-capped T_i. See cap_sgdr_cycle() for why the
        # mid-cycle case keeps the in-flight cycle's length rather than clamping into it.
        cap_sgdr_cycle(scheduler, max_period)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # get_lr() outside step() is intentional here
            lrs = scheduler.get_lr()
        for group, lr in zip(optimizer.param_groups, lrs):
            group["lr"] = lr
        scheduler._last_lr = lrs
        return scheduler
    scheduler = make_scheduler(-1)
    scheduler.step(ckpt["scheduler_last_epoch"])
    # Old-format checkpoint: the line above deliberately uses torch's step(epoch) branch
    # for its exact closed-form re-derivation -- which is also the one branch that
    # RECOMPUTES T_i (as T_0 * T_mult**n) with no knowledge of the cap, so re-apply it
    # here. Unlike the new-format path, this one must also re-run get_lr(): step(epoch)
    # has already pushed an uncapped-T_i LR into the param groups.
    if cap_sgdr_cycle(scheduler, max_period):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # get_lr() outside step() is intentional here
            lrs = scheduler.get_lr()
        for group, lr in zip(optimizer.param_groups, lrs):
            group["lr"] = lr
        scheduler._last_lr = lrs
    return scheduler


def main():
    ap = argparse.ArgumentParser(
        description="Train parametric A2 + FiLM NAM model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dataset", required=True, type=Path,
                    help="Dataset directory from gen_dataset_from_schx.py")
    ap.add_argument("--output", "-o", required=True, type=Path,
                    help="Output .param.nam file path")
    ap.add_argument("--epochs", type=int, default=100,
                    help="Number of training epochs, or 0 = open-ended: run until "
                         "stopped (touch <ckpt>/STOP, or SIGINT/SIGTERM). Best models "
                         "export live, so you can stop whenever they're good enough. "
                         "(default: %(default)s)")
    ap.add_argument("--restart-period", type=int, default=50,
                    help="Open-ended mode: SGDR cosine-warm-restart period in epochs "
                         "(default: %(default)s). Each low-LR trough tends to mint a new best.")
    ap.add_argument("--restart-mult", type=int, default=2,
                    help="Open-ended mode: SGDR period multiplier per restart "
                         "(1 = equal cycles; 2 = doubling). (default: %(default)s, changed from "
                         "1 on 2026-09-20.) Every full-LR restart pays a roughly FIXED recovery "
                         "cost regardless of cycle length (see --restart-decay's own "
                         "~7-epoch-avg / ~30-epoch-worst-case measurement) -- so at mult=1's "
                         "equal-length cycles that fixed cost stays a constant FRACTION of the "
                         "whole run no matter how long you train (measured: 23 cycles of 150 "
                         "epochs = 3,387 epochs total, ~54%% of it re-climbing). mult=2 grows "
                         "each cycle geometrically (150, 300, 600, 1200, 2400, ...) while the "
                         "recovery cost per restart stays fixed, so the wasted fraction shrinks "
                         "toward zero as training continues (same total epoch budget, same "
                         "measurement basis: ~9%% wasted) -- pair it with --restart-decay for the "
                         "other half of the same problem (each reset still climbs all the way "
                         "back to the same eta_max, undoing some of what the low-LR trough just "
                         "built). CAVEAT (unresolved as of 2026-09-20, see docs/scaling-"
                         "training.md \"Option A\"): the one real before/after comparison behind "
                         "this default changed restart-period, restart-mult, restart-decay AND lr "
                         "at once, plus warm-started -- it measured 3.7x better ESR in 35%% fewer "
                         "steps, but that result is NOT cleanly attributable to mult=2 alone (a "
                         "longer FLAT --restart-period might amortize the same fixed recovery "
                         "cost just as well; the doc's proposed 3-arm disambiguating experiment "
                         "has not been run). Chosen as the default anyway on the strength of the "
                         "unconfounded FIXED-cost argument above, which does not depend on "
                         "growth being geometric specifically -- but if a future run of that "
                         "experiment shows long-equal cycles matching geometric ones, this "
                         "default should revert to 1 with a longer --restart-period instead. "
                         "CAVEAT 2: --stale-cycles counts CYCLES, not epochs, so mult=2's "
                         "geometrically growing cycles make that auto-stop rule geometrically "
                         "slower to fire at its default patience. --restart-max-period (ON by "
                         "default) now bounds this: once cycles stop growing, --stale-cycles is "
                         "a fixed epoch budget again (at the 1200 default, --stale-cycles 3 = "
                         "3,600 epochs). If you opt out of the cap with --restart-max-period 0, "
                         "the old advice applies -- lower --stale-cycles (2-3), pair it with "
                         "--stale-epochs as an epoch-counted backstop, or set an explicit "
                         "epoch/step budget rather than relying on --stale-cycles alone. CAVEAT "
                         "3: since mult=2 is now the default, --stale-epochs' flat 750 patience "
                         "(see DEFAULT_STALE_EPOCHS) is no longer inert by default -- a default "
                         "run's cycles WILL grow past 750 epochs (e.g. the 800-epoch cycle, the "
                         "5th restart) before the 1200 cap flattens them, so the documented "
                         "'stop can fire mid-cycle' regression there is now live for any "
                         "sufficiently long default run, not just an opt-in mult>1 one.")
    ap.add_argument("--restart-max-period", type=int, default=None,
                    help=f"Open-ended mode: stop --restart-mult's geometric growth once a cycle "
                         f"reaches this many epochs; every later cycle stays this length (i.e. "
                         f"mult reverts to 1 from that point on). Default: "
                         f"{DEFAULT_RESTART_MAX_PERIOD}. **0 opts out** and restores the "
                         f"historical uncapped behavior exactly. Ignored when --restart-mult is "
                         f"1 (which never grows) -- since --restart-mult now defaults to 2, this "
                         f"cap is load-bearing on a default run, not just under an explicit "
                         f"mult>1. Only a --restart-mult 1 override makes it inert again. Also "
                         f"auto-disables (with a notice) if --restart-period is itself >= "
                         f"{DEFAULT_RESTART_MAX_PERIOD}, rather than silently pinning cycles to "
                         f"the period you asked for. Applies at the next cycle BOUNDARY, never "
                         f"mid-cycle, so enabling it on a --resume cannot disturb an in-flight "
                         f"cycle. Rationale, from replaying every mult=2 run's metrics.csv "
                         "(2026-09-15, 7 runs / 29 cycles): doubling keeps earning its keep far "
                         "longer than expected -- the SECOND HALF of each cycle delivers a "
                         "near-constant ~1.2x ESR improvement whether that half is 50 epochs or "
                         "674 (one dual-rectifier run's second halves: 1.21/1.24/1.22/1.19/1.13x "
                         "across cycles of 100/200/400/800/1347), and the final new global best "
                         "lands at >=90%% of cycle length in 19 of 23 amp/pedal cycles. If cycles "
                         "were too long that second-half figure would decay toward 1.00x; it does "
                         "not, so do NOT cap tighter than the evidence supports. What DOES fail is "
                         "the far end: the one run that reached cycles of 2400 and 4800 epochs (a "
                         "4-knob EQ-ish pedal, already at its knob-count ESR ceiling) spent 2400 "
                         "epochs for 1.10x and then wasted the last 30%% of its 4800-epoch cycle "
                         "-- last new best at 70%% of the cycle. 1200 is the largest cycle length "
                         "in the dataset that still showed a live tail, hence the default. "
                         "SIDE BENEFIT, and arguably the bigger one: this bounds --stale-cycles, "
                         "whose patience is otherwise unbounded in epoch terms under mult>1 (see "
                         "--restart-mult's CAVEAT) -- capped at 1200, --stale-cycles 3 is a hard "
                         "3,600-epoch budget, which is what --stale-epochs currently exists to "
                         "approximate. Persists across --resume (via the checkpoint's "
                         "scheduler_T_i); turning it on mid-run applies at the next cycle "
                         "boundary, never mid-cycle.")
    ap.add_argument("--restart-decay", type=float, default=0.97,
                    help="Open-ended mode: multiply the SGDR restart ceiling (eta_max, for "
                         "every param group incl. the FiLM group) by this factor at every "
                         "restart. Every full-LR restart forces a loss spike that costs several "
                         "epochs of the new cycle just re-descending to where the previous cycle "
                         "already was (observed: ~7 epochs avg, up to ~30/49 on some late cycles "
                         "of a MOSFET-clipping-pedal run) before any net-new progress happens. Decaying the "
                         "ceiling shrinks that recovery cost at the price of shrinking later-cycle "
                         "exploration too. 1.0 = no decay (matches original SGDR paper, which "
                         "flagged per-restart eta_max decay as worth trying but didn't test it). "
                         "Default 0.97, not 1.0: chosen to degrade gracefully across the many "
                         "restarts a --restart-mult=1 run typically needs (still ~74%% of eta_max "
                         "after 10 restarts, ~54%% after 20, ~40%% after 30) rather than a more "
                         "aggressive factor tuned for a short, --restart-mult>1 run (e.g. 0.85 "
                         "reaches under 1%% by restart 30 -- fine over the ~5-8 restarts mult=2 "
                         "implies, but that compounds to functionally stopping training partway "
                         "through a nominally open-ended mult=1 run, not just narrowing later-"
                         "cycle exploration). Persists correctly across --resume (baked into the "
                         "optimizer's per-group 'initial_lr', not the scheduler object).")
    ap.add_argument("--stale-cycles", type=int, default=None,
                    help="Open-ended mode: stop automatically after this many consecutive "
                         "SGDR cycles in which NO tier minted a new best val ESR. Compared at "
                         "CYCLE granularity, i.e. at matched LR phase, so the cosine-tail "
                         "artifact that killed per-epoch patience (a best always lands near "
                         "each trough) cannot fire. NO LONGER THE DEFAULT RULE: it is 0 "
                         "(disabled) whenever --restart-max-period is active, and 3 only when "
                         "cycle growth is uncapped -- see --stale-epochs for the measurement "
                         "that flipped this. It was the default at 3 until 2026-09-16, chosen "
                         "by replaying ONE run where patience 2 stopped early; across 41 runs "
                         "that generalised badly, because this rule's patience in EPOCH terms "
                         "swings with --restart-period x --restart-mult and is hard to reason "
                         "about. Still the right rule for an UNCAPPED run, where cycles grow "
                         "without bound and an epoch counter has no guarantee of spanning an "
                         "LR trough. Sparse-capture datasets (whose val metric is noisiest) may "
                         "want 4+. The counter resets on --resume. (default: 0 when capped, "
                         "3 when uncapped)")
    ap.add_argument("--stale-epochs", type=int, default=None,
                    help="Open-ended mode: stop automatically after this many CONSECUTIVE "
                         "epochs (not cycles) with NO tier minting a new best val ESR, checked "
                         "every epoch independent of cycle boundaries. THIS IS NOW THE DEFAULT "
                         "PLATEAU RULE (since 2026-09-16), replacing --stale-cycles whenever "
                         "--restart-max-period is active; default is a flat 750 (since "
                         "2026-09-20, lowered from 1500 on request). 0 disables it. "
                         "WHY: simulating both rules against 41 distinct real runs' own cycle "
                         "structures and improvement timelines showed --stale-cycles 3 would "
                         "have fired early on 14 of them, worst case stopping a distortion-pedal "
                         "run at epoch 3198 when it went on minting new bests until 9321 -- a "
                         "2.615x better model thrown away. This rule fired early on none. "
                         "WHY 750: the longest drought ever FOLLOWED by further improvement in "
                         "that 41-run dataset was 1164 epochs (the 4-knob Joyo run at its "
                         "knob-count ESR ceiling); next worst 664, everything else <=303. 750 "
                         "sits strictly between the two, so it forfeits only that one outlier "
                         "(exact forfeited ESR gain not measured) while still clearing every "
                         "other run's real drought with margin. "
                         "CAVEAT vs the original 1500 default: that value was tied to "
                         "--restart-max-period (max(1500, 1.25 * cap)) specifically so patience "
                         "stayed > cap, guaranteeing any stopping window spanned a complete SGDR "
                         "cycle (trough included) and could not fire mid-cycle on a high-LR "
                         "stretch (the cosine-tail artifact this whole rule exists to dodge). "
                         "750 is now a flat constant, NOT coupled to the cap, so that guarantee "
                         "is gone for any run whose cycle has grown (via --restart-mult > 1) "
                         "past 750 epochs -- inert at the default --restart-mult 1, where cycle "
                         "length is just --restart-period and is typically far under 750. "
                         "Note both rules are OR'd -- whichever fires first stops the run -- so "
                         "enabling this WITHOUT disabling --stale-cycles would change nothing in "
                         "exactly the dangerous cases, since the cycle rule fires first. "
                         "Caveat inherent to any patience rule: it wastes exactly this many "
                         "epochs by construction. Counter resets on "
                         "--resume. (default: 750 when capped, else 0)")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="Batch size (default: %(default)s)")
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="Learning rate (default: %(default)s)")
    ap.add_argument("--film-lr-mult", type=float, default=5.0,
                    help="LR multiplier for FiLM knob-conditioning params — they get a "
                         "small gradient signal for subtle knob effects, so boost it "
                         "(default: %(default)s; 1.0 = off)")
    ap.add_argument("--knob-boost", type=str, default=None,
                    help="Per-knob gradient boost on FiLM conditioning weights: "
                         "NAME=mult,NAME2=mult2,... (e.g. 'Drive=3.0'). Unlike "
                         "--film-lr-mult (which boosts ALL knobs' conditioning equally), "
                         "this scales the backward-pass gradient into just the named "
                         "knob's column of every FiLM layer's weight matrix -- for a knob "
                         "whose true audible effect is small relative to others (e.g. "
                         "Drive next to Tone), so a capacity-limited tier doesn't learn "
                         "to ignore it in favor of the knob with the bigger loss payoff. "
                         "Device-agnostic: works for any knob name present in the "
                         "dataset's config.json, not specific to any one circuit.")
    ap.add_argument("--crop-len", type=int, default=44100,
                    help="Random crop length in samples (default: %(default)s)")
    ap.add_argument("--loud-crop-frac", type=float, default=0.0,
                    help="Fraction of training crops drawn from windows whose input peak is >= "
                         "ParamDataset.LOUD_PEAK (default: %(default)s, uniform crops)")
    ap.add_argument("--steps-per-epoch", type=int, default=DEFAULT_STEPS_PER_EPOCH,
                    help="Gradient steps per epoch; `repeats` is DERIVED to hit it "
                         "(default: %(default)s). This is the knob to turn: with SGDR it sets "
                         "the length of a restart cycle (steps/cycle = this x --restart-period), "
                         "and holding it constant is what keeps cycles comparable across grids "
                         "of different sizes.")
    ap.add_argument("--repeats", type=int, default=None,
                    help="Virtual dataset multiplier — increases steps/epoch without changing "
                         "the audio data. DERIVED from --steps-per-epoch unless given. It is a "
                         "pure multiplier with no meaning of its own, so there is rarely a "
                         "reason to set it; its old default of 1 produced an EMPTY val split "
                         "and self-stopping runs that had barely trained.")
    ap.add_argument("--holdout-frac", type=float, default=0.1,
                    help="Fraction of each combo's recording reserved for validation, never "
                         "trained on (default: %(default)s). Held out as 8 evenly spaced blocks "
                         "inside the source-sweep segment of a build_excitation.py excitation; "
                         "the appended chirps/bursts are never held out. 0 disables.")
    ap.add_argument("--val-split", type=float, default=0.05,
                    help="Fraction of samples for validation (default: %(default)s). Was 0.1; "
                         "val here does not measure interpolation anyway (the same knob settings "
                         "land in train and val -- internal engineering notes), so a big split buys "
                         "only noise-reduction on the checkpoint-selection signal, which "
                         "--val-passes already provides: 0.05 x 4 passes scores twice the crops "
                         "of the old 0.1 x 1. The boutique dual-channel amp's production runs used 0.02 without "
                         "issue; halving the split also returns ~5%% of the step budget to "
                         "actual training.")
    ap.add_argument("--restart-lr-floor", type=float, default=DEFAULT_RESTART_LR_FLOOR,
                    metavar="LR",
                    help="Open-ended SGDR: restart a cycle EARLY as soon as its LR would fall below "
                         "this (default: %(default)g; 0 restores full cosine cycles to ~0). The "
                         "cosine tail below 1e-6 is ~4-6%% of a cycle and bought nothing "
                         "measurable: on 6 completed cycles the best smoothed ESR sat at LR "
                         "3e-6..5e-5 and never below 1e-6. 1e-5 would save 14-19%% but cuts into "
                         "where long cycles put their best, so do not raise it casually. The "
                         "early restart is an ordinary restart (decay, --restart-max-period, "
                         "cycle checkpoints and --stale-* all see it); decay is scaled by the "
                         "cycle's ACTUAL length. Skipped while the cycle's peak LR is < 10x this "
                         "floor, so a heavily decayed ceiling cannot degenerate into "
                         "back-to-back restarts. Ignored with --epochs > 0.")
    ap.add_argument("--fixed-val-windows", action="store_true",
                    help="Validate on FIXED crop windows (seeded per combo and per --val-passes "
                         "pass) instead of fresh random crops every epoch. Random crops make the "
                         "same weights score differently each epoch (~26%% CV measured at frozen "
                         "weights), so 'new best if lower' picks the luckiest draw and the saved "
                         "best ESR is optimistic; fixed windows make epoch-to-epoch differences "
                         "real. Every knob combo is still in every validation pass. Default off "
                         "(prior behaviour). Reported ESRs are not directly comparable to runs "
                         "without it, and a RESUME that toggles it keeps the old best values "
                         "(warned) because they were measured on different windows.")
    ap.add_argument("--val-passes", type=int, default=4,
                    help="Repeat the full validation pass this many times per epoch and "
                         "average -- ParamDataset re-crops randomly on every call, so this is "
                         "real additional coverage, not a repeated identical reading. Reduces "
                         "noise in the reported val_esr (variance falls ~1/val_passes), which "
                         "matters most for best-checkpoint selection: that's a plain "
                         "'new best if lower' rule with no smoothing of its own, so a less "
                         "noisy input to it is the mitigation available without changing the "
                         "rule itself. Costs roughly (val_passes-1) extra forward-only passes "
                         "over the (much smaller than train) val set per epoch. "
                         "(default: %(default)s)")
    ap.add_argument("--loss", choices=["esr", "mse"], default="esr",
                    help="Training objective. 'esr' normalises each example by its own energy, so "
                         "quiet knob settings and fading notes count as much as loud ones. 'mse' is "
                         "the old absolute-error loss -- kept only for A/B; it lets the loudest 8%% "
                         "of combinations take 28%% of the gradient and gives a note's fade-out "
                         "0.00%% of it. (default: esr)")
    ap.add_argument("--pre-emph", type=float, default=0.85,
                    help="Pre-emphasis coefficient for the ESR loss (0 = off). Distortion lives in "
                         "the harmonics; un-emphasised, the loss is dominated by the fundamental.")
    ap.add_argument("--esr-floor", type=float, default=0.05,
                    help="Floor on the per-example ESR denominator, as a FRACTION OF THE BATCH MEAN "
                         "energy. An absolute epsilon does not work: it is negligible for loud crops "
                         "and useless for the near-silent fading tails we are specifically trying to "
                         "upweight. NAM's trainer warns about exactly this (a batch item of all "
                         "zeroes). 0 disables the floor -- don't.")
    ap.add_argument("--mrstft-weight", type=float, default=0.1,
                    help="MRSTFT loss weight (default: %(default)s)")
    ap.add_argument("--device", default="auto",
                    help="Device: auto, cpu, cuda, mps (default: %(default)s)")
    ap.add_argument("--amp", choices=["off", "fp16", "bf16"], default="off",
                    help="Mixed-precision TRAINING forward (default: off, i.e. fp32). The "
                         "model forward runs under autocast in half precision when fp16/bf16 "
                         "is selected; the LOSS is always computed in fp32 (the MRSTFT "
                         "magnitudes of near-silent fading tails are exactly what the ESR loss "
                         "exists to protect), and validate() always runs fp32 so val ESR stays "
                         "comparable across runs and matches the exported (fp32) model. fp16 "
                         "uses GradScaler loss scaling; bf16 needs none (fp32 exponent range) "
                         "but has fewer mantissa bits. "
                         "Made fp16 default 2026-07-28 for the throughput win over fp32 "
                         "(production-shape training measured COMPUTE-bound on MPS, the "
                         "dual-drive boutique pedal: ~1.7 s/step of conv work, the mid-hump "
                         "overdrive pedal w4+w8 measured ~2.9x s/step faster "
                         "than fp32) -- the choice of fp16 specifically (vs bf16) was never "
                         "re-examined at the time, just the more commonly-reached-for half "
                         "type. Switched default fp16 -> bf16 2026-08-09 after a mid-gain "
                         "distortion pedal training run (see internal engineering notes): fp16 was "
                         "intermittently overflowing under autocast (hot-gain-knob + "
                         "loud-transient crops pushing activations past its ~65504 ceiling), "
                         "producing nan losses -- GradScaler verified to correctly skip the "
                         "optimizer step on those (weights not corrupted), but still wasted "
                         "steps. bf16 has no such ceiling and needs no loss scaling, so that "
                         "failure class was structurally gone, not just less likely. "
                         "Switched default bf16 -> off (fp32) 2026-08-09, same day, after the "
                         "bf16 fix turned out to only address the nan/instability issue, NOT "
                         "the separate ESR plateau bf16 was stuck at -- resuming that same "
                         "mid-gain distortion pedal run at fp32 broke through it (4 new best-ESR epochs within "
                         "45 minutes of resuming, after bf16 had been flat since epoch 2998), "
                         "and a tweed-style-amp run on a different machine, also switched to fp32, "
                         "saw 11 ESR improvements in the following 48 epochs. Both are "
                         "consistent with bf16's reduced mantissa (7 bits) introducing enough "
                         "per-step arithmetic error (previously measured 8e-4-6.5e-3, rivaling "
                         "model ESR at typical operating points) to mask further optimization "
                         "progress once a run gets close to convergence, even though it never "
                         "produced nans the way fp16 did. fp32 pays the ~2.9x/step throughput "
                         "cost domain-wide now, in exchange for that ESR ceiling not existing. "
                         "The per-device quality A/B (judge on level_band_esr.py bands and "
                         "per_combo_esr.py spread per internal engineering notes, never the "
                         "headline val ESR) is still worth running per-device if fp16/bf16 are "
                         "used for a quick throughput-bound run. Pass --amp bf16 or --amp fp16 "
                         "explicitly to opt back into mixed precision.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed (default: %(default)s)")
    ap.add_argument("--widths", type=str, default=None,
                    help="Comma-separated slimmable channel widths, e.g. '3,4,8' "
                         "(default: 4,8). Narrowest = lite tier, widest = full tier; "
                         "middle tiers logged/checkpointed as w<N>.")
    ap.add_argument("--spectral-norm", action="store_true",
                    help="Constrain every A2Layer's conv/mixin/l1x1 to spectral norm <=1 "
                         "(Lipschitz-bounded), closing the unbounded gain-compounding "
                         "mechanism behind the FiLM/LeakyReLU runaway instability -- see "
                         "internal engineering notes ('A2'). Default off: existing "
                         "training runs are unaffected until opted in and validated "
                         "(measure aggregate + per-combo ESR before/after on a per-model "
                         "basis; this is a real capacity constraint, not free).")
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="Add a low-rank ('LoRA-style') knob-conditioned weight update to "
                         "every layer's l1x1, alongside (not instead of) FiLM -- see internal "
                         "engineering notes ('LoRA-style knob conditioning'). Rank is the "
                         "bottleneck dimension of the additive update. DISABLED 2026-08-27 "
                         "-- has not paid off on shipped ESR; set PARAMETRIC_NAM_ALLOW_LORA=1 "
                         "to override for an ablation. "
                         "Unlike FiLM's diagonal affine rescale of one fixed l1x1 weight, "
                         "this lets the knob genuinely change what l1x1 computes -- aimed at "
                         "the >3-knob ESR ceiling FiLM alone can't lift regardless of "
                         "training time.")
    ap.add_argument("--gamma-bound", type=float, default=0.0,
                    help="Soft ceiling G on every FiLM layer's gamma: gamma = 1 + G*tanh((raw-1)/G), "
                         "so |gamma - 1| < G whatever the knobs or encoder say. 0 = unbounded "
                         "(default; every earlier model). Motivated by a lite-tier runaway on a "
                         "loud transient at the encoder run's hottest corner, where gamma reached "
                         "26 and nothing in the model or loss bounded it. Exports as schema 4. "
                         "NEGATIVE value -G (experimental): positive-only gamma in (0, 1+G), "
                         "gamma = (1+G)*sigmoid((1+G)/G*(raw-1) - ln G); no C++ reader support.")
    ap.add_argument("--act-bound", type=float, default=0.0,
                    help="Soft saturation S of every layer's pre-activation after FiLM: "
                         "h = S*tanh(h/S). Identity for small h, so it caps runaway at its source "
                         "without a hard clamp. Stored as parametric.activation_bound. 0 = off.")
    ap.add_argument("--beta-bound", type=float, default=0.0,
                    help="Soft ceiling B on every FiLM layer's beta: beta = B*tanh(raw/B). 0 = "
                         "unbounded. Same motivation as --gamma-bound; the same run reached "
                         "|beta| 32.")
    ap.add_argument("--output-limit", type=float, default=0.0, metavar="MARGIN",
                    help="Append a soft output limiter that is the identity up to the training "
                         "data's own peak and saturates at peak*(1+MARGIN) (e.g. 0.1). The peak is "
                         "the dataset's output_peak_target (every --combine normalizes the global "
                         "peak to it), i.e. the circuit's rail or a recording's loudest sample -- "
                         "never a spec sheet, so it works for hardware captures. Trained THROUGH, "
                         "so the network learns around it. Bounds the output only; hidden-"
                         "activation runaway still needs loud training data. Exports as schema 5. "
                         "0 = off (default).")
    ap.add_argument("--overshoot-weight", type=float, default=0.0,
                    help="Weight on overshoot_penalty: squared hinge of the PRE-limiter output above "
                         "the output limiter's ceiling. The limiter clips the forward value, so without "
                         "this the loss cannot see raw overshoot. Needs --output-limit; 0 = off.")
    ap.add_argument("--cond-hidden", type=int, default=0,
                    help="PROTOTYPE. Put a small MLP (this many hidden units, 2 layers, "
                         "SiLU then tanh) between the knob vector and every FiLM layer, so "
                         "gamma/beta can be nonlinear in knob position: cond = [knobs, "
                         "tanh(mlp(knobs))]. Today's FiLM is a single Linear on the raw knobs, "
                         "so every gamma/beta is AFFINE in knob position; measured per-combo ESR "
                         "rises 1.5-2x toward the top of each knob (JCM900 2100, 2026-11-03), "
                         "the shape that limit predicts. Runs once per parameter change, not "
                         "per sample. Exports as parametric schema_version 3, which NO plugin "
                         "reads yet -- the .param.nam is for Python-side evaluation "
                         "(per_combo_esr.py, bake_nam.py) only. 0 = off (default).")
    ap.add_argument("--per-tier-clip", action="store_true",
                    help="Slimmable only: clip_grad_norm_ EACH tier's own parameters "
                         "separately (each to --clip-norm) instead of one joint call over "
                         "every tier's parameters combined. Default (off) matches NAM's own "
                         "PackedLightningModule, which has no per-submodel clip override "
                         "either. Motivation: measured on a live [5,6] mid-hump-overdrive-pedal run, the wider "
                         "tier's gradients had ~5x the norm of the narrower tier's (96%% of "
                         "the combined squared norm from 58%% of the combined parameters) and "
                         "the joint clip triggered on every sampled step -- the narrower "
                         "tier's effective step size was being set almost entirely by the "
                         "wider tier's gradient scale, not its own. Untested whether "
                         "per-tier clipping changes final ESR; this flag exists to test it.")
    ap.add_argument("--clip-norm", type=float, default=1.0,
                    help="Gradient clip norm, joint or per-tier depending on --per-tier-clip "
                         "(default: %(default)s)")
    ap.add_argument("--skip-nonfinite-grad", action="store_true",
                    help="Drop (do not apply) any optimizer step whose pre-clip gradient norm is "
                         "NaN/inf, and count them. Off by default: costs one host sync per step. "
                         "A clip cannot repair an infinite norm -- it scales every gradient to "
                         "zero, so the step is a no-op for every tier (see --rollback-factor).")
    ap.add_argument("--rollback-factor", type=float, default=0.0,
                    help="Divergence guard (0 = off). When a tier's validation ESR is non-finite "
                         "or exceeds this multiple of its own best so far, restore the last "
                         "healthy snapshot (model + optimizer) and cut the learning rate by "
                         "--rollback-lr-scale. Added after the lite tier of a --output-limit "
                         "run collapsed (ESR 0.035 -> 200+) and the joint clip froze the full "
                         "tier for the remaining epochs. Try 5.")
    ap.add_argument("--rollback-lr-scale", type=float, default=0.5,
                    help="Learning-rate multiplier applied at each rollback (default: %(default)s)")
    ap.add_argument("--rollback-every", type=int, default=25,
                    help="Refresh the healthy snapshot every N epochs while every tier is within "
                         "1.5x its best (default: %(default)s)")
    ap.add_argument("--rollback-patience", type=int, default=1,
                    help="Consecutive epochs a tier must stay beyond --rollback-factor x its best "
                         "before a rollback (default: %(default)s; a NaN/inf ESR always rolls "
                         "back at once). 2 ignores a one-epoch validation spike.")
    ap.add_argument("--rollback-lr-recover", type=int, default=0,
                    help="Undo one rollback learning-rate cut after this many consecutive epochs "
                         "with no divergence signal (default 0 = a cut is permanent).")
    ap.add_argument("--max-rollbacks", type=int, default=5,
                    help="Stop rolling back after this many (default: %(default)s)")
    ap.add_argument("--skip-param-sensitivity", action="store_true",
                    help="Skip the parameter sensitivity check after training (runs by default)")
    ap.add_argument("--skip-per-combo-esr", action="store_true",
                    help="Skip the per-combination ESR check after training (runs by default). "
                         "Runs full-length inference over every combination per tier -- can be "
                         "slow for large grids (e.g. a 1,944-combination config).")
    ap.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="Directory to save epoch checkpoints and metrics CSV")
    ap.add_argument("--cycle-checkpoints", action="store_true", default=True,
                    help="Save a full resumable checkpoint (cycle_<epoch>.pt) at the end of "
                         "every SGDR cycle, in addition to latest.pt/best*.pt (which get "
                         "overwritten in place and so cannot answer 'what did this tier look "
                         "like N cycles ago'). Default on -- one file per restart-period "
                         "epochs (e.g. every 50 epochs at the default --restart-period), same "
                         "size as latest.pt, so cost is bounded and modest even for a long "
                         "open-ended run. Use --no-cycle-checkpoints to disable.")
    ap.add_argument("--save-every", type=int, default=0,
                    help="Also keep a copy of latest.pt as epoch_<N>.pt every N epochs (0 = off). "
                         "Unlike --cycle-checkpoints this does not depend on SGDR cycle detection.")
    ap.add_argument("--no-cycle-checkpoints", action="store_false", dest="cycle_checkpoints",
                    help="Don't save a periodic checkpoint at each SGDR cycle boundary")
    ap.add_argument("--resume", type=Path, default=None,
                    help="Checkpoint .pt to resume from")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="WEIGHTS-ONLY warm start from a checkpoint .pt (best.pt or "
                         "latest.pt): loads the model weights and NOTHING else -- fresh "
                         "optimizer, fresh LR schedule from epoch 1, best-ESR history reset "
                         "so new bests checkpoint immediately. This is the retrain-after-"
                         "dataset-change mode --resume cannot serve: --resume restores the "
                         "old best ESRs, which a re-rendered (different) target would never "
                         "beat, silently suppressing all checkpointing. Use when the circuit "
                         "and knobs are unchanged but the render improved (e.g. the "
                         "oversample=8 fleet re-render): the old solution is a close starting "
                         "point, plausibly cutting steps-to-plateau severalfold. Widths and "
                         "knob count must match the checkpoint. Mutually exclusive with "
                         "--resume. CAVEAT (internal engineering notes): checkpoints trained under "
                         "the old MSE loss carry the loud-combo bias the ESR loss removed -- "
                         "gate acceptance on level_band_esr.py bands, not headline ESR.")
    ap.add_argument("--freeze-tiers", type=str, default=None,
                    help="Slimmable only: comma list of tier labels (model.tier_labels(), "
                         "e.g. 'full' or 'lite,w4') to leave untouched -- requires_grad_(False) "
                         "on every param (excluded from the optimizer), AND excluded from "
                         "--init-from's --spectral-norm wrap (that reparametrization clips a "
                         "layer's weight the moment it is wrapped, regardless of requires_grad "
                         "-- a frozen tier that still got wrapped was silently clipped anyway, "
                         "before a single training step; see SlimmableParametricA2."
                         "enable_spectral_norm()'s skip_tiers docstring). Together these make a "
                         "frozen tier's weights exactly what was loaded, unconditionally. "
                         "Motivated by a real case: one tier (not the other) developed "
                         "an out-of-distribution FiLM/LeakyReLU runaway (see "
                         "scan_film_runaway.py) traced partly to JOINT grad clipping letting a "
                         "wider tier's larger gradient norm set a narrower tier's effective "
                         "step size (see train_epoch's per-tier-clip docstring) -- freezing the "
                         "clean tier lets a --init-from fine-tune target only the broken one, "
                         "with zero risk of regressing the tier that already ships fine. "
                         "Refuses to freeze every tier (nothing left to train).")
    ap.add_argument("--log-csv", type=Path, default=None,
                    help="Path for metrics CSV (default: --checkpoint-dir/metrics.csv)")
    ap.add_argument("--mmap", action="store_true", default=True,
                    help="Memory-map outputs.npy instead of loading into RAM (~3.5 GB freed; "
                         "default on -- every recipe in this repo targets SSD storage and "
                         "memory pressure is a real constraint here. Use --no-mmap to force a "
                         "full RAM load instead (marginally faster on abundant-RAM machines).")
    ap.add_argument("--no-mmap", action="store_false", dest="mmap",
                    help="Load outputs.npy fully into RAM instead of memory-mapping it")
    ap.add_argument("--modeled-by", default=None,
                    help="Credit for who trained/captured this model, written into the exported "
                         ".nam's metadata (e.g. --modeled-by 'Gene Ko'). A training run is who's "
                         "doing this specific capture, not a property of the reusable dataset, so "
                         "this is a param_train.py flag rather than something baked into the "
                         "dataset's config.json by gen_dataset_from_schx.py -- overrides anything already "
                         "there if both are set.")
    args = ap.parse_args()

    # --- LoRA training is disabled (2026-08-27) -------------------------------------------
    # Not a code problem: the mechanism works, the C++ fast path supports it since
    # NeuralAmpModelerCore cc0a4a8, and the numerics are tested. It has not paid off on
    # SHIPPED ESR -- on the one device where both were tried (the British-stack amp's preamp+power sag), the
    # FiLM-only 5ch+9ch bundle beats the FiLM+LoRA 4ch+8ch one (0.06016/0.02191 vs
    # 0.06186/0.02403) and is the one marked CURRENT. Widening a tier is the same remedy for
    # the same capacity ceiling and costs no schema bump, no rank to choose, and no minimum
    # core version. See the README's "LoRA-style knob conditioning" status note.
    #
    # ONLY new training is gated. Loading, exporting, folding and inferring existing LoRA
    # models is deliberately untouched -- the two archived LoRA bundles must keep working.
    # Set PARAMETRIC_NAM_ALLOW_LORA=1 to run the width-matched ablation that would settle it.
    if args.lora_rank and os.environ.get("PARAMETRIC_NAM_ALLOW_LORA") != "1":
        sys.exit(
            "--lora-rank is disabled: LoRA has not paid off on shipped ESR (see the README's\n"
            "'LoRA-style knob conditioning' status note). Prefer widening a tier -- it lifts the\n"
            "same capacity ceiling with no schema bump, no rank to pick and no minimum core\n"
            "version.\n\n"
            "Existing LoRA models still load, export and infer normally; only NEW LoRA training\n"
            "is gated. To run the width-matched ablation that would settle this, re-run with\n"
            "PARAMETRIC_NAM_ALLOW_LORA=1.")

    # Resolve --restart-max-period (default ON at DEFAULT_RESTART_MAX_PERIOD; 0 opts out).
    # An explicit cap below the starting period would mean "cap" is really "shrink the very
    # first cycle", which --restart-period already expresses directly and which no caller
    # can have meant -- rejected rather than silently clamping T_i below T_cur later (that
    # would push get_lr()'s cosine argument past pi and drive LR negative; see the guard in
    # cap_sgdr_cycle). args.restart_max_period is an int from here on, so everything
    # downstream can treat it as a plain value.
    args.restart_max_period, _cap_notice, _cap_error = resolve_restart_max_period(
        args.restart_max_period, args.restart_period, args.restart_mult)
    if _cap_error:
        ap.error(_cap_error)
    if _cap_notice:
        print(f"  {_cap_notice}", file=sys.stderr)

    # Plateau-stop defaults, resolved AFTER the cap because they are gated on it: the
    # epoch-counted rule is only safe from the cosine-tail artifact when cycle length is
    # bounded. See resolve_stale_rules() for the 41-run measurement behind the flip.
    args.stale_cycles, args.stale_epochs, _stale_notice = resolve_stale_rules(
        args.stale_cycles, args.stale_epochs, args.restart_max_period)
    if _stale_notice:
        print(f"  {_stale_notice}", file=sys.stderr)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    print(f"Device: {device}", file=sys.stderr)

    # --spectral-norm's power-iteration (nn.utils.parametrizations.spectral_norm's
    # _power_method -> F.normalize -> torch.div) hits a real MPS kernel gap under fp16
    # autocast: RuntimeError: Failed to create function state object for:
    # div_true_strided_float_half. Confirmed 2026-08-04 (the British-stack amp's gain-only pipeline run,
    # crashed at the very first training step). This is NOT a general MPS+fp16 problem --
    # --amp fp16 was made the default 2026-07-28 specifically FOR measured MPS throughput
    # gains on ordinary (non-spectral_norm) training, so blanket-forcing --amp off on every
    # MPS run would throw that away for the common case. Auto-correct only the specific
    # combination that actually crashes; --device/--amp explicitly passed by the user still
    # take priority everywhere else.
    if device == "mps" and args.spectral_norm and args.amp == "fp16":
        print("  --spectral-norm + --amp fp16 hits a known MPS kernel gap in spectral_norm's "
              "power iteration (div_true_strided_float_half) -- auto-switching to --amp off "
              "for this run. Pass --amp off explicitly to silence this message.", file=sys.stderr)
        args.amp = "off"

    if device == "cuda" and hasattr(torch.version, 'hip') and torch.version.hip is not None:
        # ROCm/MIOpen on RDNA 4 (RX 9070) has no pre-tuned kernel cache. With
        # cudnn.benchmark=True MIOpen runs an exhaustive solver search for every
        # new conv shape, which can take minutes per shape and stall the first
        # epoch indefinitely. Default solver selection (benchmark=False) picks a
        # fast path upfront without search.
        torch.backends.cudnn.benchmark = False
        print("ROCm: cudnn.benchmark=False (default solver, no exhaustive search)", file=sys.stderr)

    # ------------------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------------------
    # grouped_random_split (below) uses ceil() per combo, so ANY --repeats >= 2 already
    # guarantees both a train and a val example for every combo -- this floor is not what
    # makes that safe. What it's for: at low --repeats each combo's actual val share
    # (ceil(repeats*val_split)/repeats) can overshoot the requested --val-split by a lot
    # -- --repeats 1 (the default, and the case that actually motivated this: e.g. the
    # Joyo American Sound run trained with the OLD flat random_split had 33/675 combos
    # trained on nothing at all) degrades to val EMPTY (every combo size-1, no room to
    # spare -- see main()'s pop() fallback below), and --repeats 2 forces a 50% split, not
    # --val-split's 5%. Raising --repeats to ~1/val_split is the point the overshoot stays
    # small (exact at repeats == 1/val_split); it also happens to be what turns --repeats 1's
    # "val empty" case into a properly populated split, since the bump runs before
    # ParamDataset is constructed below.
    # `repeats` NO LONGER SETS EPOCH LENGTH -- the train sampler does (see below). Its only
    # remaining job is keeping the val split per-combination representative, so it is pinned at
    # the floor rather than derived from anything. At low repeats each combo's actual val share
    # (ceil(repeats*val_split)/repeats) overshoots the requested --val-split badly: repeats 1
    # leaves no room to hold anything out per combo and degrades to val EMPTY (the Joyo American
    # Sound run under the old flat split had 33/675 combos trained on nothing at all), and
    # repeats 2 forces a 50% split, not 5%. repeats ~ 1/val_split is where the overshoot stays
    # small, exact at repeats == 1/val_split.
    #
    # It used to be derived from a step target in run_pipeline.py AND overridden by this floor,
    # so the two disagreed (Mesa Orange was handed 6 and trained at 20). Now nothing derives it.
    print(f"\nLoading dataset from {args.dataset} ...", file=sys.stderr)
    dataset = ParamDataset(str(args.dataset), crop_len=args.crop_len, repeats=1,
                           mmap=args.mmap, holdout_frac=args.holdout_frac,
                           loud_frac=args.loud_crop_frac)
    n_combos = len(dataset.samples)
    # Output limiter: knee = the dataset's own peak, resolved HERE so it is saved in args_dict and
    # every later reader (checkpoint_infer, export_checkpoint, holdout_esr) rebuilds the same model.
    args.output_limit_knee = args.output_limit_ceiling = 0.0
    if args.output_limit > 0:
        try:
            peak = float(json.loads((Path(args.dataset) / "config.json").read_text())["output_peak_target"])
        except (OSError, ValueError, KeyError):
            peak = float(np.abs(np.asarray(dataset.outputs[:, ::64])).max())   # strided scan, ~exact peak
        args.output_limit_knee = peak
        args.output_limit_ceiling = peak * (1.0 + args.output_limit)
        print(f"Output limiter: identity to {peak:.4f}, ceiling {args.output_limit_ceiling:.4f} "
              f"(margin {args.output_limit:g})", file=sys.stderr)
    floor = math.ceil(1 / args.val_split) if args.val_split > 0 else 1
    if args.repeats is None:
        args.repeats = floor
        src = f"pinned at 1/val_split={args.val_split:g}"
    else:
        src = "explicit --repeats"
        if args.val_split > 0 and args.repeats < floor:
            print(f"  NOTE: --repeats {args.repeats} is below the {floor} that keeps each combo's "
                  f"val share near --val-split {args.val_split:g}; raising to {floor}. It no "
                  f"longer affects epoch length -- use --steps-per-epoch for that.",
                  file=sys.stderr)
            args.repeats = floor
    dataset.repeats = args.repeats
    print(f"  {n_combos} combos x repeats {args.repeats} ({src}) = {len(dataset)} crops drawn from; "
          f"epoch length is set by --steps-per-epoch {args.steps_per_epoch}, independent of both",
          file=sys.stderr)

    if args.modeled_by:
        # Mutates dataset.config in place, so every export_nam()/export_nam_state() call below
        # (including mid-training "best" checkpoint exports) picks this up automatically --
        # they all read this same dict, not a copy taken at dataset-load time.
        dataset.config["modeled_by"] = args.modeled_by
    n_total = len(dataset)
    n_combos = len(dataset.samples)
    train_indices, val_indices = grouped_random_split(
        n_total, n_combos, args.val_split, args.seed)
    if not val_indices and train_indices:
        # Matches the historical `max(1, ...)` floor this replaces: never let val collapse
        # to fully empty (possible here with --val-split 0, or a degenerate all-groups-
        # size-1 split) -- validate() divides by the val batch count and dies with a bare
        # ZeroDivisionError otherwise (see the drop_last comment below).
        val_indices = [train_indices.pop()]
    n_train, n_val = len(train_indices), len(val_indices)
    train_ds = torch.utils.data.Subset(dataset, train_indices)
    if args.fixed_val_windows or dataset.holdout_frac > 0:
        val_ds = FixedWindowVal(dataset, val_indices, seed=args.seed, passes=args.val_passes)
        print(f"  val windows: {len(val_ds)} val sample(s) x {val_ds.passes} fixed window(s) "
              f"(seed {args.seed}) scored identically every epoch; "
              f"{len({i % n_combos for i in val_indices})}/{n_combos} knob combos covered",
              file=sys.stderr)
    else:
        val_ds = torch.utils.data.Subset(dataset, val_indices)
    # drop_last=True on BOTH loaders: 2026-07-21, the dual-drive boutique pedal (train 3554, val 394 --
    # neither divides evenly by batch_size=64) hung on MPS within 1-2 epochs, fresh or
    # resumed, while the mid-boost overdrive pedal (train 3456, val 384 -- BOTH exact multiples of 64) never did,
    # in any test tonight. The real difference: a dataset whose sizes don't divide evenly
    # forces a smaller last batch every epoch (the dual-drive boutique pedal: 34 then 64 then 10), so MPS has to
    # keep re-specializing MRSTFT's stft() kernels for multiple shapes instead of one --
    # a documented class of MPSGraph deadlock (github.com/jamiepine/voicebox#905). Losing
    # up to batch_size-1 samples/epoch (here: 34 train, 10 val, ~1%/2.5%) is a small,
    # standard price -- val_passes already averages multiple passes for exactly this kind
    # of noise, and a shape-stable run beats an exhaustive one that hangs.
    # ... but drop_last must never EMPTY a loader. With fewer samples than one batch, the
    # only batch is a partial one, drop_last discards it, and the loader yields nothing:
    # validate() then divides by n=0 and the run dies with a bare ZeroDivisionError several
    # minutes in, pointing at arithmetic rather than at the split. Hit on the budget clone pedal -- 675
    # combinations split 642/33 against batch_size 64, so the whole validation set vanished.
    # The MPS shape-stability argument above only applies when a full batch survives.
    train_drop = n_train >= args.batch_size
    val_drop = n_val >= args.batch_size
    if not val_drop:
        print(f"  NOTE: val split ({n_val}) < batch size ({args.batch_size}) -- keeping the "
              f"partial batch, else validation would be empty.", file=sys.stderr)
    # EPOCH LENGTH IS DECOUPLED FROM DATASET LENGTH.
    #
    # shuffle=True makes one epoch exactly one pass over the dataset, so epoch length was
    # welded to len(dataset) = n_combos * repeats. That defeated the thing --steps-per-epoch
    # exists to do. Deriving `repeats` hits the target only while it stays above the
    # val-split floor; once the floor binds, the equation inverts and steps/epoch becomes
    # proportional to GRID SIZE: Mesa Ch1's 11,907 combos ran 3,535 steps/epoch against a
    # request of 50, so one SGDR cycle was 70x longer than --restart-period implied. Mesa
    # Orange 3.4x, EVH 5150 2.3x. Silently, and differently for every device.
    #
    # A sampler with an explicit num_samples draws a FIXED number of items per epoch
    # whatever the dataset's size, so the request is honoured exactly on every grid and
    # `repeats` stops being a schedule knob at all -- it exists only to keep the val split
    # per-combination representative, and is pinned at the floor.
    #
    # replacement=True is not a compromise here: ParamDataset.__getitem__ picks a RANDOM CROP
    # POSITION on every call, so drawing the same index twice yields different audio. There is
    # no "seeing the same example twice" in the sense replacement usually implies.
    steps_per_epoch = max(1, int(args.steps_per_epoch))
    train_sampler = torch.utils.data.RandomSampler(
        train_ds, replacement=True, num_samples=steps_per_epoch * args.batch_size)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=0, drop_last=train_drop)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=val_drop)
    print(f"  {n_total} total samples ({n_train} train, {n_val} val)",
          file=sys.stderr)
    print(f"  Params: {dataset.param_names}", file=sys.stderr)

    ckpt_dir = args.checkpoint_dir
    log_csv = args.log_csv
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if log_csv is None:
            log_csv = ckpt_dir / "metrics.csv"

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    num_params = dataset.num_params
    # --init-from + --spectral-norm (the "clip-then-fine-tune" retrofit path, docs/
    # internal engineering notes "A2"): the checkpoint being warm-started from was trained
    # WITHOUT spectral_norm, so its conv/mixin/l1x1 state_dict keys are plain (`.weight`), not
    # the parametrized form (`.parametrizations.weight.original`/`._u`/`._v`). Building the model
    # already-wrapped here would make the --init-from load below hard-fail on a key mismatch --
    # see the same bug class already fixed in export_checkpoint.py/checkpoint_infer.py. Deferred to
    # right after the load succeeds instead (enable_spectral_norm() there), which immediately
    # clips any layer whose spectral norm exceeds 1 using the just-loaded trained weights as the
    # starting point -- not a fresh random init, so fine-tuning under the now-active constraint
    # only needs to ADAPT, not relearn the whole function.
    model = SlimmableParametricA2(num_params, widths=parse_widths(args.widths),
                                  spectral_norm=(args.spectral_norm and args.init_from is None),
                                  lora_rank=args.lora_rank, cond_hidden=args.cond_hidden,
                                  gamma_bound=args.gamma_bound, beta_bound=args.beta_bound,
                                  out_knee=args.output_limit_knee, out_ceiling=args.output_limit_ceiling,
                                  act_bound=args.act_bound)
    desc = ", ".join(f"w{w}({m.weight_count()}w)"
                     for w, m in zip(model.widths, model.submodels))
    print(f"\nModel: SlimmableParametricA2  [{desc}], {num_params} params"
          + (f", cond encoder {num_params}->{args.cond_hidden}x{K_COND_DEPTH} (cond width "
             f"{num_params + args.cond_hidden})" if args.cond_hidden else ""), file=sys.stderr)
    model.to(device)

    # --freeze-tiers labels, parsed HERE (before --init-from's enable_spectral_norm() call
    # below) so a frozen tier can be excluded from spectral_norm wrapping entirely, not just
    # from later gradient updates -- see SlimmableParametricA2.enable_spectral_norm()'s
    # skip_tiers docstring for why requires_grad_(False) alone doesn't protect a tier from
    # the wrap-time clip. Validated now (not lazily where it used to live) so a typo'd tier
    # name fails before an expensive dataset load, same "fail before doing the paid-for
    # work" convention as this file's other early-exit sys.exit()s.
    freeze_tiers = []
    if args.freeze_tiers:
        if not isinstance(model, SlimmableParametricA2):
            sys.exit("--freeze-tiers requires a slimmable model (--widths with >1 entry)")
        tier_labels = model.tier_labels()
        freeze_tiers = [t.strip() for t in args.freeze_tiers.split(",") if t.strip()]
        unknown = [t for t in freeze_tiers if t not in tier_labels]
        if unknown:
            sys.exit(f"--freeze-tiers: unknown tier(s) {unknown} -- this model's tiers are "
                     f"{tier_labels}")
        if set(freeze_tiers) == set(tier_labels):
            sys.exit(f"--freeze-tiers names every tier ({tier_labels}) -- nothing left to train")

    # --init-from MUST run (including its enable_spectral_norm() call) BEFORE film_params/
    # other_params/optimizer are built below -- not just before the load, which was the
    # original bug's near-miss fix. Reason: nn.Module.named_parameters()'s ENUMERATION ORDER
    # differs between a plain and a spectral_norm-wrapped conv -- plain yields weight-then-bias
    # (nn.Conv1d.__init__'s own registration order, both direct params); wrapped yields
    # bias-then-weight_orig (bias stays a direct param, weight moves into a `parametrizations`
    # submodule, and named_parameters() yields a module's own direct params before recursing
    # into submodules). The optimizer's state dict is POSITION-indexed, not name-indexed, so if
    # the optimizer's param list were captured in PLAIN order (built before wrapping, the
    # original code's order) and a LATER --resume of this same run builds ITS optimizer in
    # WRAPPED order (spectral_norm=True from construction, since --init-from is None on
    # resume), positions silently swap. Confirmed empirically (2026-08-03): the first
    # --resume after a clip-then-fine-tune run crashed inside Adam's exp_avg.lerp_() with a
    # shape mismatch, traced to exactly this. Doing the load+wrap here, before optimizer
    # construction, means the optimizer's param order is captured in its FINAL (wrapped, if
    # requested) form from the very first step -- consistent with what any future --resume of
    # this exact run will also produce.
    if args.init_from is not None:
        if args.resume is not None:
            sys.exit("--init-from and --resume are mutually exclusive: one starts a NEW run "
                     "from old weights, the other continues an old run. Pick one.")
        print(f"Warm start (weights only) from {args.init_from} ...", file=sys.stderr)
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(init_ckpt["model"])
        except RuntimeError as e:
            sys.exit(f"--init-from checkpoint does not fit this model (widths/knob-count "
                     f"mismatch?): {e}")
        src_best = init_ckpt.get("best_esr_by_tier") or {"full": init_ckpt.get("best_esr")}
        print(f"  Loaded weights (source run's best ESR: "
              f"{ {k: round(v, 6) for k, v in src_best.items() if v is not None} }). "
              f"Optimizer, schedule, and best-ESR tracking start FRESH.", file=sys.stderr)
        if args.spectral_norm:
            model.enable_spectral_norm(skip_tiers=freeze_tiers)
            skip_note = f" (skipping frozen tier(s) {freeze_tiers})" if freeze_tiers else ""
            print(f"  Applied --spectral-norm AFTER loading (clip-then-fine-tune retrofit, "
                  f"internal engineering notes 'A2'){skip_note} -- any conv/mixin/l1x1 layer "
                  f"whose spectral norm exceeded 1 in the loaded weights is now clipped to 1; "
                  f"training from here fine-tunes the whole model to adapt to the constraint, "
                  f"not just the clipped layers.", file=sys.stderr)
            model.to(device)

    # --freeze-tiers: exclude named tiers from the optimizer entirely. Placed here --
    # after --init-from/--spectral-norm, before film_params/other_params are built -- so a
    # frozen tier's requires_grad=False is what those filters actually see. The tier itself
    # was already excluded from spectral_norm's wrap above (skip_tiers=freeze_tiers), so its
    # weights are exactly whatever was just loaded -- requires_grad_(False) alone does NOT
    # achieve that (it protects against gradients, not against wrap-time reparametrization).
    if freeze_tiers:
        by_label = dict(zip(model.tier_labels(), model.submodels))
        for t in freeze_tiers:
            for p in by_label[t].parameters():
                p.requires_grad_(False)
        print(f"  Frozen tier(s): {freeze_tiers} (excluded from optimizer; trainable: "
              f"{[l for l in tier_labels if l not in freeze_tiers]})", file=sys.stderr)

    # FiLM (knob-conditioning) params get a higher LR — their gradient signal is
    # small (knob effects are subtle vs the overall signal), so at the shared LR
    # they under-learn and the knob goes near-dead.
    # The cond encoder is conditioning path too (it only ever feeds FiLM/LoRA), so it
    # rides in the same boosted group.
    is_cond = lambda n: ".film." in n or ".cond_enc." in n
    film_params = [p for n, p in model.named_parameters() if is_cond(n) and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not is_cond(n) and p.requires_grad]
    groups = [{"params": other_params, "lr": args.lr}]
    if film_params:   # empty for a non-parametric (0-knob) static capture
        groups.append({"params": film_params, "lr": args.lr * args.film_lr_mult})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
    print(f"FiLM fix: {len(film_params)} FiLM tensors at {args.film_lr_mult}× LR "
          f"({args.lr * args.film_lr_mult:.1e}), non-zero init (std 0.1)", file=sys.stderr)

    if args.knob_boost:
        boosts = parse_knob_boost(args.knob_boost)
        n_hooked = register_knob_boost_hooks(model, dataset.param_names, boosts)
        desc = ", ".join(f"{name}×{mult}" for name, mult in boosts.items())
        print(f"Knob boost: {desc} on {n_hooked} FiLM tensors", file=sys.stderr)

    start_epoch = 1
    # Per-tier best tracking. `labels` is ascending-width order; the widest tier
    # ("full") is primary — it drives best.pt, args.output, and resume.
    labels = model.tier_labels()
    # DISPLAY labels are the actual channel widths (w3..w8), so the log/metrics are unambiguous --
    # "lite"/"full" are positional and depend on the widths list, which is confusing. The lite/full
    # keys still index the dicts + name the checkpoint files + drive resume/release for back-compat;
    # only what's printed/columned changes.
    wlabel = {lbl: f"w{w}" for lbl, w in zip(labels, model.widths)}
    best_esr = {lbl: float("inf") for lbl in labels}    # label -> best val ESR
    best_state = {lbl: None for lbl in labels}          # label -> weights snapshot

    # The capture chain the DATASET was rendered through (capture_chain.py). Recorded into
    # every checkpoint so a resume can prove it is continuing against the same targets.
    from capture_chain import read_dataset_chain as _cc_read, mismatch_reason as _cc_mismatch
    _ds_capture_chain = _cc_read(args.dataset)

    if args.resume is not None:
        print(f"Resuming from {args.resume} ...", file=sys.stderr)
        # Load to CPU, then move to `device` ourselves in small, explicit steps -- NOT
        # map_location=device, which bulk-deserializes the whole checkpoint (model weights
        # AND the full Adam state, exp_avg/exp_avg_sq/step per parameter -- 2x the param
        # count) directly onto MPS in one shot. 2026-07-21: every resumed run hung on MPS
        # tonight; a fresh (no-resume) run never did. This bulk one-shot transfer -- so
        # different from a fresh run's gradual, incremental device population (params
        # moved via model.to(device), optimizer state lazily created one .step() at a
        # time) -- is the leading suspect. model.load_state_dict() below already copies
        # per-parameter into the (already on-device) model, so only optimizer state needs
        # an explicit, separate move.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_epoch = ckpt["epoch"] + 1
        # new per-tier format ...
        bt = ckpt.get("best_esr_by_tier")
        if bt is not None:
            best_esr.update({k: v for k, v in bt.items() if k in best_esr})
            best_state.update({k: v for k, v in ckpt.get("best_state_by_tier", {}).items()
                               if k in best_state})
        else:
            # ... or fall back to the old 2-tier scalar fields
            if "full" in best_esr and ckpt.get("best_esr") is not None:
                best_esr["full"] = ckpt["best_esr"]; best_state["full"] = ckpt.get("best_state")
            if "lite" in best_esr and ckpt.get("best_lite_esr") is not None:
                best_esr["lite"] = ckpt["best_lite_esr"]; best_state["lite"] = ckpt.get("best_lite_state")
        # A resumed run MUST continue against the same targets it was trained on. Re-rendering
        # a dataset with a different capture chain changes every target, so the resumed weights
        # are fitting a different function than the checkpoint's ESR history describes -- the
        # metrics stay superficially comparable while measuring something else. Hard-fail: this
        # is silent and irreversible once training continues.
        _ck_chain = ckpt.get("capture_chain", "unknown")
        _why = _cc_mismatch(_ck_chain, _ds_capture_chain)
        if _why:
            sys.exit(f"capture-chain mismatch: the checkpoint was trained on a dataset whose "
                     f"capture chain does not match {args.dataset}'s -- {_why}. Re-rendering "
                     f"with a different chain changes every target, so this resume would "
                     f"continue against a different function while reporting the old ESR "
                     f"history. Re-render to match, or start a fresh run.")
        print(f"  Resumed at epoch {ckpt['epoch']}, best ESR (full) {best_esr['full']:.6f}",
              file=sys.stderr)
        _was_fixed = bool((ckpt.get("args_dict") or {}).get("fixed_val_windows", False))
        if _was_fixed != bool(args.fixed_val_windows):
            print(f"  WARNING: this resume {'ENABLES' if args.fixed_val_windows else 'DISABLES'} "
                  f"--fixed-val-windows but the checkpoint was validated "
                  f"{'on fixed' if _was_fixed else 'on random'} windows. The stored best ESR "
                  f"({best_esr['full']:.6f}) was measured on different audio, so new bests are "
                  f"compared against a number that is not comparable (random-window bests are "
                  f"biased low, so few new bests will mint after turning fixed windows on). "
                  f"Best files are NOT reset, to avoid replacing a good export with a worse "
                  f"model; start a fresh run to get clean fixed-window bests.", file=sys.stderr)

    open_ended = (args.epochs == 0)

    def make_scheduler(last_epoch):
        if open_ended:
            # Horizon-free: cosine warm restarts (SGDR) — LR cycles down and
            # restarts, so late training stays productive indefinitely.
            return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=max(1, args.restart_period),
                T_mult=max(1, args.restart_mult), last_epoch=last_epoch)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.epochs, last_epoch=last_epoch)

    scheduler = make_scheduler(start_epoch - 2)
    if args.resume:
        scheduler = restore_scheduler_on_resume(scheduler, optimizer, ckpt, open_ended, make_scheduler,
                                                max_period=args.restart_max_period)
    criterion = ParamLoss(mrstft_weight=args.mrstft_weight, kind=args.loss,
                          pre_emph=args.pre_emph, floor=args.esr_floor)
    print(f"  Loss: {args.loss}" + (f" (pre-emph {args.pre_emph})" if args.loss == 'esr' else
          "  <-- ABSOLUTE error: loud combinations dominate the gradient"), file=sys.stderr)

    amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
    scaler = None
    if amp_dtype is torch.float16:
        # fp16 gradients underflow without loss scaling; bf16 does not need it.
        scaler = torch.amp.GradScaler(device)
    if amp_dtype is not None:
        print(f"  AMP: {args.amp} model forward (loss + validation stay fp32"
              f"{', GradScaler on' if scaler else ''})", file=sys.stderr)

    if open_ended:
        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGTERM, _request_stop)

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    if open_ended:
        decay_note = f", eta_max x{args.restart_decay}/restart" if args.restart_decay != 1.0 else ""
        print(f"\nTraining open-ended (SGDR restarts every {args.restart_period} epochs{decay_note}). "
              f"Stop with: touch {ckpt_dir / 'STOP' if ckpt_dir else 'STOP'}  (or SIGINT/SIGTERM). "
              f"Best models export live.", file=sys.stderr)
    else:
        print(f"\nTraining {args.epochs} epochs ...", file=sys.stderr)
    if log_csv is not None:
        # "a" if args.resume assumed --resume always continues the SAME metrics.csv a prior
        # run of THIS checkpoint-dir already wrote a header into -- false when --resume points
        # at a checkpoint from a DIFFERENT run/checkpoint-dir (e.g. warm-starting a fresh
        # open-ended continuation without touching the source run's own checkpoint dir).
        # Confirmed real (2026-08-04): such a run wrote 208 headerless data rows, which
        # release_run.sh's facts.py couldn't match any val_esr_w<N> column against at all. First
        # fix gated needs_header on "does the file already have content" alone -- WRONG, missed
        # that a non-resumed run always opens in "w" (truncate) mode regardless: a crashed
        # first attempt (e.g. the MPS/spectral_norm fp16 kernel gap, elsewhere in this file) can
        # write the header before dying mid-epoch-1, leaving a header-only file; on relaunch
        # (still no --resume) the old check saw "already has content" and skipped rewriting the
        # header, but the "w" open then truncated the file anyway, wiping the header with
        # nothing to replace it -- same missing-header failure, different trigger. A non-resumed
        # run ALWAYS needs a fresh header (mode="w" destroys whatever was there); only a resumed
        # run's pre-existing-content check matters at all.
        needs_header = (not args.resume) or not (log_csv.exists() and log_csv.stat().st_size > 0)
        log_f = open(log_csv, "a" if args.resume else "w", newline="")
        log_w = csv.writer(log_f)
        if needs_header:
            log_w.writerow(["epoch", "train_loss", "val_loss",
                            *[f"val_esr_{wlabel[lbl]}" for lbl in labels], "lr", "elapsed_s",
                            "cycle_t_cur", "cycle_t_i", "eta_max"])

    _watchdog_open(ckpt_dir)
    t0 = time.time()
    epoch = start_epoch - 1
    completed = 0
    guard = DivergenceGuard(args.rollback_factor, args.rollback_lr_scale,
                            args.rollback_every, args.max_rollbacks,
                            patience=args.rollback_patience,
                            recover_after=args.rollback_lr_recover)
    guard_stats = {} if args.skip_nonfinite_grad else None
    # SGDR cycle-aware auto-stop bookkeeping (open-ended mode, --stale-cycles).
    cycle_improved = False
    stale_cycles = 0
    # Epoch-counted backstop (open-ended mode, --stale-epochs) -- independent of cycle
    # boundaries, see --stale-epochs' own help for why this exists alongside --stale-cycles.
    stale_epochs = 0
    auto_stop = False
    while True:
        epoch += 1
        if not open_ended and epoch > args.epochs:
            break
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                 clip_norm=args.clip_norm,
                                 epoch=epoch, total_epochs=args.epochs, log_interval=10,
                                 amp_dtype=amp_dtype, scaler=scaler,
                                 per_tier_clip=args.per_tier_clip, guard_stats=guard_stats,
                                 overshoot_weight=args.overshoot_weight)
        if guard_stats and guard_stats.get("skipped"):
            print(f"  [guard] epoch {epoch}: {guard_stats['skipped']} non-finite-gradient "
                  f"step(s) dropped so far", file=sys.stderr, flush=True)
        # Drain the MPS async queue between train (batch=args.batch_size) and val
        # (batch=len(val_ds)%batch_size or smaller) -- two distinct batch shapes back
        # to back, every epoch, with no sync between them. Matches a documented class
        # of MPS deadlock (MPSGraph kernel re-specialization under shape-switching,
        # e.g. github.com/jamiepine/voicebox#905) closely enough to be worth the
        # near-zero cost: synchronize() drains the queue WITHOUT evicting the kernel
        # cache (unlike empty_cache(), which would force full re-specialization).
        if device == "mps":
            torch.mps.synchronize()
        _watchdog_arm(f"epoch {epoch} validate()", timeout=60.0)
        val_loss, esr_list = validate(model, val_loader, criterion, device,
                                     val_passes=args.val_passes)
        if device == "mps":
            torch.mps.synchronize()
        _watchdog_disarm()
        scheduler.step()
        _early_restart = (early_restart_at_floor(scheduler, optimizer, args.restart_lr_floor)
                          if open_ended else None)
        if _early_restart is not None:
            print(f"  [restart] early: lr {_early_restart[2]:.2e} < --restart-lr-floor "
                  f"{args.restart_lr_floor:g} after {_early_restart[0]} of {_early_restart[1]:.0f} "
                  f"cycle epochs", file=sys.stderr, flush=True)
        esr_by = dict(zip(labels, esr_list))     # label -> this-epoch val ESR
        if guard.enabled:
            _bad, _trigger = guard.should_rollback(esr_by, best_esr)
            if _trigger and guard.can_rollback():
                _back = guard.rollback(model, optimizer)
                print(f"  [rollback {guard.rollbacks}/{guard.max_rollbacks}] epoch {epoch}: "
                      + ", ".join(f"{l} val ESR {esr_by[l]:.4g} vs best {best_esr[l]:.4g}" for l in _bad)
                      + f"; restored the epoch-{_back} weights, lr x{guard.lr_scale:g}",
                      file=sys.stderr, flush=True)
            elif _trigger:
                print(f"  [rollback] epoch {epoch}: {_bad} diverged but no rollback is left "
                      f"(snapshot {guard.snap is not None}, used {guard.rollbacks}/"
                      f"{guard.max_rollbacks})", file=sys.stderr, flush=True)
            elif _bad:
                print(f"  [rollback] epoch {epoch}: {_bad} beyond {guard.factor:g}x best "
                      f"({guard.bad_streak}/{guard.patience} epochs); waiting",
                      file=sys.stderr, flush=True)
            else:
                guard.maybe_snapshot(epoch, model, optimizer, esr_by, best_esr)
                if guard.maybe_recover_lr(optimizer):
                    print(f"  [rollback] epoch {epoch}: {guard.recover_after} clean epochs; "
                          f"learning rate restored by x{1 / guard.lr_scale:g} "
                          f"({guard.cuts} cut(s) left)", file=sys.stderr, flush=True)

        # --- per-tier best-checkpointing: each width's optimum lands at a
        #     different epoch, so snapshot each independently. The widest tier
        #     ("full") writes best.pt and drives args.output + resume; the others
        #     write best_<label>.pt (e.g. best_lite.pt, best_w4.pt). ---
        new_best = {}
        for lbl in labels:
            e = esr_by[lbl]
            if e < best_esr[lbl]:
                _watchdog_arm(f"epoch {epoch} best-checkpoint save ({lbl})", timeout=60.0)
                best_esr[lbl] = e
                best_state[lbl] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                new_best[lbl] = True
                if ckpt_dir is not None:
                    fname = "best.pt" if lbl == "full" else f"best_{lbl}.pt"
                    torch.save({
                        "epoch": epoch,
                        "model": best_state[lbl],
                        "optimizer": optimizer.state_dict(),
                        "scheduler_last_epoch": scheduler.last_epoch,
                        "scheduler_T_cur": getattr(scheduler, "T_cur", None),
                        "scheduler_T_i": getattr(scheduler, "T_i", None),
                        "best_esr": best_esr["full"],          # back-compat scalar (full)
                        "best_esr_by_tier": dict(best_esr),
                        "args_dict": dict(vars(args)),
                "capture_chain": _ds_capture_chain,
                    }, ckpt_dir / fname)
                export_nam_state(model, best_state[lbl], dataset,
                                 nam_variant(args.output, f"best_{lbl}"), device)
                _watchdog_disarm()
        if new_best:
            cycle_improved = True
            stale_epochs = 0
            # Composite "optimal" export: whenever ANY tier improves, splice every
            # tier's own best-epoch weights into one container and export it too --
            # the artifact release_run.sh's compose step / export_checkpoint.py
            # --compose otherwise require a separate manual invocation to produce, for
            # spot-testing before a run finishes. Cheap (see export_composite_nam) and
            # gated the same way per-tier exports already are (ckpt_dir set); skipped
            # for a single-tier model (nothing to compose) or until every tier has
            # recorded at least one best epoch (composing needs all of them).
            if ckpt_dir is not None and len(labels) > 1 and all(lbl in best_state for lbl in labels):
                _watchdog_arm(f"epoch {epoch} composite export", timeout=60.0)
                export_composite_nam(model, best_state, dataset,
                                     nam_variant(args.output, "optimal"), device)
                _watchdog_disarm()
        else:
            stale_epochs += 1

        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]

        # Console: one ESR per tier, '*' marks tiers that improved this epoch
        esr_str = "  ".join(f"{wlabel[lbl]}={esr_by[lbl]:.6f}{'*' if new_best.get(lbl) else ''}"
                            for lbl in labels)
        if open_ended:
            prog, tail = f"[{epoch:4d}/inf]", f"({elapsed/3600:.2f}h)"
        else:
            eta = (elapsed / (epoch - start_epoch + 1)) * (args.epochs - epoch)
            prog, tail = f"[{epoch:3d}/{args.epochs}]", f"({elapsed/3600:.2f}h, ETA {eta/3600:.2f}h)"
        print(f"  {prog}  train={train_loss:.6f}  val_loss={val_loss:.6f}  "
              f"ESR[{esr_str}]  lr={lr_now:.2e}  {tail}",
              file=sys.stderr, flush=True)

        # Log CSV: one val_esr_<tier> column per width
        if log_csv is not None:
            log_w.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}",
                            *[f"{esr_by[lbl]:.8f}" for lbl in labels],
                            f"{lr_now:.2e}", f"{elapsed:.1f}",
                            getattr(scheduler, "T_cur", ""), getattr(scheduler, "T_i", ""),
                            f"{optimizer.param_groups[0]['initial_lr']:.3e}"])
            log_f.flush()

        # Save checkpoint every epoch (overwrite previous to save disk space)
        if ckpt_dir is not None:
            _watchdog_arm(f"epoch {epoch} latest.pt save", timeout=60.0)
            ckpt_path = ckpt_dir / "latest.pt"
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler_last_epoch": scheduler.last_epoch,
                "scheduler_T_cur": getattr(scheduler, "T_cur", None),
                "scheduler_T_i": getattr(scheduler, "T_i", None),
                # per-tier best tracking (new format)
                "best_esr_by_tier": dict(best_esr),
                "best_state_by_tier": dict(best_state),
                # back-compat scalar fields (full tier)
                "best_esr": best_esr["full"],
                "best_state": best_state["full"],
                "best_lite_esr": best_esr.get("lite", float("inf")),
                "best_lite_state": best_state.get("lite"),
                "args_dict": dict(vars(args)),
                "capture_chain": _ds_capture_chain,
            }, ckpt_path)
            _watchdog_disarm()
            if args.save_every and epoch % args.save_every == 0:
                shutil.copyfile(ckpt_path, ckpt_dir / f"epoch_{epoch}.pt")

        completed += 1

        # Cycle-boundary detection, shared by periodic checkpoint retention (below) and the
        # SGDR-aware auto-stop rule (further below) -- CosineAnnealingWarmRestarts wraps T_cur
        # to 0 on the scheduler.step() that completes a cycle, so this fires exactly at each
        # trough.
        cycle_ended = getattr(scheduler, "T_cur", None) == 0

        # SGDR restart-ceiling decay (--restart-decay < 1.0): shrink eta_max for every
        # param group at each restart, preserving the FiLM group's relative multiplier.
        # Written into optimizer.param_groups[i]['initial_lr'] (not just scheduler.base_lrs)
        # so a future --resume reconstructs the decayed ceiling correctly --
        # CosineAnnealingWarmRestarts.__init__ reads base_lrs from 'initial_lr' when
        # last_epoch != -1 (see make_scheduler() above), and that key is a plain dict entry
        # that round-trips through optimizer.state_dict()/load_state_dict().
        # One cycle's peak epoch (T_cur==0) still reports the previous cycle's eta_max --
        # this fires after scheduler.step() already applied it for the current epoch --
        # so decay effectively starts from each cycle's *second* epoch, a one-epoch lag
        # that doesn't matter at a 50-epoch restart period.
        #
        # SCALED BY COMPLETED CYCLE LENGTH, not applied flat per restart. --restart-decay is
        # the decay factor per --restart-period-worth of epochs, raised to the power of how
        # many of those the cycle that just ended actually spanned -- so the *per-epoch*
        # decay rate stays constant as --restart-mult grows cycles, instead of the decay
        # EVENT staying constant while it fires less and less often. A flat 0.97/restart
        # under mult=2 decays the ceiling far slower in epoch terms than the same 0.97 did
        # under the historical flat-50 (mult=1) schedule -- 5 restarts by epoch 1550 (0.97^5
        # = 0.86x) vs. the 31 restarts flat-50 would have had by then (0.97^31 = 0.17x) --
        # and OR120's own log shows ESR at lr~1e-4 (0.00487) already within 6% of the
        # eventual best at lr~1e-6 (0.00457), with lr below ~1e-6 buying nothing further, so
        # a ceiling that decays this slowly spends much of a long cycle re-descending through
        # a range that isn't earning its keep.
        #
        # scheduler.T_i already reflects THIS restart's step()-applied T_mult growth (see
        # cap_sgdr_cycle's own ordering note below) -- dividing it back out recovers the
        # length of the cycle that just ended, correctly even when that cycle was itself
        # capped by --restart-max-period.
        if cycle_ended and args.restart_decay != 1.0:
            completed_cycle_len = (_early_restart[0] if _early_restart is not None
                                   else scheduler.T_i / max(1, args.restart_mult))
            decay_factor = restart_decay_factor(completed_cycle_len, args.restart_period,
                                                 args.restart_decay)
            for group in optimizer.param_groups:
                group["initial_lr"] *= decay_factor
            scheduler.base_lrs = [group["initial_lr"] for group in optimizer.param_groups]
            print(f"  [restart] cycle_len={completed_cycle_len:.0f}  "
                  f"decay_factor={decay_factor:.4f}  "
                  f"eta_max[0] -> {optimizer.param_groups[0]['initial_lr']:.3e}",
                  file=sys.stderr, flush=True)

        # SGDR cycle-length cap (--restart-max-period > 0): stop --restart-mult's geometric
        # growth at a fixed ceiling. See cap_sgdr_cycle() for why assigning T_i directly is
        # safe and self-perpetuating here.
        #
        # Ordering/lag: cycle_ended is T_cur == 0 evaluated AFTER step() already grew T_i,
        # so this clamps post-growth, before any epoch's get_lr() consumes the new T_i.
        # The one-epoch lag that --restart-decay documents above does not apply: at
        # T_cur == 0 get_lr() returns eta_max regardless of T_i (cos(0) == 1), so the peak
        # epoch is identical either way and the cap takes full effect from the cycle's
        # second epoch, which is the first one whose LR depends on T_i at all.
        if cycle_ended:
            cap_sgdr_cycle(scheduler, args.restart_max_period)

        # Periodic checkpoint retention: latest.pt/best*.pt are overwritten in place every
        # epoch/new-best, so neither can answer "what did this tier look like N cycles ago" --
        # e.g. investigating a corner instability that appeared partway through a long run,
        # with no saved intermediate state to pin down when. One extra full (resumable)
        # checkpoint per cycle -- same content/size as latest.pt -- is a bounded, modest cost
        # for that (a --restart-period=50 run of a few thousand epochs is a few dozen files).
        # Independent of open_ended/--stale-cycles: this is about retention, not stopping.
        if cycle_ended and ckpt_dir is not None and args.cycle_checkpoints:
            _watchdog_arm(f"epoch {epoch} cycle checkpoint save", timeout=60.0)
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler_last_epoch": scheduler.last_epoch,
                "scheduler_T_cur": getattr(scheduler, "T_cur", None),
                "scheduler_T_i": getattr(scheduler, "T_i", None),
                "best_esr_by_tier": dict(best_esr),
                "best_state_by_tier": dict(best_state),
                "best_esr": best_esr["full"],
                "best_state": best_state["full"],
                "args_dict": dict(vars(args)),
                "capture_chain": _ds_capture_chain,
            }, ckpt_dir / f"cycle_{epoch}.pt")
            _watchdog_disarm()

        # SGDR cycle-aware auto-stop: the documented budget rule (internal engineering notes:
        # "two consecutive cycles with no new best = the budget"), executed by the loop
        # instead of a human watching the log. Cycle-to-cycle comparisons happen at matched
        # LR phase, which is what makes this rule immune to the cosine-tail artifact that
        # broke per-epoch patience.
        # The LOGGING here is deliberately NOT gated on --stale-cycles: since 2026-09-16 that
        # rule defaults to 0 (disabled) whenever the cycle cap is active, and leaving the log
        # line inside its guard would silence cycle-boundary reporting on every default run --
        # exactly the visibility that made reconstructing cycle structure from LR resets in
        # metrics.csv necessary in the first place.
        if open_ended and cycle_ended:
            if cycle_improved:
                stale_cycles = 0
            else:
                stale_cycles += 1
            # Next cycle's length (T_i, post-growth and post-cap) is printed because it is
            # otherwise invisible. "(capped)" marks where --restart-max-period has taken over
            # from --restart-mult.
            _next_len = getattr(scheduler, "T_i", None)
            _len_note = ""
            if _next_len is not None:
                _capped = args.restart_max_period > 0 and _next_len >= args.restart_max_period
                _len_note = f" — next cycle {_next_len} ep{' (capped)' if _capped else ''}"
            _stale_note = ("new best(s) this cycle" if cycle_improved else
                           (f"no improvement — {stale_cycles}/{args.stale_cycles} stale cycles"
                            if args.stale_cycles > 0 else
                            f"no improvement — {stale_epochs}/{args.stale_epochs} stale epochs"
                            if args.stale_epochs > 0 else "no improvement"))
            print(f"  [cycle end @ epoch {epoch}] " + _stale_note + _len_note,
                  file=sys.stderr, flush=True)
            cycle_improved = False
            if args.stale_cycles > 0 and stale_cycles >= args.stale_cycles:
                print(f"[stop] {args.stale_cycles} consecutive SGDR cycles without a new best "
                      f"on any tier — plateau reached, stopping (disable with --stale-cycles 0).",
                      file=sys.stderr, flush=True)
                auto_stop = True

        # Epoch-counted backstop (--stale-epochs), independent of cycle_ended -- see its own
        # help for why this exists alongside --stale-cycles: at --restart-mult>1, cycles grow
        # geometrically but this ceiling does not, so it still fires in bounded epoch terms
        # deep into a long, oversized late cycle where --stale-cycles' own patience wouldn't.
        if open_ended and args.stale_epochs > 0 and not auto_stop and stale_epochs >= args.stale_epochs:
            print(f"[stop] {args.stale_epochs} consecutive epochs without a new best on any "
                  f"tier — plateau reached, stopping (disable with --stale-epochs 0).",
                  file=sys.stderr, flush=True)
            auto_stop = True

        # Open-ended: stop gracefully on plateau, STOP file, or SIGINT/SIGTERM.
        if open_ended and (auto_stop or should_stop(ckpt_dir)):
            break

    elapsed = time.time() - t0
    if log_csv is not None:
        log_f.close()

    print(f"\nTraining finished ({elapsed:.0f}s, {elapsed/max(1, completed):.1f}s/epoch, "
          f"{completed} epochs)",
          file=sys.stderr)
    esr_summary = ", ".join(f"{wlabel[lbl]} {best_esr[lbl]:.6f}"
                            for lbl in labels if best_state[lbl] is not None)
    print(f"Best validation ESR by tier: {esr_summary}", file=sys.stderr)

    # Finalize each non-primary tier's .param.nam from its own best weights (they
    # differ from the full-best epoch, so must be written from that tier's state).
    for lbl in labels:
        if lbl != "full" and best_state[lbl] is not None:
            export_nam_state(model, best_state[lbl], dataset,
                             nam_variant(args.output, f"best_{lbl}"), device)

    # Compose the single best container exported to args.output: each tier's own
    # submodel weights taken from ITS best epoch, spliced together. Valid because
    # the tiers are independent (no shared weights) — the container just selects
    # one at inference — so args.output ends up optimal on EVERY tier, not just
    # the widest. (The per-tier .best_<tier>.param.nam above stay for reference.)
    if best_state["full"] is not None:
        composite = {k: v.clone() for k, v in best_state["full"].items()}
        for i, lbl in enumerate(labels):
            if lbl == "full" or best_state[lbl] is None:
                continue
            pref = model.tier_state_prefix(i)
            for k, v in best_state[lbl].items():
                if k.startswith(pref):
                    composite[k] = v.clone()
        model.load_state_dict(composite)
        model.to(device)
        print("  Composed best-of-every-tier container for "
              f"{args.output.name}", file=sys.stderr)

    # NOT re-saving best.pt/best_<label>.pt here, deliberately. The in-loop save (above,
    # "per-tier best-checkpointing") already writes a fully self-consistent file the instant
    # each tier improves: model=best_state[lbl], optimizer/scheduler/epoch all captured at
    # THAT SAME moment. best_state[lbl] being non-None implies that save already happened,
    # in the same conditional scope, on the same iteration -- so re-saving here is pure
    # redundancy, not a safety net.
    #
    # It used to re-save anyway, with a bug: this "epoch" is the bare loop variable, i.e.
    # wherever the loop happened to exit (the STOP epoch), not the epoch best_state[lbl] was
    # captured at -- and "optimizer"/"scheduler_*" are the CURRENT (stop-time) state, not
    # state from that tier's actual best epoch either. The result was a checkpoint whose
    # weights were correct but whose epoch/optimizer/scheduler metadata silently described a
    # different, later point in training -- caught 2026-09-20 publishing the SLO-100 run,
    # where it read as (wrongly) "the best-epoch weights were lost" until a direct tensor
    # diff against latest.pt showed best_lite.pt's weights were genuinely distinct (326/330
    # tensors differed), i.e. the in-loop save had already done its job correctly and this
    # block was just re-stamping it with the wrong epoch.
    #
    # Resuming from best.pt/best_<label>.pt (uncommon, but args.resume doesn't forbid it)
    # now correctly rewinds to that tier's own best epoch, not the training's final one --
    # which is what "epoch" in a file named best_*.pt should mean.

    # ------------------------------------------------------------------
    # Parameter sensitivity check -- runs by default; --skip-param-sensitivity to skip.
    # ------------------------------------------------------------------
    if not args.skip_param_sensitivity:
        print(f"\nParameter sensitivity check ...", file=sys.stderr)
        sweep_audio, _ = sf.read(str(dataset.dir / "sweep.wav"))
        if sweep_audio.ndim > 1:
            sweep_audio = sweep_audio.mean(axis=1)
        sweep_audio = sweep_audio[:48000]
        # All tiers, not just the two endpoints -- model.full/model.lite alone
        # silently skipped any middle tier (e.g. a w4 in widths [3,4,8]).
        for m, lbl in zip(model.submodels, model.tier_labels()):
            prefix = f"[{wlabel[lbl]}] "
            sens = param_sensitivity(m, device, sweep_audio)
            for k, v in sens.items():
                pname = dataset.param_names[int(k.split("_")[-1])] if "_" in k else k
                print(f"  {prefix}{pname}: max_diff = {v:.6f}", file=sys.stderr)
                if v < 1e-6:
                    warnings.warn(f"  {prefix}{pname}: output doesn't change with this param "
                                  f"(max_diff={v:.2e}) — model may be ignoring knobs")

    # ------------------------------------------------------------------
    # Per-combination ESR -- runs by default; --skip-per-combo-esr to skip.
    # Full-length inference per combination (not a training crop), per tier --
    # shows WHERE in the knob grid the model is weak, not just an average.
    # Reuses the already-loaded dataset in memory; no re-read from disk.
    # ------------------------------------------------------------------
    if not args.skip_per_combo_esr:
        print(f"\nPer-combination ESR check ...", file=sys.stderr)
        for m, lbl in zip(model.submodels, model.tier_labels()):
            results = compute_per_combo_esr(m, dataset.inp, dataset.outputs, dataset.samples,
                                           dataset.param_names, device)
            print(f"\n{summarize_per_combo_esr(results, wlabel[lbl])}", file=sys.stderr)
            if ckpt_dir is not None:
                csv_path = ckpt_dir / f"per_combo_esr_{wlabel[lbl]}.csv"
                write_per_combo_esr_csv(results, dataset.param_names, csv_path)
                print(f"  Wrote {csv_path}", file=sys.stderr)

    # ------------------------------------------------------------------
    # Export .param.nam
    # ------------------------------------------------------------------
    print(f"\nExporting to {args.output} ...", file=sys.stderr)
    nam_data = model.export_nam(dataset.config, {"version": "0.7.0"}, sample_rate=48000,
                                input_audio=dataset.inp)
    args.output.write_text(json.dumps(nam_data, separators=(",", ":")))
    print(f"  Architecture: {nam_data['architecture']}", file=sys.stderr)
    for sm in nam_data["config"]["submodels"]:
        w = len(sm["model"]["weights"])
        ch = sm["model"]["config"]["layers"]
        print(f"    max_value={sm['max_value']}  {ch}ch  {w} weights", file=sys.stderr)

    # Verify round-trip
    print(f"  Verifying round-trip ...", file=sys.stderr)
    for lbl, md in verify_export_round_trip(nam_data, model, num_params, device):
        status = f"OK (max_diff={md:.2e})" if md <= 1e-6 else f"WARN max_diff={md:.2e}"
        print(f"    [{wlabel[lbl]}] round-trip {status}", file=sys.stderr)

    print(f"\nDone. Model saved to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
