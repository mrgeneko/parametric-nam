[← back to README](../README.md)

# Known Issues

Known issues and their investigations/fixes for parametric-nam.

## Known issue: rare knob-corner blowup (FiLM/LeakyReLU runaway)

Trained `.schx` models can develop a **narrow, catastrophic instability** at a specific
knob-grid corner — the model's prediction spikes to tens or hundreds of times its normal
peak level on real transient content, while every aggregate metric (val ESR, per-tier
loss curves) looks fine, because the corner is a single cell out of hundreds-to-thousands
and contributes almost nothing to the training loss. It has recurred independently on at
least three shipped/prototype models (a pre-fix pedal model, one amp's FiLM-only 5-knob
release, and that same amp's FiLM+LoRA 2-knob prototype) at different knob combinations, so
treat it as a real, recurring failure mode of this pipeline, not a one-off — and not specific
to either conditioning mechanism. Whether LoRA's extra per-layer capacity makes the failure
*worse* once it occurs (more room for an unconstrained input region to produce an extreme
wrong answer) versus FiLM alone is a real, plausible hypothesis, not yet confirmed: a
same-corner probe against a FiLM-only model found only ~1.1× elevation where the FiLM+LoRA
case showed ~7×, but on a different grid/config, so it's suggestive rather than a controlled
comparison.

What it looks like, concretely (one 5-knob amp model, lite tier): at
`NormalVol=BrightVol=0.025` (the swept grid's own minimum) combined with `Treble=Bass=
Middle=0.8`, the model predicted a peak of **100.2 V** against a ground-truth peak of
**0.64 V** (156×) — RMS stayed normal, so it's a brief spike, not sustained distortion,
and it's invisible to ESR unless you check per-combination, not just aggregate. A second,
nearby corner (`Bass=0.5` instead of `0.8`) showed the same signature at 41×. Both
cleared the same distinctive test: moving `NormalVol`/`BrightVol` off the exact trained
minimum by as little as **0.025** (to 0.05) — not even to the next grid point — dropped
the peak straight back to ~0.7 V. That knife-edge sensitivity (fires exactly *at* a
trained grid value, not in a neighborhood around it) is the fingerprint of this failure:
it isn't a smooth under-generalization gradient, it's closer to a discontinuity the
network found room to plant right on a specific training point.

**Why `.schx` training is exposed to this in particular**: the swept knob grid is a
finite set of discrete points, and *mixed* corners — several knobs simultaneously at
their own min/max, not just one knob varied in isolation — are combinatorially numerous
(2ⁿ for n swept knobs) and easy to under-sample relative to how densely the "safe" middle
of the grid gets covered. A corner like this can go completely unnoticed by grid
adequacy (which checks interpolation error, not model behavior) and by aggregate
validation ESR (which averages over everything else).

**Mitigations, all already in this repo**:
- **`check_transient_coverage.py`** (pre-training gate, run automatically by
  `gen_dataset_from_schx.py` unless `--skip-transient-check`) — checks that the
  excitation's transient content actually reaches each corner's own saturation onset,
  across the **full min/max hypercube** (every swept knob independently at its own grid
  min or max, not just one knob varied from center) plus the traditional solo-knob
  corners. A corner whose transient-bearing `--input` content never crosses into saturation during
  training is a corner the network has to extrapolate at inference time. Supports
  `backend = "ngspice-deck"` or `"ltspice-deck"` in the config (same
  `pedal-dir`/`module`/`probe-node` convention as
  `preflight.py`/`prepare_excitation.py`/`grid_adequacy.py`) for a device
  with no `.schx` at all — `gen_dataset_from_schx.py`'s own automatic call is
  livespice-only, since that's the only path it drives; for a hand-deck device, call
  `check_transient_coverage.py` directly as its own gate before generating.
- **`scan_film_runaway.py`** (post-training, run by hand against a finished
  `.param.nam`) — replays a real reference clip through every tier at every corner
  (`--config` for the exact trained grid, not just the reduced set) and flags any window
  whose peak is anomalous relative to that model's own typical output. Scanning the
  affected amp's fp32 model with a **generic** guitar reference came back clean even
  including this exact corner — the spike only showed up against the **actual training
  excitation** at that combination, so when investigating a suspected corner, prefer
  `--reference <the training sweep.wav>` over an arbitrary clip; a scan that doesn't
  reproduce the triggering content can give a false sense of safety.
- **`build_excitation.py --synth-burst-peaks`** (excitation-design fix, added after
  diagnosing the FiLM+LoRA case above) — `check_transient_coverage.py` only checks that
  the excitation's peak *level* reaches saturation onset per corner; it says nothing
  about *shape*. That FiLM+LoRA blowup happened at a trained grid point (not a gap
  needing extrapolation) whose excitation had moderate-level content and separately had
  high-crest-factor (sharp-transient) content, but never both together at the same
  time — that exact (level, shape) combination was simply never in the loss, so nothing
  constrained the model's behavior there. `--synth-burst-peaks` inserts one synthesized,
  deterministic, license-free broadband transient burst (`_transient_burst()`, crest≈8.5,
  instant attack + exponential decay) at every `--chirp-levels` level, closing that gap
  directly. Verified end-to-end on a 2-knob retrain of that amp: `scan_film_runaway.py`
  came back clean across the full grid **at full training convergence** (not just an early
  checkpoint — the original instability itself only emerged well into training, so a
  clean early scan alone doesn't prove a fix held).

If a corner gets flagged, first check whether it's a *level* problem
(`check_transient_coverage.py`, fixed by raising `--sweep-peak`/`--chirp-levels`) or a
*shape* problem (a real reference clip flags it but the excitation's own peak clears
onset fine — fixed by `--synth-burst-peaks`, not by more level). Don't just retrain
longer at the same excitation — the blowup in the Tweed case was a spike lasting well
under a second inside a single combination's clip, so it barely moves that combination's
own loss, let alone the average across hundreds of combinations; more of the same data
without closing the actual coverage gap is unlikely to fix it. If neither excitation fix
applies, narrowing the grid's swept range, adding an explicit loss weight on
transient/peak error, or excluding that exact corner combination and documenting it as an
unsupported setting remain the fallback levers.

### Update (2026-11): input level, the output limiter, and lite-tier training divergence

> **Status (2026-12-13):** the output limiter (schema 5) and the FiLM/activation bounds (schema 4) were removed
> from the trainer (`7071c41`) and the NAM core (`662bf7d`). The flags below no longer exist. The bullets describe
> what was true when they were written.

Measured on the JCM900 conditioning-encoder experiment (`--cond-hidden 32`, 343 combinations,
w4 + w8 tiers). Runaway depends on **input level** as well as knob corner: a model trained on
an excitation peaking near 1.0 V stayed bounded at that level and blew up past it (lite tier
at 1.4 V and 2.0 V: peaks of 3e5 V and up against about 129 V from the real circuit; the
full tier failed only at 2.0 V). Scan with `scan_film_runaway.py --input-level`, and compare
against the real circuit at that level rather than only against the model's own median.

- **`--gamma-bound G --beta-bound B`** (export schema 4; **removed**): bounds the FiLM scale and shift
  with a trained tanh; it has to be trained in, since a post-hoc bound destroys the lite tier.
- **`--output-limit MARGIN`** (export schema 5; **removed**): a soft limiter after the head, identity up
  to the dataset's own output peak and saturating at peak x (1 + MARGIN), so it needs no
  rail spec. It bounds the **output only**: hidden-activation runaway still needs loud
  training data. On its own (no loud data) it gave a good full tier but a lite tier pinned
  at the ceiling (ESR 2 to 2.7 against the real circuit). With chirps to 2.0 V and bursts at
  1.4 to 2.0 V in the excitation as well, both tiers tracked the real circuit. A
  straight-through gradient is used in training only; without it the full tier froze at
  ESR 267 because the tanh passes almost no gradient far above the knee.
- **A "clean" scan means little on a limited model.** The 8x-median test cannot fire on an
  output that is capped, so a runaway lite tier reads clean with a max of exactly the
  ceiling. Check the max against the ceiling and compare with the real circuit.
- **Training can diverge in the lite tier** of a limiter run (one of two seeds, twice: epoch
  1512, then epoch 1806 on a resume from the epoch-1465 checkpoint with a new random stream;
  learning rate 1.3e-4 and 8.7e-5, no restart involved). The weights stay finite; the lite
  tier's activations explode (pre-limiter output near 3e22) and its gradient norm goes
  infinite. The joint `--clip-norm` (default 1.0, one norm over every tier) then leaves the
  **full tier frozen** to eight digits for the rest of the run, so the remaining epochs are
  wasted. Watch `val_esr_w4` in `metrics.csv`: a jump to 0.2 or more means stop and use the
  best checkpoints. `--per-tier-clip` stops one tier's norm from setting the other's step.
- **Resuming from `best_lite.pt` or `best.pt` fails** at the next composite export
  (`best_state[lbl]` is `None` for the other tier). Graft the other tier's best state in
  from a `latest.pt` first.

---

## Known issue: excitation needs a silent lead-in (cold-start settling transient)

Every render starts a `.tran` from a cold, all-capacitors-at-0V initial condition, not the
already-biased-up state a real, already-powered-on device is always in. For a circuit with a
slow-charging DC-blocking network — a large output-coupling capacitor into a high-value pot,
for instance — real content starting at t=0 captures a genuine but non-representative
multi-second "circuit powering on" transient instead of the device's true steady behavior.

**Concrete evidence (one real pedal, ngspice backend)**: `C10` (10µF) into the Volume pot's
low leg (`RVOL2`, up to 500kΩ) gives an RC time constant of roughly **5 seconds**. A sustained
200Hz test tone with no lead-in,
rendered from t=0, showed output RMS *slowly drifting* for about 15 seconds and then making an
**abrupt jump to a different, higher steady value at ~16 seconds** — neither of which a real
pedal, always already running, would ever do. This wasn't a settling-window artifact of a short
probe: a direct 20-second render showed the same two-phase drift-then-jump behavior end to end.
Prepending 3 seconds of silence before any real content resolved it completely: every corner
tested (across both `Gain` and `Tone` extremes) showed the tone snapping to a single stable,
unchanging RMS/peak within about a second of starting, with zero drift for the remainder of a
20+ second render. A quick way to rule this out on a new circuit: render a sustained tone with
no lead-in for at least 20-30 seconds (not just 1-2) and check whether RMS/peak in 1-second
windows is still changing well after the excitation's actual attack transient should have
settled — a circuit without a slow DC-blocking network won't show this, but there's no way to
know that in advance without checking, since the RC time constant is set by both output-stage
values, not something knob positions expose directly.

**Fix, applied by default**: `build_excitation.py --lead-silence-s` (default `3.0`)
prepends that many seconds of true silence before the `--input`-derived segment.
The silent segment is written into the excitation file itself (not stripped after generation),
so it also gives the DC-blocking network real settling time before the file's `real` segment
dynamics are what training actually samples. Set to `0` to disable for a circuit already
verified not to need it. This is a cheap, non-device-specific fix — prefer it over adding
explicit `.ic` initial-condition statements to a specific device's deck, which would need to be
hand-derived and re-verified per circuit.

The same fix is also needed in `preflight.py --backend ngspice-deck` and
`find_saturation_point.py`'s own amplitude sweep (both take `--lead-silence-s`, default
`3.0`) — a short knob-direction probe with no lead-in hits the identical cold-start transient,
and it isn't just noisy, it can flip the answer: that pedal's Tone knob probed REVERSED at a
5-second probe with no lead-in and correctly OK once probed with a lead-in (or a long-enough
probe to outlast the transient on its own). See the next "Known issue" entry for the other,
independent fix this same investigation needed.

**Caveat**: 3 seconds was sufficient for the one circuit this was diagnosed and verified
against, not derived from the RC time constant analytically for every possible circuit. A
circuit with a slower network (larger coupling cap and/or higher-value downstream resistance)
could need longer — when in doubt, run the sustained-tone check above with the circuit's own
component values before trusting the default.

---

## Known issue: preflight's EQ-knob checks can be swamped by the circuit's own gain control

`preflight.py`'s dead/reversed-knob check holds every non-tested knob at a flat `0.5`
center. For a low-to-moderate-gain circuit that's fine, but for a genuinely high-gain device
(one real pedal's stages run up to ~50dB combined), `0.5` on the Gain/Drive knob can already be
deep into saturation — and hard clipping SWAMPS a passive tone stack's real effect, since the
extra content an EQ knob lets through just becomes more clipping mush, not more clean signal at
that band. This reads as a **false REVERSED (or DEAD) direction on a knob that's actually
correct**, and it isn't just about probe input level — it's the circuit's OWN gain control
self-saturating regardless of how quiet the input is.

**Concrete evidence (same pedal, `--backend ngspice-deck`)**: with Gain held at the default
`0.5` center, Tone probed REVERSED (`-11.6%`) at a 10-second native-level probe — this is the
SAME Tone pot already verified correct on the LiveSPICE side (`+627%` rising) and independently
re-verified correct here once the fix below was applied. Confirmed the mechanism directly: a
manual amplitude sweep at fixed Gain=0.5 showed Tone's measured direction flipping between
REVERSED, DEAD, and OK depending purely on probe input level (`1.0V` → reversed, `0.3V` → OK
`+875%`, `0.1V` → dead, `0.05V` → OK `+80%`) — a clean signature of clipping-swamp, not a real
circuit fault.

**Fix, applied by default**: `--eq-check-drive-level` (default `0.1`). While checking an
EQ/tone knob's direction, every OTHER knob `classify()` tags as `"drive"` (Gain, Distortion,
Overdrive, etc. — the same name-based classification the direction check already used) is held
at this LOW value instead of the usual `0.5`, so the circuit isn't self-saturating from its own
gain control while the tone stack's real effect is being measured. This alone fixed the
MOSFET-clipping pedal's Tone reading at every probe duration tested, with no need for a reduced
input level at all.
Volume/level-classified knobs are untouched — they're normally a post-clipping-stage
attenuator, so they don't change whether the nonlinear stage itself saturates.

**Complementary, not a replacement**: `--find-peak`/`--clean-probe-peak` (input-level scaling,
probing an EQ knob at both a driven and a linear-region level, pass-if-either) stays on by
default too — it catches the same failure mode via a different knob than the one under test,
and via a knob `classify()` can't identify as `"drive"` by name. Both mitigations were verified
independently on the MOSFET-clipping pedal; neither alone was assumed sufficient going forward.

## Known issue: audible knob-move transient noise (inference-side, not a training/dataset bug)

**This is a C++ inference-runtime issue (`NeuralAmpModelerCore`'s `ParametricA2FastModel`/
`ParametricWaveNet`, consumed downstream by e.g. Chainsmith FX), not something in this repo's
own training or dataset-generation pipeline** — documented here since anyone shipping a model
trained by `parametric-nam` can hit it. User report: with a silent input (no instrument
plugged in), moving a parametric model's knob visibly lights up the output peak meters — not
loud, but real and reproducible.

**Root cause: dilated-convolution ring-buffer state inconsistency across a FiLM conditioning
change, not DC offset.** The fast inference path's causal convolutions keep a history/ring
buffer of past layer activations, computed under whatever FiLM gamma/beta was active *when
they were computed* (FiLM is applied inside each layer, not before/after the stack). When a
knob changes, new incoming samples get the new conditioning while the ring buffer still holds
activations computed under the old conditioning — every layer's convolution then mixes old-
and new-conditioned taps in the same kernel window, a computation that matches neither steady
state, until the receptive field's worth of new samples flushes the stale history out (measured
at 6346 samples ≈ 12.4 buffers @ 512/48kHz, identical across channel counts since it's a
property of the shared kernel/dilation schedule, not any one model's weights). Two earlier,
more obvious hypotheses were ruled out first: a knob-position-dependent static DC offset
(measured 30-100x too small to explain the transient) and undersmoothed knob interpolation (a
single discrete knob move responds well to slower smoothing, ~4x quieter at 100ms vs. 20ms;
a fast continuous drag barely improves even at a full second of smoothing, since it re-targets
the smoother every buffer instead of letting it lag).

**Status: root-caused, not fixed.** The 100ms knob-smoothing time constant is kept (helps a
single deliberate knob move, ~zero cost). The theoretically correct fix — keep a rolling window
of raw input audio and re-run it through the full stack under the new conditioning when the
knob changes (throttled, since a full receptive-field forward pass every buffer during a fast
drag would blow a real-time audio callback's budget) — is identified but not implemented. Fast
continuous-drag noise remains audible. See internal engineering notes
("Knob-move transient noise investigation") for the full investigation, including the ruled-out
hypotheses and the measurements behind each.

---

---

## Known issue: validation is blind to the hot-chirp tail (Dumble 124, 2026-12)

**Symptom.** The Dumble Overdrive Special 124 run (8 knobs, 1000-combo grid, width 8, GPU fp32,
`--rollback-factor 5 --rollback-patience 2`) reported a best validation ESR of 0.068 (epoch 605), but the
per-combination check on the exported model showed **412 of 1000 combinations with ESR above 1** (386 above 10,
worst 3×10^9). The median was 0.037; the other 588 combinations had median 0.024 and a worst of 0.49.
The mean (7.5×10^6) was dominated by a few combinations.

**Where it breaks.** Always in the last second of the two hottest excitation chirps (the 5.6 V and 7.5 V
chirps; the file has four, at 1.9, 3.8, 5.6 and 7.5 V). Rendering the worst combination (row 565: Treble 0.99,
Middle 0.91, Bass 0.90, Volume 0.96, Master 0.64, ODTrim 0.85, Level 0.27, FETTrim 0.51):

| span | model RMS vs target RMS | block ESR |
|---|---|---|
| 0–210 s | within 3–4% of the target | 0.007–0.10 |
| 210–211 s (5.6 V chirp tail) | 31.7 vs 0.22 | 2×10^4 |
| 216–217 s (7.5 V chirp tail) | 2×10^5 vs 0.22 | 8×10^11 |

Rendering only a short crop that ends in the tail explodes the same way, so it is not a warm-up artifact.
Bad combinations are spread evenly through the grid (38–45 per block of 100) and depend on the knobs: with
Treble ≥ 0.5, 66% are bad against 9% below 0.5; ODTrim ≥ 0.5 gives 52% against 26%, Level 51% against 28%.
The excitation sized its hottest chirp from the lowest-gain corner (worst-case onset 3.76 V, hot chirp 2× that),
but the highest-gain corners saturate at 0.005 V, so they are driven far past their knee.

**Why nothing caught it.** The holdout blocks are placed inside the source-sweep region only
(`Dataset::buildHoldout`: the span from `lead_silence_s` for the source's length, here 3–193 s). The chirps lie
after it, so validation crops (`FixedWindows::start` draws from the holdout blocks) never include them.
Training crops use everything outside the holdout blocks, so training does see the chirps.

- Validation ESR, best-checkpoint selection, the divergence guard and its snapshots all read the sweep-only ESR,
  so a model that explodes in the chirp tails still looks healthy to all of them.
- The training loss does register it: 59 of 1137 epochs had a training loss above 10× the median (0.12), and 38
  of 32,973 logged steps were above 1000. The saved "best" epoch 605 had a training loss of 43,439 (step 290
  logged 1762) while its validation ESR improved from 0.0771 to 0.0681.
- 31 epochs had a training-loss spike with validation ESR still below 0.2, and many spikes recovered on their own
  (epochs 81, 99, 194, 204, 252, 319), so rolling back on every spike would waste the rollback budget.
- The five guard rollbacks (restored epochs 552, 652, 710, 710, 710) were driven by sweep-region instability.
  Restoring epoch 710 three times in a row, each time followed by a new divergence, suggests that snapshot sat
  on the cliff; this was not verified against the loss around 710.

**Mechanism (likely, not proven).** This is the FiLM/LeakyReLU runaway (see above) with a hard threshold: below
some drive level the model tracks the target to 1–3%, above it positive feedback makes the output explode. A
spike produces one gradient-clipped step, and the other ~300 steps of the epoch pull toward the bulk of the
data, so the weights can stay near the cliff. The investigation since then shows it is not limited to the hot
chirps (see "Later findings" below).

### Runaway scans (`scan_film_runaway.py`, reduced corner set, `film_runaway_reference.wav`)

Flagged = a window whose peak is above 8x the model's own median and above 3 V. Dumble epoch-605 model, 19 corners
(all-min, all-max, each knob solo-extreme, centre), input level pinned with `--input-level`:

| Input level | Flagged windows | Worst peak |
|---|---:|---:|
| 7.5 V (training peak) | 329 | 762,081 V |
| 3.76 V | 183 | 3,609 V |
| 2 V | 107 | 1,469 V |
| 1 V | 54 | 1,299 V |
| 0.5 V | 19 | 1,141 V |

The count falls with the level but never reaches zero, so the model runs away at moderate levels as well as on the
hot chirps. The worst corners at 7.5 V (762,081 V, then 7,900–71,000 V) nearly all have Master, ODTrim and Level at
their maximum. A full-grid scan at 7.5 V was still running on the ThinkCentre when this was written (it takes
over an hour there; the same kind of scan took 44 s on blackbox for Mark V's 486 corners).

**Mark V is not clean either (correction).** An earlier version of this note, and a message to the user, called the
Mark V model clean because its per-combination ESR over all 900 combinations is 0.006–0.032. The scan disagrees:
at the training peak (0.5349 V) over the 486 grid corners of its `config.toml` it flags **101 windows**, worst peak
**12,357,233 V** (Gain 1, Master 1, the other four knobs 0.1, at 30–35 s), then 863,725 V and 517,099 V (Gain 0.1,
Mid 1, the rest low, at 35–40 s). The ESR check scores the training excitation; the scan drives the model with a
different, harder clip and visits the corners and edges of the grid, which 900 uniform random points in six
dimensions rarely sample. The 1.5x-peak scan was still running. Not yet checked: whether the flagged corners are
real behaviour of the circuit (render them through the circuit and compare), and whether adding them to the
training data removes the flags.

### Quiet corners (signal level near zero)

Near-zero knob settings make the target very quiet, and ratio metrics (ESR, the guard's batch mean) then blow up.
Dumble: target RMS over the first 60 s ranges from 5.1e-4 to 0.285 (median 0.179). The all-0.1 combination is
352x below the median and has ESR 65.5 in the per-combination check. Master below 0.2 gives a median RMS of 0.032
against 0.206 for the rest (Volume and Level less so; Treble, Middle, Bass and FETTrim not at all). This is real but
a small effect on the whole: the quietest 10% of targets have a median ESR of 0.034 against 0.038 for the rest, and
log(RMS) against log(ESR) correlates at 0.14. Mark V has no such collapse (target RMS 0.124–0.313, the all-0.1
combination only 2.3x below the median, ESR 0.022).

The lower bound stays at 0.1 for Master, Volume and Gain, as in earlier training runs. What follows from the quiet
corners is a metric issue, not a bound issue: a near-silent target should not read as a failure (floor the ESR
denominator as the training loss does with `--esr-floor`, or use a trimmed mean in the guard). The validation metric already does the floor: a crop's
ESR is taken over the larger of its own target energy and 5% (`--esr-floor`) of the batch's mean target energy
(`Engine::evaluate`), so a quiet crop does not count against the guard. The "ESR 131–244" first reported for
combination 0 in the probe came from the diagnostic scoring crops one at a time, which bypasses that floor; the
diagnostic now applies it (`607f55e`). The per-combination check at the end of a run does not floor, which is why
combination 0 reads 65.5 there.

### Excitation-file independence

Different users use different excitation files, so no fix may hard-code time ranges. The stress windows are chosen
from the data: rank `crop_len` windows of the input by energy, keep the top few non-overlapping ones.

### Trainer changes (all off by default, so existing runs reproduce)

- `05ac6d0` stress validation (`--stress-val-windows N --stress-val-combos M --stress-factor F`): the N loudest
  windows on a seeded sample of M combinations, reported separately (`<log-csv stem>_stress.csv`). A non-finite or
  above-F-times-best stress ESR blocks a new best and a snapshot and counts as divergence for the guard. Stress
  windows stay in training: they are a stability monitor, not a held-out test. Step guard (`--step-skip-factor K`):
  skip an update whose loss is above K x the running median of the last 200 accepted steps. `--rollback-spike-steps N`:
  an epoch with N spiked steps counts as diverged. `--snapshot-calm-epochs N` and `--snapshot-keep K`: snapshot only
  after N spike-free epochs, keep K, and a repeat divergence steps back to the next older one.
- `64e2bb7` build: native SIMD defaults to off for static or cross builds, and `pnam-train` and `pnam-render` stop
  at start-up with a clear message if the CPU lacks what the build used (a `-march=native` binary built on a Zen 5
  crashed with an illegal instruction on the AVX2-only OptiPlex CPUs).
- `aefd20c` on a validation divergence, score every validation crop alone and log the eight worst (combination, knob
  values, start sample), instead of only the batch mean. Fixed validation windows only; RNG streams restored.

### Probe run (Dumble, 2026-12-19, blackbox RX 9070 XT, fp32)

Warm start from the epoch-605 checkpoint, 150 epochs, lr 2e-4 decaying by 0.98477 per epoch, batch 64, 297 steps,
`--rollback-factor 5 --rollback-patience 2 --rollback-every 5 --stress-val-windows 8 --stress-val-combos 32
--step-skip-factor 20 --rollback-spike-steps 3 --snapshot-calm-epochs 2 --snapshot-keep 3`. 21.1 s/epoch, 53 min.

- **Per-combination ESR over all 1000 combinations, final model:** median 0.0244, 7 above 1 (worst 7.5e6). The
  epoch-605 model had median 0.0371 and 412 above 1 (worst 3.3e9). Best validation ESR 0.0704.
- **The step guard fired 46 times.** Raw step losses of 8.8e4, 4.0e3, 3.3e4 and up to 2.5e6 against a normal 0.11:
  the training windows regularly hit huge-loss events, and without the guard each would have taken a gradient step.
- **Three rollbacks** (epoch 62 restoring 51, epoch 105 restoring 79, epoch 130 restoring 112), each at lr x0.5.
  The sweep-region validation ESR ramped from 0.10 at epoch 57 to 0.69 and 2.99 at epochs 61–62, with the stress ESR
  steady at 0.048 and the training step losses at 0.13. After the first rollback validation ESR recovered to
  0.07–0.09 for about 25 epochs and then climbed again (0.176 at epoch 90, 0.312 at epoch 100) with the learning
  rate down to 2.6e-5. **The rate is not the cause:** the instability returned at a rate 3x lower than where it
  first appeared, the step guard already removes the single-step spikes, and each cut leaves the rest of the run at
  a rate nobody chose (`--rollback-lr-recover` defaults to 0, so a cut is permanent). Softer settings worth trying:
  `--rollback-lr-scale 0.7 --rollback-lr-recover 10`, or no cut.

### Where the validation divergence is (resumed from the final checkpoint with the diagnostic)

| ESR | Combination | Start sample (about s at 48 kHz) |
|---:|---|---:|
| 2,491 | 334 (Treble .48 Middle .57 Bass .98 Volume .74 Master .74 ODTrim .69 Level .99 FETTrim .93) | 1,846,165 (38.5) |
| 208 | 203 (Master .94 Bass .78 FETTrim .89) | 1,846,751 (38.5) |
| 131 | 0 (all 0.1) | 5,225,557 (108.9) |
| 27 | 166 | 1,855,568 (38.7) |
| 22 and 21 | 731 | 1,863,881 and 1,848,343 (38.8, 38.5) |

Four different high-gain combinations fail on nearly the same stretch of the input, about 38.5–39.5 s. The input
there is a bright, loud transient section of the source sweep: peak 3.0–3.6 V and a spectral centroid of 3–4 kHz
(typical sections 0.5–2 kHz), and it is not the hot chirp (the chirps start after 193 s). The scans of both Dumble
and Mark V also flag windows at 35–40 s of the reference clip (whether that clip shares the source material has not
been checked). Rendering the three crops through the best-epoch model (`dumble_probe.param.nam`): ESR 0.11–0.15,
but a peak of 1.4 to 6.1 against a target peak of about 0.75, at the same point of the transient (about 0.88 s into
the crop). The epoch-150 weights explode there. So the runaway has two triggers: the hottest chirps, and an
ordinary hard transient. Combination 0 (all 0.1) is the quiet-corner effect above, a metric artefact.

### Three-way probe comparison (all from the epoch-605 weights, 150 epochs, same seed and data)

| Probe | Mining | LR cut on rollback | Rollbacks | Skipped updates | Best val ESR | Median per-combo ESR | Combinations above 1 | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|
| epoch-605 original | no | x0.5 | 5 | n/a | 0.0681 | 0.0371 | 412 | 3.3e9 |
| 1 | no | x0.5 | 3 | 46 | 0.0704 | 0.0244 | 7 | 7.5e6 |
| 2 | 25% of crops from the worst 5% of windows, rescored every 5 epochs on 16 combinations | none | 3 | 28 | 0.0715 | 0.0243 | 5 | 8.5e8 |
| 3 | no | none | 5 (budget used up) | 53 | 0.0704 | 0.0242 | 10 | 1.1e7 |

- The step guard, stress-gated best selection and snapshot screening are common to all three, and they move the
  per-combination result from 412 combinations above ESR 1 to 5–10. Neither the learning-rate cut nor mining changes
  that outcome beyond what one run each can show (the differences between probes are within run-to-run variation).
- Probe 3 failed at epoch 62 with the identical validation ESR (2.987) as probe 1, then used all five rollbacks by
  epoch 108: removing the cut did not help. Probe 2 got past epoch 62 but rolled back at epochs 58, 93 and 100.
- In all three the sweep-region validation ESR ramps and blows up 50–100 epochs after the warm start, whatever the
  rate and the crop sampling. Whether a fresh run from the first epoch behaves the same, or the epoch-605 weights
  (already on the cliff) are the problem, is not known.
- Mining first scored silent windows as the hardest (a one-window batch has no energy floor); `76f1932` floors the
  score against the mean energy of all windows. After the fix the worst windows are in the chirp region (about
  192–211 s). The 38.5 s transient was not in the top four; the rest of the worst 19 were not examined.
- Input-only scores (energy, first-difference energy, peak, slew, crest, kurtosis) rank the windows that fail
  validation 65th–110th of 864, outside the top 5%, so a fixed rule does not find them.

### Probe 6: learned failing crops (2026-12-19, blackbox, warm start from epoch 605, `--learn-failures 32`, no lr cut)

- The 32 pinned (combo, start) crops detected the failures (5 rollbacks in 9 epochs, epochs 62-70) but the rollback budget
  (5) was spent by about epoch 100. From epoch 102 the log reads "diverged but no rollback is left" while stress ESR swung
  between 0.56 and 162 until about epoch 129. Training then settled: validation 0.0322, best 0.0320, stress 0.055.
- The exported model is each tier's best-validation-epoch weights (`trainer.cpp`, "the final model"), not the last epoch.
  Per-combination check on it (1000 combinations):

  | probe | median ESR | combinations > 1 | > 10 | worst |
  |---|---|---|---|---|
  | 3 | 0.0242 | 10 | 9 | 1.05e7 |
  | 4 | 0.0242 | 10 | 9 | 1.05e7 |
  | 6 | 0.0251 | 12 | 9 | 5.4e7 |

- So learned crops did not fix the bad combinations: the best-validation checkpoint still has 9 combinations above ESR 10.
  Validation (and best-epoch selection) never sees them, which is why a model with validation ESR 0.032 can ship them.
  This is the argument for a final per-combination gate on the checkpoint chosen for export (plan item 2.11).

### Not settled, next

1. Why validation ramps up 50–100 epochs after any warm start from the epoch-605 weights: a fresh run, a weight-norm
   trace per epoch, and the Adam update (clipping bounds the gradient, not the update) are the candidates.
2. The 7 (probe 1), 5 (probe 2) and 10 (probe 3) combinations still above ESR 1: not examined for the 38.5 s transient.
3. Mark V: the 1.5x scan result, and a render of the flagged corners through the circuit.
4. Whether the hot chirps should be capped at a multiple of each corner's onset in the excitation recipe
   (re-render, another ~39 GB dataset).
5. The full-grid Dumble 7.5 V scan on the ThinkCentre (still running when this was written).
6. Rollback policy: `--rollback-lr-scale 1.0` (no cut) did no better than 0.5 here, so the cut is not what matters;
   a rollback budget that is spent in 50 epochs says the guard is treating a symptom.
