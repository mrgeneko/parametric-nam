# Level policy: findings so far (2026-12-26)

Status: working notes. Nothing here is a released rule yet. The level policy is still
being tested on DS-1; the JCM900 measurement is a single-model check.

## Recommended training configuration (2026-12-27)

**The excitation settings (items 1 and 2) are `prepare_excitation.py`'s defaults since 2026-12-28; the rest are not defaults.** Measured mostly on one pedal (Boss DS-1), one seed per model unless said otherwise.
A second pedal (TS-9, below) showed no gain from them, so do not treat them as general yet.

### What to do, in order of effect

1. **Use playing-style source material and keep it at the input peak; either change alone gains much less.** `prepare_excitation.py` sizes the sweep from the circuit's onset
   (0.46 V on the DS-1, 1.95 V on the TS-9) and only the added material reaches 3 V. Set the sweep to 3 V: there is no
   direct option in `prepare_excitation.py` (`--sweep-peak-frac` scales from the onset), so rebuild with
   `build_excitation.py --sweep-peak 3.0`, keeping the other recorded arguments.
2. **Use playing-style source material** (plucked notes, chords, mutes, bass, bends) in place of the synthetic sweep.
   Its per-second level mix does not need to match any reference.
3. **Keep the added held levels and gated bursts.** They cost some accuracy and a model needs them for the burst probe.

| Setting | Value | Evidence |
|---|---|---|
| Input peak | 3 V for anything a guitar plugs into; more only when the real source is bigger | below |
| Source peak | equal to the input peak | DS-1 ablations |
| Backend | `acm`, oversample 4, 256 iterations, capture chain 18 Hz 3rd order | July and September repeats |
| Knob settings | 2 knobs: 45-point grid (9 drive x 5 tone). 4 knobs: 500 random settings | denser Tone lowered ESR 7-13% on the old excitation; 500 random not compared with anything |
| Widths | 8. Add 4 only if it passes the gates on its own (see "Gates and published models") | DS-1A |
| Schedule | 3000 epochs x 27 steps, batch 32, crop 24000, lr 3e-4; train more than one seed if a gate fails | every DS-1 comparison |
| Optimizer | AdamW 1e-5 is still the default. Adam is the leading candidate: see "Optimizer and weight decay" | one pedal, one amp |
| Steps, width 4 | Train each width on its own and merge if the joint model's narrow width fails | DS-1A |
| Before release | strict, level and burst gates on every width, and output peak against the circuit above the training peak | the gates do not compare with the circuit |

The runs here used `make_playing_mix.py` (seed 1), which is not in this repository. **Since 2026-12-28 both excitation
choices are the defaults of `prepare_excitation.py`:** the source clip is placed at the top chirp level (the input peak),
and without `--sweep-file` it synthesizes playing-style material (`make_playing_source.py`), with the per-second loudness
and crest of `examples/synthetic-sweep.wav`. That generator reproduces the "playing-style material, synthetic sweep's
level mix" clip of the ablations. `--sweep-peak-frac 1.3` gives the earlier source level.

### The playing-style file against the built synthetic sweep

**Source level, content and the added material all matter.** In the built synthetic-sweep excitation the sweep itself is
scaled to 0.46 V peak (`sweep_peak`); only the added material reaches 3 V. Compare like with like (both built, or both
raw): see the ablations below. The test signal is itself synthesized playing, which may favour playing-style training.

DS-1, 45 settings, width 8, mean ESR on unseen settings with a test signal no model trained on
(`playing_v2.wav`):

| Trained on | 1 V input | 3 V | 6 V |
|---|---|---|---|
| Synthetic sweep built to 3 V, sweep at 0.46 V (two seeds) | 0.099-0.132 | 0.189-0.194 | 0.242-0.244 |
| The same, all doubled (6 V) | 0.094 | 0.130 | 0.173 |
| T3K sweep, 3 V (one-off benchmark, not shipped) | 0.019 | 0.044 | 0.160 |
| Playing-style file, 3 V (two seeds) | 0.020 | 0.040-0.043 | 0.098-0.133 |
| Plain synthetic sweep, 3 V | 0.048 | 0.077 | 0.158 |

The playing-style file uses no T3K audio, only a count of how many one-second blocks fall at each loudness and crest
factor. It changed the level mix and the type of material together, so their separate effects are unknown. Median
crest 14.9 dB (T3K 14.8, synthetic sweep 16.0); spectral centre 456 Hz (331, 2235). Not yet tried on an amp, or with
`prepare_excitation.py`'s bursts and held levels added.

### Ablations (DS-1, one seed each, 2026-12-27)

| Excitation | 1 V | 3 V | 6 V |
|---|---|---|---|
| Playing-style material, synthetic sweep's level mix, raw, 3 V | 0.022 | 0.032 | 0.088 |
| Playing-style file (reference level mix), raw, 3 V | 0.020 | 0.040-0.043 | 0.098-0.133 |
| Playing-style file with additions, source at 3 V | 0.039 | 0.059 | 0.093 |
| Synthetic sweep material, reference level mix, raw, 3 V | 0.034 | 0.078 | 0.342 |
| Playing-style file with additions, source at 0.46 V | 0.073 | 0.181 | 0.258 |
| Synthetic sweep with additions, source at 3 V | 0.086 | 0.136 | 0.200 |
| Synthetic sweep with additions, source at 0.46 V (two seeds) | 0.099-0.132 | 0.189-0.194 | 0.242-0.244 |

Three seeds each of the two "with additions, source at 3 V" rows (2026-12-28, ESR at 1 / 3 / 6 V): playing-style
0.039 / 0.059 / 0.093, 0.030 / 0.051 / 0.081 and 0.025 / 0.048 / 0.076; synthetic sweep 0.086 / 0.136 / 0.200,
0.081 / 0.115 / 0.145 and 0.070 / 0.110 / 0.150. The two ranges do not overlap at any level, so the gain from
playing-style material here is not a seed effect. The table above shows the first seed.

At 3 V input, comparing like with like: raising the source from 0.46 V to 3 V gained 1.4x with the synthetic sweep
(0.19 to 0.136) and 3x with playing-style material (0.181 to 0.059); playing-style material gained about 2x over the
sweep (raw 0.077 to 0.040, built 0.136 to 0.059); the additions cost 1.5x to 1.8x (raw to built: 0.040 to 0.059,
0.077 to 0.136). The reference level mix does not matter (the old mix did no worse). The additions are needed for the
burst probe.

### Why the additions cost accuracy: training steps and width (DS-1, one seed each, 2026-12-28)

Split scoring of the excitation at unseen settings: the added material is harder to model (ESR 0.113 against 0.042 on
the playing part, for a model trained with it) and training on it matters (0.36 for a model trained without it).

| Same data (playing-style with additions, 3 V) | 1 V | 3 V | 6 V |
|---|---|---|---|
| width 8, 27 steps per epoch (baseline) | 0.039 | 0.059 | 0.093 |
| width 8, 46 steps per epoch | 0.026 | 0.044 | 0.072 |
| width 16, 27 steps per epoch | 0.018 | 0.032 | 0.057 |

Both help. The additions take 41% of the file, and 1.7x the steps (the same playing time seen as without them) recovers
most of their cost at 3 V (raw file: 0.040). Width 16 helps more, so width 8 is also short of capacity on this data.
Neither model has been through the gates, and width 16 costs more to run in a host.

### Second pedal: Ibanez TS-9 (width 8, two seeds each, 2026-12-28)

| Excitation (all with additions, 3 V) | 1 V | 3 V | 6 V |
|---|---|---|---|
| Default build (synthetic sweep, source at 1.95 V) | 0.012 | 0.016 | 0.033 |
| Synthetic sweep, source at 3 V | 0.015 | 0.019 | 0.038 |
| Playing-style, source at 3 V | 0.017 | 0.020 | 0.035 |

Second seeds (1 / 3 / 6 V): default 0.011 / 0.012 / 0.021, source at 3 V 0.023 / 0.021 / 0.029, playing-style
0.028 / 0.022 / 0.026. Across both seeds the default build is as good or better at every level.

**The DS-1 gains did not carry over.** Neither raising the source nor playing-style material helped; the default build
was at least as good on both seeds. Seed-to-seed spread is about as large as the differences between the two alternatives. The TS-9
differs from the DS-1 in that its default build already puts the source at 1.95 V (DS-1: 0.46 V) and it is much easier
to model. So the recommendations above are established for the DS-1 (and, for content, partly for the Twin), not as a
general default.

### Level

1. Train at a 3 V peak. Do not go lower because a circuit distorts early.
2. Do not raise it to reach distortion at quiet knob settings. Report the settings that stay clean.
3. Record the peak with the model.

Above the training peak the playing-style model degrades without running away: across 20 settings its peak stayed
within 1.3x of the circuit's up to 6 V, and 2.5x at 10 V (mean ESR 0.021 at 1 V, 0.045 at 3 V, 0.15 at 6 V, 0.33 at
10 V). Older published DS-1 models do run away above theirs:

| Model (training peak) | Input | Model peak | Circuit peak |
|---|---|---|---|
| July, ngspice (0.97 V) | 1.5 V / 3 V | 12.6 V / 232 V | 0.48 V / 0.92 V |
| September V5, LiveSPICE (0.17 V) | 1 V | 1.37 V | 0.18 V |

`acm` repeats of both runs fail the same way, so the cause is the low peak, not the backend. September V5 is already
inaccurate at 0.5 V (ESR 0.18, against 0.034 at its training peak). Its peak came from the old sizing rule (twice the
worst onset).

### `acm` reproduces the older runs

ESR against an `acm` render, unseen settings: July published 0.011-0.013, `acm` repeat 0.012-0.013 (0.17-1 V);
September published 0.034, repeat 0.024 (0.17 V). The reference favours the repeats. Schedules could not be matched
exactly.

### Amp: Twin Reverb (500 settings, width 8; 2026-12-28)

Mean ESR on `playing_v2.wav` against circuit renders, settings not trained on:

| Trained on | 0.5 V | 1 V |
|---|---|---|
| Synthetic sweep build at 10 V | 0.066 | 0.077 |
| The same scaled to 3 V | 0.075 | 0.084 |
| Playing-style file, raw, 3 V | 0.039 | 0.042 |

At 3 V and 6 V input: build at 10 V 0.099 / 0.108, at 3 V 0.105 / 0.122, playing-style 0.062 / 0.095. A second seed of
the 3 V build gave 0.071, 0.082, 0.101, 0.113 (0.5 to 6 V), within 8% of the first, so the playing-style gain (about
2x at low level) is well outside the seed spread of the baseline. The playing-style model has one seed.

With held levels and gated bursts added (both at 3 V, one seed each):

| Trained on | 0.5 V | 1 V | 3 V | 6 V |
|---|---|---|---|---|
| Synthetic sweep with additions | 0.065 | 0.067 | 0.080 | 0.093 |
| Playing-style with additions | 0.039 | 0.045 | 0.064 | 0.084 |

Unlike the DS-1, the additions cost the playing-style model almost nothing here and improved the synthetic sweep.
Playing-style material stays ahead (1.7x at 0.5 V, 1.25x at 3 V). Both pass the strict, level and burst gates (2026-12-28; worst strict peak 0.86 playing-style, 0.84 synthetic). The circuit copy used (speaker voice-coil inductance removed)
had not been re-settled or re-tuned, so all three datasets were rendered with default solver settings from a cold start.

### Gates and published models

**Tier bug, fixed 2026-12-27 (`core_infer.tier_sizes`, not yet committed).** On the core engine the strict, level and
burst gates passed the channel counts printed by `render_parametric` (4, 8) as `--size`, which is a ratio from 0 to 1,
so every tier rendered as the widest one. Narrow tiers gated on the core before this fix were never tested.

Re-running the gates on the 48 current multi-width bundles: strict 12 pass, 15 fail in a narrower tier only, 21 fail in
the widest tier; level 38 / 7 / 3; burst 14 / 14 / 20. Widest-tier failures are not explained by the bug, and the
manifests do not show that those bundles ever passed. Severity ranges from 1.01 to runaway.

DS-1A with the recommended excitation: width 8 passes all three gates and stays within 1.4x of the circuit's peak at
10 V; width 4 fails the strict gate (3.2) and reaches 111x at 10 V.

Three more seeds (2026-12-28) passed all three gates at both widths. They differ above the training peak, where the
gates do not look: worst model/circuit peak ratio at 10 V was 1.2x / 1.6x (seed 2, width 8 / width 4), 1.1x / 32x
(seed 3) and 3.5x / 1.7x (seed 4). Runaway on this pedal varies with the seed. Seed 2 was published as
`pedals/boss-ds-1a` (mean ESR at 3 V: 0.058 / 0.141); seed 3 was more accurate (0.044 / 0.102).

### DS-1A at 46 steps, widths trained separately

Raising the schedule from 27 to 46 steps per epoch and training width 8 alone: four seeds pass all gates, ESR against
the circuit at 3 V 0.035 to 0.048, peak at 10 V 1.1x to 2.1x. Width 4 alone (AdamW) passes all gates on four seeds but
reaches 5x to 59x at 10 V; with Adam at the same decay it stays at 1.3x to 2.3x (below). The published DS-1A
(`2026-12-28_776bbadf-d`) is width 8 seed 3 (AdamW) merged with width 4 seed 3 (Adam): ESR at 1 / 3 / 6 V 0.022 / 0.035 /
0.073 (width 8) and 0.044 / 0.074 / 0.122 (width 4). Each merged width renders identically to its source model.

## Optimizer and weight decay (2026-12-28)

Prompted by a public forum report that a few more epochs with Adam instead of AdamW, at the same weight decay, removed
output bursts from one parametric model. Adam adds the decay to the gradient, where it is rescaled with it, so weights
the data barely touches are pulled much harder than under AdamW. AdamW at 1e-5 over our schedules shrinks weights by
about 0.01%: effectively none.

`param_train.py` and `pnam-train` now take `--optimizer adamw|adam` and `--weight-decay` (defaults unchanged), and
`run_pipeline.py` passes them through.

### DS-1A, width 4, trained from scratch (four seeds; only the optimizer differs, decay 1e-5)

Peak of the model against the circuit at a 10 V input (trained to 3 V), and ESR against the circuit at 3 V:

| Seed | 10 V peak: AdamW | Adam | ESR at 3 V: AdamW | Adam |
|---|---|---|---|---|
| 1 | 28x | 1.6x | 0.100 | 0.126 |
| 2 | 58.7x | 1.7x | 0.112 | 0.104 |
| 3 | 31.9x | 1.3x | 0.103 | 0.074 |
| 4 | 5.3x | 2.3x | 0.092 | 0.088 |

Adam removes most of the overshoot above the trained level on all four seeds, at the same average accuracy. Three Adam
seeds pass the strict, level and burst gates; seed 2 misses the strict gate marginally (peak 1.003).

### Fine-tunes of a published high-gain amp whose narrow width bursts ("amp A")

200 epochs from the published model. Worst burst peak (limit 2.0) at the trained input level and at 1.25 times it:

| Recipe | ESR, width 4 / 8 | Trained level | 1.25x | Gates |
|---|---|---|---|---|
| Original model | 0.031 / 0.011 | 136 | - | burst fails |
| AdamW 1e-5, lr 5e-4 | 0.029 / 0.011 | 101 | 162 | burst fails |
| Adam 1e-5, lr 5e-4 | 0.029 / 0.011 | 16 | 32 | burst fails |
| **Adam 1e-4, lr 5e-4** | 0.032 / 0.012 | **1.03** | **1.14** | strict, level, burst pass |
| Adam 1e-3, lr 5e-4 | 0.051 / 0.025 | 1.24 | 1.33 | strict, burst pass |
| AdamW 0.3, lr 3e-5 | 0.033 / 0.011 | 59 | - | burst fails |
| AdamW 1, lr 3e-5 | 0.045 / 0.015 | 9.5 | - | burst fails |
| AdamW 1, slower schedule, epoch 200 | 0.060 / 0.025 | 1.14 | 3.7 | strict, burst pass |
| the above, then 200 epochs at AdamW 1e-5 | 0.042 / 0.015 | 1.07 | 2.24 | strict, level, burst pass |
| AdamW 0.5, slower schedule, epoch 200 | 0.040 / 0.014 | 11.2 | 30 | burst fails |

- Adam needed both a high enough learning rate (at 3e-5 it did little) and more decay than our default.
- With AdamW, only very heavy decay removed the bursts, at a large accuracy cost. Turning the decay back down
  afterwards recovered much of the accuracy and the bursts did not return.
- Training the decay-1 run longer brought small strict-gate failures (peaks 1.01 to 1.33) from epoch 400.
- One seed per recipe.

The same Adam recipe (1e-4, lr 5e-4, 200 epochs) on two more amps that fail the strict gate:

| Amp | Strict gate, worst peak (limit 1.0) | Burst probe | ESR, width 4 / 8 |
|---|---|---|---|
| B original | 1.48 | fails (2.02) | 0.041 / 0.033 |
| B after | 1.21, still fails | passes, nothing above 1.17 at 1.25x | 0.033 / 0.029 |
| C original | 1.20 | passes | 0.046 / 0.018 |
| C after | width 4 1.49, worse; width 8 passes (0.90) | passes | 0.049 / 0.021 |

The level gate passes on amp B's fine-tune and fails on amp C both before and after. So the recipe carries over for bursts,
not for the strict gate.

**The ESR in the two tables above is on held-out windows, and it is not the whole story.** Scored the usual way (mean ESR
over the trained settings, whole file, as in a published manifest) every fine-tune is worse than the model it started from:

| Amp | Width 4: before / after | Width 8: before / after |
|---|---|---|
| A | 0.030 / 0.033 | 0.009 / 0.010 |
| B | 0.017 / 0.020 | 0.008 / 0.012 |
| C | 0.021 / 0.026 | 0.007 / 0.009 |

Against the circuit on signals neither model trained on, amp B's fine-tune is within 10% of the original's ESR at playing
levels and about 14% lower at and above the trained peak, where its width 4 peak falls from 2.2x the circuit's to 1.3x
(9x to 1.3x at 1.25 times the trained peak).

### DS-1A width 4: Adam at decay 1e-4 from scratch, and levels above training

| Seed | Validation ESR: Adam 1e-5 | Adam 1e-4 | Gates at 1e-4 |
|---|---|---|---|
| 1 | 0.080 | 0.083 | pass |
| 2 | 0.059 | 0.062 | pass |
| 3 | 0.036 | 0.053 | pass |
| 4 | 0.056 | 0.071 | pass |

More decay passes the gates on every seed and costs accuracy on every seed.

Model peak against the circuit at the trained level (3 V) and above, AdamW / Adam at 1e-5, playing clip, 20 settings:

| Seed | 3 V | +3 dB | +6 dB |
|---|---|---|---|
| 1 | 1.07x / 1.11x | 1.21x / 1.10x | 1.74x / 1.19x |
| 2 | 1.08x / 1.08x | 1.07x / 1.18x | 5.60x / 1.36x |
| 3 | 1.03x / 1.03x | 1.08x / 1.07x | 1.49x / 1.14x |
| 4 | 1.02x / 1.01x | 1.07x / 1.07x | 1.14x / 1.09x |

The large ratios in the four-seed table above appear only far above the training level (10 V).

### 1000-epoch fine-tunes at lr 3e-5

| Model | ESR, width 4 / 8 | Worst burst peak at 200, then 1000 epochs (limit 2.0) |
|---|---|---|
| A, AdamW | 0.030 / 0.011 | 137, 152 |
| A, Adam | 0.030 / 0.011 | 89, 55 |
| B, AdamW | 0.039 / 0.031 | 1.94, 1.97 |
| B, Adam | 0.039 / 0.031 | 1.90, 1.90 |

Decay 1e-5. More epochs do not replace the higher learning rate and decay: amp A still bursts.

## Learning-rate schedule of `pnam-train` (2026-12-28)

DS-1, width 8, 3000 epochs x 27 steps, lr 3e-4; ESR after the last epoch:

| Seed | Cosine to zero | Exponential, 0.993 per epoch |
|---|---|---|
| 1 | 0.035 | 0.688 |
| 2 | 0.028 | 0.601 |
| 3 | 0.023 | 0.537 |

At 0.993 the rate is nearly zero by epoch 500. The pipeline's default recipe (`2026-12`: 800 epochs, lr 1e-3, 0.99426) was
not affected: it reaches 1e-5 at epoch 800. `run_pipeline.py` now derives the decay from the epoch count, so the rate
reaches 1/100 of `--lr` at the last epoch (0.99426 at 800), unless `--lr-gamma` is set; `--recipe legacy` keeps 0.993.
Exponential decay to 1/100 has not been compared with cosine.

### Per-knob ESR

`train_report.py` now prints ESR for each value of each knob. On the DS-1A it shows the error concentrated at maximum
distortion (width 8 median 0.041 there, about 0.012 to 0.014 up to 0.7).

## 1. The question

Training data is rendered from one excitation, scaled to a fixed input peak. The fixed
3.0 V peak used for DS-1 and the JCM900 dataset was never checked against the circuits.
Two things can go wrong:

- **Too low:** the sweep never reaches the saturation knee, so the model never learns the
  bend.
- **Too high:** most of the sweep sits at the output rail, which carries little information
  about the knee.

The working rule under test:

    input peak = clamp(k x worst-corner onset, floor, ceiling)

k, floor and ceiling are recorded in the dataset config. The ceiling should come from the
rail, not from a fixed number. The output peak of a dataset must not be used, because
dataset outputs are normalised after rendering.

## 2. Onset measurement

`prepare_excitation.py --backend acm --emit-onsets` measures onset per corner, using the
synthetic sweep (`examples/synthetic-sweep.wav`). Onset is the input level at which the
output reaches 95% of its saturated level (method `knee+sat95`).

**Corner rules used by the onset sampler** (`sample_onsets2.py`, `sample_shard.py`):

- Three levels per knob (0.15, 0.575, 1.0), except where a knob's range is set otherwise.
- Tone-stack controls are held at their default. The match is by control id on
  `treble`, `bass` and `mid` (this includes `hi_mid`, `lo_mid`, `middle` and the
  channel-prefixed variants). Presence is not a tone-stack control and is varied.
- Up to 3 free knobs: full grid (27 corners at 3 knobs).
- More than 3 free knobs: no full binary hypercube, plus 24 interior grid points. The
  hypercube was dropped because it grows as 2^n: 512 corners at 9 knobs and refused at 11.
- Only the channel being trained is measured. For multi-channel amps this means one
  channel's knobs and switch positions.

**Measurement limit:** onset values sit on a coarse geometric ladder
(0.005, 0.008, 0.021, 0.033, 0.053, 0.085, 0.137, 0.353 V). Adjacent steps differ by a
factor of about 1.6 to 2.5, so each onset is only good to about one step. Several
circuits share the value 0.353 V because it is the top of the ladder for their sweep.

**Renderer parity:** the `acm_run` builds on the Mac Studio, OptiPlex and blackbox were all
built from commit 75ab792 of `audio-circuit-modeler`. On the same DS-1 test clip and knob
settings, each matches this machine's output within float32 rounding: ESR 0.0 on the OptiPlex
and blackbox, and about 4e-20 on the Mac Studio after it was rebuilt from that commit. The
Studio's earlier renderer build (`aud7_acm`) was not the same code and gave ESR 0.22, so it was
not used.

### 2.1 Results: 12 circuits, randomly drawn

Drawn at random (seed 1) from the 643 version-3 circuits on `origin/main` of
`parametric-devices`. All 643 non-archive circuit files on origin are version 3.

| Circuit | Free knobs | Corners | Onset min (V) | Onset max (V) | Notes |
|---|---|---|---|---|---|
| Maxon OD-880 | 3 | 3 | 0.137 | 0.567 | first pass |
| Orange Graphic MkII | 16 | 16 | 0.008 | 0.567 | first pass |
| Fender Tweed Deluxe 5D3 | 27 | 27 | 0.021 | 1.46 | first pass |
| GGG BSIAB2 | 27 | 27 | 0.008 | 0.137 | first pass |
| Duke of Tone (Boost) | 16 | 16 | 0.353 | 6.03 | first pass |
| Boss CS-2 | 9 | 9 | 0.033 | 0.033 | one value across all corners |
| Matchless Lightning 15 | 16 | 16 | 0.005 | 3.76 | first pass |
| Electro-Harmonix Big Muff Pi Russian | 27 | 27 | 0.22 | 0.353 | first pass |
| Gallien-Krueger 800RB | 5 | 37 | 0.013 | 6.03 | corrected sampler, shard (Studio) |
| Dumble OTS-183 | 8 | 43 | 0.033 | 9.68 | corrected sampler, shard (Studio) |
| EHX Soul Food | 2 | 9 | 0.91 | 3.76 | corrected sampler, shard (OptiPlex); first pass failed on a parameter-name bug |
| Fender Brownface Super 6G4-A | 5 | 37 | 0.085 | 3.76 | corrected sampler, shard (blackbox) |

Caveats:

- The first eight circuits used the earlier sampler. It did not hold the tone-stack
  controls fixed and used a different corner rule for circuits with four or more knobs.
  The last four circuits used the current rule. The two groups are not directly comparable.
- Three circuits in the original draw were skipped because they had more than five
  controls. They were measured in the corrected run.
- Results were produced on different workers. Each worker's renderer matches (section 2).

### 2.2 JCM900 (Marshall JCM900 2100 Full, trained channel)

Measured on the imported version 3 file of the training run's schematic (checksum
`4a4493a0`). Four knobs varied over 0.1 to 1.0 (Preamp Volume, Gain Sensitivity, Master
Volume B, Presence). Fixed as in training: Power Mode 0, Master Select 1, Master Volume A
0.5. Tone-stack knobs at default.

- Worst-corner onset: 0.353 V (the all-minimum corner). Lowest: 0.005 V.
- Rail (input at which a corner's output reaches 99% of its own ceiling, `rail_v`, added
  2026-12-26): the worst corner needs 2.34 V; the lowest is 0.005 V. The earlier figure of
  "about 1 V" measured the output fraction at 1 V, which is a weaker test. Corrected here.
- 3 V is 8.5x the worst onset and about 1.3x the worst-corner rail. So 3 V is above the rail
  for every corner, but only just for the worst one.

The training's 3.0 V peak is therefore high for most corners but not extreme. Whether it hurts
the model is what the DS-1 comparison in section 3 is for.

Caveat: the renderer used for the measurement is build 75ab792. The training recorded its
renderer only as "libacm unknown", so the two may not be identical.

### 2.3 Rail measurement (2026-12-26)

Rail = lowest input at which a corner's output reaches 99% of its own ceiling. Measured on the
Mac Studio with build 75ab792 and the current `scaffold_checks.py` (adds `rail_v`). These runs
use the tone-stack hold, so corner counts differ from section 2.1 (some circuits have fewer free
knobs now).

| Circuit | Corners | Onset range (V) | Rail range (V) | Notes |
|---|---|---|---|---|
| Boss CS-2 | 27 | 0.033 | 0.22 | one value across corners |
| GGG BSIAB2 | 27 | 0.008 to 0.14 | 0.085 to 1.46 | |
| Maxon OD-880 | 9 | 0.14 to 0.57 | 0.22 to 0.91 | |
| Orange Graphic MkII | 9 | 0.021 to 0.57 | 0.053 to 1.46 | |
| Fender Tweed Deluxe 5D3 | 27 | 0.021 to 1.46 | 0.053 to 3.76 | |
| Matchless Lightning 15 | 9 | 0.008 to 1.46 | 0.14 to 15.5 | |
| Big Muff Pi Russian | 27 | 0.22 to 0.35 | 1.46 to 6.03 | |
| Duke of Tone (Boost) | 35 | 0.35 to 6.03 | 1.46 to 15.5 | |
| EHX Soul Food | 9 | 0.91 to 3.76 | 24.9 | |
| Gallien-Krueger 800RB | 37 | 0.013 to 6.03 | 0.021 to 40 | some rails at the sweep top |
| Dumble OTS-183 | 43 | 0.033 to 9.68 | 0.57 to 40 | some rails at the sweep top |
| Fender Brownface | 37 | 0.085 to 3.76 | 0.22 to 40 | some rails at the sweep top |
| JCM900 (trained channel) | 49 | 0.005 to 0.35 | 0.005 to 2.34 | |

Rails at 40 V are the sweep's top, so those corners never reached 99% of their ceiling within
the sweep. They are unresolved, not measurements.

**Decision (2026-12-26): rail cap = 4 V peak** (`RAIL_CAP_V` in `scaffold_checks.py`). A rail
above 4 V is not recorded; the corner gets `rail_unresolved: true`. Reason: 4 V is above every
rail that resolved within the sweep at or below 3.8 V, and above our 3 V training peak. Applied to
the existing measurements, the cap flags 53 corners: Duke of Tone 18 of 35, Dumble 9 of 43,
Soul Food 9 of 9, Brownface 9 of 37, Big Muff 3 of 27, Gallien 3 of 37, Matchless 2 of 9.
The JCM900 is unaffected (worst rail 2.34 V). Flagged corners use the cap as their peak, and
the dataset config records the flag.

## 3. DS-1 margin experiment

Every run in this section used the synthetic sweep, which later proved much weaker than a playing-style excitation
(see the recommended configuration above). Its comparisons of peak, grid and width hold only for that excitation.

Question: does a lower input peak, closer to the worst onset, give a better model than the
current margin?

| Dataset | Input peak | Margin over worst onset | Status | Width-8 result |
|---|---|---|---|---|
| 3.0 V grid (45 points) | 3.0 V | 8.5x | trained | val ESR 0.085, per-combination mean 0.036 |
| 0.71 V grid (45 points) | 0.71 V | 2x | generated and combined on the Mac Studio; trained on the OptiPlex 7010 | val ESR 0.031 on its own split; not comparable with 0.085 (see 3.1) |
| 0.17 V grid (45 points) | 0.17 V | about 0.5x | generated on the Mac Studio and this machine (they match) | not trained |

- The 0.71 V grid uses the same grid as the 3 V dataset and was rendered by the same
  generator code (copied to the Studio). It is on the Mac Studio at
  `~/work/tmp/quiet017_gen/ws071/dataset`.
- The old DS-1 model that scored about 0.02 at the lite level was trained at about 2x onset.
  That run differs in circuit version, tone range, oversample and backend, so the margin
  cannot be attributed on that evidence alone.

Other DS-1 results so far:

- **fp32 vs fp16 at width 8:** val ESR 0.096 (fp32) vs 0.085 (fp16). Per-combination mean
  0.040 vs 0.036. Single seed each. fp16 is not the cause of the gap to the old models.
- **Dataset of 50 distinct settings (`cmp50`, width 8):** val ESR 0.1196. Worse than the
  45-point baseline. Not a like-for-like comparison: it is a different grid and sample.
- **Sampler fix:** `gen_dataset_from_schx.py` random sampling was producing duplicate
  settings, which broke the audio-duplicate guard at combine. The sampler now guarantees
  distinct settings. Tests pass. The change is uncommitted.

### 3.1 Scoring checks and what they show (2026-12-26)

These checks were run to test whether the DS-1 comparison could be scored fairly. The earlier
shared-test and sanity numbers are included here because they share the same method.

- **Pipeline is consistent.** On a trained setting (Dist 0.6, Tone 0.5), the 3 V model
  reproduces its stored training target on the first 10 s with ESR 0.024 (correlation 0.988).
  The ACM render reproduces the stored target with ESR 0.010 (correlation 0.995). The stored
  output is normalised: raw = stored / `output_scale` (2.4106 for 3 V; the stored peak 0.9 is
  the raw peak 0.373 times that factor).
- **Coverage of the training excitation.** `excitation.wav` (322 s) is quiet for 0 to 210 s
  (window peaks 0.14 to 0.46 V, RMS 0.01 to 0.06) and at a 3 V peak for 210 to 322 s (RMS 1.2 to
  1.7 V). The DS-1 dataset uses the whole file. About one third of the training input is loud.
- **Window by window, trained setting, against the stored target** (not re-checked after the
  2026-12-27 scoring fix):

  | Window | 3 V model ESR | 0.71 V model ESR |
  |---|---|---|
  | 0 to 180 s (quiet) | 0.02 to 0.07 | 0.02 to 0.16 |
  | 210 to 300 s (loud, 3 V peak) | 0.05 to 0.14 | 1.2 to 21 |

  The 0.71 V model's loud-section errors are expected: it never saw input above 0.71 V.
- **Held-out knob settings (corrected 2026-12-27).** Earlier scores here (0.059 quiet, 0.367
  loud) were wrong: the scoring applied the 18 Hz high-pass to the model output a second time
  (the dataset targets already carry it, via `capture_chain`), which mostly damages the loud
  section's low-frequency chirps. The correct reference is `capture_chain(ACM render)`, with 5 s
  of run-up before a cut window, and no filter on the model output; it reproduces a stored dataset
  row with ESR 0.000000. Mean ESR over Dist {0.225, 0.525, 0.85} x Tone {0.1, 0.35, 0.6, 0.9},
  settings none of the four models trained on:

  | Model | Quiet (0.14 V) | Loud scaled to 1.41 V | Loud (3 V) |
  |---|---|---|---|
  | 1.41 V, 45 settings, width 8 | 0.030 | 0.105 | 0.467 |
  | 3 V, 45 settings, width 8 | 0.032 | 0.101 | 0.109 |
  | 3 V, 81 settings, width 8 | 0.028 | 0.093 | 0.101 |
  | 3 V, 45 settings, width 16 | 0.018 | 0.075 | 0.080 |

- **What this shows.** Inside its range, 1.41 V is no better than 3 V; above its range it is much
  worse. The denser Tone grid helps a little (about 7 to 13 percent). Width 16 helps more (about
  25 to 40 percent; its best validation ESR is 0.045 against 0.085 on the same data).
- **Input convention.** `docs/ACMOD_FORMAT.md` defines `v0dbfs` as the volts that make a
  full-scale sample: default 1.0 V, set per file. A tube stage with a larger output sets its
  own value. It is a scale convention, not an input limit. The circuit accepts larger input, and
  DS-1 was trained at 3 V, above that default.
- **Implication for the level rule.** Nothing here supports training below 3 V for this pedal.
  The corrected scores also withdraw the earlier conclusion that unseen knob settings on loud
  input are the main gap.

## 4. Gates

- **JCM900 (`jcm900_lr3e4`, width 8, best checkpoint, val ESR 0.0520):** strict runaway gate
  PASS on both film reference clips. Limiter off, ceiling 1.0. Worst raw peak 0.955.
  Level gate and burst probe not run.
- **DS-1 (`ds1_sched3e4`):** strict gate, burst probe and level gate PASS. Export gate not run.
  Metadata still has placeholder loudness (-18 dB) and no `input_level_dbu`; `set_loudness.py`
  is required before any release.

## 5. Other things to know

- **Current published JCM900 release** (`parametric-nam-models`, run 2026-12-15,
  `master-b-pm0`) has full ESR 0.0224 and is marked CURRENT. The new JCM900 run (val
  ESR 0.052) is not comparable: different dataset and validation split. It has not been
  published.
- **iCloud copy:** the best-checkpoint JCM900 model is at
  `iCloud Drive/Downloads/jcm900_lr3e4_best.param.nam` on the Mac Studio (checksum
  verified).
- **T3K sweep:** `T3K-sweep-v3.wav` is not used to train any model we ship. It was used on 2026-12-27 for one
  approved benchmark, for summary level statistics, and to repeat two older runs that had been trained on it; the
  audio copies and datasets made for those runs were then deleted.
- **Level-policy data gaps:** the rail is measured only at 1 V in the JCM900 probe. The
  rule needs each corner's own ceiling-reaching level, using the worst corner.

## 6. Next steps

1. Done: DS-1A published (seed 2, both widths), replacing September V5.
2. Finish: Twin with additions, Twin built sweep at 3 V, TS-9 (three excitations), DS-1 built sweep at 3 V.
3. If they agree with the DS-1, change the defaults: source at the input peak, a playing-style source in the repository.
4. Commit the tier-size fix, then decide what to do about the published bundles that fail (retrain, drop the narrow
   width, or retire).
5. Decide whether the July DS-1 model, which runs away above digital full scale, stays listed as current.
