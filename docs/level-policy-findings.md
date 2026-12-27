# Level policy: findings so far (2026-12-26)

Status: working notes. Nothing here is a released rule yet. The level policy is still
being tested on DS-1; the JCM900 measurement is a single-model check.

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

## 3. DS-1 margin experiment (in progress)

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
- **T3K sweep:** `T3K-sweep-v3.wav` was removed from the `examples/` folders of the
  OptiPlex, blackbox and Mac Studio on 2026-12-26. No dataset in this document uses it.
  Older DS-1 models were trained on it, and they are not a basis for new comparisons.
- **Level-policy data gaps:** the rail is measured only at 1 V in the JCM900 probe. The
  rule needs each corner's own ceiling-reaching level, using the worst corner.

## 6. Next steps

1. Done: the 0.71 V model is trained (val ESR 0.031 on its own split).
2. Not done: a valid 0.71 V vs 3 V comparison. Score both on the same held-out settings and
   the same loud and quiet windows (section 3.1 method). The 0.71 V model cannot be judged on
   loud input.
2a. Test whether a denser Tone grid in the loud section closes the held-out gap (low Tone is
   worst). Only then choose k or a ceiling.
3. Compute the ceiling-reaching level per corner for the JCM900 and the 12 sampled circuits.
   Use these, together with onset, to set the rule's k, floor and ceiling.
4. Decide whether the JCM900 release should use a lower peak before it is published.
5. Publish the JCM900 model as a non-current run once the variant is confirmed.
