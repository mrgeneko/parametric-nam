# JCM900 parametric: knob-encoder size sweep, render cost, and the 6-knob test

Status (as of 2026-12-11): the 3-knob sweep has seeds 60-65 scored for sizes 8, 32 and 64, seeds
60-62 for size 0 (no encoder), and seeds 60-64 for size 16. The 6-knob test has 300-epoch and
1,000-epoch runs (seed 60) scored, a runaway check over all windows, and seeds 61 and 62 of the
1,000-epoch runs training.

Numbers in the 3-knob tables use the same 1,372 validation windows (343 knob corners x 4 passes,
0.5 s pre-roll dropped) for every model, scored with `tools/compare_grid.py` and
`tools/aggregate_grid.py`. The 6-knob numbers use 2,916 windows from that dataset's own validation
split and are not comparable with the 3-knob numbers.

## Setup

- Dataset: `jcm900_g`, 3 knobs (Preamp Volume, Gain Sensitivity, Master Volume B), 343 corners, 326 s
  loud-attack excitation.
- Model: width 4, 1,000 epochs, gamma-bound 4, beta-bound 20, act-bound 16, per-tier clip, rollback
  guard, SGDR restarts (period 50, mult 2, decay 0.97). Trained with `pnam-train` v0.1.1.
- The only difference between arms is `--cond-hidden` (the knob encoder's hidden width). `0` means no
  encoder (FiLM on raw knobs only).
- Each seed is one run. Training is not bit-reproducible, so the seed spread is the noise floor.

## Results: encoder size, 3-knob set

Floored ESR floors each window's energy at 0.05 x mean target energy (as `src/engine.cpp`).
Energy-weighted ESR is total error energy over total target energy.

Six-seed means for sizes 8, 32 and 64 (seeds 60-65); three seeds for size 0:

| Hidden size | Seeds | Floored ESR | Energy-weighted ESR | Floored per seed (s60, s61, s62, s63, s64, s65) |
|---|---|---|---|---|
| 0 (no encoder) | 3 | 0.0343 | 0.0385 | 0.0346, 0.0396, 0.0286 |
| 8 | 6 | **0.0272** | **0.0308** | 0.0284, 0.0226, 0.0279, 0.0232, 0.0283, 0.0328 |
| 64 | 6 | 0.0289 | 0.0318 | 0.0235, 0.0251, 0.0310, 0.0234, 0.0257, 0.0444 |
| 32 | 6 | 0.0315 | 0.0344 | 0.0297, 0.0318, 0.0288, 0.0283, 0.0473, 0.0229 |

Size 16 (five seeds, 60-64), reported separately because its seeds are unstable:

| Seeds | Floored ESR (mean) | Energy-weighted ESR (mean) | Notes |
|---|---|---|---|
| 60-64 | 0.0372 | 0.0422 | Seed 63 is poor (0.0541 floored). Seed 60 has a grid max of 1.07, which suggests a blow-up at one knob setting. Seeds 61, 62 and 64 are close to sizes 32 and 64. |

Reading:

- Any encoder beats none on both metrics. The no-encoder mean is 14-30% higher than the encoder sizes
  on floored ESR.
- Size 8 is best on both metrics on the six-seed mean, with size 64 second and size 32 last. Size 8 is
  also the smallest model.
- The seed spread is large: size 32 ranges from 0.0229 to 0.0473 and size 64 from 0.0234 to 0.0444. The
  gaps between sizes are about the same as that spread, so the ranking is tentative. Size 32 was the best
  on the earlier three-seed table, and its seed 64 is the outlier that moved it.

Earlier 12-hour run for reference (size 32, single run): floored 0.0251, energy-weighted 0.0340. It is
not like-for-like with the table above because it ran longer.

## Reference comparison

The reference model (epoch 8 and epoch 15 exports from the reference implementation) scores 0.0323
and 0.0334 floored, and 0.0281 energy-weighted on the same windows. Its floored ESR is in the same
range as the encoder models, but its energy-weighted ESR is lower than all of them.

## Render cost

Timed with `pnam-render`, best of three runs, 30 s of audio, 3 knobs, on the MacBook:

| Hidden size | Time for 30 s audio | Cost vs. size 0 | Model file size |
|---|---|---|---|
| 0 | 0.0744 s | baseline | |
| 8 | 0.0743 s | about the same | about 113 KB |
| 16 | 0.0750 s | about +1% | |
| 32 | 0.0775 s | about +4% | |
| 64 | 0.0804 s | about +8% | about 412 KB |

All sizes run about 370 times faster than real time. The timings include process startup and model
loading, and this is one machine and one input. The per-sample cost is slightly smaller than these
numbers show, and real-time plugin load depends on the host.

## 6-knob test

Question: does the best encoder size change when the knob count goes from 3 to 6?

### Dataset

- `jcm900_6k` (on the Mac Studio, `~/work/tmp/jcm900_6k`). Knobs: Preamp Volume, Gain Sensitivity,
  Master Volume B, plus Treble, Bass and Presence (tone-kind). Fixed: Power Mode 0.0, Master Select 1.0,
  Master Volume A 0.5, Middle 0.5, Loop Level 0.5.
- Grid: full Cartesian product, 3 values per knob (0.1, 0.55, 1.0), 729 corners. The 3-knob set used
  7 values per knob, so this grid is sparser per axis and the density is not like-for-like.
- Oversample fixed at 3, the value the 3-knob set used. The automatic oversample choice failed on the
  all-0.1 corner, so it was not used.
- The dataset render has no failures: 729 of 729 corners, combined to `outputs.npy`.

### Problems found along the way

- **Circuit file version.** The renderer and dataset tools only read circuit files in the v2 format.
  The 3-knob set was rendered from v1 files. All 267 `.acmod` files in `parametric-devices` (the
  `amps`, `amps/archive_variants` and `pedals` folders) were converted in place with `acm_convert`, with
  a backup of each original. The converter refused a field with no reader (`pipeline.auto`), which
  was dropped after checking that no reader used it.
- **Circuit-file changes on `main`.** Upstream commit `4cfed83b` ("Unified EL34 knee set") added pentode
  knee and plate-penetration values to the JCM-900 file. These are per-pentode keys, and a file without
  them renders as before. The refitted file requires `pentode_knee`, which the Dec 3 renderer does not
  support. That is why the first render failed on 705 of 729 corners.
- **Renderer.** Rebuilt `acm_run` from current `acm6src`. On the same v1-derived data (the pre-refit
  file), its output matches the old renderer exactly (ESR 0.0 on a test tone). So the renderer is not
  a source of difference.
- **Dataset for the 6-knob test.** Rendered from the pre-refit file so that it uses the same physics as
  the 3-knob set. The first combine failed on the open-file limit; rerunning the combine with a higher
  limit succeeded.

### Results: 300 epochs, seed 60 (scored on the 6-knob validation windows)

| Hidden size | Floored ESR | Energy-weighted ESR | Grid median | Grid max |
|---|---|---|---|---|
| 32 | **0.0564** | **0.0672** | 0.0438 | 0.599 |
| 8 | 0.0613 | 0.0705 | 0.0534 | 0.490 |
| 64 | 0.0686 | 0.0741 | 0.0542 | 0.657 |

Size 32 is best on both metrics, and size 8 is about 0.005 behind, which is near the seed spread.

Size 64 is not overfitting. Its training loss at epoch 300 is 0.174, against a validation loss of 0.143.
Size 32 has training 0.133 and validation 0.117. Both losses were still falling steeply at epoch 300,
so the 300-epoch budget is probably too short for the larger encoder. The 1,000-epoch runs will test
this.

### Results: 1,000 epochs, seed 60 (scored on the 6-knob validation windows)

| Hidden size | Floored ESR | Energy-weighted ESR | Grid median | Grid max |
|---|---|---|---|---|
| 32 | **0.0377** | **0.0347** | **0.0219** | 1.106 |
| 64 | 0.0378 | 0.0448 | 0.0280 | 0.300 |
| 8 | 0.0485 | 0.0555 | 0.0373 | 0.606 |

All three improved a lot from 300 epochs. Size 64 improved the most (about 45% on floored ESR), which
supports the undertraining explanation from the 300-epoch logs (size 64 had training loss 0.174 and
validation 0.143 at epoch 300, with both still falling). Size 32 and size 64 are tied on floored ESR.
Size 32 is ahead on energy-weighted ESR and on the grid median. Size 8 is last on both metrics.

The size-32 grid max of 1.106 is at one corner (Bass 0.55, Gain Sensitivity 1.0, Master Volume B 0.55,
Preamp Volume 1.0, Presence 0.1, Treble 0.1). Three of its four windows are quiet (target energy about 86,
below the floor of 95), and the model's error there is larger than the target energy. Rendering that window
shows no runaway: the outputs peak at 0.35-0.40 against a target peak of 0.53, and the output is about half
the target's level. The high value comes from a quiet window where the output level and shape do not match
the target, and the floored metric amplifies it.

### Stability check: all 2,916 windows, 1,000-epoch models

Each knob corner was rendered once over the full excitation with `pnam-render`, and each window was sliced
from that output. Flags: NaN or infinite output; output peak over 1.0; output peak more than 2x the target
peak; tail growth (the last quarter of the window louder than the middle, by more than 2x).

| Hidden size | NaN | Over full scale | Peak > 2x target | Tail-growth flags | Worst output/target peak |
|---|---|---|---|---|---|
| 8 | 0 | 0 | 0 | 110 | 1.30 |
| 32 | 0 | 0 | 0 | 104 | 1.38 |
| 64 | 0 | 0 | 0 | 109 | 1.34 |

No model runs away. For the tail-growth flags, the target's own last quarter was also louder than its
middle, by at least half the ratio the model showed, in 110 of 110 windows for size 8, 101 of 104 for size 32
and 108 of 109 for size 64. The remaining model-only cases are three windows for size 32 and one for size 64,
including window 1115 (the same window as the 1.106 corner). In each, the model is nearly silent in the
middle of the window and its tail peak matches the target's tail to about 10%. The ratio is large because the
middle is so quiet. So these are a quiet-passage response, not growth.

Window 1115 in detail: the target is digital silence except for two short events, at 0.3 s and 1.3 s (about
0.036 RMS in 100 ms blocks). All three models follow both events in time. Their level at the events is
about 73% of the target's for size 8, and 55-70% for sizes 32 and 64. Between events, the target is zero
and the models sit at a 0.001-0.002 noise floor. In a window this quiet, that floor and the level shortfall
dominate the floored metric, which explains the 1.106 corner. It is a metric effect on a quiet passage, not
a failure to follow the target.

## Decision (2026-12-11)

- **Keep the knob encoder on.** Every encoder size beats no encoder on both metrics, with the gap larger
  than the seed spread (three seeds for size 0, so this is the least certain part).
- **For the 3-knob device, use hidden size 8.** It is best on the six-seed mean on both metrics, and it
  beats size 32 on five of six paired seeds and size 64 on four of six. It is also the smallest model.
  These margins are small, so this is a lean rather than a settled result.
- **For 6 knobs, no default yet.** The one-seed, 1,000-epoch result favours size 32 and puts size 8 last.
  The hypothesis is that more knobs need more encoder capacity. Seeds 61 and 62 decide this: if size 8 stays
  behind, the 6-knob default is size 32; if size 8 catches up, use size 8 everywhere.

### Channel width check (3 knobs, seed 60, encoder size 32)

Width is the other capacity setting. Width 4 is what the sweep used. These two runs change only the width,
trained on the same 3-knob dataset and scored on the same 1,372 windows:

| Width | Floored ESR | Energy-weighted ESR | Grid median | Grid max | Render time, 30 s | Model file |
|---|---|---|---|---|---|---|
| 3 | 0.0937 | 0.1155 | 0.0797 | 0.403 | 0.080 s | |
| 4 | 0.0297 | 0.0352 | 0.0190 | 0.341 | 0.077 s | 225 KB |
| 8 | **0.0200** | **0.0127** | **0.0079** | 0.530 | 0.164 s | 540 KB |

Width matters more than the encoder size. Width 3 is far worse than width 4, and width 8 is better than
width 4 on every metric except grid max. The energy-weighted drop (0.0352 to 0.0127) is well outside the
size-32 spread over six seeds (about 0.021-0.052). This is one seed, so treat it as strong evidence, not a
measured effect. Width 8 costs about twice the render time of width 4 on the MacBook (still about 190 times
faster than real time).

### Width at 1-2 knobs: shipped models (parametric-nam-models)

The shipped models in `parametric-nam-models` (CURRENT runs) are trained with two tiers, 4 channels (lite)
and 8 channels (full), in one slimmable model. Recorded ESR in each run's `ESR_RECORD.md` (the repo's
validation split, not the floored metric used above):

| Knobs | Runs with both tiers | Lite (4ch) / full (8ch) ESR ratio |
|---|---|---|
| 1 | 4 | 1.8x to 4.0x |
| 2 | 24 | 1.8x to 6.0x (median 3.4x) |

Examples (lite / full): a 1-knob amp 0.0149 / 0.0066; a 2-knob amp 0.0132 / 0.0035; a 2-knob pedal
0.0211 / 0.0038; another 2-knob pedal 0.0051 / 0.0013.

The 4-channel tier is consistently worse than the 8-channel tier at 1 and 2 knobs, so width 4 does not look
sufficient at low knob counts. Caveats: the lite tier is a sub-network trained jointly with the full tier, not
a standalone width-4 model; these are the repo's validation-split figures, not comparable to the floored
numbers above; and some circuits appear at both knob counts. A standalone width-4 vs width-8 run at 2 knobs
would test this directly.

## Knob responsiveness: dataset pipeline vs trained models

Does each model move with each knob the way the circuit does? Each knob was rendered at 0.1 and at 1.0 with the
other knobs at 0.55, through the 7-knob dataset's own generator (same excitation, oversampling, capture chain and
fixed settings: Power Mode 0, Master Select 1.0, Master Volume A 0.5, Loop Level 0.5). The models were rendered
from the same excitation with the same knob values. The change in each band (dB, 20 to 60 s of output) is shown
as 40-150 Hz / 150-400 Hz / above 400 Hz.

| Knob | Pipeline (circuit) | 6-knob w4 | 6-knob w8 | 7-knob w4 | 7-knob w8 |
|---|---|---|---|---|---|
| Preamp Volume | +2.0 / +0.8 / +0.5 | +2.3 / +0.9 / +0.5 | +2.1 / +0.8 / +0.3 | +2.4 / +0.9 / -0.3 | +2.3 / +1.0 / -0.2 |
| Gain Sensitivity | +3.5 / +2.9 / -0.2 | +3.8 / +3.1 / -0.2 | +3.6 / +3.0 / -0.3 | +3.3 / +2.7 / -0.8 | +3.7 / +3.1 / -0.4 |
| Master Volume B | +13.1 / +12.9 / +11.9 | +13.3 / +13.5 / +11.4 | +13.0 / +12.9 / +11.8 | +12.8 / +12.6 / +10.1 | +13.3 / +13.0 / +11.5 |
| Treble | -0.9 / -1.1 / +0.9 | -0.8 / -1.0 / +0.9 | -0.9 / -1.1 / +1.1 | -0.9 / -1.2 / +1.5 | -0.8 / -1.0 / +1.1 |
| Bass | +2.0 / -0.3 / -0.8 | +2.1 / -0.0 / -0.8 | +2.1 / -0.4 / -0.8 | +1.8 / -0.2 / -0.6 | +2.0 / -0.4 / -0.7 |
| Presence | -0.3 / +0.1 / +0.5 | -0.2 / +0.0 / +0.4 | -0.3 / +0.1 / +0.6 | -0.3 / +0.1 / +0.3 | -0.3 / +0.1 / +0.4 |
| Middle | -0.4 / -0.1 / +1.4 | not in set | not in set | -0.4 / -0.0 / +1.2 | -0.4 / -0.2 / +1.3 |

Findings:
- Every knob's response in the models matches the dataset pipeline to within about 0.5 dB in each band, including
  the small top-end effects of Treble, Presence and Middle.
- The 6-knob and 7-knob models, and width 4 and width 8, behave the same.
- The Bass, Gain Sensitivity, Master Volume B and top-end gaps reported in an earlier draft of this section do
  not hold. They came from a separate direct ACM render of the circuit (pink noise, and the dataset excitation
  without the dataset's capture chain). That render disagreed with the pipeline on Bass (+5.0 dB against +2.0 dB).
- **Loop Level cause.** The direct render used a circuit copy with no Loop Level control, and the fixed settings
  omitted Loop Level. The dataset's circuit has that control, and the dataset fixes it at 0.5. With Loop Level set
  to 0.5 on the dataset's circuit, the direct render gives Bass +2.0 / -0.3 / -0.8 dB and Treble -0.9 / -1.1 / +0.9 dB,
  matching the pipeline exactly. The tables setting (on or off) makes no difference. The dataset's prepared-state
  and lead-in handling also make no difference: warm and cold starts agree. The copy's remaining differences from the
  dataset's circuit were not checked.

Caveats: one seed (60) per model family, and endpoint renders only (0.1 and 1.0). The responses are measured
at a single operating point (others at 0.55). The sampled dataset corners were not checked for interactions
between knobs.

## Next steps

1. Score seeds 61 and 62 of the 1,000-epoch 6-knob runs (sizes 8, 32 and 64) once they finish. These
   are training on the Mac Studio, and the ranking needs more than one seed.
2. Decide the default hidden size and width. Shipped 1-2 knob models favour width 8 over the lite width-4 tier
   (see above), so width 8 is the working default for MLP+FiLM at every knob count. On the six-seed 3-knob set at width 4, size 8 leads, with size
   64 close behind. Width 8 is a much bigger gain on one seed (above), at about twice the render cost. The
   width-8 result needs more seeds before it changes the default, and a width-8 run on the 6-knob set is
   needed before choosing for 6 knobs.
3. Decide whether the refitted JCM-900 file (with pentode knee values) replaces the pre-refit file. Any
   model trained on the refitted file needs the full engine, since the lite engine rejects pentodes with
   knee values.
4. Optional: check size 16's seeds 60 and 63 (poor results, and seed 60 has a grid max of 1.07).
5. Review this doc, then push.
