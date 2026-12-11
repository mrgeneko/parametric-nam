# JCM900 parametric: knob-encoder size sweep, render cost, and the 6-knob test

Status (as of 2026-12-10): the 3-knob sweep has seeds 60-63 for sizes 8, 32 and 64, and seeds 60-62
for size 0 (no encoder) and size 16. Seeds 64 and 65 are still training. The 6-knob test is in
progress: 300-epoch runs are finished and scored; 1,000-epoch runs are training.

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

Four-seed means for sizes 8, 32 and 64 (seeds 60-63); three seeds for size 0:

| Hidden size | Seeds | Floored ESR | Energy-weighted ESR | Floored per seed (s60, s61, s62, s63) |
|---|---|---|---|---|
| 0 (no encoder) | 3 | 0.0343 | 0.0385 | 0.0346, 0.0396, 0.0286 |
| 8 | 4 | **0.0255** | **0.0280** | 0.0284, 0.0226, 0.0279, 0.0232 |
| 32 | 4 | 0.0297 | 0.0334 | 0.0297, 0.0318, 0.0288, 0.0283 |
| 64 | 4 | 0.0258 | 0.0300 | 0.0235, 0.0251, 0.0310, 0.0234 |

Size 16 (five seeds, 60-64), reported separately because its seeds are unstable:

| Seeds | Floored ESR (mean) | Energy-weighted ESR (mean) | Notes |
|---|---|---|---|
| 60-64 | 0.0372 | 0.0422 | Seed 63 is poor (0.0541 floored). Seed 60 has a grid max of 1.07, which suggests a blow-up at one knob setting. Seeds 61, 62 and 64 are close to sizes 32 and 64. |

Reading:

- Any encoder beats none on both metrics. The no-encoder mean is 14-30% higher than the encoder sizes
  on floored ESR.
- Sizes 8 and 64 are close on floored ESR, and size 8 is ahead on energy-weighted ESR. Size 32 is the
  worst encoder size on the four-seed mean, although it was the best on the earlier three-seed table.
- The seed spread is about 0.003-0.005 per size, so the gaps between sizes are about the same size as
  the noise. Seeds 64 and 65 will add to this.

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

### 1,000 epochs, seed 60 (training)

Sizes 8, 32 and 64 are training on the Mac Studio, at about 3 epochs per minute. At 10:09 PM they were
at epoch 237-243 of 1,000, with validation ESR (trainer metric) of 0.0592 (size 32), 0.0714 (size 64) and
0.1005 (size 8). These are early numbers. The results will be scored on the 6-knob windows when the runs
finish.

## Open items

- Seeds 64 and 65 for the 3-knob set are training on the workers (finish about 3:30 AM and 5 AM).
- The 1,000-epoch 6-knob runs need scoring, and the 300-epoch results need a second seed before any
  conclusion about the 6-knob test.
- Whether the refitted JCM-900 file should replace the pre-refit one is a separate decision.
