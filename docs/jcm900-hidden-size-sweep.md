# JCM900 parametric: knob-encoder size sweep and the 6-knob test

Status: 3-knob results are final. The 6-knob test is running (see the end). Numbers below use the
same 1,372 validation windows (343 knob corners x 4 passes, 0.5 s pre-roll dropped) for every model,
scored with `tools/compare_grid.py` and `tools/aggregate_grid.py`.

## Setup

- Dataset: `jcm900_g`, 3 knobs (Preamp Volume, Gain Sensitivity, Master Volume B), 343 corners, 326 s
  loud-attack excitation.
- Model: width 4, 1000 epochs, gamma-bound 4, beta-bound 20, act-bound 16, per-tier clip, rollback
  guard, SGDR restarts (period 50, mult 2, decay 0.97). Trained with `pnam-train` v0.1.1.
- The only difference between arms is `--cond-hidden` (the knob encoder's hidden width). `0` means no
  encoder (FiLM on raw knobs only).
- Each seed is one run. Training is not bit-reproducible, so the seed spread is the noise floor.

## Results: encoder size, 3 seeds each

Three-seed means, with the per-seed values in brackets.

| Hidden size | Floored ESR | Energy-weighted ESR | Floored per seed (s60, s61, s62) |
|---|---|---|---|
| 0 (no encoder) | 0.0343 | 0.0385 | 0.0346, 0.0396, 0.0286 |
| 8 | 0.0263 | 0.0290 | 0.0284, 0.0226, 0.0279 |
| 32 | 0.0301 | 0.0334 | 0.0297, 0.0318, 0.0288 |
| 64 | 0.0265 | 0.0312 | 0.0235, 0.0251, 0.0310 |

Metrics: floored ESR floors each window's energy at 0.05 x mean target energy (as `src/engine.cpp`);
energy-weighted ESR is total error energy over total target energy.

Reading:

- Any encoder beats none on both metrics. This is the one clear result: the no-encoder mean is 14-30%
  higher than the encoder sizes on floored ESR.
- Sizes 8, 32 and 64 are within about one seed spread of each other (the spread is about 0.003-0.005
  per size). Size 8 has the lowest mean on both metrics, but that is not enough to call a winner with
  three seeds.
- Paired per-corner comparison against size 32 (seed 60) does not favour any size clearly: the per-corner
  win counts swing between seeds.
- Size 16 is not in this table. Seeds 60-62 are on the Mac mini and seeds 63-64 on optiplex7010 (still
  training at the time of writing), and they have not been scored on the common windows.

Earlier 12-hour run for reference (size 32, single run): floored 0.0251, energy-weighted 0.0340. It
is not like-for-like with the table above because it ran longer.

## Reference comparison

The reference model (epoch 8 and epoch 15 exports from the reference implementation) scores 0.0323
and 0.0334 floored, and 0.0281 energy-weighted on the same windows. Its floored ESR is in the same
range as the encoder models, but its energy-weighted ESR is lower than all of them.

## 6-knob test (in progress)

Question: does the best encoder size change when the knob count goes from 3 to 6?

- Dataset `jcm900_6k` (on the Mac Studio, `~/work/tmp/jcm900_6k`). Knobs: the three above plus Treble,
  Bass and Presence (tone-kind). Fixed: Power Mode, Master Select, Master Volume A, Middle, Loop Level.
- Grid: 3 values per knob (0.1, 0.55, 1.0), 729 corners. The 3-knob set used 7 values, so this is
  sparser per axis and not a like-for-like density comparison.
- Oversample fixed at 3 (the 3-knob set's value). The automatic oversample choice failed on the
  all-0.1 corner, so it was not used.
- Planned: hidden sizes 8, 32 and 64, one seed, 300 epochs. This is a first read, not a decision.

Result: pending. The render had not finished when this was written.
