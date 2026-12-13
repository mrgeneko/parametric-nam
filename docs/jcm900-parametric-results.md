# JCM900 parametric width-4: encoder, bounds, limiter and stability results

> **Historical record (2026-12-13).** The bounds and the output limiter in this write-up were removed from the trainer
> (`7071c41`) and the NAM core (`662bf7d`), so the flags named below no longer exist. The conclusions still stand: the bounds
> showed no detectable effect (closed), and the limiter was dropped because it changed model behavior. The numbers were
> produced on the retired `act-bound-and-new-data` code.

Branch: `results-encoder-stability` (from `act-bound-and-new-data`). All numbers below came from the
act-bound code on that branch. See "Code caveats" before using any other checkout.

## Setup

- Model: JCM900 width-4 parametric NAM, knobs Preamp Volume, Gain Sensitivity, Master Volume B.
- Dataset: `jcm900_g` (343 corners, loud-attack excitation added).
- Common settings: gamma-bound 4, beta-bound 20, act-bound 16, output-limit 0.1, overshoot-weight 1.0,
  2828 epochs, four seeds (59-62) per arm.
- The only difference between the two encoder arms is `--cond-hidden` (32 on, 0 off).
- MPS training is nondeterministic, so a seed is one random draw, not a reproducible run. Each arm is
  four draws.

## Bounds on vs off (closed, no conclusion)

Gate pass counts were 3 of 4 with bounds and 2 of 4 without. Per-combo ESR changes flipped sign across
seeds. Seed-to-seed spread is larger than any bounds effect at this sample size. Not pursued further.

## MLP knob encoder vs FiLM only

| | Encoder on (cond-hidden 32) | Encoder off (cond-hidden 0) |
|---|---|---|
| Gate, 4 seeds x 2 clips | 3 of 4 seeds pass (seed 59 fails at 1.7) | 8 of 8 sweeps pass, peaks 0.82-0.89 |
| 248 s recording, mean ESR | 0.0282 (0.026-0.030) | 0.0359 (0.030-0.039) |
| Held-out set, mean ESR | 0.0449 (0.041-0.051) | 0.0484 (0.041-0.051) |

- 248 s recording: encoder about 21% lower. Welch t-test p ~ 0.03.
- Held-out: encoder about 7% lower. Ranges overlap, p ~ 0.33.

Reading: the encoder lowers ESR on the recording, with a smaller and uncertain held-out gain. Four
seeds per arm is a small sample.

Earlier single-run comparison (cond32 vs the older baseline checkpoint 1487): -33% to -41% mean ESR,
all 343 corners improved. That was one run per arm and is superseded by the four-seed comparison above.

## Output limiter (limelight.wav)

Test file: `limelight.wav`, 21.65 s mono 48 kHz, native peak 0.467. Candidate: encoder-on seed 62.
Limiter knee 0.9, ceiling 0.99.

| Input gain | Input peak | Raw output peak | Samples above 0.9 knee |
|---|---|---|---|
| 1x (native) | 0.47 | 0.75 | 0% |
| 2x | 0.93 | 0.74-0.76 | 0% |
| 3x | 1.40 | 0.74-0.76 | 0% |

Across the three knob settings (all 0.5; Preamp 0.9 / Gain 0.9 / Master 0.5; Preamp 0.25 / Gain 0.9 /
Master 0.9), the limiter changed nothing at 1x, 2x or 3x.

Wider input sweep, all knobs 0.5, raw output (limiter off):

| Input gain | Input peak | Output peak | Output rms |
|---|---|---|---|
| 0.01x | 0.005 | 0.36 | 0.059 |
| 0.03x | 0.014 | 0.47 | 0.140 |
| 0.1x | 0.047 | 0.57 | 0.225 |
| 0.3x | 0.140 | 0.67 | 0.269 |
| 1x | 0.467 | 0.75 | 0.293 |
| 3x | 1.40 | 0.76 | 0.301 |
| 10x | 4.67 | 0.74 | 0.315 |
| 30x | 14.0 | 1.29 | 0.345 |

Reading: output rises and then compresses, so the model is not saturating everywhere. The limiter first
matters only at inputs far beyond the training range (overshoot at input peak 14). Real guitar input
does not get there. The gate, which uses inputs up to peak 2.0, is the relevant test for this question.

Open: the limiter is trained with the overshoot penalty, so turning it off at export changes the model.
Whether to ship with it is undecided.

## Existing stability gate (scan_film_runaway.py)

Release gate in `release_run.sh` step 5.5. A window fails only if it is both more than 8x the model's
median window peak and more than 3 V. Run with `--freq-probe 1`, against `reference/film_runaway_reference.wav`,
using the act-bound scanner.

| Model | Max window peak | Verdict |
|---|---|---|
| encoder on, seed 59 | 0.990 | clean |
| encoder on, seed 60 | 0.861 | clean |
| encoder on, seed 61 | 0.851 | clean |
| encoder on, seed 62 | 0.851 | clean |
| encoder off, seed 59 | 0.880 | clean |
| encoder off, seed 60 | 0.899 | clean |
| encoder off, seed 61 | 0.815 | clean |
| encoder off, seed 62 | 0.857 | clean |

All eight clean, with no anomalous windows. Note the gate's threshold is loose: a clean verdict does not
exclude peaks near 1.0. Our stricter sweep (any unlimited peak above 1.0 fails) is a separate check. The
release criterion should be decided explicitly.

## Code caveats

- Before PR #1, `main`'s `parametric_ctor_kwargs` in `param_train.py` dropped `activation_bound`, so
  `scan_film_runaway.py`, `checkpoint_infer.py` and `release_run.sh` evaluated act-bound models as if the
  act-bound were absent. `main` at `e1e0d86` or later includes the fix.
- Encoder-off evaluations were first run from `main` by mistake. Those outputs were discarded and redone
  from the snapshot of this branch. The earlier bounded and no-bounds evaluations ran before the switch to
  `main` (Dec 3, 20:08) and are unaffected.
- The eight stability scans were interrupted by a kernel panic and rerun from scratch, two at a time.

## Commands

- Stability scan: `scan_film_runaway.py --nam <staged>/model.param.nam --reference reference/film_runaway_reference.wav --freq-probe 1`,
  with `dataset_params.csv` and `dataset_config.json` (input peak 2.0) staged beside the `.nam`.
- Limiter sweep: same model, `out_ceiling` set to 0 for raw output, then the normal value for limited output.
