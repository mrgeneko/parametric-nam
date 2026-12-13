# Release criterion for parametric models (runaway / stability)

Status: adopted. Applies to every parametric (knob-conditioned) model before it is released.

## What a model must pass

A model is releasable only if **both** of these pass.

### 1. Existing stability gate (release_run.sh step 5.5)

- `scan_film_runaway.py` against `reference/film_runaway_reference.wav`, run with `--freq-probe 1`.
- Passes only when the scan reports `all tiers clean`. A `total flagged window` or `EXTRAPOLATION` line fails it.
- Note: this gate flags a window only if it is both more than 8x the model's median window peak and more than 3 V.
  A clean verdict does not exclude peaks near 1.0.

### 2. Strict gate (limiter off, both reference clips) -- release_run.sh step 5.6

- Implemented in `strict_gate.py`, run by `release_run.sh` after step 5.5.
- Output limiter **off**: raw output, `out_ceiling = 0`.
- Both reference clips: `film_runaway_reference.wav` (clip A) and `film_runaway_reference_v2.wav` (clip B).
- Every tier, every trained corner, every 5 s window of both clips must have a raw output peak at or below 1.0.
- A run that cannot give a verdict (no trained grid, unreadable bundle) exits 2 and counts as a refusal, not a pass.

## Rules

- **Output limiters are not part of this toolchain.** The limiter (schema 5) was removed in `7071c41`, so a model must pass the gates on its own output.
- The strict gate must be run on the current trainer and NAM core. The `activation_bound` code it once required was removed (trainer `7071c41`, core `662bf7d`).
- The trainer's `best.pt` (chosen by validation loss) is not the release criterion. Only the gates above decide release.
- `--skip-stability` in `release_run.sh` skips both gates (5.5 and 5.6). It may be used only as a deliberate, recorded override. A bundle released that way is not known to be stable.
- The strict gate scans every tier of the bundle, not just the widest, to match the stability scanner.
- A missing trained grid (no `dataset_params.csv`, no `config.toml`) is a refusal, exit 2. The gate never falls back to the 0/1 hypercube.

## Not decided here

- Which model is released. Candidates and the trade-off are listed in `docs/handoff-jcm900-parametric.md`, section 9.
- Whether a guitar-realistic gate clip should replace the bright reference clip. See open item 5 in the handoff.
