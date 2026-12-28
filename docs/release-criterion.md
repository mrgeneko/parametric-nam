# Release criterion for parametric models (runaway / stability)

Status: adopted. Applies to every parametric (knob-conditioned) model before it is released.

## What a model must pass

A model is releasable only if the strict, level and burst gates pass (sections 2, 3 and "Burst probe" below).

**Tier sizes (2026-12-27).** Until this date the core-engine gates rendered every tier of a multi-width model as the
widest one, so a narrower tier that "passed" on the core was not tested. Re-run the gates for any such bundle. See
[level-policy-findings.md](level-policy-findings.md), "Gates and published models".

### 1. Stability scan (step 5.5): DEPRECATED, advisory only

Status (2026-12-25): deprecated and no longer a release criterion. It is to be removed from `release_run.sh` and the pipeline. Reason:
its test is relative to each model's own median peak (flags above 8x the median and above 3 V), so it cannot tell a real transient
from a runaway. It can flag a model with wide dynamic range without any fault. Its one documented flag (Mesa Boogie Dual Rectifier
RED, lite/w4, 8.16x) did not reproduce on rescan (max 1.42 V, median 0.59), and the ACM comparison used to test it was not valid
(the harness output scale did not match the trained models, even for the Klon model, which passes its gates). Neither the scan nor
the burst probe compares the model with the circuit: both check the model's own output. The burst probe applies an absolute raw
output ceiling (2.0) to gated bursts and held levels at the trained corners. It does not use the circuit as a reference, so it is
a fixed-threshold check rather than a comparison against ground truth.

The old description, kept for reference:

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
- **Engine:** by default (`--engine auto`) both gates run the model through NeuralAmpModelerCore's `render_parametric`, the
  product's own signal path (knob smoothing and DC blocker included; a 0.5 s silent lead-in lets the smoothing settle), one
  continuous render per corner. Without that binary (`$RENDER_PARAMETRIC`, `PATH`, or a core build beside this repo; `setup.sh`
  finds it) they fall back to PyTorch with a note, and the PyTorch path applies the same 20 Hz DC blocker (`core_infer.dc_block`)
  so its peaks are the product's. Until 2026-12-23 it did not: the 5150 Lead's worst window read 0.937 on PyTorch and 1.022 on
  the core (over the 1.0 ceiling), and the older Joyo bundle passed on PyTorch yet peaked at 5.3 and 30.2 on the core.
  `release_run.sh` therefore refuses to run the stability, strict and level gates with no `render_parametric` binary
  (`ALLOW_TORCH_GATES=1` overrides it and the bundle records "PyTorch"). A non-finite output sample counts as an infinite peak.
  The engine is printed at the top of each gate's output.
  `--engine gpu` (`--pnam-train PATH`, `$PNAM_TRAIN`) screens the corners on a Vulkan device with `pnam-train --scan` and re-renders on the
  core any corner within 20% of the ceiling or non-finite, so a release verdict still rests on the core's numbers; `auto` chooses it only on a
  machine with 4 CPUs or fewer (docs/gpu-gate-inference-plan.md has the timings). The level gate has no confirm step: its GPU run is the result.
- **Speed:** `strict_gate.py --workers N` runs corners in N processes (default: the CPU count, at most 16); the verdict does not
  depend on N. (The saved-peaks reuse between the stability scan and `strict_gate.py --peaks-from` was removed 2026-12-25 with the scan.)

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

## Burst probe (added 2026-12-23)

`release_run.sh` step 5.8 runs `burst_probe.py`: hard-gated 120 ms tone bursts at every 1/12 octave from 80 to 6000 Hz, at every trained
corner, at the device's trained input peak, on the core. A model **fails** if any raw output exceeds 2.0. Why: the Dartford 30 passed the
strict gate, the level gate and every scan and still gave 46-147 V on gated 2.7-2.9 kHz bursts (the circuit gives 0.4 V). The reference
clips hold no such burst and the training excitation's 12-frequency set (a third of an octave apart) missed the band. Details in
[scripts.md](scripts.md). The excitation builder now adds matching dense bursts (`--no-dense-bursts` to omit).

The same step also holds levels (added 2026-12-24, `--no-plateaus` to skip): +/- 0.15-1.0 x the trained peak held for 15, 60 and 250 ms with
a hard (0.2 ms) and a soft (5 ms) edge, at every trained corner; the same ceiling decides. Why: the Boss DS-2 ran away on a positive input
held at 1-3 V for 10 ms or more (1,400 V at Dist 0.48 / Tone 0.67; the circuit gives 0.1 V, a negative hold was clean, and Dumble, Orange,
Joyo and SD-1 were clean at every level), which is how the reference clip's flat-topped 1.7 V low-frequency swing broke it. Its excitation
had no constant non-zero level. The excitation builder now adds matching held levels (`--no-plateaus` to omit).

## Level gate (added 2026-12-20)

`release_run.sh` step 5.7 runs `level_gate.py`: 1 kHz sines from -40 to 0 dBFS (0 dBFS = 1 V peak, the level hosts probe with) through
every tier at the default knobs, the knob extremes and up to 64 trained combinations. A model **fails** if its output grows more than
15 dB faster than its input between any two levels, or its raw peak exceeds 2.0. Reported, not failed: default-knob dynamic range, the
Chainsmith-style `gainDB`, and missing `input_level_dbu` / placeholder `loudness`.

The knob settings are the model's raw knob values (its parameters' min, default and max, and the trained combinations as rendered),
the same numbers the core's `--knobs` takes. Until 2026-12-24 they were rescaled by min and max to 0..1, so a model trained on 0.1..1.0
was probed at knob values below its trained range (the lowest edge went in as 0.0); the Boss DS-2 read 231 V there and failed, while at its
real values the gate passes it (worst peak 0.38 V).

Why: Chainsmith's analysis averages the gain at -12/-6/0 dBFS into `gainDB` and normalizes by it, overriding the file's `loudness`. The
Mark V is clean at its trained 0.53 V peak but gives +143 dB RMS at -1 dBFS, so it read `gainDB` 41.6, a 148.7 dB dynamic range (the next
highest loaded model: 50.7) and played about 40 dB too quiet. No metadata change can fix that; the model has to behave at 1 V.

## Gate fixes from the 2026-12-24 review

- **Non-finite output on PyTorch.** The blocker turns an `inf` into NaN downstream and `NaN > ceiling` is False, so a model that
  overflowed passed the strict, scan and level gates on the torch engine. A non-finite sample is now an infinite peak on every
  engine (`core_infer.torch_peaks`); the level gate fails a NaN peak.
- **The clip tail.** Every gate judged `floor(len / chunk)` windows, dropping up to a window at the end of the clip (4 s of 44 s,
  where the loudest block sits). Clips are zero-padded to a whole window, so the last partial window is judged.
- **Saved GPU peaks.** `--peaks-out` records `confirmed_above`, the peak above which the GPU windows were re-rendered on the core;
  `strict_gate.py --peaks-from` reuses a GPU matrix only if that is no higher than 0.8 x its own ceiling (otherwise it recomputes).
- **`release_run.sh`** appends a "Gate results" section to `MANIFEST.md` (what each gate did, the engine, and that only the `_optimal`
  file was gated: the `_best_<tier>` snapshots are each tier's own best epoch and are not scanned), writes `GATES_FAILED` into the staged
  bundle when a gate fails, and reports a level-gate crash as a crash.
- **`gate_config.py`.** A fleet transient step that collects no shards fails (it was recorded "skipped" and the gate wrote "pass"), stale
  shards of an earlier run are cleared before a dispatch, and the grid step's message says what its non-zero exit means: a failed
  measurement. `grid_adequacy.py` exits 0 for a cell over target by design (a cost, not a verdict); read its table.

## Proposed gate set (2026-12-25, not yet in code)

Proposal from the owner, recorded here before any code change. Scope of the code change is still to be confirmed.

- **Stability scan (step 5.5):** removed from the release flow. Reason in section 1 above.
- **Export gate (per-combination ESR worst versus 20x median):** optional, not a release criterion. It cannot separate a bad model
  from a model whose knob boundaries have higher ESR, and no model has been rejected on it alone.
- **Per-combination ESR:** diagnostic only. Useful for finding gaps in the training grid and for planning future runs. Not a reason to
  reject a model on its own.
- **Burst probe and level gate:** the release criterion for runaway. Both may be expanded or combined into one gate. Runaway is the main
  concern, and it is more directly caught by gated bursts, held levels and level sweeps than by ESR.
- **Strict gate:** unchanged for now.
- **Future:** a comparison against the ACM circuit (ground truth), once the renderer's output scale is matched to the trainer's. Its
  renders may overlap with the burst probe's signals; see the split draft in `~/work/tmp/burst_split/DRAFT.md`.

## Output ceiling and margin (2026-12-25)

- The strict gate fails any raw output above 1.0 V. The training targets are normalised by `combine()` so the loudest combination
  peaks at `DEFAULT_OUTPUT_PEAK = 0.9` V (`gen_dataset_from_schx.py`). The ceiling is therefore 1.11 times the normalised training peak,
  a margin of about 11%. This is an output-level rule, not a value derived from the circuit.
- The gate's input scale is separate: the reference clip is scaled to the dataset's input peak (`dataset_config.json`, `input.peak`).
  That is correct by construction for datasets built by the pipeline.
- Checked on the local DS-1 and Klon datasets: the loudest training target is 0.900 V, with one sample at that value (no clipping).
  Other combinations are lower, from about 0.3 V to 0.9 V.

## Follow-up: overshoot against the training targets

Measure how far each model's output exceeds its own training targets, at every trained corner, on the excitation. This needs no new
renders, because `outputs.npy` already holds the targets. It applies to every training source:

- **ACM-trained models:** the targets are circuit outputs.
- **Recording-trained models:** the targets are the measured hardware audio.
- **Static-NAM-trained models:** the targets are the source NAM files' outputs.

Whatever the source, this gives the model's real overshoot against its training data, which is the figure the 11% margin should be
checked against.

## Circuit comparison (ACM ground truth) is ACM-only

A direct comparison with the circuit (NAM output against ACM output on the same signal) is only possible when the training source is
ACM. Recording-trained and static-NAM-trained models have no circuit to compare with. Any gate that uses the circuit as ground truth
must be limited to ACM-trained models and must say so in its output.

## Change log

- 2026-12-25: the stability scan (step 5.5) was removed from `release_run.sh`, and the post-training scan was removed from
  `run_pipeline.py`. `--skip-stability` still skips the strict, level and burst gates.
  Later the same day: `scan_film_runaway.py` and its tests were deleted; the shared helpers it held moved to `gate_common.py`.
  `strict_gate.py --peaks-from` was removed with the saved-peaks file. The runaway-scan options `--skip-film-runaway-check`
  and `--film-reference` are refused as removed (`pipeline_config.py`). `train_report.py` and `record_run.py` no longer read the
  scan's output. The `runaway_flagged` ledger column stays for older rows and is no longer written.
  Still open: the export gate and per-combination ESR are reported but not yet made optional.
- 2026-12-25: the level gate (`level_gate.py`) has a core path, `--engine core` (render_parametric, one process per knob setting
  and level, the same lead-in as the other core gates). `--engine auto` now chooses the core when its binary is found, as the strict
  and burst gates do, so a release on a machine with the core runs the level gate on it. On the Dumble weight-1 model the core and
  PyTorch paths agree (dynamic range 26.2 dB, worst expansion 1.1 dB, worst peak 0.372). `render_parametric` was rebuilt on the Studio
  from NeuralAmpModelerCore 5c9399a (schema 3 support) and the strict, level and burst gates pass on that build.
