[← back to README](../README.md)

The [Scripts](../README.md#scripts) table and [`docs/scripts.md`](scripts.md) say what each
validation tool checks. This says *when* to run one, and whether `run_pipeline.py` already runs
it for you — the map from "which pipeline stage am I at" to "which tool(s) apply" that used to
live only in the author's head.

# Checklist

> **Flags named here predate 2026-12-16.** `run_pipeline.py` no longer takes the settings below as command-line flags: they are config keys, and the stage flags are `--stages`. The mapping is in [pipeline-flags-review.md](pipeline-flags-review.md#removed-run_pipeline-flags). Where a flag is also an option of another script (such as `param_train.py`), that script still takes it.

## Stage 1 — Authoring a new circuit (once per device, not per training run)

These pick solver settings for a *new* circuit's `config.toml`. Re-run only when the circuit,
excitation, or backend changes — not on every training invocation of an already-tuned device.

| Tool | Answers | Run when |
|---|---|---|
| `measure_truncation.py` | Is `oversample` high enough (BDF2/livespice truncation error)? | Picking `oversample` for a new device, or auditing the fleet after a solver change |
| `measure_ngspice_timestep.py` | Is `maxstep` fine enough (ngspice-deck backend only)? | Same, for a hand-written ngspice-deck circuit — `render_ngspice_deck.py`/`render_backends.py`/`ngspice_spicelib.py` all default `maxstep` for convergence, never measured for accuracy |
| `grid_adequacy.py` | Is the knob grid dense enough to represent a target interpolation ESR (`--target`, default 0.03)? A cell over target puts a floor under the model no training can lift. **Opt-in** — `run_pipeline.py` no longer runs it (removed 2026-09-28). | Choosing point counts for a new device, or after a circuit or knob-range change. `--apply` rewrites the grid in `config.toml`, which invalidates the excitation sizing — re-run `prepare_excitation.py` afterward |

Not run by `run_pipeline.py` — there is no reasonable "auto" trigger for a one-time tuning
decision. Run by hand, write the result into `config.toml`, move on.

## Stage 2 — Before generating a dataset

Run automatically by `run_pipeline.py` for every generation unless skipped. All are gated on
`--config` being set (they read the circuit's recipe TOML directly).

| Step | Tool | Backend scope | On failure |
|---|---|---|---|
| STEP 1 | `preflight.py` | `livespice`, `acm`, `ngspice-deck` — not run for the schx-translated `ngspice` backend or `cpp` | **Aborts.** A dead or reversed knob renders and trains "successfully" and produces a plausible but wrong model. |
| *(inside STEP 2)* | `check_transient_coverage.py` | `livespice`, `acm` | **Aborts.** Called directly by `gen_dataset_from_schx.py` itself, not a separate `run_pipeline.py` step — see its own transient-check block. Forwarded flags: `--skip-transient-check`/`--transient-peak`/`--transient-margin`. |

Skip flags: `--skip-preflight-check`, `--skip-transient-check` (forwarded to
`gen_dataset_from_schx.py`).

`check_input_headroom.py` (does the excitation reach saturation at default knob settings?) is no
longer a pipeline step: the coverage gate tests the same question at the grid's corners and stops the
run. Run it by hand for a quick look.

## Stage 3 — After generating a dataset

Manual — investigate a specific concern, not a blanket gate.

| Tool | Answers | Applies to |
|---|---|---|
| `coverage_report.py` | Are there holes in the sampled knob space (boundary coverage, pairwise gaps)? | **Random-sampled datasets only** (`--random`) — a full Cartesian grid has no sampling holes to find; `grid_adequacy.py` is the right tool there instead |

## Stage 4 — After training

| Tool | Answers | Auto? |
|---|---|---|
| `per_combo_esr.py` | Which knob-grid regions fit well vs. poorly? | `compute_per_combo_esr()` is called automatically by `param_train.py` at the end of training. The standalone CLI re-runs it against an already-saved checkpoint later. |
| `level_band_esr.py` | Is the model dropping distortion/detail as a note decays (headline ESR can't see this — it's energy-weighted, and a quiet tail is nearly all duration, none of the energy)? | Manual. Run when a model sounds wrong in a way the headline ESR doesn't reflect, or as a matter of course before shipping anything with a decay/sustain-sensitive circuit. |
| `scan_film_runaway.py` | Does the model blow up 10s-100s of times normal peak at a narrow (knob-corner × transient) combination the training excitation under-covered? | Runs automatically as a post-training WARN step in `run_pipeline.py` **if `--film-reference` is set** (a clip distinct from the training excitation — a real recording or a synthesized capture sweep both work — not derivable from the training excitation itself, which is exactly the gap that let two published models ship with this bug unnoticed). Skipped with a note if unconfigured. Scans twice when the dataset's `config.json` gives the training peak (`input.peak`): at that peak, and at 1.5x it, since runaway also depends on input level (see `docs/known-issues.md`); otherwise once, at the level the scanner detects. Skip flag: `--skip-film-runaway-check`. |

This is also "the post-training check" referenced elsewhere as a fixed pair: `scan_film_runaway.py`
plus `release_run.sh`'s own validation, before publishing anywhere.

## Quick reference — symptom to tool

| Symptom | Tool |
|---|---|
| Model plateaus above the ESR target no matter how long you train | `grid_adequacy.py` (Stage 1/2) |
| A knob does nothing, or moves the wrong direction | `preflight.py` |
| Model never learned saturation/breakup character | `check_input_headroom.py`, `check_transient_coverage.py` |
| Random-sampled dataset feels sparse in some region | `coverage_report.py` |
| Model sounds fine on sustained notes but wrong as they decay | `level_band_esr.py` |
| Model spikes/blows up only at specific, rare knob settings | `scan_film_runaway.py` |
| Model is good on average but bad in one part of the knob grid | `per_combo_esr.py` |
| ngspice/livespice render is slow or won't converge | `measure_truncation.py`, `measure_ngspice_timestep.py`, [`docs/backends.md`](backends.md) |
