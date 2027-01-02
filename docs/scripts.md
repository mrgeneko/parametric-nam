[← back to README](../README.md)

Full per-script reference for parametric-nam. See the main README's Quick Start and `run_pipeline.py` sections to get oriented first.

# Scripts

## `scaffold_config.py` — generate a starting `config.toml` for a new circuit

```bash
python scaffold_config.py --schx path/to/circuit.schx
```

Discovers the circuit's real controls (ganged pots collapsed to one, same logic
`gen_dataset_from_schx.py --schx X` with no `--knobs` uses to list them) and writes a
`config.toml` with a `[knobs]` entry per control, copying the rest of
`examples/template.config.toml` verbatim.

**Setting up renders nothing.** Edit the config, then size the excitation once against your grid with the
`prepare_excitation.py` command it prints. An existing config is never overwritten without `--force`.
`--all-in-one` does what setup used to do by default: it also builds an excitation for the placeholder grid
(rebuild it after any grid change) and, for the `livespice` backend (default), *measures* a starting `oversample` — runs `measure_truncation.py`'s own candidate sweep
and prints the same kind of table, but doesn't pick a value out of it automatically: a
"stalled" candidate in that table can mean a render problem, not convergence, and the
docs treat it as something to investigate by hand, not a green light. So it writes the
largest tested candidate as a starting point and leaves the judgment call to you.

It also writes a **`[knob-kind]` table**, guessing each knob's role (`hi`/`lo`/`mid`
tone-shaping, `drive` gain/distortion, `rms` volume/level) from its name via
`knob_classify.py` — the same heuristic `preflight.py` uses for its own direction and
EQ-swamp checks (see [that Known issue](known-issues.md#known-issue-preflights-eq-knob-checks-can-be-swamped-by-the-circuits-own-gain-control)).
A name that matches nothing is written commented-out as `UNCONFIRMED` rather than
silently defaulted or guessed wrong — **always review this table by hand**: a misclassified
knob doesn't just get the wrong sensitivity metric in `gen_dataset_from_schx.py`, it also
silently skips `preflight.py`'s role-aware EQ-check protection for every OTHER knob's
direction check. Override a bad guess with `preflight.py --knob-kind NAME=kind,...`, or just
edit the table before your first real run.

The `[knobs]` grid it writes is a **placeholder** (edit it; `grid_adequacy.py --config
<output> --apply` can turn it into a measured one) but a role-aware one, not a naive
`linspace(0,1)` for every knob: a tone/EQ knob (`hi`/`lo`/`mid`) stays evenly spaced but
narrowed to `[0.2, 0.8]` (`--grid-points` points, default 3) — the fully-CCW/CW extremes
rarely hold a tone stack's interesting behavior. A gain/volume knob (`drive`/`rms`) is NOT
evenly spaced: fixed anchors at `min`/`min+0.05`/`min+0.15`/`max-0.05`/`max` (`0.1, 0.15,
0.25, 0.95, 1.0`) are always included — density where a gain knob's character changes
fastest near the bottom, plus a point just below max to stabilize that grid cell — merged
with `--grid-points`' own evenly-spaced baseline across the full range, matching hand-tuned
grids already used on this fleet (e.g. `Gain=[0.1,0.15,0.25,...,0.9-0.95,1.0]`). An
unclassified knob keeps the old naive `[0, 1]` evenly-spaced behavior.

> For the end-to-end path from a new `.schx` to a trained model, see
> [new-circuit-walkthrough.md](new-circuit-walkthrough.md). This page is the per-script
> reference.

## `--workspace` — one directory per run

**Mandatory for `run_pipeline.py`** (2026-09-10, either on the CLI or in `--config`) — a run
with no workspace is exactly how a measured excitation's sizing (the only copy of a 104-corner
onset measurement) once ended up parked in `/tmp` and lost. `prepare_excitation.py`'s own
`--workspace` remains optional (it still requires `--output` otherwise).

```bash
./prepare_excitation.py --config <device>.config.toml --workspace ~/runs/duke_run1 ...
./run_pipeline.py       --config <device>.config.toml --workspace ~/runs/duke_run1
```

A single training run produces files from four scripts, and before `--workspace` each needed
its own path flag with nothing checking that the five agreed:

```
~/runs/duke_run1/
├── config.toml                 the config this run was built from (stamped on first use)
├── pipeline.log                --log
├── excitation/
│   ├── excitation.wav          --output of prepare_excitation.py
│   └── excitation.recipe.json  sidecar; consumers derive it from the wav's own path
├── dataset/                    --dataset-dir
│   ├── outputs.npy  params.csv  config.json  sweep.wav
│   └── NOTICE_RESTRICTED_INPUT.md
├── checkpoints/                --checkpoint-dir
│   ├── best.pt  best_lite.pt  latest.pt  cycle_*.pt
│   └── metrics.csv  watchdog.log  per_combo_esr_w*.csv
├── duke_run1.param.nam         --nam-output (named after the workspace, not "model")
└── release/                    --release-dir
    ├── *.param.nam  <device>.schx  metrics.csv
    ├── dataset_config.json  dataset_params.csv
    └── ESR_RECORD.md  MANIFEST.md  reproduce.sh
```

**Any individual flag still wins.** `--workspace` only fills paths left unset, so
`--dataset-dir /Volumes/SSD1/duke_ds` still parks the big file elsewhere (Duke's `outputs.npy`
is 7.99 GB). A path set in the config counts as explicit too.

**A workspace is per RUN, not per circuit** — so a second run goes in a second directory and
the first survives intact. To keep that true, `run_pipeline.py` stamps `config.toml` into the
workspace on first use and **refuses** to run a *different* config into it, pointing you at a
new `--workspace` (`--force-workspace` overwrites in place, and re-stamps, so the guard stays
armed). Re-running the *same* config is not blocked: that is a resume after a crash, and
generation already skips when `outputs.npy` exists.

**Not in the workspace, deliberately:**

| | where | why |
|---|---|---|
| content-keyed caches | `~/.cache/parametric-nam/{findpeak,gridadq}` | keyed on circuit bytes and clip audio, not paths — so they stay valid across runs and workspaces. Per-workspace caches would re-render every probe for a re-run of the same circuit. Safe to delete at any time. |
| scratch | `$TMPDIR/parametric-nam-*` | deleted on exit; `--keep-scratch` keeps it |
| the device config + recipe | `parametric-devices/…` | the committed record — input to a run, not output of one |

## `grid_adequacy.py` — measure whether a knob grid is dense enough

```bash
./grid_adequacy.py --config path/to/device-config.toml --target 0.009
./grid_adequacy.py --config ... --suggest       # propose a regrid, print it, stop
./grid_adequacy.py --config ... --apply         # iterate suggest+reverify, write the result
```

Renders the circuit's true output at each grid cell's midpoint and compares it against
interpolating the two neighboring points — the residual is the interpolation error **the
grid imposes**, independent of any model. Run this before training, not after: a cell
whose residual exceeds `--target` is a floor that no training capacity or time can lift,
since the information was never sampled. `--suggest` proposes a denser/sparser grid and
prints it as TOML for you to paste into `[knobs]` yourself. `--apply` goes further: it
bisects the failing cells, re-probes the new grid, and repeats (reusing the same render
cache across rounds) until every cell clears `--target` or `--max-iterations` runs out,
writing the converged grid straight into `--config`'s `[knobs]` table — one command
instead of suggest → hand-copy → rerun → repeat. It doesn't touch anything else in the
file, comments included.

**Probe renders are cached on disk** (`~/.cache/parametric-nam/gridadq`), so the second run
of this tool on a device is near-instant instead of re-rendering everything the first one
already rendered. That second run is not hypothetical: `--apply` refines the grid, and
re-running the tool to verify the result hits the cache. (`run_pipeline.py` used to re-verify
the grid itself in a STEP 1; that step was removed 2026-09-28, so this tool is opt-in — see
[checklist](checklist.md).)

The cache is keyed on everything that changes a probe's **answer** — the `.schx`'s own
bytes, the knob values, `[fixed]`, oversample/iterations, and the **audio** of the probe
clips. Editing a resistor or rebuilding the excitation therefore invalidates it even though
both keep the same file path, which is the case a path-keyed or mtime-keyed cache would get
wrong (`prepare_excitation.py` overwrites the wav in place). Copying a circuit to a new path
correctly *hits*.

The knob grid is deliberately **not** in the key, and needs no change detection: the cache
is per probe point, so editing an axis simply asks for different keys — surviving points
hit, newly-inserted ones render. Adding one value to a 4-knob pedal's Gain axis costs ~7 s
rather than the full ~28 s.

Failed renders are never cached, so one transient non-convergence can't become permanent.
The directory is LRU-pruned to 8 GB (`GRIDADQ_CACHE_MAX_BYTES`); `--no-disk-cache` bypasses
it entirely.

`backend = "ngspice-deck"` (or `"ltspice-deck"`) in the config renders through a
hand-written ngspice/LTspice deck (`pedal-dir`/`module`/`probe-node` in the TOML, same
convention as `preflight.py`/`prepare_excitation.py` — see [Backends](backends.md)) instead of a
`.schx`, for a device whose clipping needs a real component `.schx` has no model for (a
MOSFET, a real BJT) — or, for `ltspice-deck` specifically, a circuit whose ngspice deck
can't converge on real playing content at all (see [Backends](backends.md)).

**Exit status — an over-target cell is not a failure.** It exits **0** even with cells over
target, because refining one costs renders and combinations and a config may rationally accept a
coarse cell, coarsen an axis, or fix a knob outright instead of paying. That is a priced
trade-off, not a defect, and gating on it would turn a judgement call into an error.

What *does* fail the run (**exit 2**) is a **failed render**, because that is the case that
produces a WRONG table rather than a weaker one: every cell is computed from whichever probes
survived, and nothing else in the output says so. Measured on one real pedal config, 38 of 48
probes timed out and the printed table put one cell at 0.6578 (18.8× over) where the clean
re-run measured 0.0475 (1.4×) — a 14× error, indistinguishable from a real result. If the cause
is a timeout rather than true non-convergence, raise `--ltspice-timeout` (new) or lower
`--workers`; the same plumbing gap existed in `preflight.py`, now `--render-timeout` there.

## `acm_stability.py` — which knob corners does the SOLVER fail on?

```bash
ACM_RUN=/path/to/acm_run ./acm_stability.py --config device.toml --oversample 4 --workers 20 -o report.json
```

Renders the grid's corners (every swept knob at its own min or max, the solo-knob corners, all-min, all-max, the centre
and some interior points) on the excitation the dataset will render, with the settings `AcmBackend` uses, and reports per
corner the solver's own counters: unconverged Newton solves, severe solves, divergences, the output peak and the
real-time factor. A corner FAILs on any divergence, a non-finite output, or no audio; the exit status is 1 on any FAIL, so a
generation script can gate on it.

Run it before the expensive render, and again after the excitation is sized: the sized excitation is hotter than a
placeholder sweep, and the high-Volume and high-gain corners are the ones that change. It covers the corners, not the
whole grid, so interior points that fail between two passing corners are not seen; sample those separately.

`stability_sweep.py` (the livespice solver-spike probe) was removed with the livespice stability tooling; the acm
renderer has no spike detector or retry ladder, so its own counters are the check.

## `holdout_esr.py` — did the model LEARN the knob space, or memorise it?

```bash
# preferred: derive the trained cells from the training dataset itself
./holdout_esr.py --checkpoint ckpt/best.pt --dataset full_27cell_ds \
    --trained-dataset corners_8cell_ds

# or classify by value: a cell is "trained" when EVERY knob sits on one of these
./holdout_esr.py --checkpoint ckpt/best.pt --dataset full_27cell_ds \
    --trained-values 0.25,0.75  -o holdout.csv
```

Training's own val ESR is a random slice of the **same** combinations the model trained on, so a
model that fits its training settings and interpolates badly still scores well.
`per_combo_esr.py` shares the blind spot — per-cell, but only over trained cells. The only way to
measure interpolation is to score cells the model has never seen: render a denser grid than you
train on, train on a subset, score the remainder.

Complements [`grid_adequacy.py`](#grid_adequacypy--measure-whether-a-knob-grid-is-dense-enough),
which asks the same question **before** training with no model in the loop (circuit truth at a
cell midpoint vs interpolating its neighbours). This asks it **after**, with the model, so the
answer includes the network's own capacity limits and not just the grid's. Use `grid_adequacy` to
choose a grid; use this to check the choice was right.

Measured on the Joyo American Sound (2026-08-30) — full 3³ EQ grid rendered, trained on the 8
corners of `[0.25, 0.75]³`, scored on the 19 interior cells:

| w9 | mean ESR |
|---|---:|
| TRAINED corners | 0.00817 |
| HELD-OUT interior | 0.02547 (3.1× worse) |
| dead-centre (0.5,0.5,0.5) | 0.04002 (4.9× worse) |

Two points per axis gave accurate end stops and a mushy middle — and the middle is where tone
controls get set. That run's training val ESR was **0.00299**, which shows none of it.

**A large ratio is not automatically audible.** Decompose before acting: on that run 54% of the
dead-centre error was a static level/tone offset (+0.79 dB), the kind a player dials out with a
small knob nudge. ESR scores a benign 0.8 dB tilt the same as 0.8 dB of wrong harmonics.


## `measure_truncation.py` — measure BDF2 truncation error, pick `oversample`

```bash
./measure_truncation.py --input examples/synthetic-sweep.wav --config path/to/device-config.toml
```

LiveSPICE integrates with BDF2 (O(h²)), so the simulated circuit is never quite the real
one — the gap is **truncation error**, and it shrinks as `--oversample` rises. Measures it
against a high-oversample reference (not the next rung up, which understates the error
~3x) so you can pick an `oversample` whose truncation sits comfortably below the model ESR
you're chasing — training past that point just teaches the model the integrator's own
mistakes.

## `build_excitation.py` — build a training excitation that covers the full input range

A sweep/DI file on its own (e.g. `T3K-sweep-v3.wav`) samples its own loud region essentially
never — a model trained on it alone never sees the device saturating, and goes
out-of-distribution the moment a hot input arrives. Build a proper training excitation from it:

```bash
python build_excitation.py --sweep-file examples/synthetic-sweep.wav \
    --output ~/work/tmp/DEVICE_excitation.wav \
    --sweep-peak <below the device's measured saturation onset> \
    --chirp-levels <levels up to the device's max output + headroom>
```

(`--sweep-file` follows TONE3000's own term for this style of file — see
tone3000.com/create/capture — since it's often itself a synthesized capture sweep, not a
real-playing recording. The internally-generated tones are called "chirps" instead, so the
two concepts don't share a name.)

That concatenates the `--sweep-file` clip with amplitude-stepped log chirps that **do** reach
maximum output, plus a leading silence so the render is not sampling a cold-start transient.
Then gate it with `check_transient_coverage.py`, which fails if any knob corner's
transient content never reaches that corner's own saturation onset.

**Not called by `run_pipeline.py`** — it's a manual step you run once per device to produce
the excitation file that `--dataset-dir`'s generation step (`gen_dataset_from_schx.py`, via
`run_pipeline.py`'s `input` config setting) then consumes.

**Keep transients intact, whatever you use as `--sweep-file`.** Sharp-attack content — whether a
real-playing recording's pick attacks or a standard capture sweep's own built-in noise-staircase/
calibration-blip transients — is the excitation's source of real transient dynamics; thinning or
filtering it (e.g. to work around a solver convergence issue during dataset generation) removes
exactly what a model needs to learn a stable response to a sharp attack — a real shipped pedal
model once spiked to **12.39** peak on a real pick attack where the reference circuit produced
**0.46**, traced back to exactly this. If an excitation's transients are causing solver
divergence, fix the render (oversample, timestep, backend) rather than the input.

Note that measurements like truncation error or grid adequacy are properties of the circuit
**and the specific excitation used**, so they do not automatically carry over if you change
excitations — `measure_truncation.py` and `grid_adequacy.py` both measure through whatever
`input` is configured.

## `prepare_excitation.py` — size an excitation from measured saturation onset, automatically

Closes the manual gap `build_excitation.py` above leaves: someone has to read a saturation-onset
number by hand and pick `--sweep-peak`/`--chirp-levels` themselves — literally how every
existing device's excitation was sized before this tool existed (e.g. the non-midpoint-default pedal's excitation,
peak-sized from a direct output-V-vs-input-V sweep at one hand-picked knob setting).

Runs `find_saturation_point.py` at every corner of the knob grid — all-min/all-max/center/
solo-extreme/full-hypercube, the same set `check_transient_coverage.py` below checks against —
**plus `--sample-grid N` points drawn from the full grid product**, takes the **worst-case
(highest) onset** across them, and derives both levels from it.

Corners alone are not sufficient *in principle*: onset is **not monotonic** in the knobs, so its
maximum over the grid need not sit at a vertex. Measured on a five-knob amp channel — its true
worst onset (23.177 V, at Bass=min with every *other* knob at its **centre** grid value) is
**1.27x** the highest of all 32 hypercube vertices. Probing the whole grid would guarantee it and
is not worth it: 648 points at a measured ~1.2/min is ~9 h per channel, before every render, to
choose one scalar. `scaffold_config.py` passes a knob-count-scaled budget (~1.5x the corner
count, capped at 64) so the default path measures the interior rather than assuming headroom
covers it.

- `--chirp-levels` max = `--margin × worst-case onset`. The default `--margin auto` is the larger of **2.0x** the
  onset (past it, not just at it) and the input ceiling (`--input-ceiling-v`, 3 V), so a high-gain circuit whose
  onset is millivolts is still driven up to the ceiling the gates scan to. Until 2026-12-23 the default was a fixed 2.0,
  and the Fuzz Face (onset 3 mV), the Hot Cat 30 (0.35 V) and the 5150 (0.22 V) each had their margin worked out by hand;
  a circuit whose onset is already above half the ceiling is unchanged. A number forces that margin. With no ceiling
  (`--no-input-ceiling`), auto is 2.0.
- The levels are the fractions `0.25,0.5,0.75,1.0` of the top, unless the top is more than 10x the onset: then they are
  spaced geometrically from the onset up to the top, at most 4x (12 dB) apart, 4 to 6 levels (the linear ladder would leave
  everything between the onset and its lowest step, 0.75 V on a circuit that saturates at 5 mV, unexercised). The recipe
  records `chirp_margin`, `chirp_margin_mode` (`auto` or `explicit`) and `chirp_ladder` (`linear` or `geometric`).
- A top chirp under 10% of the ceiling is refused (`--allow-low-top` overrides): the gates scan to the ceiling, so the model
  would never have seen input that loud. This is what an explicit small `--margin` on a high-gain circuit produces.
- `--sweep-peak` = `--sweep-peak-frac × worst-case onset` (default frac **1.3**). Never
  go *below* 1.0: `check_transient_coverage.py`'s default margin requires the transient content
  to reach the worst corner's own onset, and the worst corner's onset *is* worst-case onset by
  definition, so any fraction below 1.0 guarantees that check fails there. It is 1.3 rather than
  a bare 1.0 because the hazard is not sitting *on* the boundary but the **measured** worst being
  below the **true** worst (see the non-monotonicity note above); 1.3 covers the observed
  vertex-to-true-worst ratio from vertex data alone, at no extra probing cost. It is insurance,
  not a substitute for `--sample-grid` — a hotter excitation drives every already-covered corner
  further into saturation, so do not inflate it past what the non-monotonicity demands.

- `--input-ceiling-v V` caps the excitation at the highest input a player can deliver (a hot pickup
  peaks around 1–2 V). Sizing follows the *highest* corner onset, so one corner that clips only at
  a very hot input (an amp's lowest-Volume corner: 6–10 V) otherwise sets the chirps for every
  corner and drives the high-gain ones hundreds of times past their own onset. With a ceiling the
  chirps and the sweep peak are scaled down together, in proportion, so the chirps end at `V`; corners
  whose onset is above it stay below saturation, as they do in use. The ceiling and the scale are
  recorded in the recipe's `sizing` block, and `check_transient_coverage.py` reads it from there.
  Measured on the Fender Twin Reverb (Normal channel): onsets from 0.053 V to 9.68 V, so the
  default sizing would be 19.4 V chirps; a 4 V ceiling gives chirps to 4 V and a 2.6 V sweep peak.
  The ceiling is a judgment, not a measurement: it trades coverage of corners that never saturate
  in use for not over-driving the ones that do.

Then invokes `build_excitation.py` with the derived levels. Refuses to build if any corner's
onset can't be determined, rather than silently building against a partial result (same
"refuse to guess" convention as `preflight.py`/`check_transient_coverage.py`).

```bash
# livespice:
python prepare_excitation.py --backend livespice \
    --config ~/work/parametric-nam-models/pedals/DEVICE/config.toml \
    --sweep-file examples/synthetic-sweep.wav --output ~/work/tmp/DEVICE_excitation.wav

# ngspice-deck:
python prepare_excitation.py --backend ngspice-deck \
    --pedal-dir ~/work/parametric-devices/pedals --module gen_device_ngspice \
    --range "Gain=0.1,0.5,0.9" --range "Tone=0.2,0.5,0.8" --fixed-params "Volume=1.0" \
    --sweep-file examples/synthetic-sweep.wav \
    --output ~/work/tmp/device_excitation.wav
```

**What the recipe records about its own sizing** (`recipe["sizing"]["inputs"]`, added 2026-09-28,
see `sizing_inputs.py`): the circuit's sha256 (the `.schx`, or the deck module), the knob grid
*values* and fixed params, how many interior points were probed (`sample_grid`), and the onset
cache's own conditions string (oversample, iterations, capture chain, solver revision) for
forensics. The whole grid is recorded, not just its min/max, because interior points are drawn
from every knob's full value list — editing an interior value changes what was probed. This is
what lets a recipe say whether it still matches the config beside it. A grid or fixed-param
difference means the sizing is not evidence about this grid; a circuit-hash difference alone is
only advisory, since any `.schx` edit changes a content hash including ones that don't move
saturation onset. Recipes sized before this field existed simply lack it and read as "unrecorded",
not stale; re-running this tool adds it. `gate_config.py` (below) is the first consumer.

**`--peak-max-v`** (default 40, the sweep ceiling `find_saturation_point` hunts within) needs to
sit well above the true onset or you read a false onset off your own probe's ceiling instead of
the real plateau — caught directly on the MOSFET-clipping pedal: `--peak-max-v 10` reported a suspicious
9.947V onset (right at its own ceiling); re-measuring at `--peak-max-v 25` gave the real,
comfortably-interior 7.836V. 40V suits an amp; use something like 3–5V for a small pedal circuit.

Running `check_transient_coverage.py` afterward is still worth doing as an independent gate — a
clean result is *expected* (this tool derives its levels from the same onset numbers that check
verifies against) but **not guaranteed**: both are sampling a non-monotonic function, so the
grid's true worst corner need not be one either of them probed. Two real amp channels failed such
a check (6/43 and 4/43 corners) against an excitation whose peak had been hand-picked rather than
measured at all.

## `gate_config.py` — run the pre-generation gate, record that it passed

Sequences the checks that have to happen between `scaffold_config.py` and generation, and
writes a sidecar proving they passed for *this* circuit, grid and excitation. Design and
rationale: [config-gate-proposal.md](config-gate-proposal.md). It is a thin sequencer over the
tools below; it changes nothing about what any of them checks.

```
python gate_config.py --config device.config.toml [--sweep-file examples/synthetic-sweep.wav]
python gate_config.py --config device.config.toml --dry-run    # what would run, and why; writes nothing
python gate_config.py --config device.config.toml --verify     # run nothing; exit 0 only if a passing sidecar still matches
```

**Steps, stopping at the first failure:** (0) `grid_adequacy.py`, *only* with `--check-grid`, and
check-only — never `--apply`, which rewrites the grid and would stale a sizing that already ran;
(1) `prepare_excitation.py`, only when needed; (2) `check_transient_coverage.py`;
(3) `preflight.py`. A step with no mode for the config's backend is recorded as **skipped, with
the reason**, never silently dropped. `check_input_headroom.py` is not part of the gate — it
only warns, and step 2 is the real test of the same question.

**When the excitation is re-sized** (`--resize auto`, the default). Sizing is slow, so it is not
done speculatively: it runs if the wav is missing, or if a *previous* gate sidecar exists whose
sizing fingerprint no longer matches (circuit, grid, oversample, backend or solver changed).
With no previous sidecar the gate falls back on the recipe's own `sizing.inputs` block (below):
a **grid or fixed-param mismatch** forces a re-size, a **circuit-only mismatch** is advisory (kept,
and noted — step 2 decides), and a recipe with no such block (anything sized before it existed) is
trusted with step 2 deciding. A prior gate outranks the recipe. `--resize always|never` override;
`--sweep-file` is needed only if a re-size happens and the recipe's recorded source is gone.

**The fingerprint** is a hash of the `.schx` (or deck module) *content*, the excitation wav
*content*, knob ranges / fixed params / knob kinds, and the config keys that change what the checks
measure (`oversample`, `backend`, `conv`, capture chain, …), plus the solver's source revision.
Content, not paths, so it survives the differing layouts across machines. Training
hyper-parameters (`epochs`, `lr`, `widths`, …) are deliberately excluded. The sidecar keeps the
components too, so a stale gate names what changed (`sizing.schx_sha256`, `excitation_sha256`, …).
It is also recomputed at the end and must match the value after sizing, so a circuit edited
while a long gate was running fails the gate instead of passing on stale inputs.

**Sidecar:** `<config>.gate.json` beside the config (`foo.config.toml` → `foo.config.gate.json`),
written on pass *and* on failure (`status`, `failed_step`, `reason`). `--verify` accepts only a
passing one. **Exit status:** 0 passed, 1 a check failed, 2 could not run.

**Wired into `run_pipeline.py` and `distribute_pull.py --tool gen_dataset`** (2026-09-28):
both call `--verify` before generating and **WARN, not refuse**, when it's missing or stale —
`--require-gate` opts a run into aborting (exit 2) instead, and `--skip-gate-check` silences the
check entirely. Warn-only is deliberately the default while the gate is adopted; see
[implementation-roadmap.md](implementation-roadmap.md) item 3 for the plan to flip that default.
`distribute_pull.py` checks once on the controller against `--config` as given, before any
worker is dispatched.

**Fleet mode** (2026-09-28, [config-gate-proposal.md](config-gate-proposal.md)'s fleet section,
[implementation-roadmap.md](implementation-roadmap.md) item 8): `--workers host1,host2`
(mirrors `sync_findpeak_cache.sh`'s own flag) or `--inventory [PATH]` (every host
`fleet_inventory.py --probe-hosts` recorded, using each one's own `repo` field) opts a run in.
`--check-grid` and the transient-coverage step then dispatch via `distribute_pull.py --tool
grid_adequacy`/`--tool check_transient_coverage` instead of running single-machine, bracketed
by `sync_findpeak_cache.sh` once before and once after; the excitation `.wav` — gitignored,
never carried by `git pull` — is rsynced to every worker's own repo-relative path right after
sizing (this is the piece that closes the "says nothing about whether a worker's own checkout
has the sized excitation synced" gap the paragraph above used to flag). Sizing and preflight
stay single-machine.

```
python gate_config.py --config device.config.toml --workers mac-1,linux-1 --check-grid
python gate_config.py --config device.config.toml --inventory --dry-run   # preview the fleet dispatch
```

`distribute_pull.py`'s own exit code only reflects whether every shard *dispatched*, not
whether the merged grid/transient *verdict* passed, so fleet mode re-runs the same merge
command `_collect_grid_adequacy`/`_collect_check_transient_coverage` already run internally,
against the shard files they collected, and gates on that. A dispatch failure and a
dispatched-but-failed verdict are recorded as distinct sidecar steps (`grid-dispatch` vs
`grid`, `transient-dispatch` vs `transient`).

Building this found two real bugs, both via actually running it: `check_transient_coverage.py`
wasn't in `distribute_pull.py --tool`'s registry at all (added); and its `--emit-onsets` write
didn't `mkdir -p` its target's parent the way `grid_adequacy.py`'s own `--shard-out` write
already did, so a sharded run into a brand-new `--output` directory failed outright (fixed in
`check_transient_coverage.py`). Verified end to end against a real device on `localhost` as a
1-node fleet — every step passed, including a real corner-by-corner transient-coverage report.

## `check_transient_coverage.py` — gate: does the excitation reach saturation everywhere?

Pre-generation gate answering a narrower, more dangerous question than "does the excitation have
enough peak somewhere": does the excitation's **transient-bearing** content — the `--sweep-file`
segment placed at `--sweep-peak`, not just the chirp tail — actually reach saturation at
**every** knob-grid corner?

> That segment is **not** necessarily real playing. The standard capture sweep normally passed
> as `--sweep-file` (TONE3000's own term for this style of file) is itself synthesized
> (frequency sweep + noise-staircase + calibration blips); its ~22 dB crest factor comes from
> that structure, not from musical dynamics. A genuine playing recording works equally well but
> is not required. See `build_excitation.py`'s docstring. What matters to this check is only
> that it is the crest-bearing part.

This is not hypothetical — it's the exact failure this tool was built to catch. The tweed-style amp's
`--sweep-peak` had been chosen for input-signal realism, not cross-checked against the
measured onset, so that `--sweep-file` content stayed in the *linear* region at every corner tested
while only the chirp (a smooth tone, no attack shape) crossed into saturation there. The network
never saw a transient and saturation together at that corner, and ran open-loop when a real one
eventually arrived.

For every corner (same set `prepare_excitation.py` uses above) **and the same `--sample-grid`
interior points**, finds that corner's own saturation onset (`find_saturation_point.py`) and
compares it against the excitation's transient peak. Exit status is nonzero if any corner fails,
so a generation script can gate on it.

`--input-ceiling-v V` (default: the value in the excitation's recipe, backend `acm` only): a corner
whose onset is above the ceiling passes when the excitation's transient peak reaches the ceiling
itself, instead of having to reach that corner's own onset. Corners with an onset at or below the
ceiling are checked as before.

The interior budget defaults to the one `scaffold_config.py` hands `prepare_excitation.py`, from
a single shared definition, so **the gate is never weaker than the sizing that produced the
excitation it is checking**. It probed corners only until 2026-09-04, which meant an excitation
sized against 104 points was re-checked against 40 — a verifier weaker than its own input reads
as confirmation while checking less. `gen_dataset_from_schx.py` runs this same gate before
generating, with the same knob-count-scaled interior budget.

```bash
python check_transient_coverage.py --config ~/work/parametric-nam-models/pedals/DEVICE/config.toml \
    [--transient-peak 0.2] [--margin 1.0] [--oversample 8] [--iterations 256] \
    [--json report.json] [--no-cache] \
    && python gen_dataset_from_schx.py ...
```

`--transient-peak` (the excitation's transient-bearing `--sweep-file`-segment peak, in volts at
V0dBFS=1) is
auto-read from the excitation's `<stem>.recipe.json` sidecar (`build_excitation.py`'s
`args.sweep_peak`, or its pre-2026-09-10 name `args.realistic_peak` for an older recipe) if
present; otherwise it's **required** — this tool refuses to guess it
from the raw audio rather than silently mis-slicing the file's sweep/chirp boundary.
`--margin` (default 1.0) is how far past each corner's own onset the transient peak must reach.
For a hand-written ngspice deck with no `.schx` at all, `--backend ngspice-deck` takes the same
`[knobs]`/`[fixed]`/pedal-dir/module/probe-node TOML convention as `preflight.py`/
`prepare_excitation.py`.

### Metadata and bookkeeping fixes (2026-12-24 review)

- **Level metadata in baked and standard `.nam` files.** `nam_standard` dropped `loudness`, `gain` and `input_level_dbu`, so a stock plugin
  played every baked tone uncalibrated. `input_level_dbu` and `loudness` are now carried over; `gain` only when the baked setting is the
  model's defaults (it was measured there and is not true elsewhere).
- **Export gain.** `param_train.py` measured it at 0.5 on every knob (outside a knob bounded `[0, 0.4]`, and not the default of a pedal
  whose default is off-centre) over the first 10 s of the excitation (mostly lead silence). It now uses the declared defaults, else the
  range midpoint, and starts where the signal does.
- **`param_train.py` and the C++ trainer keep no best from an epoch whose weights were rolled back** (the ESR belonged to the weights the
  rollback replaced). A resumed C++ run seeds its export gate with the checkpoint's best, and warns when the gate had nothing to score.
  `export_checkpoint.py` defaults to the best weights when the checkpoint has them, and a `None` state is a clean error.
- **Holdout block exactly one crop long** no longer crashes the first validation (`rng.integers(0, 0)`).
- **48 kHz** is checked: a dataset whose `sweep.wav` is at another rate is refused (the trainer, export and gates all assume 48 kHz).
- **`record_run.py`**: `upsert` holds a lock and replaces `runs.csv` atomically (two pipelines finishing together could lose a row or leave
  a truncated file); a run resumed on another day replaces its row (the id's date is metrics.csv's mtime; the circuit and checkpoint hash
  identify the run); a new `exported_epoch` column records the export gate's pick, which can differ from `best_epoch` (the minimum over
  `metrics.csv`).

### Dataset generation fixes (2026-12-24 review)

- **Index order.** `combine` and the resume listed renders with `sorted(rglob)`, which is lexicographic on the path: from 10,000
  combinations `sig/100/...` sorted before `sig/11/...` and row i of `outputs.npy` was no longer combination i. Both now go through
  `gen_dataset_from_schx.sig_files`, which sorts by index and ignores a killed renderer's `NNNNNN.tmpPID_TID.npy` (it crashed every
  resume and collect with a `ValueError`).
- **Short datasets.** `combine` refuses a dataset with fewer renders than the `combination_count` in its `config.json`. `distribute_pull.py`
  counts chunks still queued when every worker is quarantined as failed (they were neither completed nor failed, and the run exited 0),
  exits non-zero when the collected dataset is inconsistent, and a generator run with any failed combination exits 1 so the chunk is
  requeued instead of counted OK.
- **Collect.** A requeued chunk can leave an `ok=0` row on one worker and the `ok=1` row on another; `merge_params` keeps the success
  whatever the file order. `--repair-missing` sets an orphan render (no `params.csv` row) aside as `NNNNNN.npy.orphan` first, because the
  renderer skips an index whose `.npy` exists, so the repair used to render nothing. The chunk-aliasing warning fires on a shared factor
  (6 chunks against a 4-value axis), not only on exact divisibility.
- **Edge corners.** With an edge budget smaller than the 2^K hypercube corners, they are drawn at random rather than the first few in
  product order (which all had the first knobs low).
- **Captures.** `gen_dataset_from_captures.py` refuses a wet capture that covers under 98% of the sweep after alignment (it was padded with
  silence and trained as the target), and resamples a `.nam` model's output back to the dataset's rate.
- **`repair_dataset_glitches.py`** stops when more than `--max-patch-frac` (2%) of a row would be patched (that is a different render, not a
  glitch), and `--force` now works: the second backup is `outputs.pre_repair.2.npy`.
- **`shard_ctl.py status`** counts renders in `sig/NN/` (it globbed `sig/*.npy` and always said 0).

### Config consistency (2026-12-24 review)

- **`random = N` draws from `bounds`, not `[knobs]`.** The generator samples from `--bounds` (default 0..1 per knob) and never reads
  `--range`, while the gate, the sizing and every check use the `[knobs]` min and max. `run_pipeline.py` now gives a knob with no bound
  its `[knobs]` min/max, and stops on a bound that disagrees with them or names a knob that is not in `[knobs]`
  (`pipeline_config.reconcile_bounds`). A Dumble Master of `[0.2, 1.0]` with `random` and no `bounds` used to be drawn over 0..1.
- **The gate fingerprint** now also covers `bounds`, `random`, `gang`, `steps`, `edge_fraction`, `values`, `defaults`, `speaker`, `koren`,
  `ot_damp`, `ot_snub`, `nfb_comp`, `input_upsample` (sizing) and `transient_margin`, `transient_peak`, `skip_transient_check` (check):
  editing any of them after a pass makes `--verify` refuse, and re-sizes the excitation. Existing `.gate.json` sidecars are stale once.
  `transient_margin` and `transient_peak` are passed to the gate's transient check (it ran at the tool's defaults).
- **A train-only run checks its dataset.** `--stages train` (or `combine,train`) refuses a dataset whose recorded excitation hash or
  knob bounds no longer match the config, unless `--accept-changed-settings`.
- **Probes at the trained range.** `measure_truncation.py` probes each knob at its trained min, max and centre (it used 0, 0.5, 1) and
  renders with the `[fixed]` controls pinned; `check_input_headroom.py` measures the onset at the centre of each trained range.
- **`prepare_excitation.py`** says when the default extras (held levels, dense bursts, low and mid tones) are left out because the
  automatic attack bursts are off.
- **`scaffold_config.py`** quotes a knob name that contains a dot.

## `check_input_headroom.py` — warn if the excitation doesn't get loud enough (manual)

Not run by `run_pipeline.py`: `check_transient_coverage.py` above tests the same question at the
grid's corners and stops the run. This is a quick look at one point. It answers a narrower question:
at *default* (0.5) knob settings, does the excitation's peak reach this device's own measured
saturation onset (`preflight.py --find-peak`)?

A dense knob grid (`grid_adequacy.py`) is a completely different question from an excitation
that gets loud enough — a model can only learn what's in the data, and a perfectly-dense grid
rendered entirely in the device's linear region still teaches it nothing about saturation. This
gap went unnoticed on TAD Blackface 85 Reverb (2026-07-31) until someone asked "was this
checked?" after the config was otherwise fully measured.

```bash
python check_input_headroom.py --config ~/work/parametric-nam-models/pedals/DEVICE/config.toml
python check_input_headroom.py --config ~/work/parametric-nam-models/pedals/DEVICE/config.toml --margin 0.9
```

**WARN, not a gate:** a low ratio can be a real gap *or* a genuine high-headroom device. The probe
uses default knob settings, not the grid's own hottest corner, so a knob that changes how hard the
excitation drives later stages can have a much lower onset at the grid's extreme. TAD Blackface was
such a false positive: it has dense nonlinear behaviour at **low** Volume rather than at high input
level. Treat a WARN as "go check the grid's hot corner". `--margin` (default 0.8) sets the threshold.

For the every-corner, hard-gate version of this question, use
`prepare_excitation.py`/`check_transient_coverage.py` above.


## `shard_ctl.py` — start / status / stop one shard, addressed by its output directory

A dataset generation is normally launched and forgotten, then needs to be stopped hours
later — often from a different shell, on a machine reached over ssh. Naming it by pid does
not survive that. This names it by its **output directory** and keeps the mapping itself.

```bash
./shard_ctl.py start  --output ~/runs/dev/shard1 -- --backend livespice --schx ... --shard 1-1/3
./shard_ctl.py status --output ~/runs/dev/shard1
./shard_ctl.py stop   --output ~/runs/dev/shard1
```

Everything after `--` is forwarded to `gen_dataset_from_schx.py` verbatim; `--output` is
supplied for you.

**Why not `nohup ... &`.** That leaves a shell wrapper holding the renderer. Killing the
wrapper re-parents the renderer to init and it keeps going — with whatever code it started
with, still holding its generation lock, still writing to its log. During the Mesa Orange
gain/master run an orphan like that spent twelve minutes writing stale-metric results into
a log a replacement run had already truncated, and the interleaved output read convincingly
like a caching bug. `start` uses `start_new_session=True` and records the pgid, so `stop`
signals the **group** and children die with the parent.

- **`stop` verifies.** SIGTERM to the group, wait `--grace` (default 30 s), escalate to
  SIGKILL, then confirm no survivors. It never deletes the output directory: a re-run
  resume-skips what finished, so there is usually nothing to clean.
- **pid-reuse guard.** A recorded pgid can be recycled — most likely after the reboot that
  ended the original run. Before signalling anything, the target's cmdline is checked
  against a recorded marker; a recycled number reports "gone or recycled" and is left alone.
- **Logs are never reused.** Each run writes `<shard>-<host>-<timestamp>.log`, *beside* the
  output directory rather than inside it, so clearing a shard does not destroy the record of
  why you cleared it.
- **Unbuffered.** The renderer is launched with `-u`. stdout to a file is block-buffered, so
  without it a shard can be 20 of 24 combinations in with a one-line log — the coverage
  gate's verdict and all progress invisible until exit. (`FAILED` goes to stderr and always
  appeared, which is why this hid for a while.)

Single-machine. For fanning one grid across several hosts see `distribute_pull.py` below;
[per-item-sharding-proposal.md](per-item-sharding-proposal.md) proposes making that use this
per slot.

## `distribute_pull.py` — hand rendering chunks out as workers free up

> Where this is heading — a pull-based queue and a dashboard — is written up in
> [fleet-deployment-proposal.md](fleet-deployment-proposal.md); most of the earlier steps
> (mesh SSH's substitute, the generated fleet inventory, dispatch-time version verification,
> per-item sharding) are now implemented — see
> [implementation-roadmap.md](implementation-roadmap.md).

**Takes the same `--config` as `run_pipeline.py`.** One description of a device, whether it
renders on one machine or four:

```bash
# single machine
python run_pipeline.py     --config device.config.toml --workspace ~/runs/device_run1

# sharded across a fleet — same config, same device
python distribute_pull.py  --config device.config.toml \
    --worker host-a:~/work/parametric-nam:10 \
    --worker host-b:~/work/parametric-nam:10 \
    --chunks 41 --output '~/device_ds' --collect ~/runs/device_run1/dataset
```

It expands the config into the renderer's `--backend`/`--schx`/`--input`/`--knobs`/`--range`/
`--fixed-params`/`--oversample` using `run_pipeline.py`'s own loader, so the two paths cannot
drift. Anything after `--` is appended and wins, so `-- --oversample 4` still overrides the
config without editing it.

`schx` and `input` are rewritten **relative to the repo**, because each worker runs from its
own checkout and homes differ across a fleet (`/Users/alice`, `/Users/bob`, `/home/alice`) —
an absolute path from the controller can be a *different user's* home on a worker. Keep the
device files in a sibling directory of the repo and this is automatic; the tool warns when a
path is too far outside to travel.

> Before this existed, the sharded path took eleven hand-written renderer flags. The Mesa RED
> launch omitted `--backend` — whose default was then `cpp`, now `livespice` — and all four workers quarantined in
> under a second.

> **`distribute_gen.sh` is deprecated.** `distribute_pull.py` replaces it,
> including `--sync-file` (below), and is dispatch-time-verified and inventory-aware. The one
> thing it does not copy is `--weights` (a static split by numbers you supply): pull scheduling
> measures throughput instead of needing it stated. The shell script is kept only until
> nothing references it; it does not use `ssh_target.py`, so it ignores per-host
> `user`/`port`/`identity_file` from the inventory.

`distribute_gen.sh` splits the grid **once**, up front, by core count or `--weights`, and each
worker keeps its slice. That only works when every worker's throughput is known in advance *and
stays constant*. On a 648-combination run neither held: one Linux box managed 43.8 combos/hr and
finished early then idled, while a laptop sharing the machine with an unrelated training run
managed 7.6 and still had 8.9 h left — a thing no core count could have predicted. Static
sharding turned a 1.6 h job into an 8.9 h one.

This cuts the grid into chunks expressed as ordinary `--shard i-i/N` specs and dispatches one at
a time to whichever worker is free, so a fast worker simply takes more. No throughput estimate is
needed anywhere: the schedule *is* the measurement.

```bash
python distribute_pull.py \
    --worker host0:/path/to/parametric-nam:8 \
    --worker host1:/path/to/parametric-nam:10:DOTNET_ROOT=$HOME/.dotnet \
    --chunks 31 --collect ~/my_dataset \
    -- --backend livespice --schx "..." --input "..." --range "Gain=..." ...
```

Four things that are easy to get wrong:

- **A *slow* worker is invisible unless you watch combinations, not chunks.** The scheduler
  streams each worker's output and parses the renderer's own per-combination progress line,
  so it knows who is producing and who is not. Judging that correctly needs **two** baselines,
  not one:

  *Startup* — from chunk start until a worker's first completion. Producing nothing here is
  normal, because the renderer runs its transient-coverage gate first, and on a cold
  saturation-onset cache that is ~100 min on a full amp. Judged against the fleet's median
  time-to-first-combination, floored by `--slow-startup-floor-min` (90).

  *Steady* — after the first completion, judged on **rate** (completions ÷ elapsed), floored
  by `--slow-steady-floor-min` (30). Rate rather than the gap between arrivals, because
  `--workers N` renders concurrently and completions land in a **burst**: ~25 min of parallel
  work, then eight finishing within seconds. Inter-arrival gaps of `[25 min, 0.3 s, 0.2 s, …]`
  have a median near zero, which is how an earlier version of this check derived "0.3
  min/combo" and killed a healthy worker sitting in a legitimate coverage gate.

  Both baselines are medians, so one pathological host cannot raise the bar it is judged
  against, and neither exists until `--slow-min-samples` worker-chunks have contributed.
  Abandoning a chunk **kills the renderer on the worker**, matched on its unique `--shard`
  argument, and clears the lock — killing only the local ssh client leaves the remote process
  reparented to init, still holding the renderer's exclusive generation lock, so every
  later chunk on that host fails instantly and quarantines it. (That lock lives in
  `~/.cache/parametric-nam/locks/`, keyed on the resolved output path, **not** inside the
  output directory: `flock` is held on an inode, so when the file lived in the output dir
  a `rm -rf` to clear a shard for restart unlinked it without releasing anything, and the
  next process locked a fresh inode at the same path and ran alongside the first. A
  `.generation.lock.info` breadcrumb inside the output dir points at the real one and is
  safe to delete.) `shard_ctl.py stop` does this correctly for a local run. `--slow-mult 0` disables the
  whole check.

- **`--collect LOCAL_DIR` — use it.** The scheduler renders; gathering is the other half. `sig/`
  merges cleanly because its filenames are the **global** grid index, but `params.csv` is one
  file *per worker* holding only that worker's rows, so rsyncing each output dir onto one path
  leaves you the last worker's metadata describing the whole grid. `--collect` copies every
  worker's `params.csv` to a private name *before* any `sig/` transfer and writes the merged file
  *last*, which is correct even when a worker is localhost and its output dir **is** the merge
  target. (`gen_dataset_from_schx.py --combine` hard-fails on a row/`.npy` mismatch, so a botched
  merge fails loudly rather than training on a hole — but it is a backstop, not a plan.)
- **Pick `--chunks` coprime with your knob-axis sizes.** Modulo sharding steps by `chunks`, so an
  axis of cardinality `c` is *constant* inside every shard whenever `c` divides `chunks`. The
  dataset is unaffected — the union of shards is still the whole grid — but
  `gen_dataset_from_schx.py`'s own per-shard knob-sensitivity check goes blind and reports the
  frozen knob as `RMS varies only 0.00% — knob may have no effect`, which reads exactly like a
  dead knob or a `param_map` typo. A prime is the easy answer; the tool warns and suggests one.
- **`--sync-file PATH` — inputs git does not carry.** Repeatable. Pushes each file or directory
  (a directory's *contents* land in that directory) to every worker's checkout at the same
  repo-relative path, before any chunk is dispatched -- each worker's own `DIR`, so layouts
  may differ. `~` in a worker dir is resolved by that worker's shell (rsync does not expand it
  reliably across versions). Names with spaces or parentheses (`Big Muff (v2).schx`) go over
  tar-over-ssh, since rsync's remote-path quoting differs by version. A worker that cannot
  receive *every* path is **excluded with a warning** rather than left in the pool: a worker
  missing an input fails or quarantines every chunk it touches. A missing local path is a usage
  error before any ssh; no worker able to receive everything is also an error. Replaces
  `distribute_gen.sh --sync-file`; `gate_config.py`'s excitation-wav sync uses the same code.
- **The transient check needs the excitation's recipe on every worker.** Each chunk is an ordinary
  `gen_dataset_from_schx.py` run, and that run refuses to start unless it knows the excitation's
  transient peak (the `--sweep-peak` that `build_excitation.py` used): it reads it from
  `<input>.recipe.json` beside the input wav, or from `--transient-peak`. With neither, every
  chunk exits 1 with `Transient check: SKIPPED -- no --transient-peak given and no <name>.recipe.json
  sidecar found`, and after three such failures the worker is quarantined. The input wav is
  normally gitignored, so `--sync-file` it, **and `--sync-file` its `.recipe.json` too**; the two
  must land next to each other. When the input has no recipe (a clip cut for a test, say), pass
  `-- --transient-peak V` after the separator, or `-- --skip-transient-check` to render
  unchecked. This is the same for every backend, `acm` included. A skipped check is not a
  verified one: use it for tests, not for a dataset you will train on.
- **`--collect HOST:DIR` — collect where the dataset will be trained.** A plain `--collect DIR`
  lands everything on this controller; if training happens elsewhere the dataset then crosses
  the network a second time (a 19 GB dataset did exactly that). With `HOST:DIR` the merge and
  the `--combine` happen **on HOST**, and no shard data is written to this machine (only the small per-worker
  `params.csv` files pass through a scratch directory here, removed afterwards). Per shard, in
  order: the worker *is* the sink, so a local copy on that host (no network); else the worker
  rsyncs to the sink itself (`--no-direct-sink` skips this); else, if the worker can't reach
  the sink (nothing guarantees worker-to-worker ssh), the shard is streamed worker → this
  machine → sink as a tar pipe, in one pass, never stored here. Same
  ordering guarantee as a local collect (every `params.csv` is read before the merged one is
  written, and the merged one goes last, so a worker whose output dir *is* the sink can't be
  clobbered) and the same checks, run against the sink's own `sig/`: orphan rows/`.npy`s, the
  exact `--items` count, uniform `.npy` size. The combine runs in the sink's checkout: its
  `--worker` dir if it is also a worker, else `--sink-repo`, else its inventory `repo` (with
  `--inventory`); with none of those the merge still happens and the command to run is
  printed. Only `--tool gen_dataset`, and not with `--repair-missing` (a repair renders
  locally). A local directory whose name contains a colon needs a `./` prefix. Direct
  worker → sink addressing uses the inventory's `address`/`user`/`port`; the controller's
  identity file is not on the worker, so a sink that needs one falls back to the relay.
  `run_pipeline.py` fleet mode still collects locally.
 It drains the queue faster than healthy
  machines can take work — one that could not import a dependency killed 27 of 31 chunks in ~70 s.
  `--quarantine-after N` (default 3) benches a worker after N consecutive failures with no
  successes, and a chunk is not handed back to a host that already failed it.

**Per-item dispatch** (2026-09-28,
[per-item-sharding-proposal.md](per-item-sharding-proposal.md) Phases 1-3,
[implementation-roadmap.md](implementation-roadmap.md) item 6). `--chunk-size 1` replaces the
multi-combination `--chunks` model with K single-item dispatches per worker ("slots", `--slots
K`, default each worker's own `PARALLEL`/core count), each into its own `<output>/slot-K` --
so K concurrent generations never collide on `gen_dataset_from_schx.py`'s exclusive
per-directory lock, which one giant `--workers N`-internal chunk never needed to worry about.
The real item count comes from `--range` in the dispatched arguments (`--items N` overrides,
for a job whose grid isn't expressed that way) and must be derivable or the run refuses to
start -- guessing wrong silently drops combinations, guessing high just wastes ~80ms per empty
dispatch. `--collect` walks hosts × slots and additionally checks the merged row/`.npy` count
against the real item count and that every `.npy` is the same byte size (one device's renders
are uniform length; a size mismatch usually means a truncated transfer).

```bash
python distribute_pull.py --worker host0:/path/to/parametric-nam \
    --worker host1:/path/to/parametric-nam --chunk-size 1 --collect ~/my_dataset \
    --config device.config.toml
```

**Verified against a real target, not just mocks**: two concurrent dispatches into ONE shared
output dir collided exactly as predicted (the second refused, citing the held lock); the
identical dispatch into per-slot dirs did not, both over a real ssh round trip. A real device
(`arbiter_fuzz_face`, 7 combinations, real `ngspice` oracle) rendered twice -- once legacy,
once per-item -- produced byte-identical `outputs.npy` (Phase 5, per-item-sharding-
proposal.md). That run also caught a real bug: per-item mode never created `<output>/slot-K`
before dispatching to it, and the renderer's own disk-space check only falls back one
directory level when `--output` is missing, so a brand-new `--output` path (the common case
for a device's first render) left the slot dir AND its parent missing and raised
`FileNotFoundError`. Fixed with `mkdir -p` per slot before any thread starts. Not done: the
stall-detector floors (`--slow-startup-floor-min`/`--slow-steady-floor-min`) are not
auto-retuned for per-item dispatch's much-shorter expected per-dispatch time -- pass them
explicitly, or a hang waits as long as it would have under the old chunked model.

**Dispatch-time version verification** (2026-09-28,
[fleet-deployment-proposal.md](fleet-deployment-proposal.md) step 3,
[implementation-roadmap.md](implementation-roadmap.md) item 5). Before any chunk goes out, each
worker is checked ONCE (not per chunk): its `git rev-parse HEAD` must match the controller's,
and — self-invoked on the worker's own checkout, so this stays in sync with that function
automatically rather than re-implementing its logic remotely —
`prepare_excitation.solver_identity()` must not *determinately* differ (an undetermined
`"livespice:UNKNOWN"` on either side means "couldn't tell", not "different", and does not by
itself refuse). Would have caught the 472-commit-stale checkout the fleet doc records. A
mismatched worker is **excluded from that run**, not an abort of the whole thing; if every
worker fails, the run refuses to start rather than silently rendering with zero workers.
`--skip-version-check` opts out. Does not read item 4's inventory file — `--worker HOST:DIR`
already carries what this needs.

## `fleet_ctl.py` — pull agents, a durable queue, and a dashboard

The alternative to `distribute_pull.py` when the controller must not be a single point of
failure or you want live observability. Workers poll a coordinator, lease one chunk, heartbeat
while it renders, and report. The queue is SQLite (WAL) behind a small stdlib HTTP service;
the coordinator can be killed and restarted mid-render and nothing is lost (agents keep
rendering while it is down and deliver the result afterwards).

```bash
# 1. coordinator (any machine; state in fleet.db, token file is created with mode 600)
python fleet_ctl.py serve -- --db fleet.db --bind 127.0.0.1 --port 8765

# 2. start agents on the workers (ssh: installs the token via stdin, launches with nohup)
python fleet_ctl.py start-agents --worker fw:/path/to/parametric-nam:4 \
    --worker fs:/path/to/parametric-nam:8 --agent-url http://coordinator:8765 --inventory

# 3. submit; args after -- are the renderer's, exactly as for distribute_pull.py
python fleet_ctl.py submit --config device.config.toml --output /data/run1 \
    --chunk-size 1 --wait --collect sink:/data/run1 -- --range Drive=0,1,2

python fleet_ctl.py status --watch        # or open http://coordinator:8765/#TOKEN
python fleet_ctl.py collect JOB --dest sink:/data/run1
python fleet_ctl.py cancel JOB ; python fleet_ctl.py unquarantine WORKER
python fleet_ctl.py stop-agents --worker fw:/path/to/parametric-nam
```

Scheduling rules are the ones `distribute_pull.py` uses: chunks are `i-i/N`; a failed chunk is
retried on a *different* worker (falling back to one that already failed it only when nothing
else is pending); `--retries` bounds attempts; a worker that fails N times in a row without a
success is quarantined (`unquarantine` to reinstate); an expired lease counts as a failed
attempt but does not blame the worker; a job pins this checkout's commit and solver, and an
agent that does not match refuses it (released without spending an attempt, and not offered
that job again). Per-item jobs (`--chunk-size 1`) use one renderer per slot in
`<output>/slot-K`; whole-chunk jobs are served to slot 0 only, with `--workers parallel`.

**Agent behaviour.** The renderer runs in its own process group. A heartbeat every
`--heartbeat-s` reports progress; if the coordinator says the lease is gone the renderer is
killed and nothing is reported; if the coordinator is merely unreachable the renderer keeps
going and the result is retried (up to 15 min). SIGTERM releases the chunk back to the queue
without costing an attempt. Renderers orphaned by a killed agent are cleared before the next
chunk (they would otherwise hold the output lock).

**Collect** reuses `distribute_pull.py`'s `run_collect`, so `--collect [HOST:]DIR`, direct
worker-to-sink rsync, `--no-combine`, `--repair-missing` all behave identically. Only
(worker, slot) directories that actually completed a chunk are read. If a lease is lost late
and two workers render the same item, the merge dedupes on the global index.

**Security.** Bearer token, constant-time compare, plain HTTP. Bind to loopback and reach it
through an ssh tunnel, or use a trusted LAN/mesh VPN; do not expose it. The dashboard page
itself is public and static; it reads the token from the URL *fragment* (never sent to the
server) and polls `/api/status`. Coordinator pacing state (fleet-wide combo rate used to
abandon a chunk that is far slower than its peers) is held in memory only.

## `fleet_inventory.py` — probe hosts, write a reviewable fleet inventory

Roadmap item 4 ([implementation-roadmap.md](implementation-roadmap.md)),
[fleet-deployment-proposal.md](fleet-deployment-proposal.md) §2. Per-host facts (physical
cores, which backends the oracle/simulators support, accelerator/VRAM, repo checkout path)
used to be rediscovered by hand and typed into `--worker HOST:DIR:PARALLEL` flags every time.
This measures them once and writes them to a TOML file, the way `scaffold_config.py` writes a
starting device config: measured and annotated, not asserted.

```bash
python fleet_inventory.py --probe-hosts --worker mac-1 --worker linux-1:~/render/parametric-nam
python fleet_inventory.py --probe-hosts --no-self --inventory ~/my-fleet.toml
```

**Probed, per host:** `cores` (via `cpu_topology.physical_cpu_count` -- not re-derived),
`backends` (filesystem checks mirroring `gen_dataset_from_schx.check_oracle`'s own presence
tests for `livespice`/`ngspice-deck`/`ltspice-deck`), `accelerator`/`gpus`/`vram_gb` (via the
worker's own `.venv` -- the same `torch.cuda.is_available()` → ROCm-vs-CUDA-via-`torch.version.
hip` → `torch.backends.mps.is_available()` order `checkpoint_infer.py`/`param_train.py` already
use), and `repo` (a few candidate paths, plus any hint you gave after the host's `:`). For a
`--worker` target (not the local self entry), also `user`/`identity_file` -- resolved from
**this machine's own** `ssh -G <alias>`, never probed remotely, since the question is "how
would I reach this host", not a fact about the host itself. `identity_file` is recorded only
when exactly one resolves; more than one means nothing is pinned for that alias (OpenSSH's own
built-in fallback list), which isn't a fact worth writing down.

**Remote argv quoting.** SSH does not preserve argv-element boundaries onto the remote host --
everything after the hostname is joined with plain spaces and handed to the remote shell to
re-parse (see `default_ssh`'s docstring). Every probe's argv is quoted per element before it
crosses that boundary (`_ssh_quote`: `shlex.quote`, except a leading `~`/`~user` is left bare so
the remote shell still tilde-expands it). Found the hard way: an unquoted `command -v ngspice`
rejoined into four separate remote-shell tokens and silently mis-ran; the accelerator probe's
raw Python source was parsed as shell syntax outright; and the first (uniform, non-tilde-aware)
fix broke `repo` detection by suppressing `~` expansion entirely. All three are now covered by
tests, and by running `--worker localhost` for real and comparing it to the local self-probe of
the same machine.

**Not probed, on purpose** -- left blank/`false` for you to fill in:
- `train` is always written `false`. Having a GPU does not make a host a good training host
  (it may sleep, or be the controller) -- this is a decision this tool will not make for you.
- `max_render_s` needs an actual timed render; not attempted here.
- `env` gets exactly one heuristic (`DOTNET_ROOT`, if `dotnet` isn't on PATH but is found at its
  conventional install location) -- a non-interactive SSH command doesn't reliably source the
  same profile an interactive shell would, so anything else is left to you.

A host that fails to probe at all (SSH unreachable) is skipped and reported, not written with
guessed values. Re-running `--probe-hosts` **overwrites** the file -- it is a fresh probe, not a
merge, matching the "review the diff, don't hand-edit and then re-probe over it" convention.

**Where it lives:** `~/.config/parametric-nam/fleet.toml` by default (mirrors
`~/.cache/parametric-nam/`'s own "your machine's state, not this repo's content" convention);
`--inventory` overrides it. `load_inventory()` is the loader other tools will use once they
consume it (`fleet_inventory.load_inventory(path=None) -> {name: facts}`, `{}` if the file
doesn't exist -- not an error). See [`examples/fleet.example.toml`](../examples/fleet.example.toml)
for what a filled-in file looks like.

**Consumed via `--inventory`** by `gate_config.py`'s fleet mode (above) and `run_pipeline.py`'s
own fleet mode (below), both through `gate_config.resolve_fleet_hosts`/`repo_dir_for_host` --
one source of truth for fleet-host resolution, not three -- and by `distribute_pull.py` itself
(`--inventory [PATH]`, which those two pass along).

### How each host is reached — `ssh_target.py` (per-host login, address, port, key)

(2026-09-28.) The inventory's `address`/`user`/`port`/`identity_file` are **applied**, not just
recorded. Before this, every ssh/rsync call was `ssh <host-name> ...`, so a host whose login
differed from the others only worked if `~/.ssh/config` on the controller already had a matching
`Host` block. Now `ssh_target.configure()` renders the inventory into an OpenSSH config
(`~/.cache/parametric-nam/ssh/<sha16>.conf`, content-addressed, mode 0600) and **every** ssh and
rsync call in `distribute_pull.py`, `gate_config.py` and `cpu_topology.py` adds `-F <that file>`
(`sync_findpeak_cache.sh` takes `--ssh-config FILE`):

```
Host linux-2
    HostName 10.0.0.7        # only when `address` differs from the inventory name
    User chewie              # per-host login
    Port 2222                # only when not 22
    IdentityFile ~/.ssh/id_ed25519_fleet
    IdentitiesOnly yes       # only alongside an IdentityFile
Match all
Include ~/.ssh/config        # everything the inventory doesn't say still applies (ProxyJump, ...)
```

- **Precedence: the inventory wins** over your own `~/.ssh/config` for the fields it sets (ssh
  takes the first value it finds). To fall back to `~/.ssh/config` for a field, delete that
  field from the inventory. A host with none of these fields gets no block.
- **Opt-in, per invocation.** `distribute_pull.py` without `--inventory` is byte-for-byte the
  old plain `ssh HOST`. `gate_config.py`/`run_pipeline.py` fleet mode pass `--inventory` through
  whenever the inventory file exists.
- **Repo path is per host too:** each worker's `repo` (inventory) becomes that host's own
  `--worker HOST:DIR`; hosts need not share a layout.
- **Aliases need no `~/.ssh/config` entry.** An inventory host name that ssh can't resolve on
  its own works, because `HostName` comes from `address`.
- **Not covered:** `distribute_gen.sh` (deprecated; use `distribute_pull.py`) and
  `fleet_inventory.py --probe-hosts` itself (which is where the values come from: it asks
  `ssh -G`, so probing uses your ssh config). `port` is recorded by the probe only when not 22.
- A worker spec is still `HOST:DIR[:PARALLEL[:ENV]]` split on `:`, so an IPv6 literal or
  `host:port` can't go in the spec -- put those in the inventory (`address`/`port`).

## `run_pipeline.py` fleet mode — STEP 2 dispatched across a fleet

(2026-09-28, config-gate-proposal.md's "Should run_pipeline.py decide shard-vs-local" section,
[implementation-roadmap.md](implementation-roadmap.md) item 9.) `--fleet-workers
host1,host2,...` (a plain host list -- **not** `--workers`, which already means this
pipeline's own single-machine render concurrency and is forwarded to
`gen_dataset_from_schx.py` unchanged) or `--inventory [PATH]` (every host
`fleet_inventory.py --probe-hosts` recorded) switches STEP 2 from rendering single-machine to
dispatching via `distribute_pull.py --tool gen_dataset` across the named hosts. **Requires
`--config`** — fleet dispatch reuses `distribute_pull.py`'s own `--config` expansion
(`gen_args_from_config`) rather than re-deriving `gen_cmd`'s ~40 flags a second time, and that
expansion has no equivalent for a config-less, hand-typed-flags invocation.

```bash
python run_pipeline.py --config device.config.toml --workspace ~/runs/device_run1 \
    --fleet-workers mac-1,linux-1
python run_pipeline.py --config device.config.toml --workspace ~/runs/device_run1 \
    --inventory --fleet-chunk-size 1   # per-item dispatch across every inventoried host
```

Each worker gets its own namespaced scratch directory under
`~/.cache/parametric-nam/pipeline-fleet/<config-stem>` (separate from `gate_config.py`'s own
`gate-fleet` namespace, so the two fleet modes never collide on the same host) --
**`--collect` is the run's own local `dataset_dir`**, the same directory STEP 3 (Combine)
already expects results in. `--no-combine` is always passed to the dispatch, so combining
stays the ONE code path (STEP 3, run once) regardless of whether STEP 2 rendered
single-machine or fleet. `--fleet-chunks`/`--fleet-chunk-size` forward to
`distribute_pull.py`'s own `--chunks`/`--chunk-size` (per-item dispatch, Phases 1-3) when
given; omitted, distribute_pull.py's own defaults apply.

**A real bug found building this**, not a hypothetical: `distribute_pull.py`'s legacy
(non-per-item) dispatch never created `--output` on the worker before dispatching to it --
harmless as long as `--output` (or its parent) already existed, which every prior manual
invocation happened to have, but this fleet mode's own fresh `pipeline-fleet` namespace never
existed anywhere before, and `gen_dataset_from_schx.py`'s disk-space check
(`shutil.disk_usage`) raised `FileNotFoundError` outright before any render started. Fixed
with an `ssh ... mkdir -p` per worker before dispatch, the same fix per-item mode's own slot
directories already had (see `distribute_pull.py`'s per-item dispatch section above).

## `sync_findpeak_cache.sh` — warm the onset cache across a fleet before sharding

```bash
./sync_findpeak_cache.sh --workers host1,host2,host3 [--dry-run]
```

Gathers `~/.cache/parametric-nam/findpeak/` from every worker into this machine's own cache,
then scatters the resulting union back out to all of them — so every machine ends a sync
holding the same set of measured saturation onsets, instead of each one only knowing what it
personally computed. `--dry-run` runs the gather phase with rsync's own `--dry-run -v` and
stops before scattering anything, so it's safe to preview what a sync would pull in.

Run it **before** dispatching a sharded `prepare_excitation.py`/`check_transient_coverage.py`
sizing pass, or a `distribute_pull.py --tool gen_dataset` run (whose renderer runs the same
transient-coverage gate internally, against the FULL corner set, on every single chunk — see
that tool's own `--corner-workers` help). Without this, a pull-scheduled chunk that lands on a
machine other than the one that originally measured a given corner pays the full onset-search
cost again, once per machine until that machine's own cache fills in from its own chunks
(observed directly, 2026-09-21: a Ceriatone Muchless Captain Reverb generation run re-derived
the same ~100-minute-cold onset search independently on multiple workers before this existed).

Discovers each worker's own `$HOME` via a live `ssh $w 'echo $HOME'` rather than assuming `~`
resolves the same way everywhere — this fleet's workers span `/Users/chewie`, `/home/gene`,
and others, and a hardcoded prefix would silently miss or misplace a worker's cache. Uses
`rsync --ignore-existing` on every leg: an entry already present at the destination, under
either side of the sync, is never re-transferred or overwritten, so nothing already correct
can be clobbered.

**Safe to run blind — no solver-build check needed here**, unlike `merge_onset_shards()`/
`merge_truncation_shards()`. Every findpeak cache entry's own key already folds in the
oracle's `solver_identity()` (every `_setup()` branch in `prepare_excitation.py` builds its
`cache_extra` with `|solver=<identity>` before calling `findpeak_cache_key()` — confirmed via
`tests/test_prepare_excitation.py::TestSetupLivespiceSolverIdentityInCache`), so a rebuilt
oracle or a different revision on another machine simply produces a different cache file, never
a colliding one. The merge is a pure, content-addressed union of small immutable JSON files —
there is no such thing as a conflicting entry, only a missing one. This was an OPEN
prerequisite as of `docs/fleet-deployment-proposal.md` §4a and `docs/per-item-sharding-
proposal.md`'s closing section; both were closed the same day this script was built (2026-09-21).

**A separate assumption this script inherits, not one it introduces**: cross-machine
reproducibility of the underlying renders themselves. Measured bit-identical across five
repeats on ONE machine (Mesa Orange, oversample 8) — circumstantial, not yet a full-precision-
verified agreement across ARM/x86. If a rendering bug is ever traced to platform-specific
float behavior, syncing the onset cache is exactly the mechanism that would spread a
platform-specific wrong answer fleet-wide — worth keeping in mind before scheduling this
unattended (see `docs/per-item-sharding-proposal.md`'s "Determinism" section).

**Not scoped to one circuit** — it syncs the whole cache, including every past device's entries
a host has ever accumulated. Harmless (content-addressed) but not free: verified moving 291 new
entries into a 1671-entry union across 3 hosts when this script was built, and separately (this
session, using a since-reconciled duplicate implementation before this one was found already
committed) 2726 entries across 4 hosts — both took seconds, so fine at this fleet's size;
revisit if the cache grows enough for that to change.

## `gen_dataset_from_schx.py` — generate the dataset

Simulates the circuit across knob combinations, one WAV per combination, then combines
them into `outputs.npy`.

```bash
# List the pots/switches in a schx:
python gen_dataset_from_schx.py --backend livespice --schx "<circuit>.schx"

# Grid sweep (factorial — fine for 1–3 knobs):
python gen_dataset_from_schx.py --backend livespice --schx "<circuit>.schx" \
    --knobs drive,tone --range "drive=0,0.5,1" --range "tone=0.2,0.5,0.8" \
    --input guitar.wav --output <ds> --dry-run   # check combo count + disk first

# Random sampling (for high knob counts — grids explode past ~3 knobs):
python gen_dataset_from_schx.py --backend livespice --schx "<amp>.schx" \
    --knobs gain,bass,mid,treble,master --random 200 \
    --bounds bass=0.15,0.85 --bounds mid=0.15,0.85 --bounds treble=0.15,0.85 \
    --input guitar.wav --output <ds>

# Combine per-combination WAVs into outputs.npy:
python gen_dataset_from_schx.py --combine <ds>
```

- **`--random N`** samples N points in the knob hypercube (+ deterministic boundary
  **anchors** so extremes are covered; `--no-anchors` to skip). `--edge-fraction F` (config key `edge-fraction`, default 0) spends that share of N on the hypercube
  edges instead of uniform points: all 2^K corners (K <= 8), then points with 2 to 4 knobs snapped to a bound and the rest
  uniform. The total stays N. Use it when K is large: uniform samples almost never sit on a bound for several knobs at once,
  and those edges are where a model is weakest (Joyo American Sound, 6 knobs: `random = 1800`, `edge-fraction = 0.17` gives
  64 corners and about 240 multi-knob edge points). FiLM interpolates
  between them — far better than a coarse grid for >3 knobs. Seeded (`--seed`) and
  extensible.
  **Distinct settings (2026-12-26):** every anchor, corner and edge point is checked against the settings already
  drawn, and a repeated draw is redrawn (up to 1000 tries), so `N` means `N` distinct settings. Before this fix the snapped
  edge points repeated the corners: with 2 knobs every snapped draw is a corner, so a 60-point set held only 50 distinct
  settings and `--combine` refused it (identical audio at repeated settings).
- **`--bounds KNOB=lo,hi`** restricts a knob's sampled range (e.g. keep a tone pot in
  its usable band, or a hot gain pot out of a divergent regime). Recorded in the
  `.param.nam` so the host maps the knob to the real trained domain.
- **`--max-crest`** (default 50) fails any combination whose output crest factor
  (peak/RMS) exceeds it — a scale-invariant detector for numerical divergence that
  RMS/length checks miss.
- **`--fixed-params k=v,...`** pins controls not being swept; **`--speaker`** selects a
  speaker tap. Knob order in `--knobs` = knob order in the `.param.nam`.

**Ganged (multi-section) pots:** `livespice_cli` drives **every** pot/switch whose
`Name` matches the swept knob. To model a mechanically-ganged control (e.g. a dual-gang
Gain), give both `Circuit.Potentiometer` components the **same `Name`** in the `.schx`;
`--knobs Gain` then moves both wipers in lockstep, and the knob appears once downstream.

**Typical generation time** scales with circuit complexity, `--oversample`, and backend —
there's no universal number, but two real measured points: a simple pedal-scale circuit
renders a combination in low single-digit seconds under the default `livespice` backend,
while a high-gain amp head — a 6-stage preamp cascade + 4-tube power amp with whole-amp
sag — took **~75 min for a full combination-batch** on the same backend. The
`--timeout-mult` flag's per-combination timeout ceiling is built around `oversample 8`
costing up to **40x realtime** (100s of audio → 4000s) for the hardest corners, since some
real operating points (e.g. a very low-gain setting) are a genuine 20-40x slower than that
circuit's own typical corner without ever actually diverging.

**`--backend ngspice` can be dramatically slower than the above, or fail to converge at
all** — it's the adaptive-timestep tradeoff; see [Backends](backends.md) for the measured
numbers (a real 2.7x-slower case and a real total-non-convergence case).

## `render_ngspice_deck.py` — render a hand-written ngspice deck's knob sweep

```bash
python render_ngspice_deck.py --pedal-dir ~/work/parametric-devices/pedals \
    --module gen_ocd_ngspice --probe-node OUT \
    in.wav --grid Gain=0,0.5,1 Tone=0,1 Volume=1.0 --outdir caps/
```

For a device whose circuit is a hand-written ngspice netlist (`gen_<device>_ngspice.py`, kept
in a private devices repo, exposing `build_deck()`/`KNOB_NAMES`) rather than a `.schx` — the
same situation `--backend ngspice-deck` addresses on `preflight.py`/`prepare_excitation.py`
below, and for the same reason: the `.schx` format itself has no component for whatever the
circuit needs (a real MOSFET, most often) or a topology LiveSPICE's fixed-timestep solver
can't hold at all. `--pedal-dir`/`--module` point at the private module the same way those two
tools do; `--probe-node` and `--ok-max-peak` (a render whose peak exceeds this is treated as
diverged, default 50V) are device-specific and worth passing explicitly rather than trusting a
default that happened to fit one device.

Writes `caps/cap_0000.wav ...` + `caps/manifest.jsonl` + `caps/mapping.csv` (an exact
filename→knob-value table for `gen_dataset_from_captures.py --mapping-csv`, sidestepping that
tool's filename-token convention entirely, since these knob values are already known exactly,
not encoded in the filename). **`--absolute`** renders a file already built at the
`V0dBFS=1V` convention (e.g. `build_excitation.py`/`prepare_excitation.py
--backend ngspice-deck` output) using its own sample values directly as volts, with no
peak-rescaling — necessary because those files intentionally have different segments at
different absolute drive levels, which a normal `--vin` rescale would flatten.

`manifest.jsonl`'s per-line `v0dbfs` field records the reference voltage this batch actually
used (`1.0` under `--absolute`, else `--vin`) — copy it into `gen_dataset_from_captures.py
--v0dbfs` when assembling the dataset, so the exported `.nam`'s `input_level_dbu` gets
populated the same way a `.schx`'s own `V0dBFS` attribute already does. Omitted from the
dataset (not guessed) if you don't pass it.

Uses `ngspice_spicelib.py` directly, not `render_backends.py`'s `NgspiceBackend` adapter:
that adapter returns raw audio arrays for `preflight.py`/`find_saturation_point.py`'s own
metric computation — a different contract than the capture-files-plus-manifest this tool
produces. Adding a new device means writing `gen_<device>_ngspice.py`, not another copy of
this render harness too — it used to be one per device (`render_ocd.py`, `render_bd2.py`,
etc., each a near-identical ~100-line copy differing only in the hardcoded module and a
couple of device-specific defaults) until this consolidated them.

## `render_ltspice_deck.py` — render an LTspice deck's knob sweep

```bash
python render_ltspice_deck.py --pedal-dir ~/work/parametric-devices/pedals \
    --module gen_ocd_ltspice --tap spk \
    in.wav --grid Gain=0,0.5,1 Tone=0,1 Volume=1.0 --outdir caps/
```

LTspice counterpart of `render_ngspice_deck.py` above, for a device whose ngspice-deck
version can't converge on real playing content **at all**, independent of `maxstep` — found
on one pedal, whose ideal tanh-bounded op-amp B-source is a genuine Newton-solver dead end in
ngspice (70/70 renders across the full knob grid timed out, at every `maxstep` from 3e-6 down
to 3e-8). LTspice gets past it with a real op-amp macromodel plus explicit
`.ic`/`uic` initial-condition hints on the `.tran` line — neither is available through
ngspice's B-source style. `--pedal-dir`/`--module` point at the same `build_deck()`/
`KNOB_NAMES` module convention as the ngspice-deck tools; `--tap` (not `--probe-node`) names
the node to render, matching `render_backends.py`'s `LtspiceBackend`. `--out-scale` scales
the tap down before LTspice's `.wave` writes it (LTspice's wav output is
+/-1V-PCM-bounded) and `render_grid`/`render_one` divide it back out — raise it toward 1.0
only if the tap is known to never exceed `1/out_scale` volts. `--timeout` defaults to
scaling with the input's own duration rather than a flat number (see
`ltspice_spicelib.py`'s `render_grid` docstring) — a flat timeout tuned for a short
probe silently kills every job partway through a full excitation capture, which looks
exactly like a genuine convergence failure.

Same `manifest.jsonl`/`mapping.csv`/`--absolute` output contract as `render_ngspice_deck.py`.

## Two ways to build a deck

A `gen_<device>_ltspice.py` module exposes `build_deck()` + `KNOB_NAMES`; where its netlist comes
from is up to it, and there are two established patterns:

- **Hand-written** — necessary when the circuit has no faithful `.schx` at all, e.g. a real
  MOSFET clipping stage which LiveSPICE has no component for. The netlist is authored directly
  and is the only description of that circuit.
- **Derived from the `.schx`** — for a device that *does* have an audited `.schx` which
  LiveSPICE simply cannot solve correctly. It imports the component list from the `.schx`'s own
  generator (e.g. `from gen_mydevice import NET`) and translates only the syntax, so values,
  nets and topology have exactly one source. **Prefer this whenever a `.schx` exists.**
  A hand-copied netlist is precisely the drift `parametric-devices/tools/check_generator_drift.py`
  exists to catch, and it would go unnoticed here because nothing compares two backends
  automatically. Two requirements: the `.schx` generator must guard its file write behind
  `if __name__ == '__main__'` so importing it has no side effects, and any pot taper must mirror
  `schx_to_ngspice.adjust_wipe` so a taper change cannot silently mean two different circuits on
  two backends.

**macOS: the LTspice you install decides whether any of this works** — the Homebrew cask and
the current `LTspice_26.pkg` are Wine-wrapped and their batch mode silently produces nothing.
See [LTspice on macOS](../README.md#ltspice-on-macos-only-for---backend-ltspice-deck) under Build &
Dependencies before debugging a deck that "won't converge".

Not only for ngspice-can't-converge cases: one real pedal is here because *LiveSPICE* is the
backend that cannot render it. `IdealOpAmp` cannot saturate — it has no supply rails at all —
and on this pedal rail saturation is the dominant nonlinearity at hot settings, so the output
reaches **228x full scale** at ordinary knob settings — while LiveSPICE's non-ideal
`Circuit.OpAmp` makes the circuit too stiff for its fixed-step solver (diverges even at
`oversample=128`, and `measure_truncation.py` reports STALLS).

## `gen_dataset_from_captures.py` — build a dataset from real hardware captures, no `.schx` needed

An alternative to `gen_dataset_from_schx.py` for devices with **no SPICE model** — a set of
already-captured, fixed-setting files (one per knob setting) instead of a circuit to simulate.
Two source kinds, auto-detected per file by extension and freely mixable in one run:

- **`.nam`** — an already-trained/exported fixed-setting model (real hardware or amp-modeler
  export). Run once against the shared sweep to produce its wet render (digital inference,
  exactly phase-aligned to the input by construction).
- **`.wav` / `.aif` / `.aiff`** — an already-recorded wet capture: the shared sweep played
  through the real device and captured directly (e.g. via an audio interface). Any bit depth,
  sample rate, or channel count libsndfile can read works (stereo is downmixed to mono; a
  sample-rate mismatch against the shared sweep is resampled automatically). A real analog
  signal chain has its own latency the `.nam` path's pure inference doesn't, so each capture is
  time-aligned via best-effort NAM blip-based calibration before use — real calibration only
  for a NAM-recognized standard sweep — `T3K-sweep-v3.wav` IS one, so calibration is real on
  the default input; a non-standard excitation falls back to a disclosed `delay=0`, same as
  `capture_static.py`'s identical fallback for a non-standard excitation. `neural-amp-modeler`
  is optional — without it every raw capture just uses `delay=0` too.

```bash
python gen_dataset_from_captures.py \
    --captures "~/Downloads/MyAmp DST *.nam" \
    --output /tmp/myamp_ds --gear-make "Manufacturer" --gear-model "Amp Model 15w"

python gen_dataset_from_captures.py --captures "~/Downloads/MyPedal *.wav" --output /tmp/mypedal_ds

python gen_dataset_from_captures.py --combine /tmp/myamp_ds   # same --combine flag as gen_dataset_from_schx.py
```

- **Filenames encode the knob settings**, same convention for either source kind.
  `"MyAmp DST G2, B5, M5, T5.nam"` → `Gain=0.2, Bass=0.5, Mids=0.5, Treble=0.5`, and identically
  for a `.wav` capture: `"MyPedal G7, B3.wav"` → `Gain=0.7, Bass=0.3` (comma-separated
  `PrefixDigit` tokens, digit → value/10, using the default prefix map's `G`/`B`/`M`/`T`/`Rvb`/
  `Rsn`/`Prsn` → `Gain`/`Bass`/`Mids`/`Treble`/`Reverb`/`Resonance`/`Presence`; unrecognized
  tokens like `"DST"` or a device name are silently ignored). Override the prefix→knob-name map
  and the digit→value scale per batch with `--knob-map` (e.g. `--knob-map D=Drive`) /
  `--knob-scale`, or skip filename parsing entirely with `--mapping-csv` for conventions too
  irregular to tokenize.
- **A knob that never changes across the batch is auto-fixed**, not swept — real capture
  batches are a scattered handful of points, not a dense grid, and most tokens in any given
  set of files won't vary at all.
- Every file is aligned against a **shared sweep input** (`--input`, same convention as the
  `.schx` pipeline — defaults to `examples/T3K-sweep-v3.wav`), producing exactly one
  combination per file.
  This is a **scattered point-sample dataset**, not a Cartesian grid — `grid_adequacy.py`'s
  interpolation reasoning doesn't apply; there's nothing systematic to interpolate between a
  handful of arbitrary points.
- Output has the **same directory contract** `gen_dataset_from_schx.py` produces (`config.json`,
  `sweep.wav`, `params.csv`, `outputs.npy` after `--combine`), so `run_pipeline.py --config`
  and `param_train.py` read it completely unmodified — from here on it's the identical
  training path as a SPICE-rendered dataset.
- **`--restricted-input`** marks the sweep as licence-restricted-for-training-only (not
  redistributable) if that's what you're feeding it — writes a `NOTICE` file and an
  `input_restricted` flag into `config.json` so the dataset directory is self-documenting.

## `param_train.py` — train a parametric NAM

```bash
python param_train.py --dataset <ds> --output <model.param.nam> --checkpoint-dir <ckpt> \
    --mmap --crop-len 24000 --batch-size 64 --repeats 8 \
    --lr 3e-4 --epochs 200
```

- Training is **always slimmable**: it jointly trains an A2 **Lite 4ch + Full 8ch**
  and exports both tiers in one SlimmableContainer. `--widths` overrides the tier
  channel counts (default `4,8`).
- **Per-tier best-checkpointing**: each tier's own best epoch (they differ) is saved
  and exported live to `<output>.best_full.param.nam` / `<output>.best_lite.param.nam`
  (and `.best_w<N>.param.nam` for any middle tier), plus `best.pt` / `best_<tier>.pt`
  and per-epoch `latest.pt` + `metrics.csv`.
- **Composite export**: whenever *any* tier improves, its current per-tier bests are
  also spliced into one combined container and exported live to
  `<output>.optimal.param.nam` — the same multi-tier artifact `release_run.sh`
  otherwise builds from checkpoints after the fact, kept up to date automatically so
  you can spot-test it mid-run without a separate manual export step. Cheap: reuses
  the per-tier weights already held in memory, no extra disk read and no forward pass.
- **`--epochs 0`** = open-ended: trains with an SGDR (cosine-warm-restart) schedule
  until you `touch <ckpt>/STOP` (or SIGINT/SIGTERM). Best models export continuously,
  so you can stop whenever ESR is good enough. `--restart-period` sets the cycle length.
- **`--resume <ckpt>/latest.pt`** continues a run. **`--mmap`** memory-maps
  `outputs.npy` (low RAM). **`--crop-len`** is the training window; 24000 is ≫ the
  model's receptive field and ~2× faster than 48000.
- **`--freeze-tiers full` / `--freeze-tiers lite,w4`** (slimmable only, comma list of
  `model.tier_labels()`) — excludes the named tier(s) from the optimizer entirely
  (`requires_grad_(False)` on every param) AND from `--init-from`'s `--spectral-norm` wrap
  (which otherwise clips a layer's weight the moment it's wrapped, regardless of
  `requires_grad` — a frozen tier would get silently clipped anyway before a single training
  step). Together these make a frozen tier's weights exactly what was loaded, unconditionally.
  For a targeted `--init-from`/`--resume` fine-tune of one tier's known defect (e.g. a FiLM/
  LeakyReLU runaway `scan_film_runaway.py` found) with zero risk of touching a tier that
  already ships clean — slimmable tiers share no weights, but joint grad clipping otherwise
  lets a wider tier's larger gradient norm set a narrower tier's effective step size.
- **`--lora-rank N`** — **REMOVED (2026-08-27), Python side kept for reading old checkpoints
  only.** Requesting a non-zero rank exits with an error; set `PARAMETRIC_NAM_ALLOW_LORA=1` to
  override for an ablation. See the status note in
  [LoRA-style knob conditioning](reference.md#lora-style-knob-conditioning-removed) — the C++ that consumed
  LoRA-tagged models in a real-time plugin host has been deleted entirely; this flag only
  matters for training a new ablation or for `export_checkpoint.py`/`checkpoint_infer.py` reading
  an old checkpoint (rank is recoverable from the checkpoint's own state-dict shape, so those never
  need it re-specified).
- **`--cycle-checkpoints`** (default on; `--no-cycle-checkpoints` to disable) saves a
  full resumable snapshot (`<ckpt-dir>/cycle_<epoch>.pt`) at every SGDR cycle boundary
  during open-ended (`--epochs 0`) training, alongside the usual `best*.pt`/`latest.pt`
  (which are overwritten in place and don't preserve history). Lets you go back and
  compare a model's behavior at an earlier point in training — e.g. to narrow down when
  an instability (see [Known issue](known-issues.md#known-issue-rare-knob-corner-blowup-filmleakyrelu-runaway))
  first appeared, which `best.pt` alone can't answer since it only ever holds the
  single best-so-far snapshot.
- **Typical training time** depends on dataset size, `--crop-len`/`--batch-size`, and
  hardware — no universal number, but one real measured example: a two-tier (4ch/8ch)
  model at `--crop-len 48000 --batch-size 64 --repeats 32` on Apple Silicon (MPS backend)
  ran **~100-120s/epoch** (median ~104s across 295 epochs of one real run). Open-ended
  (`--epochs 0`) SGDR runs commonly take **several hours across many restart cycles**
  before the plateau rule triggers auto-stop (`--stale-cycles` at the time of this run;
  `--stale-epochs`, a flat `750` as of 2026-09-20 (was `1500`), is the current default, see
  [docs/scaling-training.md](scaling-training.md#the-plateau-rule-stale-epochs-replaced-stale-cycles))
  — that same run improved its all-time-best ESR on both tiers as late as its 6th 50-epoch
  cycle (~9 hours of wall time in), so don't read an early plateau as convergence.

## `run_pipeline.py --trainer` — `cpu` (default) trains with `pnam-train`

`--trainer cpu` is the default. It trains with `pnam-train`, a standalone C++ CPU trainer that is not part of this
repository. `--trainer torch` trains with `param_train.py`, which is needed for GPU runs (`--device mps` or `cuda`),
`--no-miopen`, an `amp` setting other than `off` in the config, widths above 32, and `.pt` checkpoints. There is no automatic fallback: a run
that `pnam-train` cannot do stops before anything starts, and the error says to pass `--trainer torch`. The
`reproduce.sh` that a run writes always names its trainer. It takes the same option names, reads the same dataset and writes the same
`.param.nam` files, `metrics.csv` and end-of-run reports (parameter sensitivity, per-combination ESR with its
`per_combo_esr_*.csv` files, export round-trip check). The binary is `--pnam-train PATH` (config: `pnam_train`), else `$PNAM_TRAIN`, else
`pnam-train` on `PATH`; the config key for the choice is `trainer = "torch"` (or `"cpu"`).

### The training recipe (`recipe = "2027-03"`, the default)

Every run starts from a named set of defaults, `run_pipeline.RECIPES`. A config value overrides a recipe value, and a
command-line flag overrides both. `recipe = "2027-03"` is the default with or without a config: it is `2027-01` with 18000
epochs instead of 3000. `recipe = "2027-02"` is the same with 9000. `recipe = "2027-01"` is `2026-12` below, with 3000
epochs x 27 steps, batch 32, crop 24000, lr 3e-4 falling along a cosine, Adam (decay 1e-5) and no plateau stop
([level-policy-findings.md](level-policy-findings.md)). `recipe = "2026-12"` selects the table below; `recipe = "legacy"`
restores the settings from before it (guards off, lr 3e-4, 100 epochs) for comparison runs. Where each value comes from
is in `docs/runaway-failures-2026-12.md`.

A grid too large for 27 steps per epoch gets proportionally fewer, longer epochs, for the same total number of steps.

**Why six times the steps.** Finished 3x models that were trained further, with a new cosine schedule, lowered their error
again by half or more ([training-length.md](training-length.md)). The default is therefore twice 2027-02's steps, at twice
its training time. A single 6x run has not been compared with a 3x run plus a continuation.

**Why three times the steps (2027-02).** Same circuit, knob settings and training audio, median per-setting ESR:

| Amp | 1x | 3x |
|---|---:|---:|
| A | 0.039 | 0.021 |
| B | 0.020 | 0.013 |
| C | 0.021 | 0.012 |
| D | 0.020 | 0.013 |

Training takes three times as long; rendering the dataset is unchanged. When 2027-02 was chosen, neither 2x nor more than 3x had been compared, and
several 3x runs were still improving slightly at their last epoch.

After the release stage the pipeline runs `post_train_checks.py` (strict, level and burst gates, then the model against the
circuit at the trained peak, +3 and +6 dB), writes `CHECKS.md` into the release folder, and exits with status 3 if a gate
did not pass. `--no-checks` skips it.

The checks also write `ERROR_ANALYSIS.md` and `error_analysis.json` (`error_analysis.py`): where the largest tier differs
from its circuit at four knob settings, by frequency, phase, delay, level, distortion and time, with the findings listed
first. It reports only and fails nothing; `--no-analysis` skips it. The same script compares any two renderers
(`--ref-cmd`, `--model-cmd`), and `--table` puts earlier analyses side by side.

Every release folder also gets `SUMMARY.md` (`release_summary.py`): the number of knob settings trained on; best, mean,
median, 90th percentile and worst per-setting ESR with the knob positions of the best and worst; the gate results with each
gate's lines (the strict gate gives the worst raw output peak and its knob settings); and the
comparison with the circuit. What a folder does not hold is shown as "not recorded". `python release_summary.py DIR` writes
it for an older release.

| Setting | 2026-12 | Why |
|---|---|---|
| `epochs`, `lr`, `lr-gamma` | 800, 1e-3, derived (0.99426) | the rate reaches 1/100 of `lr` at the last epoch, whatever `epochs` is, unless `lr-gamma` is set |
| `plateau-gain` | 0.025 | stop when the best ESR gains under 2.5 % over 96 epochs, armed from half-way once the lr is under 20 % of its start; forwarded only to pnam-train builds that have it |
| `plateau-arm-epoch` | unset (half of `epochs`) | the earliest epoch the plateau stop may fire; raise it as a minimum-epoch floor so a run cannot stop while the ESR is still falling. Only with `plateau-gain` |
| `batch-size`, `crop-len` | 64, 48000 | the settings every December model trained with |
| `edge-fraction` | 0.2 | a fifth of the random draws on the knob bounds; the Orange's bound-corner runaway went away with it |
| `oversample` | `"auto"` | measured against a 32x reference; a fixed factor hid the Plexi's non-convergence |
| rollback | factor 5, every 5 epochs, at most 10; **patience 3, learning-rate cut undone after 10 calm epochs** (changed 2026-12-23) | recover from a diverged epoch. Before this, patience was 1 and a cut was permanent: two one-epoch validation spikes left the Joyo retrain at 27 % of its learning-rate schedule (6.9e-5 against 2.6e-4 at epoch 234). Not yet shown to help: the controlled comparison (a rollback epoch re-run with the guard off, using the weights `pnam-train` now dumps at each rollback, read with `rollback_diff.py`) is open |
| stress validation, step skip | 8 windows of 32 combinations, factor 5; skip at 20x the running median | catch and skip loss spikes |
| learn failures | 32 crops, 10 % of training | retrain on the crops that fail validation |
| export and best gates | 20x the median, keep 8; scan every 25, warm-up 100, give-up 50, lr-relax 4; energy floor 0.01 | no exported model with a runaway trained combination |

`steps-per-epoch` is not in the recipe: it is derived from the grid. With `--trainer torch`, the pnam-train-only values
that came from the recipe are dropped; set explicitly in a config, they are refused as before.

The excitation side is in `prepare_excitation.py`: the input is capped at 3.0 V by default (`--no-input-ceiling` to
remove it), and under the cap it adds hard-attack synth and gated bursts and the 14 s white-noise staircase
(`--no-attack-bursts`, `--no-noise-staircase`). It also adds sustained and hard-gated 30-80 Hz tones (30, 40, 50, 65 and 80 Hz,
1.2 s sustained and 150/500 ms gated, at every chirp level; `--no-lf-tones` to omit, `--lf-tone-peaks` to choose the levels),
about 30 s of extra audio. They exist because an EVH 5150III Lead model trained on bursts and the staircase still ran away on a
sustained 30-65 Hz tone that no segment of the excitation held (see [runaway-failures-2026-12.md](runaway-failures-2026-12.md)).
It also adds loud sustained mid-frequency tones (110, 220, 440, 880 and 1760 Hz, 1.2 s each, at the chirp levels of 1 V and above;
`--no-mid-tones` to omit, `--mid-tone-peaks` to choose the levels), about 19 s of extra audio. A band-by-amplitude analysis of the
Joyo excitation (2026-12-23) found 0.2-0.7 s per third-octave band above 0.6 V between 250 Hz and 2 kHz, and none above 1.5 V; the
tones fill that gap. They are placed away from the gated-burst frequencies so the two sets probe different points.
It also adds dense hard-gated bursts: 30 ms at every 1/12 octave from 80 to 6000 Hz (75 frequencies), at the top two chirp levels,
about 12 s of extra audio (`--no-dense-bursts` to omit, `--dense-burst-peaks` to choose the levels). The start phase alternates sine/cosine
between neighbours and flips at the second level, so every frequency gets both attacks. They exist because the Dartford 30 (Vox AC30) ran
away on gated 2.7-2.9 kHz bursts (46-147 V where the circuit gives 0.4 V) from 1.4 V up while passing every other gate: the 12-frequency
gated set, a third of an octave apart, has bursts at 2637 and 3520 Hz, so a band a tenth of an octave wide fell between them. A 20 ms
burst gave the same peak as 250 ms. `burst_probe.py` is the matching gate.
It also adds held levels (`--no-plateaus` to omit, `--plateau-peaks` to choose the levels): +/- the level held for 15, 60 and 250 ms, each
with a hard (0.2 ms) and a soft (5 ms) edge, at 20, 35, 50, 65, 80 and 100% of the top chirp level, about 17 s per level. Without them the
model never sees a constant non-zero input: the Boss DS-2 (width 6, 300 combinations, chirps at 0.14, 0.38, 1.07 and 3.0 V) ran away
on a positive hold of 1-3 V (1,400 V against the circuit's 0.1 V) at most corners with Dist above about 0.5. The levels are spread evenly,
not on the geometric chirp ladder, which leaves a 9 dB gap between 1.07 and 3.0 V. `burst_probe.py` holds the same levels as a gate.
`gen_dataset_from_schx.py --edge-fraction` defaults to 0.2 to match.

The pipeline refuses to render an `input` that has no `<stem>.recipe.json` beside it: that file is written by
`prepare_excitation.py` and `build_excitation.py`, so its absence means a raw sweep or DI with none of the above.
`allow_raw_input = true` in the config overrides it. The default base signal stays `make_training_signal.py`'s synthetic
file (seed 1, 190 s); every December model trained on a 100 s `shorten_sweep.py` cut of it, wrapped by
`prepare_excitation.py`.

### Installing `pnam-train`

It lives in its own repository, [`mrgeneko/nam-trainer`](https://github.com/mrgeneko/nam-trainer).
Either install a release build or build from source.

**From a release.** Each tagged release (`v*`) has a build for each platform on its Releases page:
`pnam-train-linux-x86_64.tar.gz`, `pnam-train-macos-arm64.tar.gz` (macOS 13 or later) and
`pnam-train-windows-x86_64.zip`. Unpack it and put the `pnam-train` binary on `PATH`, or point to it with
`--pnam-train PATH` or `PNAM_TRAIN=PATH`. The x86-64 builds need a CPU with AVX2 and FMA.

**From source.** This needs CMake 3.20 or later and a C++20 compiler (GCC 12 or later, Clang, or Apple Clang):

    git clone https://github.com/mrgeneko/nam-trainer
    cd nam-trainer
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    ctest --test-dir build --output-on-failure

The binary is `build/pnam-train`. Its tests need no dataset, and they should all pass before you use it.

**Check the install.** `pnam-train --help` should print its options, and `pnam-train --version` its version. Then
`run_pipeline.py --trainer cpu` will find it, or report exactly which binary it tried and why it failed.

* **Refused before anything runs** (it does not implement them): `lora-rank` in the config, `--no-miopen`, `amp` other than
  `off`, `--device` other than `auto`/`cpu`, `--widths` above 32, `--crop-len` below 2048, `--steps-per-epoch 0`, and
  `--resume` or `--init-from` of a `.pt` file (its checkpoints are `.ckpt`).
* **Passed through:** `knob-boost` (a `[knob-boost]` table in the config), `--per-tier-clip` (on by default when
  `--widths` names more than one tier; `--no-per-tier-clip` turns it off), `--spectral-norm`,
  `--cond-hidden`, `--init-from`, `--widths`. A `--cond-hidden` model is parametric `schema_version` 3, which the
  Python readers here load and C++ players that accept only version 1 refuse. `--param-sensitivity` has no effect with
  either trainer: the check runs by default (`run_pipeline.py` no longer has a `--param-sensitivity` flag).
* **Not produced:** `.pt` checkpoints, so `export_checkpoint.py` (torch only) cannot be used on such a run. The
  trainer writes its own per-tier `.param.nam` files and `optimal.param.nam`, and `release_run.sh` and
  `checkpoint_infer.py` read its `.ckpt` checkpoints directly. The log and the release `MANIFEST.md` say so.
* **PyTorch:** the pipeline does not import it for this path. The post-training FiLM-runaway scan
  (`film-reference` in the config) still needs it and is reported as skipped without it. `oracle_check.py`, preflight and
  generation do not need it.

## `checkpoint_infer.py` — inference from a training checkpoint

```bash
python checkpoint_infer.py --checkpoint <ckpt>/best.ckpt \
    --input dry.wav --output-dir out/ \
    --params "drive=0.5,tone=0.7" --params "drive=0.9,tone=0.3"
```
Renders WAVs at arbitrary knob positions. Repeat `--params` for multiple outputs. The
checkpoint format decides the path:

- **`best.ckpt` (pnam-train, C++):** renders the trainer's own per-tier file through
  `pnam-render`, so no torch is needed. The file is `<output stem>.best_<label>.param.nam`,
  where the output stem is the run's recorded output path. If that path has moved, pass
  `--nam` with the run's `.param.nam`. `pnam-render` is found via `--pnam-render`,
  `$PNAM_RENDER`, or `PATH`.
- **`best.pt` (param_train.py, torch):** loaded and run in torch. Use this for GPU
  (`--device mps` or `cuda`) and for old checkpoints.

Knob names and order come from the rendered `.param.nam` (C++) or the dataset `config.json`
(torch).

See `nam_infer.py` for the equivalent that loads directly from an exported `.param.nam`
file instead — no checkpoint needed, e.g. for a released model you don't have the
training run for.

## `coverage_report.py` — find holes in a sampled dataset

```bash
python coverage_report.py --dataset <ds> --suggest 5
```
Read-only analysis of `params.csv`: success/failure summary, **per-knob boundary
coverage**, 1-D histograms, pairwise 2-D occupancy, and nearest-neighbour **gap
analysis** (largest empty regions, optionally emitted as fill points). Pairs with the
seed-extensible sampler to grow a dataset toward its gaps.

## `sweep_report.py` — visualize a set of WAVs at different knob settings

```bash
python sweep_report.py /tmp/ds/*_gain_*.wav --param-name gain -o report.html
```

Self-contained HTML report from any set of WAVs, one per parameter setting (sorted by
name): overlaid waveforms, frequency spectra, and per-file stats (peak, RMS, RMS
monotonicity across the sweep, spectral centroid trend). Doesn't care where the WAVs came
from — point it at a generated dataset's per-combination renders to eyeball the sweep
before training (`coverage_report.py` checks the *sampling*, this checks the *audio*), or
at a batch of `checkpoint_infer.py`/`nam_infer.py` outputs to eyeball a trained model's knob
response.

## `export_checkpoint.py` — checkpoint → `.param.nam`

```bash
python export_checkpoint.py --checkpoint <ckpt>/latest.pt --dataset <ds> \
    --output model_final.param.nam --state model
```
Re-exports a NAM from any `.pt` (e.g. the final `latest.pt` weights) without retraining.

## `bake_nam.py` — freeze a knob setting for stock/upstream NAM plugins

```bash
python bake_nam.py --in model.param.nam --params "Gain=0.7,Tone=0.5" -o tone.nam
```

Standard NAM plugins have no runtime knob input, so a raw `.param.nam` handed to one just
throws (`"No config parser registered for architecture: ParametricWaveNet"`). This bakes
one specific knob setting into an ordinary static `.nam` instead — FiLM is affine over the
layer's linear ops, so freezing a setting folds exactly into `conv`/`mixin` weights, no
retraining, pure offline weight transform. Omitted knobs fall back to their own declared
default, not a blanket 0.5 (wrong for a circuit whose controls don't center at noon).

By default the output is **dual-payload**: the baked tone at the top level (so any stock
plugin plays it) plus the full original parametric model under an `embedded_parametric`
key that stock loaders ignore but a parametric-aware host (`NAMix`) reads for live
knobs — one file, safe to hand anyone. `--no-embed-parametric` drops that for a static-only file, e.g. for a capture pack
where embedding the full master in every tone just multiplies size.

## `plot_tone_response.py` — frequency-response chart for an exported `.nam`

```bash
python plot_tone_response.py \
    --model bundle.optimal.param.nam --dataset-config dataset/config.json \
    --out tone_response.svg --summary tone_response.md \
    --schx circuit.schx
```

Renders a low-level sweep through every tier of a `SlimmableContainer` `.param.nam`, at each
tone knob's min/max (the drive knob held low, so the curves reflect frequency shaping, not
distortion — `--include-drive` charts it anyway), via the real C++ render path
(`render_parametric`). Draws a grid of magnitude-response curves: rows = tiers, columns =
swept knobs — self-consistency across tiers by default. Pass `--schx` to also render the
circuit **with the renderer the dataset was made with** (`backend` in the dataset's `config.json`:
`acm_run` for `acm`, `livespice_cli` for `livespice`) and overlay it, turning the chart into a
per-knob check of the model's Bass/Mid/Treble response against its training target instead of just
tier agreement. A dataset from another backend gets the model-only chart. `--oracle` names the
renderer (default `$ACM_RUN` or `$LIVESPICE_CLI`). Best-effort throughout: falls back to a
model-only chart if the renderer is unavailable or the `.acmod` beside the schematic is missing or
stale, and exits 0 with a warning (never blocks a release) if `render_parametric` itself isn't built.

## `release_run.sh` — verify + stage a finished run

Calls `plot_tone_response.py` above automatically to produce the release bundle's
`tone_response.svg`/`.md`. Its own defaults assume a private archive layout you don't
have; override `RUN`/`DS`/`SCHX`/`CONFIG` to point at any recipe instead — continuing
straight from a run made by the
[new-circuit walkthrough](new-circuit-walkthrough.md), whose `--workspace` layout the
paths below assume:

```bash
RUN=~/runs/device_run1 DS=~/runs/device_run1/dataset \
SCHX="path/to/My Pedal.schx" \
CONFIG=my_pedal.config.toml \
    ./release_run.sh
```
Packages a finished (or killed) `run_pipeline.py` run into a verified release bundle:
validates the `.nam` payloads, composes the tiers into one "optimal" container, measures
what the composite buys, and writes `MANIFEST.md` + `reproduce.sh`. Nothing about the
model shape is hardcoded — tiers/widths/config are all derived from the run itself.

**Hard-fails on an unstable model (2026-09-17).** After staging, it scans the STAGED bundle
(not the run directory, so it sees exactly what will be published) with
`strict_gate.py` against the trained grid and exits **1** — never printing "bundle
ready" — if any combination blows up. This exists because passing every prior check
(NAM version, `head_mode`, ESR) said nothing about a real published bundle that peaked at
~19,600x its loudest training content on 9 of 72 trained combinations; ESR cannot see this
failure mode (in one matched pair, the arm with the *best* accuracy was also the *worst* for
stability). `--skip-stability` is the deliberate override for when a human has looked at the
finding and decided to publish anyway — it records that it was skipped rather than staying
silent about it.

**Self-contained and portable (2026-09-14).** The staged bundle now copies in `$CONFIG`
itself and the per-combination ESR csvs (previously `reproduce.sh` embedded an absolute path
to a file outside the bundle, so it broke on another machine); `reproduce.sh` resolves
`--config` against its own directory and reads `--dataset-dir` from `$DATASET` rather than a
baked-in path. **Variant-aware**: `CONFIG` defaults to `config.toml.$VARIANT` when `VARIANT`
is set, and deliberately refuses to fall back to the bare `config.toml` (which describes the
*parent* device for a variant-keyed circuit) — a variant release with no `VARIANT`/`CONFIG`
set previously staged the wrong training recipe silently. `MANIFEST.md` now also records
when the tone chart was skipped (`plot_tone_response.py` is best-effort and exits 0 without
`render_parametric`), so a release can no longer ship with that check silently unexercised.
`setup.sh` provisions `render_parametric` itself now (via `$RENDER_PARAMETRIC`/`PATH`/a
sibling `NeuralAmpModelerCore` checkout, building it if it finds source) — previously nothing
did, so `ab_realtime_playback.py`'s C++ product-path check couldn't run at all on a fresh
machine.

No git or network dependency — it never touches another repo. Publishing the resulting
bundle somewhere (e.g. your own model archive) is a separate, optional step; the script
prints the command for that at the end rather than running it.

---

## `burst_probe.py` — hard-gated burst gate (added 2026-12-23)

`python burst_probe.py --nam PATH/model.param.nam [--levels 1.0,1.25] [--ceiling 2.0] [--f-lo 80 --f-hi 6000] [--config config.toml] [--workers N]`

At every trained corner (the bundle's `dataset_params.csv`), one continuous core render of hard-gated 120 ms tone bursts at every 1/12
octave, each in a 0.5 s slot, once starting at zero and once with a full-height step, at each fraction of the device's trained input peak
(`dataset_config.json` `input.peak`). FAIL (exit 1) if a burst at a fraction of 1.0 or below leaves the raw output above `--ceiling`;
fractions above 1.0 are printed as notes (they show how close the edge is). Exit 2 = could not run. Needs the core (`render_parametric`);
`release_run.sh` step 5.8 runs it as a hard gate (`--skip-stability` overrides; with no core binary the step is refused unless
`ALLOW_TORCH_GATES=1`, which records it as not run). About 2 min at 12 native workers for 700 corners.

First run (2026-12-23, trained peak): Dartford 30 FAIL (60 V at 2874 Hz), Orange FAIL (4.3 V at 1613 Hz), older Joyo FAIL (94 V at
959 Hz); Dumble, Joyo r3 and the 5150 arm C pass. At 1.25x the trained peak Dumble (5241 V) and Joyo r3 (1394 V) blow up.

## `strict_gate.py`, `level_gate.py`, `burst_probe.py`, `core_infer.py` — the gates' model inference

The stability scan and the strict gate (docs/release-criterion.md) run every trained corner of a bundle over the reference clips
and keep each 5 s window's raw output peak.

- `--engine auto|gpu|core|torch` (`torch` is not offered by `burst_probe.py`): `core` runs NeuralAmpModelerCore's `render_parametric`, the product's own path, one continuous
  render per corner (`core_infer.py`); `torch` runs the PyTorch model. `auto` (default) uses the core when its binary is found
  (`--render-parametric PATH`, `$RENDER_PARAMETRIC`, `PATH`, or a core build beside this repo; of several, the newest wins) and says
  so when it falls back. The PyTorch path ends every model in the product's 20 Hz DC blocker (`core_infer.dc_block`), as the core does.
  `release_run.sh` refuses to run these gates without the core binary unless `ALLOW_TORCH_GATES=1`. Build the core with
  `-DNAM_NATIVE_ARCH=ON` for speed: the strict gate on 700 corners x 2 clips took 137 s at 12 workers native, 576 s on the old core.
- `strict_gate.py --workers N`: corners in N processes (default the CPU count, at most 16). The output does not depend on N.
- The stability scan (`scan_film_runaway.py`, removed 2026-12-25) and its saved-peaks reuse are gone. Shared helpers live in `gate_common.py`.
- `--engine gpu` (all three gates; `--pnam-train PATH`, `$PNAM_TRAIN` or `PATH` finds the trainer): runs the model through
  `pnam-train --scan` on a Vulkan device, one batch of corners per submission, with the 20 Hz DC blocker and the window peaks reduced on the
  device. The strict gate and burst probe use it as a screen: any corner with a window above 0.8 x the ceiling, or a non-finite one, is
  re-rendered on the core and its result replaces the GPU's, so the core stays the product's reference; without a core binary the GPU numbers
  stand, with a note. `--engine auto` picks `gpu` only on a machine with 4 CPUs or fewer that has `pnam-train` (the benchmarks in
  docs/gpu-gate-inference-plan.md show the GPU no faster than the core on a 6-core or larger CPU), otherwise `core`, then `torch`, and
  falls back to the core when the scan fails. `level_gate.py --engine gpu` renders all level tones as one clip (rms and peak from two
  `--stat` scans), with no core confirm; it takes about 6 s where the PyTorch path takes 24 to 620 s, on every machine tried.
  `acm_stability.py` has no model scans (it solves the circuit), so it has no engine option.

## `tools/compare_grid.py` + `tools/aggregate_grid.py` — equal-window ESR comparison

Scores models on the same fixed validation windows, so two models can be compared directly. Each
window is rendered from 0.5 s before its start, and the pre-roll is dropped from scoring.

```bash
python tools/compare_grid.py --ref-dir REF_DATASET grid.json \
    ours:run.best_full.param.nam:4 ours:other.param.nam:4 \
    reference:reference_export.pnam:full
python tools/aggregate_grid.py grid.json --baseline ours:run.best_full.param.nam:4
```

- `REF_DATASET` is a validation dataset directory with `data.json`. It is not part of this repository.
- `ours:PATH:TIER` renders a `.param.nam` with `pnam-render` (`--pnam-render`, `$PNAM_RENDER`, or `PATH`).
  The knob names come from the model file.
- `reference:PATH:TIER` scores a reference-trainer export in Python. It needs `--reference-src` (or
  `$PARAMETRIC_REFERENCE_SRC`), the directory that holds the reference package.
- The aggregation reports floored ESR (each window divided by at least 0.05 times the mean target energy,
  matching the trainer's floor), energy-weighted ESR (total error over total target energy), and per-grid-point
  spread. `--baseline` adds paired per-grid-point differences.

#### Knob-space checks (`scaffold_checks.py`)

Advisory warnings printed by `prepare_excitation.py` (and recorded in the recipe's `sizing.knob_space_checks`), read
off the saturation sweeps it already renders at every corner, so they cost no extra renders:

- **Level spread:** the 1 kHz output level at 0.5 V in, across corners. A corner 30 dB or more below the median corner
  (40 below the loudest) is named with its dB: a model has to reproduce a near-silent output there. The Dumble OD124's
  all-min corner was 30 dB under every other combination and the trained model could not match it.
- **Knob sensitivity:** each knob's min-to-max swing at 1 kHz over paired hypercube corners, at 0.1, 0.5, 1 V and at the
  ceiling. A knob under 2 dB at every level is flagged as a candidate to fix at a default. Tone knobs (hi/lo/mid) are
  listed but not judged, since a 1 kHz probe says little about them; check distortion character before dropping a gain-type knob.
- **Points per axis:** `combinations ** (1/knobs)`, from the config's `random` (or 500 and 1000). Under 3 warns. `scaffold_config.py`
  prints the same warning from the knob count alone, before anything is rendered.

`gen_dataset_from_schx.py` adds a post-render check: any combination whose RMS is 25 dB or more below the median combination
is listed with its knob values (the per-knob-value medians above it hide a lone quiet combination).


## `job.py` — named background jobs you can wait for and stop as a whole tree

```bash
python job.py start joyo-train --cwd ~/work/pnam -- python run_pipeline.py --config c.toml ...
python job.py status joyo-train      # running / exit 0 / exit 2 / lost, elapsed time, the last log lines
python job.py wait joyo-train        # blocks; exits with the job's own exit code (124 on --timeout, 125 if lost or unknown)
python job.py stop joyo-train        # SIGTERM to the process group, SIGKILL after --grace (10 s), then checks none are left
python job.py list
```

State lives in `--dir` (default `$PNAM_JOB_DIR`, else `~/.cache/parametric-nam/jobs`): `<name>.log` (stdout and stderr),
`<name>.json` (command, cwd, host, pids) and `<name>.done` (first line `exit N`, a signal death is 128+signal; a second
line says it was stopped by `job.py stop`). The command runs in its own session under a small supervisor that is not in
the job's process group, so stopping the group cannot stop the marker from being written, and the job's children (a
generator's render workers) go with it. A job whose supervisor died without a marker (a reboot, `kill -9`) reports `lost`.
`--on-done CMD` runs CMD in a shell at the end, with `JOB_NAME`, `JOB_EXIT` and `JOB_LOG` in its environment.

It replaces the hand-written `go.sh` plus `X.done` plus `ps | grep` pattern. Over ssh, call it with `python3` directly
(the remote shell may be zsh): `ssh HOST 'python3 ~/work/parametric-nam/job.py wait NAME'` is the whole of a Monitor loop.
POSIX only.

## `train_report.py` — read this before a training run is called done

```bash
python train_report.py RUN/train.log [--csv-dir RUN/checkpoints] [--top 10]   # exit 0 OK, 1 REVIEW, 2 HOLD
```

Summarises a finished `pnam-train` run from its log, **export gate first**: each scored best's per-combination median, max
and the number of combinations beyond the gate; then the stop reason, the exported epoch, the guard summary, the
per-combination ESR (median, p90, p99, max, and the worst settings grouped by knob values, from `per_combo_esr_*.csv`),
the runaway scans after training and the parameter-sensitivity check. The verdict:

- **HOLD**: no export-gate lines in the log, no best passes the gate, or a knob does nothing. The Orange FAC3 run
  exported with three combinations beyond the gate (per-combination ESR 6196, 600, 386), was reported finished, passed the
  scans and the level gate, and failed only at the release strict gate hours later.
- **REVIEW**: a runaway scan flagged windows, or the scans found no excitation recipe beside the `.nam` and assumed a 40 Hz
  sweep floor.
- **OK**: none of those. It says only that the training result is sound enough to start the release gates.

`run_pipeline.py` prints the report at the end of every training run, after the post-training scans, and writes it to
`train_report.txt` next to the pipeline log. A `pipeline.log` is appended to, so only the log from its last `pnam-train`
command is read.

A HOLD report stops the release folder: `run_pipeline.py` does not build it (a failed export gate exports the model anyway, so the
folder would have packaged it as a result). `--release-on-hold` builds it regardless. `--trainer torch` runs are judged with no
export gate expected, since `param_train.py` has none. `param_train.py` also refuses to export the last epoch's weights as its best:
with no scored best (every validation ESR NaN, or a `--resume` whose checkpoint has the ESR but not the weights and no matching
`best.pt`) it stops.
