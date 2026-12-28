# From a new `.schx` to a trained `.param.nam`

> **Flags named here predate 2026-12-16.** `run_pipeline.py` no longer takes the settings below as command-line flags: they are config keys, and the stage flags are `--stages`. The mapping is in [pipeline-flags-review.md](pipeline-flags-review.md#removed-run_pipeline-flags). Where a flag is also an option of another script (such as `param_train.py`), that script still takes it.

The end-to-end path for a circuit this repo has never seen: **six steps, five commands —
one of the steps optional**. Step 2 is pure review — no command, and one of the two steps
(with step 4) whose omission the pipeline's own gates cannot catch for you. Step 3 is the
optional one: a diagnostic on the knob grid, not a gate on it — see its own section below
for when to skip it.

**Before you start**, you need what the [README](../README.md#train-from-a-spice-schematic)
sets up: the `livespice-cli` oracle built (`./setup.sh`, or `export LIVESPICE_CLI=...` if your
checkout is not a sibling of this repo) and the venv active. Every command below is run from
the repo root.

For what each script does in detail see [scripts.md](scripts.md); for the gates the pipeline
applies and what each one aborts on, [checklist.md](checklist.md).

**Budget the time.** These steps simulate a circuit thousands of times; only steps 1 and 2 are quick.
Rough shape, on a many-core desktop:

| step | cost | what drives it |
|---|---|---|
| 1 — scaffold | seconds; with `--all-in-one`, minutes for a simple pedal and **over an hour for a full amp** | measured at 3m26s for a 3-knob pedal (most of it the excitation build), but 70+ minutes for a 6-knob full tube amp with a sag supply (2026-09-21, Ceriatone Muchless Captain Reverb) — the oversample-measurement sub-step (`measure_truncation.py`) scales with knob-setting count AND per-render cost, both far higher for a multi-tube amp than a pedal. As of 2026-09-21 this sub-step CAN be sharded across machines, same shape as step 6: dispatch with `distribute_pull.py --tool measure_truncation --worker HOST:DIR:PARALLEL ... --collect DIR` (small `--chunks`, since the grid here is knob *settings* — `probe_settings(knobs)`, ~2× knob count — not combinations: 64 chunks over ~15 settings starves most workers), then pass the collected `shard_*.json` files to `scaffold_config.py --oversample-results shard_*.json` instead of `--input`'s local sweep |
| 3 — grid refine (**optional**) | minutes to tens of minutes | knob-*axis* count, not combination count; cached between runs. Skip if grid density is a budget call, not an ESR-target call -- see its own section |
| 4 — size excitation | minutes | corner count × per-render cost |
| 6 — generate + train | **hours to days** | combinations × clip length × oversample, then training |

`--oversample` and the backend move all of these by large factors — `ngspice` is markedly
slower than `livespice`. See [backends.md](backends.md) for choosing one.

Throughout, `~/runs/device_run1` is a **workspace** — one directory holding everything this
run produces. It is per *run*, not per circuit: a second run goes in a second directory, and
`run_pipeline.py` refuses to run a different config into an existing one. See
[`--workspace`](scripts.md#--workspace--one-directory-per-run).

---

## 1. Scaffold the config

**The input file needs no download.** Leave `--input` off and `scaffold_config.py` generates a synthetic,
deterministic training signal (`make_training_signal.py`, seed 1, 3.17 minutes: sweeps, noise, plucked strings,
tones whose level moves, hard transients, each segment at its own random level) into
`examples/synthetic-sweep.wav`, once, and reuses it. You can substitute your own sweep or DI recording, or
TONE3000's `T3K-sweep-v3.wav`; pass its path as `--input`. A good one covers the top of the band and contains sharp
attacks rather than only steady tones.

```bash
./scaffold_config.py --schx "My Pedal.schx" \
                     --output my_pedal.config.toml \
                     --write-backend-sidecar
```

It renders nothing and takes seconds. It will not overwrite an existing config (`--force` replaces it). At the end
it prints the command that sizes the excitation (step 4), which you run once your grid is settled.

Add `--all-in-one` to also measure oversample and build an excitation for the placeholder grid straight away
(minutes to hours). That excitation has to be rebuilt after any grid change.

It does these things you would otherwise do by hand (oversample and excitation only with `--all-in-one`):

- **Discovers every control** from the `.schx` (ganged pots collapsed to one knob).
- **Measures oversample** against a reference, rather than taking argparse's default of 2,
  which is too low for most real circuits. This measurement is INDEPENDENT of the `[knobs]`
  grid values step 2 asks you to review -- `measure_truncation.py`'s `probe_settings()` only
  reads knob NAMES (`load_device()` discards a config's own grid values entirely) and always
  probes a fixed pattern: every knob at 0.0/1.0 with the rest at 0.5, plus all-min/all-max/
  all-mid. So narrowing or reshaping a knob's grid in step 2 does **not** invalidate this
  number and does **not** need a re-measure -- only adding, removing, or renaming a knob does.
  One caveat this fixed pattern brings with it: for a Volume/Master-shaped knob whose 0.0 or
  1.0 extreme mutes the circuit's output (measured directly on the Ceriatone Muchless Captain
  Reverb: Master=0.0 renders silent, rms=0.000000), that probe setting's reference signal
  carries almost no energy. `score_rows()` excludes such near-silent settings from the
  worst-setting pick (its own docstring covers why: the ESR ratio there is a noise-floor
  artifact, not a real number) and reports them separately in the printed table rather than
  letting them stand in for the actual worst case.
- **Guesses each knob's kind** (`drive`/`hi`/`lo`/`mid`/`rms`) from its name.
- **Builds a first excitation** (`--all-in-one`) via `prepare_excitation.py` and points `input` at it.
  This one is **provisional** — it is sized against the placeholder grid written moments
  earlier, which step 3 is about to change. Step 4 replaces it. The scaffold says so when
  it finishes.

`--write-backend-sidecar` writes `<stem>.backends.toml` if the backend *diverges* while
measuring oversample. That verdict is a measurement — the scaffold just watched the circuit
fail — so it should not be hand-written. A circuit whose backend cannot converge is better
discovered here than four hours into a render.
If the circuit has a `<stem>.acmod` beside it instead, the scaffold prints the JSON to add as
its `backend_validity` member (inside `extra` for a version 2 or 3 file); `--write-backend-validity`
adds it for you, changing only that member.

## 2. Review the config — the step you cannot skip

This is the one step with no command and no automatic gate. Open the `config.toml` the
scaffold wrote and fix two things it cannot know.

Here is what it produces for a four-knob pedal, and what you change:

```toml
schx       = "/path/to/My Pedal.schx"
input      = "/path/to/my_pedal_excitation.wav"   # sized against this config's grid AS IT WAS ...
backend    = "livespice"
oversample = 8

[knobs]
Drive    = [0.0, 0.25, 0.5, 0.75, 1.0]
Level    = [0.0, 0.5, 1.0]
Tone     = [0.2, 0.5, 0.8]
Wobble   = [0.0, 0.5, 1.0]

[knob-kind]
Drive    = "drive"   # guessed from name (gain/distortion) -- verify
Tone     = "hi"      # guessed from name (treble/high-freq) -- verify
Level    = "rms"     # guessed from name (output level) -- verify
# Wobble = "UNCONFIRMED"   # name matched no known keyword -- classify by hand

[fixed]
Presence = 0.5       # pinned, not swept -- see "Pinning a control" below
```

**Fix 1 — knob order.** The scaffold writes `[knobs]` alphabetically. You want **signal
flow**: the order a signal actually passes through the circuit. Above, if `Tone` sits before
`Level` in the circuit, reorder the `[knobs]` lines to `Drive, Tone, Level, Wobble`. The
order is recorded in the dataset and baked into the model, so changing it later means
re-rendering everything.

**Fix 2 — knob kinds.** Every guess is name-based and marked `-- verify`; anything the
scaffold could not match is **commented out** as `UNCONFIRMED`, which means it is not
classified at all until you uncomment and set it. The valid values:

| kind | means | effect |
|---|---|---|
| `"drive"` | a gain/distortion control | held **low** while another knob's EQ effect is checked |
| `"hi"` | treble / high-frequency | checked by per-band spectral spread; held low during another EQ knob's check |
| `"lo"` | bass / low-frequency | same as `hi`, different band |
| `"mid"` | midrange | same as `hi`, different band |
| `"rms"` | a volume/level control | checked by output-level spread |

Omitting a knob entirely is legal — it falls back to a plain RMS-spread check with no
special preflight treatment. That is the right choice for a control that is genuinely none
of the above (`Wobble`, a modulation depth); it is the *wrong* choice for one you simply did
not get around to.

Getting this wrong is quiet, not loud: a misclassified knob gets the wrong sensitivity
metric in `grid_adequacy.py` **and** skips `preflight.py`'s role-aware EQ safeguard, so a
genuinely dead control can pass every downstream gate.

**Also check the `[knobs]` ranges.** EQ knobs are narrowed to `[0.2, 0.8]` rather than the
full `[0.0, 1.0]` — that is the scaffold's own role-aware default (a tone control at a hard
endpoint is rarely a useful training point), not something `grid_adequacy` chose. Widen it
if your circuit is meant to be played there.

### Pinning a control at one value

Not every control has to become a model knob. Each control lands in exactly one of three
states:

| where you put it | what happens | in the trained model? |
|---|---|---|
| `[knobs]` | swept across the listed values | **yes** — a knob you can turn |
| `[fixed]` | held at the value you state, every render | no |
| neither | held at whatever the `.schx` itself defaults to | no |

To pin one, add a `[fixed]` table naming the control and its value in the same 0–1 units the
`[knobs]` lists use:

```toml
[fixed]
Presence = 0.5
Rock     = 1.0
```

Put a control in `[fixed]` **or** `[knobs]`, never both — the two are concatenated into one
parameter string per render, so listing a name twice is ambiguous rather than clever.

Two reasons to pin. The first is **cost**: combinations multiply, so dropping a 3-point axis
from a 5-knob grid cuts the render count — and the dataset size, and the training time — by
two thirds. The second is **scope**: a control that is really a mode switch, or one you have
no intention of modelling, adds a dimension the network has to spend capacity on for no
benefit. Devices with more than three swept knobs tend to hit a capacity ceiling rather than
a training-time one, so pinning is a real lever, not a shortcut.

The cost of pinning is that it makes the config a **variant** of the device rather than the
device — the resulting model cannot move that control at all. Say so in a comment, and
ideally in the config's filename, so nobody later mistakes it for the full device.

> There is also a `[defaults]` table, which is a different thing and easy to confuse with
> `[fixed]`. It applies to knobs that **are** swept, and records each one's default position
> in the `.nam`'s `parameters[].default`, so that baking a static model with no explicit
> parameter values uses the circuit's real default position rather than the midpoint of the
> range — for a pedal whose controls do not center at noon. It does not remove a knob from
> the grid.

## 3. Refine the knob grid (optional)

**This step is a diagnostic, not a gate — decide up front whether you want it to act.**
`grid_adequacy.py` answers one narrow question: does the CURRENT grid sample the circuit
densely enough to interpolate well against a target ESR. That is a real, useful number, but
it answers "is this grid adequate for a given ESR target," not "how many points should this
grid have" — the latter is at least as often decided by render/train budget (renders and
epochs cost real time, and a denser grid costs both) as by chasing interpolation error down.
If you already know your point counts from budget, skip straight to step 4. `run_pipeline.py`
does not re-run this measurement (its own grid-adequacy STEP was removed 2026-09-28), so
nothing downstream penalises skipping it.

Two ways to use it, depending on which question you're actually asking:

If the config's `input` is not yet a calibrated excitation, it first builds a provisional one beside the config
(`<name>_provisional_excitation.wav`), because a raw sweep may never saturate the circuit and a clipping region
would then look smooth. The config's `input` is left alone. `--use-config-input` skips this.

```bash
./grid_adequacy.py --config my_pedal.config.toml               # measure only, change nothing
./grid_adequacy.py --config my_pedal.config.toml --apply        # measure AND rewrite the grid
```

**Without `--apply` (the default), nothing is written** — `write_knobs()`, the only place
the config file gets modified, is gated behind `--apply` in the code, not just in this doc's
advice. Confirmed on 2026-09-21 mid-flight against a real device: this is safe to leave
running or kill at any point, since it can't have half-written anything. It renders each
cell's midpoint and compares it against interpolating its neighbours, then prints where the
current grid is furthest from your target — worth reading even at a budget-fixed point
count, because it tells you WHICH existing point is worst-placed, so you can *reposition* a
point within a fixed budget rather than add one.

**With `--apply`**, it acts on that measurement: bisects failing cells, re-probes, and writes
the converged grid back, leaving all your comments intact. Probe renders are cached on disk,
so re-running this tool on the same circuit is near-instant either way.

> **`--apply` can also *coarsen* an axis**, down to a 2-point floor, when a knob's midpoints
> interpolate well. Think before accepting that on an interacting tone network. Measured
> error says the endpoints interpolate well *over one probe window*, which is not the same
> as the knob being linear everywhere in use — and a 2-point axis leaves nothing to catch it
> if it isn't. Restoring a midpoint by hand is cheap insurance; if you do, say so in a
> comment, because a later `--apply` will otherwise re-cut it.

## 4. Size the excitation against the final grid

> **Source material and level (changed 2026-12-28).** Without `--sweep-file`, `prepare_excitation.py` synthesizes
> playing-style material and places it at the input peak. To use a clip of your own, pass `--sweep-file`;
> `--sweep-peak-frac 1.3` gives the earlier, onset-based level. Measurements are in "Recommended training configuration"
> in [level-policy-findings.md](level-policy-findings.md).

```bash
./prepare_excitation.py --backend livespice \
                        --config my_pedal.config.toml \
                        --workspace ~/runs/device_run1
```

**This is where the excitation is built**, once, against the grid you settled on (step 1 builds one only with
`--all-in-one`, against the placeholder grid). If you change the grid afterwards, run it again: the corner set
changes, and with it the worst-case saturation onset the excitation has to reach. There is no need to re-run step 1.

**Why the excitation has to be scaled to the circuit.** A model can only learn behaviour the
training data contains. If the input never drives the circuit hard enough to clip at some
knob setting, that setting's clipping is simply absent from the dataset — and the model will
confidently produce a clean output where the real circuit distorts. So the excitation's
transient peak has to exceed the *worst-case* saturation onset across the whole grid, not
the typical one.

Two things make that worst case impossible to guess:

- **Onset is measured at the output.** A setting with the output level turned down needs far
  *more* input drive to reach saturation. The knob combinations that demand the hottest
  excitation are often the quiet-sounding ones.
- **Onset is not monotonic in the knobs**, so the worst corner need not be a hypercube
  vertex at all — it can sit in the interior, above every corner you would have thought to
  check. This is why `prepare_excitation.py` probes interior grid points as well as corners,
  and why a peak chosen by ear or by eye is not good enough.

A hand-picked peak that has never been measured against a corner set will look fine, train
without error, and quietly fail at whatever fraction of the grid it never reached.

The excitation lands at `~/runs/device_run1/excitation/excitation.wav`, its
`.recipe.json` sidecar beside it, and `input` in the config is updated to match. Keep the
pair together: every consumer finds the sidecar by deriving it from the wav's own path.

## 5. Verify coverage independently

```bash
./check_transient_coverage.py --config my_pedal.config.toml
```

**What it compares.** The excitation `build_excitation.py` produces is not one uniform
signal. It is a concatenation:

```
[ your --sweep-file clip, placed at --sweep-peak ]  crest-bearing, mostly low level
[ amplitude-stepped log sine chirps ]               dense level x frequency coverage, loud
[ short fade-out to zero ]
```

The first segment carries the sharp attacks; the sweeps carry the loud, smooth content. This
tool takes the peak of that **first segment alone** (read automatically from the recipe
sidecar) and, for every knob setting it tests, measures that setting's own saturation onset
and checks the segment's peak clears it.

**Why that is not the same as "is the excitation loud enough".** The file's overall peak
comes from the sweeps, so it can clear saturation comfortably while the crest-bearing segment
never does. When that happens the training data contains sharp attacks — but only in the
clean, linear region — and saturation — but only from smooth swept tones. The two never
co-occur, so the model has no example of what this circuit does to *a hard attack that
clips*, and improvises when one arrives. Nothing about the overall peak, the file's RMS, or
the dataset's size reveals this.

**Which settings it tests.** Every structural corner of the knob grid, plus interior sample
points — because saturation onset is not monotonic in the knobs, so the worst case can sit
between corners rather than at one.

It exits nonzero if any setting fails, so it chains as a gate:

```bash
./check_transient_coverage.py --config my_pedal.config.toml && ./run_pipeline.py ...
```

**Per-combination ESR cannot substitute for this.** It is tempting to assume a coverage gap
would show up as bad ESR at those knob settings. It does not: validation data is drawn from
the same under-covered renders, so both the model and its scoring are missing the same
content, and the gap reads as *good* performance. In a measured control on a real amp,
corners that failed coverage scored **better** than passing corners in the same region.
Coverage is a property of the input signal and has to be checked against the input signal.

## 6. Train

```bash
./run_pipeline.py --config my_pedal.config.toml --workspace ~/runs/device_run1
```

Everything from here is automatic. This one command runs four stages of its own, and
prints each as a banner — these are `run_pipeline.py`'s internal steps, not the six
walkthrough steps on this page:

| banner it prints | what it does | on failure |
|---|---|---|
| `STEP 1 / 4 — Preflight` | dead/reversed knobs, input calibration | **aborts** |
| `STEP 2 / 4 — Dataset Generation` | renders every combination (coverage re-checked inside) | **aborts** |
| `STEP 3 / 4 — Combine` | assembles `outputs.npy` | |
| `STEP 4 / 4 — Training` | SGDR warm restarts, open-ended | |
| `RELEASE` | models, `.schx`, `MANIFEST.md`, `reproduce.sh` | |

Training with `epochs = 0` runs until you `touch <workspace>/checkpoints/STOP`, exporting
the best model continuously. Use the first run to find the budget, then set a real schedule.

**On SGDR restarts.** The defaults are `--restart-mult 2` (geometric cycle growth, changed
from `1` on 2026-09-20) and `--restart-decay 0.97`. Every full-LR restart pays a roughly
*fixed* recovery cost — several epochs spent re-descending to where the previous cycle already
was — so at equal-length cycles (`--restart-mult 1`) that cost stays a constant fraction of the
run no matter how long you train (measured: ~54% of total epochs spent re-climbing). `mult=2`
grows each cycle geometrically while the per-restart cost stays fixed, so the wasted fraction
shrinks toward zero (~9% on the same budget) instead.

CAVEAT (unresolved as of 2026-09-20): the one real before/after comparison behind this default
changed `--restart-period`, `--restart-mult`, `--restart-decay`, AND `--lr` all at once, plus
warm-started — it measured 3.7x better ESR in 35% fewer steps, but that result is **not**
cleanly attributable to geometric growth specifically (a longer *flat* `--restart-period` might
amortize the same fixed recovery cost just as well; see `docs/scaling-training.md`'s "Option A"
for the proposed 3-arm experiment that would disambiguate this, not yet run). The default was
changed anyway on the strength of the unconfounded fixed-cost argument above, which holds
regardless of whether the growth is geometric or just longer-flat — but if that experiment
later shows long-equal cycles matching geometric ones, this default should revert to `1` with a
longer `--restart-period` instead.

Geometrically growing cycles used to make a cycle-counted auto-stop rule geometrically slower
to fire, but as of 2026-09-15/16 this is handled automatically rather than left to manual flag
tuning: `--restart-max-period` (default `1200`, on) caps cycle growth at that many epochs, and
the plateau rule itself now defaults to the epoch-counted `--stale-epochs` (flat `750` as of
2026-09-20, was `1500`) rather than the old cycle-counted `--stale-cycles 3`, which was
measured **unsafe** (fired early on 14 of 41 real runs, one forfeiting 2.6x final ESR). Note
`750` is no longer coupled to `--restart-max-period` the way `1500` was, so it no longer
guarantees a stopping window spans a full cycle under `--restart-mult > 1` — and since
`--restart-mult` now DEFAULTS to `2`, that gap is live on a default run too, not just an
opt-in one, once a cycle grows past 750 epochs (the 5th restart, at 800) — see
[The plateau rule](scaling-training.md#the-plateau-rule-stale-epochs-replaced-stale-cycles)
in `docs/scaling-training.md` for the full comparison and the tradeoff. Pass
`--restart-max-period 0` to opt out and restore the old uncapped/`--stale-cycles`-paired
behavior exactly, or `--restart-mult 1` to opt out of growth entirely and keep cycle length
reliably under 750.

**`--restart-lr-floor` (default `1e-6`, on since 2026-10-05).** A cycle restarts early as soon as
its cosine LR would fall below the floor, instead of crawling down to ~0. Measured on 6 completed
cycles of 400+ epochs (3 runs): the epochs below 1e-6 are 4.3% of a cycle (up to 5.8% at 1200
epochs), the cycle's best smoothed ESR sat at LR 3e-6..5e-5 (median 1e-5) and never below 1e-6,
and ESR already equalled the cycle's final level once LR dropped under 1e-5. The default only
trims that dead tail: about 4% off every cycle (cycle lengths 49, 97, 193, 386, 771, then 1156
at the 1200 cap), roughly 25 minutes per 1200-epoch cycle. Do **not** raise it casually: 1e-5
would save 14-19% but clips the region where long cycles put their best checkpoint (3.5e-6 on the
1200-epoch cycle). It is an ordinary restart as far as `--restart-decay`, `--restart-max-period`,
cycle checkpoints and `--stale-*` are concerned, and decay is scaled by the cycle's actual
(shorter) length. It switches itself off while the decayed peak LR is below 10x the floor, so a
very long run cannot degenerate into back-to-back restarts. `--restart-lr-floor 0` restores full
cosine cycles exactly. Ignored with `--epochs > 0`.

---

## What ends up where

```
~/runs/device_run1/
├── config.toml                 stamped on first use; guards against a different run
├── pipeline.log
├── excitation/
│   ├── excitation.wav
│   └── excitation.recipe.json  the sizing measurement — the file worth keeping
├── dataset/
│   ├── outputs.npy  params.csv  config.json  sweep.wav
│   └── NOTICE_RESTRICTED_INPUT.md
├── checkpoints/
│   ├── best.pt  best_lite.pt  latest.pt  cycle_*.pt
│   └── metrics.csv  watchdog.log  per_combo_esr_w*.csv
├── device_run1.param.nam
└── release/
    ├── *.param.nam  <device>.schx  metrics.csv
    ├── dataset_config.json  dataset_params.csv
    └── ESR_RECORD.md  MANIFEST.md  reproduce.sh
```

Deliberately outside it: content-keyed caches in `~/.cache/parametric-nam/`
(`findpeak`, `gridadq` — shared across runs, safe to delete at any time), scratch in
`$TMPDIR` (deleted on exit), and the device's committed config + recipe sidecar, which are
*input* to a run rather than output of one.

## If something goes wrong

| symptom | look at |
|---|---|
| Model plateaus above target no matter how long you train | `grid_adequacy.py` — the grid, not the training |
| A knob does nothing in the trained model | `preflight.py` — likely a misclassified or genuinely dead control |
| Corners fail transient coverage | step 4 — the excitation was sized against a different grid |
| Backend diverges mid-render | the recorded backend verdicts (`.backends.toml` sidecar or the circuit file's `backend_validity`); try another backend |
| Renders are unexpectedly slow to re-verify | check the cache is not being invalidated — an edited `.schx` or rebuilt excitation invalidates it *correctly* |

More devices hit a **capacity** ceiling than a training-time one once more than three knobs
are swept. If the widest tier plateaus, widen it before training longer.

## While it runs, and when it finishes

Every step streams to the terminal and to `<workspace>/pipeline.log`, so from another
terminal:

```bash
tail -f ~/runs/device_run1/pipeline.log
```

`<workspace>/checkpoints/metrics.csv` carries the same training progress per epoch, as
val ESR per tier.

Open-ended training (`epochs = 0`) exports the best model continuously, so there is a usable
`.param.nam` well before you stop it. When the numbers stop improving, `touch
~/runs/device_run1/checkpoints/STOP`; the run finishes the current cycle, exports, and builds
`<workspace>/release/`.

Then:

- **Hear it** — `checkpoint_infer.py` renders audio through the model at any knob position,
  in PyTorch, with no C++ build required.
- **Play it in a stock plugin** — `bake_nam.py` bakes one knob position into a static `.nam`
  that any standard NAM loader opens. One `.nam` per tone; ship a pack for a set of them.
- **Check it does not blow up** — the release gates (`strict_gate.py`, `level_gate.py`, `burst_probe.py`) look for knob corners where the
  model explodes on a hard attack. It needs a reference clip distinct from the training
  excitation, with varied, hard transient dynamics — a real recording or a synthesized
  capture sweep both work.

All three are documented in [scripts.md](scripts.md).
