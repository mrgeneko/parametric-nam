# parametric-nam

Toolchain for training **parametric** Neural Amp Modeler (NAM) files — `.nam` models whose
knobs respond live to real knob settings, instead of being baked in at training time — from
either a SPICE circuit schematic or a set of real hardware captures. The resulting
`.param.nam` captures a circuit or device's behavior across its **full knob range** —
enabling real-time parametric inference in a compatible real-time host at a fraction of the
CPU cost of live simulation.

Two ways to build the same underlying dataset:

- **From real hardware, no SPICE model at all** (`gen_dataset_from_captures.py`) — a folder of
  already-captured, fixed-setting files, one per knob setting: either existing `.nam` files,
  or your own recorded wet/dry `.wav` pairs (a shared sweep played through the real device and
  captured back via an audio interface). Each file's **name** encodes its knob settings, e.g.
  `"MyAmp G2, B5, M5, T5.nam"` → `Gain=0.2, Bass=0.5, Mids=0.5, Treble=0.5` (comma-separated
  `PrefixDigit` tokens, digit → value/10) — see `gen_dataset_from_captures.py` in
  [`docs/scripts.md`](docs/scripts.md) for the full naming convention and how to override it.
- **From a `.schx`** (e.g. an amp or pedal drawn in LiveSPICE) — simulates the
  circuit across a sweep of knob settings, no real hardware needed.

Either path feeds the same pipeline: train a FiLM-conditioned WaveNet on the paired audio, and
export a single `.param.nam` whose knobs match the real controls.

---

## Quick Start

### Train from real hardware captures (`.nam` files)

The most common path: you already have per-setting captures of a real device — no SPICE
circuit, oracle, or sweep-file download needed. A folder of already-exported, fixed-setting
`.nam` files, one per knob setting, each named to encode its own settings (e.g. `"MyAmp G2,
B5, M5, T5.nam"` → `Gain=0.2, Bass=0.5, Mids=0.5, Treble=0.5` — see `gen_dataset_from_captures.py`
in [`docs/scripts.md`](docs/scripts.md) for the full naming convention):

```bash
git clone https://github.com/mrgeneko/parametric-nam
cd parametric-nam && ./setup.sh --no-cli && . .venv/bin/activate   # --no-cli: no oracle/schx needed here

python gen_dataset_from_captures.py \
    --captures "~/Downloads/MyAmp DST *.nam" \
    --output /tmp/myamp_ds --gear-make "Manufacturer" --gear-model "Amp Model 15w"
python gen_dataset_from_captures.py --combine /tmp/myamp_ds

python param_train.py --dataset /tmp/myamp_ds --output /tmp/myamp.param.nam \
    --checkpoint-dir /tmp/myamp_ckpt
```

### Train from real hardware captures (`.wav` files)

Same idea, from your own recorded wet captures instead — a shared sweep played through the
real device and captured back via an audio interface, one `.wav` per knob setting, same
filename-encoding convention as above:

```bash
python gen_dataset_from_captures.py \
    --captures "~/Downloads/MyPedal *.wav" --output /tmp/mypedal_ds
python gen_dataset_from_captures.py --combine /tmp/mypedal_ds

python param_train.py --dataset /tmp/mypedal_ds --output /tmp/mypedal.param.nam \
    --checkpoint-dir /tmp/mypedal_ckpt
```

### Train from a SPICE schematic

The third path — building from a circuit instead of real captures — is the one this repo
exists for, and it needs two things the clone does not bring:

1. **The oracle** (`livespice-cli`) — a small public sibling repo that simulates the circuit.
   Needs the .NET SDK to build.
2. **An input file** — nothing to download. The default, `examples/training_signal_v1.wav`, is
   synthesized by `make_training_signal.py` the first time a tool needs it: about three minutes
   of sweeps, noise, plucked-string tones and hard transients, with no recorded audio.
   You can pass any other 48 kHz sweep or DI recording with `--input` instead, for example
   `T3K-sweep-v3.wav`, the standard TONE3000 capture sweep from
   **<https://www.tone3000.com/create/capture>**. A good file covers the top of the band and
   contains sharp attacks rather than only steady tones. One exception: **recordings of real
   hardware** must be paired with the file you actually played through the device, so
   `gen_dataset_from_captures.py` asks for `--input` there.

```bash
git clone https://github.com/mrgeneko/parametric-nam
git clone --recurse-submodules https://github.com/mrgeneko/livespice-cli   # SIBLING of parametric-nam
cd livespice-cli && ./build.sh && cd ..
# .NET 10 SDK required for the build: `apt install dotnet-sdk-10.0` (Linux) / `brew install dotnet` (macOS)
# / see https://dotnet.microsoft.com/download for Windows or other install methods

cd parametric-nam && ./setup.sh && . .venv/bin/activate
```

`setup.sh` builds the oracle from `../livespice-cli` (`--no-cli` to skip). If your checkout
is not a sibling of this repo, point at it explicitly:

```bash
export LIVESPICE_CLI=/path/to/livespice-cli/publish/livespice_cli
```

Then follow **[`docs/new-circuit-walkthrough.md`](docs/new-circuit-walkthrough.md)** — six
steps from a `.schx` you have never trained to a finished `.param.nam` (one of them
optional), with the reasoning for each. All you need on top of the above is a `.schx`: your
own, one from any LiveSPICE circuit library, or the **bundled
`examples/large_muffin/large_muffin.schx`** if you would rather practise on a known circuit
first (see `large_muffin.md` for its notes).

**Step 3 (grid refinement) is a diagnostic, not a gate.** It measures whether the current
grid interpolates well, but whether to act on that — add points, remove points, or just
reposition existing ones — is a render/train-budget call the tool cannot make for you.
Skip straight to step 4 if you are setting grid density by budget rather than chasing an
interpolation-ESR target; run it without `--apply` (the default) if you still want the
diagnostic without letting it change your point counts. `run_pipeline.py` does not run a
grid-adequacy check of its own (that STEP and its `--skip-grid-check`/`--grid-target` flags
were removed 2026-09-28), so this step is purely opt-in.

The other five are not optional even when they look like it — two of them fail
**silently**:

- **Step 2 — review the scaffold's knob order and kinds.** The order is baked into the
  dataset and the model, so fixing it later means re-rendering everything. A misclassified
  knob passes every automated check downstream, dead or not.
- **Step 4 — size the excitation after the grid is settled.**
  Whatever changes the grid afterward — step 3's regrid, or your own edits — invalidates it. Train on the stale one and the model
  plays clean at knob settings where the real circuit distorts.

#### Rendering with ACM: import the circuit first

The `acm` backend renders a circuit file (`.acmod`), so import your circuit with `acm_import` before
anything else. It reads LiveSPICE schematics (`.schx`), ngspice netlists (`.cir`, `.net`, `.sp`) and
LTspice schematics (`.asc`):

```bash
acm_import "amp.schx" "amp.acmod"      # or amp.cir / amp.asc; keep the .acmod beside the source
export ACM_RUN=/path/to/acm_run
python gen_dataset_from_schx.py --backend acm --schx amp.cir --knobs Gain,Tone \
    --input sweep.wav --output ./training_data --oversample auto
```

`--schx` takes the source file (despite its name) or the `.acmod` itself, so a circuit needs no
`.schx` at all. Given the source, the backend refuses an `.acmod` imported from a different version
of it: import again after an edit. Given the `.acmod` alone, there is nothing to compare it with.

An ngspice or LTspice file has no way of its own to say where the knobs, audio input and output are.
Mark them with `*#acm` comment lines (`*#acm input in`, `*#acm output out`,
`*#acm pot Gain a wiper b value=1Meg taper=log`); the import reference in `audio-circuit-modeler`
(`docs/SPICE_IMPORT.md`) lists them and what the importer supports.

`acm_import` and `acm_run` come from `audio-circuit-modeler`, which is **not yet publicly released**.
Until it is, use the `livespice` path above, which is still the default. Details:
[`docs/acm-backend.md`](docs/acm-backend.md).

### Listen

```bash
python checkpoint_infer.py --checkpoint /tmp/ckpt/best.pt \
    --input dry.wav --output-dir /tmp/out/ --params "Sustain=0.7,Tone=0.4"
```

For real-time, interactive listening — turning the knobs live instead of re-rendering a file
per setting — load the exported `.param.nam` into
[**NAMix**](https://github.com/mrgeneko/NAMix), a free, cross-platform (Linux/macOS/Windows)
VST3/AU/standalone plugin built specifically to host parametric models like the ones this
toolchain produces: a model's own knobs surface directly in the plugin UI, driven by
[our NeuralAmpModelerCore fork](https://github.com/mrgeneko/NeuralAmpModelerCore)'s parametric
(FiLM-conditioning) support. NAMix's releases also ship several demo `.param.nam` files if you
just want to try the knob experience before training your own.

## How it works

```
 your input clip (e.g. a capture sweep)
     ↓  prepare_excitation.py → build_excitation.py
     (measure this circuit's saturation onset across the knob grid,
      then build an excitation that actually reaches it)
     ↓
.schx schematic + excitation                fixed-setting captures (.nam export or raw .wav)
    ↓  gen_dataset_from_schx.py                  ↓  gen_dataset_from_captures.py
    (simulate: excitation × N combinations)      (align each capture to a shared sweep, 1/file)
                        ╲                        ╱
                         Paired audio dataset (config.json, sweep.wav, outputs.npy, params.csv)
                             ↓  param_train.py  (train A2 Lite 4ch + Full 8ch jointly, FiLM knob conditioning)
                         .param.nam  (SlimmableContainer)
                             ↓  checkpoint_infer.py  (PyTorch inference at arbitrary knob positions — no C++)
                             ↓  NeuralAmpModelerCore  (ParametricWaveNet factory, C++ inference)
                         Real-time inference in a compatible host app
```

Two ways to reach the same dataset contract: simulate a circuit, or point at a folder of
real captures — see `gen_dataset_from_captures.py` in [`docs/scripts.md`](docs/scripts.md).

The excitation step is not a formality. Feeding a capture sweep straight in is the
documented cause of this pipeline's FiLM-runaway failures: such a file spends almost none of
its time near peak (0.07% of samples within 6 dB, measured on the standard sweep), so the
circuit's loud, clipping region is barely sampled and the model runs open-loop when a real
hot signal arrives.

`run_pipeline.py` orchestrates the `.schx` path's six steps in one command — three
pre-flight gates, then generate → combine → train; you can also run each script directly
(see `docs/scripts.md`).

---

## `run_pipeline.py` — the primary entry point

Runs **four** steps as one command — a pre-flight gate, then generate → combine →
train — with per-step timing, a durable **release folder**, and macOS/Linux
**sleep-inhibition** for long runs. Steps auto-skip when their outputs exist
(`--skip-generate/-combine/-train`, `--force-generate`).

| | | on failure |
|---|---|---|
| `STEP 1 / 4 — Preflight` | dead/reversed knobs, input calibration | **aborts** |
| `STEP 2 / 4 — Dataset Generation` | checks transient coverage, then renders every combination | **aborts** |
| `STEP 3 / 4 — Combine` | per-combination WAVs → `outputs.npy` | |
| `STEP 4 / 4 — Training` | FiLM-conditioned WaveNet → `.param.nam` | |

Why each gate exists, and what to do when one fires, is in
[`docs/checklist.md`](docs/checklist.md).

**Fleet mode** (`--fleet-workers host1,host2` or `--inventory [PATH]`,
docs/implementation-roadmap.md item 9): STEP 2 dispatches generation across a fleet via
`distribute_pull.py`'s own scheduling instead of rendering single-machine — Combine (STEP 3)
stays the one code path either way. Requires `--config`. See
[`docs/scripts.md`](docs/scripts.md#run_pipelinepy-fleet-mode--step-2-dispatched-across-a-fleet) for the design and what it does
and doesn't shard.

`--workspace <dir>` puts everything one run produces under a single directory —
`dataset/`, `checkpoints/`, `release/`, the model and the log — instead of naming
`--dataset-dir`/`--checkpoint-dir`/`--nam-output`/`--release-dir`/`--log` separately. A
workspace is per *run*: point a second run at a second directory and the first survives.
Any individual flag still wins, so the dataset can live on another disk. See
[`docs/scripts.md`](docs/scripts.md#--workspace--one-directory-per-run).

```bash
python run_pipeline.py \
    --workspace <run-dir> \
    --backend livespice --schx "<amp>.schx" \
    --knobs gain,tone,volume --random 200 --bounds tone=0.15,0.85 \
    --input guitar.wav --mmap \
    --crop-len 24000 --epochs 0 --restart-period 50 --batch-size 64
```

- `--epochs 0` = **open-ended training** (see param_train) — runs until you
  `touch <ckpt>/STOP`, exporting the best model continuously.
- **Monitor progress**: every step's output streams, timestamped, to both the terminal
  and `<dataset-dir>/pipeline.log` (`--log` to put it elsewhere) — `tail -f
  <dataset-dir>/pipeline.log` from another terminal to follow a long run, including
  live training epochs once it reaches that step. `<checkpoint-dir>/metrics.csv` has
  the same training progress in structured, per-epoch form (val ESR per tier).
- On completion it builds `<nam-output>_release/`: the best-full & best-lite
  `.param.nam`, the `.schx`, `metrics.csv`, a provenance `MANIFEST.md` (params +
  timing + hardware + git revs), and a runnable `reproduce.sh`. `--no-release` skips it.
- Generation flags (`--random`, `--bounds`, `--oversample`, ngspice `--koren` etc.)
  are forwarded to `gen_dataset_from_schx`; training flags to `param_train`.

### Per-circuit configs (`--config`)

A circuit's *recipe* — schematic, input, knob grid, fixed params, widths, and
hyperparameters — lives in a declarative TOML, so the pipeline stays generic (one
`run_pipeline.py`, one small reviewable file per circuit) instead of a script per
`.schx`. The per-run output paths stay off it:

```bash
python run_pipeline.py --config /path/to/device-config.toml --workspace ~/runs/device_run1
```

Any CLI flag overrides the config (config is loaded as argparse defaults). The tables:

| table | expands to | what it means |
|---|---|---|
| `[knobs]` | `--knobs` / `--range` | `NAME = [v1, v2, …]` — swept, becomes a model knob |
| `[fixed]` | `--fixed-params` | `NAME = v` — pinned for every render, **not** a model knob |
| `[defaults]` | `--defaults` | a *swept* knob's default position, recorded in the `.nam` |
| `[knob-kind]` | `--knob-kind` | `drive`/`hi`/`lo`/`mid`/`rms` — drives the sensitivity and preflight checks |
| `[knob-boost]` | `--knob-boost` | per-knob conditioning gain |
| `widths = [3,4,8]` | `--widths` | the model tiers to train |
| `gear_type = "pedal"` | `--gear-type` | the `.nam` metadata's gear kind (`pedal`, `amp`, `amp_cab`, `preamp`); **defaults to `amp`**, so set it for every pedal. `gear_make` / `gear_model` work the same and default to the circuit name. Top-level keys: put them before the first `[table]` |

A control in none of these is left at its `.schx` default.

**This repo carries no per-device configs of its own.** A `config.toml` is a *living*
recipe you maintain alongside your own circuits, distinct from a specific run's *frozen*
`reproduce.sh` output. Generate one with `scaffold_config.py` (see the walkthrough);
`examples/template.config.toml` is a minimal annotated one to copy from instead.

## Scripts

Full per-script reference (usage, flags, design rationale) lives in
[`docs/scripts.md`](docs/scripts.md). Quick index:

| Script | Purpose |
|---|---|
| `scaffold_config.py` | Generate a starting `config.toml` for a new circuit |
| `fleet_inventory.py` | `--probe-hosts` measures per-host cores/backends/accelerator/VRAM over SSH, plus ssh user/identity file from this machine's own `ssh -G`, and writes a reviewable `~/.config/parametric-nam/fleet.toml`; `train`/`max_render_s` are always left for you to set. Consumed via `--inventory` by `gate_config.py`'s, `run_pipeline.py`'s and `distribute_pull.py`'s fleet modes; `ssh_target.py` turns each host's recorded `address`/`user`/`port`/`identity_file` into the ssh config every fleet ssh/rsync call uses (per-host logins; the inventory wins over `~/.ssh/config` for the fields it sets) |
| `gate_config.py` | Runs the pre-generation gate in order (excitation sizing → transient coverage → preflight) and writes a fingerprinted `<config>.gate.json`; `--verify` refuses when the circuit, grid or excitation changed since it passed |
| `preflight.py` | Pre-generation sanity gate — probes a handful of points through the oracle before a full render; also provides `--find-peak` (saturation onset). With `--baseline-map` (default for the `acm` backend; `knob_map.py`) each knob's direction is judged over several settings of the other knobs, baselines where the probe clips are skipped, and a tone knob whose effect sits inside the first or last tenth of its travel is flagged |
| `grid_adequacy.py` | Measure whether a knob grid is dense enough |
| `measure_truncation.py` | Measure BDF2 truncation error, pick `oversample`. Long runs: `--checkpoint FILE` makes it resumable after a kill/crash (refuses to resume across a changed `.schx`, input or settings) |
| `measure_ngspice_timestep.py` | ngspice equivalent of `measure_truncation.py` — measures `maxstep` truncation error for a hand-written ngspice deck |
| `build_excitation.py` | Build a training excitation that covers the full input range |
| `prepare_excitation.py` | Size an excitation from measured saturation onset, automatically |
| `check_transient_coverage.py` | Gate: does the excitation reach saturation at every knob corner? |
| `check_input_headroom.py` | Warn if the excitation doesn't reach saturation at default knob settings (manual; `run_pipeline.py` does not run it) |
| `pick_dynamic_window.py` | Cut the most-dynamic N-second window out of a long real-playing clip |
| `apply_output_limiter.py` | Opt-in: soft-limit a rendered training-target WAV so the trainer sees an explicit output ceiling |
| `gen_dataset_from_schx.py` | Generate the dataset from a `.schx` |
| `shard_ctl.py` | Start / status / stop one dataset-generation shard, addressed by its output directory rather than a pid |
| `render_ngspice_deck.py` | Render a hand-written ngspice deck's knob sweep |
| `render_ltspice_deck.py` | Render an LTspice deck's knob sweep |
| `gen_dataset_from_captures.py` | Build a dataset from real hardware captures, no `.schx` needed |
| `capture_static.py` | Capture a *static* (non-parametric) NAM at one fixed knob setting of an `.acmod` or `.schx`, trained on the CPU by `pnam-train` (default) or by the upstream `neural-amp-modeler` trainer (`--trainer nam`) |
| `param_train.py` | Train a parametric NAM |
| `merge_tiers.py` | Assemble a multi-tier `SlimmableContainer .param.nam` from one or more existing `.param.nam` files' submodels |
| `checkpoint_infer.py` | Inference (Python, no C++), from a training checkpoint, multiple knob-setting `--params` sets per run |
| `nam_infer.py` | Inference directly from an exported `.param.nam`, no checkpoint needed — single-run (`--params`) or single-knob `--sweep` |
| `ab_realtime_playback.py` | A/B the Python forward pass against the host app's C++ playback (FiLM parity check) |
| `coverage_report.py` | Find holes in a sampled dataset |
| `sweep_report.py` | Visualize a set of WAVs at different knob settings |
| `per_combo_esr.py` | Per-combination validation ESR for a trained model — the standard way to judge an A/B |
| `level_band_esr.py` | ESR split by output level band — catches fade-out/quiet-tail bugs |
| `scan_film_runaway.py` | Scan a published `.nam` bundle for the FiLM/LeakyReLU runaway instability |
| `export_checkpoint.py` | Checkpoint → `.param.nam` |
| `bake_nam.py` | Freeze a knob setting for stock/upstream NAM plugins |
| `plot_tone_response.py` | Frequency-response chart for an exported `.nam` |
| `release_run.sh` | Verify + stage a finished run |

Several of these are validation tools rather than pipeline steps — which ones `run_pipeline.py`
runs automatically, which are one-time-per-circuit setup, and which are manual/investigative is
mapped in [`docs/checklist.md`](docs/checklist.md). How `export_checkpoint.py`, `merge_tiers.py`,
and `bake_nam.py` relate on the way from a checkpoint to a published `.nam` — and how
`capture_static.py` is a completely separate path, not a variant of it — is mapped in
[`docs/nam-lifecycle.md`](docs/nam-lifecycle.md).

---

## Backends

Four simulation backends: **`livespice`** (default, real-time-capable, `.schx`-native),
**`ngspice`** (offline, adaptive-timestep, for stiff/high-gain circuits translated from a
`.schx`), **`ngspice-deck`** (for a device with no `.schx` at all — a hand-written ngspice
netlist module, driven straight through `run_pipeline.py`/`gen_dataset_from_schx.py` now, not
just `preflight.py`/`prepare_excitation.py`), and **`ltspice-deck`** (for circuits ngspice
can't converge on, or where LTspice's answer is the stable one). Full comparison, when to
reach for each, and the real measured tradeoffs are in [`docs/backends.md`](docs/backends.md).
A fifth, **`acm`**, renders the same `.schx` circuits through an `acm_run`-compatible fixed-timestep
renderer (several times faster on tube amps, physical numerics, `.acmod` beside the schematic):
[`docs/acm-backend.md`](docs/acm-backend.md) (the renderer is not yet publicly released).

---

## Known Issues

Four documented failure modes and their investigations/fixes live in
[`docs/known-issues.md`](docs/known-issues.md):

- **Rare knob-corner blowup (FiLM/LeakyReLU runaway)** — a trained model spikes to tens or
  hundreds of times its normal peak at a specific, narrow knob-grid corner.
- **Excitation needs a silent lead-in** — a cold-start settling transient can corrupt renders
  for circuits with a slow-charging DC-blocking network.
- **`preflight.py`'s EQ-knob checks can be swamped by the circuit's own gain control** — a
  high-gain device's default probe settings can produce a false REVERSED/DEAD knob-direction
  reading.
- **Audible knob-move transient noise** (inference-side, not a training/dataset bug) — root
  cause is understood (network ring-buffer state across a conditioning change), not yet fixed.

---

## What a run produces

A **dataset** directory (`gen_dataset_from_schx --combine` format):
```
config.json   # {"knobs": [...], "bounds": {...}, "param_map": {...}, ...}
sweep.wav     # the dry input used
outputs.npy   # [N_combos, N_samples] float32
params.csv    # idx, knob1, ..., rms, peak, ok, error
```

A **release folder** (`<nam-output>_release/`, built by `run_pipeline`): every
per-tier `.best_<tier>.param.nam` plus the composite `.optimal.param.nam`, the
`.schx`, `metrics.csv`, `MANIFEST.md` (provenance: params, per-step timing, hardware,
git revisions), and a runnable `reproduce.sh`.

---

## Reference

The `.param.nam` file format, architecture details (weight layout, A2 layer structure), the
now-removed LoRA-style knob conditioning's history, and NAM ecosystem compatibility notes are
all in [`docs/reference.md`](docs/reference.md).

## System Requirements

Training parametric NAM models is GPU- and memory-intensive. Real device grids run into
hundreds or thousands of combinations (e.g. a real 5-knob amp's 1944), and real training
budgets run into the tens of thousands of gradient steps (see `--target-steps` above) —
CPU-only training isn't realistically feasible for a real run, not just slow. `--device auto`
(the default) refuses to start if no GPU/MPS device is detected, rather than silently queuing
a run that will never finish — pass `--device cpu` explicitly if you genuinely want to (e.g. a
short debugging run).

**This repo has mostly been developed and tested on Apple Silicon Macs with 24 GB+ unified
memory** (`--device auto` picks `mps` there). It has not been systematically benchmarked
across the NVIDIA/AMD VRAM spectrum, so treat any specific VRAM number below as a rough,
anecdotal data point, not a validated requirement. If memory is tight on your hardware,
training a single, narrower `--widths` value (instead of the default multi-tier slimmable
config) uses meaningfully less memory — `SlimmableParametricA2.forward()` runs every trained
tier's forward pass jointly, so VRAM scales with how many widths you train at once, and a
single width skips that entirely. `--batch-size` (default 64) is the other lever: on a 16GB
dedicated GPU, `--batch-size 32` or lower is a reasonable starting point — several fleet models
were trained at 32 on a 16GB AMD Radeon RX 9070 XT with no issues.

### Notes for AMD GPU users (anecdotal — not the main tested path)

PyTorch's ROCm build may lack compiled kernels for certain GPU architectures.
If you encounter `rocBLAS` errors or `illegal memory access` on an AMD GPU using the
gfx1034 architecture, two workarounds are needed:

1. **Missing `TensileLibrary.dat`** — create a symlink to the fallback database:
   ```bash
   ln -s TensileLibrary_Type_4xi8I_HPA_Contraction_l_Ailk_Bjlk_Cijk_Dijk_fallback.dat \
         /path/to/torch/lib/rocblas/library/TensileLibrary.dat
   ```

2. **Override GPU architecture** — set this environment variable before running
   training (maps gfx1034 → gfx1030, which has precompiled kernels):
   ```bash
   export HSA_OVERRIDE_GFX_VERSION=10.3.0
   ```

3. **Symlink missing architecture kernels** — create gfx1034 → gfx1030 symlinks
   so rocBLAS and MIOpen find suitable code objects for the actual GPU:
   ```bash
   LIBDIR="/path/to/torch/lib/rocblas/library"
   for f in "$LIBDIR"/*gfx1030*; do
     base=$(basename "$f")
     target="${base/gfx1030/gfx1034}"
     [ ! -e "$LIBDIR/$target" ] && ln -s "$base" "$LIBDIR/$target"
   done
   ```

---

## Build & Dependencies

**The easy path is `./setup.sh`** (see Quick Start) — it does everything below
idempotently. The manual steps are documented here for reference / troubleshooting.

### Python packages
Pinned in [`requirements.txt`](requirements.txt) (torch, numpy, scipy, soundfile):
```bash
pip install -r requirements.txt
```
For NVIDIA CUDA, install the matching `torch` build from the PyTorch index first
(see the note at the top of `requirements.txt`), then `pip install -r requirements.txt`.

On Debian/Ubuntu, `python3 -m venv` needs the separate `python3-venv` apt package
(`sudo apt-get install python3-venv`); `setup.sh` checks for it before creating `.venv`.
On a CPU-only Linux x86_64 box (e.g. a render worker), install the CPU `torch` build first —
the default PyPI wheel there is a CUDA build that pulls in several GB of `nvidia-*` wheels:
```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For AMD GPUs (Linux only), [ROCm](https://rocm.docs.amd.com) needs to be installed at the
OS level first, then the matching ROCm `torch` build in place of the CUDA one (see the same
note in `requirements.txt`) — and see "Notes for AMD GPU users" below for kernel-compatibility
workarounds this repo has needed past that point.

### .NET SDK + the oracle (for dataset generation)

`livespice_cli` — **the oracle** — lives in
[**`mrgeneko/livespice-cli`**](https://github.com/mrgeneko/livespice-cli), a small standalone
public repo, not here. This repo used to carry its own near-copy, and the two drifted, as
duplicates do: a fix making an unknown `--params` name a hard error (instead of silently
rendering at the defaults, so every "swept" combination comes out **identical** and the trainer
learns the knob does nothing) landed in one copy and not the other. Two tools built from one
schematic, disagreeing about what the device's knobs *are*. There is now exactly one. (It was
originally extracted from a C++ emitter project's `oracle/` directory — same reasoning, promoted to its own repo since it
has no other functional connection to this project or to that emitter.)

```bash
git clone --recurse-submodules https://github.com/mrgeneko/livespice-cli   # as a SIBLING of this repo
cd livespice-cli && ./build.sh
```
(.NET 10 SDK: `apt install dotnet-sdk-10.0` on Linux, `brew install dotnet` on macOS, or see
Microsoft's own installer/instructions at <https://dotnet.microsoft.com/download> for Windows or
any other install method. `--recurse-submodules` matters — LiveSPICE has its own nested
submodule; a plain clone leaves it empty and the build fails.)

`gen_dataset_from_schx.py` resolves the binary in this order: **`$LIVESPICE_CLI`** → a sibling
`../livespice-cli/publish/livespice_cli`. Set the env var if your checkout lives
elsewhere.

The oracle builds against **a fork of LiveSPICE, not stock upstream**: the `extern/LiveSPICE`
submodule of `livespice-cli` points at [`mrgeneko/LiveSPICE`](https://github.com/mrgeneko/LiveSPICE),
which at the pinned commit (`67b95b5`, 2026-10-03) is upstream `dsharlet/LiveSPICE` master plus nine
commits and nothing upstream lacks. They are changes to LiveSPICE's own solver and component models:
Newton-solver diagnostics (always-on convergence counters, residual-monitored backtracking, an opt-in
trust region — what `--newton-check` and `--trust-region` use); pentode model selection (plate-scaled
by default, or Koren) and opt-in interelectrode capacitance; the `CenterTapTransformer`
ampere-turns equation (upstream is missing a factor of 2); the `JFET` triode-region current
(matching SPICE level 1); a capacitor-current variable; and an export-to-C tool this project does not
use. A circuit with pentodes, a centre-tapped transformer or a JFET therefore does **not** render
identically on stock upstream LiveSPICE, and for those components the oracle is the fork's. (The
older rule here was "pristine upstream only, because an oracle built from the thing under test is
not an oracle"; the fork's changes were made to LiveSPICE, not to this toolchain, but they were
made while debugging against it, so the independence is weaker than that rule asked for. `build.sh`'s
fork-marker guard only looks at `Potentiometer.cs`, so it does not notice any of this.)

> **The micro-sign patch is gone, and deliberately.** LiveSPICE's `Quantity` parser knows
> `U+03BC GREEK MU` (and ASCII `u`) but *not* `U+00B5 MICRO SIGN`, so upstream reads `4.7µF`
> written with U+00B5 as **4.7 farads** — no throw, no warning, every capacitor a dead short, and
> the simulation confidently wrong. `livespice_cli` **normalises U+00B5 → U+03BC when it loads the
> schematic**, so both encodings render bit-identically and this needs no change to LiveSPICE itself.
> (Our library currently uses U+03BC in 6 of 23 files and U+00B5 in none — but U+00B5 is what most
> editors emit, so this was one save-from-the-wrong-tool away from a corrupted dataset.)

### ngspice (only for `--backend ngspice`)
```bash
sudo apt-get install ngspice   # Linux;  macOS: brew install ngspice
```
`spicelib` (in `requirements.txt`) is only the Python driver: it installs and imports without the
simulator, so a working `.venv` says nothing about whether ngspice renders will run. The
simulator is a system package pip can't install; `setup.sh` warns if `ngspice` isn't on `PATH`.

### LTspice on macOS (only for `--backend ltspice-deck`)

**Install the native build from analog.com — NOT `brew install --cask ltspice`, and NOT the
current `LTspice_26.pkg`.** Both of those are the *Windows* binary wrapped in CrossOver/Wine.
The GUI launches and looks fine, which is what makes this worth writing down: `-b` batch mode
then produces **no `.raw`, no `.log`, no output of any kind, and exit status 0** — even on a
five-line RC netlist. There is nothing to debug against, and it looks exactly like a circuit
that failed to converge. Verified 2026-08-27 against LTspice 26.0.2.1 (`NSPrincipalClass =
CXApplication` in its `Info.plist` is the giveaway; a Wine-backed bottle also shows up as
`~/Library/Application Support/LTspice/Bottles/`).

The working install is **LTspice XVII 17.2.4**, ADI's last native macOS release ("Download for
MacOS 10.15 and forward"), a universal arm64/x86_64 binary. It runs correctly on macOS 26.

Three requirements, each of which silently breaks it if missed:

1. **The bundle must be named exactly `LTspice.app`.** It hardcodes its own name internally.
   Renamed — even to something as close as `LTspice17.app` — every launch dies at startup with
   `NSInvalidArgumentException ... 'data parameter is nil'` from `newJSONValue`, before it
   reads your netlist. The crash names JSON, so it reads like a corrupt install or a failed
   update check; it is neither.
2. **`~/Library/Application Support/LTspice/lib/sub/` must exist**, holding
   `UniversalOpAmp2.lib` and friends. The installer's `postinstall` unpacks `lib.zip` there.
   Per-device LTspice deck generators in your private devices repo may reference that path directly.
3. **If a newer `LTspice.app` is already in `/Applications`, the 17.2.4 installer will not
   replace it** — macOS Installer refuses to overwrite a bundle carrying a higher
   `CFBundleVersion`, so 26.0.2.1 blocks it. It fails *silently*: the receipt registers
   (`pkgutil --pkg-info com.analog.LTspice` reports 17.2.4) and `lib.zip` lands, but the app
   is untouched. Check what you actually have before trusting the receipt:

```bash
plutil -p /Applications/LTspice.app/Contents/Info.plist | grep -E "ShortVersion|PrincipalClass"
#   want: "17.2.4"     and  NSPrincipalClass => "LTapplication"
#   wrong: "26.0.2.1"  and  NSPrincipalClass => "CXApplication"   <- Wine, batch mode is dead
```

If 26 is in the way and you want to keep it, install 17.2.4 to `~/Applications/LTspice.app`
instead — the name is what matters, not the directory, and
`ltspice_spicelib._find_ltspice_bin()` searches `~/Applications` **first**, then
`/Applications`, then honours an explicit `LTSPICE_BIN` env var override. Extract the app from
the pkg without running the installer:

```bash
pkgutil --expand-full ~/Downloads/LTspice.pkg /tmp/ltpkg17
ditto /tmp/ltpkg17/LTspice.pkg/Payload/Applications/LTspice.app ~/Applications/LTspice.app
xattr -dr com.apple.quarantine ~/Applications/LTspice.app
```

Smoke-test batch mode before blaming a circuit — this must write `rc.raw` and `rc.log`:

```bash
printf '* rc\nV1 in 0 SINE(0 1 1k)\nR1 in out 1k\nC1 out 0 100n\n.tran 0 5m 0 10u\n.end\n' > /tmp/rc.net
~/Applications/LTspice.app/Contents/MacOS/LTspice -b /tmp/rc.net && ls /tmp/rc.raw /tmp/rc.log
```

If you have a real `gen_<device>_ltspice.py` deck module to test against, render it
end-to-end the same way as a final check:

```bash
python render_ltspice_deck.py --pedal-dir path/to/your/devices \
    --module gen_mydevice_ltspice --tap spk --absolute --out-scale 0.1 tone.wav out.wav \
    --knob Drive=1 --knob Tone=1 --knob Level=1
# Compare the reported peak against what the circuit should produce at max drive -- a peak
# in the hundreds (rather than a plausible few volts) means LiveSPICE, not LTspice, rendered
# it (see docs/backends.md): IdealOpAmp has no supply rails and cannot saturate.
```

One gotcha that is not LTspice's fault: `.net` (or `.cir`) files must be plain SPICE netlists,
and LTspice **requires braces** around B-source expressions (`B1 a b V={min(...)}`), unlike
ngspice where they are optional.

## Related Repos

- [`livespice-cli`](https://github.com/mrgeneko/livespice-cli) — the oracle (`livespice_cli`), public
- [`NeuralAmpModelerCore`](https://github.com/mrgeneko/NeuralAmpModelerCore) — our fork,
  public. Adds the `"ParametricWaveNet"` architecture + live knob support on top of Steven
  Atkinson's original DSP core.
- Sample host app with working parametric-knob support, public, built against that fork:
  [`NAMix`](https://github.com/mrgeneko/NAMix) (Linux/macOS/Windows VST3/AU/standalone)

## Credits & Attribution

The copyright and license notices these projects require are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

This toolchain builds on several open-source projects and published models:

- **[LiveSPICE](https://github.com/dsharlet/LiveSPICE)** (Dillon Sharlet, MIT) — the
  circuit simulator `livespice_cli` builds against (a fork, `mrgeneko/LiveSPICE`, upstream plus nine
  commits, pinned in [`livespice-cli`](https://github.com/mrgeneko/livespice-cli)'s `extern/LiveSPICE`
  submodule; see "The oracle" above for what differs),
  and the reference for the tube-model equations. The ngspice backend's tube
  subcircuits are **ported from LiveSPICE's `Triode.cs` / `Pentode.cs`**.
- **[ngspice](https://ngspice.sourceforge.io/)** (BSD) — the adaptive-timestep SPICE
  engine used by the experimental `--backend ngspice`, including the **XSPICE** code
  models (originally Georgia Tech Research Institute) whose `filesource` feeds the input.
- **Tube models** (as implemented by LiveSPICE and ported here):
  - **Norman Koren**'s SPICE triode/pentode model — the `--koren` mode and all pentodes.
  - **Dempwolf–Zölzer** triode model — K. Dempwolf & U. Zölzer, *"A physically-motivated
    triode model for circuit simulations,"* Proc. DAFx-11 (2011) — the default triode model.
- **[Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler)** /
  **[NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore)**
  (Steven Atkinson, MIT) — the `.nam` format, the WaveNet ("A2") architecture, and the
  `SlimmableContainer` that this project targets.
- **[auraloss](https://github.com/csteinmetz1/auraloss)** (Christian Steinmetz, Apache-2.0)
  — not a dependency, but `param_train.py`'s multi-resolution STFT loss is a from-scratch
  reimplementation ported to match its `MultiResolutionSTFTLoss` formulas.
- **Ideal-transformer technique** — the ngspice output transformer uses the standard
  controlled-source (E+F) ideal-transformer method; the specific center-tapped
  equations are ported from LiveSPICE (above).

Underlying scientific-Python stack: PyTorch, NumPy, SciPy, soundfile.
