# Config workflow: plan (in progress)

Status (2026-12-16): steps 1, 2, the flag removal and 4 are done. Steps 5–7 are not started. Branch `preflight-trim-plateau-sizing`. The flag-by-flag record is in [pipeline-flags-review.md](pipeline-flags-review.md).

## Problem

Going from a schematic to a trained model touches several tools, and each one reads the
device config its own way:

- `scaffold_config.py` writes `config.toml` with a placeholder `[knobs]` grid, then prints a
  `prepare_excitation.py` command for the user to copy and run. Sizing is a manual step.
- `run_pipeline.load_config` turned `[knobs]` into the `knobs` and `ranges` strings that the
  other tools use. `prepare_excitation._setup`, `gate_config` and `check_input_headroom` all
  depend on that conversion, directly or through `_setup`.
- `grid_adequacy.py`, `stability_sweep.py` and `measure_ngspice_timestep.py` each defined their
  own `load_config`.
- `run_pipeline.py` defined about 110 flags. Several of them (`--knobs`, `--range`,
  `--fixed-params`, `--acm-run`, `--oversample`) could override what the config says, so the
  effective settings depended on the command line as well as the file.

Failures from this were silent or late. The Mark V config had no `[knobs]` table at all, so
sizing found no knob ranges and failed; its knobs had been passed on the command line. A typo
in a key name was silently ignored by every tool. (`bounds` is a real run_pipeline key, the
per-knob range under `--random`, so it is not a typo.) Editing the knob grid after sizing leaves
the excitation stale, and nothing in the file says so.

## Goal

1. One loader that returns a typed config object. Every tool uses it, and nothing else reads
   the TOML. **Met for the loader and the readers** (steps 1–2). `scaffold_config.py` and
   `gate_config` still need checking against this (step 3).
2. `[knobs]` and `[fixed]` are the only knob and fixed-value tables. Unknown keys are an
   error, not ignored. **Met:** unknown and removed keys are refused by the loader.
3. Scaffold produces the config and the sized excitation in one command. The config records
   the grid it was sized against. **Not met** (step 3 below).
4. `run_pipeline` reads the gate's sidecar and checks that its fingerprint matches the config,
   instead of re-deriving the settings. **Not met** (step 5 below).
5. The config is the source of truth. CLI overrides are removed, or limited to paths and
   run-time settings (workspace, workers, trainer). **Partly met:** 45 training, renderer and
   gate flags are config-only now, and `--stages` replaces the stage flags. `--knobs`, `--range`
   and `--fixed-params` still override the config (step 6 below).

## Steps

Each step is a separate commit with tests. Each one leaves the pipeline working.

### Done

1. **Shared loader module** (`pipeline_config.py`, commit `2db3f00`). It returns a typed config
   with explicit key sets (`CONFIG_KEYS`, `CONFIG_ONLY`, `CLI_ONLY`), rejects unknown keys with
   a message that names the key, and has drift tests so the schema stays in step with the parser.
2. **Switch the readers** (commit `abc46a2`). `gate_config`, `prepare_excitation._setup` and
   `check_input_headroom` use the loader. `grid_adequacy`, `stability_sweep`,
   `measure_ngspice_timestep` and `check_input_headroom` no longer define `load_config`. They call
   `pipeline_config.load_raw`, which returns the validated TOML as written.
3. **Flag removal** (commits `0155267`, `80e0450`). This was not in the original plan. It removed
   45 `run_pipeline` flags. Stage flags became `--stages generate,combine,train,release`. Training,
   renderer and gate settings are config-only, each with a default equal to the old flag default
   (`CONFIG_ONLY_DEFAULTS`). A removed flag is refused before argument parsing with its
   replacement (`REMOVED_FLAGS`). Removed config keys are refused by the loader the same way
   (`REMOVED_KEYS`). `reproduce.sh` for a run without a config now points at
   `reproduce.config.toml`, which carries the config-only settings the run used. This departs
   from the deprecation step in the original plan: the flags were refused, not deprecated first.
   Ten published release scripts were rewritten to match (models repo, `303bd83`).

### Done (continued)

4. **Scaffold runs sizing** (2026-12-16). `scaffold_config.py` sizes the excitation by default for the
   excitation backends. `--skip-prepare-excitation` is the deliberate skip, and it prints the command.
   Sizing writes `<config>.sized.json`, recording the grid it was sized against and the excitation
   path. **Deviation:** the record is a sidecar, not keys in `config.toml`, so the strict loader
   does not need a schema change. It follows the gate sidecar's pattern. Scaffold setup now renders
   for minutes to hours by default.

### Remaining
5. **Stale check.** The loader or `gate_config` compares the grid recorded in the config with
   the current `[knobs]`, and names the sizing step if they differ.
6. **`run_pipeline` reads the gate.** It checks the gate sidecar's fingerprint against the
   config and stops with a clear message if the gate has not passed. It does not repeat
   sizing or checks itself.
7. **Retire the knob overrides.** `--knobs`, `--range` and `--fixed-params` become config-only,
   with the same refusal message as step 3 and no deprecation release. Path and run-time flags
   stay on the command line.

## Open questions

- Does `run_pipeline` need to run without a config (for example the ngspice-deck path, which
  takes `--pedal-dir` and `--module`)? If so, those become config keys as well.
- Should `[knobs]` keep the placeholder grid after sizing, or should sizing write a separate
  record? Keeping the placeholder makes a config easy to read but hides what was sized.
- Five published release scripts in the models repo still cannot be rebuilt: they name
  `configs/*.toml` files that were never committed. Whether to restore those configs or mark
  the releases as not reproducible is open.
- Should `input_level_dbu` be applied by the export code? No code reads it today.

Answered: which of the ~110 flags to keep. The flag review decided on each group, and step 3
removed the 45 it marked for removal. The classification is in
[pipeline-flags-review.md](pipeline-flags-review.md).

## Not in scope

- The training itself, the CPU trainer, and the release format.
- Changing what any check measures. This plan only changes how settings get to the tools.
