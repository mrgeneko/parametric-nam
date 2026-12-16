# Config workflow: plan (draft, not started)

Status: step 3 done (45 flags moved to config or replaced by --stages; reproduce.sh carries config-only settings in reproduce.config.toml). Follow-ups in docs/pipeline-flags-review.md.

## Problem

Going from a schematic to a trained model touches several tools, and each one reads the
device config its own way:

- `scaffold_config.py` writes `config.toml` with a placeholder `[knobs]` grid, then prints a
  `prepare_excitation.py` command for the user to copy and run. Sizing is a manual step.
- `run_pipeline.load_config` turns `[knobs]` into the `knobs` and `ranges` strings that the
  other tools use. `prepare_excitation._setup`, `gate_config` and `check_input_headroom` all
  depend on that conversion, directly or through `_setup`.
- `grid_adequacy.py`, `stability_sweep.py` and `measure_ngspice_timestep.py` each define their
  own `load_config`.
- `run_pipeline.py` defines about 110 flags. Several of them (`--knobs`, `--range`,
  `--fixed-params`, `--acm-run`, `--oversample`) can override what the config says, so the
  effective settings depend on the command line as well as the file.

Failures from this are silent or late. The Mark V config had no `[knobs]` table at all, so
sizing found no knob ranges and failed; its knobs had been passed on the command line. A typo
in a key name was silently ignored by every tool. (`bounds` is a real run_pipeline key, the
per-knob range under `--random`, so it is not a typo.) Editing the knob grid after sizing leaves the
excitation stale, and nothing in the file says so.

## Goal

1. One loader that returns a typed config object. Every tool uses it, and nothing else reads
   the TOML.
2. `[knobs]` and `[fixed]` are the only knob and fixed-value tables. Unknown keys are an
   error, not ignored.
3. Scaffold produces the config and the sized excitation in one command. The config records
   the grid it was sized against.
4. `run_pipeline` reads the gate's sidecar and checks that its fingerprint matches the config,
   instead of re-deriving the settings.
5. The config is the source of truth. CLI overrides are removed, or limited to paths and
   run-time settings (workspace, workers, trainer).

## Proposed steps

Each step is a separate commit with tests. Each one leaves the pipeline working.

1. **Shared loader module** (`pipeline_config.py`). It contains the parsing and validation
   now in `run_pipeline.load_config`, returns a dataclass (schx, input, backend, knob ranges,
   fixed values, oversample, and the rest), and rejects unknown keys with a message that names
   the key. Tests cover each key and the error cases. No caller changes yet.
2. **Switch the readers.** `gate_config`, `prepare_excitation._setup` and
   `check_input_headroom` use the new loader. The four standalone `load_config` functions
   (`grid_adequacy`, `stability_sweep`, `measure_ngspice_timestep`, `check_input_headroom`)
   go. Existing tests show whether each tool's behaviour is unchanged.
3. **Scaffold runs sizing.** `scaffold_config.py` calls `prepare_excitation` at the end, by
   default. `--skip-prepare-excitation` stays for a deliberate skip, and the printed command
   goes. The config records the grid it was sized against, and the sized excitation path.
4. **Stale check.** The loader or `gate_config` compares the grid recorded in the config with
   the current `[knobs]`, and names the sizing step if they differ.
5. **`run_pipeline` reads the gate.** It checks the gate sidecar's fingerprint against the
   config and stops with a clear message if the gate has not passed. It does not repeat
   sizing or checks itself.
6. **Retire the overrides.** Deprecate `--knobs`, `--range` and `--fixed-params` for one
   release, with a warning. Then remove them. Keep path and run-time flags.

## Open questions

- Does `run_pipeline` need to run without a config (for example the ngspice-deck path, which
  takes `--pedal-dir` and `--module`)? If so, those become config keys as well.
- Should `[knobs]` keep the placeholder grid after sizing, or should sizing write a separate
  record? Keeping the placeholder makes a config easy to read but hides what was sized.
- How many of the 110 `run_pipeline` flags are used in practice? Removing the unused ones is
  a cheap first cut and could be done before step 1.

## Not in scope

- The training itself, the CPU trainer, and the release format.
- Changing what any check measures. This plan only changes how settings get to the tools.
