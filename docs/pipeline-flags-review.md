# run_pipeline.py flags: which ones are still needed

Review for docs/config-workflow-plan.md. Nothing has been removed. Each proposal needs a decision.

## Method

- Parser: all 109 options, read from `run_pipeline.build_parser()`.
- **Read**: the option's destination is read as `args.<dest>` somewhere in `run_pipeline.py`.
- **Config**: a real config in this checkout or the device folders sets its key, or a `[table]`
  of that name (the device configs under `parametric-devices/amps`, and the test configs).
- A flag that is read but set by no config is CLI-only.
- Limits: "read" shows that the pipeline takes the flag, not that a downstream tool still uses
  what it forwards. Two flags are both in the parser and in a pre-parser (`--config`); that is
  deliberate, so the config's values can become defaults before the full parse.

## Dead: never read (3). Removed.

| Flag | Why |
|---|---|
| `--skip-headroom-check`, `--headroom-margin` | The headroom step was removed; both were hidden from help. Its replacement is `check_input_headroom.py` (run by hand). |
| `--param-sensitivity` | Not forwarded to the trainer, and its help said it had no effect. The trainer runs the check by default. |

## Config-set (31). Keep the config key. The CLI override is optional.

`--backend --conv --schx --gear-make --gear-model --gear-type --pedal-dir --module --probe-node
--maxstep --knobs --input --range --iterations --oversample --random --bounds --steps --knob-kind
--timeout-mult --epochs --restart-period --batch-size --lr --crop-len --widths --steps-per-epoch
--target-steps --seed --spectral-norm --cond-hidden`

Note `--knobs`, `--range`, `--knob-kind` and `--steps` are the flat forms of tables that the
config already has (`[knobs]`, `[knob-kind]`). Those CLI forms are the overrides the plan
removes (step 6).

## CLI-only (75). Proposed category.

**Keep as run-control flags** (these describe one run, not the device):
`--config --workspace --force-workspace --force-generate --accept-changed-settings --skip-generate
--skip-combine --skip-train --release-only --no-release --no-caffeinate --resume --trainer --workers
--device --log --checkpoint-dir --dataset-dir --nam-output --release-dir --pnam-train --mmap
--no-mmap --no-miopen --per-tier-clip --init-from`

- The four `--skip-*`/`--release-only` flags pick stages. They could become one `--stages` option
  (for example `--stages generate,combine,train,release`). That is a clear simplification.

**Training settings that belong in the config** (a device's training recipe, currently only on the
command line):
`--val-split --val-passes --clip-norm --lora-rank --mrstft-weight --repeats --restart-decay
--restart-max-period --restart-mult --stale-cycles --stale-epochs --speaker --defaults --knob-boost`

- `--defaults` and `--knob-boost` already have config tables, so the flags are duplicates.

**Gate and check policy** (overlaps with `gate_config.py`, which owns these):
`--skip-gate-check --require-gate --skip-transient-check --transient-margin --transient-peak
--skip-film-runaway-check --film-reference --allow-missing-combos`

- The gate's policy should come from the gate's sidecar, not from run_pipeline flags. Decide
  which of these stay.

**Fleet** (distribution across machines):
`--fleet-workers --fleet-chunks --fleet-chunk-size --inventory`

- Keep only if fleet mode is still used. Check `distribute_pull.py`'s own options first.

**Renderer pass-through** (forwarded to `gen_dataset_from_schx.py`; these tune the renderer):
`--acm-run --acm-emitted-lib --acm-lead-in --acm-tables --amp --circuit --input-upsample --koren
--max-crest --method --newton-check --nfb-comp --ot-damp --ot-snub --oracle-check --start-rung
--trunc-target --trust-region --no-anchors --values --accept-changed-settings`

- These describe how a circuit renders. The device's config should hold them. `--acm-run` is an
  environment setting (where the renderer binary is) and can stay as an override.

## Proposed order

1. Remove the 3 dead flags. No behaviour change.
2. Move the training recipe and renderer settings into config keys (they already load through
   `pipeline_config.py`, so only the schema changes).
3. Replace the four stage flags with `--stages`.
4. Decide the gate, fleet and renderer pass-through flags with you.

Do not remove any flag in the last three groups without a decision from you: they change what
the pipeline accepts on the command line.

## Decisions (reviewed with the maintainer)

| Group | Decision |
|---|---|
| Stage flags (`--skip-generate`, `--skip-combine`, `--skip-train`, `--release-only`, `--no-release`) | Replace with one `--stages generate,combine,train,release`. The old flags are removed and rejected with a message giving the new form. |
| Training settings (`--val-split`, `--val-passes`, `--clip-norm`, `--lora-rank`, `--mrstft-weight`, `--repeats`, `--restart-decay`, `--restart-max-period`, `--restart-mult`, `--stale-cycles`, `--stale-epochs`, `--speaker`) | Config keys only. The CLI forms are removed. |
| Renderer pass-through (`--nfb-comp`, `--ot-damp`, `--ot-snub`, `--koren`, `--newton-check`, `--trust-region`, `--max-crest`, `--method`, `--trunc-target`, `--start-rung`, `--oracle-check`, `--acm-tables`, `--acm-lead-in`, `--acm-emitted-lib`, and the rest of that group) | Config keys only. `--acm-run` stays as an environment override, because it names the binary on the machine. |
| Fleet (`--fleet-workers`, `--fleet-chunks`, `--fleet-chunk-size`, `--inventory`) | Keep. Fleet mode is still in use. |
| Gate and checks (`--transient-margin`, `--transient-peak`, `--skip-transient-check`, `--skip-film-runaway-check`, `--film-reference`, `--allow-missing-combos`) | The gate owns the policy. `gate_config.py` sets these from the config and the sidecar. `run_pipeline` keeps only `--skip-gate-check` and `--require-gate` as run-time choices. The other check flags are removed. |
| `--defaults`, `--knob-boost` | Already config tables. The CLI forms are removed. |

## Consequences for the plan

- Removing a CLI flag removes its argparse destination, so `pipeline_config.py` can no longer
  take its list of valid keys from `build_parser()` alone. Config-only keys need their own
  schema entry, and a test should check that every key the parser still accepts is in that
  schema, so the two cannot drift apart.
- The stage flags, the gate flags and the renderer flags all change what `run_pipeline` accepts
  on the command line. Each needs a deprecation message that gives the replacement, so an
  existing script fails with a clear reason rather than an unrecognised-argument error.

## Status: step 3 done

- The 45 flags in the decided groups are removed from the command line. Each is a config key
  (the training, renderer and gate groups) or, for the five stage flags, replaced by
  `--stages generate,combine,train,release`.
- Removed flags are refused before argparse, with the replacement in the message
  (`run_pipeline.REMOVED_FLAGS`, from `pipeline_config.py`). Removed config keys are refused by
  the loader with the same kind of message (`pipeline_config.REMOVED_KEYS`).
- A config-only setting has a default in `run_pipeline.CONFIG_ONLY_DEFAULTS`, equal to the flag's
  old default, so a run that sets nothing behaves as before.
- `reproduce.sh` for a run made without a config now points at `reproduce.config.toml` beside it,
  which carries the config-only settings the run used (including the derived `repeats`). Runs
  made with a config still point at the copied `config.toml`.
- `--acm-run` stays a command-line flag (an environment setting). `--circuit`, `--amp` and the
  renderer flags are config keys now.

Known follow-ups (not done in step 3):
- 14 of the 82 `reproduce.sh` scripts under parametric-nam-models use removed flags, so re-running
  those 14 fails with the message above. Options: rewrite each to a generated config (mechanical,
  but changes published scripts), or pin those releases to the commit they were built with.
- Examples in docs/ still show the removed flags (for example docs/acm-backend.md,
  docs/scaling-training.md, docs/new-circuit-walkthrough.md, docs/handoff-jcm900-parametric.md).
  They are examples, not behaviour, and need updating to the config form.
