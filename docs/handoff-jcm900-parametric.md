# Handoff: JCM900 parametric NAM runaway work

Purpose: everything another AI session needs to continue this work without the original conversation.
Read this first, then `docs/jcm900-parametric-results.md` on branch `results-encoder-stability` for the
numbers. Verify any path or branch before relying on it: state changes between sessions.

> **Status update (2026-12-13).** This handoff is a snapshot from December 7 and is superseded in these ways:
> - The output limiter (schema 5) and the FiLM/activation bounds (schema 4) were removed from the trainer and the NAM core
> (trainer `7071c41`, core `662bf7d`). `--gamma-bound`, `--beta-bound`, `--act-bound`, `--output-limit` and
> `--overshoot-weight` no longer exist. Schema 3 (the knob encoder) is the newest format.
> - The release candidate (seed 62) was trained with the bounds and the limiter, so the current trainer cannot reproduce it.
> - Sections 2, 3 and 9 below describe the state on December 7. Where they name the removed flags, branches or limits,
> those are history, not current instructions.

## 1. Goal and current state

- Build a knob-conditioned ("parametric") NAM for a Marshall JCM900 (knobs: Preamp Volume, Gain
  Sensitivity, Master Volume B) at width 4 that does not run away (volume spikes, peaks into the
  thousands on some high-drive inputs) and has good ESR.
- Status: research phase, nothing released. No model has shipped, so no schema bump is needed.
- Release candidate (decided by the user): encoder-on, seed 62 (`jcm900_g_w4_act16_s62`,
  file `jcm900_g_w4_act16_s62.best_full.param.nam`). Recorded Dec 7, 2026.
- Open decisions are listed in section 9. Do not train, push, or commit without the user's approval.

## 2. Repositories, branches, worktrees

| Location | What it is | State |
|---|---|---|
| `/Users/gene/work/parametric-nam` | Trainer repo (`param_train.py`, `scan_film_runaway.py`, `release_run.sh`, `per_combo_esr.py`, `checkpoint_infer.py`) | Checked out on **`main`**, up to date. Includes the act-bound code, strict gate and release criterion (PR #1, merged at `e1e0d86`). |
| same repo, branch `act-bound-and-new-data` | The act-bound code. Commits `5e7bb27` (act-bound, overshoot penalty, options), `6f0c779` (loud-attack data, second gate clip `reference/film_runaway_reference_v2.wav`) | Ahead of `8e3b2a6`. Not pushed. |
| `/Users/gene/work/parametric-nam-results` (git worktree, branch `results-encoder-stability`) | Worktree from `act-bound-and-new-data` | Commit `48da49e` adds `docs/jcm900-parametric-results.md`. This handoff doc may be uncommitted here. |
| `/Users/gene/work/tmp/trainer_actbound` | `git archive` snapshot of `act-bound-and-new-data` (NOT a git repo) | Used to run training and all act-bound evaluations and scans. Has `reference/` with both gate clips. |
| `/Users/gene/work/neural-amp-modeler` | Fork of the NAM trainer. Branch `parametric-film-encoder`, commit `89e3ee0` | Port of the parametric WaveNet and the `.nam` reader/writer, with tests. Not connected to training. |
| `/Users/gene/work/NeuralAmpModelerCore` | C++ core fork | READ ONLY here. Reader supports schemas 1-3 (`kMaxParametricSchemaVersion = 3`); schemas 4 and 5 were removed (core `662bf7d`). |

Rule: an evaluation or scan must use `trainer_actbound` (or any checkout of `act-bound-and-new-data`).
Before PR #1, `main` silently ignored `activation_bound`, which caused invalid results once. Since `e1e0d86`, `main` reads it. Check that `main` contains `e1e0d86` before trusting evaluations.

Python: use `/Users/gene/work/parametric-nam/.venv/bin/python` for all trainer and eval scripts. Run
scripts with the snapshot directory as cwd. Use `python -I` only for reading untrusted files.

## 3. Key files and what they do

- `param_train.py` (trainer). Flags: `--cond-hidden N` (knob encoder width; default 8 for 3+ knobs, 0 below),
  `--save-every`, `--widths`, rollback flags. `--gamma-bound`, `--beta-bound`, `--act-bound`, `--output-limit` and
  `--overshoot-weight` were removed in `7071c41`.
- `scan_film_runaway.py` (release stability gate). Flags a window only if it is > 8x the model's median
  window peak AND > 3 V. Needs `dataset_params.csv` and `dataset_config.json` (with `input.peak`) beside the
  `.nam`. Without them it scans a 0/1 hypercube and reports extrapolation as instability.
- `release_run.sh`. Runs the stability gate at step 5.5 (`STABILITY_REF` defaults to
  `reference/film_runaway_reference.wav`). Runs on `main` since PR #1, which includes the loader fix.
- `per_combo_esr.py --checkpoint ckpt/best.pt --dataset <ds> --tier full [--max-s S] -o out.csv`.
  Writes `Preamp Volume,Gain Sensitivity,Master Volume B,esr` rows. `--max-s 248.1` for the 248 s recording.
- `checkpoint_infer.py`. Loads checkpoints; passed `act_bound` until the bounds were removed in `7071c41`.
- `film_check/` scripts (in `/Users/gene/work/tmp/film_check/`):
  - `run_tier_sweep.sh MODEL WIDTH`: strict gate sweep, 8 chunks. Prints one `=== chunk N` block per chunk.
    Uses `GATE_REF` env to choose the clip. It hides stderr, so a failed run shows `0/8 chunks`, not an error.
  - `onoff_tier.py`: one chunk. It imports `scan_film_runaway` from `/Users/gene/work/parametric-nam`
    (main, which has the act-bound fix since PR #1). `film_check_ab/` imports the snapshot and also works.
  - `film_check_ab/`: copies of `onoff_tier.py` and `run_tier_sweep.sh` that import from the snapshot. Use these.
  - `gate.py LOG...`: prints PASS or FAIL per log (ceiling 1.0, needs all 8 chunks).
- `compare.py` (in `/Users/gene/work/tmp/jcm900_cond32/eval/`): `compare.py NAME BASE.csv RUN.csv ...`,
  per-combo comparison.
- `docs/jcm900-parametric-results.md` (results branch): full write-up.
- Limiter test scripts (in the Claude scratchpad, `/private/tmp/claude-501/-Users-gene-work/d0cf450d-a2b0-437b-bb40-929d4e661f99/scratchpad/`):
  `limiter_limelight.py`, `limiter_gain.py`, `transfer.py`. May be cleared; re-create if missing.

## 4. Data

- Dataset (current, with loud attacks): `/Users/gene/work/tmp/jcm900_g/dataset/` (`config.json` with
  `input.peak 2.0`, `params.csv`, `outputs.npy`, `sweep.wav`). Excitation:
  `/Users/gene/work/tmp/jcm900_g/jcm900_g_excitation.wav` (326 s, peak 2.0).
  343 cells on a 7x7x7 grid (knob values 0.1, 0.25, ..., 1.0 per the bounds in config.json; the trainer normalizes knobs to 0-1).
- Gate clips (in `parametric-nam/reference/` on the branch, and in the snapshot):
  - `film_runaway_reference.wav` (clip A)
  - `film_runaway_reference_v2.wav` (clip B; on `main` since PR #1)
- Held-out set: `/Users/gene/work/tmp/heldout_jcm900/` (`dataset/`, `heldout_excitation.wav`, 64 off-grid corners,
  new synthetic audio, render with `--transient-peak 1.2`). Per-combo results in `pc/`.
- Real-guitar test audio: `~/Library/Mobile Documents/com~apple~CloudDocs/Downloads/limelight.wav`
  (21.65 s, mono, 48 kHz, 24-bit, native peak 0.467). Also `/Users/gene/cmx/limelight.wav` (unverified copy).

## 5. Runs (all `/Users/gene/work/tmp/`)

Common recipe (encoder-on bounded arm, seed S):

```
param_train.py --dataset /Users/gene/work/tmp/jcm900_g/dataset --output <run>/<name>.param.nam
  --checkpoint-dir <run>/ckpt --epochs 2828 --restart-period 50 --restart-mult 2 --restart-decay 0.97
  --batch-size 64 --lr 0.0003 --crop-len 48000 --steps-per-epoch 50 --mrstft-weight 0.1
  --val-split 0.05 --val-passes 4 --device auto --seed S --amp off --cond-hidden 32
  # Historical: --gamma-bound, --act-bound, --beta-bound, --output-limit and --overshoot-weight were here.
  # They were removed in 7071c41 and the current trainer rejects them.
  --widths 4 --save-every 100 --per-tier-clip --skip-nonfinite-grad --rollback-factor 5
  --rollback-every 25 --max-rollbacks 5 --rollback-patience 2 --rollback-lr-recover 50
```

Run from the snapshot directory with the parametric-nam venv python. Each run takes about 24 h wall-clock
(about 33 s per epoch with four in parallel). Each folder has `queue.sh` (the exact command), `queue.log`,
`train.log`, `ckpt/` (best.pt, latest.pt, epoch_*.pt, metrics.csv), and the exported
`<name>.param.nam` and `<name>.best_full.param.nam`.

| Arm | Folders | cond-hidden | Notes |
|---|---|---|---|
| encoder on, bounded | `jcm900_g_w4_act16_s59..s62` | 32 | Primary arm |
| encoder on, no bounds | `jcm900_g_w4_act16_nobound_s59..s62` | 32 | gamma/beta bounds off; act-bound 16 kept |
| encoder off | `jcm900_g_w4_act16_noenc_s59..s62` | 0 | Same as bounded otherwise |
| earlier, for reference | `jcm900_cond32`, `jcm900_2100` (baseline ckpt 1487), `jcm900_w4s43`, `jcm900_g`, `jcm900_d`, etc. | various | Older configs, different dataset/settings. Do not compare directly. |

Result files per run folder:
- `pc_full_248.csv` (bounded), `pc_248_nobound.csv`, `pc_248_noenc.csv`: per-combo ESR on the 248 s recording.
- `/Users/gene/work/tmp/heldout_jcm900/pc/{act16,nobound,noenc}_sXX.csv` and `r3.csv`, `gb4_s55.csv`:
  held-out per-combo ESR.
- Gate logs: `/Users/gene/work/tmp/film_check/jcm900_g_w4_act16_s*_gate{A,B}.log`,
  `jcm900_g_w4_act16_nobound_s*_gate{A,B}.log`, `jcm900_g_w4_act16_noenc_s*_gate{A,B}.log`.
- The earlier encoder-off gate and ESR outputs were computed from `main` (wrong). They were moved to
  `/Users/gene/work/tmp/invalid_main_code/`. Do not use them.

Seed note: MPS training is nondeterministic. A seed is one random draw, not a reproducible run.

Stability scan outputs: `/Users/gene/work/tmp/stability_scan/<name>/` with `model.param.nam`,
`dataset_params.csv`, `dataset_config.json` (input peak 2.0), and `scan.txt` (verdicts). Script:
`run_scans.sh` (two sequential lanes; a parallel-8 version was killed by a kernel panic).

## 6. Results so far (short form; full detail in the results doc)

- Bounds (gamma/beta): no detectable effect. Closed.
- Encoder on vs off (four seeds each):
  - 248 s ESR: encoder on 0.0282, off 0.0359 (about 21% lower with encoder, Welch p ~ 0.03).
  - Held-out ESR: 0.0449 vs 0.0484 (about 7%, p ~ 0.33, not significant).
  - Strict gate (both clips, unlimited peak <= 1.0): encoder on 3 of 4 seeds pass (seed 59 fails, 1.7);
    encoder off 8 of 8 sweeps pass (peaks 0.82-0.89).
- Existing stability gate (scanner from snapshot): all eight models clean. Highest window peak 0.990 (encoder on seed 59).
- Limiter (limelight.wav, candidate encoder-on seed 62): never engages at native, 2x, 3x, or input peaks up to 4.7.
  Overshoot only at input peak 14 (raw 1.29).
- Dropped: LoRA (withdrawn in the core fork); spectral norm (r4, worse, +33% ESR).
- Overshoot penalty: ~7-8% mean ESR gain, inconsistent across runs.

## 7. Procedures

### Evaluate a new model (strict gate, both clips)
1. Use the `act-bound-and-new-data` code: `film_check_ab/run_tier_sweep.sh MODEL 4` with
   `GATE_REF=<snapshot>/reference/film_runaway_reference.wav` (and `..._v2.wav` for clip B). Redirect to
   a log in `film_check/`.
2. Run all eight chunk sweeps (two clips x four seeds) in parallel: 30 cores, ~1.4 cores per process, about
   10 min per chunk when eight run together. Expect about 1 h per model set.
3. `gate.py LOG...`. A `0/8 chunks` result means the sweep crashed (stderr is hidden). Re-run one chunk by hand
   to see the error.

### Per-combo ESR
```
cd <snapshot>; <venv>/python per_combo_esr.py --checkpoint <run>/ckpt/best.pt \
  --dataset /Users/gene/work/tmp/jcm900_g/dataset --tier full --max-s 248.1 -o <run>/pc_248_X.csv
```
Held-out: `--dataset /Users/gene/work/tmp/heldout_jcm900/dataset`, no `--max-s`.

### Stability scan (release gate)
1. Stage: new folder with `model.param.nam` (copy of `best_full.param.nam`), `dataset_params.csv` (copy of
   `jcm900_g/dataset/params.csv`), `dataset_config.json` with `{"input": {"peak": 2.0}}`.
2. Run: `cd <stage>; <venv>/python <snapshot>/scan_film_runaway.py --nam <stage>/model.param.nam
   --reference <snapshot>/reference/film_runaway_reference.wav --freq-probe 1 > scan.txt 2>&1`.
   Use absolute paths. Run at most two at a time.
3. Verdict: a line `total flagged window` or `EXTRAPOLATION` means fail. `all tiers clean` means pass.

### Limiter sweep
Load with `load_all_submodels` from the snapshot's `scan_film_runaway`. Use the widest tier `[-1][0]`.
Raw output: set `m.out_ceiling = 0`. Limited: restore it. Inputs in float32, shape `(1, 1, L)`, knobs as
`torch.tensor([[k1, k2, k3]])` in 0-1.

## 8. Rules and constraints (from the user, standing)

- Commits: use the GitHub noreply address (`211881000+mrgeneko@users.noreply.github.com`), never the personal address.
- No attribution lines in commit messages or PR descriptions.
- Never force-push. Do not push or commit unless asked.
- Do not start new training runs without asking. Do not re-run baseline configs ("I don't want them").
- Use `SendUserFile` to send files to the user on another device.
- Keep the scan/eval parallelism to two at a time. A kernel panic occurred with eight scans plus the local LLM server.
- The splash LLM server is down by the user's choice.

## 9. Open decisions and next steps (in suggested order)

1. **Fix `main`: done.** PR #1 merged the act-bound fix into `main` at `e1e0d86`, so the release script, scanner and `checkpoint_infer.py` now handle `activation_bound`.
2. **Set the release criterion in writing** (done, then revised): the limiter is removed, so the gates apply to the model's own output. See `docs/release-criterion.md`.
   The user has said a model that needs the limiter to pass has failed.
3. **Release candidate: decided.** Encoder-on seed 62 (see section 1). Passes the strict gate on both
   clips (peaks ~0.85) and the existing stability scan (0.851, clean). Encoder-off is the fallback
   if runaway robustness is later judged more important than ESR. Revisit only with the user.
4. **Retired (limiter removed in `7071c41`).** Was: **test the limiter at the knee**: 343-corner sweep on limelight.wav, and a hotter real DI recording if one exists.
5. **Gate stimulus**: the reference clip is bright (centroid 8.9 kHz); spikes vanish with a 4 kHz lowpass.
   Decide whether they matter for real playing; if so, build a guitar-realistic gate clip.
6. **Cause of divergence**: check whether the learning-rate schedule explains why the same config is stable in some runs.
7. **More seeds only if a decision depends on it**: about 24 h per run, needs approval.
8. **Plugin**: the C++ reader supports schemas 1-3 (schema 4 and 5 were removed). Needed before any model ships.
9. **Claude Docs findings doc** (project `9d7ca852-6783-420d-ab91-27c598200857`, node `cc1cd897-a0e5`, URL
   https://claude.ai/artifact/LSwF7zDc8zp5R1Kt94it94): current through the release candidate, limiter, and stability sections. The main caveats are in `docs/jcm900-parametric-results.md`.

## 10. Known gotchas

- `sed -i` on macOS needs `''`. `timeout` is not installed; use the Monitor tool or background jobs.
- Shell loops that wait must stay under the 10-minute tool timeout. Use repeated short waits or Monitor.
- Background scripts launched from a previous session may die at session end (the scans did). Check for
  completion markers (`done` files) and `scan.txt` tails before assuming a result.
- `film_check/onoff_tier.py` and `scan_film_runaway.py` on `main` ignore `act_bound`. Always check which
  `sys.path` a script imports from.
- The trainer writes `best.pt` by validation loss, not by gate result. The gate result is the release criterion.
- The reference clip A is the one `release_run.sh` uses by default; clip B exists only on the branch.
- Monitor/ScheduleWakeup notifications from earlier sessions may arrive out of context. Verify state before acting.
