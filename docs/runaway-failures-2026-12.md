# Runaway / stability failures, Dec 2026: findings and remedies

Written 2026-12-22. Covers the Dumble 4-knob, AC30b and AC30c runs, plus related checks (JCM900, 5150, Mark V).
Numbers are from the post-training checks in `~/work/tmp/checks2/` on the blackbox and the release gate run locally.

## Common failure: FiLM runaway above the trained input level

A model that fits its training data well (median ESR 0.006-0.02) can still emit tens to millions of volts when the
input is louder than anything it saw, or when a particular knob corner was under-sampled.

| Model | Result | Where it fails |
|---|---|---|
| Dumble 4-knob (490 rows, epoch 409) | level gate PASS, scans at 2.92 V: 5 flagged (worst 5.5e6 V); 4.38 V: 17 flagged (7.7e8 V) | Volume=1, FETTrim=1, t=30-35 s |
| Dumble fine-tune ft1 (lr 1e-5, 531 rows) | 13 watched combos blew up during training; export fell back to epoch 1; scans same as above | same corner |
| Dumble retrain from scratch (531 rows) | 9 of 10 rollbacks used by epoch 234, lr crushed; exported epoch 228, median ESR 0.0287 (worse than 0.0222). Scans pending | Volume=1, FETTrim=1 |
| AC30b (490 rows, 800 epochs) | median ESR 0.0062; level gate PASS; grid-corner scan CLEAN at the 1.82 V training peak; at 2.73 V 29 corners flagged (worst 2e9 V), all Cut=1 | level extrapolation |
| AC30b release stability gate | FAILED: 2 flagged windows at TRAINED combos (max 54.7 vs median 0.72). Probe: attack-triggered, about 65 Hz (gated tone peak 10 V, sustained 0.65 V), at NormalVol 0.66-0.81, Bass 0.12-0.14, Treble 0.52-0.70, Cut 0.79-0.90 | interior of the grid, low Bass |
| AC30c (fine-tune of AC30b on a 3.0 V excitation, lr 1e-4) | unusable: loss 1e10-1e11 from epoch 1, 423 steps skipped, all 10 rollbacks gone by epoch 50, exported epoch-1 best with 33 combos beyond the export gate (max ESR 4.7e15) | the AC30b weights already explode on 3 V input |
| Dumble retrain r2 (post-checks, added 2026-12-22) | level gate PASS (2.6 dB). At the 2.92 V training peak: 1 flagged window (3.99 V, vs 5 flagged up to 5.5e6 V for the original). At 4.38 V (1.5x): 10 flagged, worst 9.2e5 V, all Volume 0.55-1, Level 0.55-1, FETTrim 0.55-1 | above the training peak |
| Orange (4 knobs, post-checks, added 2026-12-22) | **export gate FAILED at training time**: no recent best passed; epoch-796 best exported with 3 combinations beyond the gate (per-combination ESR 6196, 600 and 386, all at Treble ~1 with Bass/Volume low: Bass 0.1, Treble 1, Volume 0.1, Boost 0.1 and neighbours). Missed when the run was first reported, because the training log's gate lines were not read. Release: stability gate PASSED, strict gate FAILED (2 windows over 1.0 with the limiter off; worst 2.056 at Bass=Treble=Volume=Boost=1, where the real circuit's peak on the same clip is 0.63, so a fit error and not scaling). Level gate PASS (1.2 dB). At the 2.92 V training peak: clean (max 0.81 V). At 4.38 V (1.5x): 12 flagged, worst 1.3e5 V, mostly Treble=0.1, Volume=1 | above the training peak |
| JCM900, 5150 | clean, or only small over-peaks (5150 full grid: 10-15x median, worst 9.6 V) | none serious |

## What the failures taught us

1. **Grid-corner scans are not enough.** The AC30b passed a scan over its 81 grid corners and failed the release gate,
   which scans the combinations the model was actually trained on. The defect sat in the interior at low Bass. Every
   model needs the trained-combination scan (what `release_run.sh` does), not only corners.
2. **Median ESR hides runaways.** Several models with a good median had combinations at ESR 1e9-1e15. Only the
   per-combination ESR and the scans show it. The export gate catches the worst of these at export time.
3. **A model trained to a peak P is unsafe above P.** The AC30b is clean at 1.82 V and not at 2.73 V. A fine-tune at a
   higher peak cannot repair this: the starting weights already diverge on the taller input, so the guard skips the
   updates (AC30c).
4. **Adding hot-corner rows to an existing dataset can destabilise training.** Dumble 490 rows trained with zero
   rollbacks; the same recipe on 531 rows (41 hot-corner rows added) used 9 rollbacks. The hot rows are hard to fit
   and perhaps contain oscillation. We have not yet looked at their waveforms.
5. **Fine-tuning is not a rescue.** Dumble ft1 (lr 1e-5) and AC30c (lr 1e-4) both failed for different reasons: ft1
   blew up the watched combos, AC30c never made progress.
6. **The Studio's trainer build (ebe80a7) has no `--plateau-gain`**, so AC30b, Orange and AC30c ran the full epochs.
   The blackbox build (7d05414) has it.

7. **The retrained Dumble is far better at the training peak** (1 mild window instead of 5 runaways) even though its
   median ESR is worse (0.0287 vs 0.0222). So the extra hot rows helped where they were sampled, but nothing is safe at
   1.5x. Orange shows the same shape: clean at its peak, runaway at 1.5x. Treat 1.0x-peak-clean as the pass criterion
   and publish the usable input ceiling with the model.

## Process mistakes to avoid

- Reporting the AC30b as ready to publish before the release gate had run.
- Level-gate and scan configs without a `[knobs]` grid silently fall back to three settings or the min/max hypercube.
  Always pass a config with a `[knobs]` grid.
- The Studio disk reached 100 % (101 MB free). A new job there failed with "No space left on device". Intermediate
  `base/` and `out/` directories of finished datasets (about 21 GB for ac30c) are the first candidates, with approval.

## What can be done to improve

Training:
- **Train from scratch on the taller excitation** instead of fine-tuning (AC30d, running on the blackbox: the AC30c
  dataset, 490 rows, 3.0 V top chirp, same flags as AC30b plus `--plateau-gain 0.025`).
- **Add `--spectral-norm`** (the gate's own suggestion) for the AC30b interior defect. Check that the trainer build has it.
- **Lower the starting lr (5e-4) and try a new seed** for the Dumble retrain, after inspecting the 41 hot-corner rows
  for oscillation, clipping and DC drift. Drop or fix rows that are not physical.
- **Train past the observed need.** Choose the excitation cap from the highest level the plugin can deliver (0 dBFS =
  1 V in this pipeline) and require clean scans at 1.0x to 1.5x of the cap.
- **Dataset hygiene:** one shared input means hot rows can't be added with a different input, so decide the cap before
  rendering. Avoid mixing renders from different excitations.

Gates and tooling:
- Run the trained-combination scan (not only corners) before any recommendation to publish.
- Make `scan_film_runaway.py` report the knob settings and time of every flagged window in a single table, so interior
  defects are visible without the probe.
- Have the pipeline refuse a model whose scan at 1.0x the training peak flags anything, and warn if 1.5x flags more than
  a small count.
- Make the post-check scripts fail loudly when the config lacks `[knobs]`.
- Give the Studio an up-to-date trainer build with `--plateau-gain`, and add a disk-space check to `build_all.sh`.

Open decisions for the user:
- AC30b: publish with `--skip-stability` and the defect documented, or hold for AC30d / a spectral-norm retrain.
- Dumble: whether the r2 model (median 0.0287) is acceptable once its scans are in.
