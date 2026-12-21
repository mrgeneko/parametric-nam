# Adding extra combinations to an existing dataset (for fine-tuning)

When a stability scan flags knob corners that were never trained (the typical runaway: every trained combination
fits, but an untrained corner blows up), fine-tuning on the trained combinations does not reach it. Render the flagged
corners, append them to the dataset, and fine-tune with focus on them. Used for the DC-30 (rounds 5-6), the 5150 retrain
and the Orange FAC3 (2026-12-20).

The dataset stays one `outputs.npy` + `params.csv` + `config.json` + `sweep.wav`; the trainer sees the new rows as
ordinary combinations.

## 1. Pick the points

Take them from the scan, not from guesswork: the `FLAGGED ... corner=` lines of `scan_film_runaway.py` list knob values.
Per flagged region add (about 20-60 points in total, 5-15% of the dataset):

- the flagged corners themselves;
- jittered neighbours of them (about +-0.04 to +-0.08 per knob, clipped to the trained bounds);
- the untrained hypercube corners (`{lo, hi}^n`, minus the all-min / all-max anchors the random draw already holds);
- for a face (e.g. low Volume with high Treble) a coarse grid across the other knobs, plus a few random points inside it.

Random draws almost never land in a corner: with n knobs the chance that all of them sit within 0.1 of a bound is about
0.11^n.

Hold out a few points near the same corners (do not train on them) if you want to measure the effect on unseen points.

## 2. Render with the SAME renderer and settings as the base dataset

The base dataset's `config.json` records `backend`, `oversample`, `iterations`, `fixed_params`, `input_wav`, capture
chain and `output_scale`. Use exactly those.

- **Same `acm_run` build.** Different builds render the same circuit differently (the AC30 re-rendered on another
  machine's build differed by ESR 0.26 against its own dataset row). Set `ACM_RUN` explicitly.
- **Check before trusting new rows:** re-render one base combination (all-max is cheap to identify) with your
  command and compare with the dataset row. It must match to numerical noise (ESR below 1e-10 seen on the DC-30,
  5150 and AC30 when the build was right). If not, do not merge.
- **Same input.** `--input` is the base dataset's excitation, not a new one (the excitation is sized against the grid
  and sets the output scale).

One pinned point per run (the generator draws random combinations, but `--bounds K=v,v` with equal ends pins a value):

```
ACM_RUN=<same build> python gen_dataset_from_schx.py --backend acm --schx <circuit> \
  --knobs "K1,K2,.." --input <base excitation wav> --output out/<idx> \
  --random 1 --no-anchors --seed 0 \
  --bounds "K1=v1,v1" --bounds "K2=v2,v2" ... \
  --oversample <as in config.json> --iterations 256 --fixed-params "<as in config.json>" \
  --capture-hp-hz 18 --capture-order 3 --workers 1 \
  --skip-transient-check --skip-rail-check --no-output-normalize
```

Run 8-14 of them in parallel (`xargs -P`). A render takes about the same time as one base combination (1-3 minutes).
Each run writes `out/<idx>/sig/00/000000.npy` (raw, un-normalised) and a one-row `params.csv`; check `ok == 1`.

## 3. Scale and merge

- **Keep the base `output_scale`.** Multiply the raw rows by the base dataset's `output_scale` (in `config.json`). Do not
  recompute it: the fine-tune starts from weights trained at that scale. If a new row's raw peak is above
  `raw_global_peak` its normalised peak exceeds the target slightly (0.9026 seen, harmless); a large excess means the
  new point is much hotter than the base data and the scale should be revisited.
- **Index.** New rows continue the base `idx` column (base 0..N-1, new N..N+K-1). The trainer's combination order is the
  row position in `outputs.npy`, so append in `idx` order. Note `params.csv` rows of an existing dataset are in file
  order, not `idx` order: select rows by the `idx` column, never by line number.
- **Do not edit the base dataset in place.** Write a new directory:
  - `outputs.npy`: `np.lib.format.open_memmap(..., shape=(N+K, T))`, copy the base in chunks (clamp the last chunk with
    `min(i+chunk, N)`), then write the new rows.
  - `params.csv`: base header and rows, then the new rows in the same columns (`csv.DictWriter` with
    `extrasaction="ignore"`).
  - `config.json`: copy, set `combination_count` to N+K, optionally add a note listing the added `idx` range.
  - `sweep.wav`: symlink to the base file.
- Verify: `idx` values unique and contiguous, `outputs.npy` row count equals `params.csv` rows.

## 4. Fine-tune

Start from the best checkpoint of the model you are fixing and focus the new rows plus the cumulative bad set:

```
pnam-train --dataset <merged dir> --init-from <best.ckpt> --focus-combos <bad set>,<N..N+K-1> --focus-fraction 0.4-0.5 \
  --lr 1e-5 --epochs 40 --step-skip-factor 20 --skip-param-sensitivity ...
```

- `--focus-combos` indices are row positions (= `idx` for the merged dataset), so the new rows are `N..N+K-1`.
- Keep the earlier bad combinations in the focus list (fixing some regresses their neighbours); do not use uniform resume
  rounds afterwards (they made the Dumble worse).
- Judge by the reference-clip scans at 1.0 V and the top of the trained level range, not by the per-combination ESR:
  the flagged corners are not in the validation set. A flagged level above the excitation's highest chirp is a level
  extrapolation, and more knob data will not fix it; extend the excitation instead.
- If the same combination keeps blowing up after a round with the added points, stop fine-tuning and retrain from scratch on
  the merged dataset.

For a fresh run on the merged dataset use the normal training command with `--dataset <merged dir>` (no `--init-from`
and no focus); scale `--steps-per-epoch` with the combination count.
