# Knob encoder: encoder on vs off for 1- and 2-knob devices

Question: should the knob encoder (`--cond-hidden 8`) be on or off for devices with fewer than three knobs?
The trainer default is `default_cond_hidden(num_params)`, which returns 8 for 3+ knobs and 0 below. This
document records the comparison that tested that threshold.

**Status:** the 1- and 2-knob comparisons are complete. The 1-knob comparison has six seeds per arm. The 2-knob comparison has
14 seeds per arm (seeds 60–65 and 67–74). Seeds 66 and 75 were never run for either arm; see "Pending". A single 7-knob
comparison (seed 60, current trainer, no bounds) is recorded below; it is not yet a seed set.

## Setup

- Two datasets, one per knob count:
  - **1 knob:** an amp with one control (Volume), 11 corners.
  - **2 knobs:** a pedal with two controls (Drive, Tone), 50 corners.
- Width 4, 350 epochs (ends on a restart-cycle boundary), restart period 50, restart multiplier 2, decay 0.97,
  batch 64, lr 1e-3, crop 48000, 50 steps per epoch, MRSTFT weight 0.1, val split 0.05, 4 val passes.
- Encoder off: `--cond-hidden 0`. Encoder on: `--cond-hidden 8`.
- Metric: final validation ESR, lower is better.
- **These runs used the bounds flags** (`--gamma-bound 4 --beta-bound 20 --act-bound 16`). Those flags were removed from
  the trainer afterward, so the current trainer cannot reproduce these runs exactly. See "Caveats".

## Results

### 1 knob (seeds 60–65, complete)

| Seed | Encoder off | Encoder on | Better |
|---:|---:|---:|---|
| 60 | 0.0464 | 0.0397 | on |
| 61 | 0.0462 | 0.0652 | off |
| 62 | 0.0566 | 0.0574 | off |
| 63 | 0.0263 | 0.0240 | on |
| 64 | 0.0245 | 0.0240 | on |
| 65 | 0.0364 | 0.0408 | off |
| **Mean** | **0.0394** | **0.0419** | |

The encoder is better on three seeds and worse on three. The mean gap is about 0.0025 in favor of encoder off.
The per-seed spread (about 0.01) is larger than the mean gap, so the difference is within noise.

### 2 knobs (seeds 60–65 and 67–74, complete)

| Seed | Encoder off | Encoder on | Better |
|---:|---:|---:|---|
| 60 | 0.00776 | 0.00706 | on |
| 61 | 0.00762 | 0.01195 | off |
| 62 | 0.00847 | 0.01680 | off |
| 63 | 0.00964 | 0.01553 | off |
| 64 | 0.00651 | 0.00840 | off |
| 65 | 0.00778 | 0.01190 | off |
| 67 | 0.01896 | 0.01060 | on |
| 68 | 0.02279 | 0.00894 | on |
| 69 | 0.00945 | 0.00509 | on |
| 70 | 0.00518 | 0.01169 | off |
| 71 | 0.00899 | 0.01143 | off |
| 72 | 0.00762 | 0.00712 | on |
| 73 | 0.01001 | 0.01101 | off |
| 74 | 0.00662 | 0.01745 | off |
| **Mean** | **0.00981** | **0.01107** | |

Encoder on is better on five of fourteen seeds. The mean gap is +0.00125 (encoder on is higher), and the median
paired difference is +0.0022, in the same direction. A paired t-test gives t = 0.71 with 13 degrees of freedom
(p ≈ 0.49). Seed-to-seed spread is large (encoder off 0.0052 to 0.0228, encoder on 0.0051 to 0.0175), so these
fourteen seeds do not separate the two arms. The mean leans slightly toward encoder off.

### 7 knobs (seeds 60–62, current trainer, no bounds)

A separate 7-control amp dataset (729 corners, the `jcm900_7k` set; 7 knobs, so the trainer default is encoder on).
Width 8, 350 epochs, both arms run for each seed on the Mac Studio with the current trainer (`pnam-train` 0.1.0, 85f7238)
and no bounds flags, so these runs can be reproduced with the present code. The encoder width is 8 in every run
(the default for 3+ knobs); other widths were not run for 7 knobs.

| Seed | Encoder off, val ESR | Encoder on, val ESR | Encoder off, held-out | Encoder on, held-out | Better (held-out) |
|---:|---:|---:|---:|---:|---|
| 60 | 0.0356 | 0.0270 | 0.0274 | 0.0258 | on (−6%) |
| 61 | 0.0352 | 0.0235 | 0.0284 | 0.0236 | on (−17%) |
| 62 | 0.0300 | 0.0406 | 0.0280 | 0.0356 | off (+27%) |
| Mean | 0.0336 | 0.0304 | 0.0279 | 0.0283 | about even |

Two metrics:
- **val ESR:** best validation ESR of the width-8 tier, as logged by the trainer.
- **held-out:** floored ESR from `tools/compare_grid.py` and `tools/aggregate_grid.py`, scored on the aligned validation
  windows (`7knob_compare_windows`, 729 entries). The misaligned window set was not used.

On the held-out windows the energy-weighted ESR is 0.0257 off and 0.0263 on. The per-grid-point median is 0.0228 off
and 0.0240 on, and the per-grid-point maximum is 0.21–0.23 off and 0.15–0.21 on.

The trainer's validation numbers favour the encoder on the mean and in two of three seeds. The held-out scoring
does not: the means are level, and the encoder loses on seed 62. The seed-to-seed spread is about the size of the
gap, so three seeds per arm cannot separate the arms.

## Reading

- **2 knobs:** no detectable difference across fourteen seeds (mean leans slightly toward encoder off, p ≈ 0.49).
- **1 knob:** no detectable difference across six seeds.
- **7 knobs:** three seeds per arm. On held-out scoring the encoder is not better on average (0.0279 off, 0.0283 on).
- Neither result shows the encoder helping below three knobs. The evidence for the encoder at 3+ knobs
  comes from the JCM900 runs (see `docs/jcm900-parametric-results.md`). The 7-knob runs do not reproduce it at width 8.

## Decision

Trainer default: encoder off below three knobs. `default_cond_hidden` returns 0 for 1–2 knobs and 8 for 3+
knobs; this is the code as it stands, and no change was needed. The 14-seed 2-knob comparison shows no detectable
difference, with a slight lean toward off, which supports the default. The encoder's benefit at 3+ knobs came
from the JCM900 runs. At 7 knobs, width 8, held-out scoring over seeds 60–62 does not reproduce it, so the 3+ knob
default is not confirmed for 7 knobs. The default is unchanged.

## Caveats

- **Bounds flags.** The 1- and 2-knob runs used the bounds configuration (FiLM gamma/beta and activation bounds).
  Bounds showed no detectable effect in the earlier study (see `docs/jcm900-parametric-results.md` and
  `docs/known-issues.md`), but these runs cannot be rerun with the current trainer. The 7-knob runs used no bounds and can be rerun.
- **Small samples and large spread.** Six seeds for 1 knob, fourteen for 2 knobs. Seed-to-seed spread is larger
  than the differences being tested.
- **Two devices only.** One 1-knob dataset and one 2-knob dataset. The threshold may depend on the device.

## Pending

- Seeds 66 and 75 do not exist for either arm (no run folders on the Mac Studio). The plan named 16 seeds, so two
  are missing from the 2-knob set. Run them if the 2-knob count matters for the record.
- 7-knob: three seeds per arm now scored (60–62). More seeds are needed, and so is a hidden-width test (16 and 32):
  the width of 8 was chosen on the 3-knob set, and an MLP with 7 inputs may need more units. Run folders are
  `k7_cur_e350_w8_enc{0,8}_s{60,61,62}` on the Mac Studio; scores are in `~/work/jcm900_7k_runs/grid_scores/k7_w8_seeds60-62.json`.
