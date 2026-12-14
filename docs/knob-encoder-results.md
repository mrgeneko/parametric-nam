# Knob encoder: encoder on vs off for 1- and 2-knob devices

Question: should the knob encoder (`--cond-hidden 8`) be on or off for devices with fewer than three knobs?
The trainer default is `default_cond_hidden(num_params)`, which returns 8 for 3+ knobs and 0 below. This
document records the comparison that tested that threshold.

**Status (interim):** the 2-knob comparison has nine of 16 planned seeds. The 1-knob comparison has six seeds
per arm and is complete. Remaining 2-knob runs are listed under "Pending".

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

### 2 knobs (seeds 60–65 and 67–69, interim)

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
| **Mean** | **0.01100** | **0.01070** | |

Encoder on is better on four of nine seeds. The mean gap is −0.0003 (encoder on is marginally lower), and a
paired t-test gives t = −0.12 with 8 degrees of freedom (p ≈ 0.9). The earlier six-seed result, where encoder off
looked better, does not hold once seeds 67–69 are included. Seed-to-seed spread is large (for encoder off,
0.0065 to 0.0228), so these nine seeds do not separate the two arms.

## Reading

- **2 knobs:** no detectable difference across nine seeds. The encoder is not clearly helping or hurting.
- **1 knob:** no detectable difference across six seeds.
- Neither result shows the encoder helping below three knobs. The evidence for the encoder at 3+ knobs
  comes from the JCM900 runs (see `docs/jcm900-parametric-results.md`) and is not re-tested here.

## Decision

Keep the trainer default: encoder off below three knobs (`default_cond_hidden` returns 0). No code change.
The data no longer favor encoder off over encoder on for 2 knobs; they show no difference, so the default
stays at the simpler option (no encoder). Revisit once the remaining seeds are in.

## Caveats

- **Bounds flags.** All runs above used the bounds configuration (FiLM gamma/beta and activation bounds).
  Bounds showed no detectable effect in the earlier study (see `docs/jcm900-parametric-results.md` and
  `docs/known-issues.md`), but these runs cannot be rerun with the current trainer.
- **Small samples and large spread.** Six seeds for 1 knob, nine for 2 knobs. Seed-to-seed spread is larger
  than the differences being tested.
- **Two devices only.** One 1-knob dataset and one 2-knob dataset. The threshold may depend on the device.

## Pending

- 2-knob seeds 70–74 (both arms) on the Mac Studio. Seeds 70–72 are at about 150 of 350 epochs; seeds 73–74 are
  queued. This document will be updated when they finish.
