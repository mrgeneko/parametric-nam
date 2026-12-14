# Knob encoder: encoder on vs off for 1- and 2-knob devices

Question: should the knob encoder (`--cond-hidden 8`) be on or off for devices with fewer than three knobs?
The trainer default is `default_cond_hidden(num_params)`, which returns 8 for 3+ knobs and 0 below. This
document records the comparison that tested that threshold.

## Setup

- Two datasets, one per knob count:
  - **1 knob:** an amp with one control (Volume), 11 corners.
  - **2 knobs:** a pedal with two controls (Drive, Tone), 50 corners.
- Width 4, 350 epochs (ends on a restart-cycle boundary), restart period 50, restart multiplier 2, decay 0.97,
  batch 64, lr 1e-3, crop 48000, 50 steps per epoch, MRSTFT weight 0.1, val split 0.05, 4 val passes.
- Encoder off: `--cond-hidden 0`. Encoder on: `--cond-hidden 8`.
- Seeds 60–65 for both knob counts (six seeds per arm). The metric is final validation ESR, lower is better.
- **These runs used the bounds flags** (`--gamma-bound 4 --beta-bound 20 --act-bound 16`). Those flags were removed from
  the trainer afterward, so the current trainer cannot reproduce these runs exactly. See "Caveats".

## Results

### 1 knob (six seeds)

| Seed | Encoder off | Encoder on | Better |
|---:|---:|---:|---|
| 60 | 0.0464 | 0.0397 | on |
| 61 | 0.0462 | 0.0652 | off |
| 62 | 0.0566 | 0.0574 | off |
| 63 | 0.0263 | 0.0240 | on |
| 64 | 0.0245 | 0.0240 | on |
| 65 | 0.0364 | 0.0408 | off |
| **Mean** | **0.0394** | **0.0419** | |

The encoder is better on three seeds and worse on three. The mean gap is about 0.0025 in favor of encoder off. The
per-seed spread (about 0.01) is larger than the mean gap, so the difference is within noise.

### 2 knobs (six seeds)

| Seed | Encoder off | Encoder on | Better |
|---:|---:|---:|---|
| 60 | 0.00776 | 0.00706 | on |
| 61 | 0.00762 | 0.01195 | off |
| 62 | 0.00847 | 0.01680 | off |
| 63 | 0.00964 | 0.01553 | off |
| 64 | 0.00651 | 0.00840 | off |
| 65 | 0.00778 | 0.01190 | off |
| **Mean** | **0.00796** | **0.01194** | |

The encoder is better on one seed and worse on five. Encoder off has the lower mean, by about 50%. The sign is
consistent across most seeds, but six seeds is still a small sample; a paired test on these differences
gives a two-sided paired t-test p ≈ 0.02 (mean difference +0.0041, t ≈ 3.4, 5 degrees of freedom).

## Reading

- **2 knobs:** the encoder made validation ESR worse on most seeds. This is the more consistent result.
- **1 knob:** no detectable difference. The encoder does not help, and it adds parameters.
- Neither result shows the encoder helping below three knobs. The evidence for the encoder at 3+ knobs
  comes from the JCM900 runs (see `docs/jcm900-parametric-results.md`) and is not re-tested here.

## Decision

Keep the trainer default: encoder off below three knobs (`default_cond_hidden` returns 0). No code change.

## Caveats

- **Bounds flags.** All runs above used the bounds configuration (FiLM gamma/beta and activation bounds).
  Bounds showed no detectable effect in the earlier study (see `docs/jcm900-parametric-results.md` and
  `docs/known-issues.md`), but these runs cannot be rerun with the current trainer.
  A check without bounds would be needed to confirm the threshold for the current configuration.
- **Small samples.** Six seeds per arm. The 2-knob result is suggestive; the 1-knob result is inconclusive.
- **Two devices only.** One 1-knob dataset and one 2-knob dataset. The threshold may depend on the device.

## Pending

- Mac Studio extra 2-knob seeds 67–74 (both arms) were queued with the same settings to test the 2-knob
  result more tightly. Their results are not included here yet.
