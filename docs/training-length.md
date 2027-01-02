# How long to train: loose guidelines (2026-12-20)

Based on two long runs on the current recipe (exponential learning-rate decay, `pnam-train`, width 8, fp32), plus the
short experiments around them. **Two data points that differ in knobs, combinations and circuit cannot separate those
factors**, so treat everything here as a starting point to check against the run's own validation curve, not as a rule.
The fleet's older models (3,000 to 10,000 short epochs, cosine restarts, another trainer) are not comparable and are
left out.

## The data

| Run | Knobs | Combinations | Batch x steps/epoch | Epochs | lr-gamma | Result |
|---|---|---|---|---|---|---|
| EVH 5150III Lead | 7 | 500 | 64 x 149 | 2500 | 0.9972 | validation ESR within 10% of final by epoch ~300 (44k steps), within 3% by ~700 (104k steps, about 13,000 crops per combination), flat at 0.0622 from ~700 to 2500; best 0.0613 |
| Dumble Overdrive Special 124 | 8 | 1000 | 64 x 297 | 2500 schedule, stopped at 605 + 148 | 0.99816 | still improving at epoch ~750 (about 220k steps, 14,000 crops per combination): the epoch-605 model had validation 0.07, 148 more low-rate epochs gave 0.032; never seen to plateau |
| Matchless DC-30 Channel 1 | 4 | 400 | 16 x 475 | 400 (running) | 0.983 | not finished; about 190k steps but only about 7,600 crops per combination |

5150 mean validation ESR by window: epochs 200-400 0.0685, 400-700 0.0642, 700-1000 0.0623, 1000-2500 0.0622. The learning
rate was 7e-5 at epoch 700 and below 1e-5 from about epoch 1000. A warm restart at lr 3e-4 for 200 epochs reached 0.0594
once (epoch 21, a noisy dip) and then settled at 0.0608-0.0612: more epochs at any rate did not help.

## Guidelines

1. **Plan in steps per combination.** Both runs sit at about 13,000 to 14,000 training crops per combination at batch 64,
   crop 48,000, width 8. A starting estimate is `steps = 13,000 x combinations / batch`; for 400 combinations at batch 64
   that is about 80,000 steps. Convert to epochs with the pipeline's steps per epoch (it holds repeats at 20, so steps per
   epoch is `combinations x 20 x 0.95 / batch`; asking for fewer steps does not change that). A hard device may need more.
   A smaller batch is not equivalent: the DC-30 sees about half the crops per combination.
2. **The schedule matters more than the epoch count.** Nothing improved once the rate was below about 5e-5 to 7e-5. Aim
   to reach about 5e-5 at 40-50% of the run and end near 1e-5 to 1e-6: `lr-gamma = (final_lr / 1e-3) ^ (1 / epochs)`, with
   the final rate chosen on purpose. Without `--lr-gamma` the pipeline now picks the value that ends at 1/100 of `--lr`. The 5150's 2500-epoch schedule wasted its last 1800 epochs; 700-1000 epochs with the
   same steps per epoch would have given the same ESR.
3. **Stop on a plateau.** A 100-epoch mean validation ESR that moves less than 1% is a plateau. (No early-stop option yet.)
4. **Knob count** enters through how many combinations are needed (400-1000 for 4-8 knobs so far); scale epochs with
   combinations, not with knobs directly.
5. **Non-linearity (hypothesis, untested).** A strongly saturating circuit (the 5150: worst-case onset 0.22 V) reached a
   capacity ceiling early at a high ESR; extra epochs do nothing and the levers are width (see below) and the excitation.
   A smoother circuit or one with more varied behaviour (the Dumble) kept improving for longer. A cheap proxy to test is the
   saturation-onset level from the excitation sizing; the DC-30's is 0.91 V.
6. **Check the curve, not the formula.** If validation ESR is still falling at the end, continue at a low rate; if it
   flattened at 40% of the run, shorten the next run's schedule.

## Open

- Whether the DC-30's batch-16, 7,600-crops-per-combination budget is enough (judge from its curve around epochs 200-300).
- Whether a wider model lowers the 5150's plateau (width 9 or 16; width 9 trains at the width-16 kernel cost).
- Whether resuming normal training after targeted fine-tunes helps (Dumble ft4, below once measured).

## Addendum 2027-01-01: 3x the standard length on current models

Same data and recipe, three times the epochs (the 2027-02 default).

| Model | Measure | Standard | 3x |
|---|---|---|---|
| Pedal A, width 4, 360 settings | median setting ESR | 0.026 | 0.012 |
| | validation ESR | 0.061 | 0.035 |
| | worst setting | 0.201 | 0.133 |
| Amp B, width 8 | validation ESR | 0.021 | 0.013 |
| Pedal C, width 8 | validation ESR | 0.032 | 0.023 |

### Longer than 3x: a continuation of pedal A

Each width was trained further from its 3x result, on the same data, with a new cosine schedule.

| Pedal A | Epochs before + added | Validation ESR | Median setting | Worst setting |
|---|---|---|---|---|
| width 4 | 1137 + 2180 | 0.035 to 0.015 | 0.012 to 0.0053 | 0.133 to 0.076 |
| width 6 | 379 + 1330 | 0.0066 to 0.0033 | 0.0024 to 0.0010 | 0.035 to 0.025 |

So 3x was not the limit for this model. Part of the gain may come from restarting the learning rate, which this does
not separate from the extra epochs, and it is one model. The longer width-4 model also failed the strict raw-output
check by a small margin (peak 1.05 in one window, limit 1.0), which the 3x model passed, so a longer run still needs
the post-training checks.

A curve flattening at the end of a cosine-to-zero schedule does not show a limit, since the rate is then near zero.
