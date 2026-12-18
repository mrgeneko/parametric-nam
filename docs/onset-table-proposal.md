# Proposal: record saturation onsets while tuning a circuit, and let the gate use them

> **STATUS (2026-12-18): proposal only, nothing implemented.** Written from the parametric-nam side. I read the gate
> code (`gate_config.py`, `check_transient_coverage.py`, `prepare_excitation.py`, `find_saturation_point.py`) and
> `acm-backend.md`, but **not** the audio-circuit-modeler tuner or the `acm_quality` knob plan. Everything said here
> about what tuning renders or records is therefore an assumption to confirm with whoever owns that code (see
> "Open questions").

## What prompted it

The pre-generation gate (`gate_config.py`) spends nearly all its time measuring **saturation onsets**: for each probed
knob corner, `find_saturation_point.py` sweeps a clean tone through the circuit at up to 20 log-spaced amplitudes
(0.005-40 V) and reports where output RMS stops rising. `prepare_excitation.py` sizes the excitation from the highest
onset over all corners, and `check_transient_coverage.py` compares each corner's onset with the excitation's transient
peak. The comparison is trivial; the renders are the cost.

Measured or documented costs (livespice; the ACM renderer's probes are cheaper, but still renders):

* about 50 s per corner onset (a code comment in `check_transient_coverage.py`);
* up to 512 hypercube corners plus the solo-extreme and interior-sample corners, per circuit and grid;
* a cold coverage gate re-run per chunk cost about 100 minutes before that bug was fixed
  (`config-gate-proposal.md`).

An onset is a property of the **circuit**, its knob/switch state, the solver and the renderer settings. It does not
depend on the excitation, which is what the gate is deciding. The audio-circuit-modeler tune process already renders
the same circuit at many knob and switch combinations. If it also kept the onset (or the RMS-versus-level curve) at
each, the gate could start from those numbers.

## What exists today that this builds on

* An onset cache keyed on circuit bytes, sweep parameters and solver identity
  (`findpeak_cache_key`, `acm_onset_cache_parts`), under `~/.cache/parametric-nam/findpeak`. The key includes
  oversample, iterations, `maxv`, `minv`, `startv`, steps, speaker and the solver identity, so a tune-time run would
  have to reproduce all of them exactly to hit it. That is brittle; see "Why a separate table".
* Onset pruning (`plan_onset_refinement`): after a cheap pass-1 sweep, it skips the expensive downward extension for
  floor-limited corners that cannot be the maximum. The same idea (cheap prior, then verify what could matter)
  carries over.
* `.acmod` quality tables: 121 of the circuit files carry `quality.measured.cells`, worst case over `acm_quality`'s
  knob plan and stress signal. The tune process is therefore already a systematic, per-circuit measurement; this
  proposal asks it to keep one more number per cell. Circuits without a quality table have had no tuning; see
  "Fallback".

## Proposal

### 1. What tuning records

For each knob/switch setting that tuning renders at (or an extra, cheap sweep at those settings), store:

| field | meaning |
|---|---|
| `knobs` | the full knob and switch assignment (named, all of them) |
| `onset_v` | the 99% onset, by the same method as `find_saturation_point` (`ONSET_METHOD` recorded) |
| `ceiling_rms` | the output RMS ceiling |
| `curve` | optional: the (input V, output RMS) points, so the gate can classify floor-limited corners |
| `lead_in_s`, `v0dbfs`, `source` | settings the number depends on |

Plus table-level metadata: renderer and solver identity (the same `solver_identity('acm')` the gate uses), the
`.schx`/`.acmod` content hashes, `ONSET_METHOD`, sweep limits (`start`, `max`, number of points) and the date.

**Cheaper capture (optional, needs a check).** One slow log-amplitude ramp in a single render gives the curve for a
corner in one render instead of up to 20. The two methods must be compared on a few circuits before trusting it: a
ramp is dynamic and the steady tones are not, and slow DC-blocking networks can disagree (see the "leading silence"
note in `find_saturation_point.py`).

### 2. Where it lives

A new section of the circuit's tune data, next to `quality`, for example `saturation.measured.cells`, written by the
tuner. Also acceptable: a sidecar `<stem>.onsets.json` beside the `.acmod`. Either way it is keyed by the fingerprint
above, and the gate must treat a fingerprint mismatch as "no table" (never as a pass).

### 3. How the gate uses it: candidates, then verification

The table is a **prior, never a verdict.** Onset is not monotonic in the knobs, and a mixed corner (some knobs low,
others high) has caused real misses (`_corners` docstring: the tweed blowup, Duke of Tone). Interpolating between table
cells to declare a corner safe would reintroduce that blind spot. So:

1. Build the gate's corner list as today (`_corners`, `_sample_interior`).
2. For each corner, take the table's prediction: the exact cell if a switch/knob setting matches, otherwise a bound
   from the nearest cells (for example the max onset among surrounding cells).
3. **Render the real onset** for: the top-N predicted corners, every corner whose predicted onset is within
   `1/margin` of the predicted maximum, every corner with no usable prediction, and a random audit sample (default
   10%).
4. Size the excitation and run the transient comparison from the measured values for those corners, and the
   predicted values (with a safety factor) for the rest.
5. **Audit rule:** if any audited corner's measured onset exceeds its prediction by more than a tolerance (say 10%),
   discard the table for this run and render everything. The audit result is logged and recorded in the gate
   sidecar so an untrustworthy table is noticed.

Expected effect: the gate renders tens of corners instead of hundreds, on circuits that have a table. I do not have
a measured number; the acceptance test below produces one.

### 4. Fallback: not every `.acmod` has been tuned

A circuit with no table, a stale fingerprint, or too few cells simply takes today's path: full corner sweep with the
existing cache and pruning. The gate prints which path it took and why. Nothing becomes mandatory, and a missing
table never fails or skips a check.

## Why a separate table instead of pre-filling the cache

The cache key bakes in sweep parameters (`startv`, `maxv`, iterations, oversample), so matching it from the tuner is
fragile: any difference silently means a miss, and a key that matches by accident with different sweep settings would
be worse. A table that records its own method and parameters lets the gate decide whether it is comparable, and
can serve circuits whose gate settings differ from the tuner's. The gate may still *write* its fresh measurements
into the existing cache as it does now.

## Staleness and trust

* The table is valid only for the same circuit bytes, solver/renderer identity, onset method and sweep limits. A
  mismatch is reported by name, as the gate sidecar already does.
* A knob range narrower than the tuner's (tweed's tone stack is 0.2-0.8) is fine: use only cells inside it, or
  bound by cells that bracket it.
* Fixed parameters in the config (`[fixed]`) must be matched to the table's assignments, or the cell is not used.
* The gate fingerprint (sizing and transient checks) is unchanged, so a gate run with a table has the same standing
  as one without it. The sidecar additionally records `onset_source: table+verified` or `measured`, with the
  count of rendered corners and the audit result.

## Acceptance test (before anything depends on it)

On a handful of circuits that already have full gate results in the cache (ones with a quality table and some
without):

1. Generate a table with the tuner's plan.
2. Run the gate with the table and without it. The excitation sizing (worst-case onset) and every pass/fail verdict
   must match, and the table-assisted run must render materially fewer corners.
3. Deliberately corrupt a few table cells upward and downward: the audit must catch the downward ones (table
   underestimates onset).
4. Include the known hard cases from the code comments (tweed amp mixed corner, Duke of Tone Gain=lo/Volume=lo, a
   floor-limited circuit like the Powerball E645). A case where the table's prediction misses the true maximum is a
   blocker, not an accuracy statistic.

## Rollout

1. Agree the table schema and fingerprint with the audio-circuit-modeler side. Confirm what tuning already renders.
2. Tuner writes the table; the gate only reads it and logs what it would have skipped ("dry run": it still renders
   everything). Compare predictions with measurements across circuits.
3. Enable candidate-plus-verify selection behind a flag (`--use-onset-table`), default off.
4. Default on once step 2 shows no under-predicted maximum across the circuit library. The default stays off for any
   circuit whose audit fails.

## Open questions

* What does tuning render now (knob plan, switches, stress signal), and does it already compute or could it cheaply
  compute a per-render onset? The `acm_quality` plan is by "typical knobs", which may not cover extreme or mixed
  corners; if so the table is a weak prior for exactly the corners the gate cares about, and the verification set
  has to be larger.
* Are switch states part of the plan, and are they enumerated exactly?
* The ramp-versus-steady-tone onset agreement (above).
* Does the tuner's renderer setting (oversample, lead-in, prepared state) match the gate's probes
  (`--prepared off`, 2 s lead-in, 2x probes)? The docs say onsets do not move between 2x and other oversample, but
  that should be rechecked per circuit before a table is shared.
* Should the post-training stability and strict gates (`release_run.sh`), which render the trained *model*, use the
  table's most extreme corners as their first-checked set? Not part of this proposal, but the data would be the same.

## Non-goals

* Replacing the gate or the transient comparison.
* Declaring corners safe by interpolation.
* Skipping the post-training stability and strict gates, which test the trained model, not the circuit.
