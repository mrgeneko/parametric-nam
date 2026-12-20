# Remaining work: training stability, Dumble 124, Mark V, fleet

Status as of 2026-12-19. Each item has an owner-neutral status (`open`, `running`, `done`, `decided`) and the evidence it
rests on. Update the status column in place; add a dated line under "Log" when something changes.

Background: [known-issues.md](known-issues.md), section "validation is blind to the hot-chirp tail (Dumble 124)".

## 1. Dumble 124: stop the instability

| # | Item | Status | Notes |
|---|---|---|---|
| 1.1 | Read probe 6 (warm start from epoch 605, `--learn-failures 32`, no lr cut) | done 2026-12-19 | Validation 0.0322 (best 0.0320), but the exported best-epoch model still has 12 combinations above ESR 1 (9 above 10); 5/5 rollbacks used by about epoch 100; per-combination table in known-issues.md. |
| 1.2 | Rerun probe 6 with the event logging (`*_events.csv`, `*_learned.csv`) | open | Probe 6 started before the logs existed. Needed so the result can be verified from its own logs. |
| 1.3 | Decide the rollback policy (see 2.1) and rerun with it | open | The five rollbacks in nine epochs (62-70) restored the same epoch-38 weights three times. |
| 1.4 | Examine the remaining bad combinations of the best probe | partly answered 2026-12-19 | Probe 7's export (epoch 121, export gate) has three: combination 0 (all knobs 0.1, ESR 48), combination 1 (all 1.0, ESR 1.3e8) and 732 (ESR 998). Combinations 0 and 1 are the all-min and all-max anchors, so the anchor corners are the persistent offenders; fresh8 (below) is also stuck on combination 0. Still not checked against the 38.5 s transient or the 13.5-14 s second region. |
| 1.5 | Fresh run from epoch 1 with guard, stress windows, learned crops and `--trace-weights` | partly answered 2026-12-19 | The original gpu_run was already a fresh run and produced the runaway combinations (its epoch-605 best has them), so the defect is not a warm-start artifact. fresh8 re-runs that recipe with the best gate (item 2.12). **fresh8 result so far (epoch ~140 of 800):** the defect also appears in a fresh run. Combination 0 is beyond the gate at every check from epoch 26 (ESR 510 at 26, 67 at epoch 67, 118-163 at epochs 85-131) while the median is 0.04 and validation ESR is about 0.085; 103 refusals and no accepted best since epoch 25, so the saved best is the epoch-25 weights (ESR 0.1235). That is the best gate's failure mode: a persistent runaway stalls the run (2.12, 2.13). Zero rollbacks in 125 epochs with rollbacks nominally on. |
| 1.6 | Second failing region at about 13.5-14 s (start samples 649,784-672,000, FETTrim 0.14-0.36) | open | ESR 3.6-3.8; separate from the 38.5 s transient. |
| 1.7 | Full-grid 7.5 V runaway scan on the ThinkCentre | running | `~/work/tmp/dumble_scan/scan_full_7.5156.log`. |
| 1.8 | Excitation recipe: size the hot chirps per corner (a multiple of each corner's own onset) instead of one global scale from the lowest-gain corner | open | Dumble: worst-case onset 3.76 V gives a 7.5 V chirp, about 1,500x past the knee (0.005 V) of the highest-gain corners; that data produced the largest training-loss spikes (43,439 at epoch 605). See `onset-table-proposal.md`; re-read it against these findings first. Needs a re-render (another ~39 GB dataset). |
| 1.10 | Controlled excitation experiment: same amp, current chirps vs chirps capped per corner (for example 2-4x each corner's onset); compare training-loss spikes, rollbacks, per-combination ESR and the runaway scan | open | The only way to settle whether the hot chirps are needed or harmful; nothing in the findings so far is a with/without comparison. Keep the normal-level bright transients in both. |
| 1.11 | Validation holdout should include the chirp region (`Dataset::buildHoldout` covers only the source sweep) | open | Independent of 1.8/1.10: the guard and best-checkpoint selection never saw the chirps. Check what the change does to existing runs' comparability. |
| 1.9 | Decide whether to retrain Dumble, and from what | open | Depends on 1.1, 1.4, 1.5. |
| 1.12 | Targeted fine-tune of the probe-7 model (combinations 0, 1, 732) | open, trainer support built 2026-12-19 (`--focus-combos`, `--init-from`) | Earlier warm starts cut 412 bad combinations to 7-12 but never to zero, and blew up 50-100 epochs in whatever the learning rate. The bad set is now tiny and exactly known, and `--score-weights` ranks checkpoints per combination, so one low-rate, short run with a share of the crops drawn from the bad combinations is a cheap test: `--init-from` the probe-7 checkpoint, `--focus-combos 0,1,732 --focus-fraction 0.3`, lr well below 2e-4, rollbacks off, best gate watching 0,1,732 with the other combinations scored too. Accept only if the three are fixed and nothing else regresses. Not run yet (blackbox GPU busy with fresh8). Risk: width 8 may simply lack the capacity for those corners, in which case no fine-tune helps. |

Findings so far (details in known-issues.md): the runs are deterministic on blackbox (probes 3 and 4 identical;
replay reproduces epoch-62 validation ESR 2.9866); the failure is a cliff in weight space between epoch-51 and
epoch-62 weights (line scoring: ESR 0.09 at t=0.6, 0.63 at t=0.8, 2.99 at t=1.0), not one weight or one layer: layers 1, 4
and 18 together account for most of it (layer 1 FiLM, layer 4 conv, layer 18 conv are each sufficient to undo it when
restored); stress windows stay at 0.048 through the failure, so the stress set is blind to it.

## 2. Trainer

| # | Item | Status | Notes |
|---|---|---|---|
| 2.1 | Rollback policy: count consecutive rollbacks (within N epochs) instead of the total; make a retry differ (data order or a small lr cut for that retry only); on exhaustion either stop with the best weights or say loudly it continues unguarded | partly done 2026-12-19 | Probe 3 and probe 6 both spent the budget in under 50 epochs. Done in trainer 6a550ec: `--rollback-reset-epochs N` (budget = rollbacks since the last N healthy epochs; 0 = old total). Not done: a retry that differs from the last, and the stop-or-say-loudly choice on exhaustion; no run has used it yet. **More evidence, 2026-12-19, 5150III Lead (Studio, 2500 epochs, rollbacks on):** two rollbacks, epochs 199 and 202. Epochs 198-199 had loss spikes of 1e5-1e9 on almost every step (all skipped by the step guard); validation ESR rose from 0.075 to 0.104; the rollback to snapshot 193 (lr x0.5) gave 0.073 at epoch 200, then epoch 202 blew up again (123 skipped steps), the retry from 193 diverged again and the guard stepped back to snapshot 188. No spikes since (epoch 468: best 0.0635 at 289, stress 0.043). The learning rate stays about half the schedule (1.4e-4 against 2.7e-4 at epoch 467). Probably helped, not provable: the step guard was already blocking the updates and there is no control run; the end-of-run per-combination check (epoch 2500) will show whether bad combinations remain. |
| 2.2 | Pinned-crop baseline: re-baselining when crops are added can set it to a bad value | open | Re-evaluate the baseline on the restored snapshot rather than at the next epoch. |
| 2.3 | Persist the pinned crops in checkpoints so `--resume` keeps them | open | Currently lost on resume. |
| 2.4 | Multi-tier columns in the events file (only the first tier is logged) | open | |
| 2.5 | Tests: guard logic with scripted ESR sequences (ctest) | open | Fast, no model. |
| 2.6 | Tests: fault injection on the toy dataset (`--inject-fault`) with an expected event log | open | Seconds, runs anywhere. |
| 2.7 | Test: Dumble replay from the epoch-51 state to the epoch-62 failure; 30-second score check of the saved weight pair (0.078 and 2.987) | open | Blackbox only (needs the dataset). Keep the weight files (`blackbox:~/work/tmp/dumble124/probe5/ws/weights/epoch_51.bin`, `epoch_62.bin`). |
| 2.8 | Hard-example mining (`--hard-crop-*`): keep or remove | decided: keep, default off | Did not clearly help in probe 2; learned crops replaced it for this problem. |
| 2.9 | Document the new options (README / usage): stress windows, step guard, snapshots, learned crops, trace and probe tools | open | |
| 2.11 | Per-combination gate on the checkpoint chosen for export: score all combinations (or a stratified sample) when a new best is saved, and refuse a best that has combinations far above the median | done 2026-12-19, untested on Dumble | Probes 3, 4 and 6 all export a best-validation checkpoint with 9 combinations above ESR 10. Validation cannot see them. Done in trainer 6a550ec as `--export-gate-factor F --export-gate-keep K`: at the end the last K bests are scored per combination and the newest with none above F x the median is exported (else the fewest, with a warning); toy-dataset pass and fail paths checked. Needs a Dumble replay to see whether an earlier best passes (it keeps only recent bests, so a failure that began before them is not fixed). |
| 2.12 | Best gate: a new best must keep the watched runaway combinations in bounds | done 2026-12-19 (trainer 43d50b6), under test | `--best-gate-factor/--best-gate-scan-every/--best-gate-max-watch/--watch-combos`. Every N epochs all combinations are rendered over the whole signal and those beyond F x the median are watched; a candidate best is refused while any watched combination is beyond F x its validation ESR. Test: Dumble fresh8 (blackbox, `~/work/tmp/dumble124/fresh8`): the original gpu_run recipe (lr-gamma 0.99816, seed 65, guard 5/2) for 800 epochs with the gate on; the original run's epoch-605 best had the runaway combinations, so a clean best before or after it shows the gate works. **Result (fresh8, 2026-12-19):** the gate works as designed and exposes a flaw: when a watched combination never recovers, every new best is refused, so best.ckpt and the export gate's candidate list stay at the pre-scan weights (epoch 25). Fixed in trainer 728ff3a with three options, all off by default: `--best-gate-warmup E` (refuse nothing up to epoch E), `--best-gate-lr-relax K` (the factor becomes F x (1 + K x lr / initial lr): loose while the learning rate is high, tightening as it decays; a user suggestion), `--best-gate-give-up N` (after N refused epochs in a row accept bests again, with a warning and a `best_gate_lifted` event, until the watched combinations pass). lr-relax alone would not have unblocked fresh8 (the limit would be about 7 against ESR 124); give-up is the one that guarantees progress. Suggested values for the next test: lr-relax 4, give-up 50 (untested guesses). Pipeline keys in bc0c54d (`best_gate_warmup/give_up/lr_relax`). The give-up path has no test that forces a lift. Open question: whether the best gate earns its place over the export gate alone (the export gate is what cut 9-12 bad combinations to 3). |
| 2.13 | Export gate when every candidate fails | known behaviour, documented 2026-12-19 | The gate exports the newest candidate with none beyond the factor; with none passing it exports the one with the fewest bad combinations and prints a WARNING; it never refuses. With a persistent runaway all of the last K bests share the defect, so a clean checkpoint needs a training change (item 1.12, 1.8/1.10, oversampling), not another gate setting. Letting gate-refused bests into the export list was considered and dropped: they fail the export gate for the same reason. |
| 2.14 | `--focus-combos I,J,.. --focus-fraction F` | done 2026-12-19 (trainer 05ad386) | F of the training crops are drawn from the listed combinations (random start); off by default and the default random stream is unchanged. Covered only by a smoke run in the bestgate test (the run completes), not by a test of the draw itself. For item 1.12. |
| 2.10 | Push the trainer commits | open | `origin/profile-phase1..HEAD`: 427bd63, 4d7be3e, d8199af, 72396bf, 03c90fc (the mining commits 607f55e and 76f1932 are already pushed). Ask before pushing. |

## 3. Does it replicate? (platform matrix)

Purpose: if the cliff reproduces across stacks it belongs to the model and data; if it only shows on one, it is numerics
and the fix and the tests differ. Determinism has only been seen on one machine, GPU, driver and build.

Procedure per platform: (a) score the saved pair with `--probe-weights epoch_51.bin,epoch_62.bin`; expect 0.078 and 2.987.
(b) replay from the epoch-51 state and note whether and when the divergence occurs.

| # | Platform | Status | Notes |
|---|---|---|---|
| 3.1 | blackbox, RX 9070 XT, Vulkan fp32, RADV | done | Reference: 0.0781 / 2.9866. |
| 3.2 | blackbox, Vulkan fp16 mode | open | |
| 3.3 | CPU trainer, same weights (ThinkCentre or blackbox) | open | Slow (full validation is thousands of windows) but decisive: CPU vs GPU. |
| 3.4 | OptiPlex 7010, RX 6400, Vulkan (Intel i5-12400 host) | smoke-tested 2026-12-19 | Trainer 43d50b6 built on blackbox (`PNAM_GPU=ON PNAM_NATIVE=OFF`), installed at `~/work/pnam-trainer-vk/pnam-train` on the 7010. fp32, width 8, batch 16, crop 48000 runs and fits in 4 GB: 0.097 s/step including a tiny validation (4 epochs x 100 steps on a 6-combination toy dataset); validation ESR 0.152 -> 0.062 in two epochs. Not a replication of the Dumble weights yet. The shader folder is a compile-time absolute path (`.../cc_build8/src/gpu_shaders`), so it had to be copied to the same path on the 7010. |
| 3.5 | Mac, MoltenVK (Studio, MacBook Pro, Air, mini) | open | Different Vulkan implementation. |
| 3.6 | PyTorch reference trainer from the same weights | open | Is the cliff a property of the architecture and data? |
| 3.7 | Another Vulkan driver (AMDVLK or a different Mesa version) | open | |

Practical constraint: scoring needs the Dumble dataset (~39 GB) or a reduced bundle containing the validation windows and
the two weight files. Build the bundle first; otherwise only blackbox and the ThinkCentre can run this.

## 4. Mark V

| # | Item | Status | Notes |
|---|---|---|---|
| 4.1 | 1.5x scan result | open | `blackbox:~/work/tmp/markv_scan/scan_1.5x.log`. |
| 4.2 | Append the runaway-scan result to `TRAINING_RECORD.md` | open | 101 flagged windows, worst 12.4 M V at 0.5349 V; per-combination ESR clean. |
| 4.3 | Render the flagged corners through the circuit | open | Is the real amp also extreme there, or is it the model? |
| 4.4 | Coverage hypothesis: flagged corners are outside what training covered | open | Untested. |
| 4.5 | Decide: ship as is, retrain, or restrict the knob range | open | |

## 5. Fleet and other work

| # | Item | Status | Notes |
|---|---|---|---|
| 5.1 | OS-2 training on the OptiPlex 7000 (was epoch ~919/1000) | open | Check the final ESR; run the FiLM runaway scan on the result. |
| 5.2 | Knob lower bound 0.1 for master, volume and gain | decided | In use; Mark V checked. |
| 5.3 | Clean up worktree `~/work/pnam-mac-shaders` and Air leftovers | open | |
| 5.4 | Clean up blackbox scratch (`cc_build*`, `rx6400_build`, `dumble124/probe*`, weight dumps) once results are recorded | open | Keep the epoch-51/62 weights and `init_best605.ckpt`. |
| 5.5 | acm-only transition: after ACM is public, make it the default backend and possibly the only one, then deprecate the rest of the livespice support | open (sequenced after the ACM release) | Done so far: `stability_sweep.py` removed (`d2aeba9`). Still to do when the time comes: inventory the livespice-only tools and flags (`grid_adequacy.py`, `measure_ngspice_timestep.py`, `--backend` default, livespice branches in the pipeline and docs), decide what each becomes, and update the historical docs only with a marker, not a rewrite. |
| 5.6 | Matchless DC-30 Full, Channel 1 (width 8, fp32), 400 combinations over Volume 1, Treble, Bass, Cut (0.1-1.0), Input = Channel 1, Power = Full | prepared 2026-12-19, not started | Excitation built (worst onset 0.91 V over 65 corners, peak 1.82 V); transient gate passed 65/65; stability sweep running on the MacBook Pro (`~/work/tmp/dc30`). Dataset generation held until you say go; config for the RX 6400 at `~/work/tmp/dc30/config.toml` on the 7010 (batch 16, 1000 epochs of 200 steps, lr-gamma 0.993, rollbacks off, export gate 20/8, best gate 20/25/64). Measured, 1 kHz sine, Volume 1 = Volume 2: both channels reach 5-15 percent THD by 10-30 mV and saturate near 28 V peak; Channel 2 is 2 dB hotter at 3 mV at Volume 0.5, equal at Volume 1.0. The measured 0.097 s/step makes 1000 x 200 steps about 5.4 h (the earlier 9 h estimate used the 0.158 s/step upper bound). |
| 5.7 | OptiPlex 7000 and 7010 as full-pipeline machines | in progress 2026-12-19 | Both have a working venv (numpy, scipy, soundfile), `acm_run`, the pipeline at `~/work/pnam-dc30` (f9d539f) and a trainer: the 7010 the Vulkan binary above, the 7000 a native CPU build of 43d50b6 with Vulkan headers (`~/work/pnam-trainer-43d50b6`). Vulkan headers without sudo: `apt download libvulkan-dev`, `dpkg -x` into `~/work/tmp/vk-root`, pass `-DVulkan_INCLUDE_DIR`. A 4-combination, 3-epoch end-to-end smoke test (generate, train, export) is running on both. The 7010 had 7 GB free; 97 GB were freed (`scoring3/ref_common`, `jcm900_data/dataset`, `tmp/jcm900_7k`, `tmp/dumble124`). `~/.local/share` is 70 GB and unexamined. |
| 5.8 | cpugrad (Mike Oliphant) review, commits to 2026-12-20 | done 2026-12-19, nothing adopted | Only `ba8f95e` (overlap CPU validation with GPU training) might help us; measure our validation share on a real dataset first. `3ae6c43` (weight-gradient kernel spills at 16x16 channels) does not affect width 8; `7354322` (fewer GPU barriers) is unknown; the rest is CPU-only or new features. |

## Log

- 2026-12-19: fresh8 (Dumble, blackbox, best gate) stalled on combination 0 (ESR 66-510 from epoch 26): the best gate refuses every new best, saved best is epoch 25. Added warm-up, lr-relax and give-up to the best gate (728ff3a) and `--focus-combos` (05ad386); pipeline keys bc0c54d. 5150 Lead: two rollbacks (epochs 199, 202), recovered (2.1). Probe 7's three bad combinations are the all-min and all-max anchors and 732 (1.4). Added 1.12, 2.13, 2.14, 5.6-5.8; 3.4 smoke-tested.
- 2026-12-19: probe 7: export gate chose the epoch-121 best, 3 combinations above 10 (was 9-12); every rollback retry (80-100%) failed again within 2 epochs, so rollbacks restore the same defect. Weight scoring: epoch 1 of probe 5 already has 18 combinations above 1, epoch 5 has 8. Decision: keep the rollback code (off by default; tied to the Python reference tests), stop spending on its policy; added the best gate (2.12) and started fresh8.

- 2026-12-19: probe 6 finished: learned crops detected the failures but did not remove them (12 combinations above 1 in the exported model; probes 3/4: 10). Added 2.11. Twin Reverb run started on the Studio (gen_dataset_from_schx fixes for --random and the transient gate ceiling; second blind audit of the Twin circuit found no errors).

- 2026-12-19: added 1.10 and 1.11 (excitation sizing experiment, holdout covering the chirps); evidence: Dumble failures at 38.5 s are ordinary transients as well as chirp tails, so capping chirps alone will not fix this model.
- 2026-12-19: plan created. Probes 1-5 recorded in known-issues.md; probe 6 running.
