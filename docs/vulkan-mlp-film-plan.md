# Plan: GPU (Vulkan) training for the parametric MLP+FiLM model

Status: phase 1 done (controller profile; Mac confirmation pending). Owner: Gene. Written 2026-12-18.

## Goal

Cut the time per training step of the parametric WaveNet with FiLM knob conditioning and
the optional knob MLP (`--cond-hidden`), so that a long run such as the Mark V continuation
(1,125 epochs, about 14 hours at 48 s per epoch on the Mac Studio's CPU) finishes in a
fraction of the time, with the same results.

## Why now

ParaNAM Trainer's author (DLC86) moved their A2 forward and backward passes to Vulkan and
reported real gains. Their engine targets its own A2 variants and does not implement FiLM,
so this is a port of ideas, not of code. The notes that matter are in
`~/work/tmp/ParaNAM-Trainer/docs/vulkan-speedups.md`:

- Profile per kernel and per layer before changing anything (their point 0).
- Split the weight-gradient kernel per convolution tap: about 4% per step (kept).
- Halve the MRSTFT FFT work: about 4% per step (kept). Not bit-identical, so tests need tolerances.
- Keep the small losses and the optimizer on the CPU: the waveform loss cost 1% (kept).
- Rejected on their hardware, do not repeat: a shared-memory cache for the dPre
  term, and fusing the dPre pass into the backward convolution.

Their own numbers (HyperA2, RX 7600, batch 16) were about 14.5 ms per step on the GPU.
Ours is not the same model, so their numbers are not a forecast for us.

## Where our time goes today (to be measured)

Per training step, the CPU trainer's work is, per layer I of NL = 23:

- forward: dilated causal convolution, FiLM activation (`filmAct`), 1x1 mixin (`conv<1>`)
- backward: `reAct` and `filmBack`, the mixin backward, and the convolution and weight-gradient
  (`corr`) kernels

plus the output head, the loss (MRSTFT and ESR), and the Adam step.

The code is in `parametric-nam-cpu-trainer`: `src/tier_interleaved.inc` (the channel-interleaved
path, used on NEON and Zen 5 AVX2) and `src/tier_planar.inc` (the planar path, used on x86).

## Phases

### Phase 1: profile (go/no-go)

Add an opt-in profiler (`PNAM_PROFILE=1`) to the CPU trainer. It times each layer's
forward and backward, split into convolution, FiLM and mixin, plus the engine step and the
Adam step, and prints a table at exit. Run it on the Mark V configuration (width 8, batch
16, crop 44100) and report each part's share of the step.

- Gate: if convolutions plus FiLM are under about 60% of the step, stop. A GPU port cannot
  pay back the effort, and the work goes into the CPU path instead (fewer barriers, Adam
  fusion, loss work).
- Gate: if they are above that, continue to phase 2.

Measurement notes: the layer timers sum time across threads, so compare shares, not absolute
times, with the wall-clock step. The Mac Studio is busy with the Mark V continuation, so
profile it on an idle machine first, then confirm the split on the Mac once it is free.

#### Phase 1 result (2026-12-18)

Profiler: `PNAM_PROFILE=1` on the CPU trainer's interleaved path (branch `profile-phase1` in
`parametric-nam-cpu-trainer`, not committed). Run on the controller, x86, interleaved path forced
with `-DPNAM_PLANAR=0`: width 8, batch 16, crop 44100, 20 steps per epoch, 2 epochs, a 120 s toy
dataset with 6 combinations. The network is the Mark V shape; the data is not.

Share of all layer time, summed over threads (129.1 s):

| part | share |
|---|---|
| forward convolution | 39.5% |
| backward convolution | 26.0% |
| forward mixin (1x1) | 16.2% |
| forward FiLM | 7.5% |
| backward mixin | 4.9% |
| backward FiLM | 5.8% |

Convolutions plus FiLM are 79% of layer time, and the mixins add 21%. Layers 14 and 15 cost
about twice as much as the rest, matching ParaNAM's note on their K=15 layers. Adam is
negligible (3 ms). Wall-clock engine step: 15.4 s for 40 steps.

Gate: above 60%, so continue to phase 2. Open: confirm the split on the Mac Studio, which runs
the interleaved path in production; the controller only runs it because it is forced on.

### Phase 2: Vulkan kernels for the hot path

Write the dilated causal convolution and the FiLM activation, forward and backward, as Vulkan
compute shaders in a standalone harness. Use the per-tap weight-gradient split from their
point 2. Test against the CPU kernels with tolerances, on lavapipe in CI, as they do.

- Gate: outputs and gradients within tolerance of the CPU kernels on random and real
  inputs; per-step GPU time at or below a target set from the phase 1 numbers.

#### Phase 2 progress (2026-12-18)

Work lives in `parametric-nam-cpu-trainer/gpu/` (untracked, not committed).

- Toolchain: no root on the controller, so `glslc`, `libshaderc` and the Vulkan headers were
  unpacked from the Ubuntu archive into `~/work/tmp/vk-root` (no system changes).
- Done: dilated causal convolution forward (`conv_fwd.comp`) with a standalone host test
  (`conv_fwd_test.cpp`). It matches the CPU reference exactly (max error 0) on six cases: C=8,
  kernels 6 and 15, dilations 1 to 239, lengths 1 to 4096. Run on lavapipe (`VK_ICD_FILENAMES`
  pointing to the lvp manifest). The test fails if the reference is near zero.
- Done: backward convolution, both parts: input gradient (`conv_bwd_dx.comp`, the transposed
  weights built as in `tier_interleaved.inc`) and weight gradient (`conv_bwd_wgrad.comp`, one
  invocation per weight, accumulating onto the existing gradient). `bwd_conv_test.cpp` checks both
  against the trainer's own `src/kern.h` kernels, the same calls `bwdLayer` makes. Six cases, all
  within float rounding (worst relative difference about 3e-7). Shared Vulkan helpers are in `gpu/vk_util.h`.
- Done: FiLM forward (`film_fwd.comp`: mixin term, bound, leaky activation, skip accumulate),
  activation recompute (`film_react.comp`), and FiLM backward (`film_bwd.comp`: one workgroup per
  channel with a shared-memory reduction for the gain, bias, mixin and bias-gradient sums).
  `film_test.cpp` checks all three against a transcription of the CPU scalar path (the path that
  runs whenever the bound is set). Cases: n = 1, 100, 4096, bound 0 and 3. All pass; worst
  difference is 9e-5 on sums of 4096 terms (float rounding from reduction order).
- Caveat: the reference is a transcription of the scalar code, not a call into the trainer,
  because the FiLM functions are private to the tier class. The vector path (bound 0 on the
  CPU) computes the same formulas; a call-level check would need the tier code exposed.
- Done: the 1x1 mixin, forward (conv with bias, then residual add into the next layer), backward
  input gradient, weight gradient and bias gradient. The mixin reuses the convolution shaders with
  K=1 and no dilation; new shaders are `mixin_residual.comp` and `mixin_bias_grad.comp`.
  `mixin_test.cpp` checks against the CPU kernels in `src/kern.h` directly (no transcription). Passes.
- Done: the skip head, forward (`head_fwd.comp`), gradient into the skip accumulator
  (`head_bwd_dskip.comp`, written as a gather), and the head's weight, bias and scale gradients
  (`head_bwd_reduce.comp`, one workgroup per output scalar). `head_test.cpp` checks against a
  transcription of the CPU code in `tier_interleaved.inc` (the head is private to the tier class).
  Passes at T = 1, 100 and 4096.
- Done: the knob encoder MLP, forward (`enc_fwd.comp`: hidden layer, SiLU, tanh output) and
  backward (`enc_bwd.comp`: gradients for both linear layers, through the tanh and the SiLU). Each
  runs as one workgroup, since P and H are small. `enc_test.cpp` checks (P, H) = (8, 8) and (5, 16)
  against a transcription of `encode` and `encoderGrad`. Passes.
- Done: the default loss, ESR with pre-emphasis (`esr.comp`), and MRSTFT at three resolutions
  (`mrstft.comp`: reflect pad, periodic Hann, radix-2 complex FFT in shared memory, magnitudes,
  L1 gradient and inverse; `mrstft_fold.comp`: overlap-add and reflect-fold back to the signal).
  `loss_test.cpp` calls the trainer's own `LossWork` (PFFFT, built with -ffast-math), so it checks
  against the real CPU code. At T = 4410 and 9000: loss relative error 3e-8, gradient error 1e-10
  against a gradient of 1e-3 scale; target magnitudes match to 4e-6.
- Done: AdamW (`adam.comp`; learning-rate groups and masks as in the trainer). `adam_test.cpp` calls
  the trainer's own `AdamW::step` on a real layout (8 channels, 8 knobs, 8 hidden) over three steps:
  weights, first and second moments match exactly.
- Every part of the training step now has a GPU version checked against the CPU, except the MSE loss
  (an option, not the default). Nothing is wired into `pnam-train` yet, and nothing has run on a real
  GPU: all tests ran on lavapipe.
- Not yet: timing on real hardware (lavapipe is a CPU emulator, so its wall times say nothing
  about GPU speed), and wiring the kernels into the trainer. The weight-gradient
  shader runs a serial loop over samples per weight, which will be slow on a GPU; it needs a
  reduction before any timing is meaningful.
- The shader is a naive one-thread-per-output version. Optimise only after the phase 1 hot
  parts are all ported, and measure each change.

### Phase 3: full forward and backward on the GPU

Add the skip head, the mixin, and the batched weight gradients. Keep Adam, the knob MLP and
the checkpoint code on the CPU. Add the MRSTFT loss on the GPU only if phase 1 shows it on
the critical path (it was 14% of their step on the GPU).

- Gate: a short training run's validation ESR matches the CPU trainer within the run-to-run
  noise, measured on the same seed.

#### Phase 3-4 progress (2026-12-18): integration and first run on blackbox

- `src/gpu_tier.{h,cpp}` implements `pnam::Tier` on the GPU: the whole forward and backward pass
  for one example. Control path, encoder, loss and gradient mapping stay on the host (they are tiny,
  and the CPU loss is reused unchanged). Shaders are in `src/gpu_shaders/` (SPIR-V, checked in).
- Parity against the CPU tier (`makeTier`) on the same weights, audio, knobs and loss: forward output
  about 1e-6, loss relative 1e-7 or better, gradient about 1e-6 on values of order 1. Three layouts:
  with encoder, without, and with FiLM and activation bounds. Passes on lavapipe and on blackbox's
  RX 9070 XT (RADV).
- The trainer builds with `-DPNAM_GPU=ON` (off by default, so the CPU build is unchanged) and runs
  with `--device vulkan`. Device choice prefers a discrete GPU.
- End to end on blackbox, toy set, 2 epochs x 20 steps, same seed: losses agree to about six
  significant figures (for example step 20 of epoch 2: CPU 2.374895, Vulkan 2.374870).
- Speed, first measurement (T = 44100, width 8): one example, CPU 114 ms, GPU 52 ms (after
  parallelising the weight-gradient reduction; it was 516 ms before). In the trainer the GPU path is
  slower overall (0.84 s/step against 0.12 s/step on the CPU with 12 threads), because the engine runs
  examples in parallel on the CPU but the GPU path serialises them behind one lock.
- Device-local arenas (done): parameters and activations now live in device-local memory, with
  host-visible staging and I/O buffers copied inside the command buffer. On the RX 9070 XT, one example
  at T = 44100 takes 15.7 ms (was 52 ms), against 114 ms on the CPU. Parity unchanged (lavapipe and RX 9070 XT).
- Trainer, same toy run (2 epochs x 20 steps, same seed): CPU 2.6 s/epoch, Vulkan 5.1 s/epoch. The GPU
  path is still slower overall. Losses still match (step 20 of epoch 2: CPU 2.374895, Vulkan 2.374870).
- Correction to the numbers above: 114 ms is one example on one thread (bench.cpp), not a 12-thread step.
  The trainer log gives the 12-thread CPU figure: 2.6 s/epoch = 130 ms per 16-example step, about 8 ms
  per example in aggregate. The GPU runs one example at a time at about 16 ms, so the GPU is about 2x
  slower in the trainer.
- Convolution tiling (tried, reverted): one workgroup per 32 samples, taps staged in shared memory, with
  one barrier (C <= 16) or one barrier per tap (C <= 32). Parity held, but the step time did not improve
  (16.0 ms per tap-staged version, 22.0 ms with 45 KB of shared memory per workgroup, 15.3 ms after reverting).
  Shrinking the shared tiles to 8 channels still gave no gain.
- Where the time goes (scratch microbenchmark, RX 9070 XT): 280 dispatches with barriers cost about 11 us
  each even with almost no arithmetic (about 3 ms per step). A real layer-shaped dispatch (K = 6) costs about
  40 us. Each kernel launches about 1,400 workgroups for one example, which run in waves, so each kernel
  is bounded by wave latency and dispatch overhead rather than arithmetic (about 1 GFLOP per example).
- Batching measured before the refactor (scratch microbenchmark, naive forward kernel, K = 6, T = 44100,
  C = 8, 280 dispatches): one example per dispatch costs 24 us each; four examples 71 us (about 18 us per
  example); sixteen examples 204 us (about 13 us per example). So batching by 16 gives about 1.9x on the
  convolution. Scaled to the whole step, that suggests roughly 7-8 ms per example, about the CPU's
  aggregate 8 ms. Batching alone is unlikely to make the GPU clearly faster than the CPU here.
- Batched GPU tier (done, 2026-12-18): one call processes a minibatch. Activations are replicated per example
  at a fixed stride; every kernel takes the example from group y. FiLM gain and bias are per example (they depend
  on the knobs), and FiLM partial gradients are per example (summed on the host). Parity holds for 4 layouts and
  batch sizes 2 and 3 (tests/batch_test on lavapipe and RX 9070 XT, loss rel <= 1e-6, gradient error <= 1e-5 relative).
  Trainer: `Engine::step` calls `stepBatch` once per tier when `--device vulkan`; the CPU path is unchanged.
- Two bugs found on the way: reading the gradient readback through host-visible write-combined memory cost
  about 35 ms per example (fixed: copy once; the readback buffer is now cached host memory). Single-example
  step went 48 -> 12 ms after this.
- Measured, RX 9070 XT, T = 44100, C = 8: single example 12.3 ms; batch of 16: 7.3 ms per example.
  Toy trainer (2 epochs x 20 steps, batch 16): CPU 2.6 s/epoch, Vulkan 2.8 s/epoch; losses agree to ~1e-5.
- Where the batched time goes (kernel families removed one at a time, per example): weight gradient
  (`conv_bwd_wgrad`, one workgroup per weight looping over all samples) 7.3 -> 3.4 ms; mixin bias gradient
  -1.3 ms; all forward kernels together -1.5 ms; FiLM backward -0.5 ms.
- Tiled weight gradient (done): `conv_bwd_wgrad_part` takes 128 samples of one example per workgroup and computes
  the partial sums for all weights; `conv_bwd_wgrad_reduce` adds the chunks. Tile size follows the layout (8, 16 or 32
  channels); the 32-channel tiles alone gave no gain, because the shared memory per workgroup limited occupancy.
  Parity unchanged (lavapipe; not yet re-run on RX for the 8/16 variants except the benchmark and toy run).
- Measured after tiling, RX 9070 XT, T = 44100, C = 8: single example 8.8 ms; batch of 16 4.8 ms per example
  (was 7.3). Toy trainer (2 epochs x 20 steps, batch 16): CPU 2.6 s/epoch, Vulkan 2.5 s/epoch; losses agree to ~1e-5.
  The Vulkan path is now slightly faster than the CPU on this toy run; it is not yet tested on a real training run.
- Mixin bias gradient tiled the same way (chunk partial sums, then the shared reduce): batch per example 4.8 -> 3.8 ms.
  The partial-sum kernel now shares each (j,i) pair among 256/(C*C) threads when C <= 16 (was: 64 of 256 threads at C = 8).
  Parity re-run: lavapipe and RX 9070 XT, for 4 layouts including C = 32 (added to batch_test).
- Fusion (done, small): the layer's convolution and FiLM run in one kernel (`conv_film_fwd`), and the mixin's 1x1
  convolution and residual add run in one (`conv_res_fwd`). Forward dispatches 4 -> 2 per layer; the intermediate
  `tmp` buffer is gone. Parity unchanged. Gain: 3.8 -> about 3.65 ms per example (~4%), as the ceiling predicted.
- Current numbers, RX 9070 XT, T = 44100, C = 8: single example 7.2 ms; batch of 16 3.65 ms per example.
  Toy trainer (2 epochs x 20 steps, batch 16): CPU 2.6 s/epoch, Vulkan 1.8 s/epoch; losses agree to ~3e-5.
- Lesson from this round: the largest wins came from removing work that scaled with the whole batch in one workgroup
  (the weight and mixin bias gradients), not from fusion. Remaining cost by family (per example, before fusion):
  weight gradient ~0.8 ms, backward convolution and FiLM ~0.6 ms, forward ~0.7 ms (now lower).
- Option 3 (kernel fusion), tested as a ceiling: fusing the forward FiLM and mixin residual into the convolutions
  can remove at most the forward kernels' share (about 1.5 ms per example), and only part of that is dispatch
  overhead. Batching already amortises dispatch overhead, so fusion is a small win. Not implemented.
- Next: the remaining items are small (each under 15%). The gradient readback and the host mapping are now cheap.
  Open: the old standalone tests (gpu/bwd_conv_test, gpu/mixin_test, conv_fwd_test, film_test) still load the removed
  shader layouts; update or remove them.
- Implication: one example per dispatch is too little work for the GPU. Fixed costs repeat for every
  layer and every example.
- (Superseded by the batched results below.)

#### Review round 1 (2026-12-17): where a real training step goes, and the first fixes

- Timed inside real Vulkan training steps (toy set, batch 16, T = 44100, C = 8), steady state about 75 ms per step:
  target preparation 1.3 ms; GPU forward 18.0 ms (including uploads and the output readback); loss on the CPU
  9.9 ms (one thread, 16 examples in turn); GPU backward 42.5 ms (including the gradient readback); host gradient
  mapping 3.5 ms. The trainer's reported average (about 98 ms) includes the first step's tier and pipeline setup.
- Fixes (done):
  1. Loss on the worker threads: `Tier::stepBatch` now calls the loss once with all examples (`BatchLossFn` takes
     `y` and `dy` for the whole batch), and the engine runs the examples over its workers, each with its own loss state.
  2. Input-gain gradient on the GPU (`input_gain_grad_part` plus the shared reduce). The backward pass no longer
     reads back every example's input gradient (22.6 MB per step) and the host loop over it is gone.
  3. Fewer copies and fills: `conv_bwd_dx` reads its starting values from a separate binding, so the per-layer copy
     of the skip gradient (about 520 MB of copies per step) is gone; forward zeroes only each layer's front pad and the
     skip accumulator, not the whole activation arena (about 600 MB per step); backward zeroes only the tail of `dh`.
- Parity: both tests pass on lavapipe and the RX 9070 XT. `batch_test` now runs a warm-up batch with other data on
  the same tier first, so values left in a buffer by an earlier step would be caught.
- Measured, RX 9070 XT, T = 44100, C = 8: single example 6.4-6.6 ms (was 7.2); batch of 16 2.7-2.9 ms per example
  (was 3.65). Toy trainer (2 epochs x 20 steps, batch 16): Vulkan 0.042 s/step and 1.2 s/epoch (was about 0.075 s
  and 1.8 s); CPU 0.124 s/step and 2.6 s/epoch. Losses at epoch 2, step 20: CPU 2.374895, Vulkan 2.374861 (unchanged).
- Next: remove the barriers that are not needed (each dispatch now ends with a full barrier, so nothing overlaps),
  and batch the validation and render path (it still runs one example at a time on per-worker GPU tiers).

#### Review round 2 (2026-12-17): barriers and batched forward

- Barriers (done): the backward pass runs each layer as three groups of independent dispatches with one barrier
  after each (was one barrier per dispatch, about 9 per layer). The mixin weight and bias partials and the input
  gain get their own scratch buffers (`wsM_`, `wsB_`), so they can be in flight with the convolution weight partials
  (`wsA_`); each layer's convolution weight reduce runs in the next layer's first group. The two head kernels run
  together. Parity: both tests pass five times in a row on the RX 9070 XT, and on lavapipe.
- Measured, interleaved runs after warm-up (the GPU's clock state moves single runs by up to 30%): single example
  4.8-4.9 -> 4.2 ms (about 13%); batch of 16 2.3 -> 2.2-2.3 ms per example (within noise). A batch of 16 already fills
  the GPU, so there is little idle time for overlap to recover. Putting any one of the five barriers back costs
  nothing measurable; none of the groups hurts.
- Batched forward (done): `Tier::forwardBatch` (one-at-a-time default; the GPU tier runs the batch). In GPU mode the
  engine's `evaluate`, `forward` and `render` use the engine's batch tier for that length, in chunks of its capacity
  (16 if there is none yet), instead of one capacity-1 GPU tier per worker thread behind the GPU lock. The CPU path is
  unchanged. New test `gpu/engine_test.cpp`: CPU and Vulkan engines agree on step, chunked evaluate, forward and
  render (including a block that starts before the signal) for widths 8 and 16.
- Measured, width 8, best of 4: evaluate 64 windows of 44100: CPU (12 threads) 242 ms, Vulkan 71 -> 58 ms; render 60 s:
  CPU 229 ms, Vulkan 66 -> 47 ms. GPU memory is not measured; one shared tier replaces up to 12 per-worker tiers.
- Toy trainer: Vulkan 0.044 s/step, 1.2 s/epoch; validation results unchanged (val_loss 1.881503).

#### Review round 3 (2026-12-17): the remaining items, measured first

- Threads (CPU path, Ryzen 5 9600X: 6 cores, 12 hardware threads): toy step 0.121 s at 12 threads, 0.119 s at 6,
  0.188 s at 3. The second hardware thread per core adds nothing to this AVX-bound work. Vulkan: 0.043 / 0.042 /
  0.053 s.
- Where a Vulkan training step goes now (batch 16, C = 8, 6 or 12 threads): forward 11.5 ms, loss 2.3 ms (on the
  workers), backward 27 ms, gradient mapping 0.2 ms; total 41 ms.
- Loss on the GPU: not done. At most the 2.3 ms loss and a few small transfers (under 6% of the step), for porting
  the multi-resolution STFT loss and its FFTs.
- Per-kernel GPU timestamps (remote-only profiling patch; every dispatch serialised), batch 16, T = 44100:
  C = 8: convolution weight gradient 8.8 ms, forward convolution + FiLM 6.8, convolution input gradient 5.5, FiLM
  backward 3.5, all others 12.3; total 36.9 ms. At C = 16 and 32 the forward convolution and input gradient
  dominate (39 of 92 ms; 170 of 313 ms).
- Weight gradient, register-blocked (done): `conv_bwd_wgrad_tile` replaces the three `conv_bwd_wgrad_part` variants.
  A thread keeps the sums of one input channel, up to 8 output channels and up to 6 taps in registers and reads d
  and x straight from memory over a 1024-sample chunk; the workgroup's sums are added through shared memory 8 slots
  per round at the end (one slot per round, as first written, made the mixin case slower than before). Chunks of
  512-1024 samples are fastest; smaller ones pay the final sum more often. Wall-clock step, batch 16, same driver,
  old -> new kernel: C = 8 33.4 -> 29.4 ms (-12%); C = 16 112.7 -> 92.1 ms (-18%); C = 32 604 -> 360 ms (-40%).
  Parity: lavapipe, and three runs of each test on the RX 9070 XT; engine_test passes. Toy trainer losses move in
  the 6th digit (summation order): epoch 2 step 20 Vulkan 2.374890, CPU 2.374895.
- Forward convolution and input gradient, register-blocked (tried, reverted): 8 output channels per thread with
  workgroup-uniform weight reads. Writing each thread's 8 outputs directly made the forward 3x slower (scattered
  partial-line writes to hpre, a and sk); staging the sums in shared memory and writing the contiguous region
  brought it back to the original speed, but no better (C = 8: 6.2 vs 6.8 ms; C = 32: 101 vs 89 ms). At C = 32 these
  kernels run about 10x above both the compute and memory limits, so a GEMM-style kernel (input and weight tiles in
  shared memory, several samples and channels per thread) could still pay off at C >= 16; not attempted.
- fp16 activations: not started. The convolution kernels are not bandwidth-bound, so halving their bytes would not
  help them; the memory-bound kernels (FiLM backward, mixin residual, partial sums, transfers) are about 10 ms of the
  37 ms at C = 8, so the ceiling is about 15%, at the cost of looser numerics.
- Measurement lesson: the GPU's clock state moves single benchmark runs by up to 30% (first runs after idle are
  slow), so compare versions with interleaved runs after a warm-up, or with timestamps.

#### Round 4 (2026-12-17): widths 4 to 10

- Parametric models will train at widths 4 to 10. `batch_test` now also covers C = 4, 5, 6 (with bounds), 7, 9
  and 10; all pass on lavapipe and the RX 9070 XT. Occasional gradient errors around 1e-4 (in one channel's
  convolution bias and FiLM gradients of one layer) come and go with the seed, at any width including 8 and 32:
  one sample whose pre-activation sits at the leaky kink rounds to the other side on one device. Not a defect.
- Matrix-multiply-style convolution (tried, reverted): one thread per sample computing all C outputs in
  registers, lane-uniform weight reads, outputs staged through shared memory, built for C <= 8 and C <= 16.
  Wall-clock step, batch 16, committed -> row kernels: C = 4 12.5 -> 12.0 ms; 5: 16.1 -> 15.5; 6: 19.9 -> 20.2;
  7: 25.0 -> 24.5; 8: 29.5 -> 29.1; 9: 40.0 -> 41.3; 10: 46.0 -> 47.4. No gain.
- Why: at these widths the convolutions are close to their memory traffic, not limited by arithmetic. The
  forward kernel moves x plus hpre, a and a read-modify-write of sk, about 2.6 GB per step at C = 8, so 4 ms at
  640 GB/s against the measured 5.8 ms; the earlier estimate (1.6 GB) left out the epilogue's arrays. The remaining
  levers are fewer bytes per step: not storing hpre (recompute it in the backward pass), or fp16 activations.

#### Round 5 (2026-12-18): backward fusion, reductions, tiers in one submission

- Fused mixin + FiLM backward (`mixin_film_bwd.comp`): one kernel computes da (skip gradient plus the mixin's 1x1
  backward), dh, and per-chunk sums of the mixin bias and the four FiLM gradients. It replaces conv_bwd_dx (1x1),
  mixin_bias_part and film_bwd, removes the da round trip, and cuts the backward pass from three barrier-separated
  groups per layer to two. Each example's FiLM sums land in one buffer, read back with a single copy.
  First version (one thread per sample, channels in a loop) was slower than the three kernels (C = 8: 8.4 vs 6.0 ms):
  every access strided by C. Final mapping: 256 / C rows at a time, one channel per thread (coalesced), 1024-sample
  chunks, mixin weights in shared memory, tree sum per channel. GPU time, B = 16: C = 4 2.0 ms (was 3.2 for the
  three kernels), C = 8 4.7 ms (was 6.0).
- Reductions: one general `chunk_reduce.comp` (subgroup sums) replaces conv_bwd_wgrad_reduce and also does the
  per-example FiLM sums; input_gain_grad_part uses subgroup sums. The head's weight/bias/scale gradient
  (`head_bwd_part.comp`, chunked like the rest) replaces head_bwd_reduce, which ran one workgroup per output over
  all B*T samples: 1.0 -> 0.1 ms per step. The weight-gradient tile's final sum was left as is (its combos are not
  contiguous lanes). The Vulkan setup now asks for 1.2 and refuses devices without compute subgroup arithmetic
  (RADV: 64 lanes, lavapipe: 8).
- Tiers in one submission: passes are recorded as lists of independent groups; `gpu::stepTogether` and
  `gpu::forwardTogether` record every tier's group s, then one barrier, so the widths share barriers and fill the GPU
  together. The engine uses them for the training step (one parallel loss call over all widths) and validation.
- Engine-level result, RX 9070 XT, B = 16, T = 44100, medians of three interleaved rounds (`gpu/engine_bench`),
  training step old -> new: C = 4 26.0 -> 23.2 ms (-11%); 8: 55.6 -> 50.6 (-9%); 10: 85.6 -> 60.5 (-29%, the old
  build was the noisiest here); widths 4,9: 76.7 -> 72.7 (-5%); 4,6,8: 97.8 -> 86.3 (-12%). Validation (64
  windows) within noise except C = 10 (-10%). On the new build, widths run together take 11% (4,9) and 18% (4,6,8)
  less than their single-width steps summed; part of that is per-step CPU work done once.
- What is left: the engine step at C = 8 is about 50 ms against about 28 ms of GPU time; the rest is CPU (loss over
  16 x 44100 samples, control and gradient mapping) and waiting, which overlapping the next batch's preparation
  with GPU work would address.

#### Round 6 (2026-12-18): per-width kernels, fewer bytes per layer

- Correction to round 5's "what is left": the gap between the step and the per-kernel timestamps was mostly GPU
  clock state from run to run, not CPU work. Run back to back, the engine's forward and backward fences at C = 8
  took about 35 ms against a 30 ms single-tier step. Engine comparisons must be interleaved runs.
- Smaller batches are not faster per example (B = 2 to 16 all about 2 ms per example at C = 8), so the kernels were
  not limited by DRAM but by instruction issue: the convolutions ran one invocation per output element, with
  K*C loads of x and K*C weight loads through vector memory (the weight index depended on the lane's channel).
- Specialization constant for the channel count (one pipeline per width, `vku::makePipe(..., &C)`):
  conv_film_fwd and conv_bwd_dx now run one invocation per sample over all channels, with uniform weight indices
  (scalar loads) and each input row loaded once per tap: 1.6x (C = 8) to 3x (C = 4) faster each. The weight-
  gradient tile and the fused mixin + FiLM backward take the same constant: 1.7-1.9x and 1.1x. Sums run in the same
  order, so outputs match exactly.
- After that the layer kernels run near the card's DRAM bandwidth (about 500-580 GB/s), so the next gains came from
  moving fewer bytes:
  - the mixin forward is computed inside the layer forward from the last tap's row (x_i at t) and a in registers;
    conv_res_fwd is gone (saves reading a and x again, and one barrier per layer);
  - the skip accumulator is no longer read and written in every layer: `skip_sum.comp` adds the saved activations
    every 8 layers, beside the next layer's forward, in the same order (bit-identical). Tried every 1, 2, 4 and 8
    layers and an in-layer mode for small widths; 8 measured best at every width from 4 to 10;
  - the mixin + FiLM backward computes leaky's slope from hpre*gm + bt (`precise` in both kernels, so it is the same
    value as the forward's) instead of reading a: 5.2 -> 3.9 ms at C = 8;
  - the activation arena is zeroed once per tier: the history pads and the dh tail are never written, so the
    ~400 small fills per step are gone. The backward's gradient fills were redundant too (the forward's upload of
    the parameter arena already zeroes them).
- The engine prepares the loss targets on the worker threads while the GPU runs the forward pass (step and
  validation).
- Engine-level result, RX 9070 XT, B = 16, T = 44100, step medians, a15403d -> now (interleaved): C = 4
  23.2 -> 13.4 ms (-42%); C = 8 50.3 -> 26.0 ms (-48%); widths 4,6,8 about 98 -> 57.6 ms (-41%). Validation (64
  windows): C = 8 78 -> 41 ms. GPU time at C = 8 (serialised timestamps, T = 50446): 34 -> about 21 ms.
- Not done: the CPU loss between the passes (about 2 ms at C = 8, 6 ms for 4,6,8) still leaves the GPU idle;
  fp16 activations would halve the remaining traffic but change the numerics.

#### Round 7 (2026-12-18): small transfers

- `ctl_scatter.comp` moves every example's per-layer FiLM gains and biases from the upload buffer into the arena in
  one dispatch (it replaces 2 x 23 small copies per example, 736 per step at B = 16): transfers 1.3 -> 0.8 ms of GPU
  time; step medians C = 4 13.4 -> 12.7 ms, C = 8 26.0 -> 25.6, widths 4,6,8 57.6 -> 56.4.
- Workgroup size of the layer convolutions (32, 64, 128, 256): all within 0.5 ms of each other; kept 64.
- What is left at C = 8 (GPU time per step, T = 50446): conv_film_fwd 4.6 ms, weight-gradient partials 6.1,
  mixin + FiLM backward 3.9, conv_bwd_dx 2.0, skip sums 1.5, transfers 0.8. The remaining step time beyond the GPU
  is the CPU loss between the passes (about 2 ms at C = 8).

#### Round 8 (2026-12-18): half-precision activations (`--gpu-precision fp16`)

- What it is: with `--device vulkan --gpu-precision fp16` the training steps store x, hpre, a, the skip accumulator, the
  skip gradient, dx and dh as IEEE half (packed in pairs, `half.glsl`); all arithmetic and every gradient sum stays
  float32. Default is fp32. Even widths only (odd widths run fp32: a pair of channels is one 32-bit word). Validation
  and rendering stay float32, so reported ESRs do not carry the half-precision noise. The gradient is scaled by a power
  of two (largest dy in [1, 2)) before the backward pass and unscaled when read back, because unscaled gradients sit
  below half precision's smallest normal number; a step whose gradient overflows is redone in float32.
- Rounding: `packHalf2x16` rounds toward zero on RADV (measured: every error one-sided). Stored values shrank by half an
  ulp on average, the 23 layers' errors added up to a gain error of about 0.7% in the output, and the head gradients came
  out 16x too large (a DC bias in the residual). Values are now rounded to nearest first (Veltkamp split, three float
  operations; exact in half), after which the pack is exact. A bit-twiddling round-to-nearest was correct but took
  3.7 ms where the Veltkamp version takes 1.7 ms for the layer forward.
- Numerics, trained checkpoints (width 8, 3 and 5 from the Dec 9 and Dec 17 runs), 8 windows of 1 s, a target = the
  float32 output plus noise at the level of the residual (`gpu/half_probe.cpp`, `gpu/half_cmp.cpp`):

  | residual (ESR) | loss, half vs fp32 | training-pass output error | gradient: relative L2 error | cosine |
  |---|---|---|---|---|
  | 0.14 amplitude (about 0.02) | 0.08-0.13% | 0.40-0.53% | 1.1-4.8% | 0.99997-0.99999 |
  | 0.07 amplitude (about 0.005) | 0.3-0.5% | 0.40-0.53% | 2.0-9.7% | 0.99995-0.99999 |

  The output error is -46 to -48 dB (an ESR of about 2e-5), 0.4% of an ESR of 0.005 and 0.06% of the ESR 0.0365 of the
  Mark V run. It would start to matter below an ESR of about 3e-4. The gradient error is far below the batch-to-batch
  noise of a 16-window step, and the worst parameters are the head weights and the last layer's FiLM sums. Odd widths
  and validation are bit-identical to fp32 (`gpu/half_test.cpp`).
- Speed, RX 9070 XT, B = 16, T = 44100, step medians (fp32 -> fp16): C = 4 13.2 -> 11.3 ms (-14%); 8 25.6 -> 18.9 (-26%);
  widths 4,6,8 56.3 -> 41.3 (-27%). GPU time at C = 8, T = 50446: 20.5 -> 10.6 ms (skip sums 1.5 -> 1.0, mixin + FiLM
  backward 3.9 -> 1.8, layer forward 4.5 -> 1.7, input gradient 2.0 -> 0.85, weight gradients 6.3 -> 3.8). Loading a
  pair of channels per word matters (two scalar loads of the same word were no faster than fp32); the fp32 path keeps
  its scalar loads. `ctest` and the GPU parity tests pass in both modes.
- Where the step goes now (C = 8, fp16, 12 worker threads): forward 4.8 ms, backward 10.0, loss 2.3, host work 1.3. The
  loss between the passes is 12-13% of the step (5.2 of 39.7 ms for widths 4,6,8), the ceiling for overlapping it with
  GPU work: it would need the batch split in two with the second half's forward running during the first half's loss,
  and the split costs some GPU efficiency. Not built.
- The host loss-scale scan is cheaper (0.42 -> 0.16 ms, 1.3 -> 0.56 for three widths).
- Not tried: half-precision storage of the weight-gradient partials and the reduction workspaces (small), and fp16
  arithmetic.

#### Round 9 (2026-12-18): where the remaining step time is, and two things that did not help

Width 8, fp16, B = 16, T = 44100, RX 9070 XT: a step is about 18 ms; the forward submit takes 4.2 ms and the
backward 9.7 ms; the kernels timed one by one add up to 10.6 ms. Recording the command buffers is not the gap
(0.02-0.1 ms forward, 0.33 ms backward); the loss between the passes is 2.3 ms on the CPU. About 3 ms of the
two submits is not kernel time: the gaps between dependent dispatches.

- Overlapping the convolution weight gradient with the next layer's fused FiLM/mixin backward (moving it from
  group B to group A, timing only, not numerically valid): 18.8 -> 18.9 ms at width 8 and 41.5 -> 42.6 ms at
  widths 4,6,8. No gain: the kernel already fills the GPU. Dropped.
- Compute-only pipeline barriers (stage and access masks without transfer) instead of the compute + transfer
  ones: 18.4 -> 18.4 ms and 40.6 -> 41.7 ms. No effect on RADV.

What is left, in order of expected return: the loss on the GPU (about 2.3 ms at width 8, 5-6 ms for three
widths, with the readback and upload around it; needs FFT kernels), then matrix instructions for the weight
gradient (3.8 of the 10.6 ms of kernel time; needs a fallback where the extension is missing), then fusing the
skip sums (1 ms).

#### Round 10 (2026-12-18): the loss on the GPU (`bee8186`; was `d977f9d` before the history rewrite)

The MR-STFT (512, 1024, 2048; hop N/4; reflect padding) plus the pre-emphasised ESR (or MSE) loss and its
gradient now run on the device, so a step is one submission from the audio upload to the gradient readback: the
model output is not read back and dy is not uploaded.

- Five shaders: `loss_stft` (one complex FFT per frame carries both the output and the target; Hann window,
  magnitudes, per-frame loss terms and the spectral gradient), `loss_grad` (gradient back to the time domain by
  the conjugate trick with a complex inverse FFT, overlap-add of the frames, folding the reflect padding),
  `loss_energy` and `loss_den` (the ESR numerator and denominator reductions), `loss_scale` (the loss
  normalisation, the largest |dy| for the fp16 loss scale, and the final sum).
- Used when B <= 64 and no tier is frozen; `PNAM_CPU_LOSS=1` keeps the CPU loss. A non-finite fp16 gradient redoes
  the step in fp32 as before.
- Parity (`gpu/engine_test`, lavapipe and RADV): step loss and gradients against the CPU loss agree to about
  1e-7 for the default loss, MSE, no pre-emphasis, no spectral term, other weights and floor, an odd length and
  a short one. fp16 steps are covered by `half_test`.
- Step time (median, B = 16, T = 44100, RX 9070 XT):

| Tiers | fp32, CPU loss | fp32, GPU loss | fp16, CPU loss | fp16, GPU loss |
|---|---|---|---|---|
| width 8 | 25.8 ms | 22.2 ms | 18.5 ms | 15 ms |
| widths 4,6,8 | 55 ms | 49 ms | 42.5 ms | 30 ms |

  The gain is the CPU loss (2.3 ms at width 8, 5-6 ms for three widths), the output readback and the dy upload.
  Three widths in fp16 gain most (12 ms) because the CPU loss between the passes is no longer a serial step.
- Found on the way: the CPU `LossWork::reflectPad` read past its buffer when an example was no longer than the
  padding (T <= 1024 for the 2048 STFT). Real crops are 48000 samples, so training never hit it; it now throws.

What is left: matrix instructions for the weight gradient (3.8 of the 10.6 ms of kernel time; needs a fallback
where the extension is missing), then fusing the skip sums (1 ms).

#### Round 11 (2026-12-18): the weight gradient: one idea reverted for a correctness bug, one dropped as no gain

Per-kernel times (width 8, B = 16, T = 44100, serialised) put `wgrad_part` first: 4.0 ms for the convolutions and
1.2 ms for the mixins, of 13.3 ms. The arithmetic is about 0.2 ms of that and the memory traffic about 1 ms, so the
kernel is limited by something else (load instructions, latency).

- **Two input channels per thread (`0b5aa9b`, reverted in `08f59a9`, restored in `94ed0d6`).** One packed load of x
  serves a pair of channels: 7 loads for 48 multiply-adds instead of 24. It was reverted after real runs at batch 64
  went to NaN and multi-step gradients drifted, which I blamed on the kernel (a bisect pointed at it). **That was
  wrong:** the cause was the 4 GiB buffer limit below (batch 64 of 48000 samples overflowed the activation buffer;
  the garbage past 4 GiB changes with the memory layout and timing, which made the bisect land on whatever commit
  moved things). With the buffer limit handled the kernel passes everything: `step_seq_test` against the CPU engine
  at B = 16/32/64, T = 6000/44100/48000, fp32 and half; `repeat_test` returns the identical gradient on every call;
  a real JCM900 run (batch 64, 48000 samples, 3 epochs x 10 steps) gives the CPU trainer's losses on Vulkan fp32 and
  fp16. Four input channels per thread was slower.
- **Matrix instructions (`VK_KHR_cooperative_matrix`), not kept.** A fp16-only kernel on 16 x 16 x 16 tiles (two
  samples of 8 channels per row; the diagonal blocks of `D^T X` are the gradient) passed the parity tests and gave
  the same weight-gradient time as the register kernel (3.0 against 3.15 ms serialised) and the same step time
  run for run, at chunk sizes 256 to 2048. The kernel reads about 22 MB per layer in 130 us, a quarter of the
  memory bandwidth, so the multiply-adds are not what limits it. Dropped with the device-feature plumbing.
- **Per-example zeroing of the input-gradient buffer** (16 fills a step): removing it changed nothing measurable.
- **The GPU clocks need about 2 s under load to ramp up.** `engine_bench` used 3 warm-up and 10 measured steps,
  which measured them still ramping (width 8 fp16 varied from 10.5 to 14.9 ms for the same binary). It now warms up
  for 2 s and measures 40 steps; the numbers are stable to 0.2 ms. Steady figures at B = 16, T = 44100, with the
  loss on the GPU: width 8 fp32 19.4 ms, fp16 10.8 ms; widths 4,6,8 fp32 43.4 ms, fp16 26.1 ms. Per-kernel at width
  8 (serialised, sums to 11.5 ms): weight gradient of the convolutions 2.9, `conv_film_fwd` 2.2, `mixin_film_bwd`
  2.0, `conv_bwd_dx` 1.1, mixin weight gradient 1.0, skip sum 0.6. `conv_film_fwd` moves about 52 bytes per
  sample, 1.3 ms at the full memory bandwidth, so it is within a factor of 1.7 of the limit.

**The bug behind it: batches too big for one buffer.** On the RX 9070 XT a buffer holds at most 4 GiB
(`maxBufferSize` 0xfffffffc, `maxStorageBufferRange` 4 GiB - 1). At batch 64 with 48000-sample crops the activation
arena is 7 GB. RADV does not refuse it; the part past 4 GiB reads and writes garbage, every gradient is wrong from
step 0 (error about 1e6 against the CPU) and training goes to NaN. The earlier `engine_bench` figures at batch 64
(158 ms, "about 33 hours for Dumble on the 9070") and the 0.131 s per step from a real run were for that wrong
computation and are void. `bd0f079` makes the program exit with the sizes; `538561c` splits a step that does not fit
into equal sub-batches (`maxExamples` asks the tier), summing losses and gradients. The loss divides by the whole
batch's size and mean pre-emphasised target energy, so each part is given both (`LossSpec::batchTotal`,
`meanEnergy`). `PNAM_GPU_MAX_EXAMPLES=n` forces a split for tests.

Steady figures with the pair kernel, loss on the GPU (`engine_bench`, 2 s warm-up): width 8, B = 16, T = 44100:
fp32 18.9 ms, fp16 10.3 ms; widths 4,6,8: fp32 42.9 ms, fp16 25.6 ms; width 8, B = 32, T = 48000: 42.9 / 24.0 ms;
width 8, **B = 64, T = 48000: 87.1 ms fp32, 49.1 ms fp16** (two sub-batches). Real trainer on the JCM900 data,
batch 64, 48000 samples, width 8: 0.088 s/step fp32 and 0.060 s/step fp16, against 0.50 s/step for the CPU trainer
on the same machine (5.7x and 8.3x), with the same losses.

What is left: the engine step at C = 8 is about 50 ms against about 28 ms of GPU time; the rest is CPU (loss over
  16 x 44100 samples, control and gradient mapping) and waiting, which overlapping the next batch's preparation
  with GPU work would address.

#### Round 6 (2026-12-18): per-width kernels, fewer bytes per layer

- Correction to round 5's "what is left": the gap between the step and the per-kernel timestamps was mostly GPU
  clock state from run to run, not CPU work. Run back to back, the engine's forward and backward fences at C = 8
  took about 35 ms against a 30 ms single-tier step. Engine comparisons must be interleaved runs.
- Smaller batches are not faster per example (B = 2 to 16 all about 2 ms per example at C = 8), so the kernels were
  not limited by DRAM but by instruction issue: the convolutions ran one invocation per output element, with
  K*C loads of x and K*C weight loads through vector memory (the weight index depended on the lane's channel).
- Specialization constant for the channel count (one pipeline per width, `vku::makePipe(..., &C)`):
  conv_film_fwd and conv_bwd_dx now run one invocation per sample over all channels, with uniform weight indices
  (scalar loads) and each input row loaded once per tap: 1.6x (C = 8) to 3x (C = 4) faster each. The weight-
  gradient tile and the fused mixin + FiLM backward take the same constant: 1.7-1.9x and 1.1x. Sums run in the same
  order, so outputs match exactly.
- After that the layer kernels run near the card's DRAM bandwidth (about 500-580 GB/s), so the next gains came from
  moving fewer bytes:
  - the mixin forward is computed inside the layer forward from the last tap's row (x_i at t) and a in registers;
    conv_res_fwd is gone (saves reading a and x again, and one barrier per layer);
  - the skip accumulator is no longer read and written in every layer: `skip_sum.comp` adds the saved activations
    every 8 layers, beside the next layer's forward, in the same order (bit-identical). Tried every 1, 2, 4 and 8
    layers and an in-layer mode for small widths; 8 measured best at every width from 4 to 10;
  - the mixin + FiLM backward computes leaky's slope from hpre*gm + bt (`precise` in both kernels, so it is the same
    value as the forward's) instead of reading a: 5.2 -> 3.9 ms at C = 8;
  - the activation arena is zeroed once per tier: the history pads and the dh tail are never written, so the
    ~400 small fills per step are gone. The backward's gradient fills were redundant too (the forward's upload of
    the parameter arena already zeroes them).
- The engine prepares the loss targets on the worker threads while the GPU runs the forward pass (step and
  validation).
- Engine-level result, RX 9070 XT, B = 16, T = 44100, step medians, a15403d -> now (interleaved): C = 4
  23.2 -> 13.4 ms (-42%); C = 8 50.3 -> 26.0 ms (-48%); widths 4,6,8 about 98 -> 57.6 ms (-41%). Validation (64
  windows): C = 8 78 -> 41 ms. GPU time at C = 8 (serialised timestamps, T = 50446): 34 -> about 21 ms.
- Not done: the CPU loss between the passes (about 2 ms at C = 8, 6 ms for 4,6,8) still leaves the GPU idle;
  fp16 activations would halve the remaining traffic but change the numerics.

#### Round 7 (2026-12-18): small transfers

- `ctl_scatter.comp` moves every example's per-layer FiLM gains and biases from the upload buffer into the arena in
  one dispatch (it replaces 2 x 23 small copies per example, 736 per step at B = 16): transfers 1.3 -> 0.8 ms of GPU
  time; step medians C = 4 13.4 -> 12.7 ms, C = 8 26.0 -> 25.6, widths 4,6,8 57.6 -> 56.4.
- Workgroup size of the layer convolutions (32, 64, 128, 256): all within 0.5 ms of each other; kept 64.
- What is left at C = 8 (GPU time per step, T = 50446): conv_film_fwd 4.6 ms, weight-gradient partials 6.1,
  mixin + FiLM backward 3.9, conv_bwd_dx 2.0, skip sums 1.5, transfers 0.8. The remaining step time beyond the GPU
  is the CPU loss between the passes (about 2 ms at C = 8).

#### Round 8 (2026-12-18): half-precision activations (`--gpu-precision fp16`)

- What it is: with `--device vulkan --gpu-precision fp16` the training steps store x, hpre, a, the skip accumulator, the
  skip gradient, dx and dh as IEEE half (packed in pairs, `half.glsl`); all arithmetic and every gradient sum stays
  float32. Default is fp32. Even widths only (odd widths run fp32: a pair of channels is one 32-bit word). Validation
  and rendering stay float32, so reported ESRs do not carry the half-precision noise. The gradient is scaled by a power
  of two (largest dy in [1, 2)) before the backward pass and unscaled when read back, because unscaled gradients sit
  below half precision's smallest normal number; a step whose gradient overflows is redone in float32.
- Rounding: `packHalf2x16` rounds toward zero on RADV (measured: every error one-sided). Stored values shrank by half an
  ulp on average, the 23 layers' errors added up to a gain error of about 0.7% in the output, and the head gradients came
  out 16x too large (a DC bias in the residual). Values are now rounded to nearest first (Veltkamp split, three float
  operations; exact in half), after which the pack is exact. A bit-twiddling round-to-nearest was correct but took
  3.7 ms where the Veltkamp version takes 1.7 ms for the layer forward.
- Numerics, trained checkpoints (width 8, 3 and 5 from the Dec 9 and Dec 17 runs), 8 windows of 1 s, a target = the
  float32 output plus noise at the level of the residual (`gpu/half_probe.cpp`, `gpu/half_cmp.cpp`):

  | residual (ESR) | loss, half vs fp32 | training-pass output error | gradient: relative L2 error | cosine |
  |---|---|---|---|---|
  | 0.14 amplitude (about 0.02) | 0.08-0.13% | 0.40-0.53% | 1.1-4.8% | 0.99997-0.99999 |
  | 0.07 amplitude (about 0.005) | 0.3-0.5% | 0.40-0.53% | 2.0-9.7% | 0.99995-0.99999 |

  The output error is -46 to -48 dB (an ESR of about 2e-5), 0.4% of an ESR of 0.005 and 0.06% of the ESR 0.0365 of the
  Mark V run. It would start to matter below an ESR of about 3e-4. The gradient error is far below the batch-to-batch
  noise of a 16-window step, and the worst parameters are the head weights and the last layer's FiLM sums. Odd widths
  and validation are bit-identical to fp32 (`gpu/half_test.cpp`).
- Speed, RX 9070 XT, B = 16, T = 44100, step medians (fp32 -> fp16): C = 4 13.2 -> 11.3 ms (-14%); 8 25.6 -> 18.9 (-26%);
  widths 4,6,8 56.3 -> 41.3 (-27%). GPU time at C = 8, T = 50446: 20.5 -> 10.6 ms (skip sums 1.5 -> 1.0, mixin + FiLM
  backward 3.9 -> 1.8, layer forward 4.5 -> 1.7, input gradient 2.0 -> 0.85, weight gradients 6.3 -> 3.8). Loading a
  pair of channels per word matters (two scalar loads of the same word were no faster than fp32); the fp32 path keeps
  its scalar loads. `ctest` and the GPU parity tests pass in both modes.
- Where the step goes now (C = 8, fp16, 12 worker threads): forward 4.8 ms, backward 10.0, loss 2.3, host work 1.3. The
  loss between the passes is 12-13% of the step (5.2 of 39.7 ms for widths 4,6,8), the ceiling for overlapping it with
  GPU work: it would need the batch split in two with the second half's forward running during the first half's loss,
  and the split costs some GPU efficiency. Not built.
- The host loss-scale scan is cheaper (0.42 -> 0.16 ms, 1.3 -> 0.56 for three widths).
- Not tried: half-precision storage of the weight-gradient partials and the reduction workspaces (small), and fp16
  arithmetic.

#### Round 9 (2026-12-18): where the remaining step time is, and two things that did not help

Width 8, fp16, B = 16, T = 44100, RX 9070 XT: a step is about 18 ms; the forward submit takes 4.2 ms and the
backward 9.7 ms; the kernels timed one by one add up to 10.6 ms. Recording the command buffers is not the gap
(0.02-0.1 ms forward, 0.33 ms backward); the loss between the passes is 2.3 ms on the CPU. About 3 ms of the
two submits is not kernel time: the gaps between dependent dispatches.

- Overlapping the convolution weight gradient with the next layer's fused FiLM/mixin backward (moving it from
  group B to group A, timing only, not numerically valid): 18.8 -> 18.9 ms at width 8 and 41.5 -> 42.6 ms at
  widths 4,6,8. No gain: the kernel already fills the GPU. Dropped.
- Compute-only pipeline barriers (stage and access masks without transfer) instead of the compute + transfer
  ones: 18.4 -> 18.4 ms and 40.6 -> 41.7 ms. No effect on RADV.

What is left, in order of expected return: the loss on the GPU (about 2.3 ms at width 8, 5-6 ms for three
widths, with the readback and upload around it; needs FFT kernels), then matrix instructions for the weight
gradient (3.8 of the 10.6 ms of kernel time; needs a fallback where the extension is missing), then fusing the
skip sums (1 ms).

#### Round 10 (2026-12-18): the loss on the GPU (`bee8186`; was `d977f9d` before the history rewrite)

The MR-STFT (512, 1024, 2048; hop N/4; reflect padding) plus the pre-emphasised ESR (or MSE) loss and its
gradient now run on the device, so a step is one submission from the audio upload to the gradient readback: the
model output is not read back and dy is not uploaded.

- Five shaders: `loss_stft` (one complex FFT per frame carries both the output and the target; Hann window,
  magnitudes, per-frame loss terms and the spectral gradient), `loss_grad` (gradient back to the time domain by
  the conjugate trick with a complex inverse FFT, overlap-add of the frames, folding the reflect padding),
  `loss_energy` and `loss_den` (the ESR numerator and denominator reductions), `loss_scale` (the loss
  normalisation, the largest |dy| for the fp16 loss scale, and the final sum).
- Used when B <= 64 and no tier is frozen; `PNAM_CPU_LOSS=1` keeps the CPU loss. A non-finite fp16 gradient redoes
  the step in fp32 as before.
- Parity (`gpu/engine_test`, lavapipe and RADV): step loss and gradients against the CPU loss agree to about
  1e-7 for the default loss, MSE, no pre-emphasis, no spectral term, other weights and floor, an odd length and
  a short one. fp16 steps are covered by `half_test`.
- Step time (median, B = 16, T = 44100, RX 9070 XT):

| Tiers | fp32, CPU loss | fp32, GPU loss | fp16, CPU loss | fp16, GPU loss |
|---|---|---|---|---|
| width 8 | 25.8 ms | 22.2 ms | 18.5 ms | 15 ms |
| widths 4,6,8 | 55 ms | 49 ms | 42.5 ms | 30 ms |

  The gain is the CPU loss (2.3 ms at width 8, 5-6 ms for three widths), the output readback and the dy upload.
  Three widths in fp16 gain most (12 ms) because the CPU loss between the passes is no longer a serial step.
- Found on the way: the CPU `LossWork::reflectPad` read past its buffer when an example was no longer than the
  padding (T <= 1024 for the 2048 STFT). Real crops are 48000 samples, so training never hit it; it now throws.

What is left: matrix instructions for the weight gradient (3.8 of the 10.6 ms of kernel time; needs a fallback
where the extension is missing), then fusing the skip sums (1 ms).

#### Round 11 (2026-12-18): the weight gradient: one idea reverted for a correctness bug, one dropped as no gain

Per-kernel times (width 8, B = 16, T = 44100, serialised) put `wgrad_part` first: 4.0 ms for the convolutions and
1.2 ms for the mixins, of 13.3 ms. The arithmetic is about 0.2 ms of that and the memory traffic about 1 ms, so the
kernel is limited by something else (load instructions, latency).

- **Two input channels per thread (`0b5aa9b`, reverted in `08f59a9`, restored in `94ed0d6`).** One packed load of x
  serves a pair of channels: 7 loads for 48 multiply-adds instead of 24. It was reverted after real runs at batch 64
  went to NaN and multi-step gradients drifted, which I blamed on the kernel (a bisect pointed at it). **That was
  wrong:** the cause was the 4 GiB buffer limit below (batch 64 of 48000 samples overflowed the activation buffer;
  the garbage past 4 GiB changes with the memory layout and timing, which made the bisect land on whatever commit
  moved things). With the buffer limit handled the kernel passes everything: `step_seq_test` against the CPU engine
  at B = 16/32/64, T = 6000/44100/48000, fp32 and half; `repeat_test` returns the identical gradient on every call;
  a real JCM900 run (batch 64, 48000 samples, 3 epochs x 10 steps) gives the CPU trainer's losses on Vulkan fp32 and
  fp16. Four input channels per thread was slower.
- **Matrix instructions (`VK_KHR_cooperative_matrix`), not kept.** A fp16-only kernel on 16 x 16 x 16 tiles (two
  samples of 8 channels per row; the diagonal blocks of `D^T X` are the gradient) passed the parity tests and gave
  the same weight-gradient time as the register kernel (3.0 against 3.15 ms serialised) and the same step time
  run for run, at chunk sizes 256 to 2048. The kernel reads about 22 MB per layer in 130 us, a quarter of the
  memory bandwidth, so the multiply-adds are not what limits it. Dropped with the device-feature plumbing.
- **Per-example zeroing of the input-gradient buffer** (16 fills a step): removing it changed nothing measurable.
- **The GPU clocks need about 2 s under load to ramp up.** `engine_bench` used 3 warm-up and 10 measured steps,
  which measured them still ramping (width 8 fp16 varied from 10.5 to 14.9 ms for the same binary). It now warms up
  for 2 s and measures 40 steps; the numbers are stable to 0.2 ms. Steady figures at B = 16, T = 44100, with the
  loss on the GPU: width 8 fp32 19.4 ms, fp16 10.8 ms; widths 4,6,8 fp32 43.4 ms, fp16 26.1 ms. Per-kernel at width
  8 (serialised, sums to 11.5 ms): weight gradient of the convolutions 2.9, `conv_film_fwd` 2.2, `mixin_film_bwd`
  2.0, `conv_bwd_dx` 1.1, mixin weight gradient 1.0, skip sum 0.6. `conv_film_fwd` moves about 52 bytes per
  sample, 1.3 ms at the full memory bandwidth, so it is within a factor of 1.7 of the limit.

**A second, older bug found the same day: batches too big for one buffer.** On the RX 9070 XT a buffer holds at most
4 GiB (`maxBufferSize` 0xfffffffc, `maxStorageBufferRange` 4 GiB - 1). At batch 64 with 48000-sample crops the
activation arena is 7 GB. RADV does not refuse it; the part past 4 GiB reads and writes garbage, every gradient is
wrong from step 0 (error about 1e6 against the CPU) and training goes to NaN. The `engine_bench` figures at batch 64
(158 ms, "about 33 hours for Dumble on the 9070") were for that wrong computation and are void; so is the 0.131 s
per step I read from a real run. `bd0f079` makes the program exit with the sizes instead. Batch 32 at 48000 samples
(4 GiB) is the largest that fits; batch 16 and 24 are checked against the CPU over many steps. Batch 64 needs a
step split into sub-batches that keeps the loss's whole-batch terms (it divides by the batch size and uses the
batch's mean target energy), which is not done.

What is left: fusing the skip sums (0.6 ms); `conv_film_fwd` and `mixin_film_bwd` (2.2 and 2.0 ms).

#### Round 12 (2026-12-18): the six remaining ideas, evaluated

Per-kernel times at the start (width 8, B = 32, T = 49200, fp16, serialised, 20.6 ms): `conv_film_fwd` 4.52,
`mixin_film_bwd` 4.06, conv weight gradient 3.97, `conv_bwd_dx` 2.17, mixin weight gradient 2.02, skip sum 1.47,
transfers 1.19, reduces 0.49. A real batch-64 step was 54 ms against 46.6 ms in `engine_bench`.

1. **Mixin weight gradient inside `mixin_film_bwd` (done, `3e12098`).** That pass already holds dx's row and each
   thread's channel pair of `a` (recomputed from z, as it is for the sign), so it accumulates the outer product and
   writes the chunk sums into `wsM_`; the separate `wgrad_tile` pass is gone for widths <= 8. Step sum 20.6 -> 19.3 ms;
   batch 64 x 48000: fp32 87.1 -> 79.1 ms, fp16 49.1 -> 46.6 ms. Tested by `step_seq_test`, `engine_test`,
   `half_test`, `batch_test` (C = 4..32) and `gpu_tier_test`.
2. **Convolution weight gradient (little).** Two samples per thread with all loads first: registers spill, 3.85 ->
   6.5 ms, reverted. Chunk size: 512 samples worse (4.43 ms, reduces 0.88), 4096 worse (4.37 ms), 2048 the same
   kernel time with fewer rows to reduce (reduce 0.48 -> 0.30 ms; adopted, `9ca98a3`).
3. **`conv_film_fwd` and `mixin_film_bwd` (analysed; one small gain).** Counting the bytes each kernel must move
   (x, hpre, a, skip sum in half storage: 80 bytes per sample and layer forward, about 70 backward) puts both within
   about 1.2x of what the memory system gives, so there is nothing left to tune in them without moving less data (that
   needs the skip sum fused into the forward kernel or hpre recomputed, which saves no traffic or trades loads for
   arithmetic the kernels are not short of). The only gain: giving the fused backward kernel 4096-sample chunks
   (its per-chunk tree reduction amortised over more samples): 4.82 -> 4.48 ms. The weight gradient of the
   convolutions sits at about 2x its byte count and fusing it with `conv_bwd_dx` (both read dh) would save an
   estimated 0.5 ms; not done.
4. **Transfers (nothing to gain).** Removing the 32 per-example fills of dx (invalid results, timing only) changed
   the step by 0.2 ms at most. The 1.2 ms "transfer" time is the PCIe upload of audio and targets and the readback
   of the gradient; it is paid once per step and is part of 5.
5. **Host work around the GPU step (done, `255882d`).** `PNAM_PROFILE` now splits a step: of 48.5 ms, target energy
   1.2, upload 1.2, GPU 45, readback 0.6. The next batch is cut from the dataset on another thread during the
   current step, with its mean target energy: real run (JCM900, B = 64, 48000 samples, fp16) 0.054 -> 0.047 s/step
   (with item 1), losses identical. What is left is about 2 ms of upload and readback per step; hiding them needs
   two tier sets (another 4 GB of activations) so one sub-batch's upload overlaps the other's run, not done.
6. **Validation (partly done, `65cb599`).** A validation batch of 64 windows costs 30 ms of fp32 GPU forward, 3.5 ms
   to cut and about 5 ms of CPU loss and ESR (the target spectra are prepared during the forward). Cutting the next
   batch on another thread saves the 3.5 ms: 2.0 -> 1.7 s per 8-epoch run of 20 steps on the JCM900 data (whose
   validation set is large: 21 batches an epoch). The forward stays fp32 on purpose. Validation scales with the number
   of held-out windows, so for Dumble (about 1000 combinations) it adds an estimated 1-3 s to a 13 s epoch.

Result on the real trainer (JCM900, batch 64, 48000 samples, width 8, 100 steps per epoch): fp32 0.070 s/step
(was 0.088), fp16 0.042 s/step (was 0.060); CPU 0.50. klon comparison (widths 4,8, batch 32): Vulkan fp32 1.45 s/epoch
(was 1.8), fp16 1.0 (was 1.3). Dumble 124 (297 steps an epoch, 2500 epochs) at these rates: fp16 about 9.5-11 h,
fp32 about 16-18 h.

#### Round 13 (2026-12-18): the next five ideas

1. **Validation loss on the GPU (done, `3e6a90c`).** `evaluate()` runs the forward and the training loss kernels in one
   submission per chunk (`forwardTogetherGpuLoss`; each part is given the whole batch's size and mean target energy)
   and takes the raw ESR as plain sums. Loss and ESR match the CPU engine to 5e-9 / 3e-8 (`engine_test`). CPU loss
   and target spectra were 0.8 s of an 8-epoch validation, now 0.08 s; the fp32 forward (30 ms per 64 windows)
   remains, so an epoch of the short test goes 1.7 -> 1.6 s. Validation frequency and `--val-passes` are recipe
   choices left alone.
2. **hpre (a variant, done, `7ad7fff`).** Recomputing hpre in the backward pass was measured on paper and rejected:
   the convolutions have 6 taps (15 in two layers), so a thread would need 96-240 weights and as many multiply-adds
   per row to save a 16-byte read. Instead the forward pass no longer stores `a` for widths <= 8 (the only readers
   were skip_sum and the mixin weight gradient, which already recomputes it): skip_sum reads hpre and computes
   a = leaky(hpre*gm + bt) as conv_film_fwd does, rounded as the stored a was. conv_film_fwd 4.5 -> 3.3 ms per
   32-example sub-batch, and the activation arena is one array per layer smaller. Batch 64 x 48000 width 8: fp32
   78.5 -> 73.3 ms, fp16 45.3 -> 42.5 ms. All tests pass.
3. **Fusing the weight gradient with conv_bwd_dx (not done).** Both read dh, but the weight gradient pairs dh[r] with
   x[r + k*dil] while conv_bwd_dx gathers into one output sample from dh[t - k*dil]: a fused thread would scatter
   into dx, which needs atomics or a different decomposition. Estimated gain 0.5 ms (2.5%); not worth it.
4. **A better convolution weight-gradient kernel (not found).** Taps per thread 2 / 3 / 4: 4.04 / 3.81 / 4.77 ms (3
   kept); earlier: two samples per thread, 4 channels per thread, matrix instructions, chunk sizes. With 6 taps every
   sample reads six x rows (112 bytes of L2 traffic per sample against 32 from memory), about 1 TB/s at the measured
   time: the kernel looks L2-bound, and the remaining fix, staging x in shared memory per tile, only helps the layers
   with small dilation (about half). Estimated 0.5 ms; not done.
5. **Overlapping the two sub-batches (not done).** The host work around the GPU is 2.1 ms of a 39 ms fp16 step
   (upload 1.3, readback 0.5, the rest). Overlap needs a second set of activation buffers (+3.7 GB) and two batches in
   flight, but `Batch` holds one global lock and resets the one descriptor pool at construction, so concurrent batches
   need a per-batch pool and a different lock: an estimated 3% for a structural change. Splitting the upload memcpy
   over four threads gave 0.2 ms per step and was dropped.

Real trainer (JCM900, batch 64, 48000 samples, width 8, 100 steps per epoch): fp16 0.038 s/step (0.042 before this
round), fp32 0.065 (0.070); CPU 0.50. klon comparison: Vulkan fp32 1.2 s/epoch, fp16 0.9. Dumble 124 (297 steps an
epoch, 2500 epochs) at these rates, with 1-3 s of validation an epoch: fp16 about 9-10 h, fp32 about 15 h.

### Phase 4: integration

`pnam-train --device vulkan`, with the same checkpoint and export format, and a clean
fallback to the CPU when Vulkan is unavailable or fails at start-up. Document the flag.

## Targets

- blackbox: AMD RX 9070 XT, a good Linux Vulkan target. It is currently a render worker, so
  it has to be free for training runs.
- Mac Studio: Vulkan through MoltenVK. Their release notes call this experimental.

## Risks

- The gain on our model may be smaller than theirs, because our model differs.
- Their MRSTFT change was not bit-identical. Our parity tests need tolerances, and a
  difference in results has to be shown to be within noise.
- Vulkan on macOS is experimental, so the Mac may need the CPU path.
- Maintenance: a second implementation of the model has to stay in step with the CPU trainer.

## Open decisions

- Which machine is the first Vulkan target (blackbox or the Mac Studio)?
- Whether the GPU path replaces the CPU path or sits beside it.
