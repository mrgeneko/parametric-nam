# Training performance comparison

Measured 2026-12-18. One configuration on every machine, so the numbers can be set side by side:
the real klon dataset (`klon_ds`, 36 combinations), `--widths 4,8`, `--batch-size 32`, `--crop-len 48000`,
`--epochs 3 --steps-per-epoch 20 --seed 1` (60 steps, three validation passes). Each trainer prints its own
time per epoch (20 steps plus the validation pass); that is the figure compared here. **PyTorch on ROCm 10 on blackbox's RX 9070 XT
(13.0 s/epoch) is the 1x reference.**

## Results (time per epoch, 20 steps + validation)

| Trainer | Machine | s/epoch | Speed vs PyTorch ROCm 10 on the RX 9070 XT |
|---|---|---:|---:|
| PyTorch, ROCm 10.2 (torch 2.15), fp16 | blackbox, RX 9070 XT | 13.0 | **1.0x** |
| PyTorch, ROCm 7.2 (torch 2.12), fp16 | blackbox, RX 9070 XT | 152.6 | 0.085x |
| C++ CPU trainer | ThinkCentre M920q, Core i5-8400 (6c/6t) | 25.8 | 0.50x |
| C++ CPU trainer | blackbox, Ryzen 5 9600X (6c/12t) | 7.6 | 1.7x |
| **C++ trainer, Vulkan fp32** | blackbox, RX 9070 XT | 1.2 | 11x |
| **C++ trainer, Vulkan `--gpu-precision fp16`** | blackbox, RX 9070 XT | 0.9 | 14x |
| C++ CPU trainer | Mac Studio, M5 Ultra (30 cores) | 2.2 | 5.9x |
| PyTorch, MPS (torch 2.12) | Mac Studio, M5 Ultra | 5.2 | 2.5x |
| PyTorch, CPU (torch 2.12) | Mac Studio, M5 Ultra | 558.7 | 0.023x |
| C++ CPU trainer | MacBook Pro, M3 Max (14 cores) | 4.7 | 2.8x |
| PyTorch, MPS (torch 2.12) | MacBook Pro, M3 Max | 13.1 | 0.99x |
| PyTorch, CPU (torch 2.12) | MacBook Pro, M3 Max | 695.2 | 0.019x |
| **C++ trainer, Vulkan fp32, KosmicKrisp** | MacBook Pro, M3 Max | 3.3 | 3.9x |
| **C++ trainer, Vulkan `--gpu-precision fp16`, KosmicKrisp** | MacBook Pro, M3 Max | 2.8 | 4.6x |
| **C++ trainer, Vulkan fp32, MoltenVK** | MacBook Pro, M3 Max | 3.0 | 4.3x |
| **C++ trainer, Vulkan `--gpu-precision fp16`, MoltenVK** | MacBook Pro, M3 Max | 2.7 | 4.8x |
| C++ CPU trainer | MacBook Air, M5 (10 cores) | 8.7 | 1.5x |
| PyTorch, MPS (torch 2.12) | MacBook Air, M5 | 33.3 | 0.39x |
| PyTorch, CPU (torch 2.12) | MacBook Air, M5 | 473.5 | 0.027x |
| C++ CPU trainer | Mac mini, M4 Pro (12 cores) | 4.6 | 2.8x |
| PyTorch, MPS (torch 2.12) | Mac mini, M4 Pro | 15.4 | 0.84x |
| PyTorch, CPU (torch 2.12) | Mac mini, M4 Pro | 540.0 | 0.024x |
| C++ CPU trainer | OptiPlex 7010, Core i5-12400 (6c/12t) | 12.4 | 1.05x |
| **C++ trainer, Vulkan fp32** | OptiPlex 7010, RX 6400 (4 GB) | 6.3 (batch 16 x 40 steps) | 2.1x |
| **C++ trainer, Vulkan `--gpu-precision fp16`** | OptiPlex 7010, RX 6400 (4 GB) | 4.7 (batch 16 x 40 steps) | 2.8x |

Per-step times printed by the C++ trainer in the same runs: ThinkCentre 1.19 s, blackbox CPU 0.33 s,
blackbox Vulkan fp32 0.048 s and fp16 0.033 s, Mac Studio 0.093 s, MacBook Pro 0.19-0.20 s, Mac mini 0.20-0.21 s, MacBook Air 0.38-0.41 s.

Engine step only (forward, loss and backward; no data preparation, optimizer or validation), same widths,
batch 32 and 48000 samples, from `gpu/engine_bench.cpp` on blackbox: CPU 355 ms, Vulkan fp32 53.2 ms,
Vulkan fp16 32.1 ms.

## Notes and caveats

- **ROCm 10 against ROCm 7.2 is 11.7x on the same code and data.** PyTorch on ROCm 7.2 took 8 min 55 s for the
  60 steps (458 s of training); on ROCm 10 it took 39 s. The September measurement in
  `scaling-training.md` (7.69 s/step on ROCm 7.2) agrees with the 7.2 figure, so the ROCm 7.2 numbers in that
  document describe a stack that has since been replaced on blackbox.
- **The runs are short** (60 steps). The Vulkan runs include building their pipelines in the first epoch, so
  their per-epoch times are slightly high; a long run amortizes that. Training times are printed in whole
  seconds, so the 1-2 s/epoch figures carry about 10-20% rounding error.
- **The MacBook Air was in use** (Xcode and an app build running, load average 5) while it was measured, so its
  figures are pessimistic. The other machines were idle.
- **The Mac mini** was reached as user `chewie`, was idle (load 1.6), and ran the C++ trainer binary in `~/work/pnam-mini/bin` and PyTorch from `parametric-nam` at `30ad58e`.
- **Different code versions.** Linux machines: C++ trainer at `b56c08f` (the Vulkan alignment fix), PyTorch
  trainer `parametric-nam` at `30ad58e`. The Macs: C++ trainer `33044d3` (Air) and `1948787` (Studio), PyTorch
  trainer `e7da9a7` (Air) and `343b6b1` (Studio). The Macs' builds predate the Vulkan work and the recent CPU
  work; they are what is installed there.
- **Batch size on the Vulkan trainer.** This comparison uses batch 32. A Vulkan buffer holds at most 4 GiB on the
  RX 9070 XT (RADV), and the activations of width 8 at batch 64 and 48000 samples take 7 GB; before `bd0f079` the
  driver let that through silently and training went to NaN. Now the trainer splits such a step into sub-batches
  (`538561c`). Measured on the JCM900 data, width 8, batch 64, 48000 samples, 10 steps per epoch: CPU trainer
  0.50 s/step, Vulkan fp32 0.088 s/step (5.7x), fp16 0.060 s/step (8.3x), same losses.
- **The Vulkan rows were re-measured on 2026-12-18 at `7ad7fff`** (the loss on the GPU for training and validation,
  the paired weight-gradient kernel, the mixin weight gradient inside the backward kernel, `a` not stored, batches cut
  on a second thread; they were 1.8 and 1.3 s/epoch at `b56c08f`). Two runs each: 1.2 and 1.2 s/epoch fp32, 0.9 and
  0.9 s/epoch fp16 (whole seconds are printed, so about +-0.1); losses after 3 epochs 1310.98 (fp32) and 1312.03 (fp16).
- **The MacBook Pro (M3 Max)** was measured minutes after a reboot, with macOS indexing in the background (load
  average 6-26 during the runs), so its figures are somewhat pessimistic: the C++ trainer took 4.7, 5.2, 5.3 and
  5.7 s/epoch in four runs (best shown), PyTorch MPS 13.4 and 11.7 s/epoch (best shown). It ran the current
  C++ trainer (`9ca98a3`, CPU only: the Mac has no Vulkan port yet, so "GPU" there means PyTorch on MPS) and PyTorch
  trainer `30ad58e` with torch 2.12.1. Its C++ test suite (`ctest`, 20 tests) passes; the loss after 3 epochs
  (1310.978459) matches the Linux CPU and Vulkan runs.
- **PyTorch on MPS ran with `--amp off`**; on ROCm it ran with `--amp fp16` as in the September measurement.
- Losses after 3 epochs of the C++ runs agree across devices (CPU 1310.98, Vulkan fp32 1310.98, fp16 1312.15
  training loss), as expected from the parity tests. The PyTorch trainer is a different implementation and
  its losses are not directly comparable.
- Vulkan fp16 costs about 0.1% in loss and about 0.4% in output amplitude when evaluating trained checkpoints
  (`vulkan-mlp-film-plan.md`, round 8). That is a different question from how well a model TRAINED in fp16 ends up:
  see "fp16 versus fp32 training quality" below, where the validation ESR is about 8% worse after 80 epochs.

## Historical numbers (different configuration, kept for reference)

From `scaling-training.md`, measured with PyTorch on MPS, widths 5,9, batch 38 (not comparable with the
table above): M4 Pro mini 1.326 s/step, M5 MacBook Air 2.390 s/step, M3 Max MacBook Pro 0.905 s/step. The
Mac mini rows above were measured later on the same configuration.

- **The OptiPlex 7010 rows (2026-12-19)** used a C++ trainer built from `05ac6d0` with `PNAM_NATIVE=OFF` (AVX2 and
  FMA only; the box has no Vulkan headers, so it was built on blackbox, and a `-march=native` build from there
  crashes with an illegal instruction on this CPU). The RX 6400 has 4 GB, and the table's batch of 32 at 48000
  samples needs 3811 MiB of the 3631 MiB free ("Vulkan: not enough device memory"), so the two GPU rows use
  batch 16 with 40 steps per epoch, which is the same 640 samples per epoch. The CPU row uses batch 32 x 20 like
  the rest of the table. The machine was idle, and the runs were three epochs each, so the first epoch includes
  building the pipelines. RADV, Mesa from Ubuntu 26.04.

- **The PyTorch rows on the Macs were re-measured on 2026-12-19**, all four at the same commit (`30ad58e`, a clean
  copy in `~/work/pt-bench`) and the same torch (2.12.1), MPS first and then CPU, `--amp off`, one machine at a time
  idle (load 1 to 3; the MacBook Pro had been up for 20 minutes). They replace the 2026-12-18 MPS figures (6.6, 11.7,
  40.6 and 16.9 s/epoch), which came from different commits, a loaded Air and a freshly rebooted Pro. The first epoch
  includes MPS kernel compilation. **PyTorch on the CPU is 40 to 100 times slower than the C++ CPU trainer on the same
  machine** (for example 558.7 against 2.2 s/epoch on the Studio); it is listed for completeness.

## Machines

| Name | CPU | Cores / threads | Max clock | L3 / RAM | GPU | Notes |
|---|---|---|---|---|---|---|
| blackbox | AMD Ryzen 5 9600X (Zen 5) | 6 / 12 | 5.49 GHz | 32 MB / 30 GB | Radeon RX 9070 XT, 16 GB | RADV for Vulkan; PyTorch in `~/work/torch-rocm10/venv` (ROCm 10.2.0 wheels, `torch[device-gfx1201]`), linked as `~/work/parametric-nam/.venv`; the previous ROCm 7.2 environment is kept as `.venv-rocm7.2` |
| ThinkCentre M920q | Intel Core i5-8400 (Coffee Lake) | 6 / 6 | 4.0 GHz | 9 MB / 22 GB | none | |
| Mac Studio (Mac17,15) | Apple M5 Ultra | 30: 10 Super + 20 Performance | | 96 GB (unified) | integrated | |
| MacBook Air (Mac17,3) | Apple M5 | 10: 4 Super + 6 Efficiency | | 24 GB (unified) | integrated | in use during the run |
| MacBook Pro (Mac15,10) | Apple M3 Max | 14: 10 Performance + 4 Efficiency | | 36 GB (unified) | integrated | just rebooted, indexing in the background |
| Mac mini (Mac16,11) | Apple M4 Pro | 12: 8 Performance + 4 Efficiency | | 24 GB (unified) | integrated | login `chewie` |
| OptiPlex 7000 | Intel Core i5-12500 (Alder Lake) | 6 / 12 | 4.6 GHz | 18 MB / 14 GB | Intel UHD 770 (integrated only) | no AVX-512; CPU profile in "where a step goes" |
| OptiPlex SFF Plus 7010 | Intel Core i5-12400 (Alder Lake) | 6 / 12 | 4.4 GHz | 18 MB / 14 GB | Radeon RX 6400 (Navi 24), 4 GB; Intel UHD 730 integrated | RADV; no AVX-512; also runs other jobs |

The C++ trainer used all hardware threads on each machine (`--threads` default; the ThinkCentre run passed 6).

## Reproducing

```
# C++ trainer (CPU, or --device vulkan [--gpu-precision fp16] on a build with -DPNAM_GPU=ON)
pnam-train --dataset klon_ds --output out.param.nam --widths 4,8 --batch-size 32 --crop-len 48000 \
    --epochs 3 --steps-per-epoch 20 --seed 1
# PyTorch
python param_train.py --dataset klon_ds --output out.param.nam --widths 4,8 --batch-size 32 --crop-len 48000 \
    --epochs 3 --steps-per-epoch 20 --seed 1 --device cuda --amp fp16 --no-cycle-checkpoints   # ROCm
python param_train.py ... --device mps --amp off --no-cycle-checkpoints                           # Mac
```

PyTorch for ROCm 10 on the RX 9070 XT (gfx1201), in a new virtual environment:

```
python3 -m venv venv
venv/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple \
    "torch[device-gfx1201]==2.15.0+rocm10.2.0" numpy scipy soundfile
```

The wheels carry their own ROCm libraries, so no system ROCm change is needed.

## Vulkan on the Mac (MacBook Pro, M3 Max)

The Vulkan trainer runs on macOS through either MoltenVK (Vulkan on Metal, Apache-2.0) or KosmicKrisp (Mesa's
conformant Vulkan 1.4 driver on Metal 4, in the LunarG Vulkan SDK; macOS 26 and Apple silicon needed). Neither ships
with the trainer: the user installs the Vulkan loader plus one driver (`brew install molten-vk vulkan-loader`, or the
LunarG SDK). With both installed the trainer picks MoltenVK; to use KosmicKrisp, point the loader at it with
`VK_ICD_FILENAMES=$HOME/VulkanSDK/macOS/share/vulkan/icd.d/libkosmickrisp_icd.json`. Both pass the full GPU test set (CPU engine
comparison, fp16, batch, multi-step), checked 2026-12-18 on a clean checkout of commit `79e64eb`.

**Which driver at widths 3 to 8?** Neither wins everywhere, and the gap is small. Engine step, B=32 x 48000, best of
three interleaved runs (the CPU engine takes 278 ms at width 8; the RX 9070 XT 43 ms fp32 at width 8):

| Width | MoltenVK fp32 | KosmicKrisp fp32 | MoltenVK fp16 | KosmicKrisp fp16 |
|---:|---:|---:|---:|---:|
| 3 | 34.3 ms | **32.9 ms** | 34.5 ms | **32.8 ms** |
| 4 | 42.5 ms | 42.1 ms | 33.6 ms | **29.3 ms** |
| 6 | 63.0 ms | 63.9 ms | 52.3 ms | **48.5 ms** |
| 8 | **92.5 ms** | 100.3 ms | 79.3 ms | 79.9 ms |

Bold marks a difference of more than 2%. KosmicKrisp is 5 to 13% faster in fp16 at widths 3, 4 and 6, and 4% faster
in fp32 at width 3; MoltenVK is 8% faster in fp32 at width 8; the other four cells are within 2%. At width 3 fp16 gives
no gain over fp32. In the klon runs above (widths 4,8; epochs 2 and 3, which leave out the start-up cost) the
steady state is 2.85 s/epoch on MoltenVK against 2.95 on KosmicKrisp in fp32, and 2.50 against 2.40 in fp16; the table
reports epoch 1. MoltenVK is the default because the speeds are within a few percent and it runs on more Macs and macOS
versions (KosmicKrisp needs macOS 26 and Apple silicon) and needed no compiler workaround; the cost is at most 13%,
in fp16 at width 4.

Findings: `conv_film_fwd` used to take 1.7x as long on MoltenVK (step 159 ms at width 8, in both precisions). The FiLM
epilogue is `precise`, and `precise` propagates backwards through everything that feeds it, so the whole convolution
lost fused multiply-adds. Passing the accumulator through an out parameter stops the propagation (commit `79e64eb`),
which brought MoltenVK to 92.5 ms and let it gain from fp16 as KosmicKrisp does. KosmicKrisp does not unroll loops over
specialization constants, so `conv_film_fwd` ships a copy per width (20% faster there; no effect on MoltenVK). A
prefetch in the weight-gradient kernel gave about 2.5% on MoltenVK fp32 but made the RX 9070 XT 2 to 4.5% slower, so
it was left out. Tried without effect: weights in workgroup memory (slower), vector loads of the activations and
weights, `[[unroll]]`.


## fp16 versus fp32 training quality (blackbox, RX 9070 XT, 2026-12-18)

Question: does training in `--gpu-precision fp16` end up as good as fp32? Recipe: JCM900 data (343 combinations), width 8,
`--cond-hidden 8`, batch 64 x 48000, 100 steps per epoch, exponential learning-rate decay 1e-3 to 1e-5, 80 epochs, seeds 1-5,
`--val-passes 2`. Best validation ESR per run (lower is better). Training is not deterministic, so the same seed does not
give the same trajectory and pairs by seed are only approximate.

| Seed | fp32 | fp16 | fp16 64 ep, then fp32 16 ep | fp32 16 ep, then fp16 64 ep |
|---:|---:|---:|---:|---:|
| 1 | 0.0684 | 0.0753 | 0.0751 | 0.0678 |
| 2 | 0.0522 | 0.0575 | 0.0572 | 0.0522 |
| 3 | 0.0509 | 0.0550 | 0.0547 | 0.0505 |
| 4 | 0.0476 | 0.0532 | 0.0531 | 0.0474 |
| 5 | 0.0746 | 0.0770 | 0.0769 | 0.0735 |
| **Mean** | **0.0587** | **0.0636** | **0.0634** | **0.0583** |

Time per 80-epoch run: fp32 546 s, fp16 333 s (1.64x faster), fp32-then-fp16 about 378 s.

Findings:

- **fp16 was worse on all 5 seeds**, by 0.002-0.007 (mean +0.0048, about 8%). The spread between seeds (sd about 0.012) is
  2.5 times that gap, so a single run cannot tell the two apart; only the consistent sign across seeds does.
- **The loss happens in the first epochs.** An fp16 run that finishes with 16 epochs of fp32 scores the same as pure fp16
  (within 0.0003 on every seed). A run that starts with 16 epochs of fp32 and then switches to fp16 matches pure fp32 on
  every seed (within 0.0006). The early phase has the highest learning rate and the largest gradients.
- **Not built:** a mid-run precision switch. It would need the engine to be rebuilt at the switch, and the extra
  complexity is not wanted. The `--resume` path does carry the epoch and learning-rate schedule across a precision change,
  which is how these runs were done.
- **Caveat: 80 epochs is undertrained** for this recipe, so a 300-epoch comparison followed (below).

### 300 epochs (blackbox, RX 9070 XT, 2026-12-18)

Same data and settings, 300 epochs, 100 steps per epoch, exponential decay 1e-3 to 1e-5 over the whole run, seeds 1-3,
`--val-passes 2`. Best validation ESR per run:

| Seed | fp32 | fp16 |
|---:|---:|---:|
| 1 | 0.03005 | 0.03143 |
| 2 | 0.02812 | 0.02246 |
| 3 | 0.02397 | 0.02560 |
| **Mean** | **0.0274** | **0.0265** |

Time per run: fp32 about 0.57 h, fp16 about 0.35 h (1.6x faster).

- **No systematic gap at 300 epochs.** fp16 is worse on seed 1 (by 5%) and better on seeds 2 and 3, and the spread between
  seeds (0.0240-0.0300 in fp32) is as large as the difference between the precisions. The 8% fp16 penalty seen at 80
  epochs did not show up here, so it came from the short schedule, or from the extra weight the early epochs carry in it.
  Three seeds cannot rule out a gap of a few percent.
- Seed 3's fp32 run was lost once at epoch 135 when the GPU dropped off the PCIe bus (kernel `device lost from bus`, 20:28);
  it was run again after a reboot with the same binary and shaders.
- **Choice for a long final run:** the Dumble 124 run (2500 epochs) uses fp32, for caution: it costs about 1.6x the time
  and the 300-epoch data does not show fp16 to be worse, but it does not show it to be equal either.

## Static A2 models: `pnam-train --static` against `nam-cpu-trainer` (ThinkCentre M920q, i5-8400, 2026-12-19)

Question: for a static (one setting) NAM A2 model, lite (3 channels) plus full (8 channels), is it worth using Mike
Oliphant's [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer) 0.2.0 (GPL-3.0; static A2 only, on `cpugrad`,
MIT) instead of our own `--static` mode? Capture: one OS-2 setting (Drive, Color, Tone and Level at 0.5), 217 s, 48 kHz mono.
Both ran on 6 threads, widths 3 and 8 packed in one file, one pass over the audio per epoch.

Speed, seconds per epoch in steady state (15 epochs; an epoch of ours covers about 11% more audio):

| | `pnam-train --static` | `nam-cpu-trainer` |
|---|---:|---:|
| width 3 alone | 4.45 | 5.1 |
| width 8 alone | 11.65 | 16.2 |
| lite + full packed | **13.7** (both widths in one pass) | 21.3 (one size after the other) |
| 15 epochs, packed, wall time | 207 s | 326 s |

Quality: the two report validation ESR on different audio (ours on eight pieces spread over the recording, theirs on the last
9 s) and with different learning-rate schedules, so those figures cannot be compared. Instead both were trained for 60
epochs on the first 190 s only (theirs with `--lr-decay 0.926`, so that its rate also ends near zero in 60 epochs), and
all four models were played back through the same renderer (`pnam-render`) over the whole capture. ESR, lower is better:

| Region | Width | `pnam-train --static` | `nam-cpu-trainer` |
|---|---:|---:|---:|
| trained on (60-190 s) | 3 | **0.0060** | 0.0129 |
| trained on (60-190 s) | 8 | **0.0025** | 0.0042 |
| held out, normal level (190-198 s) | 3 | **0.0153** | 0.0330 |
| held out, normal level (190-198 s) | 8 | **0.0067** | 0.0092 |
| held out, hot (198-217 s) | 3 | **0.0810** | 0.1202 |
| held out, hot (198-217 s) | 8 | 0.0471 | **0.0390** |

Wall time for the 60 epochs on 190 s: 715 s against 989 s.

- **Ours is faster and fits at least as well**, except at width 8 on the hot section. That section is the end of the sized
  excitation: the input has an RMS of 0.59 and peaks of 1.13, a level the first 190 s hardly reach, so it measures how a
  model extrapolates beyond the level range it was trained on.
- **Caveats:** one capture, one seed per trainer, one budget (60 epochs), and the scorer is our own renderer (the two
  models' own reports are in `q_ours.log` and `q_theirs.log` in the run directory). Their default settings are tuned for
  1000 epochs, so a longer run is where they would be at their best, and it was not tried. The GPU paths were not compared.
- **Conclusion:** no reason to adopt it for speed or quality. It is GPL-3.0 where this project is MIT, so it could be used
  as a separate program but not linked in. What it has that ours does not: `--init` from an existing model for static runs,
  a trailing impulse response, a `fasttanh` activation and a zippering test (`nam-eval`).

## CPU trainer: where a step goes (OptiPlex 7000, i5-12500, 2026-12-18)

`PNAM_PROFILE=1` printed zeros on x86 builds because only the interleaved (ARM) tier had the per-layer timers; the planar
tier now has them (trainer commit `e4922b4`). One run, batch 64 x 48000, width 8, 12 steps at about 0.89 s per step (the
9600X on blackbox takes 0.50 s). Times are summed over the 12 hardware threads, so compare shares.

| Phase | Share |
|---|---:|
| forward conv | 33.0% |
| backward conv | 29.8% |
| forward mixin | 12.2% |
| backward film | 12.3% |
| forward film | 7.1% |
| backward mixin | 5.6% |

- Both machines build with `PNAM_AVX512=OFF`, so both run 8-wide AVX2 kernels; the speed difference is the chip, not the
  instruction set.
- **Large-dilation layers read more input.** The forward conv in the layers with dilation 239 (layers 6, 13, 22) takes
  3.4 s against 1.45 s for ordinary layers; dilation 101 takes 2.3 s, dilation 41 about 1.6 s. The extra time follows
  (chunk + padding) / chunk (1.2x, 1.5x, 2.2x). Rounding dilations to multiples of 16 changed nothing (so it is not
  misaligned loads) and a smaller chunk made it worse (so it is not the window failing to fit in L1): each chunk
  re-reads the previous chunk's overlap, and 22 other layers have evicted it from L2.
- **Prefetching each layer's window into L2** cut the summed forward-conv time by 10% but left the wall-clock step
  unchanged (10.64 s against 10.65 s for the 12 steps), so it was not kept. Removing the overlap re-read would need a
  restructure and is worth at most about 6% of the summed layer time.
- Larger targets not yet examined: the K=15 layers (14 and 15), whose backward conv costs about twice a K=6 layer, and the
  mixin forward (12%), which is large for a 1x1 convolution plus a residual add.
