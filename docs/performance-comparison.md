# Training performance comparison

Measured 2026-12-18. One configuration on every machine, so the numbers can be set side by side:
the real klon dataset (`klon_ds`, 36 combinations), `--widths 4,8`, `--batch-size 32`, `--crop-len 48000`,
`--epochs 3 --steps-per-epoch 20 --seed 1` (60 steps, three validation passes). Each trainer prints its own
time per epoch (20 steps plus the validation pass); that is the figure compared here. **PyTorch on ROCm 10
is the 1x reference.**

## Results (time per epoch, 20 steps + validation)

| Trainer | Machine | s/epoch | Speed vs PyTorch ROCm 10 |
|---|---|---:|---:|
| PyTorch, ROCm 10.2 (torch 2.15), fp16 | blackbox, RX 9070 XT | 13.0 | **1.0x** |
| PyTorch, ROCm 7.2 (torch 2.12), fp16 | blackbox, RX 9070 XT | 152.6 | 0.085x |
| C++ CPU trainer | ThinkCentre M920q, Core i5-8400 (6c/6t) | 25.8 | 0.50x |
| C++ CPU trainer | blackbox, Ryzen 5 9600X (6c/12t) | 7.6 | 1.7x |
| **C++ trainer, Vulkan fp32** | blackbox, RX 9070 XT | 1.2 | 11x |
| **C++ trainer, Vulkan `--gpu-precision fp16`** | blackbox, RX 9070 XT | 0.9 | 14x |
| C++ CPU trainer | Mac Studio, M5 Ultra (30 cores) | 2.2 | 5.9x |
| PyTorch, MPS (torch 2.12) | Mac Studio, M5 Ultra | 6.6 | 2.0x |
| C++ CPU trainer | MacBook Pro, M3 Max (14 cores) | 4.7 | 2.8x |
| PyTorch, MPS (torch 2.12) | MacBook Pro, M3 Max | 11.7 | 1.1x |
| **C++ trainer, Vulkan fp32, KosmicKrisp** | MacBook Pro, M3 Max | 3.3 | 3.9x |
| **C++ trainer, Vulkan `--gpu-precision fp16`, KosmicKrisp** | MacBook Pro, M3 Max | 2.8 | 4.6x |
| C++ trainer, Vulkan (either precision), MoltenVK | MacBook Pro, M3 Max | 5.0 | 2.6x |
| C++ CPU trainer | MacBook Air, M5 (10 cores) | 8.7 | 1.5x |
| PyTorch, MPS (torch 2.12) | MacBook Air, M5 | 40.6 | 0.32x |
| C++ CPU trainer | Mac mini, M4 Pro (12 cores) | 4.6 | 2.8x |
| PyTorch, MPS (torch 2.12) | Mac mini, M4 Pro | 16.9 | 0.77x |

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
- Vulkan fp16 costs about 0.1% in loss and about 0.4% in output amplitude on trained checkpoints; see
  `vulkan-mlp-film-plan.md`, round 8.

## Historical numbers (different configuration, kept for reference)

From `scaling-training.md`, measured with PyTorch on MPS, widths 5,9, batch 38 (not comparable with the
table above): M4 Pro mini 1.326 s/step, M5 MacBook Air 2.390 s/step, M3 Max MacBook Pro 0.905 s/step. The
Mac mini rows above were measured later on the same configuration.

## Machines

| Name | CPU | Cores / threads | Max clock | L3 / RAM | GPU | Notes |
|---|---|---|---|---|---|---|
| blackbox | AMD Ryzen 5 9600X (Zen 5) | 6 / 12 | 5.49 GHz | 32 MB / 30 GB | Radeon RX 9070 XT, 16 GB | RADV for Vulkan; PyTorch in `~/work/torch-rocm10/venv` (ROCm 10.2.0 wheels, `torch[device-gfx1201]`), linked as `~/work/parametric-nam/.venv`; the previous ROCm 7.2 environment is kept as `.venv-rocm7.2` |
| ThinkCentre M920q | Intel Core i5-8400 (Coffee Lake) | 6 / 6 | 4.0 GHz | 9 MB / 22 GB | none | |
| Mac Studio (Mac17,15) | Apple M5 Ultra | 30: 10 Super + 20 Performance | | 96 GB (unified) | integrated | |
| MacBook Air (Mac17,3) | Apple M5 | 10: 4 Super + 6 Efficiency | | 24 GB (unified) | integrated | in use during the run |
| MacBook Pro (Mac15,10) | Apple M3 Max | 14: 10 Performance + 4 Efficiency | | 36 GB (unified) | integrated | just rebooted, indexing in the background |
| Mac mini (Mac16,11) | Apple M4 Pro | 12: 8 Performance + 4 Efficiency | | 24 GB (unified) | integrated | login `chewie` |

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
LunarG SDK). With both installed the trainer picks KosmicKrisp. Both pass the full GPU test set (CPU engine
comparison, fp16, batch, multi-step) after one KosmicKrisp compiler bug was worked around in `conv_film_fwd`.

Engine step, width 8, B=32 x 48000 (the CPU engine takes 278 ms; the RX 9070 XT 43 ms fp32):

| Driver | fp32 | fp16 |
|---|---:|---:|
| MoltenVK | 159 ms | 160 ms |
| KosmicKrisp | 104 ms | 83 ms |

The klon rows above use `--steps-per-epoch 20`, widths 4,8, batch 32 x 48000; the CPU trainer took 5.4 s/epoch in that
same run (4.7 in the table). Findings: MoltenVK gains nothing from fp16; KosmicKrisp does. KosmicKrisp does not unroll
loops over specialization constants, so `conv_film_fwd` ships a copy per width (20% faster there; no effect on
MoltenVK). `conv_film_fwd` is about half the step on MoltenVK (68 of ~139 ms by timestamps) and runs at roughly 10% of
the GPU's arithmetic peak even with every load removed; the cause is not found. Tried without effect: weights in
workgroup memory (slower), vector loads of the activations and weights, `[[unroll]]`.
