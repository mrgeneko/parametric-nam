# Plan: run the release gates' model inference on the GPU (Vulkan, MoltenVK, KosmicKrisp)

Status: plan, nothing built. Written 2026-12-22; reviewed and corrected 2026-12-23 (memory, sample count, positive controls, DC blocker, tiers, units).

## Scope

Offline batch inference only: the stability scan, the strict gate and the other scans that push thousands of knob corners through a
model and keep each window's peak. Real-time playback stays on NeuralAmpModelerCore's CPU kernels: a GPU dispatch per 64-512 sample
block costs more than the block's compute, and the network is sequential layer by layer.

## Why

A release runs the same grid through the model several times. Measured on the Dumble r3 bundle (477 corners x 2 clips x 44 s,
2.0 billion samples: 477 x 2 x 44 x 48,000. An earlier draft said 1.8 billion, which does not follow from these figures):

| engine | per core | whole strict gate |
|---|---|---|
| PyTorch (CPU) | 0.34 M samples/s | 15 min on the Studio, 90 core-minutes on the ThinkCentre |
| NeuralAmpModelerCore `render_parametric` | 0.40 M samples/s | about the same, 1.2x better per core |

Training throughput on the RX 9070 XT was about 3e7 samples/s through forward, backward and optimizer (Orange: 451 epochs x 210
steps x 64 x 48000 samples in 9,590 s). A forward-only pass should be about 3-5 times that (backward is about twice the forward, and the training figure includes the loss and
optimizer). Estimate, not a measurement: 6e7 to 1e8 samples/s would put the Dumble strict gate at 20 to 35 seconds of compute.
On the Macs the Klon width-6 run gives about 2e7 samples/s for training (0.155 s per 3.07 M-sample step on the M3 Max), so
the same estimate applies there. The CPU gates run at about 2e6 samples/s overall on the Studio, so the compute gain is about 30-50x.
End to end the gain is smaller (expect 8-15x): clip loading, Python overhead and the confirmation renders do not shrink.

## What the trainer already has

- `Engine::gpuForward` / `gpuForwardAll` (`src/engine.h`): forward of B examples of N samples, each with its own knob vector, in
  chunks of 16 examples; `gpuForwardAll` does every tier in one submission.
- `readNam` (`src/export.h`): loads a published `.param.nam`, so a gate can scan the exact file that ships.
- The Vulkan tier runs on the RX 9070 XT (RADV) and on the Macs through MoltenVK or KosmicKrisp (`PNAM_GPU_SHADERS`).

## Design

0. **Inference-mode forward.** `gpuForward` is the training forward, which keeps every layer's activations for the backward pass.
   `--scan` needs a forward that keeps none: two ping-pong buffers plus the skip accumulator. That cuts memory by about 10x, allows
   much larger chunks, and lets a 4 GB card (the OptiPlex 7010's RX 6400, which fits only batch 16 for training) run gates.

1. **`pnam-train --scan`** (forward only, no dataset, no optimizer):
   `pnam-train --scan MODEL.param.nam --clip CLIP.wav --corners CORNERS.csv --chunk-s 5 --context-samples N --out PEAKS.npy`.
   The clip arrives already high-passed and scaled (the Python side keeps `_preprocess`, so the level logic stays in one place).
   Examples are (corner, window) pairs. Output: per tier, a corners x windows matrix of raw output peaks, the same shape as
   `scan_film_runaway.py --peaks-out`. Non-finite output is written as infinity.
2. **Context, so windows match a continuous render.** Each example is its window plus the preceding receptive field
   (`RECEPTIVE_FIELD_SAMPLES`, about 6,300 samples, 131.9 ms); the context's output is discarded (the network has no recurrence, so this is exact apart from the zero padding at the very start of a clip, which a continuous render has too). The window then sees the state a
   continuous render would carry, which the PyTorch gate's zero-state windows did not give.
3. **Product-path differences**, measured in phase 0 and, if needed, applied after the forward pass: the core's ~20 Hz DC blocker
   (peak 0.719 against 0.745 for PyTorch on the Dumble's worst corner) and its knob smoothing (already absent after a lead-in).
   The blocker matters most exactly where the failures live: low-frequency runaway (the 5150 case) is a 30-65 Hz oscillation. Its memory
   is short (about 8 ms at 20 Hz), so the 132 ms of context covers it, but it must be run over context plus window, with the context's
   output then discarded, not over the window alone.
   **Units:** peaks are raw model output, before the exported loudness scaling, the same as `scan_film_runaway.py --peaks-out`. Check
   `strict_gate.py`'s ceiling comparison against this before phase 2.
   **Tiers:** a multi-tier container (`merge_tiers.py`) selects a tier from the knob values via its breakpoints. The scan writes one
   matrix per tier; the Python side must apply the same selection per corner, or compare against the whole container's verdict, never
   a single tier's.
4. **Python side:** a `gpu` engine beside `core` and `torch` in `core_infer.py` / `--engine`. The peak-reuse fingerprint already
   records the engine, so a stability scan and a strict gate share peaks only when they ran on the same one.
5. **Screen on the GPU, confirm on the core.** The core is what plays, the GPU is what is fast. Any window above a fraction of the
   ceiling (set from the phase 0 parity error, e.g. 0.8 x ceiling) is re-rendered with `render_parametric`, continuously, and the
   verdict comes from that. A clean release then costs one GPU pass; a marginal one costs a few core renders.

## Phases

| # | Work | Done when |
|---|---|---|
| 0 | Parity study: GPU forward against PyTorch and `render_parametric` on Dumble r3, Orange and Joyo ft1 (window peaks, fp32 and fp16, with and without context). Add the 5150 arm A model (a known 14.65 V runaway at 30-65 Hz) and Joyo ft1 (one flagged window) as POSITIVE controls: the GPU must flag what the core flags, not only agree on clean models | max relative peak error known per bundle; choice of confirm threshold; every known runaway is flagged |
| 1 | `--scan` in `pnam-train`, with ctest cases: parity with the CPU tier on the fixtures, a deliberately blown-up model gives infinity | ctest green on Linux Vulkan and on a Mac (done on Linux Vulkan and Mac CPU; Mac Vulkan not run) |
| 2 | `gpu` engine in the pipeline, `--engine auto` order: gpu, core, torch; screen-and-confirm; tests with a stand-in binary as for the core | release gates agree with the core verdict on the three bundles |
| 3 | Same engine for `level_gate.py` and `acm_stability.py`'s model scans | |
| 4 | Benchmarks recorded in `docs/performance-comparison.md`: strict gate time per bundle on blackbox, Studio, MacBook Pro | target: under 2 minutes each |

### Phase 0 results (2026-12-23, blackbox RX 9070 XT, `pnam-render --device vulkan`, fp32)

Harness: `pnam-render` with `--device cpu|vulkan` (uncommitted change to the trainer's `tools/render.cpp`) on the 44 s
`reference/film_runaway_reference.wav`, against `render_parametric` (the NAM core).

| Comparison | Result |
|---|---|
| Vulkan against the trainer's CPU engine, Klon w6 and Dumble | ESR 2e-13 and 5e-13, largest sample difference 3e-6 |
| Vulkan against CPU on the Joyo fine-tune runaway corner (Drive/Voice/Level 1, Mids/Bass/Treble 0.1) at 3, 4.5 and 6 V input | peaks 7.36, 4,813 and 70,890 V, identical on both; ESR 7e-12, 7e-10, 6e-11 |
| Vulkan against CPU on 5150 arm A, 30/45/65 Hz tones at 6 V, several corners | ESR 1e-13 to 5e-11; peaks identical to 6 digits (a 14.65 V runaway corner was not reproduced, the exact knob setting is unrecorded, but the 2.9 V growth at 45 Hz matched) |
| The trainer's CPU engine against `render_parametric`, Klon w6 and Dumble | ESR 0.04-0.06 raw, but **1.6e-6 once the CPU output goes through a 20 Hz DC blocker**. The core's output has zero mean and zero in its first 0.5 s; nothing else differs |
| Same, Joyo at 4.5 and 6 V | ESR 2e-3 and 1e-3 raw (DC blocker; peaks within 1.5%) |

So the GPU forward is the CPU forward to float32 rounding, and the core's difference is the 20 Hz DC blocker. A confirm threshold
of 1% on the peak is far looser than the observed difference (peaks equal to 6 digits); the screen does not need a margin below the ceiling for GPU error.

**Runaway corners, 120 ms hard-gated bursts, PyTorch as the fourth reference (2.918 V trained peak):** GPU, the trainer's CPU engine
and PyTorch agree to 6-7 significant digits in every case. Dumble r3, 80 Hz, 1.25x, cosine start: 5,239.735 V on all three, 4,791.8 V
on the core. Dumble 80 Hz at 1.5x: 17,987.6 against 16,479.6 on the core. Orange 127 Hz at 1.25x sine: 36.626 V against 36.374 V on the core.
Whether a window runs away agrees in every case; the magnitude is within 0.7-8% of the core. On non-runaway bursts the core differs by
ESR 2-6e-2 (not diagnosed; long clips agree to 1.6e-6 after the blocker), so the screen-and-confirm threshold must allow for that.

**fp16: dropped.** There is no half inference path (the half mode covers training steps only; validation is float32), and fp16 would
overflow at about 65,504 V, so a runaway would read as infinity. Build it only if the phase 4 throughput measurement shows a need.

### Phase 1 (2026-12-23): `pnam-train --scan`, implemented

`src/scan.{h,cpp}`, `Engine::renderMany` (every corner x block batched into one GPU submission series), options `--scan --clip --corners --out
--chunk-s --no-dc-block`. Output `PEAKS.npy`, float32 `[tiers, corners, windows]`, raw model output after the 20 Hz DC blocker
(`--no-dc-block` skips it), non-finite output = +inf for its window and every later one. ctest group `scan` (136 checks: npy format,
`renderMany` equals `render`, peaks equal an independent blocker, NaN gives inf, bad corner files refused, Vulkan equals CPU where a device
exists) passes on Linux Vulkan (blackbox) and on the Mac mini CPU build. On the Dumble r3 (60 corners x 8 windows of the 44 s reference):
Vulkan against CPU max difference 1.2e-5 V, scan against the core 6e-3 V absolute (only on a 0.009 V window; every window above 0.01 V agrees
to 1e-4 relative or better), 9.1 s on the GPU, 12.1 s on 12 CPU threads, 4.4 s for the core at 12 workers. A scan on the RX 9070 XT is therefore
not faster than the core on this machine; the benefit is on weak CPUs, as estimated. Not yet run on a Mac Vulkan device. Not committed.

Throughput on 42.2 million samples (20 copies of the reference), Joyo ft1 width 8, whole clip, one corner:

| Engine | Time | Samples/s |
|---|---|---|
| `render_parametric`, one process | 63.2 s | 0.67 M |
| `pnam-render` CPU, 12 threads | 6.4 s | 6.6 M |
| `pnam-render` Vulkan (includes 0.3 s start-up) | 2.1 s | 20 M (24 M without start-up) |

That is 30x one core-engine process and about 3x the whole 12-core machine running the trainer's own CPU engine. The gate runs
`render_parametric` a few corners at a time, so against 4 workers expect roughly 7x, against 12 workers about 2.5x; a forward-only
kernel without the training layout's activation storage, and several corners per dispatch, should raise the GPU figure, but that is not measured.
The earlier "30-50x compute" estimate holds only against a single core process; the end-to-end gain stays near the 8-15x estimate at best.

## Risks and open decisions

- **Memory:** with the training forward, an example of 5 s plus context at 8 channels and 23 layers is about 180 MB of stored activations
  (one tensor per layer; more with FiLM), 16 per chunk is about 3 GB or more. The inference-mode forward (design step 0) needs only a few
  buffers of about 8 MB each per example. Use shorter windows with context (1 s) if a card's budget is tight.
- **Chaotic corners:** a window where tiny numerical differences decide between clean and runaway can differ between the GPU and the
  core. The screen threshold covers peaks near the ceiling, not a divergence like that, which is why the positive controls are in phase 0.
- **fp16** is faster but its peaks differ more; allow it only if phase 0 shows the confirm threshold still covers the error.
- **Machines without a Vulkan device** (the ThinkCentre, the OptiPlexes) keep the core engine. `--engine auto` falls back with a note.
- **Decision:** may the GPU result alone pass a release, or only screen for the core? This plan assumes screen-only, because the
  core is the product.
- **Shaders:** `PNAM_GPU_SHADERS` must be found on every machine that runs gates; `setup.sh` already locates `pnam-train`.
