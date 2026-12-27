# GPU circuit simulation for dataset generation: feasibility test and implementation plan

Status: proposal, 2026-12-26. Nothing here is built. The first deliverable is the feasibility test (phase 0); phases 1-3
are not scheduled until phase 0 reports.

## 1. Why

Dataset generation is the slowest step in the pipeline that a GPU could in principle speed up. It renders one circuit
simulation per knob combination with the ACM renderer, which runs on the CPU. The Dumble OD124 set (530 combinations,
322 s excitation) took about an hour on the Studio's 30 workers. Larger grids (the fleet proposal's 648-combination
full-amp set took 13 hours across four machines) make the cost matter. Training already runs on the GPU; generation
is the remaining CPU-bound step.

## 2. What exists today (measured, not estimated)

- **Renderer:** the ACM engine, `core/src/engine.cpp` (4,183 lines), `engine.hpp` (789), `circuit.cpp` (1,643),
  `spice.cpp` (2,069), with sparse LU (`sparse_lu.cpp`, `tail_lu.cpp`), device models in `tube_models.hpp`,
  `tube_table.hpp`, `switch_fold.cpp`, and the switch/op-amp/transformer stamps in `engine.cpp`.
- **Time stepping is serial.** Each sample depends on the state of the previous one (BDF2 or trapezoidal companion).
  One render is 322 s x 48 kHz x oversample 3 = about 46 million solver steps, each with a Newton iteration.
- **Precision is double.** No single-precision mode exists in the engine.
- **Generated kernels exist.** `nk_emit.cpp` and `nk_kernel.hpp` generate per-circuit Newton code (`ACM_GENERATED_NEWTON`).
  This is the nearest thing to a GPU-friendly form already in the codebase, and the first place to look for reuse.
- **Parallelism available today:** one process per combination, across worker threads and machines. No GPU path.
- **The trainer already uses Vulkan compute** (`pnam-train --device vulkan`, `gpu/vk_util.h`), so a Vulkan
  compute path is known to work on the RX 9070 XT, the RX 6400 and the MacBook Pro (MoltenVK/KosmicKrisp).

## 3. The core question

Within one render there is almost no parallelism to exploit: the system has tens to hundreds of unknowns and the
time steps are serial. A GPU would sit idle inside one render.

The parallelism is **across combinations**. Each combination is an independent simulation, so one GPU thread (or
one lane of a SIMD group) can run one combination, and a batch of 256-1024 combinations can run together. That is the
only shape in which a GPU could be faster than the current CPU path, and the feasibility test has to show it.

Two facts decide whether it is worth doing:

1. **Accuracy in single precision.** The CPU renderer is double. A single-precision batched solver accumulates error
   over 46 million steps. The test must show that the dataset's error (the ESR the model is trained against) stays
   far below the model's own error. Success threshold below.
2. **Precision on the hardware we have.** Apple GPUs have no double-precision units, so the Studio cannot run a
   double-precision kernel at all. Consumer AMD cards (RX 9070 XT, RX 6400) run double precision at a small fraction of
   single-precision speed. A single-precision design is therefore required for any of our machines, and it must pass
   the accuracy test above.

## 4. Phase 0: feasibility test (do this first)

**Question:** can a batched single-precision solver reproduce the CPU renderer's output closely enough, and run
faster per combination than the CPU, on one device model of one circuit?

**Scope, deliberately narrow:**
- Circuit: the Dumble OD124 full ACM circuit (`Dumble Overdrive Special 124 Full (sag ac).acmod`), because it is the
  current blocker and has a complete dataset to compare against.
- Device models: start with the subset the circuit's solve actually spends time in. First step is a profile of
  the CPU renderer on that circuit (which device stamps and which linear solves dominate). Only those are ported.
- Integration: fixed-step, the same oversample and companion formula as the CPU path, no switch or knob changes
  mid-render beyond what the dataset already does.

**Work items:**
1. Profile the CPU renderer on 10 s of the excitation for 8 combinations (perf or the built-in trace). Record the time share per device and per linear solve. (Half a day.)
2. Write a standalone CPU reference harness in single precision (same code path, `float` instead of `double`) and
   measure its error against the double CPU output on the 8 combinations. This isolates the precision cost without
   any GPU code. **Go/no-go gate 1** (below).
3. Port the dominant stamp(s) and the linear solve to a batched Vulkan compute shader: one invocation per combination,
   state in storage buffers, knobs as per-lane inputs. Run 256 combinations in one dispatch.
4. Compare against the CPU double output for the same 256 combinations: maximum absolute error, RMS error, and ESR of
   the GPU output against the CPU output. Time both on the same machine (blackbox first; it has the RX 9070 XT).
   **Go/no-go gate 2** (below).

**Success criteria (all required):**

| Gate | Criterion | If it fails |
|---|---|---|
| 1. Precision | Single-precision CPU reference: ESR against the double output below 1e-4 on all 8 combinations, and the worst window peak within 0.1% | Stop. Double precision is required; the GPU route needs a different precision design (mixed precision on the linear solve only) or is dropped |
| 2. Accuracy on GPU | GPU output: ESR against the CPU double output below 1e-4 for all 256 combinations; no combination diverges | Investigate the batched solver (divergence handling, per-lane step control) once; if still failing, stop |
| 3. Speed | GPU wall time per combination at 256 lanes at least 4x faster than the CPU renderer per combination on the same machine (wall time of the whole batch divided by batch size, against one CPU worker) | Stop. The CPU path with more workers is the answer |

ESR thresholds are chosen so that the dataset error stays an order of magnitude below the best model error seen on
this circuit (about 0.018 for the Dumble OD124 full model). Revisit if a different circuit is used.

**Deliverables:** a short report (`docs/gpu-circuit-simulation-feasibility.md`) with the profile, the three gate
results, the measured speeds, and a go/no-go recommendation. Scratch code stays out of the trainer repo until
phase 1 is approved.

### 4.1 Phase 0 results so far (2026-12-26, Mac Studio, scratch only)

- **Profile (step 1):** 10 s of the Dumble excitation, 1.44 M Newton solves. About 45% of active CPU time is the
  linear solves (factor, solve, substitutions), about 43% the Newton and device code, about 8% history bookkeeping.
- **Full single-precision engine (step 2, first attempt):** not completed. Converting every solver module to `float`
  produced compile errors across the parser and public interfaces (78 at the last count). Abandoned in favour of the
  proxy below. Scratch copy: `~/work/gpu-feas/aud7_f32`.
- **Rounding proxy (option 2):** the double-precision engine with its state (`x_`) rounded to `float` at every
  residual evaluation and its element history rounded to `float` at every committed step, enabled by
  `ACM_ROUND_F32=1`. Scratch copy: `~/work/gpu-feas/aud7_round`. The matrix, the factorisation and the residual
  arithmetic stay double, so this is an optimistic bound on single-precision error.
  - 10 s window: ESR 5.95e-6 against the double render, peak difference 3.1e-5.
  - Full 322 s excitation (Volume 0.55, Master 0.6, Level 0.55, FETTrim 0.55): ESR 1.96e-6, worst peak difference
    1.3e-4 on a peak of 3.76 (0.0035%), worst single-sample difference 0.075.
  - Gate 1 (ESR below 1e-4, peak within 0.1%) passes on the proxy with a wide margin, but the proxy does not test
    the matrix precision that a GPU kernel would also use. That is the next thing to test.
  - Speed: the proxy runs at the same speed as the double engine (it is still double arithmetic), so it says
    nothing about gate 3.
- **GPU toy test (2026-12-26, OptiPlex 7010, RX 6400 under RADV):** a batched single-precision backward-Euler Newton
  solve, one lane per combination, serial over samples, of a diode clipper (resistor, capacitor and diode to ground).
  256 lanes of 4800 samples, against the double-precision CPU reference (one thread).
  - Accuracy: ESR float against double, median 3.7e-15, worst 7.2e-15; worst absolute difference 1.1e-6 V.
  - Speed: 3.09 ms per 256-lane batch on the GPU, 74.5 ms for the CPU reference. This is 24x per lane, but it is not
    a fair comparison: the GPU stops Newton at 1e-6 V and the CPU at 1e-12, so the GPU does fewer iterations
    (2.9 M against 3.7 M), and the CPU run is one thread, not the renderer's threaded path. Treat it as a mechanics
    check, not a speed claim.
  - Scope: a toy circuit with one state variable. It says nothing yet about the Dumble circuit's stiffer
    system, its switches, tubes or transformer, or about error growth over a long recursion.
  - Scratch: `~/work/gpu-feas/toy` (shader `clip.comp`, host `host.cpp`) and the unpacked toolchain in
    `~/work/gpu-feas/vk-root` on the 7010.
- **Triode port (2026-12-26):** the Koren plate current and the grid current (`triodeCurrents` default branch and
  `korenGrid`) ported to `triode.comp`. Reference: the renderer's own `triodeCurrents`, built from the scratch
  renderer library on the Studio, over 36,381 points (plate voltage 0 to 450 V, grid -4 to +1 V), default
  12AX7-style constants.
  - Plate current: ESR 1.9e-14, relative error 1.6e-6 where the current exceeds 1e-3 of its peak.
  - Grid current: ESR 2.9e-15, relative error 3e-7 where it exceeds 1e-3 of its peak.
  - **Correction:** the Dumble circuit's six triodes use the Dempwolf-Zolzer model, not Koren, so this triode check
    tested the wrong equations (and default constants). The Dempwolf-Zolzer triode is not ported yet.
- **Pentode table path (2026-12-26):** Dumble pentode V4 (Koren with knee, plate penetration `mup`), the renderer's
  `pentodeTabled` with the table built by `buildPentodeTable` (865 x 141 nodes, 4 values per node). The table is
  built on the Studio by the renderer; the GPU reads it and runs the same bicubic lookup, knee split and screen split
  in single precision (`pent.comp`, value only, no derivatives yet). 4000 random points inside the table.
  - Plate current: ESR 2.9e-14, relative error 9e-6 where the current exceeds 1e-3 of its peak.
  - Screen current: ESR 7.7e-14, relative error 4e-6 under the same rule.
  - Not yet: derivatives for Newton, the grid current, the other pentodes' variants, and the Dempwolf-Zolzer triode.
- **Linear-solve measurement (2026-12-26):** the Dumble circuit's system from its device list: 117 node unknowns
  and 8 branch unknowns, N = 125, 465 nonzeros (3% dense). Measured one dense LU factorisation (no pivoting) plus
  solve per step, the cost the renderer would pay if it refactored every step:
  - CPU, double, one thread (Mac Studio): 72 microseconds per lane-step. The renderer's whole per-sample cost on the
    CPU is about 3.3 microseconds (1.44 M solves in 4.8 s, from the profile run), so a dense refactor per step is
    already about 20x the renderer's real cost. The renderer avoids it with sparse factors and factor reuse.
  - GPU, single precision, RX 6400, one thread per combination (`lu_gpu.comp`): 10 ms per lane-step when one
    wavefront is running (64 lanes), and 2.4 ms per lane-step with all 530 lanes in one dispatch (1.28 s per
    dispatch, so about 410 lane-steps per second). That is about 33x slower than one CPU core per lane-step, and
    about 1000x slower than the Studio's 30 cores.
  - A 530-lane dispatch with four steps per lane hit the GPU driver's watchdog and reset the device
    ("context is lost"). Long single dispatches are a practical risk.
  - Not measured: a sparse GPU solve with factor reuse, which would cut the arithmetic (465 nonzeros against 15,625
    entries) but not the serial per-lane latency. Even a 30x reduction in work would leave the GPU slower per lane
    than the CPU renderer; that extrapolation is an estimate.
  - **Conclusion:** with one lane per combination, a GPU renders this circuit slower than the CPU. The GPU route is
    not worth continuing for dataset generation. Scale CPU workers instead.
  - **Correction, same-machine comparison (Mac Studio, M5 Ultra, 30 cores and 64 GPU cores, float32, Metal):** the
    RX 6400 is an old low-end card, so it is not a fair baseline. Both sides run the same dense factor and solve,
    N = 125, in `~/work/gpu-feas/metal`:
    - 30 CPU cores (dispatch over all lanes): about 110,000 lane-steps per second.
    - GPU, one thread per lane (naive): about 3,100 lane-steps per second.
    - GPU, one threadgroup of 128 threads per lane, rows spread across threads: 145,000 to 210,000 lane-steps per
      second. That is about 1.3 to 1.9 times the 30 cores, for dense arithmetic only.
  - **What this means:** the dense GPU kernel is only modestly faster than the CPU in aggregate, and it is far
    slower than the renderer's real algorithm. The renderer uses sparse factors with reuse, at about 3.3
    microseconds per sample per core, which is about 9 million samples per second across 30 cores. The best dense
    GPU figure above is roughly 40 times below that. A GPU renderer would need a sparse, reuse-based kernel to compete,
    and per combination the GPU still runs each lane at a few hundred steps per second, against about 14,000 per
    core on the CPU. That last comparison is from dense numbers, so treat it as indicative.
  - Not tested: the RX 9070 XT on blackbox (a far larger card than the RX 6400). Blackbox is running JCM900 training.
- **Sparse solve build-out (2026-12-26, Mac Studio, scratch in `~/work/gpu-feas/metal`):**
  - Pattern and ordering: the Dumble device list gives N = 125 (117 nodes, 8 branch unknowns), minimum-degree
    ordering, 691 LU slots after fill. A first version of the symbolic pass missed fill and gave wrong answers
    (residual 1e-3). Fixed; residuals now match single-precision accuracy (1e-7).
  - Operation count: 1,064 LU operations, 283 forward and 408 backward, against about 650,000 multiply-adds for the
    dense version.
  - Dependency stages per solve: 261 with hazards respected (76 LU levels, 55 forward, 130 backward). The widest
    level has 57 operations and the average is about 5.
  - Solve only (no device models), system-steps per second:
    | Method | System-steps/s |
    |---|---|
    | CPU double, one core | 490,000 (about 2.0 µs each) |
    | CPU float, 30 cores (threaded; scales poorly here, so this is conservative) | 1,470,000 |
    | GPU, one threadgroup per system, 530 systems (the dataset's batch) | 1,160,000 |
    | GPU, 5,300 systems | 5,500,000 to 6,400,000 |
    | GPU, 53,000 systems | 20,700,000 |
  - The renderer's full per-sample cost on one CPU core is about 3.3 microseconds (with device models), and the
    Studio's 30-process dataset run finishes 530 combinations in about 43 minutes.
  - **Dataset-batch projection:** every system in a batch advances one step at a time, so a 530-system batch needs
    about 46.4 million sequential steps at about 0.45 ms each, roughly 5.8 hours for the solve alone. That is about
    8 times the renderer's full run, before device models are added.
  - **Conclusion:** the GPU only wins with many thousands of systems in flight. The Dumble dataset has 530 combinations
    per batch. Further work (device models, Newton, integration) cannot change that. The GPU route is not worth
    continuing for dataset generation.
  - **OptiPlex 7010 (Core i5-12400, 12 threads; RX 6400, Vulkan), same solve, same operation list:**
    | Method | System-steps/s |
    |---|---|
    | CPU double, one thread | 470,000 (2.1 µs each) |
    | CPU float, 12 threads, 530 systems | 1,840,000 |
    | GPU, 530 systems (the dataset's batch) | 400,000 (1.34 ms per step) |
    | GPU, 5,300 systems | 1,070,000 |
    | GPU, 53,000 systems | 1,190,000 (saturates) |
    At the dataset's batch, the 12-thread CPU is about 4.6 times faster than the RX 6400. The 530-system solve on the GPU
    needs about 17 hours (46.4 million steps at 1.34 ms each); the same solve in double on 12 threads needs about 1.2
    hours. The RX 6400 saturates near 1.2 million system-steps per second, whereas the M5 Ultra reached about 21
    million at 53,000 systems. The 9070 XT on blackbox was measured afterwards (see the blackbox entry below).
  - **Blackbox (Ryzen 5 9600X, 12 threads; RX 9070 XT, Vulkan, RADV GFX1201), same solve.** Run while the JCM900 training
    (PID 171563) was active, load about 4.5 on 12 cores, so the CPU rows are depressed and should be re-run once training
    ends:
    | Method | System-steps/s |
    |---|---|
    | CPU double, one thread | 600,000 (1.7 µs each) |
    | CPU float, 12 threads, 530 systems (under load) | 1,600,000 |
    | GPU, 530 systems (the dataset's batch) | 2,190,000 (0.24 ms per step) |
    | GPU, 5,300 systems | 6,030,000 |
    | GPU, 53,000 systems | 7,730,000 |
    - Projection for one 530-combination batch (46.4 million sequential steps): 9070 XT solve about 3.1 hours; 12-thread
      CPU float solve about 4.3 hours (under load).
    - The 9070 XT is the first device where the GPU solve beats the CPU at the dataset's batch size, but only by about 1.4×
      against a loaded CPU, and the margin is inside what a quiet CPU could recover. The renderer's full run is 43 min on the
      Studio, with device models included, so the solve alone on the 9070 XT is still about 4× slower than that complete run.
    - Still missing for any end-to-end claim: device models, Newton iteration and the integrator on the GPU, and a re-run of
      the CPU baseline after training ends.
  - **Wave-level kernel, Mac Studio (2026-12-26), tested and not adopted.** One 32-lane SIMD group per system, with simdgroup
    barriers in place of threadgroup barriers. Same operation list: 530 systems 1.10 million system-steps/s (0.48 ms per
    step); 5,300 systems 6.7 million; 53,000 systems 21.2 million. The threadgroup-of-64 kernel gives 1.16 to 1.24 million,
    6.4 million and 20.7 million, so barrier scope does not limit this kernel on Apple GPUs. Per-stage latency and the
    operation chain dominate. The earlier guess that wave-level code would give 2 to 3 times was wrong for this hardware.
  - **Elimination ordering, Mac Studio (2026-12-26).** The greedy minimum-degree ordering gives 261 dependent stages per
    solve. Minimum fill-in gives 254. Eight randomised minimum-degree orderings give 218 to 244; the best (seed 4) is 218,
    about 16% fewer. Benchmarked with the threadgroup-of-64 kernel, against the baseline: at 530 systems 1.32 million
    system-steps/s (baseline 1.05 million in the same session, 1.16 to 1.24 million earlier), at 5,300 systems 6.46 million
    (baseline 5.47 million), at 53,000 systems 24.3 million (baseline 20.7 million). The ordering gain is real but small.
  - **Batch-size projections (Mac Studio, 46.4 million sequential steps per combination; solve only):**
    - 530 combinations in one batch: about 5.2 hours with the best ordering. Four batches of 530 (2,000 combinations) take
      about 22 hours.
    - 1,000 to 2,000 combinations in one batch: about 6.5 to 8 hours. The renderer's full run on the Studio is about 81 minutes
      for 1,000 and 2.7 hours for 2,000, with device models included.
    - 5,300 combinations in one batch: about 10 hours, against 7.2 hours for the renderer.
    - 53,000 combinations in one batch: about 28 hours, against 71 hours for the renderer.
    - Crossover: the GPU solve alone overtakes the full CPU renderer at roughly 10,000 combinations per batch. Device models
      would move that point further out.
- **Not yet tested:** gate 2 and gate 3 on the Dumble circuit. The toy and triode tests are mechanics checks.

## 4.2 Job-level sharding plan (CPU and GPU in parallel)

Status: plan only, 2026-12-26. Nothing built. The GPU side of this plan cannot produce valid output until Phase 1 is
done (device models, Newton and the integrator on the GPU). Until then, sharding is CPU-only.

**What is split.** Whole knob combinations, never time steps. A combination's samples depend on the previous sample,
so one combination runs on one device. Per-step hand-off between CPU and GPU would need about 46.4 million round trips
per combination, which is slower than running that combination on one CPU core.

**Cost model (measured numbers, Mac Studio, solve-only GPU, full renderer on CPU):**
- CPU renderer: about 153 s per combination per core (3.3 µs per sample × 46.4 million steps). The Studio's 30 cores
  finish 530 combinations in about 43 minutes.
- GPU: one batch of N combinations takes 46.4 million × t(N) seconds, where t(N) is the per-step dispatch time
  (about 0.40 ms at 530 with the best ordering, about 0.82 ms at 5,300). A batch is at least about 5.2 hours.

**Allocation rule.** Give the GPU a batch only when the job is longer than the GPU's batch floor. Choose N_gpu so that
the GPU batch and the CPU share finish together:
- CPU share: N_cpu / 530 × 43 min (on the Studio's 30 cores).
- GPU batch: N_gpu combinations in one batch, time 46.4 million × t(N_gpu).
- Use the GPU only if the CPU share alone would exceed the GPU batch time. Otherwise the CPU does everything.

**Worked example (Studio, solve-only GPU):**
- At N = 2,000: CPU-only takes about 2.7 hours. Any GPU batch takes at least 5.2 hours, so the GPU is not used.
- At N = 4,400: CPU-only takes about 5.95 hours. A 530-combination GPU batch (5.2 hours) plus the CPU taking the other
  3,870 (about 5.2 hours) finishes in about 5.2 hours, a gain of about 13%.
- The gain grows only up to the GPU's share of throughput (about 1/7 of the CPU's). Larger shares need larger GPU batches,
  which take longer.

**Worker setup.**
- Each shard is a manifest of combination IDs with the circuit file hash, excitation hash, renderer version and
  precision mode.
- Each shard writes its own output directory. The merge step checks that every combination appears once and that every
  shard's manifest matches. The existing duplicate-audio guard runs on the merged set.
- A CPU shard runs the current renderer on its host (Studio, blackbox, OptiPlex 7010), using its physical cores.
- The GPU shard, once it exists, reserves one CPU core for the driver and host loop.

**Precision and acceptance gates for any GPU shard.** The GPU output must pass the same export gate and per-combination
ESR check as CPU output (see the section on the release gate). The single-precision proxy measured ESR 2e-6 on the full
Dumble excitation, which is within gate 1's 1e-4 limit, but gates 2 and 3 are not yet tested on the GPU path.

**Machine plan.**
- Studio: the main CPU shard (30 cores). It is the only machine with a measured renderer time for the full job.
- blackbox: a CPU shard after the JCM900 training ends (12 threads). Its renderer time is not yet measured. The RX 9070 XT
  is a GPU shard candidate only after Phase 1.
- OptiPlex 7010: a CPU shard (12 threads) once it is free. Its RX 6400 is not a useful GPU shard (1.2 million
  system-steps per second at saturation).

**Decision points before building.**
1. Measure the full renderer time on blackbox and the 7010 for the same excitation, so the cost model uses measured CPU
   times on each host.
2. Decide whether the GPU shard is worth Phase 1's cost. The hybrid gain above is about 13% for a job of about 4,400
   combinations, and it needs device models, Newton and the integrator ported first.
3. If the job sizes stay in the 1,000–2,000 range, skip the GPU shard and shard across CPU hosts only.

**Not in scope.** Dynamic work stealing between hosts, changes to the renderer's CPU code, and any GPU shard that
runs solve only.

## 5. Phase 1: full device coverage for one circuit family (only after phase 0 passes)

- Port the remaining device models the Dumble circuit needs (tubes, transformer, switches, op-amps) to the batched
  solver, one at a time, each with its own CPU-versus-GPU test on a single combination.
- Validate the whole circuit against the CPU renderer on all 530 Dumble combinations and on the 45-combination DS-1 set.
- Bound memory: state per lane times batch size must fit the device's buffers (the RX 6400 has 4 GB).
- Keep the CPU renderer as the reference and as the fallback; the GPU path is never silently used.

## 6. Phase 2: integration into the dataset pipeline

- New backend `acm-gpu` in `gen_dataset_from_schx.py`, selected by a config key or flag. The default stays `acm`.
- Output contract unchanged: one `sig/NNNNNN.npy` per combination, same length, same capture chain, same
  normalisation. The GPU path writes the same files, so `--combine` and every downstream step are unchanged.
- Duplicate-row guard (already in place) and the render trace run for the GPU backend too.
- Per-combination CPU spot check: re-render a random sample (for example 5 combinations per dataset) on the CPU and
  compare with the GPU output. Fail the dataset if any spot check is over the phase 0 threshold.

## 7. Phase 3: validation before use for training

- Regenerate one existing dataset (Dumble OD124) with the GPU backend and train one model on each dataset with the
  same settings. Compare the gates (strict, level, burst) and the validation ESR. The dataset is accepted only if
  the trained model's ESR and gate results are indistinguishable from the CPU dataset's.
- Record the device, precision and kernel version in the dataset config, so a model's provenance says which renderer
  made its data.

## 8. Risks

- **Precision** (the main risk, and the reason for gate 1). Long serial recursions can drift in single precision even
  when each step is accurate. Mitigations to try in order: compensated summation in the state update, mixed precision
  (single for stamps, double for the state accumulation if the GPU supports it), and periodic re-solve.
- **Divergence across lanes.** Newton iterations differ per combination, so lanes in one batch wait on the slowest.
  Mitigation: sort combinations by expected iteration count, or cap iterations and flag the lane.
- **Maintenance.** The renderer is a 45,000-line C++ codebase that is also a plugin core. A second solver must be
  kept in step with it. The generated-kernel path (`nk_emit`) would reduce this if it can be extended.
- **Hardware coverage.** Only the Linux machines with Vulkan are candidates (blackbox, OptiPlex 7010). The Studio and
  MacBook Pro have no double precision, so any GPU route runs on those two Linux machines only. The Studio stays a CPU
  dataset machine.
- **Opportunity cost.** Adding CPU workers and machines is cheaper and certain. The GPU route is worth it only if
  dataset generation stays on the critical path after that.

## 9. Decisions needed before phase 0 starts

1. Approve the phase 0 scope (Dumble OD124 circuit, one profile, one batched kernel, the three gates).
2. Which machine runs the test: blackbox (RX 9070 XT, currently running JCM900 training; the test would wait or run
   at lower priority) or the OptiPlex 7010 (RX 6400, 4 GB, running DS-1 training).
3. Whether to start with the generated-kernel path (`nk_emit`) or hand-port the solver. Recommendation: look at
   `nk_emit` first (half a day), since a generated kernel already has the structure a GPU needs.

## 10. Not in scope

- Changing the CPU renderer's output or its accuracy.
- Replacing the renderer in the plugin or in host applications.
- GPU inference for the release gates (already covered by `gpu-gate-inference-plan.md`).
