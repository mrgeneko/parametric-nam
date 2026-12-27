"""Run a parametric .nam through NeuralAmpModelerCore's `render_parametric` -- the product's own signal path (the fork's
optimized kernels, the knob smoothing and the ~20 Hz DC blocker) -- and collect per-window output peaks.

The release gates (strict_gate.py, level_gate.py, burst_probe.py) use this by default when the binary is found: nobody plays a guitar
through PyTorch, so the core's output is the one that matters, and it is also faster per core (about 1.2x on the ThinkCentre).
One render_parametric process runs per knob corner, a few at a time. The PyTorch path stays as the fallback for a machine
without the binary.

The binary is found from $RENDER_PARAMETRIC, then `render_parametric` on PATH, then the usual build directories of a
NeuralAmpModelerCore checkout beside this repo (setup.sh builds and locates it).
"""
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
ENV_VAR = "RENDER_PARAMETRIC"
BINARY = "render_parametric"
LEAD_S = 0.5     # silence rendered before the clip: render_parametric ramps its knobs from their 0.5 default over ~0.1 s
BLOCK = 512      # frames per process() call, as a host would use
HERE = Path(__file__).resolve().parent


DC_BLOCKER_HZ = 20.0


def dc_block(y, sr=SR):
    """What the product does to every model's output: NeuralAmpModelerCore runs a one-pole DC blocker,
    y[n] = x[n] - x[n-1] + a*y[n-1] with a = 1 - 2*pi*20/sr, state starting at zero (parametric_wavenet.cpp, a2 fast path).
    The models carry a small DC offset (about 0.0025 on the 5150 Lead); removing it moves peaks, and sub-bass windows by up
    to ~9 %: the 5150 Lead's worst window read 0.937 without the blocker and 1.022 with it. Every PyTorch peak that is judged
    against the product's ceiling goes through this. y: numpy array or torch tensor, time on the last axis; returns the same type."""
    import scipy.signal
    a = 1.0 - 2.0 * np.pi * DC_BLOCKER_HZ / sr
    try:
        import torch
        if isinstance(y, torch.Tensor):
            out = scipy.signal.lfilter([1.0, -1.0], [1.0, -a], y.detach().cpu().numpy().astype(np.float64), axis=-1)
            return torch.from_numpy(out.astype(np.float32))
    except ImportError:
        pass
    return scipy.signal.lfilter([1.0, -1.0], [1.0, -a], np.asarray(y, dtype=np.float64), axis=-1).astype(np.float32)


def pad_to_chunks(x, chunk_n):
    """x zero-padded to a whole number of chunk_n windows. Every gate judges floor(len/chunk) windows, which dropped the last
    partial one (up to chunk_n - 1 samples, 4-5 s of a 44 s clip, where the loudest block sits); padding with silence judges it, and
    the output after the input ends (the model's decay) is part of what a host plays."""
    x = np.asarray(x, dtype=np.float32)
    rem = len(x) % chunk_n
    return x if rem == 0 else np.concatenate([x, np.zeros(chunk_n - rem, dtype=np.float32)])


def torch_peaks(out, dc=True):
    """Raw peak per batch row of a model output [B, 1, T] (torch), through the product's DC blocker. A non-finite sample anywhere in
    a row, before or after the blocker, is an infinite peak: the blocker turns inf into NaN downstream (inf - inf), a window max that
    holds NaN is NaN, and NaN > ceiling is False, so without this a model that overflowed passed every PyTorch gate."""
    import torch
    bad = ~torch.isfinite(out).all(dim=-1).all(dim=-1) if out.dim() == 3 else ~torch.isfinite(out).all(dim=-1)
    y = dc_block(out) if dc else out
    pk = y.abs().amax(dim=(-2, -1)) if y.dim() == 3 else y.abs().amax(dim=-1)
    return torch.where(bad | ~torch.isfinite(pk), torch.full_like(pk, float("inf")), pk)


def _candidates():
    # Both the plain checkout and a "-main" one beside it (a fresh build kept apart from an old checkout whose binary is
    # stale: the Studio's 2026-10-08 build refuses every schema-3 model). find_binary takes the NEWEST that exists.
    for name in ("NeuralAmpModelerCore", "NeuralAmpModelerCore-main"):
        for base in (HERE.parent / name, Path.home() / "work" / name):
            for sub in ("build/tools", "build_release/tools", "build-release/tools"):
                yield base / sub / BINARY


def find_binary(explicit=None):
    """Path of render_parametric, or None. A path that was given (argument or $RENDER_PARAMETRIC) and does not work is an
    error, never a reason to fall back to another binary."""
    given, source = (explicit, "--render-parametric") if explicit else (os.environ.get(ENV_VAR), f"${ENV_VAR}")
    if given:
        path = shutil.which(os.path.expanduser(str(given)))
        if not path:
            raise ValueError(f"{source}: no executable at {given}")
        return str(Path(path).resolve())
    path = shutil.which(BINARY)
    if path:
        return str(Path(path).resolve())
    found = [c for c in _candidates() if c.is_file() and os.access(c, os.X_OK)]
    if found:
        return str(max(found, key=lambda c: c.stat().st_mtime).resolve())
    return None


PNAM_TRAIN_ENV = "PNAM_TRAIN"
PNAM_TRAIN_BINARY = "pnam-train"
GPU_SCREEN_FRACTION = 0.8   # a GPU window above this share of the ceiling is re-rendered on the core, which decides
GPU_AUTO_MAX_CPUS = 4       # --engine auto picks the GPU only on a machine with this many CPUs or fewer (see docs/gpu-gate-inference-plan.md)


def find_pnam_train(explicit=None):
    """Path of the pnam-train binary that runs --scan (--pnam-train, $PNAM_TRAIN, PATH, then the trainer checkout's builds), or None.
    A path that was given and does not work is an error."""
    given, source = (explicit, "--pnam-train") if explicit else (os.environ.get(PNAM_TRAIN_ENV), f"${PNAM_TRAIN_ENV}")
    if given:
        path = shutil.which(os.path.expanduser(str(given)))
        if not path:
            raise ValueError(f"{source}: no executable at {given}")
        return str(Path(path).resolve())
    path = shutil.which(PNAM_TRAIN_BINARY)
    return str(Path(path).resolve()) if path else None


def gpu_peaks(pnam_train, nam, x, knob_sets, chunk_s, device="vulkan", stat="peak"):
    """Raw output peak per (tier, corner, chunk_s window) from `pnam-train --scan`: [n_tiers, len(knob_sets), n_windows], float64.
    The same quantity as window_peaks (a continuous render through the product's DC blocker; a non-finite output is an
    infinite peak), from the Vulkan or CPU engine of the trainer. stat="rms": each window's RMS instead (level_gate.py). Tiers come narrowest first, as tier_sizes."""
    x = pad_to_chunks(x, int(chunk_s * SR))
    with tempfile.TemporaryDirectory(prefix="gpu_infer_") as td:
        td = Path(td)
        clip, corners, out = td / "clip.wav", td / "corners.csv", td / "peaks.npy"
        sf.write(clip, np.asarray(x, dtype=np.float32), SR, subtype="FLOAT")
        corners.write_text("\n".join(",".join(f"{v:.9g}" for v in ks) for ks in knob_sets) + "\n")
        cmd = [pnam_train, "--scan", str(nam), "--clip", str(clip), "--corners", str(corners), "--out", str(out),
               "--chunk-s", f"{chunk_s:.9g}", "--device", device, "--stat", stat]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            tail = [ln for ln in (r.stderr + r.stdout).splitlines() if ln.strip()][-3:]
            raise RuntimeError(f"pnam-train --scan failed (exit {r.returncode}, device {device}): {' | '.join(tail)}")
        mat = np.load(out).astype(np.float64)
    if mat.ndim != 3 or mat.shape[1] != len(knob_sets):
        raise RuntimeError(f"pnam-train --scan returned peaks of shape {mat.shape} for {len(knob_sets)} corners")
    return mat


def tier_peaks(nam, x, knob_sets, chunk_s, n_tiers, n_params, core_bin=None, gpu_bin=None, ceiling=1.0, workers=4,
               progress=None, device="vulkan", fraction=GPU_SCREEN_FRACTION, gpu_required=True, log=print):
    """Peak matrices [corners, windows], one per tier (narrowest first), from the GPU when gpu_bin is given, else the core.
    Screen on the GPU, confirm on the core: every corner with a window above fraction x ceiling (or non-finite) is
    re-rendered on the core and its row replaced, so the verdict on anything near the ceiling is the product's own; corners
    that stay below it are the GPU's, which agrees with the core to 1e-4 relative on windows above 0.01 V. With no core
    binary the GPU's numbers stand."""
    if not gpu_bin:
        sizes = tier_sizes(core_bin, nam, n_tiers, n_params)
        return [window_peaks(core_bin, nam, x, knob_sets, chunk_s, size=s, workers=workers, progress=progress) for s in sizes]
    try:
        gpu = gpu_peaks(gpu_bin, nam, x, knob_sets, chunk_s, device)
    except RuntimeError as e:
        if gpu_required or not core_bin:      # --engine auto falls back to the core when there is one
            raise
        log(f"  note: GPU scan failed ({e}); using the core")
        return tier_peaks(nam, x, knob_sets, chunk_s, n_tiers, n_params, core_bin, None, ceiling, workers, progress)
    if gpu.shape[0] != n_tiers:
        raise RuntimeError(f"pnam-train --scan returned {gpu.shape[0]} tier(s) for a model with {n_tiers}")
    if not core_bin:
        log("  note: no render_parametric; the GPU's peaks are not confirmed on the core")
        return [gpu[t] for t in range(n_tiers)]
    sizes = tier_sizes(core_bin, nam, n_tiers, n_params)
    out = []
    for t in range(n_tiers):
        mat = gpu[t].copy()
        rows = np.flatnonzero(~np.all(mat <= fraction * ceiling, axis=1))   # NaN and inf count as over
        if len(rows):
            redo = window_peaks(core_bin, nam, x, [knob_sets[i] for i in rows], chunk_s, size=sizes[t], workers=workers)
            mat[rows] = redo
        log(f"    tier {t + 1}: {len(rows)} of {len(knob_sets)} corners above {fraction:g} x ceiling re-rendered on the core")
        out.append(mat)
    return out


def _cpu_count():
    return os.cpu_count() or 1


def resolve_engine(requested, explicit_binary=None, explicit_pnam_train=None):
    """('gpu', core binary or None), ('core', binary) or ('torch', None).
    gpu: pnam-train --scan on the Vulkan device (needs the trainer built with PNAM_GPU), confirmed on the core when there is one.
    auto: the core if its binary is found, else torch (with a note); on a machine with GPU_AUTO_MAX_CPUS CPUs or fewer, where the
    core is slow and the GPU is not, the GPU first when pnam-train is found."""
    if requested == "torch":
        return "torch", None
    if requested == "gpu" or (requested == "auto" and _cpu_count() <= GPU_AUTO_MAX_CPUS):
        trainer = find_pnam_train(explicit_pnam_train)
        if trainer:
            return "gpu", find_binary(explicit_binary)
        if requested == "gpu":
            raise ValueError(f"--engine gpu needs pnam-train: set ${PNAM_TRAIN_ENV}, put it on PATH, or pass --pnam-train")
    binary = find_binary(explicit_binary)
    if binary:
        return "core", binary
    if requested == "core":
        raise ValueError(f"--engine core needs {BINARY}: set ${ENV_VAR}, put it on PATH, or run setup.sh")
    print(f"  note: {BINARY} not found; using PyTorch (set ${ENV_VAR} or run setup.sh to use NeuralAmpModelerCore)")
    return "torch", None


def tier_sizes(binary, nam, n_tiers, n_params):
    """The --size value of each tier, narrowest first: [None] for a single-tier model (the tool's default is the only
    width), else the container's allowed sizes as render_parametric reports them."""
    if n_tiers <= 1:
        return [None]
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "probe.wav"
        sf.write(wav, np.zeros(SR // 10, dtype=np.float32), SR, subtype="FLOAT")
        r = subprocess.run([binary, str(nam), str(wav), str(Path(td) / "o.wav"), "--knobs",
                            ",".join(["0.5"] * n_params), "--size", "1.0"], capture_output=True, text=True)
    m = re.search(r"allowed sizes=\[([^\]]*)\]", r.stderr)
    sizes = sorted(float(v) for v in m.group(1).split(",") if v.strip()) if m else []
    if len(sizes) != n_tiers:
        raise RuntimeError(f"{nam}: {n_tiers} tiers but render_parametric reports sizes {sizes or 'none'}: "
                           f"{(r.stderr or '').strip().splitlines()[-1:]}")
    return sizes


def window_peaks(binary, nam, x, knob_sets, chunk_s, size=None, workers=4, progress=None):
    """Raw output peak per (corner, chunk_s window) of clip `x` (float32, 48 kHz): [len(knob_sets), n_windows], where
    n_windows = ceil(len(x) / chunk) (the clip is zero-padded to a whole window). One continuous render per corner, so state carries across windows as it does in a host.
    A non-finite output sample counts as an infinite peak."""
    chunk_n = int(chunk_s * SR)
    x = pad_to_chunks(x, chunk_n)
    n_chunks = len(x) // chunk_n
    lead = int(LEAD_S * SR)
    with tempfile.TemporaryDirectory(prefix="core_infer_") as td:
        td = Path(td)
        inp = td / "in.wav"
        sf.write(inp, np.concatenate([np.zeros(lead, dtype=np.float32), np.asarray(x, dtype=np.float32)]), SR, subtype="FLOAT")
        done = [0]

        def one(i):
            out = td / f"out{i}.wav"
            cmd = [binary, str(nam), str(inp), str(out), "--knobs", ",".join(f"{v:.9g}" for v in knob_sets[i]),
                   "--block", str(BLOCK)]
            if size is not None:
                cmd += ["--size", f"{size:.9g}"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                tail = [ln for ln in r.stderr.splitlines() if "kfd" not in ln][-3:]
                raise RuntimeError(f"render_parametric failed at knobs {knob_sets[i]} (exit {r.returncode}): {' | '.join(tail)}")
            y, sr = sf.read(out, dtype="float32")
            out.unlink()
            y = y[lead:lead + n_chunks * chunk_n]
            if len(y) < n_chunks * chunk_n:
                raise RuntimeError(f"render_parametric returned {len(y)} samples at knobs {knob_sets[i]}, "
                                   f"expected {n_chunks * chunk_n}")
            pk = np.abs(y).reshape(n_chunks, chunk_n).max(axis=1).astype(np.float64)
            done[0] += 1
            if progress and done[0] % max(1, len(knob_sets) // 10) == 0:
                progress(done[0], len(knob_sets))
            return np.where(np.isfinite(pk), pk, np.inf)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            rows = list(ex.map(one, range(len(knob_sets))))
    return np.array(rows, dtype=np.float64).reshape(len(knob_sets), n_chunks)
