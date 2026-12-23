"""Run a parametric .nam through NeuralAmpModelerCore's `render_parametric` -- the product's own signal path (the fork's
optimized kernels, the knob smoothing and the ~20 Hz DC blocker) -- and collect per-window output peaks.

The release gates (scan_film_runaway.py, strict_gate.py) use this by default when the binary is found: nobody plays a guitar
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


def resolve_engine(requested, explicit_binary=None):
    """('core', binary) or ('torch', None). auto: the core if its binary is found, else torch (with a note)."""
    if requested == "torch":
        return "torch", None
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
    n_windows = len(x) // chunk. One continuous render per corner, so state carries across windows as it does in a host.
    A non-finite output sample counts as an infinite peak."""
    chunk_n = int(chunk_s * SR)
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
