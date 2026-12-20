#!/usr/bin/env python3
"""Write each parametric .nam's `loudness` metadata from a measurement instead of the -18.0 placeholder.

Chainsmith (and the NAM plugin) normalize with gain = 10^((-18 - loudness)/20), so `loudness` must be the model's own output
level. Definition used here: the output RMS in dBFS at all knobs 0.5 (the default knob setting), on reference/loudness_reference.wav
(a 30 s guitar-level excerpt of the capture sweep, 0.3 V peak). The widest tier of a container is measured; the value is written to
the container's metadata and to every submodel's metadata, which is where the loader reads it.

  python set_loudness.py MODEL.param.nam [...] [--ref WAV] [--dry-run] [--backup]

Needs PyTorch (the models are evaluated with ParametricA2). Models are patched in place; nothing is retrained and the weights are
untouched.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_REF = HERE / "reference" / "loudness_reference.wav"
WARMUP = 48000    # first second skipped: the receptive field is 132 ms, this leaves the start-up transient out


def measure(nam_path, ref_path=DEFAULT_REF):
    import soundfile as sf
    import torch
    import scan_film_runaway as sfr
    x, sr = sf.read(str(ref_path), dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 48000:
        raise SystemExit(f"{ref_path}: sample rate {sr} != 48000")
    model, names, _ = sfr.load_all_submodels(str(nam_path))[-1]
    with torch.no_grad():
        y = model(torch.from_numpy(x)[None, None], torch.full((1, len(names)), 0.5))[0, 0].numpy()
    e = float((y[WARMUP:].astype(np.float64) ** 2).mean())
    if not np.isfinite(e) or e <= 0:
        raise SystemExit(f"{nam_path}: output energy {e} is not usable")
    return 10 * np.log10(e)


def patch(nam_path, ref_path=DEFAULT_REF, dry_run=False, backup=False):
    nam_path = Path(nam_path)
    d = json.loads(nam_path.read_text())
    old = d.get("metadata", {}).get("loudness")
    new = round(measure(nam_path, ref_path), 3)
    if not dry_run:
        if backup:
            shutil.copy2(nam_path, nam_path.with_name(nam_path.name + ".orig"))
        d.setdefault("metadata", {})["loudness"] = new
        for sub in d.get("config", {}).get("submodels", []):
            sub["model"].setdefault("metadata", {})["loudness"] = new
        nam_path.write_text(json.dumps(d, separators=(",", ":")))
    return old, new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nam", nargs="+")
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backup", action="store_true", help="keep FILE.orig beside each patched file")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    for f in a.nam:
        old, new = patch(f, a.ref, a.dry_run, a.backup)
        print(f"{Path(f).name}: loudness {old} -> {new}   (normalization gain {-18 - new:+.1f} dB){'  [dry run]' if a.dry_run else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
