#!/usr/bin/env python3
"""Score models on the same fixed validation windows, for an equal-window comparison.

Each validation entry (a knob setting and a time window of the reference capture) is rendered from
0.5 s before the window; the first 0.5 s is pre-roll and is dropped from scoring. Each model writes,
per entry, the error energy and the target energy of the scored part. tools/aggregate_grid.py turns
those into floored and energy-weighted ESR.

Models:
  ours:PATH:TIER         a .param.nam from this repo's trainers, rendered with pnam-render at TIER
                         (its channel width, e.g. 4). Knob names come from the model file.
  reference:PATH:TIER   a reference-trainer export, scored in Python. TIER is lite or full.
                         Needs --reference-src (the directory that contains the reference package).

usage:
  python tools/compare_grid.py --ref-dir DIR OUT.json ours:run.best_full.param.nam:4 \\
      reference:ep8.pnam:full reference:ep8.pnam:lite

--ref-dir is a dataset directory with data.json (validation entries) and the capture named in its
"common" section. It is not part of this repository.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
PRE = 24000  # 0.5 s pre-roll in every validation entry


def load_entries(ref_dir: Path):
    data = json.loads((ref_dir / "data.json").read_text())
    x_all, _ = sf.read(str(ref_dir / data["common"]["x_path"]), dtype="float32")
    if x_all.ndim > 1:
        x_all = x_all[:, 0]
    return data["validation"], x_all, ref_dir


def read_target(ref_dir: Path, cache: dict, p: str, s: int, t: int) -> np.ndarray:
    if p not in cache:
        cache.clear()
        cache[p], _ = sf.read(str(ref_dir / p), dtype="float32")
    return cache[p][s:t]


def ours_knob_names(nam: Path) -> list[str]:
    """Knob names in the order pnam-render takes --params, read from the model being rendered."""
    d = json.loads(nam.read_text())
    subs = d["config"]["submodels"]
    return [p["name"] for p in subs[0]["model"]["config"]["parametric"]["parameters"]]


def find_pnam_render(explicit: str | None) -> str:
    for cand in (explicit, os.environ.get("PNAM_RENDER"), shutil.which("pnam-render")):
        if cand and Path(cand).is_file():
            return cand
    sys.exit("pnam-render not found: pass --pnam-render, set $PNAM_RENDER, or put it on PATH")


def score_ours(render: str, nam: Path, tier: str, entries, x_all, ref_dir: Path):
    names = ours_knob_names(nam)
    out = []
    cache = {}
    with tempfile.TemporaryDirectory() as td:
        inp, outp = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        for e in entries:
            s = int(round(e["start_seconds"] * SR)); t = int(round(e["stop_seconds"] * SR))
            sf.write(inp, np.ascontiguousarray(x_all[s:t], dtype=np.float32), SR, subtype="FLOAT")
            vals = ",".join(repr(float(e["params"][n])) for n in names)
            subprocess.run([render, str(nam), inp, outp, "--tier", str(tier), "--params", vals],
                           check=True, capture_output=True)
            y, _ = sf.read(outp, dtype="float32")
            if y.ndim > 1:
                y = y[:, 0]
            ref = read_target(ref_dir, cache, e["y_path"], s, t)
            n = min(len(y), len(ref))
            yp, rp = y[PRE:n], ref[PRE:n]
            out.append([float(((yp - rp) ** 2).sum()), float((rp ** 2).sum())])
    return out


def score_reference(pnam: Path, tier: str, entries, x_all, ref_dir: Path, reference_src: str | None):
    if reference_src:
        sys.path.insert(0, reference_src)
    try:
        from nam.models._from_nam import init_from_nam
    except ImportError:
        sys.exit("reference models need --reference-src: the directory that contains the reference package")
    import torch

    net = init_from_nam(json.loads(pnam.read_text())); net.eval(); net.set_size(tier)
    names = list(net.param_names)
    out = []
    cache = {}
    for e in entries:
        s = int(round(e["start_seconds"] * SR)); t = int(round(e["stop_seconds"] * SR))
        x = torch.from_numpy(np.ascontiguousarray(x_all[s:t]))
        pv = torch.tensor([float(e["params"][n]) for n in names], dtype=torch.float32)
        with torch.no_grad():
            y = net(x, pv, pad_start=True).numpy()
        ref = read_target(ref_dir, cache, e["y_path"], s, t)
        n = min(len(y), len(ref))
        yp, rp = y[PRE:n], ref[PRE:n]
        out.append([float(((yp - rp) ** 2).sum()), float((rp ** 2).sum())])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output JSON")
    ap.add_argument("specs", nargs="+", help="kind:PATH:TIER, kind is ours or reference")
    ap.add_argument("--ref-dir", required=True, type=Path, help="validation dataset directory (data.json)")
    ap.add_argument("--pnam-render", default=None, help="pnam-render binary (default: $PNAM_RENDER, then PATH)")
    ap.add_argument("--reference-src", default=os.environ.get("PARAMETRIC_REFERENCE_SRC"),
                    help="directory holding the reference package (default: $PARAMETRIC_REFERENCE_SRC)")
    args = ap.parse_args()

    render = None
    entries, x_all, ref_dir = load_entries(args.ref_dir)
    results = {}
    for spec in args.specs:
        try:
            kind, path, tier = spec.split(":", 2)
        except ValueError:
            ap.error(f"bad model spec {spec!r}: want kind:PATH:TIER")
        if kind == "ours":
            render = render or find_pnam_render(args.pnam_render)
            results[spec] = score_ours(render, Path(path), tier, entries, x_all, ref_dir)
        elif kind == "reference":
            results[spec] = score_reference(Path(path), tier, entries, x_all, ref_dir, args.reference_src)
        else:
            ap.error(f"unknown kind {kind!r}: use ours or reference")
        print(spec, "done", flush=True)

    combos = [[float(e["params"][k]) for k in sorted(e["params"])] for e in entries]
    Path(args.out).write_text(json.dumps({"combos": combos,
                                          "knob_order": sorted(entries[0]["params"]),
                                          "per_entry": results}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
