#!/usr/bin/env python3
"""
checkpoint_infer.py — Run inference from a training checkpoint with a trained parametric NAM.

Two checkpoint formats, one command:

  * pnam-train checkpoint (best.ckpt, C++ trainer). Rendering goes through pnam-render on the
    trainer's own per-tier .param.nam (best_<label>.param.nam, next to the run's output file).
    No torch is needed. The tier's width comes from the checkpoint's header.
  * param_train.py checkpoint (best.pt, torch). Loaded and run in torch, as before. Needed for
    GPU runs (--device mps/cuda) and for old checkpoints.

See nam_infer.py for the equivalent that loads directly from an exported .param.nam file.

Usage:
  python checkpoint_infer.py --checkpoint best.ckpt --input audio.wav --output-dir /path/to/out \
    --params "Preamp Volume=0.5,Gain Sensitivity=0.5,Master Volume B=0.5" \
    --params "Preamp Volume=0.8,Gain Sensitivity=0.3,Master Volume B=0.5"

  --nam FILE   (C++ checkpoints only) render this .param.nam instead of the one derived from the
               checkpoint's recorded output path. Use it when the run folder has moved.
"""

import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

from ckpt_format import (CheckpointError, FORMAT_CPP, cpp_args, cpp_widths, detect_format,
                         read_cpp_header, tier_labels, tier_width)


# ---------------------------------------------------------------------------
# pnam-train (C++) checkpoints. The format itself lives in ckpt_format.py.
# ---------------------------------------------------------------------------

def find_pnam_render(explicit: str | None) -> str:
    """--pnam-render, then $PNAM_RENDER, then PATH. Same lookup order as run_pipeline's trainer."""
    for cand in (explicit, os.environ.get("PNAM_RENDER"), shutil.which("pnam-render")):
        if cand and Path(cand).is_file():
            return cand
    sys.exit("pnam-render not found: pass --pnam-render PATH, set $PNAM_RENDER, or put it on PATH")


def cpp_tier_nam(header: dict, label: str, nam_override: str | None) -> Path:
    """The trainer's own per-tier file: <output stem>.best_<label>.param.nam (namVariant in
    trainer.cpp). --nam overrides it when the run folder has moved."""
    if nam_override:
        return Path(nam_override)
    out = cpp_args(header)["output"]
    base = out[: -len(".param.nam")] if out.endswith(".param.nam") else out
    return Path(f"{base}.best_{label}.param.nam")


def nam_param_names(nam: Path) -> list[str]:
    """Knob names in the order pnam-render takes --params. Read from the file being rendered, so
    the order cannot drift from the model."""
    d = json.loads(nam.read_text())
    subs = d.get("config", {}).get("submodels", [])
    if not subs:
        sys.exit(f"{nam}: no submodels")
    return [p["name"] for p in subs[0]["model"]["config"]["parametric"]["parameters"]]


def infer_cpp(args) -> None:
    header = read_cpp_header(args.checkpoint)
    widths = cpp_widths(header)
    labels = tier_labels(widths)

    stem = Path(args.checkpoint).stem
    tier = args.tier or ("full" if stem == "best" else stem.removeprefix("best_"))
    if tier not in labels:
        sys.exit(f"tier {tier!r} is not in this checkpoint's tiers {labels} -- pass --tier explicitly.")
    width = tier_width(widths, tier)

    nam = cpp_tier_nam(header, tier, args.nam)
    if not nam.is_file():
        sys.exit(f"missing {nam}: pass --nam with the run's .param.nam for tier {tier!r}")
    print(f"Checkpoint: pnam-train, tier {tier} (width {width}), model {nam}", flush=True)

    param_names = nam_param_names(nam)
    print(f"  Params: {param_names}", flush=True)
    render = find_pnam_render(args.pnam_render)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.params:
        param_strs = args.params
    else:
        # Default: a few representative combinations (same as the torch path)
        defaults = {n: 0.5 for n in param_names}
        combos = [
            {**defaults},
            {**defaults, param_names[0]: 0.2},
            {**defaults, param_names[0]: 0.8},
        ]
        param_strs = [",".join(f"{k}={v}" for k, v in c.items()) for c in combos]

    for param_str in param_strs:
        vec = parse_params(param_str, param_names)
        label = param_str.replace(",", "_").replace("=", "")
        out_path = out_dir / f"out_{label}.wav"

        print(f"  Running {param_str} ...", flush=True)
        cmd = [render, str(nam), args.input, str(out_path), "--tier", str(width),
               "--params", ",".join(f"{v:g}" for v in vec)]
        subprocess.run(cmd, check=True)
        print(f"  → {out_path}", flush=True)

    print("Done.", flush=True)


# ---------------------------------------------------------------------------
# param_train.py (torch) checkpoints
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str):
    import torch
    from param_train import SlimmableParametricA2, ParametricA2

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args_dict = ckpt["args_dict"]
    # Default True, not False: param_train.py no longer has a --slimmable flag
    # (it's unconditional -- see the "drop the non-slimmable path" commit), so
    # checkpoints saved after that change have no "slimmable" key in args_dict
    # at all. Older checkpoints still have an explicit key and use it as-is.
    slimmable = args_dict.get("slimmable", True)

    # Load param_names from the dataset config
    dataset_dir = Path(str(args_dict["dataset"]))
    with open(dataset_dir / "config.json") as f:
        config = json.load(f)
    param_names = config["knobs"]
    num_params = len(param_names)
    args_dict["param_names"] = param_names

    # A2 (internal engineering notes): args_dict already captures this from the
    # training CLI (it's saved from vars(args)), so this recovers it for free -- no separate
    # detection needed the way export_checkpoint.py has to (it doesn't get an args_dict when
    # composing across checkpoints from possibly different runs).
    spectral_norm = args_dict.get("spectral_norm", False)
    # Same free recovery as spectral_norm above: --lora-rank is captured in args_dict
    # automatically (the whole argparse namespace is saved verbatim), no extra plumbing.
    lora_rank = args_dict.get("lora_rank", 0)
    cond_hidden = args_dict.get("cond_hidden", 0)   # --cond-hidden, same free recovery
    gamma_bound = args_dict.get("gamma_bound", 0.0)  # --gamma-bound / --beta-bound likewise
    beta_bound = args_dict.get("beta_bound", 0.0)
    out_knee = args_dict.get("output_limit_knee", 0.0)       # --output-limit, resolved to numbers
    out_ceiling = args_dict.get("output_limit_ceiling", 0.0)
    act_bound = args_dict.get("act_bound", 0.0)   # --act-bound: per-layer pre-activation saturation
    if slimmable:
        model = SlimmableParametricA2(num_params=num_params, widths=args_dict.get("widths"),
                                      spectral_norm=spectral_norm, lora_rank=lora_rank,
                                      cond_hidden=cond_hidden, gamma_bound=gamma_bound,
                                      beta_bound=beta_bound, out_knee=out_knee,
                                      out_ceiling=out_ceiling, act_bound=act_bound)
    else:
        channels = args_dict.get("channels", 8)
        model = ParametricA2(num_params=num_params, channels=channels,
                             spectral_norm=spectral_norm, lora_rank=lora_rank,
                             cond_hidden=cond_hidden, gamma_bound=gamma_bound,
                             beta_bound=beta_bound, out_knee=out_knee, out_ceiling=out_ceiling,
                             act_bound=act_bound)

    state = ckpt.get("model") or ckpt.get("best_state")
    model.load_state_dict(state)
    model.eval()
    return model, args_dict


def run_inference(model, audio, param_vec: list[float],
                  device: str, tier: str = None, chunk_size: int = 48000 * 10):
    """`tier`: which submodel's output to return for a SlimmableParametricA2 model
    (must match model.tier_labels(), e.g. 'lite'/'full'/'w4'/'w8'). REQUIRED for a
    slimmable model -- there is no safe default. Silently always returning the
    widest tier regardless of which checkpoint was actually loaded (the previous
    behavior here) meant inspecting a best_lite.pt checkpoint via this function
    quietly evaluated the full/w8 submodel instead -- caught this comparing
    against per_combo_esr.py's own (tier-correct) result for the same checkpoint
    and combination: 0.037 here vs. the real 1.30 for that lite-tier corner."""
    import torch
    from param_train import SlimmableParametricA2

    model.to(device)
    audio_t = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(0).to(device)  # [1,1,T]
    params_t = torch.tensor([param_vec], dtype=torch.float32).to(device)            # [1,N]

    with torch.no_grad():
        if isinstance(model, SlimmableParametricA2):
            if tier is None:
                raise ValueError("run_inference: --tier is required for a slimmable "
                                 "model (no safe default -- see this function's docstring)")
            labels = model.tier_labels()
            if tier not in labels:
                raise ValueError(f"tier {tier!r} not in {labels}")
            out = model(audio_t, params_t)[labels.index(tier)]
        else:
            out = model(audio_t, params_t)

    return out.squeeze().cpu().numpy()


def infer_torch(args) -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from param_train import SlimmableParametricA2

    device = args.device or (
        "cuda" if torch.cuda.is_available()          # NVIDIA or AMD/ROCm
        else "mps" if torch.backends.mps.is_available()
        else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.checkpoint} ...", flush=True)
    model, args_dict = load_model(args.checkpoint)
    param_names = args_dict["param_names"]
    print(f"  Params: {param_names}", flush=True)

    tier = args.tier
    if isinstance(model, SlimmableParametricA2) and tier is None:
        stem = Path(args.checkpoint).stem
        tier = "full" if stem == "best" else stem.removeprefix("best_")
        labels = model.tier_labels()
        if tier not in labels:
            sys.exit(f"Couldn't infer --tier from checkpoint filename {stem!r} "
                     f"(guessed {tier!r}, not in {labels}) -- pass --tier explicitly.")
        print(f"  Tier (inferred from filename): {tier}", flush=True)

    print(f"Loading input {args.input} ...", flush=True)
    audio, sr = sf.read(args.input)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # No level normalization -- training no longer rescales its input either (see
    # ParamDataset in param_train.py), so this stays at native level to match.
    audio_norm = audio

    if not args.params:
        # Default: a few representative combinations
        defaults = {n: 0.5 for n in param_names}
        combos = [
            {**defaults},
            {**defaults, param_names[0]: 0.2},
            {**defaults, param_names[0]: 0.8},
        ]
        param_strs = [",".join(f"{k}={v}" for k, v in c.items()) for c in combos]
    else:
        param_strs = args.params

    for param_str in param_strs:
        vec = parse_params(param_str, param_names)
        label = param_str.replace(",", "_").replace("=", "")
        out_path = out_dir / f"out_{label}.wav"

        print(f"  Running {param_str} ...", flush=True)
        out_audio = run_inference(model, audio_norm, vec, device, tier)

        sf.write(str(out_path), out_audio.astype(np.float32), sr, subtype="FLOAT")
        print(f"  → {out_path}", flush=True)

    print("Done.", flush=True)


# ---------------------------------------------------------------------------
# shared
# ---------------------------------------------------------------------------

def parse_params(s: str, param_names: list[str]) -> list[float]:
    kv = dict(p.split("=") for p in s.split(","))
    return [float(kv[n]) for n in param_names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                    help="best.ckpt (pnam-train, C++) or best.pt (param_train, torch)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--params", action="append", default=[],
                    help="knob=value,... (repeat for multiple outputs)")
    ap.add_argument("--device", default=None,
                    help="torch checkpoints only (default: cuda, mps or cpu)")
    ap.add_argument("--tier", default=None,
                    help="which submodel to run, for a slimmable checkpoint (e.g. "
                         "'lite'/'full'). Default: inferred from the checkpoint's own "
                         "filename (best.ckpt/best.pt -> full, best_<label>.* -> <label>), matching "
                         "how the trainers name them -- pass explicitly to override.")
    ap.add_argument("--nam", default=None,
                    help="pnam-train checkpoints only: the .param.nam to render, instead of the "
                         "one derived from the checkpoint's recorded output path")
    ap.add_argument("--pnam-render", default=None,
                    help="pnam-render binary (default: $PNAM_RENDER, then PATH)")
    args = ap.parse_args()

    try:
        fmt = detect_format(args.checkpoint)
        if fmt == FORMAT_CPP:
            infer_cpp(args)
        else:
            infer_torch(args)
    except CheckpointError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
