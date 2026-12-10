"""ckpt_format.py -- one place that knows how to tell the two training-checkpoint formats apart.

  * pnam-train (C++ trainer): best.ckpt. Starts with the magic b"PNAMCKP1", then a little-endian
    uint64 header length, then a JSON header (widths, args, optimizer, scheduler, ...), then raw
    float32 weight blobs. Reading the header needs no torch.
  * param_train.py (torch): best.pt. A torch pickle/zip. Only torch can read its contents.

Stdlib only, so release_run.sh and the C++ inference path can import it without torch.
"""

import json
import struct
from pathlib import Path

PNAM_CKPT_MAGIC = b"PNAMCKP1"
FORMAT_CPP = "cpp"
FORMAT_TORCH = "torch"


class CheckpointError(ValueError):
    """The file is not a checkpoint this module can read."""


def detect_format(path) -> str:
    """'cpp' if the file starts with the pnam-train magic, 'torch' for a .pt file.

    The magic is checked on the bytes, not the name, so a renamed C++ checkpoint is still
    read as C++. A .pt file is never opened here: torch decides what is inside it."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(len(PNAM_CKPT_MAGIC))
    if head == PNAM_CKPT_MAGIC:
        return FORMAT_CPP
    if path.suffix == ".pt":
        return FORMAT_TORCH
    raise CheckpointError(f"{path}: not a pnam-train checkpoint (no PNAMCKP1 magic) and not a .pt file")


def read_cpp_header(path) -> dict:
    """The JSON header of a pnam-train checkpoint. The weight blobs after it are not read."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(len(PNAM_CKPT_MAGIC)) != PNAM_CKPT_MAGIC:
            raise CheckpointError(f"{path}: not a pnam-train checkpoint (bad magic)")
        (n,) = struct.unpack("<Q", f.read(8))
        raw = f.read(n)
    if len(raw) != n:
        raise CheckpointError(f"{path}: header is truncated (wanted {n} bytes, got {len(raw)})")
    return json.loads(raw)


def cpp_widths(header: dict) -> list[int]:
    return [int(w) for w in header["widths"]]


def cpp_args(header: dict) -> dict:
    """The run's own argument dict, as the trainer saved it."""
    return header.get("args", {})


def tier_labels(widths) -> list[str]:
    """Tier labels for a slimmable model. Same rule as param_train's SlimmableParametricA2
    .tier_labels() and the C++ trainer's tierLabels(): one width is 'full'; otherwise the
    first tier is 'lite', the last is 'full', and any middle tier is 'w<N>'."""
    widths = list(widths)
    n = len(widths)
    if n == 0:
        raise ValueError("no widths: a checkpoint with no tiers has no labels")
    if n == 1:
        return ["full"]
    return ["lite" if i == 0 else "full" if i == n - 1 else f"w{w}" for i, w in enumerate(widths)]


def tier_width(widths, label: str) -> int:
    """The channel width of a tier label, for pnam-render --tier."""
    labels = tier_labels(widths)
    if label not in labels:
        raise ValueError(f"tier {label!r} is not in {labels}")
    return int(list(widths)[labels.index(label)])
