#!/usr/bin/env python3
"""Do the shards of one dataset come from the same settings? Each shard's config.json carries a render_fingerprint
(gen_dataset_from_schx.py); merging shards that differ would put unlike audio under one config.json.

  shard_fingerprints.py CONFIG.json [CONFIG.json ...]     exit 1 when they differ
"""
import hashlib
import json
import sys
from pathlib import Path

# Differences that are reported, not refused. Emitted tables are a speed option: output within the solver tolerance. Their library files
# differ between platforms by construction, so only their presence is recorded.
SOFT = ("acm.emitted_tables",)


def _flat(fp: dict) -> dict:
    out = {}
    for k, v in fp.items():
        if k in ("acm", "solver", "renderer") and isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            out[k] = v
    return out


def compare(config_paths) -> "tuple[list, list, list]":
    """(settings that differ and block a merge, ones that differ but do not, config files with no fingerprint)."""
    fps, without = [], []
    for p in config_paths:
        try:
            fps.append(_flat(json.loads(Path(p).read_text())["render_fingerprint"]))
        except (OSError, ValueError, KeyError):
            without.append(str(p))
    diff = sorted({k for fp in fps[1:] for k in set(fp) | set(fps[0]) if fp.get(k) != fps[0].get(k)})
    return [k for k in diff if k not in SOFT], [k for k in diff if k in SOFT], without


def acmod_digest(schx) -> str:
    """The identity of the circuit file beside `schx`, as a fleet worker and the controller compare it."""
    try:
        return "acmod=" + hashlib.sha256(Path(schx).expanduser().with_suffix(".acmod").read_bytes()).hexdigest()[:16]
    except OSError:
        return "acmod=missing"


def report(config_paths, out=print) -> bool:
    """Print what differs; True when the shards may be merged."""
    blocking, soft, without = compare(config_paths)
    if without:
        out(f"  note: no render_fingerprint in {len(without)} shard config(s): they cannot be compared")
    if soft:
        out(f"  WARNING: shards differ in {', '.join(soft)} (merged anyway: same audio within the solver tolerance)")
    if blocking:
        out(f"  ERROR: shards were rendered with different settings ({', '.join(blocking)}): NOT merging. "
            "Bring the workers to the same renderer, circuit and input, and render the odd shard again into an empty directory.")
    return not blocking


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(0 if report(sys.argv[1:]) else 1)
