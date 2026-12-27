#!/usr/bin/env python3
"""Compare the weights that diverged at a rollback with the snapshot that was restored.

pnam-train writes, at every rollback (unless --no-dump-rollbacks), two checkpoints beside the others:
    <checkpoint-dir>/diverged_<epoch>.ckpt   the weights at the epoch that tripped the guard
    <checkpoint-dir>/restored_<epoch>.ckpt   the snapshot put back (its epoch is in the header)

    python rollback_diff.py CKPT_DIR/diverged_33.ckpt CKPT_DIR/restored_33.ckpt [--top 12]

Reports how far the weights moved (relative L2, largest single change), where the change is concentrated (the
fraction of the squared change held by the largest 1% of weights, and the largest few by index), how that compares
with the weights' own scale, and the optimizer state (Adam's second moment) at those indices, since a weight that
moves a lot where v is tiny is one that a single large gradient step can throw. Without the layer layout the index
is the position in the flat weight vector; `pnam-train --trace-weights` gives the per-layer norms per epoch.

Reads single-tier checkpoints (one width) without spectral norm; others are reported as unsupported.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"PNAMCKP1"


def load(path):
    b = Path(path).read_bytes()
    if b[:8] != MAGIC:
        raise SystemExit(f"{path}: not a pnam checkpoint")
    (n,) = struct.unpack("<Q", b[8:16])
    header = json.loads(b[16:16 + n])
    body = b[16 + n:]
    widths = header.get("widths", [])
    nbest = sum(1 for h in header.get("has_best_state", []) if h)
    if len(widths) != 1 or header.get("spectral_sizes"):
        raise SystemExit(f"{path}: {len(widths)} tier(s) / spectral norm; this reader handles one tier without spectral norm")
    floats = len(body) // 4
    per = floats // (3 + nbest)
    if per * (3 + nbest) != floats:
        raise SystemExit(f"{path}: body size {len(body)} does not split into model, m, v and {nbest} best state(s)")
    a = np.frombuffer(body, dtype="<f4", count=floats)
    return {"header": header, "w": a[:per], "m": a[per:2 * per], "v": a[2 * per:3 * per]}


def compare(div, res, top=12):
    """The numbers behind the report, as a dict (the CLI prints them; the tests read them)."""
    if len(div["w"]) != len(res["w"]):
        raise SystemExit("the two checkpoints have different weight counts")
    w0 = res["w"].astype(np.float64)
    d = div["w"].astype(np.float64) - w0
    n0 = float(np.linalg.norm(w0))
    sq = d * d
    order = np.argsort(sq)[::-1]
    k = max(1, len(sq) // 100)
    out = {
        "epoch_diverged": div["header"].get("epoch"), "epoch_restored": res["header"].get("epoch"),
        "n": int(len(d)), "rel_l2": float(np.linalg.norm(d) / n0) if n0 else float("inf"),
        "max_abs_change": float(np.abs(d).max()), "median_abs_weight": float(np.median(np.abs(w0))),
        "top1pct_share": float(sq[order[:k]].sum() / sq.sum()) if sq.sum() > 0 else 0.0,
        "nonfinite": int((~np.isfinite(div["w"])).sum()),
        "worst": [],
    }
    for i in order[:top]:
        out["worst"].append({"index": int(i), "restored": float(w0[i]), "diverged": float(div["w"][i]), "change": float(d[i]),
                             "adam_v_restored": float(res["v"][i]), "adam_v_diverged": float(div["v"][i])})
    out["lr_diverged"] = div["header"].get("optimizer", {}).get("lr")
    out["lr_restored"] = res["header"].get("optimizer", {}).get("lr")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diverged")
    ap.add_argument("restored")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args(argv)
    r = compare(load(a.diverged), load(a.restored), a.top)
    print(f"diverged at epoch {r['epoch_diverged']}, restored the epoch-{r['epoch_restored']} snapshot; {r['n']} weights")
    print(f"  moved by {r['rel_l2']:.3%} of the restored weights' norm (relative L2); largest single change {r['max_abs_change']:.4g} "
          f"(median |weight| {r['median_abs_weight']:.3g})")
    print(f"  the largest 1% of changes hold {r['top1pct_share']:.1%} of the squared change; non-finite weights: {r['nonfinite']}")
    print(f"  {'index':>8} {'restored':>11} {'diverged':>11} {'change':>11} {'Adam v (restored)':>18} {'Adam v (diverged)':>18}")
    for x in r["worst"]:
        print(f"  {x['index']:>8} {x['restored']:>11.4g} {x['diverged']:>11.4g} {x['change']:>11.4g} {x['adam_v_restored']:>18.3g} {x['adam_v_diverged']:>18.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
