#!/usr/bin/env python3
"""Shorten a --sweep-file by KEEPING THE CONTENT THAT DIFFERS, not by taking a prefix.

build_excitation.py's --sweep-dur keeps the first N seconds. A long sweep varies over its length (here: level from
-31 to -14 dBFS per 10 s, spectral centre from 190 Hz to 9.8 kHz), so a prefix drops whole regions: the bass-heavy
and treble-heavy stretches in particular. This tool cuts the file into short blocks, describes each by its level and
its energy in log-spaced frequency bands, and keeps the set of blocks that best represents all of them:

  1. k-means over the block descriptors; keep the block nearest each centre (the typical content), then
  2. farthest-first additions for the rest of the budget (the extremes a centre-based pick misses).

Kept blocks stay in their original time order and are joined with a short equal-power crossfade, so a join is not an
artificial hard attack. The report compares how well the kept set represents every original block against a prefix
and an every-Nth pick of the same length. Render time and dataset size scale with the excitation length, so this is
the cheapest way to cut cost without giving up coverage; it does not change how many crops training draws.

  python shorten_sweep.py IN.wav OUT.wav --target-dur 100 [--block-s 2] [--fade-ms 25] [--manifest OUT.json]
"""
import argparse
import json
import sys

import numpy as np

BAND_EDGES_HZ = (30, 80, 200, 500, 1200, 3000, 7000, 16000)


def block_features(x, sr, block_s):
    """(n_blocks, n_features): block RMS in dB, then energy per log-spaced band in dB relative to the block RMS.
    Silent blocks get a floor so the log never goes to -inf."""
    n = int(round(block_s * sr))
    nb = len(x) // n
    feats = []
    win = np.hanning(n)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    for i in range(nb):
        s = x[i * n:(i + 1) * n]
        rms = float(np.sqrt(np.mean(s ** 2)))
        rms_db = 20 * np.log10(rms + 1e-9)
        p = np.abs(np.fft.rfft(s * win)) ** 2
        tot = p.sum() + 1e-18
        row = [rms_db]
        for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:]):
            m = (freqs >= lo) & (freqs < hi)
            row.append(10 * np.log10(p[m].sum() / tot + 1e-9))
        feats.append(row)
    return np.asarray(feats, dtype=np.float64)


def _standardize(f):
    mu, sd = f.mean(axis=0), f.std(axis=0)
    return (f - mu) / np.where(sd > 1e-9, sd, 1.0)


def _kmeans(z, k, seed=0, iters=60):
    rng = np.random.default_rng(seed)
    c = z[rng.choice(len(z), size=k, replace=False)].copy()
    for _ in range(iters):
        d = ((z[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        new = np.array([z[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c


def select_blocks(feats, n_keep, seed=0):
    """Indices of the blocks to keep (sorted). 60% from k-means medoids, the rest farthest-first."""
    z = _standardize(feats)
    nb = len(z)
    n_keep = max(1, min(n_keep, nb))
    k = max(1, int(round(n_keep * 0.6)))
    centres = _kmeans(z, k, seed)
    chosen = []
    for c in centres:
        d = ((z - c) ** 2).sum(1)
        for j in np.argsort(d):
            if int(j) not in chosen:
                chosen.append(int(j))
                break
    while len(chosen) < n_keep:                       # farthest-first on what is still poorly represented
        dmin = np.min(((z[:, None, :] - z[chosen][None, :, :]) ** 2).sum(-1), axis=1)
        dmin[chosen] = -1.0
        chosen.append(int(dmin.argmax()))
    return sorted(chosen)


def coverage(feats, kept):
    """Distance from every original block to its nearest kept block, in standardized units: (mean, p95, max)."""
    z = _standardize(feats)
    d = np.sqrt(np.min(((z[:, None, :] - z[kept][None, :, :]) ** 2).sum(-1), axis=1))
    return float(d.mean()), float(np.percentile(d, 95)), float(d.max())


def join_blocks(x, sr, block_s, kept, fade_ms):
    """Concatenate the kept blocks in time order; adjacent kept blocks are already contiguous in the source and are
    copied as one run, every other join gets an equal-power crossfade."""
    n = int(round(block_s * sr))
    f = max(0, int(round(fade_ms * 1e-3 * sr)))
    runs = []
    for j in kept:
        if runs and j == runs[-1][1]:
            runs[-1][1] = j + 1
        else:
            runs.append([j, j + 1])
    out = None
    for a, b in runs:
        seg = x[a * n:b * n].astype(np.float64)
        if out is None:
            out = seg
            continue
        if f and len(out) > f and len(seg) > f:
            t = np.linspace(0, np.pi / 2, f)
            out[-f:] = out[-f:] * np.cos(t) + seg[:f] * np.sin(t)
            out = np.concatenate([out, seg[f:]])
        else:
            out = np.concatenate([out, seg])
    return out.astype(np.float32), runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--target-dur", type=float, required=True, help="seconds to keep (approximate; whole blocks)")
    ap.add_argument("--block-s", type=float, default=2.0)
    ap.add_argument("--fade-ms", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default=None, help="write the kept time ranges and coverage numbers here (JSON)")
    args = ap.parse_args(argv)

    import soundfile as sf
    x, sr = sf.read(args.input, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    feats = block_features(x, sr, args.block_s)
    nb = len(feats)
    n_keep = max(1, int(round(args.target_dur / args.block_s)))
    if n_keep >= nb:
        sys.exit(f"--target-dur {args.target_dur} s is not shorter than the file ({nb * args.block_s:g} s of whole blocks)")
    kept = select_blocks(feats, n_keep, args.seed)
    y, runs = join_blocks(x, sr, args.block_s, kept, args.fade_ms)
    sf.write(args.output, y, sr, subtype="FLOAT")

    prefix = list(range(n_keep))
    every = sorted({int(round(i * (nb - 1) / (n_keep - 1))) for i in range(n_keep)}) if n_keep > 1 else [0]
    report = {"source_s": nb * args.block_s, "kept_s": len(kept) * args.block_s, "blocks": [nb, len(kept)],
              "runs_s": [[a * args.block_s, b * args.block_s] for a, b in runs],
              "coverage_mean_p95_max": {"selected": coverage(feats, kept), "prefix": coverage(feats, prefix),
                                        "every_nth": coverage(feats, every)}}
    for name, (m, p95, mx) in report["coverage_mean_p95_max"].items():
        print(f"  coverage ({name:9}): mean {m:.2f}  p95 {p95:.2f}  worst {mx:.2f}  (distance to nearest kept block, "
              f"standardized units; lower is better)")
    print(f"kept {len(kept)} of {nb} blocks ({len(kept) * args.block_s:g} s of {nb * args.block_s:g} s) in {len(runs)} runs "
          f"-> {args.output} ({len(y) / sr:.1f} s after crossfades)")
    if args.manifest:
        json.dump(report, open(args.manifest, "w"), indent=2)


if __name__ == "__main__":
    main()
