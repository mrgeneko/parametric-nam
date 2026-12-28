#!/usr/bin/env python3
"""Synthesize the playing-style source clip: plucked notes, strummed chords, palm mutes, bass, held notes with bends and
vibrato, and a little sweep and noise. Everything is generated here; no recording of anyone playing is read.

Each second is given the loudness and crest factor of one second of a level reference, shuffled. The reference is our own
examples/synthetic-sweep.wav by default, so only the kind of material differs from that file.

    python make_playing_source.py OUT.wav [--seed 1] [--levels-from examples/synthetic-sweep.wav]

prepare_excitation.py uses this when no --sweep-file is given. docs/level-policy-findings.md has the measurements: lower
ESR than the synthetic sweep on a DS-1 and a Twin Reverb, no gain on a TS-9.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
PEAK = 0.99
LEVELS_FROM = Path(__file__).resolve().parent / "examples" / "synthetic-sweep.wav"
KINDS = ["notes", "chords", "mutes", "bass", "sustain", "sweep", "noise"]
WEIGHTS = [0.30, 0.22, 0.14, 0.14, 0.12, 0.04, 0.04]


def tone(rng, f0, dur, mute=False, bend=0.0, vib=0.0):
    """One plucked note: decaying, slightly inharmonic partials plus a short pick noise."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    glide = 2 ** ((bend * np.clip((t - 0.1) / 0.25, 0, 1)
                   + vib * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.3, 0, 1)) / 12)
    phase = 2 * np.pi * np.cumsum(f0 * glide) / SR
    pick = rng.uniform(0.08, 0.3)
    base = rng.uniform(12, 30) if mute else rng.uniform(0.7, 3.0)
    bright = rng.uniform(0.9, 1.6)
    y = np.zeros(n)
    for k in range(1, 31):
        h = k * np.sqrt(1 + 6e-5 * k * k)
        if f0 * h > 9000:
            break
        amp = abs(np.sin(np.pi * k * pick)) / k ** bright
        y += amp * np.exp(-t * base * (1 + 0.18 * k)) * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
    m = min(n, int(0.006 * SR))
    y[:m] += 0.15 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.0015 * SR))
    a = min(n, int(0.002 * SR))
    y[:a] *= np.linspace(0, 1, a)
    r = min(n, int(0.008 * SR))
    y[-r:] *= np.linspace(1, 0, r)
    return y


def hz(semitones_above_e2):
    return 82.41 * 2 ** (semitones_above_e2 / 12)


def add(buf, at, y):
    end = min(len(buf), at + len(y))
    if end > at:
        buf[at:end] += y[:end - at]


def phrase(rng, kind, n):
    """n samples of one kind of playing."""
    y = np.zeros(n)
    at = 0
    if kind == "sweep":
        t = np.arange(n) / SR
        f0, f1 = 30.0, rng.uniform(3000, 12000)
        k = np.log(f1 / f0) / (n / SR)
        return np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k) * np.linspace(0.3, 1, n)
    if kind == "noise":
        while at < n:
            m = int(rng.uniform(0.05, 0.25) * SR)
            burst = np.convolve(rng.standard_normal(m), np.ones(6) / 6, "same")
            add(y, at, burst * np.exp(-np.arange(m) / (0.3 * m)))
            at += m + int(rng.uniform(0.02, 0.2) * SR)
        return y
    root = int(rng.integers(0, 17))
    while at < n:
        if kind == "notes":
            step = rng.uniform(0.12, 0.45)
            f = hz(root + int(rng.choice([0, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24])))
            add(y, at, tone(rng, f, step * rng.uniform(1.0, 2.5)))
        elif kind == "chords":
            step = rng.uniform(0.25, 0.9)
            shape = [[0, 7, 12], [0, 7, 12, 16, 19], [0, 7, 12, 15, 19], [0, 7, 10, 16]][rng.integers(4)]
            r = root % 12 + int(rng.choice([0, 3, 5, 7]))
            strum = rng.uniform(0.004, 0.025)
            for i, s in enumerate(shape):
                add(y, at + int(i * strum * SR), tone(rng, hz(r + s), step * 1.4) * rng.uniform(0.6, 1))
        elif kind == "mutes":
            step = rng.uniform(0.11, 0.22)
            r = int(rng.choice([0, 0, 0, 1, 3, 5]))
            for s in (0, 7, 12):
                add(y, at, tone(rng, hz(r + s), 0.18, mute=True))
        elif kind == "bass":
            step = rng.uniform(0.2, 0.6)
            f = hz(int(rng.choice([0, 3, 5, 7, 10, 12]))) / 2
            add(y, at, tone(rng, f, step * 1.6))
        else:   # sustain: held notes with bends and vibrato
            step = rng.uniform(0.8, 2.0)
            f = hz(root + int(rng.integers(12, 25)))
            add(y, at, tone(rng, f, step, bend=rng.choice([0, 0, 1, 2]), vib=rng.uniform(0, 0.4)) )
        at += int(step * rng.uniform(0.9, 1.1) * SR)
    return y


def stats(y):
    b = y[:len(y) // SR * SR].reshape(-1, SR)
    r = np.sqrt((b ** 2).mean(1)) + 1e-12
    return 20 * np.log10(r), 20 * np.log10(np.abs(b).max(1) + 1e-12) - 20 * np.log10(r)


def one_second(rng, y, rms_db, crest_db):
    """Reshape one second to the wanted crest (soft clip to lower it, power law to raise it), then level it."""
    y = y / (np.abs(y).max() + 1e-12)
    crest = lambda v: 20 * np.log10(np.abs(v).max() / (np.sqrt((v ** 2).mean()) + 1e-12) + 1e-12)
    lower = crest(y) > crest_db
    lo, hi = (0.01, 200.0) if lower else (1.0, 8.0)
    shape = (lambda d: np.tanh(d * y) / np.tanh(d)) if lower else (lambda p: np.sign(y) * np.abs(y) ** p)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if (crest(shape(mid)) > crest_db) == lower:
            lo = mid
        else:
            hi = mid
    v = shape(np.sqrt(lo * hi))
    return v * PEAK * 10 ** (rms_db / 20) / (np.sqrt((v ** 2).mean()) + 1e-12)


def synthesize(levels_from=LEVELS_FROM, seed=1):
    """The clip as float32 at PEAK: one second for each whole second of `levels_from`, with its level and crest."""
    x, sr = sf.read(str(levels_from), dtype="float64")
    if sr != SR:
        raise ValueError(f"{levels_from}: {sr} Hz, need {SR}")
    if x.ndim > 1:
        x = x[:, 0]
    rms, crest = stats(x / np.abs(x).max())
    pairs = [(max(r, -60.0), c) for r, c in zip(rms, crest)]
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    edge = np.linspace(0, 1, int(0.003 * SR))
    out, at = [], 0
    while at < len(pairs):
        length = min(int(rng.integers(1, 5)), len(pairs) - at)
        raw = phrase(rng, str(rng.choice(KINDS, p=WEIGHTS)), length * SR)
        for s in range(length):
            r, c = pairs[at + s]
            v = np.clip(one_second(rng, raw[s * SR:(s + 1) * SR], r, max(min(c, -r - 0.1), 1.0)), -PEAK, PEAK)
            v[:len(edge)] *= edge
            v[-len(edge):] *= edge[::-1]
            out.append(v)
        at += length
    y = np.concatenate(out)
    return (y * (PEAK / np.abs(y).max())).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--levels-from", default=str(LEVELS_FROM), help="48 kHz WAV whose per-second level and crest are copied")
    args = ap.parse_args()
    y = synthesize(args.levels_from, args.seed)
    sf.write(args.output, y, SR, subtype="FLOAT")
    print(f"wrote {args.output}: {len(y) / SR:.0f} s of playing-style material, peak {np.abs(y).max():.3f}")


if __name__ == "__main__":
    main()
