#!/usr/bin/env python3
"""Synthesize a training input signal (48 kHz mono float32), fully synthetic and deterministic.

The signal is a shuffled sequence of short segments, so that any stretch of it (including the parts a trainer holds out
for validation) mixes kinds of content and levels:

  sweeps      logarithmic sine sweeps, up and down, 20 Hz to 20 kHz
  noise       white, pink and band-limited noise, steady, in bursts, or swelling
  strings     plucked-string notes, chords and muted notes (Karplus-Strong), 40 Hz to 1.3 kHz
  tones       sine, multi-tone and sawtooth sustained while the level moves across a wide range
  transients  impulses, steps and square bursts with varied edges
  silence     short gaps

In addition, a block of hard transients out of silence (full-scale single-sample impulses of both signs, a full-scale
step, and square bursts that start abruptly) is placed at even intervals, so that every file has them whatever the seed.

Each segment draws its own peak level, from near silence to full scale. No recorded audio is used.

This is the pipeline's default input. The tools write it to examples/training_signal_v1.wav the first time they need it;
any other 48 kHz sweep or DI recording can be passed instead. The same machine always writes the same bytes; another
platform can differ by a rounding step, so a run spread over several machines should send them one copy (--sync-file).

usage: make_training_signal.py OUT.wav [--minutes 3.17] [--seed 1]
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, sosfilt

SR = 48000
DEFAULT_INPUT = "examples/training_signal_v1.wav"  # the version in the name changes whenever the audio does
# share of the total length given to each kind of segment
SHARES = {"sweeps": 0.13, "noise": 0.19, "strings": 0.40, "tones": 0.17, "transients": 0.09, "silence": 0.02}


def samples(seconds):
    return int(round(seconds * SR))


def level(rng, low=-54.0):
    """A peak level in dBFS between `low` and 0: mostly the upper half, now and then exactly full scale."""
    return 0.0 if rng.random() < 0.04 else low * rng.beta(1.3, 2.4)


def fade(x, ms=4.0):
    n = min(samples(ms / 1000), len(x) // 2)
    ramp = np.linspace(0.0, 1.0, n)
    x[:n] *= ramp
    x[len(x) - n:] *= ramp[::-1]
    return x


def at_level(x, db):
    peak = np.max(np.abs(x))
    return x if peak == 0 else x * (0.99 * 10 ** (db / 20) / peak)


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def sweep(rng):
    n = samples(rng.uniform(1.0, 3.0))
    f0, f1 = rng.uniform(20, 60), rng.uniform(8000, 20000)
    if rng.random() < 0.5:
        f0, f1 = f1, f0
    freq = f0 * (f1 / f0) ** (np.arange(n) / n)
    return at_level(fade(np.sin(2 * np.pi * np.cumsum(freq) / SR)), level(rng, -45))


def noise(rng):
    n = samples(rng.uniform(0.6, 2.5))
    x = rng.standard_normal(n)
    kind = rng.integers(3)
    if kind == 1:    # pink: a 3 dB per octave tilt
        spectrum = np.fft.rfft(x)
        spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
        spectrum[:int(20 * n / SR) + 1] = 0  # nothing below 20 Hz
        x = np.fft.irfft(spectrum, n)
    elif kind == 2:  # band-limited
        low = log_uniform(rng, 30, 5000)
        high = min(low * log_uniform(rng, 1.5, 12), 22000)
        x = sosfilt(butter(4, [low, high], "bandpass", fs=SR, output="sos"), x)
    shape = rng.integers(3)
    t = np.arange(n) / SR
    if shape == 1:   # bursts
        rate = rng.uniform(3, 10)
        x = x * np.exp(-((t * rate) % 1.0) * rng.uniform(2, 9))
    elif shape == 2:  # swell, in decibels
        db = np.linspace(rng.uniform(-45, -20), 0.0, n)
        x = x * 10 ** ((db[::-1] if rng.random() < 0.5 else db) / 20)
    return at_level(fade(x), level(rng))


def pluck(rng, freq, n, decay_s, brightness):
    """Karplus-Strong string: a filtered noise burst circulating in a damped delay line."""
    period = max(2, int(round(SR / freq - 0.5)))
    burst = np.zeros(n)
    length = min(period, n)
    burst[:length] = lfilter([brightness], [1, brightness - 1], rng.uniform(-1, 1, length))
    gain = min(0.9995, 10 ** (-3 / (decay_s * freq)))  # -60 dB after decay_s
    a = np.zeros(period + 2)
    a[0] = 1.0
    a[period] = a[period + 1] = -0.5 * gain
    return lfilter([1.0], a, burst)


def strings(rng):
    n = samples(rng.uniform(1.0, 3.0))
    x = np.zeros(n)
    muted = rng.random() < 0.2
    brightness = rng.uniform(0.15, 1.0)
    at = 0
    while at < n - samples(0.05):
        root = log_uniform(rng, 60, 900)
        ratios = [1.0]
        if rng.random() < 0.35:  # a chord, strummed
            ratios += list(rng.choice([1.25, 1.2, 1.335, 1.5, 2.0, 2.52, 3.0], size=rng.integers(1, 4), replace=False))
        velocity = 10 ** (rng.uniform(-12, 0) / 20)
        for i, ratio in enumerate(ratios):
            start = at + i * samples(rng.uniform(0.0, 0.012))
            if start >= n:
                break
            decay = rng.uniform(0.08, 0.25) if muted else rng.uniform(0.7, 4.0)
            note = pluck(rng, min(root * ratio, 1300), n - start, decay, brightness)
            x[start:] += velocity * note / (np.max(np.abs(note)) + 1e-12)
        at += samples(log_uniform(rng, 0.07, 1.1))
    return at_level(fade(x), level(rng, -50))


def tones(rng):
    n = samples(rng.uniform(1.0, 2.5))
    t = np.arange(n) / SR
    kind = rng.integers(3)
    if kind == 0:    # one sine
        x = np.sin(2 * np.pi * log_uniform(rng, 40, 6000) * t)
    elif kind == 1:  # several unrelated partials
        x = sum(rng.uniform(0.2, 1.0) * np.sin(2 * np.pi * log_uniform(rng, 50, 7000) * t + rng.uniform(0, 2 * np.pi))
                for _ in range(rng.integers(2, 6)))
    else:            # sawtooth, band-limited by summing partials
        f = log_uniform(rng, 40, 500)
        x = sum(np.sin(2 * np.pi * k * f * t) / k for k in range(1, int(min(40, 20000 // f)) + 1))
    start, end = rng.uniform(-55, 0), rng.uniform(-55, 0)
    x = x * 10 ** (np.linspace(start, end, n) / 20)
    return at_level(fade(x), level(rng, -40))


def transients(rng):
    n = samples(rng.uniform(0.5, 1.2))
    x = np.zeros(n)
    kind = rng.integers(3)
    if kind == 0:    # impulses of varied width and sign
        for at in range(samples(0.05), n - 100, samples(rng.uniform(0.08, 0.3))):
            x[at:at + rng.integers(1, 12)] = rng.choice([-1, 1]) * 10 ** (rng.uniform(-24, 0) / 20)
    elif kind == 1:  # steps held between random values
        at = 0
        while at < n:
            width = samples(log_uniform(rng, 0.0005, 0.04))
            x[at:at + width] = rng.uniform(-1, 1)
            at += width
    else:            # square bursts with edges from sharp to soft
        t = np.arange(n) / SR
        x = np.sign(np.sin(2 * np.pi * log_uniform(rng, 60, 3000) * t) + rng.uniform(-0.5, 0.5))
        edge = int(log_uniform(rng, 1, 40))
        x = np.convolve(x, np.ones(edge) / edge, "same")
        x *= (t * rng.uniform(2, 6)) % 1.0 < rng.uniform(0.3, 0.9)
    # squares and steps stop short of full scale: a rail-to-rail flip is a far harder edge than recordings contain
    return at_level(x, level(rng, -30) if kind == 0 else level(rng, -30) - 4.0)


def silence(rng):
    return np.zeros(samples(rng.uniform(0.2, 0.6)))


def hard_hits(rng):
    """The sharpest events, each from silence and without any fade."""
    gap = lambda: np.zeros(samples(rng.uniform(0.08, 0.15)))
    parts = [gap()]
    for sign in (1.0, -1.0):  # single-sample impulses at full scale
        parts += [np.array([sign * 0.99]), gap()]
    step = np.full(rng.integers(10, 60), rng.choice([-0.99, 0.99]))  # one held full-scale step
    parts += [step, gap()]
    for amp in (rng.uniform(0.25, 0.45), rng.uniform(0.55, 0.62)):  # square bursts: one moderate, one loud
        t = np.arange(samples(rng.uniform(0.1, 0.35))) / SR
        x = amp * np.sign(np.sin(2 * np.pi * log_uniform(rng, 100, 1500) * t) + 1e-9)
        edge = int(rng.choice([1, 3, 15]))
        x[len(x) // 2:] *= -1 if rng.random() < 0.5 else 1
        parts += [np.convolve(x, np.ones(edge) / edge)[:len(x)], gap()]
    return np.concatenate(parts)


HARD_HIT_BLOCKS = 8


MAKERS = {"sweeps": sweep, "noise": noise, "strings": strings, "tones": tones, "transients": transients,
          "silence": silence}


def training_signal(minutes=3.17, seed=1):
    rng = np.random.default_rng(seed)
    total = samples(minutes * 60)
    blocks = max(2, int(round(HARD_HIT_BLOCKS * minutes / 3.17)))
    hits = [hard_hits(rng) for _ in range(blocks)]
    rest = total - sum(len(h) for h in hits)
    segments = []
    for name, share in SHARES.items():
        filled = 0
        while filled < share * rest:
            segment = MAKERS[name](rng)
            segments.append(segment)
            filled += len(segment)
    sequence = [segments[i] for i in rng.permutation(len(segments))]
    # put the hard-hit blocks at even times (the shuffled segments overrun a little, and the end is cut off)
    out, at, placed = [], 0, 0
    for segment in sequence:
        if placed < blocks and at >= (placed + 0.5) * total / blocks:
            out.append(hits[placed])
            at += len(hits[placed])
            placed += 1
        out.append(segment)
        at += len(segment)
    x = np.concatenate(out + hits[placed:])
    if len(x) < total:
        x = np.concatenate([x, np.zeros(total - len(x))])
    return np.clip(x[:total], -0.99, 0.99).astype(np.float32)


def ensure_default_input(path):
    """Write the default input if `path` names it and it does not exist yet; any other path is left alone."""
    if path is None:
        return
    p = Path(path).expanduser()
    if p.exists() or p.resolve() != (Path(__file__).resolve().parent / DEFAULT_INPUT).resolve():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    partial = p.with_name(f"{p.stem}.{os.getpid()}.part.wav")  # parallel jobs may arrive together
    wavfile.write(partial, SR, training_signal())
    os.replace(partial, p)
    print(f"Wrote the default training input to {p}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--minutes", type=float, default=3.17)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    x = training_signal(args.minutes, args.seed)
    wavfile.write(args.out, SR, x)  # float32; unlike libsndfile, stamps no time into the file
    print(f"{args.out}: {len(x) / SR:.1f} s, peak {np.max(np.abs(x)):.2f}, "
          f"rms {20 * np.log10(np.sqrt(np.mean(x.astype(float) ** 2))):.1f} dBFS")


if __name__ == "__main__":
    main()
