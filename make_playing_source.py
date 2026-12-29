#!/usr/bin/env python3
"""Synthesize the playing-style source clip: plucked notes, strummed chords, palm mutes, bass, held notes with bends and
vibrato, and a little sweep and noise. Everything is generated here; no recording of anyone playing is read.

Each second is given the loudness and crest factor of one second of a level reference, shuffled. The reference is our own
examples/synthetic-sweep.wav by default, so only the kind of material differs from that file.

    python make_playing_source.py OUT.wav [--seed 1] [--levels-from OTHER.wav]

prepare_excitation.py uses this when no --sweep-file is given. docs/level-policy-findings.md has the measurements: lower
ESR than the synthetic sweep on a DS-1 and a Twin Reverb, no gain on a TS-9.
"""
import argparse

import numpy as np
import soundfile as sf

SR = 48000
PEAK = 0.99
# (RMS dBFS, crest dB) of each whole second of the synthetic sweep this tool was measured with (tools that build
# examples/synthetic-sweep.wav; that file is not in the repository, so the numbers are kept here).
LEVELS = [
    (-34.4921, 3.0217), (-34.4826, 3.0123), (-36.5358, 18.623), (-28.6595, 18.1493), (-24.2332, 12.7979), (-39.4758, 18.5108),
    (-43.0547, 20.4706), (-40.9111, 18.1633), (-42.7756, 16.4914), (-27.7421, 19.926), (-34.1196, 32.4256), (-19.7759, 17.1542),
    (-28.7574, 7.1416), (-21.3346, 21.3346), (-10.6598, 6.4243), (-35.9551, 17.8177), (-38.7868, 21.8634), (-49.8965, 20.0194),
    (-60.0, 17.205), (-17.539, 16.0407), (-8.4288, 6.7917), (-9.9483, 6.7873), (-12.9872, 8.3334), (-13.5416, 3.0097),
    (-16.2611, 5.7292), (-33.6404, 10.3431), (-38.3271, 7.5956), (-37.752, 3.0121), (-25.7267, 20.5079), (-26.86, 22.4934),
    (-23.6153, 17.6088), (-19.3519, 19.3519), (-18.9639, 16.6262), (-32.5549, 15.6918), (-34.5424, 17.0867), (-35.9535, 35.9535),
    (-12.6348, 12.6348), (-36.0901, 36.0901), (-37.5385, 11.9717), (-45.8291, 22.1112), (-40.7107, 14.001), (-22.3107, 12.6209),
    (-59.9824, 11.4101), (-45.2115, 16.2416), (-49.901, 16.3285), (-45.9654, 12.387), (-45.9488, 12.4455), (-22.7315, 15.8958),
    (-33.1282, 18.2485), (-38.4062, 20.7331), (-17.1859, 14.5672), (-17.8017, 12.5826), (-28.7739, 18.7925), (-34.8692, 23.5084),
    (-51.5197, 32.3489), (-39.9274, 23.9304), (-37.4699, 16.1701), (-28.8821, 7.7026), (-24.1881, 3.0087), (-31.6988, 31.6988),
    (-9.9188, 9.9188), (-23.0746, 5.9721), (-24.2245, 8.3986), (-16.0065, 10.0251), (-14.69, 12.1945), (-60.0, 33.607),
    (-51.7528, 24.3961), (-50.2458, 22.0099), (-47.7782, 21.2322), (-40.435, 18.4311), (-49.6096, 19.4183), (-42.0203, 19.584),
    (-50.2609, 36.9924), (-26.0047, 14.7005), (-34.3385, 3.0095), (-37.9314, 6.6024), (-44.1764, 5.8335), (-40.2911, 9.0109),
    (-43.256, 13.1152), (-22.8611, 21.787), (-18.8607, 16.2681), (-23.5696, 23.4277), (-20.9974, 15.8602), (-27.325, 15.0188),
    (-28.3059, 28.3059), (-11.8454, 11.8454), (-30.9672, 20.0266), (-30.2048, 19.1459), (-28.547, 9.7482), (-23.5536, 14.8098),
    (-22.3584, 13.9589), (-20.783, 15.1092), (-24.3736, 7.7054), (-36.846, 8.1556), (-51.1999, 15.9101), (-53.6521, 18.7614),
    (-52.1193, 20.5817), (-41.6553, 16.5771), (-38.3378, 15.0516), (-37.7103, 18.5671), (-34.9338, 19.3101), (-30.8842, 8.6049),
    (-15.4874, 10.8441), (-19.2216, 10.7282), (-20.8431, 8.1952), (-26.9091, 13.5438), (-29.3412, 23.6044), (-13.7903, 13.7903),
    (-12.1019, 7.1612), (-8.1932, 4.6829), (-8.8512, 5.341), (-25.8779, 15.597), (-23.5987, 21.3366), (-21.172, 7.2697),
    (-31.6167, 3.0128), (-32.017, 3.4131), (-59.6404, 25.4063), (-12.3734, 8.8211), (-11.5474, 8.7796), (-33.6558, 13.2313),
    (-35.1589, 14.2931), (-30.8977, 11.5304), (-25.0099, 5.7123), (-59.9177, 20.5036), (-54.0205, 18.2376), (-18.7836, 16.0273),
    (-17.9, 15.8362), (-19.5442, 16.7916), (-30.9165, 21.4076), (-26.4942, 21.3519), (-60.0, 24.7756), (-10.7067, 10.7067),
    (-40.7052, 19.6273), (-49.3322, 26.4538), (-51.0789, 27.9484), (-42.8904, 28.0663), (-19.7081, 17.2877), (-26.8924, 19.3206),
    (-28.3031, 6.5694), (-17.0215, 5.9635), (-19.4357, 8.3777), (-13.7591, 9.0854), (-9.2148, 4.5411), (-16.2642, 16.2642),
    (-18.0535, 16.3398), (-13.5634, 5.0603), (-14.4365, 3.0109), (-17.6185, 6.1929), (-32.8227, 17.5099), (-34.5337, 18.578),
    (-34.9721, 20.3995), (-35.3365, 3.0119), (-38.0257, 5.7011), (-59.3351, 22.2566), (-35.6626, 35.6626), (-7.9404, 3.7445),
    (-50.9728, 27.4959), (-43.8353, 18.1652), (-36.1082, 8.8822), (-30.8321, 3.0104), (-30.83, 3.0083), (-33.2097, 5.3879),
    (-42.6614, 24.1596), (-53.8747, 26.0043), (-30.1943, 13.8268), (-29.6007, 22.5367), (-34.1649, 21.7873), (-46.0991, 20.4641),
    (-33.0109, 16.2754), (-24.5272, 16.5637), (-44.8232, 16.7714), (-29.051, 17.9413), (-18.9003, 16.6979), (-29.6723, 13.7522),
    (-26.1659, 3.0108), (-26.1661, 3.011), (-46.4349, 37.0801), (-32.1166, 13.0893), (-38.4942, 12.2785), (-18.3503, 18.3503),
    (-10.7021, 7.4038), (-22.3159, 17.8378), (-24.3795, 18.8278), (-23.2806, 17.4275), (-39.8352, 17.5354), (-27.4703, 16.6616),
    (-42.8359, 25.1454), (-21.41, 10.2008), (-18.9542, 3.0108), (-18.9604, 3.017),
]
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


def synthesize(levels_from=None, seed=1):
    """The clip as float32 at PEAK: one second for each whole second of `levels_from`, with its level and crest."""
    if levels_from is None:
        pairs = list(LEVELS)
    else:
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
    ap.add_argument("--levels-from", default=None,
                    help="48 kHz WAV whose per-second level and crest are copied (default: the values stored here)")
    args = ap.parse_args()
    y = synthesize(args.levels_from, args.seed)
    sf.write(args.output, y, SR, subtype="FLOAT")
    print(f"wrote {args.output}: {len(y) / SR:.0f} s of playing-style material, peak {np.abs(y).max():.3f}")


if __name__ == "__main__":
    main()
