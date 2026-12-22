#!/usr/bin/env python3
"""make_noise_staircase.py -- write a license-free broadband white-noise burst source for build_excitation.py.

Instant-onset noise bursts: a three-step staircase (0.25 / 0.5 / 1.0 of full scale, 1 s each, 1 s gaps), then short
80 ms, 80 ms (half level), 300 ms and 20 ms bursts. Flat spectrum out to Nyquist, so it exercises the energy above
4 kHz arriving as a steep edge -- the signal that made the Dumble r2 model run away. Use it with:

  prepare_excitation.py ... --noise-burst-src noise_staircase.wav --noise-burst-window 0,14 --noise-burst-peak auto

Deterministic per --seed.
"""
import argparse

import numpy as np
import soundfile as sf

SR = 48000


def make(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = np.zeros(SR * 14, np.float32)

    def burst(t0, dur, gain):
        x = rng.standard_normal(int(dur * SR)).astype(np.float32)
        x /= np.abs(x).max()
        n[int(t0 * SR):int(t0 * SR) + len(x)] = gain * x

    for i, g in enumerate((0.25, 0.5, 1.0)):
        burst(1 + i * 2, 1.0, g)
    burst(7, 0.08, 1.0)
    burst(8.5, 0.08, 0.5)
    burst(10, 0.3, 1.0)
    burst(11.5, 0.02, 1.0)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="noise_staircase.wav")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sf.write(a.output, make(a.seed), SR, subtype="FLOAT")
    print(f"wrote {a.output} (14 s, 48 kHz, float)")


if __name__ == "__main__":
    main()
