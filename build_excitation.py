#!/usr/bin/env python3
"""Build a device training excitation that actually covers the full input range.

NAMING (2026-09-10): TONE3000 calls this style of file a "sweep signal" (see
tone3000.com/create/capture) -- the term this tool now uses too, for what used to be called
the "--input"/"real" clip. --sweep-file is NOT necessarily a real-playing recording: e.g.
sweep-v3.wav (NAM's/TONE3000's standard capture sweep, ~22 dB crest) is itself a synthesized
capture sweep (frequency sweep + noise-staircase + calibration blips), not musical dynamics --
its high crest factor comes from that structure. A genuine real-playing recording works
equally well here and is not required to be this specific file. Separately, this tool ALSO
generates its own internal amplitude-stepped log sine tones -- those are called "chirps"
(--chirp-levels/--chirp-f0/--chirp-f1) specifically so the name does not collide
with --sweep-file, which is an unrelated, externally-supplied concept.

A high-crest --sweep-file clip samples its own loud region essentially never (<0.1% of time
within 6 dB of peak), so a model trained on it alone never learns the device's
saturation/blocking behavior and goes out-of-distribution when a hot input (upstream boost)
arrives. This concatenates:

  [ --sweep-file clip @ --sweep-peak ]       (dynamics/perceptual realism, mostly low level)
  [ amplitude-stepped log sine chirps ]      (dense level x frequency coverage of the loud region)
  [ short fade-out to zero ]

so the whole 0 -> --chirp-levels[-1] transfer, including the memory-dependent blocking region,
is genuinely learned. Under the V0dBFS=1V convention a sample value == drive volts, so pass
--chirp-levels in volts and set the max to the device's saturation/max-output point + headroom.
Written float32 so values >1.0 survive (they represent >1 V drive, which is legitimate).

LEADING SILENCE (--lead-silence-s, default 3.0): every render starts a `.tran` from a cold,
all-capacitors-at-0V initial condition, not the already-biased-up state a real (already
powered-on) device is always in. For a circuit with a slow-charging DC-blocking network (e.g.
a large output-coupling cap into a high-value pot -- the MOSFET-clipping pedal's C10/Volume-pot
leg has a ~5s RC time constant), starting real content at t=0 captures a genuine but
non-representative multi-second "circuit powering on" transient: measured directly on that
pedal (ngspice backend, see its ngspice-generator script in the private devices repo), a
sustained tone with no lead-in showed RMS slowly drifting for ~15s and then an ABRUPT jump to a
different steady value at ~16s -- neither of which a real, already-running pedal ever does.
Prepending 3s of silence before any real content let the circuit reach its true,
cold-start-independent operating bias first; every render taken after that showed the tone
snapping to a single stable, unchanging level within about a second of starting. Cheap fix,
not device-specific -- applied by default to every excitation this tool builds, silent segment
included in the file (not stripped after generation), so it also gives the DC bias network real
settling time before the `real` segment's own dynamics are what's being sampled. See internal
engineering notes and that pedal's own investigation for the concrete before/after traces this
was based on.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
# seconds per amplitude step of the chirp ladder. Was 3, raised to 6 (2026-09-16) alongside the --chirp-f0 floor drop so time per
# octave does not shrink: a log sweep spends time per OCTAVE, not per Hz, so widening 40-12000 Hz (8.23 octaves) to 15-12000 Hz
# (9.64 octaves) at 3 s would have cut density from 0.365 to 0.311 s/octave; 6 s raises it to 0.622.
CHIRP_DUR_S = 6.0
FADE_OUT_MS = 150.0   # tail fade on the whole composite


def _audio_provenance(path, x=None):
    """Same identity fields as gen_dataset_from_schx.py's input_provenance() (name/path/sha1 of the
    MONO SAMPLE BYTES/samplerate/frames/duration) -- deliberately duplicated, not imported,
    so this tool has no dependency on the harness and the two hashes stay independently
    verifiable against each other (same audio -> same hash, computed two different ways)."""
    if x is None:
        x, _ = sf.read(str(path), dtype="float32")
    mono = x if x.ndim == 1 else x.mean(axis=1)
    mono = np.asarray(mono, dtype=np.float32)
    return {
        "name": Path(path).name,
        "path": str(path),
        "audio_sha1": hashlib.sha1(mono.tobytes()).hexdigest(),
        "samplerate": SR,
        "frames": int(len(mono)),
        "duration_s": round(len(mono) / SR, 3),
    }


def _tool_git_rev():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                            capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _fade(y, ms_in, ms_out):
    y = y.copy()
    ni, no = int(SR * ms_in / 1000), int(SR * ms_out / 1000)
    if ni > 0: y[:ni] *= np.sin(np.linspace(0, np.pi / 2, ni)) ** 2
    if no > 0: y[-no:] *= np.sin(np.linspace(np.pi / 2, 0, no)) ** 2
    return y


def _log_sweep(f0, f1, dur, amp):
    t = np.arange(int(SR * dur)) / SR; T = t[-1]
    K = T * 2 * np.pi * f0 / np.log(f1 / f0)
    L = np.log(f1 / f0) / T
    return (amp * np.sin(K * (np.exp(t * L) - 1))).astype(np.float32)


def _transient_burst(sec, amp, decay_tau):
    """Broadband (20 Hz - 16 kHz, Schroeder-phase deterministic construction) burst with an
    INSTANT attack (no fade-in) and an exponential decay, mimicking a real hard
    pick-attack's amplitude envelope (high crest
    factor: sharp onset, fast decay to near-silence) rather than a sustained tone. No RNG --
    same input always writes the same bytes.

    Exists as a deterministic, license-free alternative to extracting a real-playing noise
    burst (--noise-burst-*): a real hard attack's rise time is close to the 1-sample physical
    limit already, so a synthesized instant attack loses nothing there, while avoiding any
    dependency on restricted third-party source audio. decay_tau=0.03s (the default) gives
    crest factor ~8.5, matching a real hard-attack transient -- see internal engineering
    notes on the corner-instability investigation this was built to fix.
    """
    n = int(SR * sec)
    f = np.fft.rfftfreq(n, 1 / SR)
    mag = ((f >= 20) & (f <= 16000)).astype(float)
    k = np.arange(len(f))
    spec = mag * np.exp(1j * (np.pi * k ** 2 / max(mag.sum(), 1)))
    x = np.fft.irfft(spec, n)
    t = np.arange(n) / SR
    env = np.exp(-t / decay_tau)
    y = x * env
    # Two-stage normalize: x's own peak (from the Schroeder-phase construction) doesn't
    # necessarily land at t=0, where the decay envelope is strongest -- normalizing x alone
    # (as flat_burst does) then multiplying by env systematically undershoots `amp` by
    # however much the envelope has already decayed by the time x reaches ITS peak.
    # Renormalizing the final enveloped signal instead makes "peak level == amp" exact,
    # matching --chirp-levels/--sweep-peak's own contract elsewhere in this file.
    y /= (np.abs(y).max() + 1e-12)
    return (amp * y).astype(np.float32)


def _gated_tone_bursts(amp, freqs, on_ms, gap_s=0.05, phase_offset=0):
    """Hard-gated single-frequency tone bursts: full level from silence with NO fade-in, and a
    hard cut-off. The shape of a loudly picked note.

    WHY (2026-11-28). A JCM900 w4 run that fit this excitation well still ran away (unlimited
    peak 1,688) on gated 220/440 Hz tones at 0.8-1.33 V, while a steady tone was clean at 2.0 V.
    The excitation's own hard attacks (the --sweep-file section) are at most ~0.2 V, and
    rescaling exactly those attacks to 0.8 V reproduced the runaway (peak 1,676). The chirps and
    synth bursts that do reach 2 V are smooth or broadband, so nothing supervised a loud attack
    at one frequency. See tmp/film_check/burst_level_test.py.

    On-times cycle through `on_ms` and the start phase alternates sine (starts at zero) and
    cosine (starts with a full-height step), so attacks differ from burst to burst.
    """
    segs = []
    gap = np.zeros(int(SR * gap_s), dtype=np.float32)
    for i, f in enumerate(freqs):
        t = np.arange(int(SR * on_ms[i % len(on_ms)] / 1000.0)) / SR
        ph = 0.0 if (i + phase_offset) % 2 == 0 else np.pi / 2
        segs += [(amp * np.sin(2 * np.pi * f * t + ph)).astype(np.float32), gap]
    return np.concatenate(segs)


LF_TONE_FREQS = (30.0, 40.0, 50.0, 65.0, 80.0)
LF_TONE_DUR_S = 1.2
LF_GATED_ON_MS = (150.0, 500.0)
# Loud sustained mid-frequency tones (2026-12-23). Chosen away from the gated-burst frequencies
# (82.4 ... 3520 Hz) so the two sets probe different points; a loud chord holds energy here for seconds.
MID_TONE_FREQS = (110.0, 220.0, 440.0, 880.0, 1760.0)
# Dense gated bursts (2026-12-23): 1/12-octave steps, 30 ms, hard-gated. The Dartford 30 (Vox AC30) ran away on gated
# 2.7-2.9 kHz bursts (46-147 V where the circuit gives 0.4 V) from 1.4 V up; the 12-frequency set above has bursts at 2637 and
# 3520 Hz, so a runaway band a tenth of an octave wide fell between them. A 20 ms burst gave the same peak as 250 ms.
DENSE_BURST_F_LO, DENSE_BURST_F_HI, DENSE_BURST_STEPS_PER_OCT, DENSE_BURST_ON_MS = 80.0, 6000.0, 12, 30.0


def dense_burst_freqs(f_lo=DENSE_BURST_F_LO, f_hi=DENSE_BURST_F_HI, steps=DENSE_BURST_STEPS_PER_OCT):
    n = int(np.floor(np.log2(f_hi / f_lo) * steps)) + 1
    return [round(float(f_lo * 2.0 ** (k / steps)), 1) for k in range(n)]
MID_TONE_DUR_S = 1.2
# Held levels (2026-12-24): a constant, non-zero input for 15-250 ms, positive and negative, with a hard (0.2 ms) or a soft (5 ms) edge.
# The Boss DS-2 (width 6, 300 combinations) passed every gate but the level gate's probes and then ran away on the film reference's
# flat-topped ~1.7 V low-frequency swing: 1,400 V at Dist 0.48 / Tone 0.67 for a positive hold of 1.5 V (the circuit gives 0.1 V; a
# negative hold was clean, and Dumble, Orange, Joyo and SD-1 were clean at every level). Everything else in this excitation is
# oscillatory, so a held level was never put in front of the model.
PLATEAU_HOLDS_MS = (15.0, 60.0, 250.0)
PLATEAU_RAMPS_MS = (0.2, 5.0)
PLATEAU_GAP_S = 0.1
PLATEAU_FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)   # of the top chirp level, for --plateau-peaks auto (prepare_excitation.py)


def _plateaus(amp, holds_ms=PLATEAU_HOLDS_MS, ramps_ms=PLATEAU_RAMPS_MS, gap_s=PLATEAU_GAP_S):
    """Held levels at +amp and -amp: a half-cosine rise over each of `ramps_ms`, a hold of each of `holds_ms`, the same fall, then
    `gap_s` of silence. Every (ramp, hold, sign) combination once."""
    gap = np.zeros(int(SR * gap_s), dtype=np.float32)
    segs = []
    for ramp in ramps_ms:
        n = max(2, int(SR * ramp / 1000.0))
        rise = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))
        for hold in holds_ms:
            for sign in (1.0, -1.0):
                y = np.concatenate([rise, np.ones(int(SR * hold / 1000.0)), rise[::-1]])
                segs += [(sign * amp * y).astype(np.float32), gap]
    return np.concatenate(segs)


def _lf_tones(amp, freqs, dur_s, gap_s=0.05, fade_ms=30.0):
    """Sustained low-frequency tones, one per frequency, at one level.

    WHY (2026-12-23). An EVH 5150III Lead model trained on bursts, a white-noise staircase and the 3 V cap
    still ran away (14.65 V against a 0.59 V median, a sustained 30-65 Hz oscillation) at a high-Low, low-Mid,
    low-High corner, where the circuit gives 0.73 V for a 45 Hz tone at 3 V. Nothing in the excitation held a
    loud low-frequency tone for long enough to supervise it: the chirps sweep through 30-80 Hz in milliseconds,
    and the gated tone bursts start at 82.4 Hz. These tones fill that gap; _gated_tone_bursts at the same
    frequencies (see --lf-tone-peaks) adds the hard-attack version. Each tone fades in and out over `fade_ms`
    so the sustained part, not a click, is what the model sees.
    """
    segs = []
    gap = np.zeros(int(SR * gap_s), dtype=np.float32)
    for f in freqs:
        n = int(SR * dur_s)
        t = np.arange(n) / SR
        y = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
        y = _fade(y, fade_ms, fade_ms)
        segs += [y, gap]
    return np.concatenate(segs)


def level_envelope(n: int, lo_db: float, hi_db: float, dwell_s: float, seed: int, sr: int = SR):
    """A slow, smooth, seeded gain curve (linear gain, length n) whose level wanders between
    lo_db and hi_db: a new random target every ~dwell_s seconds (jittered +-50%), joined by
    raised-cosine ramps. Targets are uniform in dB, so every level band gets a similar share of
    the time. Deterministic for a given seed, so the same excitation can be rebuilt exactly.

    WHY (2026-12-21). One fixed-level sweep teaches each knob setting only how the amp responds
    at that one level; a parametric model also has to be right at the levels between a quiet
    pick and the loudest hit, and an amp's output at another level is NOT a scaled copy, so the
    variety has to be in the signal the circuit is rendered with (never a gain applied to
    already-rendered crops)."""
    rng = np.random.default_rng(seed)
    knots, t = [0], 0
    while t < n:
        t += max(int(sr * dwell_s * rng.uniform(0.5, 1.5)), sr // 4)
        knots.append(min(t, n))
    db = rng.uniform(lo_db, hi_db, size=len(knots))
    # make sure both ends of the range are actually visited
    if len(db) >= 3:
        db[1] = hi_db; db[2] = lo_db
    g = np.empty(n, dtype=np.float64)
    for k in range(len(knots) - 1):
        a, b = knots[k], knots[k + 1]
        if b <= a: continue
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(b - a) / (b - a))
        g[a:b] = db[k] + (db[k + 1] - db[k]) * w
    g[knots[-1]:] = db[-1]
    return (10.0 ** (g / 20.0)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-file", required=True,
                    help="high-crest source clip, TONE3000's term for this style of file "
                         "(e.g. sweep-v3.wav, itself a synthesized capture sweep, not a "
                         "real-playing recording -- see module docstring)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--sweep-peak", type=float, default=1.0,
                    help="peak (V, at V0dBFS=1) to scale the --sweep-file clip to")
    ap.add_argument("--sweep-dur", type=float, default=None,
                    help="seconds of --sweep-file to keep (prefix), default: the whole file. "
                         "This segment only needs to sample varied dynamics/perceptual content "
                         "-- it is not what provides saturation coverage (the chirps do) -- so a "
                         "short prefix is normally enough, and every second of it costs a "
                         "render-time multiplier across the whole combination grid.")
    ap.add_argument("--chirp-levels", default="0.5,1.0,1.5,2.0",
                    help="comma list of sine-chirp peak amplitudes (V); last = training max drive")
    ap.add_argument("--chirp-f0", type=float, default=15.0,
                    help="sweep floor (Hz). Was 40 -- raised to 15 (2026-09-16) after a "
                         "tweed-style amp's excitation never chirping below 40 Hz left its "
                         "trained model with zero supervision for sustained near-DC (<20 Hz) "
                         "input, which blew up 8x on a real capture sweep's own infrasonic "
                         "segment at a corner no amount of amplitude-only sizing would have "
                         "caught (see scan_film_runaway.py). Sizing is unaffected by this knob "
                         "-- it comes from a separate onset probe, not the chirp itself.")
    ap.add_argument("--chirp-f1", type=float, default=12000.0)
    ap.add_argument("--noise-burst-src", default=None,
                    help="source WAV to pull a broadband white-noise burst staircase from -- "
                         "default: same file as --sweep-file. A sine chirp only tests ONE "
                         "frequency at a time at each level; a broadband noise ATTACK (0 -> "
                         "level, sharp rise) stress-tests saturation onset the way a real pick "
                         "attack does, across the whole spectrum at once, at a level the "
                         "chirp-tail alone doesn't guarantee (see check_transient_coverage.py's "
                         "docstring -- this is the same gap that under-covered the tweed-style "
                         "amp originally). prepare_excitation.py now adds make_noise_staircase.py's "
                         "14 s white-noise staircase by default; use this option to supply your "
                         "own source (a recorded sweep with a noise section, e.g. 12.0,17.0 of one "
                         "that has it).")
    ap.add_argument("--noise-burst-window", default=None, metavar="START,END",
                    help="seconds into --noise-burst-src to extract (e.g. '0,14' for "
                         "make_noise_staircase.py's file). Required if --noise-burst-src "
                         "or a --noise-burst-peak is given.")
    ap.add_argument("--noise-burst-peak", type=float, default=None,
                    help="peak (V) to rescale the extracted noise-burst window to -- scales the "
                         "WHOLE window by one factor, preserving its internal staircase shape "
                         "(so the low steps land at the same fraction of this peak the source "
                         "window has). Typically the same as --chirp-levels' last value. Omit to "
                         "skip the noise-burst segment entirely (default: off, matches prior "
                         "behavior).")
    ap.add_argument("--synth-burst-peaks", default=None,
                    help="comma list of synthesized transient-burst peak amplitudes (V) -- a "
                         "deterministic, license-free alternative to --noise-burst-* (which "
                         "depends on a recorded source, and only ever tests ONE level). Inserts one burst "
                         "per level: broadband (20Hz-16kHz), instant "
                         "attack, exponential decay -- crest factor ~8.5 (see "
                         "--synth-burst-decay-tau), matching a real hard pick-attack -- so "
                         "saturation-onset behavior under a sharp transient gets tested at "
                         "EVERY level, not just the loudest. Typically the same list as "
                         "--chirp-levels.")
    ap.add_argument("--synth-burst-decay-tau", type=float, default=0.03,
                    help="exponential decay time constant (s) for --synth-burst-peaks. "
                         "Default 0.03s gives crest factor ~8.5.")
    ap.add_argument("--synth-burst-dur", type=float, default=0.5,
                    help="duration (s) of each synthesized transient burst")
    ap.add_argument("--lf-tone-peaks", default=None,
                    help="comma list of peaks (V) for sustained low-frequency tones (--lf-tone-freqs, "
                         f"{LF_TONE_DUR_S:g} s each) plus hard-gated bursts at the same frequencies. One set per level. "
                         "Typically the same list as --chirp-levels. See _lf_tones for why.")
    ap.add_argument("--lf-tone-freqs", default=",".join(f"{f:g}" for f in LF_TONE_FREQS),
                    help="comma list of frequencies (Hz) for --lf-tone-peaks")
    ap.add_argument("--mid-tone-peaks", default=None,
                    help="comma list of peaks (V) for sustained mid-frequency tones (--mid-tone-freqs, "
                         f"{MID_TONE_DUR_S:g} s each). Typically the chirp levels at or above 1 V. WHY: a band-by-amplitude "
                         "analysis of the Joyo excitation (2026-12-23) found 0.2-0.7 s per third-octave band above 0.6 V "
                         "from 250 Hz to 2 kHz, and none above 1.5 V; a loud chord holds that range for seconds.")
    ap.add_argument("--mid-tone-freqs", default=",".join(f"{f:g}" for f in MID_TONE_FREQS),
                    help="comma list of frequencies (Hz) for --mid-tone-peaks")
    ap.add_argument("--plateau-peaks", default=None,
                    help="comma list of peaks (V) for held levels: +/- the peak held for {h} ms, with a hard or a soft edge, per "
                         "level. See PLATEAU_HOLDS_MS for why.".format(h="/".join(f"{v:g}" for v in PLATEAU_HOLDS_MS)))
    ap.add_argument("--gated-burst-peaks", default=None,
                    help="comma list of peaks (V) for hard-gated tone bursts (see "
                         "_gated_tone_bursts). One set of bursts per level.")
    ap.add_argument("--gated-burst-freqs",
                    default="82.4,123.5,185,277,330,494,660,988,1320,1976,2637,3520",
                    help="gated-burst frequencies, Hz. Keep these DIFFERENT from "
                         "build_film_reference.py's, so the runaway gate stays an independent "
                         "test of the same kind of sound (default: %(default)s)")
    ap.add_argument("--gated-burst-on-ms", default="30,60,120,250",
                    help="on-times cycled across the bursts, ms (default: %(default)s)")
    ap.add_argument("--dense-burst-peaks", default=None,
                    help="comma list of peaks (V) for DENSE hard-gated tone bursts: one {on} ms burst at every 1/12 octave "
                         "from {lo:g} to {hi:g} Hz, per level. The start phase alternates sine/cosine between adjacent "
                         "frequencies and flips at each successive level, so two levels give every frequency both attacks. "
                         "See DENSE_BURST_* for why.".format(on=DENSE_BURST_ON_MS, lo=DENSE_BURST_F_LO, hi=DENSE_BURST_F_HI))
    ap.add_argument("--level-envelope-db", default=None, metavar="LO,HI",
                    help="vary the sweep's level over time: a slow seeded random gain wandering "
                         "between LO and HI dB relative to --sweep-peak (e.g. -20,3.5). The "
                         "chirps and bursts keep their own fixed levels. Default off (the sweep "
                         "stays at one level). See level_envelope().")
    ap.add_argument("--level-envelope-dwell-s", type=float, default=4.0,
                    help="mean seconds between new random level targets")
    ap.add_argument("--level-envelope-seed", type=int, default=1)
    ap.add_argument("--lead-silence-s", type=float, default=3.0,
                    help="silence prepended before any real content, so a slow DC-blocking "
                         "network (e.g. a large output-coupling cap into a high-value pot) "
                         "reaches its true bias before the excitation's own dynamics start -- "
                         "see module docstring's LEADING SILENCE note. 0 to disable.")
    args = ap.parse_args()

    x, sr = sf.read(args.sweep_file, dtype="float32")
    if x.ndim > 1: x = x[:, 0]
    if sr != SR: raise SystemExit(f"sweep-file sr {sr} != {SR}")
    if args.sweep_dur is not None:
        x = x[:int(SR * args.sweep_dur)]

    sweep_seg = _fade((x / max(np.abs(x).max(), 1e-9) * args.sweep_peak).astype(np.float32), 10, 10)
    env_range = None
    if args.level_envelope_db:
        lo_db, hi_db = (float(v) for v in args.level_envelope_db.split(","))
        if lo_db >= hi_db: raise SystemExit("--level-envelope-db needs LO < HI")
        sweep_seg = (sweep_seg * level_envelope(len(sweep_seg), lo_db, hi_db,
                                                args.level_envelope_dwell_s,
                                                args.level_envelope_seed)).astype(np.float32)
        env_range = [lo_db, hi_db]
    chirp_levels = [float(p) for p in args.chirp_levels.split(",") if p.strip()]
    pad = np.zeros(int(SR * 0.1), dtype=np.float32)
    lead_silence = np.zeros(int(SR * args.lead_silence_s), dtype=np.float32)
    parts = ([lead_silence] if args.lead_silence_s > 0 else []) + [sweep_seg, pad] + \
            [_fade(_log_sweep(args.chirp_f0, args.chirp_f1, CHIRP_DUR_S, a), 8, 8)
             for a in chirp_levels]

    noise_burst = None
    if args.noise_burst_peak is not None:
        if not args.noise_burst_window:
            raise SystemExit("--noise-burst-peak needs --noise-burst-window START,END")
        burst_src = args.noise_burst_src or args.sweep_file
        # Read fresh, UNTRUNCATED -- the burst window can fall past --sweep-dur's prefix
        # cutoff (e.g. T3K's own noise staircase runs to ~17s, past a 15s sweep-dur).
        bx, bsr = sf.read(burst_src, dtype="float32")
        if bx.ndim > 1: bx = bx[:, 0]
        if bsr != SR: raise SystemExit(f"--noise-burst-src sr {bsr} != {SR}")
        w0, w1 = (float(v) for v in args.noise_burst_window.split(","))
        window = bx[int(SR * w0):int(SR * w1)]
        if len(window) == 0:
            raise SystemExit(f"--noise-burst-window {args.noise_burst_window} is empty against "
                             f"{burst_src} ({len(bx)/SR:.1f}s)")
        noise_burst = _fade((window / max(np.abs(window).max(), 1e-9)
                             * args.noise_burst_peak).astype(np.float32), 10, 10)
        parts += [pad, noise_burst]

    synth_bursts = []
    synth_peaks = []
    if args.synth_burst_peaks:
        synth_peaks = [float(p) for p in args.synth_burst_peaks.split(",") if p.strip()]
        for a in synth_peaks:
            burst = _transient_burst(args.synth_burst_dur, a, args.synth_burst_decay_tau)
            synth_bursts.append(burst)
            parts += [pad, burst]

    gated_peaks, gated_freqs, gated_on_ms, gated_secs = [], [], [], 0.0
    if args.gated_burst_peaks:
        gated_peaks = [float(p) for p in args.gated_burst_peaks.split(",") if p.strip()]
        gated_freqs = [float(p) for p in args.gated_burst_freqs.split(",") if p.strip()]
        gated_on_ms = [float(p) for p in args.gated_burst_on_ms.split(",") if p.strip()]
        for a in gated_peaks:
            gb = _gated_tone_bursts(a, gated_freqs, gated_on_ms)
            parts += [pad, gb]
            gated_secs += len(gb) / SR

    dense_peaks, dense_freqs, dense_secs = [], [], 0.0
    if args.dense_burst_peaks:
        dense_peaks = [float(p) for p in args.dense_burst_peaks.split(",") if p.strip()]
        dense_freqs = dense_burst_freqs()
        for k, a_ in enumerate(dense_peaks):
            db = _gated_tone_bursts(a_, dense_freqs, [DENSE_BURST_ON_MS], phase_offset=k)
            parts += [pad, db]
            dense_secs += len(db) / SR

    lf_peaks, lf_freqs, lf_secs = [], [], 0.0
    if args.lf_tone_peaks:
        lf_peaks = [float(p) for p in args.lf_tone_peaks.split(",") if p.strip()]
        lf_freqs = [float(p) for p in args.lf_tone_freqs.split(",") if p.strip()]
        for a_ in lf_peaks:
            for seg in (_lf_tones(a_, lf_freqs, LF_TONE_DUR_S), _gated_tone_bursts(a_, lf_freqs, list(LF_GATED_ON_MS))):
                parts += [pad, seg]
                lf_secs += len(seg) / SR

    mid_peaks, mid_freqs = [], []
    if args.mid_tone_peaks:
        mid_peaks = [float(p) for p in args.mid_tone_peaks.split(",") if p.strip()]
        mid_freqs = [float(p) for p in args.mid_tone_freqs.split(",") if p.strip()]
        for a_ in mid_peaks:
            parts += [pad, _lf_tones(a_, mid_freqs, MID_TONE_DUR_S)]

    plateau_peaks, plateau_secs = [], 0.0
    if args.plateau_peaks:
        plateau_peaks = [float(p) for p in args.plateau_peaks.split(",") if p.strip()]
        for a_ in plateau_peaks:
            seg = _plateaus(a_)
            parts += [pad, seg]
            plateau_secs += len(seg) / SR

    comp = np.concatenate(parts)
    nf = int(SR * FADE_OUT_MS / 1000)
    if nf > 0: comp[-nf:] *= np.sin(np.linspace(np.pi / 2, 0, nf)) ** 2

    sf.write(args.output, comp, SR, subtype="FLOAT")
    a = np.abs(comp)
    print(f"wrote {args.output}  dur {len(comp)/SR:.1f}s  peak {a.max():.3f}  rms {np.sqrt((comp**2).mean()):.4f}")
    for thr in sorted(set([0.5] + chirp_levels)):
        print(f"  time >= {thr:.2f} V : {100*np.mean(a >= thr):6.3f}%")
    if noise_burst is not None:
        print(f"  noise burst: {len(noise_burst)/SR:.2f}s from {args.noise_burst_src or args.sweep_file} "
              f"[{args.noise_burst_window}]  rescaled peak {np.abs(noise_burst).max():.3f}")
    for peak, burst in zip(synth_peaks, synth_bursts):
        b_peak = np.abs(burst).max()
        b_rms = np.sqrt(np.mean(burst**2))
        print(f"  synth burst: {len(burst)/SR:.2f}s  peak={b_peak:.3f}  "
              f"crest={b_peak/(b_rms+1e-12):.2f}  (target level {peak:.3f})")

    if gated_peaks:
        print(f"  gated tone bursts: {len(gated_freqs)} freqs x peaks {gated_peaks} = {gated_secs:.1f}s")
    if dense_peaks:
        print(f"  dense gated bursts: {len(dense_freqs)} freqs ({dense_freqs[0]:g}-{dense_freqs[-1]:g} Hz, 1/12 octave, "
              f"{DENSE_BURST_ON_MS:g} ms) x peaks {dense_peaks} = {dense_secs:.1f}s")
    if plateau_peaks:
        print(f"  held levels: +/- {plateau_peaks} V, holds {list(PLATEAU_HOLDS_MS)} ms, edges {list(PLATEAU_RAMPS_MS)} ms = {plateau_secs:.1f}s")
    if lf_peaks:
        print(f"  low-frequency tones: {len(lf_freqs)} freqs ({lf_freqs[0]:g}-{lf_freqs[-1]:g} Hz) x peaks {lf_peaks}, sustained and gated = {lf_secs:.1f}s")

    # Recipe sidecar: HOW this excitation was built, not just which bytes it is. Without this,
    # a derived excitation's provenance chain stops at "some file named *_src95.wav" -- the exact
    # window/args used to cut it from the source are lost the moment the config-file comment that
    # (informally, inconsistently) recorded them is out of date or missing. gen_dataset_from_schx.py's
    # input_provenance() picks this up automatically (same directory, <stem>.recipe.json) and
    # embeds it in every dataset's config.json -> parametric-nam-models' dataset_config.json.
    recipe = {
        "tool": "build_excitation.py",
        "tool_git_rev": _tool_git_rev(),
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "args": {
            "lead_silence_s": args.lead_silence_s,
            "sweep_peak": args.sweep_peak,
            "sweep_dur": args.sweep_dur,
            "chirp_levels": chirp_levels,
            "chirp_f0": args.chirp_f0,
            "chirp_f1": args.chirp_f1,
            "chirp_dur": CHIRP_DUR_S,
            "noise_burst_src": args.noise_burst_src or (args.sweep_file if noise_burst is not None else None),
            "noise_burst_window": args.noise_burst_window if noise_burst is not None else None,
            "noise_burst_peak": args.noise_burst_peak,
            "synth_burst_peaks": synth_peaks or None,
            "synth_burst_decay_tau": args.synth_burst_decay_tau if synth_peaks else None,
            "synth_burst_dur": args.synth_burst_dur if synth_peaks else None,
            "gated_burst_peaks": gated_peaks or None,
            "gated_burst_freqs": gated_freqs or None,
            "gated_burst_on_ms": gated_on_ms or None,
            "dense_burst_peaks": dense_peaks or None,
            "dense_burst_freqs": dense_freqs or None,
            "dense_burst_on_ms": DENSE_BURST_ON_MS if dense_peaks else None,
            "lf_tone_peaks": lf_peaks or None,
            "lf_tone_freqs": lf_freqs or None,
            "lf_tone_dur_s": LF_TONE_DUR_S if lf_peaks else None,
            "plateau_peaks": plateau_peaks or None,
            "plateau_holds_ms": list(PLATEAU_HOLDS_MS) if plateau_peaks else None,
            "plateau_ramps_ms": list(PLATEAU_RAMPS_MS) if plateau_peaks else None,
            "mid_tone_peaks": mid_peaks or None,
            "mid_tone_freqs": mid_freqs or None,
            "mid_tone_dur_s": MID_TONE_DUR_S if mid_peaks else None,
            "fade_out_ms": FADE_OUT_MS,
            "level_envelope_db": env_range,
            "level_envelope_dwell_s": args.level_envelope_dwell_s if env_range else None,
            "level_envelope_seed": args.level_envelope_seed if env_range else None,
        },
        "source": _audio_provenance(args.sweep_file),
        "output": {**_audio_provenance(args.output, x=comp),
                   "peak": round(float(a.max()), 6),
                   "rms": round(float(np.sqrt((comp ** 2).mean())), 6)},
    }
    recipe_path = Path(args.output).with_suffix(".recipe.json")
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    print(f"wrote {recipe_path}  (build recipe -- picked up automatically by gen_dataset_from_schx.py)")


if __name__ == "__main__":
    main()
