"""Properties build_excitation.py's synthesis primitives must have. This tool assembles
the actual training excitation the fleet trains on, so a wrong sweep frequency range or a
transient burst that isn't actually broadband/instant-attack silently produces a worse dataset,
not a crash. _fade/_audio_provenance/_tool_git_rev are deliberately duplicated from
pick_dynamic_window.py (see this module's own docstring: independent, no cross-tool import) and
already covered there; this file focuses on what's unique here -- the sweep and synthesized
transient-burst generators.

See build_excitation.py.
"""
import numpy as np
import pytest

from build_excitation import (DENSE_BURST_ON_MS, LF_TONE_FREQS, MID_TONE_FREQS, SR, _fade, _gated_tone_bursts, _lf_tones,
                              _log_sweep, _plateaus, _transient_burst, dense_burst_freqs,
                              PLATEAU_HOLDS_MS, PLATEAU_RAMPS_MS)


class TestLogSweep:
    def test_peak_amplitude_matches_amp(self):
        s = _log_sweep(f0=40.0, f1=12000.0, dur=3.0, amp=0.7)
        assert np.abs(s).max() == pytest.approx(0.7, rel=1e-3)

    def test_length_matches_duration(self):
        s = _log_sweep(f0=40.0, f1=12000.0, dur=2.0, amp=1.0)
        assert len(s) == int(SR * 2.0)

    def test_deterministic(self):
        a = _log_sweep(40.0, 12000.0, 1.0, 1.0)
        b = _log_sweep(40.0, 12000.0, 1.0, 1.0)
        assert np.array_equal(a, b)

    def test_starts_low_frequency_and_ends_high_frequency(self):
        # A log sweep's instantaneous frequency rises monotonically -- zero-crossing rate in a
        # short window near the start must be far lower than near the end.
        s = _log_sweep(f0=40.0, f1=12000.0, dur=3.0, amp=1.0)
        win = int(SR * 0.01)  # 10ms
        start_crossings = np.sum(np.diff(np.sign(s[:win])) != 0)
        end_crossings = np.sum(np.diff(np.sign(s[-win:])) != 0)
        assert end_crossings > start_crossings * 10


class TestTransientBurst:
    def test_peak_amplitude_equals_amp_exactly(self):
        # The module docstring's own claim: the two-stage normalize makes "peak level == amp"
        # exact, not merely close (unlike normalizing the un-enveloped signal alone would).
        b = _transient_burst(sec=0.5, amp=1.0, decay_tau=0.03)
        assert np.abs(b).max() == pytest.approx(1.0, rel=1e-9)

    def test_scales_linearly_with_amp(self):
        b1 = _transient_burst(0.5, 1.0, 0.03)
        b2 = _transient_burst(0.5, 2.0, 0.03)
        assert np.allclose(b2, b1 * 2.0)

    def test_deterministic_no_rng(self):
        a = _transient_burst(0.5, 1.0, 0.03)
        b = _transient_burst(0.5, 1.0, 0.03)
        assert np.array_equal(a, b)

    def test_default_decay_tau_gives_crest_factor_near_8_5(self):
        # The documented design target: crest ~8.5 matches a real hard pick-attack.
        b = _transient_burst(0.5, 1.0, decay_tau=0.03)
        rms = np.sqrt(np.mean(b ** 2))
        crest = np.abs(b).max() / rms
        assert crest == pytest.approx(8.5, abs=0.2)

    def test_most_energy_stays_in_the_20hz_16khz_band(self):
        # The pre-envelope spectrum is strictly masked to [20, 16000] Hz, but multiplying by
        # the exponential decay envelope afterward necessarily leaks some energy outside it
        # (amplitude modulation broadens a spectrum) -- so "most", not "all".
        b = _transient_burst(0.5, 1.0, decay_tau=0.03)
        spec = np.abs(np.fft.rfft(b))
        freqs = np.fft.rfftfreq(len(b), 1 / SR)
        in_band = spec[(freqs >= 20) & (freqs <= 16000)].sum()
        out_of_band = spec[(freqs < 20) | (freqs > 16000)].sum()
        assert out_of_band < 0.2 * in_band

    def test_longer_decay_tau_sustains_more_energy_later_in_the_burst(self):
        short = _transient_burst(0.5, 1.0, decay_tau=0.01)
        long = _transient_burst(0.5, 1.0, decay_tau=0.1)
        tail = slice(int(SR * 0.2), int(SR * 0.5))
        assert np.sqrt(np.mean(long[tail] ** 2)) > np.sqrt(np.mean(short[tail] ** 2))


class TestFade:
    def test_does_not_mutate_the_input(self):
        y = np.ones(SR, dtype=np.float32)
        original = y.copy()
        _fade(y, 10, 10)
        assert np.array_equal(y, original)

    def test_edges_fade_toward_silence(self):
        y = np.ones(SR, dtype=np.float32)
        out = _fade(y, ms_in=10, ms_out=10)
        assert abs(out[0]) < 1e-6
        assert abs(out[-1]) < 1e-6


def test_level_envelope_is_deterministic_bounded_and_visits_both_ends():
    import build_excitation as be
    n = 48000 * 120
    g1 = be.level_envelope(n, -20.0, 3.5, 4.0, seed=7)
    g2 = be.level_envelope(n, -20.0, 3.5, 4.0, seed=7)
    assert (g1 == g2).all() and len(g1) == n
    db = 20 * np.log10(g1)
    assert db.min() >= -20.0 - 1e-3 and db.max() <= 3.5 + 1e-3
    assert db.min() < -19.0 and db.max() > 3.0          # both ends are visited
    assert not (be.level_envelope(n, -20.0, 3.5, 4.0, seed=8) == g1).all()
    # smooth: no step larger than a ramp sample
    assert np.abs(np.diff(db)).max() < 0.01


class TestLfTones:
    def test_one_sustained_tone_per_frequency_at_the_requested_peak(self):
        y = _lf_tones(amp=2.0, freqs=LF_TONE_FREQS, dur_s=1.0, gap_s=0.05)
        assert len(y) == len(LF_TONE_FREQS) * int(SR * 1.0) + len(LF_TONE_FREQS) * int(SR * 0.05)
        assert np.abs(y).max() == pytest.approx(2.0, rel=2e-3)

    def test_each_tone_sits_at_its_frequency(self):
        n = int(SR * 1.0)
        gap = int(SR * 0.05)
        y = _lf_tones(1.0, (30.0, 65.0), 1.0, gap_s=0.05)
        for i, f in enumerate((30.0, 65.0)):
            seg = y[i * (n + gap): i * (n + gap) + n]
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            peak_hz = np.fft.rfftfreq(len(seg), 1 / SR)[spec.argmax()]
            assert peak_hz == pytest.approx(f, abs=1.5)

    def test_tones_are_sustained_not_clicks(self):
        # the middle 0.6 s of a 1.2 s tone is at full level, the edges fade
        y = _lf_tones(1.0, (40.0,), 1.2, gap_s=0.0, fade_ms=30.0)
        mid = y[int(SR * 0.3):int(SR * 0.9)]
        assert np.abs(mid).max() == pytest.approx(1.0, rel=2e-3)
        assert abs(y[0]) < 1e-6 and abs(y[-1]) < 0.05

    def test_deterministic(self):
        assert np.array_equal(_lf_tones(1.0, LF_TONE_FREQS, 0.5), _lf_tones(1.0, LF_TONE_FREQS, 0.5))


class TestMidTones:
    def test_mid_tones_avoid_the_gated_burst_frequencies(self):
        gated = (82.4, 123.5, 185, 277, 330, 494, 660, 988, 1320, 1976, 2637, 3520)
        assert all(min(abs(f - g) / g for g in gated) > 0.05 for f in MID_TONE_FREQS)

    def test_mid_tones_sit_at_their_frequency_and_peak(self):
        y = _lf_tones(2.5, MID_TONE_FREQS, 1.0, gap_s=0.05)
        assert np.abs(y).max() == pytest.approx(2.5, rel=2e-3)
        n, gap = int(SR * 1.0), int(SR * 0.05)
        for i, f in enumerate(MID_TONE_FREQS):
            seg = y[i * (n + gap): i * (n + gap) + n]
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            assert np.fft.rfftfreq(len(seg), 1 / SR)[spec.argmax()] == pytest.approx(f, abs=2.0)


class TestDenseBursts:
    def test_frequencies_are_a_twelfth_of_an_octave_apart_and_cover_80_to_6000(self):
        f = np.array(dense_burst_freqs())
        assert f[0] == 80.0 and f[-1] <= 6000.0 < f[-1] * 2 ** (1 / 12)
        assert np.allclose(f[1:] / f[:-1], 2 ** (1 / 12), rtol=2e-3)

    def test_no_gap_wider_than_the_dartford_runaway_band_in_the_old_set_is_left(self):
        # The Dartford 30 ran away between 2700 and 2900 Hz; the old 12-frequency set had 2637 and 3520 around it.
        f = np.array(dense_burst_freqs())
        assert ((f >= 2650) & (f <= 3000)).sum() >= 2

    def test_bursts_are_hard_gated_at_full_level(self):
        y = _gated_tone_bursts(1.5, [440.0, 2874.0], [DENSE_BURST_ON_MS], phase_offset=1)
        n = int(SR * DENSE_BURST_ON_MS / 1000)
        assert np.abs(y).max() == pytest.approx(1.5, rel=1e-3)
        assert abs(y[0]) == pytest.approx(0.0, abs=1e-6) or abs(y[0]) == pytest.approx(1.5, rel=1e-3)
        gap = int(SR * 0.05)
        assert np.all(y[n:n + gap] == 0)

    def test_phase_offset_flips_which_frequencies_start_with_a_step(self):
        a = _gated_tone_bursts(1.0, [440.0, 880.0], [30.0], phase_offset=0)
        b = _gated_tone_bursts(1.0, [440.0, 880.0], [30.0], phase_offset=1)
        assert a[0] == pytest.approx(0.0, abs=1e-6) and b[0] == pytest.approx(1.0, rel=1e-6)
        second = int(SR * 0.03) + int(SR * 0.05)
        assert b[second] == pytest.approx(0.0, abs=1e-6) and a[second] == pytest.approx(1.0, rel=1e-6)


class TestPlateaus:
    def test_every_ramp_hold_and_sign_appears_once_at_full_level(self):
        y = _plateaus(1.5)
        assert np.abs(y).max() == pytest.approx(1.5, rel=1e-3)
        n_each = len(PLATEAU_RAMPS_MS) * len(PLATEAU_HOLDS_MS)
        # one run of held samples per (ramp, hold, sign): count the stretches at the peak
        at_top = (np.abs(y) > 1.5 * 0.999).astype(int)
        runs = np.flatnonzero(np.diff(np.concatenate([[0], at_top])) == 1)
        assert len(runs) == 2 * n_each
        signs = np.sign(y[runs])
        assert (signs > 0).sum() == n_each and (signs < 0).sum() == n_each

    def test_a_hold_is_flat_for_its_duration(self):
        y = _plateaus(2.0, holds_ms=(60.0,), ramps_ms=(5.0,), gap_s=0.1)
        top = np.flatnonzero(y > 2.0 * 0.999)
        assert len(top) >= int(SR * 0.06) - 2          # the whole 60 ms is at the level
        assert np.ptp(y[top[0]:top[0] + int(SR * 0.06) - 2]) <= 2.0 * 0.001 + 1e-6

    def test_hard_edge_rises_in_a_fraction_of_a_millisecond(self):
        y = _plateaus(1.0, holds_ms=(15.0,), ramps_ms=(0.2,), gap_s=0.1)
        first = np.flatnonzero(np.abs(y) > 1e-4)[0]
        top = np.flatnonzero(y > 0.999)[0]
        assert (top - first) / SR < 0.0005

    def test_silence_between_holds_lets_the_level_return_to_zero(self):
        y = _plateaus(1.0, holds_ms=(15.0,), ramps_ms=(5.0,), gap_s=0.1)
        gap = int(SR * 0.1)
        assert np.abs(y[-gap:]).max() == 0.0
