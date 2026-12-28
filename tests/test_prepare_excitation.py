"""Properties prepare_excitation.py must have. This tool closes the human-in-the-loop gap
between find_saturation_point.py and build_excitation.py by deriving --chirp-levels/
--sweep-peak directly from a MEASURED worst-case onset across the knob grid's corners --
worst_case_onset's "refuse to guess" behavior (raise rather than silently build against a
partial sweep) and its worst-case (not average, not first) selection are the properties an
excitation's whole calibration depends on. Exercised with find_saturation_point stubbed out.

See prepare_excitation.py.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from prepare_excitation import method_summary, _parse_fixed, _parse_ranges, _setup, main, worst_case_onset
from render_backends import NgspiceSchxBackend


class TestParseRanges:
    def test_parses_multiple_entries(self):
        ranges = _parse_ranges(["Gain=0.1,0.5,0.9", "Tone=0.2,0.8"])
        assert ranges == {"Gain": [0.1, 0.5, 0.9], "Tone": [0.2, 0.8]}

    def test_values_are_floats_not_strings(self):
        ranges = _parse_ranges(["Gain=0,1"])
        assert ranges["Gain"] == [0.0, 1.0]
        assert all(isinstance(v, float) for v in ranges["Gain"])

    def test_empty_list_returns_empty_dict(self):
        assert _parse_ranges([]) == {}


class TestParseFixed:
    def test_parses_comma_separated_pairs(self):
        assert _parse_fixed("Volume=1.0,Presence=0.5") == {"Volume": 1.0, "Presence": 0.5}

    def test_empty_string_returns_empty_dict(self):
        assert _parse_fixed("") == {}

    def test_none_returns_empty_dict(self):
        assert _parse_fixed(None) == {}


class TestWorstCaseOnset:
    @pytest.fixture(autouse=True)
    def sandbox(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

    def _stub_onset(self, monkeypatch, onset_fn, calls=None):
        def fake(backend, params, tmp, max_v=40.0, lead_silence_s=0.0, **kw):
            if calls is not None:
                calls.append(dict(params))
            onset = onset_fn(params)
            if onset is None:
                return None
            return {"onset_99pct_input_v": onset, "ceiling_rms": 1.0, "ceiling_at_input_v": 1.0, "curve": []}
        monkeypatch.setattr("prepare_excitation.find_saturation_point", fake)

    def test_returns_the_highest_onset_not_the_average_or_first(self, monkeypatch, tmp_path):
        self._stub_onset(monkeypatch, lambda p: 5.0 if p.get("Gain") == 1.0 else 0.1)
        worst, rows = worst_case_onset(backend=object(), identity=b"x", cache_extra="e",
                                        knob_ranges={"Gain": [0.0, 1.0]}, fixed={}, tmp=str(tmp_path),
                                        quiet=True)
        assert worst == pytest.approx(5.0)
        assert len(rows) > 1  # more than one corner was actually probed

    def test_raises_when_any_corner_onset_is_unresolved(self, monkeypatch, tmp_path):
        self._stub_onset(monkeypatch, lambda p: None if p.get("Gain") == 1.0 else 0.1)
        with pytest.raises(RuntimeError, match="refusing to build"):
            worst_case_onset(backend=object(), identity=b"x", cache_extra="e",
                              knob_ranges={"Gain": [0.0, 1.0]}, fixed={}, tmp=str(tmp_path), quiet=True)

    def test_fixed_params_are_merged_into_every_corners_params(self, monkeypatch, tmp_path):
        seen = []
        self._stub_onset(monkeypatch, lambda p: 0.1, calls=seen)
        worst_case_onset(backend=object(), identity=b"x", cache_extra="e",
                          knob_ranges={"Gain": [0.0, 1.0]}, fixed={"Volume": 1.0}, tmp=str(tmp_path),
                          quiet=True)
        assert all(c.get("Volume") == 1.0 for c in seen)

    def test_a_cached_onset_is_not_recomputed(self, monkeypatch, tmp_path):
        calls = []
        self._stub_onset(monkeypatch, lambda p: 0.1, calls=calls)
        kwargs = dict(backend=object(), identity=b"x", cache_extra="e",
                      knob_ranges={"Gain": [0.5]}, fixed={}, tmp=str(tmp_path), quiet=True)
        worst_case_onset(**kwargs)
        n_first = len(calls)
        assert n_first > 0
        worst_case_onset(**kwargs)
        assert len(calls) == n_first


class TestMainSweepPeakVsCheckTransientCoverage:
    """The exact regression this session found: with --sweep-peak-frac below 1.0,
    --sweep-peak comes out LESS than worst-case onset by construction, which guarantees
    check_transient_coverage.py's own default gate (transient_peak >= onset at margin=1.0)
    FAILS at exactly the worst corner -- contradicting this tool's own docstring claim that a
    check run afterward should pass cleanly. --sweep-peak-frac's default (1.0) must not
    regress back below that line.

    (--real-clip/--realistic-peak/--realistic-peak-frac were renamed --sweep-file/--sweep-peak/
    --sweep-peak-frac on 2026-09-10, to match TONE3000's own "sweep signal" term for this
    style of file -- see build_excitation.py's docstring.)"""

    def _write_pedal_module(self, tmp_path, name="gen_fake_ngspice"):
        (tmp_path / f"{name}.py").write_text(
            "KNOB_NAMES = ['Gain']\ndef build_deck(**kw): return ''\n")

    def _run_main_and_capture_cmd(self, tmp_path, monkeypatch, worst_onset, extra_argv=(), sweep_file="clip.wav"):
        self._write_pedal_module(tmp_path)
        monkeypatch.setattr("prepare_excitation.worst_case_onset",
                            lambda *a, **kw: (worst_onset, [{"corner": "worst", "onset_v": worst_onset}]))
        captured = {}

        def fake_run(cmd, check=True):
            captured["cmd"] = cmd
            return None
        monkeypatch.setattr("prepare_excitation.subprocess.run", fake_run)

        argv = ["prepare_excitation.py", "--backend", "ngspice-deck",
                "--pedal-dir", str(tmp_path), "--module", "gen_fake_ngspice",
                "--range", "Gain=0.0,1.0", *(["--sweep-file", sweep_file] if sweep_file else []),
                "--output", str(tmp_path / "out.wav"), *extra_argv]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        return captured["cmd"]

    def _sweep_peak_from_cmd(self, cmd):
        return float(cmd[cmd.index("--sweep-peak") + 1])

    def test_default_sweep_peak_meets_or_exceeds_worst_case_onset(self, tmp_path, monkeypatch):
        # uncapped: the sizing rule itself (the default 3 V cap would scale it down)
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=5.0, extra_argv=["--no-input-ceiling"])
        assert self._sweep_peak_from_cmd(cmd) >= 5.0

    def test_the_default_input_ceiling_is_3_volts(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=5.0)
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(3.0, abs=1e-3)
        assert "--synth-burst-peaks" in cmd and "--noise-burst-src" in cmd

    def _chirps_from_cmd(self, cmd):
        return [float(v) for v in cmd[cmd.index("--chirp-levels") + 1].split(",")]

    def test_input_ceiling_scales_chirps_and_sweep_peak_together(self, tmp_path, monkeypatch):
        # worst onset 9.678 V, margin 2.0, sweep frac 1.3: chirps top out at 19.356 V, sweep peak 12.581 V.
        # A 4 V ceiling scales both by 4 / 19.356, so the chirps end at 4 V and the sweep keeps its proportion.
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=9.678,
                                             extra_argv=["--input-ceiling-v", "4", "--sweep-peak-frac", "1.3"])
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(4.0, abs=1e-3)
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(2.6, abs=1e-2)

    def test_the_source_clip_is_placed_at_the_input_peak_by_default(self, tmp_path, monkeypatch):
        # a low-onset circuit: 1.3x the onset would leave the material far below the 3 V the model has to cover
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.35)
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(3.0, abs=1e-3)
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(max(self._chirps_from_cmd(cmd)), abs=1e-3)

    def test_with_no_source_clip_a_playing_style_one_is_synthesized(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.35, sweep_file=None)
        source = Path(cmd[cmd.index("--sweep-file") + 1])
        assert source == tmp_path / "out.playing_source.wav" and source.stat().st_size > 1_000_000

    def test_auto_margin_lifts_a_high_gain_circuit_to_the_ceiling(self, tmp_path, monkeypatch):
        # onset 0.35 V: the old fixed 2.0x gave 0.7 V; auto reaches the 3 V ceiling, sweep stays 1.3x the onset
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.35, extra_argv=["--sweep-peak-frac", "1.3"])
        chirps = self._chirps_from_cmd(cmd)
        assert max(chirps) == pytest.approx(3.0, abs=1e-3)
        assert chirps == pytest.approx([0.75, 1.5, 2.25, 3.0], abs=1e-3)   # ratio 8.6 <= 10: still the linear ladder
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(0.455, abs=1e-3)

    def test_auto_margin_does_not_change_a_circuit_that_needs_more_than_the_ceiling(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=2.3416, extra_argv=["--sweep-peak-frac", "1.3"])
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(3.0, abs=1e-3)
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(2.3416 * 1.3 * 3.0 / (2 * 2.3416), abs=1e-2)

    def test_a_very_high_gain_circuit_gets_a_geometric_ladder_from_its_onset_to_the_ceiling(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.003)
        chirps = self._chirps_from_cmd(cmd)
        assert len(chirps) == 6 and chirps == sorted(chirps)
        assert chirps[-1] == pytest.approx(3.0, abs=1e-3) and chirps[0] == pytest.approx(0.003, rel=0.05)
        ratios = [b / a for a, b in zip(chirps, chirps[1:])]
        assert max(ratios) <= 4.0 + 1e-2 and max(ratios) / min(ratios) < 1.02

    def test_chirp_ladder_is_linear_up_to_ten_times_the_onset(self):
        from prepare_excitation import chirp_ladder
        assert chirp_ladder(3.0, 0.3) == pytest.approx([0.75, 1.5, 2.25, 3.0])      # ratio exactly 10
        assert len(chirp_ladder(3.0, 0.29)) == 4                                      # 10.3x: geometric, still 4 levels
        assert chirp_ladder(3.0, 0.29)[0] == pytest.approx(0.29, rel=1e-3)

    def test_a_top_level_far_below_the_ceiling_is_refused_unless_allowed(self, tmp_path, monkeypatch):
        with pytest.raises(SystemExit) as e:
            self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.003, extra_argv=["--margin", "2"])
        assert "below" in str(e.value) and "--allow-low-top" in str(e.value)
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.003,
                                             extra_argv=["--margin", "2", "--allow-low-top"])
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(0.006, abs=1e-4)

    def test_an_explicit_margin_is_honoured_and_recorded(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.35, extra_argv=["--margin", "5"])
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(1.75, abs=1e-3)

    def test_without_a_ceiling_auto_is_the_old_2x(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.35, extra_argv=["--no-input-ceiling"])
        assert max(self._chirps_from_cmd(cmd)) == pytest.approx(0.7, abs=1e-3)

    def test_level_envelope_is_forwarded_only_when_asked(self, tmp_path, monkeypatch):
        off = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0)
        assert not any(c.startswith("--level-envelope-db") for c in off)
        on = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                            extra_argv=["--level-envelope-db=-20,0",
                                                        "--level-envelope-dwell-s", "6", "--level-envelope-seed", "3"])
        assert "--level-envelope-db=-20,0" in on
        assert on[on.index("--level-envelope-dwell-s") + 1] == "6.0"
        assert on[on.index("--level-envelope-seed") + 1] == "3"

    def test_level_envelope_above_zero_db_is_refused_under_a_ceiling(self, tmp_path, monkeypatch):
        with pytest.raises(SystemExit):
            self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                           extra_argv=["--input-ceiling-v", "3", "--level-envelope-db=-20,3.5"])

    def test_noise_burst_and_gated_freqs_are_forwarded(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2", "--noise-burst-src", "n.wav",
                                                         "--noise-burst-window", "0,14", "--noise-burst-peak", "auto",
                                                         "--gated-burst-freqs", "4500,8000"])
        assert cmd[cmd.index("--noise-burst-src") + 1] == "n.wav"
        assert float(cmd[cmd.index("--noise-burst-peak") + 1]) == pytest.approx(2.0, abs=1e-3)
        assert cmd[cmd.index("--gated-burst-freqs") + 1] == "4500,8000"

    def test_noise_staircase_is_added_by_default_with_the_attack_bursts(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2"])
        src = cmd[cmd.index("--noise-burst-src") + 1]
        assert src == str(tmp_path / "out.noise_staircase.wav")
        import soundfile as sf
        x, sr = sf.read(src)
        assert sr == 48000 and len(x) == 14 * 48000 and abs(x).max() == pytest.approx(1.0, abs=1e-6)
        assert cmd[cmd.index("--noise-burst-window") + 1] == "0,14"
        assert float(cmd[cmd.index("--noise-burst-peak") + 1]) == pytest.approx(2.0, abs=1e-3)

    def test_noise_staircase_is_omitted_when_asked_or_without_bursts(self, tmp_path, monkeypatch):
        for extra in (["--input-ceiling-v", "2", "--no-noise-staircase"],
                      ["--input-ceiling-v", "2", "--no-attack-bursts"],
                      ["--no-input-ceiling"]):  # no cap: no default bursts, so no staircase either
            cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=extra)
            assert "--noise-burst-src" not in cmd, extra

    def test_lf_tones_are_added_by_default_at_the_chirp_levels(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2"])
        assert cmd[cmd.index("--lf-tone-peaks") + 1] == cmd[cmd.index("--chirp-levels") + 1]

    def test_lf_tones_are_omitted_when_asked_or_without_bursts(self, tmp_path, monkeypatch):
        for extra in (["--input-ceiling-v", "2", "--no-lf-tones"],
                      ["--input-ceiling-v", "2", "--no-attack-bursts"],
                      ["--no-input-ceiling"]):
            cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=extra)
            assert "--lf-tone-peaks" not in cmd, extra

    def test_mid_tones_are_added_by_default_at_chirp_levels_of_1v_and_above(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2"])
        levels = [float(v) for v in cmd[cmd.index("--chirp-levels") + 1].split(",")]
        got = [float(v) for v in cmd[cmd.index("--mid-tone-peaks") + 1].split(",")]
        assert got == [v for v in levels if v >= 1.0] and got

    def test_dense_bursts_are_added_by_default_at_the_top_two_chirp_levels(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2"])
        levels = sorted(float(v) for v in cmd[cmd.index("--chirp-levels") + 1].split(","))
        got = [float(v) for v in cmd[cmd.index("--dense-burst-peaks") + 1].split(",")]
        assert got == levels[-2:]

    def test_plateaus_are_added_by_default_between_20_and_100_percent_of_the_top_chirp_level(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=0.14, extra_argv=["--input-ceiling-v", "3"])
        levels = [float(v) for v in cmd[cmd.index("--chirp-levels") + 1].split(",")]
        got = [float(v) for v in cmd[cmd.index("--plateau-peaks") + 1].split(",")]
        top = max(levels)
        assert got == pytest.approx([top * f for f in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)], rel=1e-3)

    def test_plateaus_are_omitted_when_asked_or_without_bursts(self, tmp_path, monkeypatch):
        for extra in (["--input-ceiling-v", "2", "--no-plateaus"],
                      ["--input-ceiling-v", "2", "--no-attack-bursts"],
                      ["--no-input-ceiling"]):
            cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=extra)
            assert "--plateau-peaks" not in cmd, extra

    def test_dense_bursts_are_omitted_when_asked_or_without_bursts(self, tmp_path, monkeypatch):
        for extra in (["--input-ceiling-v", "2", "--no-dense-bursts"],
                      ["--input-ceiling-v", "2", "--no-attack-bursts"],
                      ["--no-input-ceiling"]):
            cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=extra)
            assert "--dense-burst-peaks" not in cmd, extra

    def test_mid_tones_are_omitted_when_asked_or_without_bursts(self, tmp_path, monkeypatch):
        for extra in (["--input-ceiling-v", "2", "--no-mid-tones"],
                      ["--input-ceiling-v", "2", "--no-attack-bursts"],
                      ["--no-input-ceiling"]):
            cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=extra)
            assert "--mid-tone-peaks" not in cmd, extra

    def test_explicit_mid_tone_peaks_are_forwarded_verbatim(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2", "--mid-tone-peaks", "1.2,2.0"])
        assert cmd[cmd.index("--mid-tone-peaks") + 1] == "1.2,2.0"

    def test_explicit_lf_tone_peaks_are_forwarded_verbatim(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2", "--lf-tone-peaks", "0.5,1.5"])
        assert cmd[cmd.index("--lf-tone-peaks") + 1] == "0.5,1.5"

    def test_an_explicit_noise_burst_source_wins_over_the_default(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                             extra_argv=["--input-ceiling-v", "2", "--noise-burst-src", "mine.wav",
                                                         "--noise-burst-window", "2,6", "--noise-burst-peak", "1.5"])
        assert cmd[cmd.index("--noise-burst-src") + 1] == "mine.wav"
        assert cmd[cmd.index("--noise-burst-window") + 1] == "2,6"
        assert not (tmp_path / "out.noise_staircase.wav").exists()

    def test_noise_burst_needs_all_three_options(self, tmp_path, monkeypatch):
        with pytest.raises(SystemExit):
            self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                           extra_argv=["--noise-burst-src", "n.wav"])

    def test_input_ceiling_above_the_derived_peak_changes_nothing(self, tmp_path, monkeypatch):
        # an EXPLICIT margin: with the default 'auto', a higher ceiling moves the top chirp up to it by design
        base = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0, extra_argv=["--margin", "2"])
        capped = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                                extra_argv=["--margin", "2", "--input-ceiling-v", "50", "--allow-low-top"])
        assert self._chirps_from_cmd(capped) == self._chirps_from_cmd(base)
        assert self._sweep_peak_from_cmd(capped) == self._sweep_peak_from_cmd(base)

    def test_input_ceiling_must_be_positive(self, tmp_path, monkeypatch):
        with pytest.raises(SystemExit):
            self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=1.0,
                                           extra_argv=["--input-ceiling-v", "0"])

    def test_sweep_peak_scales_with_the_explicit_frac(self, tmp_path, monkeypatch):
        cmd = self._run_main_and_capture_cmd(tmp_path, monkeypatch, worst_onset=5.0,
                                             extra_argv=["--sweep-peak-frac", "2.0", "--no-input-ceiling"])
        assert self._sweep_peak_from_cmd(cmd) == pytest.approx(10.0)


class TestSetupLivespiceSolverIdentityInCache:
    """The findpeak cache key must be sensitive to the ORACLE'S OWN BUILD, not just the
    circuit and knob settings -- otherwise two machines on different livespice-cli revisions
    (or a rebuilt oracle on the same machine) silently collide on the same cache entry, and a
    fleet-wide onset-cache sync would mix incompatible measurements with no way to detect it.

    This is a REGRESSION test, not new coverage of new behavior: solver_identity() already
    rides inside cache_extra for every backend (see _setup()'s own f-string) -- confirmed
    2026-09-21 while designing a cross-machine findpeak-cache sync tool, which depends on this
    already being true. Pins it down explicitly so it can't silently regress.
    """

    def _args(self, schx, oversample=8, iterations=256, peak_max_v=40.0, min_start_v=1e-9,
             sweep_start_v=0.005):
        import types
        return types.SimpleNamespace(backend="livespice", schx=str(schx), range=["Fuzz=0.0,1.0"],
                                     config=None, oversample=oversample, iterations=iterations,
                                     peak_max_v=peak_max_v, min_start_v=min_start_v,
                                     sweep_start_v=sweep_start_v, fixed_params="")

    def test_cache_extra_embeds_the_solver_identity(self, tmp_path, monkeypatch):
        import prepare_excitation as pe
        monkeypatch.setattr(pe, "solver_identity", lambda backend: "livespice:deadbeef1234")
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        _, _, cache_extra, *_ = pe._setup(self._args(schx))
        assert "livespice:deadbeef1234" in cache_extra

    def test_different_solver_identity_produces_a_different_cache_extra(self, tmp_path, monkeypatch):
        import prepare_excitation as pe
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        monkeypatch.setattr(pe, "solver_identity", lambda backend: "livespice:aaaaaaa")
        _, _, a, *_ = pe._setup(self._args(schx))
        monkeypatch.setattr(pe, "solver_identity", lambda backend: "livespice:bbbbbbb")
        _, _, b, *_ = pe._setup(self._args(schx))
        assert a != b

    def test_different_solver_identity_produces_a_different_findpeak_cache_path(self, tmp_path, monkeypatch):
        """End to end: not just cache_extra as a string, but the actual on-disk cache file
        findpeak_cache_key() resolves to -- the property a cross-machine sync tool relies on
        to never merge two builds' entries under one key."""
        import prepare_excitation as pe
        from find_saturation_point import findpeak_cache_key
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")

        monkeypatch.setattr(pe, "solver_identity", lambda backend: "livespice:aaaaaaa")
        _, identity, extra_a, *_ = pe._setup(self._args(schx))
        path_a = findpeak_cache_key(identity, {"Fuzz": 0.5}, extra_a)

        monkeypatch.setattr(pe, "solver_identity", lambda backend: "livespice:bbbbbbb")
        _, _, extra_b, *_ = pe._setup(self._args(schx))
        path_b = findpeak_cache_key(identity, {"Fuzz": 0.5}, extra_b)

        assert path_a != path_b


class TestSetupNgspiceBackend:
    """--backend ngspice (the GENERIC schx-translated path, added 2026-09-11 for a .schx
    circuit whose LiveSPICE render diverges under real signal, e.g. Arbiter Fuzz Face) must
    build an NgspiceSchxBackend, not silently fall through to LiveSpiceBackend or exit as an
    unknown backend."""

    def _args(self, schx=None, range_=None, config=None, oversample=None, peak_max_v=40.0,
             lead_silence_s=3.0, fixed_params="", conv=None, min_start_v=1e-9,
             sweep_start_v=0.005):
        import types
        return types.SimpleNamespace(backend="ngspice", schx=schx, range=range_ or [],
                                     config=config, oversample=oversample,
                                     peak_max_v=peak_max_v, lead_silence_s=lead_silence_s,
                                     fixed_params=fixed_params, conv=conv,
                                     min_start_v=min_start_v, sweep_start_v=sweep_start_v)

    def test_builds_an_ngspice_schx_backend_from_schx_and_range(self, tmp_path):
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        (backend, identity, cache_extra, knob_ranges, fixed, lead_silence_s, label,
         capture) = _setup(self._args(schx=str(schx), range_=["Fuzz=0.0,1.0"]))
        assert isinstance(backend, NgspiceSchxBackend)
        assert identity == schx.read_bytes()
        assert knob_ranges == {"Fuzz": [0.0, 1.0]}
        assert label == "fake.schx"

    def test_cache_extra_names_the_backend_so_it_cannot_collide_with_livespice(self, tmp_path):
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        _, _, cache_extra, *_ = _setup(self._args(schx=str(schx), range_=["Fuzz=0.0,1.0"]))
        assert "backend=ngspice" in cache_extra

    def test_missing_schx_or_range_exits(self):
        with pytest.raises(SystemExit):
            _setup(self._args(schx=None, range_=[]))

    def test_conv_reaches_the_backend_and_the_cache_key(self, tmp_path):
        """A device-model override (e.g. a real transistor fit) must reach the actual
        NgspiceSchxBackend AND the cache_extra key -- otherwise an onset measured under one
        --conv could be served to a caller expecting a different (or no) override."""
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        backend, _, cache_extra, *_ = _setup(self._args(
            schx=str(schx), range_=["Fuzz=0.0,1.0"], conv="bjt_vaf=102.207"))
        assert backend.conv == {"bjt_vaf": "102.207"}
        assert "bjt_vaf=102.207" in cache_extra

    def test_different_conv_produces_a_different_cache_key(self, tmp_path):
        schx = tmp_path / "fake.schx"
        schx.write_text("<Schematic></Schematic>")
        _, _, a, *_ = _setup(self._args(schx=str(schx), range_=["Fuzz=0.0,1.0"],
                                        conv="bjt_vaf=102.207"))
        _, _, b, *_ = _setup(self._args(schx=str(schx), range_=["Fuzz=0.0,1.0"], conv=None))
        assert a != b


class TestSizingProvenance:
    """The recipe must record HOW onsets were derived, not only what they were.

    On 2026-09-12 find_saturation_point's onset rule changed, and every recipe already on disk
    looked identical to a freshly-correct one -- no field distinguished them. Auditing nine
    devices came down to build dates plus a judgement about whether each peak looked physically
    plausible. That is forensics, not provenance.
    """

    @pytest.fixture(autouse=True)
    def sandbox(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

    def _stub(self, monkeypatch, sat_fn):
        def fake(backend, params, tmp, max_v=40.0, lead_silence_s=0.0, **kw):
            return sat_fn(params)
        monkeypatch.setattr("prepare_excitation.find_saturation_point", fake)

    def test_rows_carry_the_method_and_knee_from_each_measurement(self, monkeypatch, tmp_path):
        self._stub(monkeypatch, lambda p: {"onset_99pct_input_v": 0.9, "knee_v": 0.053,
                                            "onset_method": "knee+sat95-v1",
                                            "ceiling_rms": 1.0, "ceiling_at_input_v": 1.0,
                                            "curve": []})
        _worst, rows = worst_case_onset(backend=object(), identity=b"x", cache_extra="e",
                                         knob_ranges={"Gain": [0.0, 1.0]}, fixed={},
                                         tmp=str(tmp_path), quiet=True)
        assert rows and all(r["method"] == "knee+sat95-v1" for r in rows)
        # knee and onset are DIFFERENT quantities and both must survive into the artifact
        assert all(r["knee_v"] == 0.053 and r["onset_v"] == 0.9 for r in rows)
        assert method_summary(rows) == "knee+sat95-v1"

    def test_a_pre_fix_measurement_is_named_not_left_blank(self, monkeypatch, tmp_path):
        """An old cache entry has no method field. Absence is not 'unknown' -- it identifies
        the 99%-of-max rule, which is exactly what a reader needs to see."""
        self._stub(monkeypatch, lambda p: {"onset_99pct_input_v": 21.24, "ceiling_rms": 1.0,
                                            "ceiling_at_input_v": 1.0, "curve": []})
        _worst, rows = worst_case_onset(backend=object(), identity=b"x", cache_extra="e",
                                         knob_ranges={"Gain": [0.0, 1.0]}, fixed={},
                                         tmp=str(tmp_path), quiet=True)
        assert all(r["method"] is None and r["knee_v"] is None for r in rows)
        assert method_summary(rows) == "pre-2026-09-12/99pct-of-max"

    def test_a_run_mixing_methods_is_reported_as_mixed(self):
        """Fresh measurements alongside cache hits from older code. Collapsing that to one
        method would assert a consistency the run does not have."""
        rows = [{"method": "knee+sat95-v1"}, {"method": None}]
        out = method_summary(rows)
        assert out.startswith("MIXED: ")
        assert "knee+sat95-v1" in out and "pre-2026-09-12/99pct-of-max" in out

    def test_summary_is_stable_regardless_of_corner_order(self):
        a = method_summary([{"method": None}, {"method": "knee+sat95-v1"}])
        b = method_summary([{"method": "knee+sat95-v1"}, {"method": None}])
        assert a == b, "provenance must not depend on which corner happened to be probed first"

    def test_empty_rows_do_not_crash_the_recipe_write(self):
        assert method_summary([]) == "pre-2026-09-12/99pct-of-max"


class TestRecipeRecordsWhatItWasSizedAgainst:
    """recipe["sizing"]["inputs"]: the circuit bytes and the grid the onsets were measured on,
    so a later reader can tell a recipe from a different circuit/grid apart from a current one."""

    def _run(self, tmp_path, monkeypatch, range_args=("Gain=0.0,0.5,1.0",)):
        (tmp_path / "gen_fake_ngspice.py").write_text(
            "KNOB_NAMES = ['Gain']\ndef build_deck(**kw): return ''\n")
        monkeypatch.setattr("prepare_excitation.worst_case_onset",
                            lambda *a, **kw: (5.0, [{"corner": "worst", "onset_v": 5.0}]))
        out = tmp_path / "out.wav"

        def fake_run(cmd, check=True):    # stands in for build_excitation.py: writes its recipe
            out.with_suffix(".recipe.json").write_text(json.dumps({"tool": "build_excitation.py", "args": {}}))
        monkeypatch.setattr("prepare_excitation.subprocess.run", fake_run)
        argv = ["prepare_excitation.py", "--backend", "ngspice-deck", "--pedal-dir", str(tmp_path),
                "--module", "gen_fake_ngspice", "--sweep-file", "clip.wav", "--output", str(out),
                "--fixed-params", "Level=0.5"]
        for r in range_args:
            argv += ["--range", r]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        return json.loads(out.with_suffix(".recipe.json").read_text())["sizing"]["inputs"]

    def test_inputs_block_is_written(self, tmp_path, monkeypatch):
        inp = self._run(tmp_path, monkeypatch)
        assert inp["circuit"]["kind"] == "deck-module"
        assert inp["circuit"]["sha256"] == hashlib.sha256((tmp_path / "gen_fake_ngspice.py").read_bytes()).hexdigest()
        assert inp["grid"] == {"Gain": [0.0, 0.5, 1.0]}
        assert inp["fixed"] == {"Level": 0.5}
        assert isinstance(inp["sample_grid"], int)
        assert "backend=ngspice-deck" in inp["conditions"]

    def test_it_round_trips_through_compare(self, tmp_path, monkeypatch):
        import sizing_inputs
        inp = self._run(tmp_path, monkeypatch)
        ok = sizing_inputs.compare(inp, circuit_sha256=inp["circuit"]["sha256"],
                                   knob_ranges={"Gain": [0.0, 0.5, 1.0]}, fixed={"Level": 0.5})
        assert ok["status"] == "match"
        moved = sizing_inputs.compare(inp, circuit_sha256=inp["circuit"]["sha256"],
                                      knob_ranges={"Gain": [0.0, 0.25, 0.5, 1.0]}, fixed={"Level": 0.5})
        assert moved["status"] == "stale"
