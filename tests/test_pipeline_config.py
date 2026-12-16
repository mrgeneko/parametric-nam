"""pipeline_config.load: parity with run_pipeline.load_config, and unknown keys are errors.

Parity is the guarantee step 1 makes: callers switch to the new loader in step 2 without any
change in what a config means, so to_flat() must equal the old loader's output key for key."""
import glob
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline_config as pc  # noqa: E402
import run_pipeline as rp  # noqa: E402

FULL = '''
schx = "~/work/amp.schx"
input = "/tmp/in.wav"
backend = "acm"
oversample = "auto"
widths = [8, 16]
crop-len = 48000
steps-per-epoch = 50
epochs = 10
batch_size = 64
lr = 0.001
trainer = "cpu"

[knobs]
Gain = [0.1, 0.5, 1.0]
Tone = [0.0, 1.0]

[fixed]
Mode = 2
Power = 1

[defaults]
Volume = 0.7

[knob-boost]
Tone = 2.0

[knob-kind]
Gain = "drive"
Tone = "hi"
'''


def _write(tmp_path, text, name="dev.config.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_full_config_matches_the_old_loader_key_for_key(tmp_path):
    p = _write(tmp_path, FULL)
    assert pc.load(p).to_flat() == rp.load_config(p)


def test_a_config_with_no_tables_matches(tmp_path):
    p = _write(tmp_path, 'schx = "a.schx"\ninput = "x.wav"\nbackend = "livespice"\n')
    assert pc.load(p).to_flat() == rp.load_config(p)


def test_typed_accessors(tmp_path):
    c = pc.load(_write(tmp_path, FULL))
    assert c.backend == "acm" and str(c.input) == "/tmp/in.wav"
    assert str(c.schx).endswith("amp.schx") and not str(c.schx).startswith("~")


def test_unknown_key_is_an_error_with_a_suggestion(tmp_path):
    p = _write(tmp_path, 'schx = "a.schx"\nepoch = 10\n')
    with pytest.raises(pc.ConfigError) as e:
        pc.load(p)
    assert "`epoch`" in str(e.value) and "did you mean `epochs`" in str(e.value)


def test_bounds_is_a_real_run_pipeline_key_and_is_accepted(tmp_path):
    # `bounds` sets the per-knob range under --random: a valid run_pipeline key, so it loads
    p = _write(tmp_path, 'bounds = ["Gain=0.1,1.0"]\n')
    assert pc.load(p).to_flat()["bounds"] == ["Gain=0.1,1.0"]


def test_a_config_with_no_knobs_table_loads_and_has_no_knob_ranges(tmp_path):
    # the Mark V config that failed in prepare_excitation had no [knobs] table: its knobs came
    # from the command line. The loader cannot know that, so it loads, and to_flat has no ranges.
    p = _write(tmp_path, 'schx = "a.schx"\nbounds = ["Gain=0.1,1.0"]\n')
    assert "ranges" not in pc.load(p).to_flat()


def test_unknown_table_names_the_nearest_table(tmp_path):
    p = _write(tmp_path, '[knob]\nGain = [0.1, 1.0]\n')
    with pytest.raises(pc.ConfigError, match=r"did you mean \[knobs\]"):
        pc.load(p)


def test_scalar_knobs_is_refused_with_the_table_to_use(tmp_path):
    p = _write(tmp_path, 'knobs = "Gain"\n')
    with pytest.raises(pc.ConfigError, match=r"\[knobs\] table"):
        pc.load(p)


def test_a_table_that_is_not_a_table_is_refused(tmp_path):
    p = _write(tmp_path, 'knobs = 3\n')
    with pytest.raises(pc.ConfigError):
        pc.load(p)


def test_every_key_the_real_configs_use_is_accepted():
    """The repo's real configs (where they exist on this machine) must all load: a valid key the
    schema rejects would be a regression in step 1."""
    paths = sorted(glob.glob(str(Path.home() / "work/parametric-devices/amps/*.config.toml")))
    if not paths:
        pytest.skip("no device configs on this machine")
    for p in paths:
        try:
            cfg = pc.load(p)
        except pc.ConfigError as e:
            if "unknown table" in str(e) or "unknown key" in str(e):
                pytest.fail(str(e))
            raise
        assert cfg.to_flat() == rp.load_config(Path(p)), p


# ---------------------------------------------------------------------------
# the schema and the parser stay in step. Each flag is either a config key or CLI-only, and each
# config key is either a flag or config-only. A new flag with no decision, or a stale entry, fails.
# ---------------------------------------------------------------------------
def _parser_keys():
    return {a.dest for a in rp.build_parser()._actions if a.dest and a.dest != "help"}


def test_every_parser_flag_is_decided_as_config_or_cli_only():
    undecided = _parser_keys() - (pc.CONFIG_KEYS | pc.CLI_ONLY)
    assert not undecided, f"add these to CONFIG_KEYS or CLI_ONLY in pipeline_config.py: {sorted(undecided)}"


def test_every_config_key_is_a_flag_or_config_only():
    stale = pc.CONFIG_KEYS - (_parser_keys() | pc.CONFIG_ONLY)
    assert not stale, f"CONFIG_KEYS entries that are neither a flag nor in CONFIG_ONLY: {sorted(stale)}"


def test_config_only_keys_have_no_flag():
    clash = pc.CONFIG_ONLY & _parser_keys()
    assert not clash, f"CONFIG_ONLY keys that still have a flag (remove the flag): {sorted(clash)}"


def test_config_and_cli_only_do_not_overlap():
    assert not (pc.CONFIG_KEYS & pc.CLI_ONLY)


def test_the_loader_takes_its_keys_from_the_schema(tmp_path):
    assert pc.valid_keys() == pc.CONFIG_KEYS | pc.CONFIG_ONLY


def test_load_raw_keeps_the_file_as_written(tmp_path):
    """The tools that read TOML spelling (pedal-dir, probe-node, the [knobs] and [fixed] dicts) get
    the validated file unchanged: hyphens kept, tables as dicts, paths not expanded."""
    p = _write(tmp_path, 'pedal-dir = "~/pedals"\nprobe-node = "OUT"\n[knobs]\nGain = [0.1, 1.0]\n[fixed]\nMode = 2\n')
    raw = pc.load_raw(p)
    assert raw == {"pedal-dir": "~/pedals", "probe-node": "OUT", "knobs": {"Gain": [0.1, 1.0]}, "fixed": {"Mode": 2}}
