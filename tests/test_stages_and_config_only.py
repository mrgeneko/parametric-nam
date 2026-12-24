"""Step 3 of docs/config-workflow-plan.md: the stage flags became --stages, the training, renderer
and gate settings became config-only, and removed flags say what to use instead."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pipeline_config as pc  # noqa: E402
import run_pipeline as rp  # noqa: E402


def _stages(argv):
    """Derive the skip flags the way main() does, from a parsed argv."""
    args = rp.build_parser().parse_args(argv)
    stages = {x.strip() for x in args.stages.split(",") if x.strip()}
    return {"generate", "combine", "train", "release"} - stages


def test_default_runs_every_stage():
    assert _stages([]) == set()


def test_release_only_is_stages_release():
    assert _stages(["--stages", "release"]) == {"generate", "combine", "train"}


def test_train_and_release_skips_generate_and_combine():
    assert _stages(["--stages", "train,release"]) == {"generate", "combine"}


def test_unknown_stage_is_an_error():
    r = subprocess.run([sys.executable, str(HERE / "run_pipeline.py"), "--stages", "generate,bogus",
                        "--workspace", "/tmp/nope"], capture_output=True, text=True)
    assert r.returncode == 2 and "unknown stage" in r.stderr


@pytest.mark.parametrize("flag", ["--skip-generate", "--skip-train", "--release-only", "--no-release"])
def test_removed_stage_flags_say_what_to_use(flag):
    msg = pc.REMOVED_FLAGS[flag]
    assert "--stages" in msg
    r = subprocess.run([sys.executable, str(HERE / "run_pipeline.py"), flag, "--workspace", "/tmp/nope"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "was removed" in r.stderr and "--stages" in r.stderr


def test_removed_training_flag_says_it_is_a_config_key():
    assert "config.toml" in pc.REMOVED_FLAGS["--val-split"] and "val_split" in pc.REMOVED_FLAGS["--val-split"]


def test_a_removed_flag_is_no_longer_a_parser_option():
    ap = rp.build_parser()
    options = {o for a in ap._actions for o in a.option_strings}
    assert not (set(pc.REMOVED_FLAGS) & options)
    assert "skip_generate" not in {a.dest for a in ap._actions} and "val_split" not in {a.dest for a in ap._actions}


def test_config_only_keys_all_have_a_default():
    missing = (pc.CONFIG_ONLY - {"input_level_dbu"}) - set(rp.CONFIG_ONLY_DEFAULTS)
    assert not missing, f"config-only keys with no default (a run that omits them would crash): {sorted(missing)}"


def test_config_only_defaults_are_what_the_flags_used_to_default_to():
    ap = rp.build_parser()
    assert ap.get_default("val_split") == 0.05 and ap.get_default("restart_mult") == 2
    assert ap.get_default("repeats") == 1 and ap.get_default("transient_margin") == 1.0


def test_a_config_value_overrides_the_default(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("val-split = 0.2\n")
    ap = rp.build_parser()
    ap.set_defaults(**rp.load_config(cfg))
    assert ap.parse_args([]).val_split == 0.2


def test_removed_keys_are_not_valid_config_keys():
    assert not (set(pc.REMOVED_KEYS) & pc.valid_keys())


def test_a_config_that_sets_a_removed_key_says_where_it_went(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("skip-train = true\n")
    with pytest.raises(pc.ConfigError, match="--stages"):
        pc.load(cfg)


def test_cli_only_is_just_stages():
    assert pc.CLI_ONLY == {"stages", "release_on_hold"}   # a per-run override, never a standing config setting
