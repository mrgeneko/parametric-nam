"""Tests for run_pipeline.py's pure, already-extracted-for-testability logic: the
reproducible-path rewriter (portable()), the training-command flag-forwarding
(build_train_cmd()), the per-circuit TOML config loader (load_config()), and the
missing-combinations fail-fast gate (check_missing_combinations()).

None of these invoke gen_dataset_from_schx.py/param_train.py as subprocesses -- they test
the command/decision construction directly.

See run_pipeline.py.
"""
import io
import sys
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_pipeline as rp


# --------------------------------------------------------------------------- portable()

def test_portable_leaves_an_unrelated_path_unchanged():
    assert rp.portable("/some/other/place/file.wav") == "/some/other/place/file.wav"


def test_portable_rewrites_a_path_under_parametric_nam_itself():
    p = rp.HERE / "gen_dataset_from_schx.py"
    assert rp.portable(p) == "${PARAMETRIC_NAM:-$HOME/work/parametric-nam}/gen_dataset_from_schx.py"


def test_portable_rewrites_a_path_under_each_known_sibling_repo():
    cases = {
        rp.HERE.parent / "parametric-devices" / "pedals" / "X.schx":
            "${PARAMETRIC_DEVICES:-$HOME/work/parametric-devices}/pedals/X.schx",
        rp.HERE.parent / "sweep-files" / "sweep120s.wav":
            "${SWEEP_FILES:-$HOME/work/sweep-files}/sweep120s.wav",
        rp.HERE.parent / "livespice-cli" / "publish" / "livespice_cli":
            "${LIVESPICE_CLI_REPO:-$HOME/work/livespice-cli}/publish/livespice_cli",
    }
    for path, expected in cases.items():
        assert rp.portable(path) == expected


def test_portable_matches_a_sibling_repo_before_falling_back_to_home():
    # A sibling repo living under $HOME must match the MORE SPECIFIC sibling-repo entry
    # (its own ${VAR:-...} template), not the bare "$HOME/..." fallback string -- sibling
    # entries are checked first.
    p = rp.HERE.parent / "parametric-devices" / "devices.toml"
    result = rp.portable(p)
    assert result == "${PARAMETRIC_DEVICES:-$HOME/work/parametric-devices}/devices.toml"
    assert not result.startswith("$HOME/")


def test_portable_matches_exact_base_path_with_no_trailing_content():
    assert rp.portable(rp.HERE) == "${PARAMETRIC_NAM:-$HOME/work/parametric-nam}"


def test_portable_falls_back_to_home_for_an_unmatched_home_subpath():
    p = Path.home() / "Documents" / "notes.txt"
    assert rp.portable(p) == "$HOME/Documents/notes.txt"


def test_portable_accepts_a_path_object_or_a_string_identically():
    p = rp.HERE / "README.md"
    assert rp.portable(p) == rp.portable(str(p))


# --------------------------------------------------------------------------- build_train_cmd()

def _base_args(**overrides):
    defaults = dict(
        nam_output=Path("/tmp/out.param.nam"), checkpoint_dir=Path("/tmp/ckpt"),
        restart_period=2000, restart_mult=2, restart_decay=0.97, restart_max_period=None,
        lr_gamma=0.993,
        stale_cycles=None, stale_epochs=None, batch_size=32, lr=1e-3,
        crop_len=48000, mrstft_weight=0.5, val_split=0.1, val_passes=1, device="cpu",
        seed=0, widths=None, mmap=True, resume=None, amp="fp16", init_from=None,
        param_sensitivity=False, knob_boost=None, per_tier_clip=False, clip_norm=1.0,
        spectral_norm=False, lora_rank=None,
        trainer="torch",   # these cases check the param_train.py command; the default is now cpu
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_build_train_cmd_always_forwards_amp_even_when_off():
    # The 2026-07-31 incident this guards against: `if args.amp != "off"` used to silently
    # drop the flag when the caller explicitly asked for --amp off, since param_train.py's
    # own default is "fp16", not "off" -- so the omission was NOT equivalent to "off".
    cmd = rp.build_train_cmd(_base_args(amp="off"), Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    assert "--amp" in cmd
    assert cmd[cmd.index("--amp") + 1] == "off"


def test_build_train_cmd_forwards_amp_for_every_value_not_just_off():
    for value in ("off", "fp16", "bf16"):
        cmd = rp.build_train_cmd(_base_args(amp=value), Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
        assert cmd[cmd.index("--amp") + 1] == value


def test_build_train_cmd_omits_optional_flags_when_falsy():
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    for flag in ("--widths", "--no-mmap", "--resume", "--init-from", "--param-sensitivity",
                 "--knob-boost", "--per-tier-clip", "--spectral-norm", "--lora-rank"):
        assert flag not in cmd


def test_build_train_cmd_includes_optional_flags_when_set():
    args = _base_args(widths="3,5,8", mmap=False, resume=Path("/tmp/ckpt/latest.pt"),
                       init_from=Path("/tmp/base.pt"), param_sensitivity=True,
                       knob_boost="drive=2.0", per_tier_clip=True, spectral_norm=True,
                       lora_rank=4)
    cmd = rp.build_train_cmd(args, Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--widths") + 1] == "3,5,8"
    assert "--no-mmap" in cmd
    assert cmd[cmd.index("--resume") + 1] == Path("/tmp/ckpt/latest.pt")
    assert cmd[cmd.index("--init-from") + 1] == Path("/tmp/base.pt")
    assert "--param-sensitivity" not in cmd   # param_train.py has no such option
    assert cmd[cmd.index("--knob-boost") + 1] == "drive=2.0"
    assert "--per-tier-clip" in cmd
    assert "--spectral-norm" in cmd
    assert cmd[cmd.index("--lora-rank") + 1] == "4"


def test_build_train_cmd_forwards_optimizer_and_weight_decay_only_when_asked():
    plain = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    assert "--optimizer" not in plain and "--weight-decay" not in plain
    cmd = rp.build_train_cmd(_base_args(optimizer="adam", weight_decay=0.0), Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--optimizer") + 1] == "adam"
    assert cmd[cmd.index("--weight-decay") + 1] == 0.0   # zero is a real value, not "unset"


def test_build_train_cmd_uses_the_passed_epochs_and_steps_not_args_own():
    # epochs is DERIVED and passed in separately, and steps-per-epoch is forwarded so
    # param_train.py can derive repeats itself -- both must win over anything of the same name
    # on args, since args may not even have them for every call site.
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=12345, steps_per_epoch_arg=7)
    assert cmd[cmd.index("--epochs") + 1] == 12345
    assert cmd[cmd.index("--steps-per-epoch") + 1] == 7
    assert "--repeats" not in cmd, "repeats must be DERIVED by param_train, not passed"


def test_build_train_cmd_rollback_forwarded_only_when_factor_set():
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert "--rollback-factor" not in cmd
    cmd = rp.build_train_cmd(_base_args(rollback_factor=0.0, rollback_patience=2), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert "--rollback-factor" not in cmd and "--rollback-patience" not in cmd
    cmd = rp.build_train_cmd(_base_args(rollback_factor=5.0, rollback_patience=2, rollback_every=10),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--rollback-factor") + 1] == "5.0"
    assert cmd[cmd.index("--rollback-patience") + 1] == "2"
    assert cmd[cmd.index("--rollback-every") + 1] == "10"
    assert cmd[cmd.index("--rollback-lr-scale") + 1] == "0.5"
    assert cmd[cmd.index("--max-rollbacks") + 1] == "5"
    assert "--rollback-lr-recover" not in cmd


def test_build_train_cmd_clip_norm_only_forwarded_when_non_default():
    cmd = rp.build_train_cmd(_base_args(clip_norm=1.0), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert "--clip-norm" not in cmd
    cmd = rp.build_train_cmd(_base_args(clip_norm=0.5), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--clip-norm") + 1] == 0.5


# --------------------------------------------------------------------------- load_config()

def test_load_config_scalars_map_by_dest_hyphen_or_underscore(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('backend = "ngspice"\ncrop-len = 96000\nlr = 0.0005\n')
    out = rp.load_config(cfg)
    assert out["backend"] == "ngspice"
    assert out["crop_len"] == 96000
    assert out["lr"] == 0.0005


def test_load_config_widths_list_becomes_a_comma_joined_string(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("widths = [3, 4, 8]\n")
    assert rp.load_config(cfg)["widths"] == "3,4,8"


def test_load_config_path_dests_are_expanded_to_path_objects(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('dataset-dir = "~/work/tmp/ds"\nschx = "~/work/parametric-devices/x.schx"\n')
    out = rp.load_config(cfg)
    assert isinstance(out["dataset_dir"], Path)
    assert str(out["dataset_dir"]).startswith(str(Path.home()))
    assert isinstance(out["schx"], Path)


def test_load_config_knobs_table_expands_to_knobs_and_ranges(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[knobs]\n"
        "gain = [0.1, 0.5, 0.9]\n"
        "tone = [0.0, 1.0]\n"
    )
    out = rp.load_config(cfg)
    assert out["knobs"] == "gain,tone"
    assert "gain=0.1,0.5,0.9" in out["ranges"]
    assert "tone=0.0,1.0" in out["ranges"]


def test_load_config_fixed_table_expands_to_a_kv_string(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[fixed]\nRock = 0\nSag = 1\n')
    out = rp.load_config(cfg)
    assert out["fixed_params"] == "Rock=0,Sag=1"


def test_load_config_knob_boost_and_knob_kind_tables_expand(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[knob-boost]\ndrive = 2.0\n'
        '[knob-kind]\ntone = "hi"\n'
    )
    out = rp.load_config(cfg)
    assert out["knob_boost"] == "drive=2.0"
    assert out["knob_kind"] == "tone=hi"


def test_load_config_absent_tables_are_simply_not_present(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('backend = "livespice"\n')
    out = rp.load_config(cfg)
    for key in ("knobs", "ranges", "fixed_params", "defaults", "knob_boost", "knob_kind"):
        assert key not in out


# --------------------------------------------------------------------------- check_missing_combinations()

def _write_dataset(tmp_path, expected, rows):
    (tmp_path / "config.json").write_text(json.dumps({"combination_count": expected}))
    fieldnames = sorted({k for r in rows for k in r})
    import csv
    with open(tmp_path / "params.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_check_missing_combinations_noop_when_nothing_generated_yet(tmp_path):
    fh = io.StringIO()
    rp.check_missing_combinations(tmp_path, fh, allow_missing=False)  # no config.json/params.csv
    assert fh.getvalue() == ""


def test_check_missing_combinations_noop_when_all_succeeded(tmp_path):
    _write_dataset(tmp_path, expected=2,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "1", "gain": 0.5}])
    fh = io.StringIO()
    rp.check_missing_combinations(tmp_path, fh, allow_missing=False)
    assert fh.getvalue() == ""


def test_check_missing_combinations_exits_by_default_when_some_failed(tmp_path):
    _write_dataset(tmp_path, expected=2,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "diverged"}])
    fh = io.StringIO()
    with pytest.raises(SystemExit):
        rp.check_missing_combinations(tmp_path, fh, allow_missing=False)
    assert "1 of 2 combinations failed" in fh.getvalue()
    assert "diverged" in fh.getvalue()


def test_check_missing_combinations_warns_but_proceeds_with_allow_missing(tmp_path):
    _write_dataset(tmp_path, expected=2,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "diverged"}])
    fh = io.StringIO()
    rp.check_missing_combinations(tmp_path, fh, allow_missing=True)  # must not raise
    assert "WARNING" in fh.getvalue()


def test_check_missing_combinations_passes_when_a_failed_combo_was_later_rerendered_ok(tmp_path):
    """params.csv is append-only, so a retried combination has BOTH its old failed row and its
    new ok row. The gate must read the LATEST row per idx -- 2026-09-25: Bluesbreaker combo 12
    failed at oversample 8, re-rendered fine at 32, and the stale failed row still stopped the
    pipeline, so the documented "re-run the failed ones" recovery could never pass."""
    _write_dataset(tmp_path, expected=3,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "exceeds the supply rail"},
                          {"idx": 2, "ok": "1", "gain": 0.9},
                          {"idx": 1, "ok": "1", "gain": 0.5}])            # the retry, appended last
    fh = io.StringIO()
    rp.check_missing_combinations(tmp_path, fh, allow_missing=False)     # must NOT exit
    assert fh.getvalue() == ""


def test_check_missing_combinations_still_fails_when_the_retry_also_failed(tmp_path):
    _write_dataset(tmp_path, expected=2,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "first failure"},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "second failure"}])
    fh = io.StringIO()
    with pytest.raises(SystemExit):
        rp.check_missing_combinations(tmp_path, fh, allow_missing=False)
    out = fh.getvalue()
    assert "1 of 2 combinations failed" in out        # ONE failed combination, not two rows
    assert "second failure" in out and "first failure" not in out


def test_check_missing_combinations_latest_row_wins_even_when_it_is_the_failure(tmp_path):
    """Order matters, not 'has any ok row': a combination that later regressed is failed."""
    _write_dataset(tmp_path, expected=2,
                    rows=[{"idx": 0, "ok": "1", "gain": 0.1},
                          {"idx": 1, "ok": "1", "gain": 0.5},
                          {"idx": 1, "ok": "0", "gain": 0.5, "error": "regressed"}])
    fh = io.StringIO()
    with pytest.raises(SystemExit):
        rp.check_missing_combinations(tmp_path, fh, allow_missing=False)
    assert "regressed" in fh.getvalue()


def test_check_missing_combinations_noop_when_combination_count_is_absent(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({}))
    (tmp_path / "params.csv").write_text("idx,ok\n0,1\n")
    fh = io.StringIO()
    rp.check_missing_combinations(tmp_path, fh, allow_missing=False)
    assert fh.getvalue() == ""


# --------------------------------------------------------------- --workspace

class TestApplyWorkspace:
    """--workspace collapses five path flags into one, WITHOUT ever silently winning over
    a path the user actually stated."""

    def _args(self, ws=None, **over):
        d = dict(workspace=ws, dataset_dir=None, checkpoint_dir=None, nam_output=None,
                 release_dir=None, log=None)
        d.update(over)
        return SimpleNamespace(**d)

    def test_it_fills_every_output_path_from_one_directory(self, tmp_path):
        a = self._args(tmp_path / "duke_run1")
        filled = rp.apply_workspace(a)
        assert a.dataset_dir    == tmp_path / "duke_run1" / "dataset"
        assert a.checkpoint_dir == tmp_path / "duke_run1" / "checkpoints"
        assert a.release_dir    == tmp_path / "duke_run1" / "release"
        assert a.log            == tmp_path / "duke_run1" / "pipeline.log"
        assert set(filled) == {"dataset_dir", "checkpoint_dir", "release_dir", "log",
                               "nam_output"}

    def test_the_model_is_named_after_the_workspace(self, tmp_path):
        """Not a fixed model.param.nam -- these get copied out and shared, and four devices'
        worth of identically-named files in one folder is useless."""
        a = self._args(tmp_path / "duke_of_tone")
        rp.apply_workspace(a)
        assert a.nam_output.name == "duke_of_tone.param.nam"

    def test_an_explicit_path_always_wins(self, tmp_path):
        """The dataset is the artifact routinely parked on another disk (Duke's is 7.99 GB),
        so --workspace must not make that impossible."""
        a = self._args(tmp_path / "ws", dataset_dir=Path("/Volumes/SSD1/duke_ds"))
        filled = rp.apply_workspace(a)
        assert a.dataset_dir == Path("/Volumes/SSD1/duke_ds")
        assert "dataset_dir" not in filled
        assert a.checkpoint_dir == tmp_path / "ws" / "checkpoints"   # the rest still fill

    def test_no_workspace_changes_nothing(self):
        a = self._args(None)
        assert rp.apply_workspace(a) == []
        assert a.dataset_dir is None and a.nam_output is None


class TestGuardWorkspaceReuse:
    """A workspace is PER RUN. The mistake to prevent is aiming a second, different run at
    the first one's directory and overwriting its checkpoints and model."""

    def test_a_fresh_workspace_is_stamped_with_its_config(self, tmp_path):
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, "schx = 'x.schx'\n", force=False)
        assert (tmp_path / "ws" / "config.toml").read_text() == "schx = 'x.schx'\n"

    def test_rerunning_the_same_config_is_allowed(self, tmp_path):
        """A repeat run is a resume after a crash, not an overwrite -- and generation already
        skips when outputs.npy exists. The permissive case must stay permissive."""
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, "schx = 'x.schx'\n", force=False)
        rp.guard_workspace_reuse(a, "schx = 'x.schx'\n", force=False)   # must not raise

    def test_a_different_config_is_refused(self, tmp_path):
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, "schx = 'duke.schx'\n", force=False)
        with pytest.raises(SystemExit) as e:
            rp.guard_workspace_reuse(a, "schx = 'mesa.schx'\n", force=False)
        assert "different config" in str(e.value).lower()
        assert "--force-workspace" in str(e.value)

    def test_force_workspace_overrides(self, tmp_path):
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, "schx = 'duke.schx'\n", force=False)
        rp.guard_workspace_reuse(a, "schx = 'mesa.schx'\n", force=True)   # must not raise

    def test_no_config_claims_nothing_and_blocks_nothing(self, tmp_path):
        """run_pipeline can be driven by pure CLI. With no --config there is nothing to
        compare, so the guard must not invent a verdict."""
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, None, force=False)
        assert not (tmp_path / "ws" / "config.toml").exists()

    def test_force_restamps_so_the_guard_stays_armed(self, tmp_path):
        """After --force-workspace the directory holds the NEW run, so it must say so. If the
        old stamp survived, the next run would compare against a config no longer present --
        one --force would silently disarm the guard from then on."""
        a = SimpleNamespace(workspace=tmp_path / "ws")
        rp.guard_workspace_reuse(a, "schx = 'duke.schx'\n", force=False)
        rp.guard_workspace_reuse(a, "schx = 'mesa.schx'\n", force=True)
        assert (tmp_path / "ws" / "config.toml").read_text() == "schx = 'mesa.schx'\n"
        with pytest.raises(SystemExit):        # a THIRD, different config still blocked
            rp.guard_workspace_reuse(a, "schx = 'other.schx'\n", force=False)


class TestSetInputLine:
    """Pointing a config's `input` at a newly-built excitation.

    Shared by scaffold_config.py (first-pass excitation, placeholder grid) and
    prepare_excitation.py (re-size once grid_adequacy settled the real grid). Before this
    was shared, only the scaffold did it, so re-sizing left `input` naming the excitation it
    had just superseded -- and Mesa ORANGE/RED trained against that stale pointer.
    """

    def test_it_replaces_an_existing_input_line(self):
        t = 'schx = "a.schx"\ninput      = "/old/exc.wav"\nbackend = "livespice"\n'
        out = rp.set_input_line(t, "/new/exc.wav")
        assert '"/new/exc.wav"' in out and "/old/exc.wav" not in out
        assert 'backend = "livespice"' in out          # nothing else disturbed

    def test_it_takes_the_stale_comment_with_it(self):
        """A multi-line explanation of the PREVIOUS excitation must not outlive the value it
        explains -- that comment is how a reader decides whether to trust the file."""
        t = ('schx = "a.schx"\n'
             'input      = "/old/exc.wav"\n'
             '   # built from a hand-picked 15.4369 V peak\n'
             '   # never measured against any corner set\n'
             'backend = "livespice"\n')
        out = rp.set_input_line(t, "/new/exc.wav", "measured: 20.8276 V")
        assert "hand-picked" not in out and "never measured" not in out
        assert "measured: 20.8276 V" in out
        assert 'backend = "livespice"' in out

    def test_an_absent_input_key_is_inserted_after_schx(self):
        """scaffold's _replace_line RAISED here. A config whose excitation has not been built
        yet legitimately has no `input` line -- and that is the config this is most often
        called on. Mesa RED's was exactly this shape."""
        t = 'schx       = "/a/b.schx"\nbackend    = "livespice"\n'
        out = rp.set_input_line(t, "/w/exc.wav")
        lines = [l for l in out.splitlines() if l.strip()]
        assert lines[0].startswith("schx") and lines[1].startswith("input")
        assert lines[2].startswith("backend")

    def test_it_still_works_with_no_schx_line_at_all(self):
        out = rp.set_input_line('backend = "livespice"\n', "/w/exc.wav")
        assert out.splitlines()[0].startswith("input")

    def test_the_hand_written_commentary_survives(self):
        """These configs are mostly prose explaining WHY each value is what it is. A TOML
        round-trip would delete all of it, which is why this is a line splice."""
        t = ('# WHY THIS FILE EXISTS AT ALL. The 2026-09-02 run predates the config\n'
             '# convention and was driven by hand-assembled CLI arguments.\n'
             'schx       = "/a/b.schx"\n'
             'input      = "/old.wav"\n'
             '\n'
             '# MEASURED, not guessed -- see measure_truncation.py\n'
             'oversample = 8\n')
        out = rp.set_input_line(t, "/new.wav")
        assert "WHY THIS FILE EXISTS AT ALL" in out
        assert "MEASURED, not guessed" in out
        assert "oversample = 8" in out

    def test_the_result_is_still_valid_toml_naming_the_new_wav(self, tmp_path):
        import tomllib
        t = 'schx       = "/a/b.schx"\nbackend    = "livespice"\noversample = 8\n'
        out = rp.set_input_line(t, "/w/exc.wav", "worst-case onset 20.8276 V")
        d = tomllib.loads(out)
        assert d["input"] == "/w/exc.wav"
        assert d["schx"] == "/a/b.schx" and d["oversample"] == 8

    def test_rewriting_twice_leaves_one_input_line(self):
        """scaffold_config.py used to overwrite the line prepare_excitation.py had just
        written, replacing its measured onset/corner numbers with something vaguer. Whatever
        the writer, the file must end up with exactly one `input` key."""
        t = 'schx = "a.schx"\nbackend = "livespice"\n'
        out = rp.set_input_line(t, "/w/exc.wav", "onset 20.8276 V across 104 corners")
        out = rp.set_input_line(out, "/w/exc.wav", "built by the scaffold")
        assert len([l for l in out.splitlines() if l.startswith("input")]) == 1
        assert "onset 20.8276" not in out and "built by the scaffold" in out
        import tomllib
        assert tomllib.loads(out)["input"] == "/w/exc.wav"


def test_explicit_repeats_is_still_forwarded():
    """--repeats is derived by param_train.py now, but an EXPLICIT one must still win --
    otherwise there is no escape hatch for a deliberate override."""
    a = _base_args()
    a.repeats, a.repeats_explicit = 99, True
    cmd = rp.build_train_cmd(a, Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=50)
    assert cmd[cmd.index("--repeats") + 1] == 99


def test_repeats_not_forwarded_when_merely_defaulted():
    """The whole point: run_pipeline must not hand param_train a repeats it did not ask for.
    Deriving in both places is what made them disagree -- Mesa Orange was handed 6 and
    trained at 20, so its SGDR cycles ran 3.3x longer than --restart-period implied."""
    a = _base_args()
    a.repeats, a.repeats_explicit = 1, False
    cmd = rp.build_train_cmd(a, Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=50)
    assert "--repeats" not in cmd


def test_build_train_cmd_omits_restart_max_period_unless_explicitly_set():
    """Omitting it lets param_train.py's own default cap (and its auto-disable rule) apply.
    Mirroring the number here is how two sources of truth drift apart."""
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=1)
    assert "--restart-max-period" not in [str(x) for x in cmd]


def test_build_train_cmd_forwards_restart_max_period_zero_as_an_opt_out():
    """0 is a meaningful explicit value (opt out of the cap), so a truthiness test here
    would silently swallow it -- the exact bug --restart-decay's help documents."""
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(restart_max_period=0), Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=1)]
    assert "--restart-max-period" in cmd
    assert cmd[cmd.index("--restart-max-period") + 1] == "0"


def test_build_train_cmd_forwards_an_explicit_restart_max_period():
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(restart_max_period=800), Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=1)]
    assert cmd[cmd.index("--restart-max-period") + 1] == "800"


def test_build_train_cmd_omits_stale_rules_unless_explicitly_set():
    """param_train.py chooses BETWEEN the two plateau rules based on whether the cycle cap
    is active. Forwarding either unconditionally (as --stale-cycles was until 2026-09-16)
    overrides that choice and reinstates the rule that would have stopped 14 of 41 real
    runs early -- one of them forfeiting a 2.615x better model."""
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(), Path("/tmp/ds"), epochs=0, steps_per_epoch_arg=1)]
    assert "--stale-cycles" not in cmd
    assert "--stale-epochs" not in cmd


def test_build_train_cmd_forwards_explicit_stale_rules_including_zero():
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(stale_cycles=0, stale_epochs=900), Path("/tmp/ds"), epochs=0,
        steps_per_epoch_arg=1)]
    assert cmd[cmd.index("--stale-cycles") + 1] == "0"
    assert cmd[cmd.index("--stale-epochs") + 1] == "900"


class TestFleetGenerateCommand:
    """STEP 3 fleet dispatch (docs/implementation-roadmap.md item 9): delegates to
    distribute_pull.py rather than re-deriving gen_cmd's ~40 flags a second time."""

    def test_dispatches_gen_dataset_via_distribute_pull(self, tmp_path):
        cfg = tmp_path / "d.config.toml"
        cmd = rp.fleet_generate_command(cfg, tmp_path / "dataset", ["h1"], {"h1": "/repo"},
                                        None, None)
        assert cmd[1].endswith("distribute_pull.py")
        assert cmd[cmd.index("--tool") + 1] == "gen_dataset"
        assert cmd[cmd.index("--config") + 1] == str(cfg)

    def test_collect_is_the_local_dataset_dir_output_is_a_remote_scratch_dir(self, tmp_path):
        cfg = tmp_path / "d.config.toml"
        dataset_dir = tmp_path / "runs" / "my_run" / "dataset"
        cmd = rp.fleet_generate_command(cfg, dataset_dir, ["h1"], {"h1": "/repo"}, None, None)
        assert cmd[cmd.index("--collect") + 1] == str(dataset_dir)
        output = cmd[cmd.index("--output") + 1]
        assert output != str(dataset_dir)   # NOT the controller's own absolute workspace path
        assert output.startswith("~/") and cfg.stem in output

    def test_no_combine_so_step_4_stays_the_one_combine_path(self, tmp_path):
        cmd = rp.fleet_generate_command(tmp_path / "d.config.toml", tmp_path / "ds",
                                        ["h1"], {"h1": "/r"}, None, None)
        assert "--no-combine" in cmd

    def test_skip_gate_check_avoids_a_redundant_second_gate_check(self, tmp_path):
        cmd = rp.fleet_generate_command(tmp_path / "d.config.toml", tmp_path / "ds",
                                        ["h1"], {"h1": "/r"}, None, None)
        assert "--skip-gate-check" in cmd

    def test_worker_flags_built_per_host(self, tmp_path):
        cmd = rp.fleet_generate_command(tmp_path / "d.config.toml", tmp_path / "ds",
                                        ["h1", "h2"], {"h1": "/repo1", "h2": "/repo2"}, None, None)
        assert cmd.count("--worker") == 2
        assert "h1:/repo1" in cmd and "h2:/repo2" in cmd

    def test_chunks_and_chunk_size_forwarded_only_when_given(self, tmp_path):
        base = rp.fleet_generate_command(tmp_path / "d.config.toml", tmp_path / "ds",
                                         ["h1"], {"h1": "/r"}, None, None)
        assert "--chunks" not in base and "--chunk-size" not in base
        full = rp.fleet_generate_command(tmp_path / "d.config.toml", tmp_path / "ds",
                                         ["h1"], {"h1": "/r"}, 32, 1)
        assert full[full.index("--chunks") + 1] == "32"
        assert full[full.index("--chunk-size") + 1] == "1"

    def test_different_configs_get_different_remote_scratch_dirs(self, tmp_path):
        cmd_a = rp.fleet_generate_command(tmp_path / "amp_a.config.toml", tmp_path / "ds",
                                          ["h1"], {"h1": "/r"}, None, None)
        cmd_b = rp.fleet_generate_command(tmp_path / "amp_b.config.toml", tmp_path / "ds",
                                          ["h1"], {"h1": "/r"}, None, None)
        assert cmd_a[cmd_a.index("--output") + 1] != cmd_b[cmd_b.index("--output") + 1]


class TestGateCheckOutcome:
    """gate_check_outcome: the WARN-vs-ABORT decision for a gate_config.py --verify result,
    isolated from the verify_gate() call itself (see test_gate_config.py) and from main()."""

    def test_ok_never_aborts(self):
        line, abort = rp.gate_check_outcome("dev.toml", True, "gate passed and still matches", False)
        assert abort is False and "OK" in line and "gate passed" in line

    def test_ok_never_aborts_even_with_require_gate(self):
        assert rp.gate_check_outcome("dev.toml", True, "matches", True)[1] is False

    def test_failure_without_require_gate_warns_and_does_not_abort(self):
        line, abort = rp.gate_check_outcome("dev.toml", False, "no gate sidecar", False)
        assert abort is False
        assert line.startswith("WARNING:") and "no gate sidecar" in line
        assert "--require-gate" in line and "--skip-gate-check" in line

    def test_failure_with_require_gate_aborts(self):
        line, abort = rp.gate_check_outcome("dev.toml", False, "gate is STALE", True)
        assert abort is True
        assert line.startswith("ERROR:") and "gate is STALE" in line

    def test_config_path_is_in_the_message_for_both_outcomes(self):
        _, a1 = rp.gate_check_outcome("amps/dev.config.toml", False, "no gate sidecar", False)
        warn_line, _ = rp.gate_check_outcome("amps/dev.config.toml", False, "no gate sidecar", False)
        abort_line, _ = rp.gate_check_outcome("amps/dev.config.toml", False, "no gate sidecar", True)
        assert "amps/dev.config.toml" in warn_line and "amps/dev.config.toml" in abort_line


# --------------------------------------------------------------------------- trainer default

def _run_pipeline(*argv):
    import subprocess, sys
    return subprocess.run([sys.executable, str(rp.HERE / "run_pipeline.py"), *argv],
                          capture_output=True, text=True, timeout=120)


def test_trainer_default_is_cpu_in_the_help_text():
    out = _run_pipeline("--help").stdout
    assert "cpu (default)" in out


def test_cpu_refuses_a_gpu_run_and_names_the_way_out(tmp_path):
    # strict: no automatic fallback to torch, and the message says how to ask for it
    # no skip flags: the refusal runs before any dataset work, and --skip-train would bypass it
    r = _run_pipeline("--workspace", str(tmp_path / "ws"), "--device", "cuda")
    assert r.returncode == 2
    assert "cannot do this run" in r.stderr
    assert "--device cuda" in r.stderr
    assert "no automatic fallback" in r.stderr and "--trainer torch" in r.stderr


def test_explicit_torch_is_not_refused_by_the_cpu_check(tmp_path):
    r = _run_pipeline("--workspace", str(tmp_path / "ws"), "--trainer", "torch", "--device", "cuda",
                      "--stages", "release")
    assert "cannot do this run" not in r.stderr
    assert r.returncode == 0


def test_the_recipes_optimizer_is_dropped_for_a_pnam_train_without_it(monkeypatch):
    args = _base_args(trainer="cpu", pnam_train_bin="/x/pnam-train", optimizer="adam", weight_decay=1e-5)
    monkeypatch.setattr(rp.cpu_trainer, "supports_option", lambda binary, flag: False)
    cmd = [str(x) for x in rp.build_train_cmd(args, Path("/tmp/ds"), epochs=10, steps_per_epoch_arg=27)]
    assert "--optimizer" not in cmd and "--weight-decay" not in cmd
    monkeypatch.setattr(rp.cpu_trainer, "supports_option", lambda binary, flag: True)
    cmd = [str(x) for x in rp.build_train_cmd(args, Path("/tmp/ds"), epochs=10, steps_per_epoch_arg=27)]
    assert cmd[cmd.index("--optimizer") + 1] == "adam"


# ---- phase 1: the cpu trainer has one schedule, exponential decay (no restart cycles) ----

def test_cpu_train_cmd_uses_lr_gamma_and_no_restart_flags():
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(trainer="cpu", pnam_train_bin="/x/pnam-train", epochs=350), Path("/tmp/ds"), epochs=350, steps_per_epoch_arg=361)]
    assert cmd[cmd.index("--lr-gamma") + 1] == "0.993"
    for flag in ("--restart-period", "--restart-mult", "--restart-decay"):
        assert flag not in cmd, flag


def test_an_unset_lr_gamma_reaches_one_hundredth_of_lr_at_the_last_epoch():
    for epochs in (200, 800, 3000):
        cmd = [str(x) for x in rp.build_train_cmd(
            _base_args(trainer="cpu", pnam_train_bin="/x/pnam-train", lr_gamma=None, recipe="2026-12"),
            Path("/tmp/ds"), epochs=epochs, steps_per_epoch_arg=361)]
        assert float(cmd[cmd.index("--lr-gamma") + 1]) ** epochs == pytest.approx(0.01, rel=0.01)
    assert rp.cpu_lr_gamma(_base_args(lr_gamma=None, recipe="legacy"), 3000) == 0.993
    assert rp.cpu_lr_gamma(_base_args(lr_gamma=0.999, recipe="2026-12"), 3000) == 0.999


def test_torch_train_cmd_keeps_its_restart_flags():
    cmd = [str(x) for x in rp.build_train_cmd(
        _base_args(trainer="torch"), Path("/tmp/ds"), epochs=350, steps_per_epoch_arg=361)]
    assert "--restart-period" in cmd and "--lr-gamma" not in cmd


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", *argv])
    with pytest.raises(SystemExit) as e:
        rp.main()
    return e.value.code


def test_cpu_refuses_open_ended_epochs(monkeypatch):
    assert _run_main(monkeypatch, ["--trainer", "cpu", "--epochs", "0"]) == 2


def test_cpu_refuses_restart_flag_on_the_command_line(monkeypatch):
    assert _run_main(monkeypatch, ["--trainer", "cpu", "--restart-period", "350"]) == 2


def test_cpu_refuses_restart_keys_in_a_config(monkeypatch, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('schx = "x.schx"\ninput = "x.wav"\nrestart-period = 350\n', encoding="utf-8")
    assert _run_main(monkeypatch, ["--trainer", "cpu", "--config", str(cfg)]) == 2


# --------------------------------------------------------------------------- per-tier clipping default

@pytest.mark.parametrize("explicit,widths,expected", [
    (None, "4,8", True),      # multi-tier: on by default
    (None, "3,5,8", True),
    (None, None, False),      # one tier (the trainer's default width): joint and per-tier are the same
    (None, "8", False),
    (False, "4,8", False),    # explicit opt-out wins
    (True, "8", True),        # explicit opt-in wins
])
def test_per_tier_clip_defaults_on_for_multi_tier(explicit, widths, expected):
    args = _base_args(per_tier_clip=explicit, widths=widths)
    assert rp.per_tier_clip_on(args) is expected
    cmd = rp.build_train_cmd(args, Path("/tmp/ds"), epochs=100, steps_per_epoch_arg=1)
    assert ("--per-tier-clip" in cmd) is expected


def test_per_tier_clip_parser_has_an_explicit_off():
    ap = rp.build_parser()
    assert ap.parse_args([]).per_tier_clip is None
    assert ap.parse_args(["--per-tier-clip"]).per_tier_clip is True
    assert ap.parse_args(["--no-per-tier-clip"]).per_tier_clip is False


def test_build_train_cmd_cpu_guard_extras_forwarded_only_when_set():
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    for flag in ("--stress-val-windows", "--step-skip-factor", "--rollback-spike-steps", "--snapshot-calm-epochs",
                 "--snapshot-keep", "--learn-failures", "--learn-fraction", "--trace-weights"):
        assert flag not in cmd
    cmd = rp.build_train_cmd(_base_args(stress_val_windows=8, stress_val_combos=32, stress_factor=5.0, step_skip_factor=20.0,
                                         rollback_spike_steps=3, snapshot_calm_epochs=2, snapshot_keep=3,
                                         learn_failures=32, learn_fraction=0.1, trace_weights=True),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--stress-val-windows") + 1] == "8"
    assert cmd[cmd.index("--stress-val-combos") + 1] == "32"
    assert cmd[cmd.index("--step-skip-factor") + 1] == "20.0"
    assert cmd[cmd.index("--rollback-spike-steps") + 1] == "3"
    assert cmd[cmd.index("--snapshot-keep") + 1] == "3"
    assert cmd[cmd.index("--learn-failures") + 1] == "32"
    assert "--trace-weights" in cmd


def test_build_train_cmd_forwards_budget_reset_and_export_gate():
    cmd = rp.build_train_cmd(_base_args(), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    for flag in ("--rollback-reset-epochs", "--export-gate-factor", "--export-gate-keep"):
        assert flag not in cmd
    cmd = rp.build_train_cmd(_base_args(rollback_reset_epochs=10, export_gate_factor=20.0, export_gate_keep=8),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--rollback-reset-epochs") + 1] == "10"
    assert cmd[cmd.index("--export-gate-factor") + 1] == "20.0"
    assert cmd[cmd.index("--export-gate-keep") + 1] == "8"
    cmd = rp.build_train_cmd(_base_args(export_gate_keep=8), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert "--export-gate-keep" not in cmd   # the keep count means nothing without the gate


def test_build_train_cmd_forwards_best_gate():
    cmd = rp.build_train_cmd(_base_args(best_gate_scan_every=25, watch_combos="0,1"), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    for flag in ("--best-gate-factor", "--best-gate-scan-every", "--watch-combos"):
        assert flag not in cmd   # the companions mean nothing without the factor
    cmd = rp.build_train_cmd(_base_args(best_gate_factor=20.0, best_gate_scan_every=25, best_gate_max_watch=64, watch_combos="0,1"),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--best-gate-factor") + 1] == "20.0"
    assert cmd[cmd.index("--best-gate-scan-every") + 1] == "25"
    assert cmd[cmd.index("--watch-combos") + 1] == "0,1"
    cmd = rp.build_train_cmd(_base_args(best_gate_factor=20.0, best_gate_warmup=100, best_gate_give_up=50, best_gate_lr_relax=4.0),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--best-gate-warmup") + 1] == "100"
    assert cmd[cmd.index("--best-gate-give-up") + 1] == "50"
    assert cmd[cmd.index("--best-gate-lr-relax") + 1] == "4.0"
    cmd = rp.build_train_cmd(_base_args(gate_energy_floor=0.01), Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    assert cmd[cmd.index("--gate-energy-floor") + 1] == "0.01"


def test_build_train_cmd_companion_values_need_their_option():
    cmd = rp.build_train_cmd(_base_args(stress_val_combos=32, stress_factor=5.0, learn_fraction=0.1),
                             Path("/tmp/ds"), epochs=1, steps_per_epoch_arg=1)
    for flag in ("--stress-val-combos", "--stress-factor", "--learn-fraction"):
        assert flag not in cmd


def test_a_hold_training_report_blocks_the_release_folder_unless_asked():
    # source-level pin: a failed export gate exports the model anyway, so HOLD must stop build_release (--release-on-hold overrides)
    text = open(rp.__file__).read() if "rp" in globals() else open("run_pipeline.py").read()
    assert '"--release-on-hold"' in text
    assert '_run_state.get("hold") and not args.release_on_hold' in text
    assert 'expect_gate=args.trainer != "torch"' in text


def test_stale_dataset_reasons_names_a_changed_excitation_and_a_changed_range(tmp_path):
    import hashlib, json
    import numpy as np
    import soundfile as sf
    from run_pipeline import stale_dataset_reasons
    x = (0.1 * np.sin(np.arange(4800) / 7.0)).astype(np.float32)
    wav = tmp_path / "exc.wav"
    sf.write(wav, x, 48000, subtype="FLOAT")
    ds = tmp_path / "ds"; ds.mkdir()
    rec = {"input": {"audio_sha1": hashlib.sha1(x.tobytes()).hexdigest()}, "bounds": {"Master": [0.2, 1.0]}}
    (ds / "config.json").write_text(json.dumps(rec))
    assert stale_dataset_reasons(ds, wav, ["Master=0.2,0.6,1.0"]) == []
    sf.write(wav, x * 2, 48000, subtype="FLOAT")                                       # the excitation changed
    r = stale_dataset_reasons(ds, wav, ["Master=0.2,0.6,1.0"])
    assert len(r) == 1 and "excitation" in r[0]
    r = stale_dataset_reasons(ds, tmp_path / "missing.wav", ["Master=0.1,0.6,1.0"])   # a range was widened; no wav to compare
    assert len(r) == 1 and "Master" in r[0]
    assert stale_dataset_reasons(tmp_path / "none", wav, []) == []                      # a dataset that records nothing is not accused
