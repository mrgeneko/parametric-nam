"""run_pipeline.RECIPES: the named training defaults (docs/runaway-failures-2026-12.md).

"2026-12" is the default for every run; a config value and then a flag override it; "legacy" restores the old
defaults; a --trainer torch run drops the cpu-only values that came from the recipe."""
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import cpu_trainer  # noqa: E402
import pipeline_config as pc  # noqa: E402
import run_pipeline as rp  # noqa: E402
from test_run_pipeline import _base_args  # noqa: E402


def _parse(monkeypatch, cfg_text=None, tmp_path=None, argv=()):
    full = ["run_pipeline.py"]
    if cfg_text is not None:
        cfg = tmp_path / "c.toml"
        cfg.write_text(cfg_text)
        full += ["--config", str(cfg)]
    full += list(argv)
    monkeypatch.setattr(sys, "argv", full)
    ap = rp.build_parser()
    return ap, ap.parse_args(full[1:])


def test_no_config_gets_the_2027_03_recipe(monkeypatch):
    _, a = _parse(monkeypatch)
    assert a.recipe == "2027-03"
    assert (a.epochs, a.lr, a.lr_gamma, a.batch_size, a.crop_len, a.steps_per_epoch) == (18000, 3e-4, 0.0, 32, 24000, 27)
    assert rp.cpu_lr_gamma(a, a.epochs) == 0.0          # 0 = pnam-train's cosine
    assert (a.optimizer, a.weight_decay, a.plateau_gain) == ("adam", 1e-5, 0)
    assert a.export_gate_factor == 20 and a.best_gate_factor == 20 and a.rollback_factor == 5.0


def test_the_2027_02_recipe_is_still_selectable(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, 'recipe = "2027-02"\n', tmp_path)
    assert (a.recipe, a.epochs, a.steps_per_epoch) == ("2027-02", 9000, 27)


def test_the_2027_01_recipe_is_still_selectable(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, 'recipe = "2027-01"\n', tmp_path)
    assert (a.recipe, a.epochs, a.steps_per_epoch) == ("2027-01", 3000, 27)


def test_the_2026_12_recipe_is_still_selectable(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, 'recipe = "2026-12"\n', tmp_path)
    assert (a.epochs, a.lr, a.lr_gamma, a.batch_size, a.crop_len) == (800, 1e-3, None, 64, 48000)
    assert rp.cpu_lr_gamma(a, a.epochs) == 0.99426
    assert a.edge_fraction == 0.2 and a.oversample == "auto" and a.plateau_gain == 0.025
    assert a.export_gate_factor == 20 and a.best_gate_factor == 20 and a.rollback_factor == 5.0
    assert a.step_skip_factor == 20 and a.stress_val_windows == 8 and a.learn_failures == 32


def test_a_config_without_a_recipe_key_also_gets_it(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, 'schx = "x.schx"\n', tmp_path)
    assert a.recipe == "2027-03" and a.export_gate_factor == 20


def test_a_config_value_overrides_the_recipe_and_a_flag_overrides_both(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, "lr = 5e-4\nedge-fraction = 0.1\nexport-gate-factor = 10\n", tmp_path)
    assert (a.lr, a.edge_fraction, a.export_gate_factor) == (5e-4, 0.1, 10)
    _, b = _parse(monkeypatch, "lr = 5e-4\n", tmp_path, argv=["--lr", "2e-4"])
    assert b.lr == 2e-4


def test_legacy_restores_the_old_defaults(monkeypatch, tmp_path):
    _, a = _parse(monkeypatch, 'recipe = "legacy"\n', tmp_path)
    assert (a.epochs, a.lr, a.batch_size, a.crop_len) == (100, 3e-4, 16, 44100)
    assert a.edge_fraction == 0.0 and a.oversample == "2" and a.plateau_gain == 0
    assert a.export_gate_factor == 0 and a.rollback_factor == 0.0


def test_an_unknown_recipe_is_an_error(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, 'recipe = "2025"\n', tmp_path)


def test_only_the_2027_recipes_set_steps_per_epoch():
    # elsewhere it is the pipeline's default of 50; the 2027 recipes use the 27 its epochs were measured with
    assert [n for n, r in rp.RECIPES.items() if "steps_per_epoch" in r] == ["2027-01", "2027-02", "2027-03"]


def test_a_large_grid_keeps_2027_01s_total_steps():
    assert rp.recipe_epochs("2027-01", 3000, 27, False) == 3000
    assert rp.recipe_epochs("2027-01", 3000, 204, False) == 398        # 398 x 204 = 3000 x 27, to within one epoch
    assert rp.recipe_epochs("2027-01", 3000, 204, True) == 3000        # --epochs wins
    assert rp.recipe_epochs("2027-02", 9000, 204, False) == 1192       # three times the steps of 2027-01
    assert rp.recipe_epochs("2027-03", 18000, 204, False) == 2383      # six times
    assert rp.recipe_epochs("2026-12", 800, 204, False) == 800


def test_every_recipe_key_is_a_valid_config_key():
    for r in rp.RECIPES.values():
        assert not (set(r) - pc.valid_keys()), set(r) - pc.valid_keys()


def _cmd(monkeypatch, supported, **over):
    monkeypatch.setattr(cpu_trainer, "supports_option", lambda b, f: f in supported)
    args = _base_args(trainer="cpu", pnam_train_bin="/x/pnam-train", plateau_gain=0.025, **over)
    return [str(c) for c in rp.build_train_cmd(args, "ds", 800, 50)]


def test_plateau_gain_is_forwarded_to_a_build_that_has_it(monkeypatch):
    cmd = _cmd(monkeypatch, {"--plateau-gain"})
    assert cmd[cmd.index("--plateau-gain") + 1] == "0.025"


def test_plateau_arm_epoch_is_the_minimum_epoch_floor_and_needs_plateau_gain(monkeypatch):
    cmd = _cmd(monkeypatch, {"--plateau-gain"}, plateau_arm_epoch=600)
    assert cmd[cmd.index("--plateau-arm-epoch") + 1] == "600"
    assert "--plateau-arm-epoch" not in _cmd(monkeypatch, {"--plateau-gain"})  # unset: the trainer's own half-way default
    monkeypatch.setattr(cpu_trainer, "supports_option", lambda b, f: True)
    off = _base_args(trainer="cpu", pnam_train_bin="/x/pnam-train", plateau_gain=0, plateau_arm_epoch=600)
    assert "--plateau-arm-epoch" not in [str(c) for c in rp.build_train_cmd(off, "ds", 800, 50)]


def test_plateau_gain_is_not_forwarded_to_an_older_build(monkeypatch):
    assert "--plateau-gain" not in _cmd(monkeypatch, set())


def test_the_recipe_guards_reach_the_trainer(monkeypatch):
    over = {k: v for k, v in rp.RECIPES["2026-12"].items()
            if k not in ("epochs", "lr", "lr_gamma", "batch_size", "crop_len", "plateau_gain", "edge_fraction", "oversample")}
    cmd = _cmd(monkeypatch, set(), rollback_lr_scale=0.5, **over)
    for flag, val in (("--export-gate-factor", "20"), ("--best-gate-factor", "20"), ("--rollback-factor", "5.0"),
                      ("--rollback-patience", "3"), ("--rollback-lr-recover", "10"),
                      ("--step-skip-factor", "20"), ("--learn-failures", "32"), ("--gate-energy-floor", "0.01")):
        assert cmd[cmd.index(flag) + 1] == val, flag


def test_torch_drops_recipe_cpu_only_values_but_refuses_explicit_ones(monkeypatch, tmp_path):
    # main() would refuse a cpu-only key for --trainer torch; from the recipe it is dropped instead
    ap, a = _parse(monkeypatch, None, tmp_path, argv=["--trainer", "torch"])
    for k in ({k for k, _f in rp.CPU_GUARD_EXTRAS} | {"plateau_gain"}) & ap._recipe_keys:
        if k not in ap._config_keys:
            setattr(a, k, rp.CONFIG_ONLY_DEFAULTS.get(k, 0))
    assert not [k for k, _f in rp.CPU_GUARD_EXTRAS if getattr(a, k, None)] and not a.plateau_gain
    ap2, _ = _parse(monkeypatch, "export-gate-factor = 20\n", tmp_path, argv=["--trainer", "torch"])
    assert "export_gate_factor" in ap2._config_keys   # explicit: main() still refuses it


# ---------------------------------------------------------------- raw input refusal

def test_a_raw_input_is_refused(tmp_path):
    raw = tmp_path / "sweep.wav"; raw.write_bytes(b"")
    msg = rp.raw_input_problem(types.SimpleNamespace(input=str(raw), allow_raw_input=False))
    assert msg and "prepare_excitation.py" in msg and "allow_raw_input" in msg


def test_an_excitation_with_its_recipe_sidecar_is_accepted(tmp_path):
    exc = tmp_path / "dev_excitation.wav"; exc.write_bytes(b"")
    (tmp_path / "dev_excitation.recipe.json").write_text("{}")
    assert rp.raw_input_problem(types.SimpleNamespace(input=str(exc), allow_raw_input=False)) is None


def test_allow_raw_input_overrides_the_refusal(tmp_path):
    raw = tmp_path / "sweep.wav"; raw.write_bytes(b"")
    assert rp.raw_input_problem(types.SimpleNamespace(input=str(raw), allow_raw_input=True)) is None
