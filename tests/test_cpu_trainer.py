"""run_pipeline.py --trainer cpu, with a stand-in pnam-train (a shell script): no real trainer, circuit or PyTorch."""
import importlib.util
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import cpu_trainer
import run_pipeline as rp
from test_run_pipeline import _base_args as base_args

# Writes what a training run leaves behind, and records its arguments.
FAKE = r"""#!/bin/sh
[ "$1" = "--help" ] && exit 0
printf '%s\n' "$@" > "$(dirname "$0")/argv.txt"
while [ $# -gt 0 ]; do
  case "$1" in --output) out="$2";; --checkpoint-dir) ck="$2";; esac
  shift
done
mkdir -p "$ck"
printf 'epoch,train_loss,val_loss,val_esr_w4,val_esr_w8,lr\n1,1,1,0.5,0.25,1e-3\n2,1,1,0.4,0.3,1e-4\n' > "$ck/metrics.csv"
base="${out%.param.nam}"
for f in "$out" "$base.best_full.param.nam" "$base.best_lite.param.nam" "$base.optimal.param.nam"; do echo '{}' > "$f"; done
"""


def fake_binary(directory, body=FAKE):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pnam-train"
    path.write_text(body)
    path.chmod(0o755)
    return path


def train_args(**kw):
    d = dict(knob_boost=None, per_tier_clip=False, spectral_norm=False, lora_rank=0, cond_hidden=0, init_from=None,
             param_sensitivity=False, no_miopen=False, amp="off", device="auto", widths=None, crop_len=44100,
             target_steps=0, steps_per_epoch=50, resume=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_supported_run_has_no_complaints():
    assert cpu_trainer.unsupported_options(train_args()) == []
    assert cpu_trainer.unsupported_options(train_args(widths="8, 4", device="cpu", resume="ck/latest.ckpt")) == []
    assert cpu_trainer.unsupported_options(train_args(device="vulkan")) == []
    # options pnam-train implements; --param-sensitivity is its default behaviour
    assert cpu_trainer.unsupported_options(train_args(
        knob_boost="Drive=2", per_tier_clip=True, spectral_norm=True, cond_hidden=16, init_from="ck/best.ckpt",
        param_sensitivity=True, widths="3,5,8")) == []


@pytest.mark.parametrize("kw, flag", [
    (dict(lora_rank=4), "--lora-rank"), (dict(init_from="best.pt"), "--init-from"), (dict(no_miopen=True), "--no-miopen"),
    (dict(amp="bf16"), "--amp"), (dict(device="mps"), "--device"), (dict(widths="3,40"), "--widths"),
    (dict(widths="0,8"), "--widths"), (dict(crop_len=1024), "--crop-len"), (dict(steps_per_epoch=0), "--steps-per-epoch"),
    (dict(resume="ck/latest.pt"), "--resume")])
def test_each_missing_feature_is_named(kw, flag):
    out = cpu_trainer.unsupported_options(train_args(**kw))
    assert len(out) == 1 and flag in out[0]


def test_find_binary_order_and_errors(tmp_path, monkeypatch):
    explicit, env, on_path = (fake_binary(tmp_path / n) for n in ("a", "b", "c"))
    monkeypatch.setenv("PATH", f"{on_path.parent}:/bin:/usr/bin")
    monkeypatch.delenv("PNAM_TRAIN", raising=False)
    assert cpu_trainer.find_binary() == str(on_path.resolve())
    monkeypatch.setenv("PNAM_TRAIN", str(env))
    assert cpu_trainer.find_binary() == str(env.resolve())
    assert cpu_trainer.find_binary(explicit) == str(explicit.resolve())
    # a given path that does not work never falls back to another binary
    with pytest.raises(ValueError, match="--pnam-train"):
        cpu_trainer.find_binary(tmp_path / "nope")
    monkeypatch.setenv("PNAM_TRAIN", str(tmp_path / "nope"))
    with pytest.raises(ValueError, match="PNAM_TRAIN"):
        cpu_trainer.find_binary()
    monkeypatch.delenv("PNAM_TRAIN")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ValueError, match="needs pnam-train"):
        cpu_trainer.find_binary()
    with pytest.raises(ValueError, match="exited with code 3"):
        cpu_trainer.find_binary(fake_binary(tmp_path / "broken", "#!/bin/sh\nexit 3\n"))


def repro_args(**kw):
    d = dict(dataset_dir="/tmp/ds", nam_output="/tmp/m.param.nam", checkpoint_dir="/tmp/ck", backend="livespice",
             schx=None, circuit=None, knobs="Gain", oversample="2", trunc_target=None, random=None, no_anchors=False,
             max_crest=50.0, values=None, ranges=[], bounds=[], gang=[], steps=[], fixed_params=None, speaker=None,
             input=None, widths=None, mmap=True, repeats=1, epochs=10, restart_period=50, restart_mult=2,
             crop_len=48000, batch_size=64, lr=3e-4, target_steps=0, trainer="cpu", pnam_train=Path("/opt/my tools/pnam-train"))
    d.update(kw)
    return types.SimpleNamespace(**d)


def tokens(cmd):
    return shlex.split(cmd.replace("\\\n", " "))


def test_reproduce_command_names_the_trainer():
    t = tokens(rp.reproduce_command(repro_args()))
    assert t[t.index("--trainer") + 1] == "cpu"
    assert t[t.index("--pnam-train") + 1] == "/opt/my tools/pnam-train"
    t = tokens(rp.reproduce_command(repro_args(), have_config=True))
    assert t[t.index("--trainer") + 1] == "cpu" and "--pnam-train" not in t
    assert t[t.index("--checkpoint-dir") + 1] == "/tmp/ck"


def test_reproduce_command_always_names_the_trainer():
    # the default is cpu, so a reproduce script must say which trainer it means, whatever the default
    for have_config in (False, True):
        t = tokens(rp.reproduce_command(repro_args(trainer="torch"), have_config=have_config))
        assert t[t.index("--trainer") + 1] == "torch"
        assert "--pnam-train" not in t


@pytest.mark.parametrize("trainer", ["cpu", "torch"])
def test_param_sensitivity_flag_is_never_forwarded(trainer):
    # neither trainer accepts it: both run the check unless told to skip it
    args = types.SimpleNamespace(**vars(base_args(param_sensitivity=True, trainer=trainer,
                                                  pnam_train_bin="/x/pnam-train")))
    assert "--param-sensitivity" not in [str(c) for c in rp.build_train_cmd(args, "ds", 2, 50)]


def test_the_cpu_path_does_not_import_torch_before_training():
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, *a):\n"
            "        if name == 'torch': raise AssertionError('torch was imported')\n"
            "sys.meta_path.insert(0, Block())\n"
            "import run_pipeline, cpu_trainer, gen_dataset_from_schx, gate_config, check_transient_coverage\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def pipeline(tmp_path, *extra):
    ws = tmp_path / "ws"
    return ws, [str(HERE / "run_pipeline.py"), "--workspace", str(ws), "--stages", "train,release",
                "--no-inhibit", "--release-on-hold", "--epochs", "2", *extra]   # the fake trainer logs no export gate, which is a HOLD


@pytest.mark.parametrize("extra, message", [
    (["--no-miopen"], "--no-miopen is not implemented"),
    (["--pnam-train", "/nonexistent/pnam-train"], "no executable")])
def test_refusal_happens_before_anything_is_written(tmp_path, extra, message):
    ws, cmd = pipeline(tmp_path, "--trainer", "cpu", *extra)
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    assert r.returncode == 2 and message in r.stderr
    assert not ws.exists()


def test_bad_trainer_value_from_a_config_is_refused(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('trainer = "gpu"\n')
    ws, cmd = pipeline(tmp_path, "--config", str(cfg))
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    assert r.returncode == 2 and "torch or cpu" in r.stderr


def test_whole_cpu_run_from_a_config(tmp_path, monkeypatch, capsys):
    binary = fake_binary(tmp_path / "bin")
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'trainer = "cpu"\npnam_train = "{binary}"\nbatch_size = 8\n')
    ws, cmd = pipeline(tmp_path, "--config", str(cfg), "--skip-gate-check",
                      "--widths", "4,8", "--no-checks")  # the fake trainer writes w4/w8 columns, and no real model
    monkeypatch.setattr(sys, "argv", cmd)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "torch" else real(n, *a))
    rp.main()
    out = capsys.readouterr().out
    assert "SKIPPED (not produced): export_checkpoint.py" in out
    assert "post-training FiLM-runaway scan" not in out   # removed from the pipeline (2026-12-25)

    argv = (binary.parent / "argv.txt").read_text().splitlines()
    assert argv[argv.index("--batch-size") + 1] == "8" and argv[argv.index("--amp") + 1] == "off"
    assert not any(a.endswith("param_train.py") for a in argv)

    release = ws / "ws_release" if not (ws / "release").exists() else ws / "release"
    names = {p.name for p in release.iterdir()}
    assert {"ws.param.nam", "ws.best_full.param.nam", "ws.best_lite.param.nam", "ws.optimal.param.nam", "metrics.csv",
            "MANIFEST.md", "reproduce.sh", "config.toml"} <= names
    manifest = (release / "MANIFEST.md").read_text()
    assert "PyTorch not used for training" in manifest and "## Not produced by the CPU trainer path" in manifest
    assert "widths [4,8]" in manifest and "0.2500" in manifest
    assert "--trainer        cpu" in (release / "reproduce.sh").read_text()
    assert subprocess.run(["bash", "-n", str(release / "reproduce.sh")]).returncode == 0


def test_resumed_run_records_both_segments_in_manifest(tmp_path, monkeypatch, capsys):
    """Two pipeline passes on one workspace (a stop, then a resume) give two ledger segments and a
    manifest total that covers both."""
    import json
    binary = fake_binary(tmp_path / "bin")
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'trainer = "cpu"\npnam_train = "{binary}"\nbatch_size = 8\n')
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "torch" else real(n, *a))

    ws, cmd = pipeline(tmp_path, "--config", str(cfg), "--skip-gate-check",
                       "--widths", "4,8", "--no-checks")
    monkeypatch.setattr(sys, "argv", cmd)
    rp.main()
    # second pass on the same workspace, resuming from a checkpoint
    ckpt = ws / "ckpt" / "latest.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text("x")
    ws2, cmd2 = pipeline(tmp_path, "--config", str(cfg), "--skip-gate-check",
                         "--widths", "4,8", "--resume", str(ckpt), "--force-workspace", "--no-checks")
    monkeypatch.setattr(sys, "argv", cmd2)
    rp.main()

    segs = json.loads((ws / "train_segments.json").read_text())["segments"]
    assert len(segs) == 2
    assert segs[0]["resume_from"] is None and segs[1]["resume_from"] == str(ckpt)
    assert all(s["exit"] == 0 and s["seconds"] is not None for s in segs)
    release = ws / "ws_release" if not (ws / "release").exists() else ws / "release"
    manifest = (release / "MANIFEST.md").read_text()
    assert "**Total training time**: " in manifest and "(2 segments)" in manifest
    assert "resumed from" in manifest and "Accelerator: none (CPU trainer)" in manifest


def test_pnam_accelerator_names_the_gpu_only_for_vulkan(monkeypatch):
    """The trainer is called cpu, but --device vulkan trains on the GPU: the record must say so."""
    for torch_name, want in (("AMD Radeon RX 9070 XT", "AMD Radeon RX 9070 XT (Vulkan, pnam-train)"),
                             ("Apple GPU (MPS/Metal)", "Apple GPU (Vulkan, pnam-train)"),
                             ("CPU only (no GPU)", "GPU (Vulkan, pnam-train)"),
                             ("unknown", "GPU (Vulkan, pnam-train)")):
        monkeypatch.setattr(rp, "_torch_probe", lambda n=torch_name: ("?", "?", "?", n))
        assert rp.pnam_accelerator("vulkan") == want
        assert rp.pnam_accelerator("cpu") == rp.pnam_accelerator("auto") == "none (CPU trainer)"
