"""A single-sample spike is rejected unless the acm reference render shows it too."""
import numpy as np
import pytest
import soundfile as sf

gen = pytest.importorskip("gen_dataset_from_schx")
SR = 48000


def _write(path, spike=None):
    x = 10.0 * np.sin(2 * np.pi * 220 * np.arange(3 * SR) / SR).astype(np.float32)
    if spike:
        x[spike] = 90.0
    sf.write(str(path), x, SR, subtype="FLOAT")
    return x


def _finalize(tmp_path, confirm):
    wav = tmp_path / "out.wav"
    _write(wav, spike=2 * SR)
    return gen._finalize_wav(0, tmp_path / "c.npy", wav, 3 * SR, 50.0, confirm_spikes=confirm)


def test_spike_without_a_confirmer_is_rejected(tmp_path):
    assert "solver spike" in _finalize(tmp_path, None).error


def test_unconfirmed_spike_is_rejected(tmp_path):
    assert "solver spike" in _finalize(tmp_path, lambda sig, i: (False, "not in reference")).error


def test_confirmed_spike_is_kept_and_noted(tmp_path):
    seen = []
    r = _finalize(tmp_path, lambda sig, i: (seen.extend(i), (True, "reproduced"))[1])
    assert r.ok and "spikes-confirmed:reproduced" in r.error   # a passing Result keeps its notes in error
    assert seen == [2 * SR]      # position in the whole file, warm-up included


@pytest.mark.parametrize("ref_value, kept", [(90.0, True), (80.0, True), (20.0, False), (-90.0, False)])
def test_confirmation_compares_the_reference_sample(tmp_path, monkeypatch, ref_value, kept):
    wav_in = tmp_path / "in.wav"
    _write(wav_in)
    sig = np.zeros(3 * SR, dtype=np.float32)
    sig[int(2.5 * SR)] = 90.0

    def fake_run(cmd, **kw):
        assert "--reference" in cmd and "--os" not in cmd and "--iterations" not in cmd
        assert cmd[cmd.index("--knob") + 1] == "volume=0.5"
        n = sf.info(cmd[2]).frames
        y = np.zeros(n, dtype=np.float32)
        y[int(gen.SPIKE_CONFIRM_PREROLL_S * SR)] = ref_value
        sf.write(cmd[3], y, SR, subtype="FLOAT")
        return type("R", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(gen.subprocess, "run", fake_run)
    args = ["acm_run", "c.acmod", "full_in.wav", "full_out.wav", "--os", "4", "--iterations", "256", "--progress",
            "--knob", "volume=0.5"]
    ok, note = gen._acm_confirm_spikes(args, wav_in, sig, [int(2.5 * SR)])
    assert ok is kept, note
