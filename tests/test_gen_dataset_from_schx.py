"""Tests for gen_dataset_from_schx.py's pure decision logic: the convergence-failure
classifier, the per-backend retry-escalation ladder, the backend-validity gate against an
external devices.toml, and process_one()'s escalate-on-failure orchestration.

None of these invoke a real livespice_cli/ngspice/LTspice binary -- process_one()'s tests
monkeypatch _render_once (the actual subprocess boundary) so the escalation LOGIC is tested
independently of any oracle being installed.

See gen_dataset_from_schx.py.
"""
from types import SimpleNamespace

import pytest

import gen_dataset_from_schx as g


# --------------------------------------------------------------------------- _is_convergence_failure

@pytest.mark.parametrize("err", [
    "Circuit.SimulationDiverged near t=2.65s",
    "output contains NaN",
    "value is Inf",
    "timestep too small",
    "matrix is singular",
    "no convergence after 50 iterations",
    "solver unstable at high gain",
    "crest factor exceeds max",
    "input truncated unexpectedly",
    "timeout after 1200s",
    "too many iterations",
    "single-sample spike detected",
    "Newton overshoot at t=0.4s",
])
def test_convergence_keywords_are_recognized_case_insensitively(err):
    assert g._is_convergence_failure(err)
    assert g._is_convergence_failure(err.upper())


@pytest.mark.parametrize("err", [
    "",
    "unknown backend: foo",
    "--bounds knob 'gain' not in --knobs list",
    "input WAV not found: /tmp/missing.wav",
    "unknown circuit 'foo'. known: bar, baz",
    "permission denied",
])
def test_non_convergence_errors_are_not_retried(err):
    assert not g._is_convergence_failure(err)


def test_empty_or_none_error_is_not_a_convergence_failure():
    assert not g._is_convergence_failure("")
    assert not g._is_convergence_failure(None)


# --------------------------------------------------------------------------- _rung_str

def test_rung_str_skips_falsy_values_and_formats_the_rest():
    assert g._rung_str({"oversample": 8, "iterations": 256}) == "iterations=256 oversample=8"


def test_rung_str_skips_none_empty_and_zero():
    assert g._rung_str({"oversample": 0, "conv": "", "method": None, "koren": 4}) == "koren=4"


def test_rung_str_empty_dict_is_empty_string():
    assert g._rung_str({}) == ""


# --------------------------------------------------------------------------- _rungs: livespice

def test_livespice_rungs_double_oversample_up_to_128_ceiling():
    """The ceiling is 128, not 256.

    It was 256 from 2026-08-30, raised to find out whether more oversample would rescue a
    rectifier amp corner that exhausted os=8/16/32 with identical spikes. Measured on Mesa RED
    at RD Gain=0.1/Red Master=0.2 (2026-09-14), the answer is no: the same cell spikes at
    |12| on sample 890319 at oversample 8, 64 AND 128 -- same sample, same magnitude, 16x range
    of timestep. The top rung costs ~32x a normal render and cannot fix the one failure class
    that reaches it."""
    rungs = g._rungs("livespice", oversample=2, ng=None)
    oversamples = [r["oversample"] for r in rungs]
    assert oversamples == [2, 4, 8, 16, 32, 64, 128]
    assert 256 not in oversamples, "the rung that provably cannot help is back"


def test_livespice_rungs_keep_the_lower_ones_that_do_work():
    """Only the top rung was removed. The rungs below it genuinely rescue ordinary stiffness --
    the published 5-knob Orange escalated 18 of 576 combinations and every one landed by rung 2."""
    rungs = g._rungs("livespice", oversample=8, ng=None)
    assert [r["oversample"] for r in rungs] == [8, 16, 32, 64, 128]


def test_livespice_rungs_always_carry_256_iterations():
    rungs = g._rungs("livespice", oversample=8, ng=None)
    assert all(r["iterations"] == 256 for r in rungs)


def test_livespice_rungs_default_oversample_when_falsy():
    # oversample=0/None both fall back to the documented default of 2.
    assert g._rungs("livespice", oversample=0, ng=None)[0]["oversample"] == 2
    assert g._rungs("livespice", oversample=None, ng=None)[0]["oversample"] == 2


def test_livespice_rungs_starting_above_ceiling_yields_one_rung():
    rungs = g._rungs("livespice", oversample=256, ng=None)
    assert rungs == [{"oversample": 256, "iterations": 256}]


# --------------------------------------------------------------------------- _rungs: ngspice

def test_ngspice_rungs_never_repeat_a_prior_rung():
    # The exact regression the docstring describes: a caller-supplied base that already has
    # input_upsample/method/diode_cjo set used to make every rung identical, so a failing
    # combination was retried with the SAME settings every time.
    base = {"input_upsample": 4, "method": "gear", "conv": {"diode_cjo": "100p"}}
    rungs = g._rungs("ngspice", oversample=2, ng=base)
    frozen = [_freeze(r) for r in rungs]
    assert len(frozen) == len(set(frozen))


def _freeze(rung):
    """Make an ngspice rung dict (whose 'conv' value is itself a dict) hashable for a
    no-duplicates check."""
    out = dict(rung)
    if "conv" in out:
        out["conv"] = tuple(sorted(out["conv"].items()))
    return tuple(sorted(out.items()))


def test_ngspice_rungs_escalate_from_an_empty_base():
    rungs = g._rungs("ngspice", oversample=2, ng={})
    assert len(rungs) > 1, "an empty base must still escalate through tmax/upsample/method/conv"
    # first rung is the (empty) base, unmodified
    assert rungs[0] == {}
    # by the end, gear + diode_cjo have both been tried
    assert rungs[-1].get("method") == "gear"
    assert rungs[-1].get("conv", {}).get("diode_cjo") == "100p"


def test_ngspice_rungs_respects_an_already_set_conv_dict_without_dropping_keys():
    base = {"conv": {"klu": "1"}}
    rungs = g._rungs("ngspice", oversample=2, ng=base)
    # every rung's conv dict must still carry the caller's klu=1 -- escalation adds to the
    # base, it must not silently drop an unrelated setting the caller already made.
    assert all(r.get("conv", {}).get("klu") == "1" for r in rungs)


def test_ngspice_rungs_none_base_treated_as_empty():
    assert g._rungs("ngspice", oversample=2, ng=None) == g._rungs("ngspice", oversample=2, ng={})


# --------------------------------------------------------------------------- _rungs: cpp / unknown

def test_cpp_rungs_escalate_oversample_only():
    rungs = g._rungs("cpp", oversample=2, ng=None)
    assert rungs == [{"oversample": 2}, {"oversample": 4}, {"oversample": 8}]


def test_cpp_rungs_default_oversample_when_falsy():
    assert g._rungs("cpp", oversample=0, ng=None)[0]["oversample"] == 2


def test_unknown_backend_yields_a_single_empty_rung():
    assert g._rungs("nonexistent-backend", oversample=2, ng=None) == [{}]


# --------------------------------------------------------------------------- check_backend

class _FakeAp:
    def __init__(self):
        self.errors = []

    def error(self, msg):
        self.errors.append(msg)
        raise SystemExit(2)  # mirror argparse's own ArgumentParser.error() behavior


def test_check_backend_announces_when_no_sidecar_exists(tmp_path):
    # Was: "noops when registry file is absent". A gate that says nothing when it is doing
    # nothing is worse than no gate -- see the module comment in check_backend.
    schx = tmp_path / "Some Circuit.schx"
    schx.write_text("<Schematic/>")
    err = io.StringIO()
    ap = _FakeAp()
    with contextlib.redirect_stderr(err):
        g.check_backend(schx, "livespice", ap)
    assert ap.errors == []
    assert "nothing is checking" in err.getvalue().lower()




# --------------------------------------------------------------------------- process_one escalation

def _result(idx, ok=False, error=""):
    return g.Result(idx, ok=ok, error=error)


def test_process_one_returns_immediately_on_first_rung_success(tmp_path, monkeypatch):
    calls = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        calls.append(kw.get("iterations"))
        return _result(idx, ok=True)

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert r.ok
    assert r.rung == 0
    assert len(calls) == 1


def test_process_one_escalates_through_convergence_failures_and_records_winning_rung(tmp_path, monkeypatch):
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(kw.get("iterations"))
        if len(attempts) < 3:
            return _result(idx, error="Circuit.SimulationDiverged near t=1.0s")
        return _result(idx, ok=True)

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert r.ok
    assert r.rung == 2  # 0-indexed: third attempt won
    assert len(attempts) == 3


def test_process_one_does_not_retry_a_non_convergence_error(tmp_path, monkeypatch):
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(1)
        return _result(idx, error="unknown circuit 'foo'")

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert not r.ok
    assert len(attempts) == 1, "a config error must fail once, not burn the whole rung ladder"


def test_process_one_does_not_escalate_a_timeout_on_livespice(tmp_path, monkeypatch):
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(1)
        return _result(idx, error="timeout after 1200s")

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert not r.ok
    assert len(attempts) == 1, "livespice/cpp timeouts must not escalate -- higher rungs are strictly slower"
    assert "not escalating" in r.error


def test_process_one_does_not_escalate_a_timeout_on_cpp_either(tmp_path, monkeypatch):
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(1)
        return _result(idx, error="timeout after 1200s")

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "cpp")
    assert not r.ok
    assert len(attempts) == 1


def test_process_one_DOES_escalate_a_timeout_on_ngspice(tmp_path, monkeypatch):
    # ngspice is explicitly exempted from the timeout-does-not-escalate rule: its rungs change
    # method/damping at roughly equal solver cost, so a retry there can genuinely win.
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(1)
        if len(attempts) < 2:
            return _result(idx, error="timeout after 1200s")
        return _result(idx, ok=True)

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "ngspice")
    assert r.ok
    assert len(attempts) == 2


def test_process_one_exhausts_all_rungs_and_annotates_the_final_error(tmp_path, monkeypatch):
    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        return _result(idx, error="Circuit.SimulationDiverged")

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "cpp")  # cpp: 3 rungs, cheap to exhaust
    assert not r.ok
    assert "exhausted 3 convergence rungs" in r.error


def test_process_one_no_retry_flag_uses_a_single_bare_rung(tmp_path, monkeypatch):
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(kw.get("iterations"))
        return _result(idx, error="Circuit.SimulationDiverged")

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice", no_retry=True)
    assert not r.ok
    assert len(attempts) == 1
    assert attempts[0] is None  # the bare {} rung has no "iterations" key


def test_process_one_returns_ok_immediately_if_output_already_exists(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(g, "_render_once", lambda *a, **kw: calls.append(1) or _result(0))
    path = g.sig_path(tmp_path, 0)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"already rendered")
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert r.ok
    assert not calls, "an existing .npy must short-circuit before any render is attempted"


def test_process_one_start_rung_resumes_past_previously_failed_rungs(tmp_path, monkeypatch):
    # start_rung: a previous run's winning rung is recorded per-row precisely so a re-render
    # does not pay for the whole failed-rung ladder again.
    attempts = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        attempts.append(kw.get("iterations"))
        return _result(idx, ok=True)

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice", start_rung=3)
    assert r.ok
    assert r.rung == 3
    assert len(attempts) == 1  # jumped straight to rung 3, did not retry rungs 0-2


# ------------------------------------------------------- input_provenance build-recipe status
#
# The recipe sidecar rides into dataset_config.json -> the published model dir. It used to be
# embedded when present and SILENTLY omitted otherwise, which made two very different states
# indistinguishable after the fact: a legitimately raw source (no recipe should exist) versus a
# built excitation whose sidecar was left behind when the wav moved. Worse, nothing checked that
# the sidecar described THIS wav -- a stale one attached confidently wrong provenance, and
# check_transient_coverage._transient_peak_from_recipe reads that same sidecar to decide whether
# the coverage gate passes, so a stale --sweep-peak silently mis-gates the run too.

import json
import numpy as np
import soundfile as sf


def _wav(tmp_path, name="x.wav", freq=440.0, n=4800):
    p = tmp_path / name
    sf.write(str(p), (0.3 * np.sin(2 * np.pi * freq * np.arange(n) / 48000)).astype("float32"), 48000)
    return p


def test_provenance_records_absent_status_instead_of_omitting_silently(tmp_path):
    prov = g.input_provenance(_wav(tmp_path))
    assert "build_recipe" not in prov
    assert prov["build_recipe_status"].startswith("absent")
    assert "x.recipe.json" in prov["build_recipe_status"]


def test_provenance_embeds_and_marks_verified_when_sidecar_hash_matches(tmp_path):
    w = _wav(tmp_path)
    real_sha = g.input_provenance(w)["audio_sha1"]
    (tmp_path / "x.recipe.json").write_text(json.dumps(
        {"tool": "build_excitation.py", "args": {"sweep_peak": 9.9},
         "output": {"audio_sha1": real_sha}}))
    prov = g.input_provenance(w)
    assert prov["build_recipe"]["args"]["sweep_peak"] == 9.9
    assert prov["build_recipe_status"].startswith("verified")


def test_provenance_refuses_a_stale_sidecar_rather_than_attaching_wrong_provenance(tmp_path):
    w = _wav(tmp_path)
    (tmp_path / "x.recipe.json").write_text(json.dumps(
        {"tool": "build_excitation.py", "args": {"sweep_peak": 9.9},
         "output": {"audio_sha1": "deadbeef" * 5}}))
    prov = g.input_provenance(w)
    assert "build_recipe" not in prov, "a recipe for a DIFFERENT wav must not be embedded"
    assert prov["build_recipe_status"].startswith("STALE")
    assert prov["build_recipe_error"] == prov["build_recipe_status"]


def test_provenance_embeds_but_flags_a_sidecar_with_no_hash_to_verify_against(tmp_path):
    w = _wav(tmp_path)
    (tmp_path / "x.recipe.json").write_text(json.dumps(
        {"tool": "build_excitation.py", "args": {"sweep_peak": 9.9}, "output": {}}))
    prov = g.input_provenance(w)
    assert prov["build_recipe"]["args"]["sweep_peak"] == 9.9
    assert prov["build_recipe_status"].startswith("embedded")


def test_provenance_records_parse_error_status_for_a_corrupt_sidecar(tmp_path):
    w = _wav(tmp_path)
    (tmp_path / "x.recipe.json").write_text("{not valid json")
    prov = g.input_provenance(w)
    assert "build_recipe" not in prov
    assert prov["build_recipe_status"].startswith("parse_error")
    assert "build_recipe_error" in prov

# ============================================================ backend-validity gate, sidecar
#
# Verdicts live in <stem>.backends.toml beside the .schx, found by deriving the path from the
# schematic itself. The devices.toml fallback was removed 2026-09-04: it reached a verdict
# through two name indirections (slug -> registry entry -> .schx filename) that a
# bring-your-own-circuit user could never satisfy and a rename broke silently, and it needed
# PARAMETRIC_DEVICES set, which nobody would.
#
# The recurring theme in these tests: a safety check that says nothing while doing nothing is
# worse than no check, because someone who believes they are protected gets output identical
# to someone who is not.

import io
import contextlib
import argparse
from pathlib import Path


def _sidecar(tmp_path, toml_text, schx="Mine.schx"):
    p = tmp_path / schx
    p.write_text("<Schematic/>")
    p.with_suffix(".backends.toml").write_text(toml_text)
    return p


def _run(schx, backend="livespice", ap=None):
    err = io.StringIO()
    ap = ap or argparse.ArgumentParser()
    with contextlib.redirect_stderr(err):
        g.check_backend(schx, backend, ap)
    return err.getvalue()


# ---- inactive paths all announce themselves -------------------------------------------------

def test_no_sidecar_says_nothing_is_checking(tmp_path):
    schx = tmp_path / "Unknown.schx"
    schx.write_text("<Schematic/>")
    assert "nothing is checking" in _run(schx).lower()


def test_unparseable_sidecar_says_inactive(tmp_path):
    assert "INACTIVE" in _run(_sidecar(tmp_path, "not [valid toml"))


def test_backend_with_no_entry_is_assumed_valid_but_says_so(tmp_path):
    out = _run(_sidecar(tmp_path, 'ngspice = { valid = true }\n'), backend="livespice")
    assert "no verdict" in out and "absence of evidence" in out


# ---- the three verdict states ---------------------------------------------------------------

def test_valid_passes_with_a_note(tmp_path):
    out = _run(_sidecar(tmp_path, 'livespice = { valid = true, reason = "converges" }\n'))
    assert out.startswith("note") and "converges" in out


def test_invalid_blocks(tmp_path):
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(_sidecar(tmp_path, 'livespice = { valid = false, reason = "diverges" }\n'), ap=ap)
    assert "diverges" in ap.errors[0]


def test_partial_warns_but_proceeds(tmp_path):
    # "partial" means usable WITH KNOWN LIMITS. Which limits matter depends on the grid and
    # the excitation, which this gate cannot judge -- so quote them and let the operator
    # decide. It passed as plain `true` until 2026-09-04 because the check was a truthiness
    # test and "partial" is a truthy string.
    out = _run(_sidecar(tmp_path, 'livespice = { valid = "partial", reason = "unphysical <100Hz" }\n'))
    assert out.startswith("WARNING") and "PARTIAL" in out and "unphysical" in out


@pytest.mark.parametrize("spelling", ["partial", "PARTIAL", " Partial "])
def test_partial_recognised_regardless_of_case_or_whitespace(tmp_path, spelling):
    out = _run(_sidecar(tmp_path, f'livespice = {{ valid = "{spelling}", reason = "x" }}\n'))
    assert "PARTIAL" in out


def test_partial_is_not_recommended_as_valid_when_another_backend_blocks(tmp_path):
    # The real ampeg-svt case: livespice invalid, ngspice partial. The refusal used to list
    # ngspice under "Valid backend(s)", steering the operator onto the backend its own reason
    # describes as returning 2297 W at 40 Hz.
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(_sidecar(tmp_path,
                      'livespice = { valid = false, reason = "diverges above 400 Hz" }\n'
                      'ngspice = { valid = "partial", reason = "NOT YET USABLE below 100 Hz" }\n'),
             ap=ap)
    assert "NONE RECORDED" in ap.errors[0]
    assert "PARTIAL" in ap.errors[0]


# ---- verdicts carried by the circuit file (<stem>.acmod, member backend_validity) ------------

def _circuit_file(tmp_path, doc, schx="Mine.schx"):
    p = tmp_path / schx
    p.write_text("<Schematic/>")
    p.with_suffix(".acmod").write_text(json.dumps(doc))
    return p


_INVALID = {"livespice": {"valid": False, "reason": "diverges in the file"}}


def test_verdict_read_from_v2_extra(tmp_path):
    ap = _FakeAp()
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {"backend_validity": _INVALID}})
    with pytest.raises(SystemExit):
        _run(schx, ap=ap)
    assert "diverges in the file" in ap.errors[0]
    assert "Mine.acmod (backend_validity)" in ap.errors[0]
    assert "Mine.backends.toml" not in ap.errors[0]


def test_verdict_read_from_v3_extra(tmp_path):
    ap = _FakeAp()
    schx = _circuit_file(tmp_path, {"version": 3, "extra": {"backend_validity": _INVALID}})
    with pytest.raises(SystemExit):
        _run(schx, ap=ap)
    assert "diverges in the file" in ap.errors[0]
    assert "Mine.acmod (backend_validity)" in ap.errors[0]


def test_v3_ignores_a_top_level_member_outside_extra(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 3, "backend_validity": _INVALID})
    assert "nothing is checking" in _run(schx).lower()


def test_verdict_read_from_v1_flat_member(tmp_path):
    ap = _FakeAp()
    schx = _circuit_file(tmp_path, {"version": 1, "backend_validity": _INVALID})
    with pytest.raises(SystemExit):
        _run(schx, ap=ap)
    assert "diverges in the file" in ap.errors[0]


def test_v2_ignores_a_top_level_member_outside_extra(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 2, "backend_validity": _INVALID})
    assert "nothing is checking" in _run(schx).lower()


def test_file_valid_true_passes_with_a_note_naming_the_file(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {"backend_validity": {
        "livespice": {"valid": True, "reason": "converges"}}}})
    out = _run(schx)
    assert out.startswith("note") and "converges" in out


def test_file_partial_warns_but_proceeds(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {"backend_validity": {
        "livespice": {"valid": "partial", "reason": "unphysical <100Hz"}}}})
    out = _run(schx)
    assert out.startswith("WARNING") and "PARTIAL" in out


def test_sidecar_wins_over_the_circuit_file(tmp_path):
    schx = _sidecar(tmp_path, 'livespice = { valid = true, reason = "sidecar says fine" }\n')
    schx.with_suffix(".acmod").write_text(json.dumps(
        {"version": 2, "extra": {"backend_validity": _INVALID}}))
    out = _run(schx)           # would raise SystemExit if the file's verdict were used
    assert "sidecar says fine" in out


@pytest.mark.parametrize("member", ["text", ["a"], {"livespice": "bad"}, {"livespice": None}])
def test_malformed_member_announces_inactive(tmp_path, member):
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {"backend_validity": member}})
    out = _run(schx)
    assert "INACTIVE" in out and "Mine.acmod (backend_validity)" in out


def test_missing_sidecar_and_member_announces_absence_naming_both(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {}})
    out = _run(schx)
    assert "nothing is checking" in out.lower()
    assert "backends.toml" in out and "backend_validity" in out


def test_acm_backend_uses_an_explicit_verdict_from_the_file(tmp_path):
    schx = _circuit_file(tmp_path, {"version": 2, "extra": {"backend_validity": {
        "acm": {"valid": False, "reason": "file says no"}}}})
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(schx, backend="acm", ap=ap)
    assert "file says no" in ap.errors[0]


# ---- the sidecar's whole point --------------------------------------------------------------

def test_works_with_no_registry_and_a_circuit_nobody_has_seen(tmp_path, monkeypatch):
    monkeypatch.delenv("PARAMETRIC_DEVICES", raising=False)
    monkeypatch.delenv("SPICE_CIRCUITS", raising=False)
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(_sidecar(tmp_path, 'livespice = { valid = false, reason = "my own pedal" }\n',
                      schx="Nobody Has Ever Seen This.schx"), ap=ap)
    assert "my own pedal" in ap.errors[0]


def test_refusal_names_the_sidecar_not_a_private_repo(tmp_path):
    # "fix it in parametric-devices/backends.toml" is useless advice to someone who does not
    # have that repo -- and after the migration they should not need it.
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(_sidecar(tmp_path, 'livespice = { valid = false, reason = "no" }\n'), ap=ap)
    assert "Mine.backends.toml" in ap.errors[0]
    assert "parametric-devices" not in ap.errors[0]


# ---- the sidecar is HAND-WRITTEN, so lint it -------------------------------------------------
#
# Nothing generates these files and nothing can: a verdict records what a SIMULATOR can and
# cannot do, which is not derivable from a .schx. So the realistic failure is a typo, and both
# typos are silent in the worst way -- a misspelt BACKEND key reads as "no verdict, assumed
# valid" (indistinguishable from an uncharacterised device), and a misspelt VALID key makes the
# author's own "this backend is invalid" text print as an ordinary approving note while the
# backend is allowed through.

def test_misspelt_backend_key_is_flagged_as_a_dead_verdict(tmp_path):
    out = _run(_sidecar(tmp_path, 'livespcie = { valid = false, reason = "x" }\n'))
    assert "typo for 'livespice'" in out and "DEAD" in out


def test_misspelt_valid_key_is_flagged(tmp_path):
    # The nastier one: without this the reason prints as an approval.
    out = _run(_sidecar(tmp_path, 'livespice = { vaild = false, reason = "x" }\n'))
    assert "unknown key 'vaild'" in out and "assumed VALID" in out


def test_a_valid_value_that_is_neither_bool_nor_partial_is_flagged(tmp_path):
    out = _run(_sidecar(tmp_path, 'livespice = { valid = "no", reason = "x" }\n'))
    assert "neither true, false nor" in out


def test_a_backend_this_script_cannot_render_is_not_a_typo(tmp_path):
    # ltspice verdicts are recorded for the deck tooling; --backend here is cpp/livespice/
    # ngspice. An unknown key must not be flagged unless it LOOKS like a known one.
    out = _run(_sidecar(tmp_path, 'ltspice = { valid = true, reason = "shipping backend" }\n'))
    assert "WARNING" not in out


def test_a_correct_sidecar_lints_clean(tmp_path):
    ap = _FakeAp()
    with pytest.raises(SystemExit):
        _run(_sidecar(tmp_path, 'livespice = { valid = false, reason = "diverges" }\n'), ap=ap)
    # blocked on the verdict, with no lint noise


# ------------------------------------------ what the oracle said while SUCCEEDING
#
# livespice_cli runs LiveSPICE's own ConsoleLog at MessageType.Warning, and the warnings that
# matter arrive on renders that exit 0:
#     "Failed to find partition initial conditions, simulation may be unstable."
#     "Warning: Unconnected terminal '<node>'"
# _render_once captured stderr and then used it ONLY on a non-zero exit, so every one of these
# was dropped. The first is the solver saying it is not confident in the answer it is handing
# you -- Duke of Tone's three real wiring bugs were each found through that message. The second
# is a schematic defect, and a far worse thing to learn about from a trained model.

# CAPTURED from a real `livespice_cli --progress` run, not hand-written. The original
# version of this fixture omitted the PROGRESS lines, which is precisely why the filter
# shipped broken: the regex required a colon after each keyword, so "Input:" matched and
# "PROGRESS 4096/144000" did not, and every render reported its own progress as an oracle
# warning. A fixture invented from what the tool is assumed to print cannot catch that.
_BANNER_STDERR = ("PROGRESS 4096/144000\n"
                  "PROGRESS 144000/144000\n"
                  "Input:    h1k.wav\n"
                  "Format:   48000 Hz, 1 ch, 32-bit float\n"
                  "Circuit:  Some Pedal  (oversample 4x)\n"
                  "Output:   /tmp/x.wav  (144000 samples)\n")


def test_a_clean_render_reports_no_warnings():
    # The banner is printed on every run; treating it as a warning would make the signal
    # useless by firing on everything.
    assert g._oracle_warnings(_BANNER_STDERR) == ""


def test_the_micro_sign_note_is_not_a_warning():
    # livespice_cli's own "note:" about normalising U+00B5 is informational.
    err = _BANNER_STDERR + "note: normalising U+00B5 MICRO SIGN -> U+03BC GREEK MU\n"
    assert g._oracle_warnings(err) == ""


def test_the_solver_saying_it_may_be_unstable_is_kept():
    err = _BANNER_STDERR + "Failed to find partition initial conditions, simulation may be unstable.\n"
    assert "may be unstable" in g._oracle_warnings(err)


def test_progress_lines_are_never_a_warning():
    """The regression: `PROGRESS n/total` uses a SPACE, while the banner lines use a colon.
    A filter written as (Input|Format|...|PROGRESS): silently never matched PROGRESS, so the
    feature fired on 252 of 252 combinations -- and a signal that fires on every render is
    not a signal."""
    many = "".join(f"PROGRESS {i * 4096}/7924800\n" for i in range(1, 60))
    assert g._oracle_warnings(many) == ""
    assert g._oracle_warnings(many + _BANNER_STDERR) == ""


def test_a_real_warning_survives_a_flood_of_progress_lines():
    """The warnings field truncates at 300 chars, so unfiltered progress noise does not just
    add clutter -- it can push the thing worth reading out of the record entirely."""
    flood = "".join(f"PROGRESS {i * 4096}/7924800\n" for i in range(1, 200))
    err = flood + "Warning: Unconnected terminal 'n_bfb'\n" + _BANNER_STDERR
    got = g._oracle_warnings(err)
    assert "Unconnected terminal" in got
    assert "PROGRESS" not in got


def test_an_unconnected_terminal_is_kept():
    err = _BANNER_STDERR + "Warning: Unconnected terminal 'n_bout'\n"
    assert "Unconnected terminal" in g._oracle_warnings(err)


def test_repeated_warnings_are_collapsed():
    err = _BANNER_STDERR + ("Warning: Unconnected terminal 'n_x'\n" * 5)
    assert g._oracle_warnings(err).count("Unconnected") == 1


def test_a_kept_warning_would_be_classed_as_a_convergence_concern():
    # The existing classifier already matches "unstable" -- it just never saw the text, because
    # nothing on the success path passed it along.
    err = _BANNER_STDERR + "Failed to find partition initial conditions, simulation may be unstable.\n"
    assert g._is_convergence_failure(g._oracle_warnings(err))


def test_params_header_is_defined_once_for_both_writers():
    # Two literals existed: the fresh-file writer and the repair path that prepends a header to
    # a headerless CSV. Adding a column to one would give a repaired file a header narrower
    # than its own rows, and a reader would silently mis-associate every field after it.
    h = g._params_header(["Gain", "Tone"])
    assert h[:3] == ["idx", "Gain", "Tone"]
    assert h[-1] == "warnings"


# ------------------------------------------------- the one ABSOLUTE integrity bound
#
# Every other check in _finalize_wav is scale-invariant BY DESIGN: crest factor is peak/RMS,
# the spike detector compares a sample to its neighbours and to the combination's own p99, the
# silence check is a floor. Multiply a waveform by 58,000 and none of them move -- which is
# exactly what the fuzz pedal does (exit 0, finite, crest normal, RMS 1738 where a correct
# render is ~0.03). A supply rail is the one absolute bound available, and it is per-circuit
# rather than an arbitrary number: nothing can SUSTAIN more output than its own supply.

def _schx_with(tmp_path, rails, v0dbfs="1 V", name="R.schx"):
    parts = ['<?xml version="1.0"?>', "<Schematic>"]
    for v in rails:
        parts.append(f'<Component _Type="Circuit.Rail, Circuit, Version=1.0.0.0" Voltage="{v}" />')
    parts.append(f'<Component _Type="Circuit.Speaker, Circuit, Version=1.0.0.0" V0dBFS="{v0dbfs}" />')
    parts.append("</Schematic>")
    p = tmp_path / name
    p.write_text("\n".join(parts))
    return p


def test_bound_is_the_largest_rail(tmp_path):
    assert g.rail_bound(str(_schx_with(tmp_path, ["9 V"]))) == 9.0
    assert g.rail_bound(str(_schx_with(tmp_path, ["450 V", "-51 V"]))) == 450.0


def test_bound_is_scaled_by_the_speakers_v0dbfs(tmp_path):
    # volts = wav x V0dBFS. A preamp normalised at 100 V would be flagged wrongly without this:
    # its 420 V rail is 4.2 in wav units, not 420.
    assert g.rail_bound(str(_schx_with(tmp_path, ["420 V"], v0dbfs="100 V"))) == 4.2


def test_an_ac_supply_voltage_source_counts_toward_the_bound(tmp_path):
    # An '(sag ac)' amp's supply is a VoltageSource with an expression, and the only Rail is the -38 V bias supply. Before this the bound was
    # 38 V and a 100 W amp's legitimate 40+ V RMS output was rejected as "exceeding the supply rail".
    p = _schx_with(tmp_path, ["-38 V"])
    p.write_text(p.read_text().replace(
        "</Schematic>",
        '<Component _Type="Circuit.VoltageSource, Circuit, Version=1.0.0.0" Voltage="495*Sin[314.159265*t] V" />\n</Schematic>'))
    assert g.rail_bound(str(p)) == 495.0
    p.write_text(p.read_text().replace('Voltage="495*Sin', 'Voltage="-495*Sin'))
    assert g.rail_bound(str(p)) == 495.0          # the sign of a source is irrelevant


def test_no_rail_means_no_bound(tmp_path):
    # Absence of evidence: a circuit that declares no supply gets no absolute check, rather
    # than a made-up one.
    assert g.rail_bound(str(_schx_with(tmp_path, []))) is None


def test_a_missing_schx_does_not_raise(tmp_path):
    assert g.rail_bound(str(tmp_path / "nope.schx")) is None


def test_rms_above_the_rail_is_rejected(tmp_path):
    import soundfile as sf
    import numpy as np
    wav = tmp_path / "out.wav"
    # subtype FLOAT: livespice_cli writes 32-bit float, and the default PCM_16 would CLIP the
    # very level under test to 1.0 -- which is how this test first "passed" the check it was
    # written to trip.
    sf.write(str(wav), np.full(48000, 1738.0, dtype=np.float32), 48000, subtype="FLOAT")
    r = g._finalize_wav(0, tmp_path / "0.npy", wav, 0, 0.0, warmup_s=0.0, rail_rms=9.0)
    assert not r.ok and "exceeds the supply rail" in r.error


def test_a_normal_render_passes_the_rail_bound(tmp_path):
    import soundfile as sf
    import numpy as np
    wav = tmp_path / "out.wav"
    sr = 48000
    sig = (0.2 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)).astype(np.float32)
    sf.write(str(wav), sig, sr)
    r = g._finalize_wav(0, tmp_path / "0.npy", wav, 0, 0.0, warmup_s=0.0, rail_rms=9.0)
    assert r.ok, r.error


def test_render_error_keeps_the_exception_under_progress_flood():
    """A --progress flood must not push the exception out of the captured error.

    Regression for the 2026-09-06 Duke of Tone (Overdrive) render: stderr[:500] kept only
    PROGRESS lines, so _is_convergence_failure() saw no keyword, the retry ladder never
    escalated, and 16 of 28 combinations failed at rung 0 that os=64 would have rendered.
    """
    import gen_dataset_from_schx as g
    noise = "\n".join(f"PROGRESS {i * 4096}/7924800" for i in range(400))
    err = (noise + "\nUnhandled exception. Circuit.SimulationDiverged: "
                   "Simulation diverged near t = 162 s\n   at Circuit.Simulation.Run(...)")

    assert not g._is_convergence_failure(err[:500]), "precondition: the old head-slice hid it"

    kept = g._render_error(err)
    assert "SimulationDiverged" in kept
    assert g._is_convergence_failure(kept), "the retry ladder must see a convergence failure"
    assert "PROGRESS" not in kept, "banner/progress noise should be filtered out"
    assert len(kept) <= 500


def test_render_error_survives_stderr_with_no_progress():
    """Plain stderr (no --progress) must still be reported."""
    import gen_dataset_from_schx as g
    assert "boom" in g._render_error("boom: something broke")
    assert g._render_error("") == ""


def test_transient_gate_forwards_sweep_start_v_and_min_start_v():
    """Regression: gen_dataset_from_schx.py's own transient-coverage gate calls
    check_transient_coverage.check_coverage() in-process with no --sweep-start-v/--min-start-v
    exposed at all, so it silently used check_coverage's hardcoded defaults (0.005/1e-9) even
    after prepare_excitation.py and check_transient_coverage.py's own CLI grew these flags to
    fix the AC30 (sag ac) ripple-floor false-pass bug. Every worker chunk of a sharded
    gen_dataset run re-derives the SAME wrong near-0V onset independently -- found 2026-09-21
    when a distributed AC30 dataset-gen run stalled ~90 minutes with zero combos rendered.
    """
    import re
    from pathlib import Path
    src = Path(__file__).parent.parent.joinpath("gen_dataset_from_schx.py").read_text()
    assert '"--sweep-start-v"' in src, "gen_dataset_from_schx.py must expose --sweep-start-v"
    assert '"--min-start-v"' in src, "gen_dataset_from_schx.py must expose --min-start-v"
    m = re.search(r"result = _gate\((?:[^()]|\([^()]*\))*\)", src, re.DOTALL)   # _gate is check_coverage, or check_coverage_acm for --backend acm
    assert m, "could not find the coverage-gate call site"
    call = m.group(0)
    assert "min_start_v=args.min_start_v" in call, \
        "check_coverage() call must forward args.min_start_v"
    assert "start_v=args.sweep_start_v" in call, \
        "check_coverage() call must forward args.sweep_start_v"


def test_transient_gate_interior_budget_does_not_depend_on_the_grid_values():
    """Regression: a --random run has no values_per_knob (it is only bound for a grid run), and the gate's interior
    budget read len(values_per_knob), so every random run died with UnboundLocalError before rendering anything.
    The budget depends on the knob count only."""
    from pathlib import Path
    src = Path(__file__).parent.parent.joinpath("gen_dataset_from_schx.py").read_text()
    assert "_interior_budget(len(values_per_knob))" not in src
    assert "_interior_budget(len(knobs))" in src


def test_transient_gate_passes_the_recipe_ceiling_for_acm():
    """The gate must read the excitation's input ceiling from its recipe: without it a corner whose onset is above the
    ceiling (a low-Volume corner that clips only at 6-10 V) fails a gate the excitation was deliberately sized around."""
    from pathlib import Path
    src = Path(__file__).parent.parent.joinpath("gen_dataset_from_schx.py").read_text()
    assert '_gate_extra["input_ceiling_v"] = _ceiling_from_recipe(in_wav)' in src


def _npy_files(d, n, size):
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        p = d / f"{i:06d}.npy"
        p.write_bytes(b"x" * size)
        out.append(p)
    return out


def test_combine_peak_disk_real_same_device_sources_reclaim_as_consumed(tmp_path):
    """Each source is unlinked right after its row is written, so real files on the
    output's own device only ever cost one row at a time, not the whole output."""
    files = _npy_files(tmp_path / "sig", 5, size=100)
    assert g.combine_peak_disk_bytes(files, tmp_path, row_bytes=100) == 100


def test_combine_peak_disk_symlinked_sources_reclaim_nothing(tmp_path):
    """A symlink's unlink frees nothing (the target stays), so the output must fit whole.
    This is the layout used to combine onto a different volume than the originals."""
    real = _npy_files(tmp_path / "real", 5, size=100)
    links = []
    (tmp_path / "sig").mkdir()
    for p in real:
        link = tmp_path / "sig" / p.name
        link.symlink_to(p)
        links.append(link)
    assert g.combine_peak_disk_bytes(links, tmp_path, row_bytes=100) == 500


def test_combine_peak_disk_counts_the_worst_prefix_not_just_the_end(tmp_path):
    """Order matters: reclaimable rows first then non-reclaimable ones peaks at the end."""
    real = _npy_files(tmp_path / "real", 2, size=100)
    sig = tmp_path / "sig"
    sig.mkdir()
    (sig / "000000.npy").symlink_to(real[0])
    (sig / "000001.npy").symlink_to(real[1])
    fresh = sig / "000002.npy"
    fresh.write_bytes(b"x" * 100)
    paths = [fresh, sig / "000000.npy", sig / "000001.npy"]
    # +100 -100 (fresh reclaimed), then +100, +100 (links reclaim nothing) = peak 200
    assert g.combine_peak_disk_bytes(paths, tmp_path, row_bytes=100) == 200


# --------------------------------------------------------------------------- latest_rows / combine
# params.csv is append-only: a retried combination has both its old failed row and its new ok row.

def test_latest_rows_keeps_one_row_per_idx_and_the_last_one_wins():
    rows = [{"idx": "0", "ok": "1"}, {"idx": "1", "ok": "0", "error": "boom"},
            {"idx": "2", "ok": "1"}, {"idx": "1", "ok": "1"}]
    out = g.latest_rows(rows)
    assert [r["idx"] for r in out] == ["0", "1", "2"]          # first-seen order preserved
    assert out[1]["ok"] == "1" and "error" not in out[1]       # the retry replaced the failure


def test_latest_rows_never_merges_rows_it_cannot_identify():
    """A malformed/headerless params.csv gives rows with no idx; collapsing them together would
    hide real failures, so each stays its own entry."""
    rows = [{"garbage": "x"}, {"garbage": "y"}, {"idx": "", "ok": "0"}, {"idx": None, "ok": "0"}]
    assert len(g.latest_rows(rows)) == 4


def _mini_dataset(tmp_path, csv_rows, n_npy=3, n_samples=4800):
    import csv as _csv
    (tmp_path / "sig" / "00").mkdir(parents=True)
    for i in range(n_npy):
        np.save(tmp_path / "sig" / "00" / f"{i:06d}.npy",
                np.full(n_samples, 0.1 * (i + 1), dtype=np.float32))
    (tmp_path / "config.json").write_text(json.dumps({"combination_count": n_npy}))
    cols = ["idx", "Gain", "dsp_load", "proc_time", "rms", "peak", "ok", "error", "rung"]
    with open(tmp_path / "params.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in csv_rows:
            w.writerow({c: r.get(c, "") for c in cols})
    return tmp_path


def _ok(idx, peak=0.3):
    return {"idx": idx, "Gain": 0.5, "ok": "1", "rms": "0.1", "peak": str(peak), "rung": "0"}


def test_combine_accepts_a_dataset_whose_failed_combo_was_later_rerendered(tmp_path):
    """2026-09-25, Bluesbreaker: combo 12 failed at oversample 8 and was re-rendered fine at 32.
    params.csv then had 22 rows for 21 combinations (one stale failure) and --combine refused
    with 'dataset generation incomplete' although every combination had succeeded."""
    d = _mini_dataset(tmp_path, [_ok(0), {"idx": 1, "Gain": 0.5, "ok": "0",
                                          "error": "exceeds the supply rail"},
                                  _ok(2), _ok(1, peak=0.6)])
    g.combine(d, normalize=False)
    out = np.load(d / "outputs.npy")
    assert out.shape == (3, 4800)


def test_combine_still_refuses_when_a_combination_is_genuinely_missing(tmp_path):
    d = _mini_dataset(tmp_path, [_ok(0), {"idx": 1, "Gain": 0.5, "ok": "0", "error": "diverged"},
                                  _ok(2)])
    with pytest.raises(SystemExit) as e:
        g.combine(d, normalize=False)
    assert "incomplete" in str(e.value)


def test_combine_normalisation_peak_ignores_a_superseded_failed_row(tmp_path):
    """The global-peak scale must come from the rows that count, not a stale one."""
    d = _mini_dataset(tmp_path, [_ok(0, peak=0.2),
                                  {"idx": 1, "Gain": 0.5, "ok": "0", "peak": "999", "error": "x"},
                                  _ok(1, peak=0.4), _ok(2, peak=0.3)])
    g.combine(d, output_peak=0.8)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["raw_global_peak"] == pytest.approx(0.4)


# --------------------------------------------------------------------------- --iterations
# The livespice ladder used a hard-coded 256 Newton iterations on every rung. The Marshall
# Bluesbreaker's hot corners (7.5 V excitation) converge to a wrong root at 8/256 but are clean at
# 8/1024 (2026-09-26), a fix the oversample-only ladder could never reach.

def test_livespice_rungs_use_the_requested_iteration_cap_on_every_rung():
    rungs = g._rungs("livespice", oversample=8, ng=None, iterations=1024)
    assert rungs and all(r["iterations"] == 1024 for r in rungs)
    assert [r["oversample"] for r in rungs] == [r["oversample"] for r in g._rungs("livespice", 8, None)]


def test_process_one_passes_the_iteration_cap_to_each_render(tmp_path, monkeypatch):
    seen = []

    def fake_render(*a, iterations=None, **k):
        seen.append((a[12], iterations))                 # (oversample, iterations) of this rung
        return g.Result(a[0], error="unstable: crest=500 > --max-crest 50") if len(seen) < 2 \
            else g.Result(a[0], ok=True)
    monkeypatch.setattr(g, "_render_once", fake_render)
    r = g.process_one(0, {"Gain": 0.5}, tmp_path, tmp_path / "in.wav", "livespice",
                      schx="x.schx", oversample=8, iterations=1024)
    assert r.ok
    assert seen == [(8, 1024), (16, 1024)]


def test_iterations_cli_default_is_256_and_settable():
    import sys as _sys
    ap_src = open(g.__file__).read()
    assert '"--iterations", type=int, default=256' in ap_src


# --------------------------------------------------------------------------- Newton convergence report

_STATS_LINE = ("newton: solves=9331200 unconverged=101 (0.0011%) severe=100 first_sample=294792 "
               "last_sample=441570 max_abs_output=18.12 line_search=8")


def test_parse_newton_stats_reads_livespice_clis_report():
    s = g._parse_newton_stats("some banner\n" + _STATS_LINE + "\nDSP load: 3%\n")
    assert s == dict(solves=9331200, unconverged=101, severe=100, first=294792, last=441570)


def test_parse_newton_stats_is_none_without_a_report():
    assert g._parse_newton_stats("") is None
    assert g._parse_newton_stats("no stats here") is None


def test_newton_failure_is_empty_for_a_clean_render():
    clean = dict(solves=9331200, unconverged=0, severe=0, first=-1, last=-1)
    assert g._newton_failure(clean, 4) == ""


def test_newton_failure_on_any_severe_solve_even_below_the_fraction():
    s = dict(solves=10**9, unconverged=1, severe=1, first=5, last=5)   # 1e-9 of solves, but severe
    assert g._newton_failure(s, 4).startswith("newton:")


def test_newton_failure_on_fraction_above_the_limit_but_not_below(monkeypatch):
    monkeypatch.setattr(g, "NEWTON_MAX_FRACTION", 1e-6)
    over = dict(solves=1_000_000, unconverged=2, severe=0, first=1, last=2)    # 2e-6
    under = dict(solves=10_000_000, unconverged=2, severe=0, first=1, last=2)  # 2e-7
    assert g._newton_failure(over, 4)
    assert g._newton_failure(under, 4) == ""


def test_newton_failure_is_a_convergence_failure_so_the_ladder_escalates():
    assert g._is_convergence_failure(g._newton_failure(dict(solves=100, unconverged=50, severe=50, first=0, last=9), 4))


def test_ladder_escalates_on_a_newton_failure_that_falls_with_oversample(tmp_path, monkeypatch):
    counts = iter([1000, 100, 0])
    seen = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        n = next(counts); seen.append(n)
        if n == 0:
            return _result(idx, ok=True)
        r = _result(idx, error=f"newton: {n} unconverged solves (5 severe) of 99 at oversample 4, from sample 1 to 2")
        r.newton_unconverged = n
        return r

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert r.ok and seen == [1000, 100, 0]


def test_ladder_stops_when_newton_failures_do_not_halve_with_oversample(tmp_path, monkeypatch):
    counts = iter([1593, 1143, 816, 700, 600])
    seen = []

    def fake_render_once(idx, params, out_dir, input_wav, backend, *a, **kw):
        n = next(counts); seen.append(n)
        r = _result(idx, error=f"newton: {n} unconverged solves (5 severe) of 99 at oversample 4, from sample 1 to 2")
        r.newton_unconverged = n
        return r

    monkeypatch.setattr(g, "_render_once", fake_render_once)
    r = g.process_one(0, {}, tmp_path, tmp_path / "in.wav", "livespice")
    assert not r.ok
    assert seen == [1593, 1143], "1593 -> 1143 is not a halving: the ladder must stop instead of burning every rung"
    assert "not escalating" in r.error


def test_ls_solver_args_follow_the_trust_region_setting(monkeypatch):
    monkeypatch.setattr(g, "TRUST_REGION_V", 30.0)
    assert g._ls_solver_args() == ["--trust-region", "30"]
    monkeypatch.setattr(g, "TRUST_REGION_V", 0.0)
    assert g._ls_solver_args() == []


# --------------------------------------------------------------------------- acm backend

def test_acm_rungs_double_oversample_to_32_and_quadruple_iterations_last():
    rungs = g._rungs("acm", 2, None)
    assert [r["oversample"] for r in rungs] == [2, 4, 8, 16, 32]
    assert rungs[-1]["iterations"] == 4 * rungs[0]["iterations"]


def test_acm_circuit_problem_detects_missing_and_stale(tmp_path):
    import hashlib, json
    schx = tmp_path / "amp.schx"
    schx.write_text("<Schematic/>")
    assert "not found" in g._acm_circuit_problem(str(schx))
    acm = tmp_path / "amp.acmod"
    acm.write_text(json.dumps({"source": {"sha256": "0" * 64}}))
    assert "STALE" in g._acm_circuit_problem(str(schx))
    acm.write_text(json.dumps({"source": {"sha256": hashlib.sha256(schx.read_bytes()).hexdigest()}}))
    assert g._acm_circuit_problem(str(schx)) == ""


def _stub_acm_run(tmp_path, metrics):
    """A stand-in renderer: writes a tiny wav and the given metrics JSON, records its argv."""
    import json, sys
    script = tmp_path / "stub_acm_run.py"
    script.write_text(
        "import sys, json, wave, struct\n"
        "a = sys.argv\n"
        "open(a[0] + '.argv', 'w').write(json.dumps(a[1:]))\n"
        f"json.dump({metrics!r}, open(a[a.index('--metrics') + 1], 'w'))\n"
        "print('PROGRESS 1/1', file=sys.stderr)\n"
        "w = wave.open(a[3], 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)\n"
        "w.writeframes(struct.pack('<h', 100) * 4800); w.close()\n")
    return script


def test_acm_render_once_reports_divergence_as_newton_failure(tmp_path, monkeypatch):
    import sys
    stub = _stub_acm_run(tmp_path, dict(solves=100, unconverged=3, severe=1, divergences=2, dc_converged=1))
    wrapper = tmp_path / "acm_run"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {stub} \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setattr(g, "ACM_RUN", wrapper)
    (tmp_path / "in.wav").write_bytes(b"")
    g.sig_path(tmp_path, 0).parent.mkdir(parents=True, exist_ok=True)
    r = g._render_once(0, {}, tmp_path, tmp_path / "in.wav", "acm", schx=str(tmp_path / "amp.schx"),
                       param_map={}, expected_frames=4800, oversample=4, iterations=256)
    assert not r.ok
    assert r.error.startswith("newton:") and g._is_convergence_failure(r.error)


def test_acm_args_carry_knobs_speaker_lead_in_and_metrics(tmp_path):
    a = g._acm_args("amp.schx", "in.wav", "out.wav", 4, 256, "Gain=0.5,Mid Range=0.25", "Cab 1",
                   metrics=tmp_path / "m.json", lead_in=6.0)
    assert a[1] == "amp.acmod" and a[2:4] == ["in.wav", "out.wav"]
    assert a[a.index("--os") + 1] == "4" and a[a.index("--iterations") + 1] == "256"
    knobs = [a[i + 1] for i, x in enumerate(a) if x == "--knob"]
    assert knobs == ["Gain=0.5", "Mid Range=0.25"]
    assert a[a.index("--output") + 1] == "Cab 1"
    assert a[a.index("--lead-in") + 1] == "6" and "--progress" in a and "--metrics" in a


def test_acm_args_probe_form_has_no_progress_or_lead_in():
    a = g._acm_args("amp.schx", "in.wav", "out.wav", 8, 256, "", progress=False)
    assert "--progress" not in a and "--lead-in" not in a and "--knob" not in a and "--output" not in a


def test_acm_failure_fraction_default_is_looser_than_livespice():
    assert g.ACM_NEWTON_MAX_FRACTION > g.NEWTON_MAX_FRACTION
    assert g._newton_failure(dict(solves=10_000_000, unconverged=50, severe=0, first=1, last=2), 4) != ""   # 5e-6: over the livespice limit


def test_acm_probe_backend_builds_the_acm_run_command(tmp_path, monkeypatch):
    import render_backends as rb
    calls = []

    class R:  # a finished process whose output file the stub writes
        returncode = 0
        stderr = ""

    def fake_run(args, **kw):
        calls.append(args)
        import numpy as np, soundfile as sf
        sf.write(args[3], np.zeros(100, dtype="float32"), 48000, subtype="FLOAT")
        return R()

    monkeypatch.setattr(rb.subprocess, "run", fake_run)
    monkeypatch.setenv("ACM_RUN", "/x/acm_run")
    b = rb.AcmBackend(str(tmp_path / "amp.schx"), oversample=4, lead_in=2.0)
    y = b._render_one({"Gain": 0.5, "Mid Range": 0.25}, "in.wav", str(tmp_path), "t0")
    a = calls[0]
    assert y is not None and a[0] == "/x/acm_run" and a[1].endswith("amp.acmod") and a[2] == "in.wav"
    assert a[a.index("--os") + 1] == "4" and a[a.index("--lead-in") + 1] == "2"
    assert [a[i + 1] for i, x in enumerate(a) if x == "--knob"] == ["Gain=0.5", "Mid Range=0.25"]


def test_renderer_identity_acm_reads_build_info_and_other_backends_degrade(tmp_path, monkeypatch):
    script = tmp_path / "acm_run"
    script.write_text("#!/bin/sh\necho 'libacm abc1234'\n")
    script.chmod(0o755)
    monkeypatch.setattr(g, "ACM_RUN", script)
    r = g.renderer_identity("acm")
    assert r["name"] == "acm" and r["version"] == "libacm abc1234" and r["profile"] == "physical" and r["esr_vs_oracle"] is None
    monkeypatch.setattr(g, "ACM_RUN", tmp_path / "missing")
    assert g.renderer_identity("acm")["version"] == "unidentified"
    assert g.renderer_identity("cpp") == {"name": "cpp", "version": "unidentified", "profile": None, "esr_vs_oracle": None}


def test_acm_retry_ladder_doubles_from_any_start_and_ends_at_32():
    assert [r["oversample"] for r in g._rungs("acm", 1, None)] == [1, 2, 4, 8, 16, 32]
    assert [r["oversample"] for r in g._rungs("acm", 3, None)] == [3, 6, 12, 24, 32]
    assert [r["oversample"] for r in g._rungs("acm", 6, None)] == [6, 12, 24, 32]


def test_acm_auto_ladder_is_the_measured_factors_and_tables_default_on():
    assert g.ACM_AUTO_LADDER == (1, 2, 3, 4, 6, 8, 16)
    assert g.ACM_TABLES == "on"
    a = g._acm_args("amp.schx", "in.wav", "out.wav", 3, 256, "", progress=False)
    assert a[a.index("--tables") + 1] == "on" and a[a.index("--os") + 1] == "3"


def test_choose_oversample_acm_walks_the_ladder_and_stops_at_the_first_that_meets_the_target(tmp_path, monkeypatch):
    import numpy as np, soundfile as sf
    sr = 48000
    x = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr * 12) / sr)).astype("float32")
    wav = tmp_path / "in.wav"; sf.write(wav, x, sr, subtype="FLOAT")
    err = {1: 1e-1, 2: 2e-2, 3: 5e-3, 4: 1e-3, 6: 1e-4, 8: 1e-5, 16: 1e-6, 32: 0.0}   # truncation ESR of each rate against the 32x render
    rendered = []

    def fake_run(args, **kw):
        o = int(args[args.index("--os") + 1]); rendered.append(o)
        sig = np.asarray(x[: sr * 2], dtype="float64")
        out = sig * (1.0 + (err[o] ** 0.5))   # an amplitude error whose ESR against the 32x render is err[o]
        sf.write(args[3], out.astype("float32"), sr, subtype="FLOAT")

        class R:
            returncode = 0; stderr = ""
        return R()

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    monkeypatch.setattr(g, "ACM_RUN", tmp_path / "acm_run")
    got = g.choose_oversample(str(tmp_path / "a.schx"), ["k"], [{"k": 0.1}, {"k": 0.9}], wav, {"k": "K"}, None, None, 6e-3,
                              probe_s=2.0, n_windows=1, backend="acm", workers=2)
    assert got == 3                       # 5e-3 <= 6e-3 < 2e-2: the first rate of 1, 2, 3 under the target
    assert 32 in rendered and 4 not in rendered and 6 not in rendered   # the reference, then nothing past the pick


def _choose_with_error_by_knob(tmp_path, monkeypatch, err_of, rule="typical", target=1e-3):
    """choose_oversample (acm) where the truncation ESR of a setting is err_of(knob value, oversample)."""
    import numpy as np, soundfile as sf
    sr = 48000
    x = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr * 12) / sr)).astype("float32")
    wav = tmp_path / "in.wav"; sf.write(wav, x, sr, subtype="FLOAT")

    def fake_run(args, **kw):
        o = int(args[args.index("--os") + 1])
        v = float([a for a in args if a.startswith("K=")][0][2:])
        sig = np.asarray(x[: sr * 2], dtype="float64")
        sf.write(args[3], (sig * (1.0 + err_of(v, o) ** 0.5)).astype("float32"), sr, subtype="FLOAT")

        class R:
            returncode = 0; stderr = ""
        return R()

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    monkeypatch.setattr(g, "ACM_RUN", tmp_path / "acm_run")
    combos = [{"K": round(0.1 + 0.9 * i / 39, 4)} for i in range(40)]      # K from 0.1 to 1.0
    return g.choose_oversample(str(tmp_path / "a.schx"), ["K"], combos, wav, {"K": "K"}, None, None, target,
                               probe_s=2.0, n_windows=1, backend="acm", workers=2, rule=rule)


_ERR_BY_OS = {1: 8e-2, 2: 2e-2, 3: 5e-3, 4: 2e-3, 6: 7e-4, 8: 2e-4, 16: 1e-5, 32: 0.0}


def test_choose_oversample_judges_typical_settings_not_the_single_worst_corner(tmp_path, monkeypatch):
    # the knob maximum is 10x harder than the interior (a stiff corner), as on the Hot Cat: the old rule needs 6x, the dataset needs 3x
    def err(v, o):
        e = _ERR_BY_OS[o] / 10.0
        return e * 10.0 if v >= 0.99 else e
    assert _choose_with_error_by_knob(tmp_path, monkeypatch, err, rule="worst") == 6
    assert _choose_with_error_by_knob(tmp_path, monkeypatch, err, rule="typical") == 3   # median 5e-4, extreme 5e-3 <= 10 x target


def test_choose_oversample_a_corner_far_beyond_the_target_still_forces_a_finer_rate(tmp_path, monkeypatch):
    # the interior is fine at 3x (5e-4), but the knob maximum is 100x worse: 5e-2 at 3x and 2e-2 at 4x are past 10 x target, 7e-3 at 6x is not
    def err(v, o):
        e = _ERR_BY_OS[o] / 10.0
        return e * 100.0 if v >= 0.99 else e
    got = _choose_with_error_by_knob(tmp_path, monkeypatch, err, rule="typical")
    assert got == 6


# --- acm verdict derived from <stem>.acmod -------------------------------------------------

def _v2_of(flat):
    """A minimal synthetic version 2 circuit file holding the flat members `flat`: quality under
    `derived`, source under `provenance`, everything else (none here) in `extra`."""
    doc = {"format": "audio-circuit-modeler.circuit", "version": 2, "name": "Example Amp",
           "circuit": {"devices": []}}
    for k, v in flat.items():
        sec = {"quality": "derived", "source": "provenance"}.get(k, "extra")
        doc.setdefault(sec, {})[k] = v
    return doc


def _v3_of(flat):
    """The same as _v2_of for a version 3 file: `controls` is a list of its own beside `circuit`."""
    doc = dict(_v2_of(flat), version=3)
    doc["controls"] = {"list": []}
    return doc


_LAYOUTS = {"v1": lambda flat: flat, "v2": _v2_of, "v3": _v3_of}


def _acm_check(tmp_path, acm_json=None, sidecar=None, schx_bytes=b"x", layout="v1"):
    import hashlib
    schx = tmp_path / "dev.schx"
    schx.write_bytes(schx_bytes)
    if acm_json is not None:
        acm_json.setdefault("source", {"sha256": hashlib.sha256(schx_bytes).hexdigest()})
        (tmp_path / "dev.acmod").write_text(json.dumps(_LAYOUTS[layout](acm_json)))
    if sidecar is not None:
        (tmp_path / "dev.backends.toml").write_text(sidecar)
    err = io.StringIO()
    ap = argparse.ArgumentParser()
    with contextlib.redirect_stderr(err):
        try:
            g.check_backend(schx, "acm", ap)
            refused = False
        except SystemExit:
            refused = True
    return refused, err.getvalue()


def _cells(*robust):
    return {"quality": {"measured": {"cells": [{"robust": r} for r in robust]}}}


def test_acm_is_a_known_backend_key(tmp_path):
    refused, err = _acm_check(tmp_path, sidecar='acm = { valid = true }\n')
    assert not refused and "typo" not in err


def test_acm_without_json_or_sidecar_is_assumed_valid_and_says_so(tmp_path):
    refused, err = _acm_check(tmp_path)
    assert not refused and "assumed valid" in err


def test_acm_valid_when_some_measured_cell_is_robust(tmp_path):
    refused, err = _acm_check(tmp_path, _cells(False, True))
    assert not refused and "1/2 measured cells robust" in err


def test_acm_refused_when_no_measured_cell_is_robust(tmp_path):
    refused, err = _acm_check(tmp_path, _cells(False, False))
    assert refused and "none of the 2 measured cells" in err


def test_acm_stale_table_is_flagged(tmp_path):
    refused, err = _acm_check(tmp_path, dict(_cells(True), source={"sha256": "0" * 64}))
    assert not refused and "STALE" in err


def test_acm_sidecar_entry_overrides_the_json(tmp_path):
    refused, err = _acm_check(tmp_path, _cells(True),
                             sidecar='acm = { valid = false, reason = "hand-declared" }\n')
    assert refused and "hand-declared" in err


# The same expectations against version 2 and 3 files (quality under derived, source under provenance).

@pytest.mark.parametrize("layout", ["v1", "v2", "v3"])
def test_acm_verdicts_are_the_same_in_every_layout(tmp_path, layout):
    refused, err = _acm_check(tmp_path / "a", _cells(False, True), layout=layout) if (tmp_path / "a").mkdir() is None else None
    assert not refused and "1/2 measured cells robust" in err and "STALE" not in err
    (tmp_path / "b").mkdir()
    refused, err = _acm_check(tmp_path / "b", _cells(False, False), layout=layout)
    assert refused and "none of the 2 measured cells" in err
    (tmp_path / "c").mkdir()
    refused, err = _acm_check(tmp_path / "c", dict(_cells(True), source={"sha256": "0" * 64}), layout=layout)
    assert not refused and "STALE" in err
    (tmp_path / "d").mkdir()
    refused, err = _acm_check(tmp_path / "d", {}, layout=layout)
    assert not refused and "no measured cells" in err


@pytest.mark.parametrize("layout", ["v1", "v2", "v3"])
def test_acm_circuit_problem_and_table_floor_read_every_layout(tmp_path, layout, monkeypatch):
    import hashlib
    schx = tmp_path / "amp.schx"; schx.write_bytes(b"x")
    cells = [{"oversample": 1, "tol_rel": 1e-4, "fir_half_length": 24, "tables": True, "robust": True, "esr": 1.59},
             {"oversample": 2, "tol_rel": 1e-4, "fir_half_length": 24, "tables": True, "robust": True, "esr": 3.0e-3}]
    flat = {"quality": {"measured": {"cells": cells}}, "source": {"sha256": "0" * 64}}
    (tmp_path / "amp.acmod").write_text(json.dumps(_LAYOUTS[layout](flat)))
    assert "STALE" in g._acm_circuit_problem(str(schx))
    flat["source"]["sha256"] = hashlib.sha256(b"x").hexdigest()
    (tmp_path / "amp.acmod").write_text(json.dumps(_LAYOUTS[layout](flat)))
    assert g._acm_circuit_problem(str(schx)) == ""
    monkeypatch.setattr(g, "ACM_TABLES", "on")
    assert g._acm_table_floor(str(schx), 6e-3) == 2


# --- prepared-state start (docs/acm-backend.md, Start-up) -------------------------------------

def _fake_acm_run(tmp_path, used):
    """An acm_run stand-in that writes the output wav and a metrics file saying whether the prepared state was used."""
    script = tmp_path / "acm_run"
    script.write_text("#!/bin/sh\n" + 'out=""; m=""; while [ $# -gt 0 ]; do case "$1" in --metrics) m="$2"; shift;; esac; [ -z "$out" ] && [ "${1%.wav}" != "$1" ] && [ -n "$seen_in" ] && out="$1"; [ "${1%.wav}" != "$1" ] && seen_in=1; shift; done\n'
                      + 'cp "$(dirname "$0")/probe_template.wav" "$out" 2>/dev/null || : ; [ -n "$m" ] && printf \'{"prepared_state_used": %d, "solves": 1}\' ' + str(used) + ' > "$m"\nexit 0\n')
    script.chmod(0o755)
    import soundfile as sf
    sf.write(str(tmp_path / "probe_template.wav"), np.zeros(10, dtype="float32"), 48000, subtype="FLOAT")
    return script


def test_acm_args_prepared_switches_the_start(tmp_path):
    a = g._acm_args("amp.schx", "in.wav", "out.wav", 4, 256, "", prepared=True)
    assert a[a.index("--prepared") + 1] == "auto"
    assert g._acm_args("amp.schx", "in.wav", "out.wav", 4, 256, "")[g._acm_args("amp.schx", "in.wav", "out.wav", 4, 256, "").index("--prepared") + 1] == "off"


def test_acm_prepared_state_probe_is_cached_per_circuit(tmp_path, monkeypatch):
    for used, expect in ((1, True), (0, False)):
        monkeypatch.setattr(g, "ACM_RUN", _fake_acm_run(tmp_path / str(used), used) if (tmp_path / str(used)).mkdir() is None else None)
        g._acm_prepared_cache.clear()
        schx = str(tmp_path / ("amp%d.schx" % used))
        assert g._acm_prepared_state_usable(schx) is expect
        # cached: a renderer that now says the opposite is not consulted again
        monkeypatch.setattr(g, "ACM_RUN", _fake_acm_run(tmp_path / ("other%d" % used), 1 - used) if (tmp_path / ("other%d" % used)).mkdir() is None else None)
        assert g._acm_prepared_state_usable(schx) is expect
    g._acm_prepared_cache.clear()


def test_acm_table_floor_reads_the_robust_cells(tmp_path, monkeypatch):
    schx = tmp_path / "amp.schx"; schx.write_text("<x/>")
    cells = [{"oversample": 1, "tol_rel": 1e-4, "fir_half_length": 24, "tables": True, "robust": True, "esr": 1.59},
             {"oversample": 2, "tol_rel": 1e-4, "fir_half_length": 24, "tables": True, "robust": True, "esr": 3.0e-3},
             {"oversample": 4, "tol_rel": 1e-4, "fir_half_length": 24, "tables": True, "robust": True, "esr": 2.4e-4},
             {"oversample": 1, "tol_rel": 1e-2, "fir_half_length": 24, "tables": True, "robust": True, "esr": 1e-9}]   # the wrong tolerance: ignored
    (tmp_path / "amp.acmod").write_text(json.dumps({"quality": {"measured": {"cells": cells}}}))
    monkeypatch.setattr(g, "ACM_TABLES", "on")
    assert g._acm_table_floor(str(schx), 6e-3) == 2
    assert g._acm_table_floor(str(schx), 1e-3) == 4
    assert g._acm_table_floor(str(schx), 1e-6) == 4          # nothing measured meets the target: the ladder starts at the top measured rate
    # the tables axis is measured only at the live tolerance: cells without tables still set the floor (the Deluxe c12q case)
    cells2 = [{"oversample": 1, "tol_rel": 1e-4, "fir_half_length": 24, "tables": False, "robust": True, "esr": 1.5e-2},
              {"oversample": 2, "tol_rel": 1e-4, "fir_half_length": 24, "tables": False, "robust": True, "esr": 2.3e-3}]
    (tmp_path / "amp.acmod").write_text(json.dumps({"quality": {"measured": {"cells": cells2}}}))
    assert g._acm_table_floor(str(schx), 6e-3) == 2
    assert g._acm_table_floor(str(tmp_path / "none.schx"), 6e-3) == 1


def test_acm_stats_carry_the_render_cost(tmp_path):
    m = tmp_path / "m.json"; m.write_text(json.dumps({"solves": 10, "wall_seconds": 12.5, "realtime_factor": 4.0}))
    st = g._acm_stats(m)
    assert st["wall_seconds"] == 12.5 and st["realtime_factor"] == 4.0


# --------------------------------------------------------------------------- random_combinations: edge_fraction

_EK = ["a", "b", "c", "d", "e", "f"]
_EB = {k: (0.1, 1.0) for k in _EK}


def _on_bound(c):
    return sum(1 for k in _EK if c[k] in (0.1, 1.0))


def test_edge_fraction_zero_is_the_old_sampler():
    old = g.random_combinations(_EK, 400, seed=7, bounds=_EB, anchors=True)
    assert g.random_combinations(_EK, 400, seed=7, bounds=_EB, anchors=True, edge_fraction=0.0) == old


def test_edge_fraction_keeps_the_total_and_adds_every_corner_and_multi_knob_edges():
    c = g.random_combinations(_EK, 1800, seed=65, bounds=_EB, anchors=True, edge_fraction=0.17)
    assert len(c) == 1800
    corners = {tuple(x[k] for k in _EK) for x in c if _on_bound(x) == 6}
    assert len(corners) == 64                       # all 2^6 corners
    assert sum(1 for x in c if 2 <= _on_bound(x) <= 4) > 150    # the multi-knob edge points
    assert all(0.1 <= x[k] <= 1.0 for x in c for k in _EK)       # bounds respected


def test_edge_fraction_is_deterministic_and_rejects_nonsense():
    a = g.random_combinations(_EK, 500, seed=3, bounds=_EB, edge_fraction=0.3)
    assert a == g.random_combinations(_EK, 500, seed=3, bounds=_EB, edge_fraction=0.3)
    with pytest.raises(ValueError):
        g.random_combinations(_EK, 500, seed=3, bounds=_EB, edge_fraction=1.5)
