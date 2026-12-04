"""Knob checks, the resume fingerprint and the fleet expansion of the settings that change what is rendered."""
import json
from pathlib import Path

import pytest

import distribute_pull
import gen_dataset_from_schx as gds
from acm_knobs import acm_knob_args, acm_steps

CIRCUIT = {"circuit": {"parameters": [{"name": "Gain", "pots": ["Gain"]}, {"name": "Mode", "switches": ["SW"]}],
                       "devices": [{"name": "SW", "type": "switch", "nodes": ["c", "a", "b", "d"]}]}}


@pytest.fixture
def circuit(tmp_path):
    p = tmp_path / "x.acmod"
    p.write_text(json.dumps(CIRCUIT))
    return p


def test_stepped_fraction_becomes_a_position(circuit):
    steps = acm_steps(["Mode=3"], {"Mode": [0, 0.5, 1]})
    assert acm_knob_args(circuit, {"Mode": "0.5", "Gain": "0.25"}, steps) == ["--knob", "Mode=1", "--knob", "Gain=0.25"]


@pytest.mark.parametrize("params", [{"Gain": 7}, {"Gain": -0.1}, {"Mode": 0.5}, {"Mode": 3}])
def test_values_acm_run_would_clamp_or_round_are_refused(circuit, params):
    with pytest.raises(ValueError):
        acm_knob_args(circuit, params)


def test_unreadable_circuit_is_left_to_acm_run(tmp_path):
    assert acm_knob_args(tmp_path / "none.acmod", {"Gain": 7}) == ["--knob", "Gain=7"]


def test_resume_compares_the_fingerprint():
    fp = {"oversample": 2, "acm": {"circuit_sha256": "a"}}
    assert gds.resume_conflicts({"render_fingerprint": fp}, dict(fp), {}) == []
    assert gds.resume_conflicts({"render_fingerprint": fp}, {**fp, "acm": {"circuit_sha256": "b"}}, {}) == ["acm"]


def test_resume_compares_what_an_old_config_recorded():
    old = {"oversample": 2, "knobs": ["Gain"], "renderer": {"version": "v1"}}
    new = {"oversample": 8, "knobs": ["Gain"], "renderer": {"version": "v2"}}
    assert gds.resume_conflicts(old, {}, new) == ["oversample", "renderer"]


def test_fleet_expansion_keeps_render_settings(monkeypatch, tmp_path):
    cfg = {"backend": "acm", "steps": ["Mode=3"], "speaker": "S2", "gang": ["V=A,B"], "iterations": 128}
    monkeypatch.setattr(distribute_pull, "load_config", lambda p: cfg)
    args = distribute_pull.gen_args_from_config(tmp_path / "c.toml", tmp_path)
    for flag, value in (("--steps", "Mode=3"), ("--speaker", "S2"), ("--gang", "V=A,B"), ("--iterations", "128")):
        assert args[args.index(flag) + 1] == value


def test_probes_snap_to_the_nearest_position(circuit):
    assert acm_knob_args(circuit, {"Mode": 0.8}, acm_steps(["Mode=3"]), snap=True) == ["--knob", "Mode=2"]


def test_grid_adequacy_leaves_a_switch_axis_alone(monkeypatch):
    import grid_adequacy as ga
    monkeypatch.setattr(ga, "SWITCH_AXES", ga.switch_axes({"backend": "acm", "steps": ["Mode=3"]}))
    knobs = {"Mode": [0, 0.5, 1], "Gain": [0, 1]}
    assert {j[0] for j in ga.build_jobs(knobs)} == {"Gain"}
    assert ga.suggest_axis([0, 0.5, 1], {}, 1e-3) == [0, 0.5, 1]


def _cfg(tmp_path, name, **over):
    fp = {"oversample": 2, "acm": {"circuit_sha256": "a", "emitted_tables": False}}
    for k, v in over.items():
        fp["acm"][k] = v
    p = tmp_path / name
    p.write_text(json.dumps({"render_fingerprint": fp}))
    return p


def test_shards_with_another_circuit_file_do_not_merge(tmp_path):
    import shard_fingerprints as sf_
    a = _cfg(tmp_path, "a.json")
    assert sf_.report([a, _cfg(tmp_path, "b.json", circuit_sha256="b")], lambda m: None) is False
    assert sf_.report([a, _cfg(tmp_path, "c.json", emitted_tables=True)], lambda m: None) is True


def test_a_worker_that_cannot_say_its_build_is_refused():
    ok, why = distribute_pull.compare_versions("abc", "abc", "acm:libacm unknown", "acm:libacm unknown")
    assert not ok and "built from" in why


def test_acm_notices_are_kept():
    err = "warning: nodes with no DC path: x\nPROGRESS 1/2\nnote: /a/b/amp.acmod: stale table\nemitted: 0 of 10 solves on a table\n"
    assert gds._acm_notices(err, True) == ("warning: nodes with no DC path: x | note: amp.acmod: stale table | "
                                           "emitted: 0 of 10 solves on a table")


def test_folded_switches_get_a_lead_in(circuit):
    from acm_knobs import acm_folded_lead_in
    assert acm_folded_lead_in(circuit, 0.0, True) == 0.5
    assert acm_folded_lead_in(circuit, 0.0, False) == 0.0
    assert acm_folded_lead_in(circuit, 6.0, True) == 6.0


def test_failed_chunks_give_their_own_reason_not_to_combine():
    assert distribute_pull.should_combine(True, "2 chunk(s) failed") == "2 chunk(s) failed"
    assert distribute_pull.should_combine(True, False) is None
