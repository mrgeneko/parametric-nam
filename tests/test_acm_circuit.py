"""--backend acm without a .schx: knobs, supply bound, input level and staleness come from the circuit file."""
import hashlib
import json

import pytest

import acm_circuit
import gen_dataset_from_schx as gen
import param_train


def write(tmp_path, source_name="amp.cir", source="* deck\n", sha=None, devices=()):
    src = tmp_path / source_name
    src.write_text(source)
    doc = {"version": 2, "circuit": {"parameters": [{"name": "Gain", "pots": ["G1", "G2"]}, {"name": "Bright Switch", "switches": ["S"]}],
                       "devices": list(devices), "input": {"node": "in", "v0dbfs": 0.5}, "output": {"node": "out", "v0dbfs": 2.0}},
           "provenance": {"source": {"sha256": sha or hashlib.sha256(src.read_bytes()).hexdigest()}}}
    (tmp_path / "amp.acmod").write_text(json.dumps(doc))
    return src, tmp_path / "amp.acmod"


@pytest.mark.parametrize("name", ["amp.cir", "amp.net", "amp.sp", "amp.asc"])
def test_controls_come_from_the_circuit_file(tmp_path, name):
    src, acm = write(tmp_path, name)
    expected = {"gain": "Gain", "bright_switch": "Bright Switch"}
    assert gen.parse_schx_controls(str(src)) == expected
    assert gen.parse_schx_controls(str(acm)) == expected
    assert gen.resolve_knobs(["bright switch"], expected) == {"bright switch": "Bright Switch"}


def test_a_source_without_an_import_says_so(tmp_path):
    src = tmp_path / "amp.cir"
    src.write_text("* deck\n")
    with pytest.raises(SystemExit, match="import the circuit first"):
        gen.parse_schx_controls(str(src))
    assert "import it first" in gen._acm_circuit_problem(str(src))


def test_staleness_is_checked_against_the_source_but_not_for_the_circuit_file_itself(tmp_path):
    src, acm = write(tmp_path)
    assert gen._acm_circuit_problem(str(src)) == ""
    assert gen._acm_circuit_problem(str(acm)) == ""
    src.write_text("* edited\n")
    assert "STALE" in gen._acm_circuit_problem(str(src))
    assert gen._acm_circuit_problem(str(acm)) == ""


def test_supply_bound_and_input_level(tmp_path):
    src, acm = write(tmp_path, devices=[{"type": "vsource", "name": "BIAS", "value": -38.0},
                                        {"type": "vsource", "name": "HT", "value": 0.0, "sine": {"amplitude": 495.0}},
                                        {"type": "resistor", "value": 1e9}])
    assert gen.rail_bound(str(src)) == pytest.approx(495.0 / 2.0)
    assert param_train._schx_input_v0dbfs(str(acm)) == 0.5
    write(tmp_path)
    assert acm_circuit.supply_bound(src) is None


def test_other_backends_refuse_a_circuit_without_a_schx(tmp_path):
    src, _ = write(tmp_path)

    class Parser:
        def error(self, message):
            raise SystemExit(message)

    with pytest.raises(SystemExit, match="only --backend acm"):
        gen.check_backend(src, "livespice", Parser())
