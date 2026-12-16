"""Display titles and display order written into a .nam (see display_metadata.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import display_metadata as dm  # noqa: E402
import pipeline_config  # noqa: E402
import run_pipeline as rp  # noqa: E402

PARAMS = [{"name": "Ch3Gain", "min": 0.1, "max": 1.0, "default": 0.5},
          {"name": "Ch3Treble", "min": 0.1, "max": 1.0, "default": 0.5},
          {"name": "Ch3Bass", "min": 0.1, "max": 1.0, "default": 0.5}]


def single_model():
    return {"version": "0.7.0", "architecture": "ParametricWaveNet",
            "config": {"layers": 8, "parametric": {"condition_size": 3, "parameters": json.loads(json.dumps(PARAMS))}},
            "weights": [0.25, -1.5, 3.0e-7]}


def container():
    inner = single_model()
    return {"version": "0.7.0", "architecture": "SlimmableContainer",
            "config": {"submodels": [{"max_value": 1.0, "model": inner}]},
            "weights": [0.25, -1.5, 3.0e-7]}


def write(tmp_path, doc, name="run.param.nam"):
    p = tmp_path / name
    p.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return p


def params_of(doc):
    if "submodels" in doc["config"]:
        return doc["config"]["submodels"][0]["model"]["config"]["parametric"]["parameters"]
    return doc["config"]["parametric"]["parameters"]


# --- the fields ---------------------------------------------------------------------------------

def test_a_string_title_and_a_numeric_order_are_written(tmp_path):
    p = write(tmp_path, single_model())
    dm.apply_to_nam(p, {"Ch3Gain": "Gain"}, {"Ch3Gain": 2, "Ch3Treble": 1})
    doc = json.loads(p.read_text())
    gain = params_of(doc)[0]
    assert gain["title"] == "Gain" and gain["display_order"] == 2
    assert params_of(doc)[1]["display_order"] == 1 and "title" not in params_of(doc)[1]


def test_a_locale_table_is_written_as_a_table(tmp_path):
    p = write(tmp_path, single_model())
    dm.apply_to_nam(p, {"Ch3Treble": {"en": "Treble", "es": "Agudos", "ja": "高音"}}, {})
    assert params_of(json.loads(p.read_text()))[1]["title"] == {"en": "Treble", "es": "Agudos", "ja": "高音"}


def test_the_parameter_order_and_the_weights_are_untouched(tmp_path):
    p = write(tmp_path, single_model())
    dm.apply_to_nam(p, {"Ch3Bass": "Bass"}, {"Ch3Bass": 1, "Ch3Gain": 2})
    doc = json.loads(p.read_text())
    assert [q["name"] for q in params_of(doc)] == ["Ch3Gain", "Ch3Treble", "Ch3Bass"]
    assert doc["weights"] == [0.25, -1.5, 3.0e-7]
    assert [q["default"] for q in params_of(doc)] == [0.5, 0.5, 0.5]


def test_every_submodel_of_a_container_gets_the_fields(tmp_path):
    p = write(tmp_path, container())
    dm.apply_to_nam(p, {"Ch3Gain": "Gain"}, {"Ch3Gain": 1})
    assert params_of(json.loads(p.read_text()))[0]["title"] == "Gain"


def test_applying_twice_gives_the_same_file(tmp_path):
    p = write(tmp_path, single_model())
    dm.apply_to_nam(p, {"Ch3Gain": "Gain"}, {"Ch3Gain": 1})
    first = p.read_bytes()
    dm.apply_to_nam(p, {"Ch3Gain": "Gain"}, {"Ch3Gain": 1})
    assert p.read_bytes() == first


# --- refusals -----------------------------------------------------------------------------------

def test_an_unknown_control_is_refused_and_names_the_controls(tmp_path):
    p = write(tmp_path, single_model())
    with pytest.raises(dm.DisplayMetadataError, match="`Ch3Drive` is not a control"):
        dm.apply_to_nam(p, {"Ch3Drive": "Drive"}, {})
    assert "title" not in p.read_text()          # refused before anything was written


@pytest.mark.parametrize("titles, message", [
    ({"Ch3Gain": {"es": "Ganancia"}}, "no `en` entry"),
    ({"Ch3Gain": "  "}, "is empty"),
    ({"Ch3Gain": 3}, "must be a string or a table"),
    ({"Ch3Gain": {"en": "Gain", "es": ""}}, "`es` is empty"),
])
def test_bad_titles_are_refused(titles, message):
    with pytest.raises(dm.DisplayMetadataError, match=message):
        dm.validate_titles(titles)


@pytest.mark.parametrize("order, message", [
    ({"Ch3Gain": 1.5}, "must be an integer"),
    ({"Ch3Gain": True}, "must be an integer"),
    ({"Ch3Gain": 1, "Ch3Treble": 1}, "given to both"),
])
def test_bad_display_orders_are_refused(order, message):
    with pytest.raises(dm.DisplayMetadataError, match=message):
        dm.validate_display_order(order)


def test_a_file_with_no_parameter_list_is_refused(tmp_path):
    p = write(tmp_path, {"version": "0.7.0", "architecture": "WaveNet", "config": {}})
    with pytest.raises(dm.DisplayMetadataError, match="no parametric parameter list"):
        dm.apply_to_nam(p, {"Ch3Gain": "Gain"}, {})


# --- which files ------------------------------------------------------------------------------

def test_a_run_writes_its_output_and_variants_only(tmp_path):
    for n in ("run.param.nam", "run.best_full.param.nam", "other.param.nam", "run.log"):
        (tmp_path / n).write_text("{}")
    names = [p.name for p in dm.nams_for_output(tmp_path / "run.param.nam")]
    assert names == ["run.best_full.param.nam", "run.param.nam"]


# --- config and run_pipeline ------------------------------------------------------------------

def test_the_config_tables_are_read(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[titles]\nCh3Gain = "Gain"\nCh3Treble = { en = "Treble", es = "Agudos" }\n'
                   '[display-order]\nCh3Gain = 2\nCh3Treble = 1\n')
    c = pipeline_config.load(cfg)
    assert c.titles["Ch3Treble"] == {"en": "Treble", "es": "Agudos"}
    assert c.display_order == {"Ch3Gain": 2, "Ch3Treble": 1}


def test_a_misspelt_table_names_the_nearest_one(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[title]\nCh3Gain = "Gain"\n')
    with pytest.raises(pipeline_config.ConfigError, match=r"did you mean \[titles\]"):
        pipeline_config.load(cfg)


def test_a_bad_display_order_is_refused_before_training(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[display-order]\nCh3Gain = 1\nCh3Treble = 1\n')
    with pytest.raises(dm.DisplayMetadataError, match="given to both"):
        rp._check_display_metadata(cfg)
