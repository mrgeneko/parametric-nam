"""Dataset-generation fixes from the 2026-12-24 review: render ordering past 10,000 combinations, a killed renderer's temp file, merge
precedence of a failed row, a short dataset, an orphan the repair could not regenerate, and a shared factor between --chunks and an axis."""
import csv
import json

import numpy as np
import pytest

import distribute_pull as dp
import gen_dataset_from_schx as gen


def _touch_npy(root, idx, n=4):
    p = gen.sig_path(root, idx)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.zeros(n, dtype=np.float32))
    return p


def test_sig_files_are_in_index_order_past_10000_not_path_order(tmp_path):
    for i in (99, 100, 1100, 10000, 10001, 2):
        _touch_npy(tmp_path, i)
    assert [int(p.stem) for p in gen.sig_files(tmp_path)] == [2, 99, 100, 1100, 10000, 10001]
    # the old sorted(rglob) order put sig/100/... (idx 10000) before sig/11/... (idx 1100)
    assert [int(p.stem) for p in sorted((tmp_path / "sig").rglob("*.npy"))] != [2, 99, 100, 1100, 10000, 10001]


def test_a_killed_renderers_temp_file_is_not_a_render_and_does_not_crash_the_listing(tmp_path):
    _touch_npy(tmp_path, 5)
    tmp = gen.sig_path(tmp_path, 6).with_name("000006.tmp123_456.npy")
    tmp.write_bytes(b"partial")
    assert [int(p.stem) for p in gen.sig_files(tmp_path)] == [5]
    assert gen.sig_files(tmp_path / "nothing") == []


def test_merge_params_never_lets_a_failed_row_replace_a_success(tmp_path):
    hdr = ["idx", "ok", "error"]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for f, rows in ((a, [(7, 0, "timeout")]), (b, [(7, 1, "")])):
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    for order in ([a, b], [b, a]):
        out = tmp_path / "merged.csv"
        n, idx = dp.merge_params(order, out)
        rows = list(csv.DictReader(open(out)))
        assert n == 1 and idx == [7] and rows[0]["ok"] == "1", order


def test_a_chunk_count_that_shares_a_factor_with_an_axis_is_flagged(capsys):
    dp._warn_chunk_aliasing(["--range", "Tone=0.1,0.4,0.7,1.0"], 6)      # 6 and 4 share 2: every shard sees 2 of 4 values
    assert "aliasing" in capsys.readouterr().out
    dp._warn_chunk_aliasing(["--range", "Tone=0.1,0.4,0.7,1.0"], 7)
    assert capsys.readouterr().out == ""


def test_repair_sets_an_orphan_render_aside_so_the_renderer_regenerates_it(tmp_path, monkeypatch):
    orphan = _touch_npy(tmp_path, 3)
    (tmp_path / "config.json").write_text(json.dumps({"combination_count": 10}))
    seen = {}

    def fake_run(cmd, **kw):
        seen["orphan_present"] = orphan.exists()           # the renderer skips an index whose .npy exists
        class R: returncode = 0; stderr = ""; stdout = ""
        return R()
    monkeypatch.setattr(dp, "gen_args_from_config", lambda *a, **k: [])
    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    ok = dp._repair_missing(tmp_path, "c.toml", [], [3], tmp_path)
    assert ok == [3] and seen["orphan_present"] is False
    assert (orphan.with_name(orphan.name + ".orphan")).exists()      # kept, not deleted


def _dataset(tmp_path, n_npy, n_rows, claimed):
    knobs = ["Gain"]
    with open(tmp_path / "params.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(gen._params_header(knobs))
        for i in range(n_rows):
            row = {"idx": i, "Gain": 0.1 * i, "ok": 1, "peak": 0.5, "rms": 0.1}
            w.writerow([row.get(h, "") for h in gen._params_header(knobs)])
    for i in range(n_npy):
        _touch_npy(tmp_path, i)
        np.save(str(gen.sig_path(tmp_path, i)), np.full(4, float(i + 1), dtype=np.float32))   # distinct audio per row
    (tmp_path / "config.json").write_text(json.dumps({"combination_count": claimed}))


def test_combine_refuses_a_dataset_shorter_than_the_grid_it_claims(tmp_path):
    _dataset(tmp_path, n_npy=3, n_rows=3, claimed=5)      # every row and file agree, but two combinations were never rendered
    with pytest.raises(SystemExit, match="short"):
        gen.combine(tmp_path)


def test_combine_still_accepts_a_complete_dataset(tmp_path):
    _dataset(tmp_path, n_npy=3, n_rows=3, claimed=3)
    gen.combine(tmp_path)
    assert (tmp_path / "outputs.npy").exists()


def test_a_small_edge_budget_gets_a_spread_of_corners_not_the_first_in_product_order():
    knobs = ["A", "B", "C", "D"]
    bounds = {k: (0.0, 1.0) for k in knobs}
    combos = gen.random_combinations(knobs, 40, seed=3, bounds=bounds, anchors=False, edge_fraction=0.15)   # 6 edge points of 16 corners
    corners = [c for c in combos if all(v in (0.0, 1.0) for v in c.values())]
    assert len(corners) == 6
    # product order would give 0000, 0001, 0010, 0011, 0100, 0101: A never high, the first knob frozen low
    assert any(c["A"] == 1.0 for c in corners)


def test_combine_refuses_identical_rows_and_deletes_nothing(tmp_path):
    # two combinations with different knobs but bit-identical audio: the renders are wrong; combine must stop before writing or deleting
    _dataset(tmp_path, n_npy=3, n_rows=3, claimed=3)
    a = np.full(4, 0.25, dtype=np.float32)
    np.save(str(gen.sig_path(tmp_path, 0)), a)
    np.save(str(gen.sig_path(tmp_path, 2)), a)          # same audio as row 0
    with pytest.raises(SystemExit, match="bit-identical"):
        gen.combine(tmp_path)
    assert gen.sig_path(tmp_path, 0).exists() and gen.sig_path(tmp_path, 2).exists()   # sources kept
    assert not (tmp_path / "outputs.npy").exists()
