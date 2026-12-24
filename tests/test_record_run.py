"""record_run.py: one row per run, upserted by run_id, derived from the run's own files."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import record_run as rr


def _run(tmp_path, esr):
    ck = tmp_path / "ckpt"
    ck.mkdir()
    with open(ck / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "val_loss", "val_esr_w8", "lr", "elapsed_s"])
        for i, e in enumerate(esr, 1):
            w.writerow([i, 0.1, 0.1, e, 1e-3 * 0.99 ** i, i * 10.0])
    with open(ck / "per_combo_esr_w8.csv", "w") as fh:
        fh.write("Gain,esr\n0.1,0.02\n0.5,0.03\n1.0,5.0\n")
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "config.json").write_text(json.dumps({
        "circuit": "Test Amp", "knobs": ["Gain", "Tone"], "fixed_params": "Channel=2", "combination_count": 7,
        "oversample": 3, "backend": "acm", "input": {"recipe": {"chirp_levels": [0.1, 0.4]}}}))
    log = tmp_path / "p.log"
    log.write_text("[1] trainer: cpu (pnam-train /x/pnam-trainer-ebe80a7/build/pnam-train)\n"
                   "  [ 5/9]  train=0.1  (0.01h, 0.055 s/step)\ndevice: Test GPU\n"
                   "3 total flagged window(s) across 1 tier(s): w8\n")
    return ck, ds, log


def test_row_fields(tmp_path):
    esr = [1.0, 0.5, 0.2, 0.1, 0.05, 0.0505, 0.0502, 0.0501]
    ck, ds, log = _run(tmp_path, esr)
    row, curve = rr.build_row(ck, ds, log, run_id="r1")
    assert row["best_esr"] == 0.05 and row["best_epoch"] == 5
    assert row["ep_to_10pct"] == 5 and row["combos"] == 7 and row["n_knobs"] == 2
    assert row["input_peak_v"] == 0.4 and row["trainer_rev"] == "ebe80a7"
    assert row["hardware"] == "Test GPU" and row["sec_per_step"] == 0.055 and row["runaway_flagged"] == 3
    assert row["combo_max_esr"] == 5.0 and row["combo_median_esr"] == 0.03
    assert curve[0] == [1, 1.0] and [5, 0.05] in curve
    assert "/x/" not in json.dumps(row)    # no paths recorded


def test_upsert_replaces_same_run(tmp_path):
    ck, ds, log = _run(tmp_path, [0.5, 0.4, 0.3, 0.2])
    out = tmp_path / "log"
    for _ in range(2):
        row, curve = rr.build_row(ck, ds, log, run_id="same")
        rr.upsert(row, curve, out)
    rows = list(csv.DictReader(open(out / "runs.csv")))
    assert len(rows) == 1 and rows[0]["run_id"] == "same"
    assert (out / "curves" / "same.json").exists()


def test_a_run_resumed_on_another_day_replaces_its_row_instead_of_duplicating_it(tmp_path):
    import csv
    import record_run as rr
    base = {c: "" for c in rr.COLUMNS}
    a = {**base, "run_id": "dumble_2026-12-22_ab12cd", "date": "2026-12-22", "circuit": "dumble", "best_esr": "0.02"}
    b = {**base, "run_id": "dumble_2026-12-23_ab12cd", "date": "2026-12-23", "circuit": "dumble", "best_esr": "0.01"}
    other = {**base, "run_id": "dumble_2026-12-23_ffffff", "date": "2026-12-23", "circuit": "dumble"}
    for r in (a, other, b):
        rr.upsert(r, [], log_dir=tmp_path)
    ids = [r["run_id"] for r in csv.DictReader(open(tmp_path / "runs.csv"))]
    assert ids == ["dumble_2026-12-23_ab12cd", "dumble_2026-12-23_ffffff"]          # one row per checkpoint dir; a different dir stays


def test_concurrent_upserts_lose_no_row_and_leave_a_whole_file(tmp_path):
    import csv
    import threading
    import record_run as rr
    base = {c: "" for c in rr.COLUMNS}
    errs = []

    def go(i):
        try:
            rr.upsert({**base, "run_id": f"c{i}_2026-12-24_{i:06x}", "date": "2026-12-24", "circuit": f"c{i}"}, [], log_dir=tmp_path)
        except Exception as e:      # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=go, args=(i,)) for i in range(12)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs
    assert len(list(csv.DictReader(open(tmp_path / "runs.csv")))) == 12


def test_the_exported_epoch_is_read_from_the_export_gate_line():
    import record_run as rr
    assert rr.log_facts("blah\n  Exporting the epoch-521 best (passes the gate)\n")["exported_epoch"] == 521
    assert "exported_epoch" not in rr.log_facts("no gate here")
