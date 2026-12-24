"""train_report.py: the lines that must be read before a training run is called done."""
import sys

import pytest

import train_report
from train_report import build, parse_log, per_combo, verdict

GOOD = """\
[05:43:30] plateau rule: stop when the best ESR gains < 2.50% over 96 epochs, armed from epoch 400 once lr <= 20% of its start
[05:43:30] CMD: /x/pnam-train --dataset /d --checkpoint-dir {ckpt} --epochs 800
[05:43:30] WARNING: outputs 0 and 18 are identical -- dataset may be invalid
[07:56:28]   [ 643/800]  train=0.034482  val_loss=0.056575  ESR[w4=0.052902]  lr=7.29e-06  (2.22h, 0.110 s/step)
[07:56:41]   [ 645/800]  train=0.035815  val_loss=0.056433  ESR[w4=0.052785*]  lr=7.21e-06  (2.22h, 0.110 s/step)
[07:56:54] [stop] plateau: best ESR 0.052357 gained 2.39% over the last 96 epochs (< 2.50%) at lr 7.21e-06.
[07:56:54] Guard summary: rollbacks 10/10 (none left); steps skipped 0; pinned failing crops 32
[07:56:54] Best validation ESR by tier: w4 0.052357
[07:56:54] Export gate: per-combination ESR of the last 8 best(s), pass = none above 20x the median ...
[07:57:29]   best of epoch 635: median ESR 0.02321, max 0.0597, 0 combination(s) beyond the gate -> PASS
[07:57:29]   Exporting the epoch-635 best (passes the gate)
[07:58:05] w4 tier, 360 combinations
[07:58:05]   worst:  {{'Gain': 1.0, 'Tone': 1.0, 'esr': 0.0597}}
[07:58:05]   mean=0.026785  median=0.023208  std=0.010605
[07:58:05] Runaway scan at the training peak (3 V):
[07:58:09]   all tiers clean -- no anomalous windows
[07:58:09] FiLM-runaway scan at the training peak (3 V): clean.
recorded klon-centaur_x: best 0.05235748 at epoch 635 (645 epochs)
"""
FLAGGED_SCAN = """\
[07:58:09] Runaway scan at 1.5x the training peak (4.5 V):
[07:58:13]     FLAGGED (4 windows > 8.0x median AND > 3.0V):
[07:58:13]       peak=     4.982  corner=Gain=0.55,Tone=0.1  t=35-40s
[07:58:13]   4 total flagged window(s) across 1 tier(s): w4
"""
BAD_GATE = GOOD.replace("0 combination(s) beyond the gate -> PASS", "3 combination(s) beyond the gate -> fail").replace(
    "Exporting the epoch-635 best (passes the gate)",
    "WARNING: no recent best passes the export gate; exporting the epoch-635 best, which has the fewest (3) combinations beyond it")


def test_parses_the_run_summary():
    r = parse_log(GOOD.format(ckpt="/c"))
    assert (r["epochs"], r["epoch_limit"], r["hours"]) == (645, 800, 2.22)
    assert r["last"]["esr"] == "w4=0.052785" and r["stop"].startswith("plateau: best ESR 0.052357")
    assert r["gate_rows"] == [{"epoch": 635, "median": 0.02321, "max": 0.0597, "beyond": 0, "pass": True}]
    assert r["gate_export"] == 635 and r["recorded"]["epoch"] == 635 and r["identical"] == 1
    assert r["tiers"][0]["median"] == pytest.approx(0.023208) and r["checkpoint_dir"] == "/c"
    assert r["scans"][0]["where"] == "the training peak (3 V)" and r["scans"][0]["clean"] is True


def test_a_clean_run_is_ok():
    assert verdict(parse_log(GOOD.format(ckpt="/c")))[0] == "OK"


def test_a_missing_export_gate_holds():
    text = "\n".join(l for l in GOOD.splitlines() if "Export gate" not in l and "best of epoch" not in l and "Exporting" not in l)
    label, why = verdict(parse_log(text))
    assert label == "HOLD" and "no export-gate lines" in why[0]
    assert verdict(parse_log(text), expect_gate=False)[0] == "OK"


def test_a_failed_export_gate_holds_and_says_how_many():
    label, why = verdict(parse_log(BAD_GATE.format(ckpt="/c")))
    assert label == "HOLD" and "3 combination(s) beyond it" in " ".join(why)


def test_a_knob_that_does_nothing_holds():
    text = GOOD.format(ckpt="/c") + "WARNING:   [w4] Tone: output doesn't change with this param (max_diff=0.00e+00) -- model may be ignoring knobs\n"
    label, why = verdict(parse_log(text))
    assert label == "HOLD" and "Tone" in " ".join(why)


def test_flagged_scans_review_but_do_not_hold():
    r = parse_log(GOOD.format(ckpt="/c") + FLAGGED_SCAN)
    label, why = verdict(r)
    assert label == "REVIEW" and "4 flagged" in why[0] and "4.982" in why[0]
    assert "peak 4.982 at Gain=0.55,Tone=0.1" in train_report.format_report(r)


def test_the_export_gate_is_printed_before_the_run_details():
    text = train_report.format_report(parse_log(GOOD.format(ckpt="/c")))
    assert text.index("Export gate") < text.index("Run\n") < text.index("Per-combination")


def test_per_combo_groups_repeated_corners_and_ranks_the_worst(tmp_path):
    f = tmp_path / "per_combo_esr_w4.csv"
    f.write_text("Gain,Tone,esr\n" + "1.0,1.0,0.06\n" * 3 + "0.5,0.5,0.01\n0.2,0.9,0.03\n")
    pc = per_combo(f, top=2)
    assert pc["n"] == 5 and pc["max"] == 0.06 and pc["median"] == 0.06
    assert pc["worst"][0] == ({"Gain": 1.0, "Tone": 1.0}, 3, 0.06) and len(pc["worst"]) == 2


def test_build_reads_the_checkpoint_dir_from_the_log(tmp_path):
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "per_combo_esr_w4.csv").write_text("Gain,esr\n0.1,0.02\n1.0,0.05\n")
    log = tmp_path / "t.log"
    log.write_text(GOOD.format(ckpt=ck))
    text, label = build(log)
    assert label == "OK" and "per_combo_esr_w4.csv" in text and "0.05  x1  Gain=1" in text


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    log = tmp_path / "t.log"
    for body, code in ((GOOD.format(ckpt="/c"), 0), (GOOD.format(ckpt="/c") + FLAGGED_SCAN, 1), (BAD_GATE.format(ckpt="/c"), 2)):
        log.write_text(body)
        monkeypatch.setattr(sys, "argv", ["train_report.py", str(log)])
        with pytest.raises(SystemExit) as e:
            train_report.main()
        assert e.value.code == code
    assert "TRAIN REPORT" in capsys.readouterr().out


def test_only_the_last_run_in_an_appended_log_is_reported(tmp_path):
    old = BAD_GATE.format(ckpt=tmp_path / "none")
    log = tmp_path / "pipeline.log"
    log.write_text(old + "\n" + GOOD.format(ckpt=tmp_path / "none"))
    text, label = build(log)
    assert label == "OK" and "FAIL" not in text
    log.write_text(GOOD.format(ckpt=tmp_path / "none") + "\n" + old)
    assert build(log)[1] == "HOLD"


def test_a_scan_that_produced_no_result_is_a_review_not_ok(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("\n".join([
        "[10:00:00] CMD: /x/pnam-train --dataset /d --output /o",
        "[10:00:01] Runaway scan at the training peak (0.3 V):",
        "[10:00:02] Traceback (most recent call last):",
        "[10:00:02] soundfile.LibsndfileError: Error opening 'reference.wav'",
    ]))
    r = parse_log(log.read_text())
    label, why = verdict(r, expect_gate=False)
    assert label == "REVIEW" and any("crashed" in w for w in why)


def test_a_scan_still_running_is_reported_as_not_finished_not_as_a_crash():
    r = parse_log("\n".join(["[10:00:01] Runaway scan at 1.5x the training peak (4.5 V):", "[10:00:09]     73/736 corner-batches done"]))
    label, why = verdict(r, expect_gate=False)
    assert label == "REVIEW" and any("still running" in w for w in why) and not any("crashed" in w for w in why)


def test_a_torch_trainer_log_without_export_gate_lines_is_not_held():
    # param_train.py has no export gate; run_pipeline passes expect_gate=False for --trainer torch
    r = train_report.parse_log("[1/1] val ESR 0.01\nTraining finished\n")
    assert train_report.verdict(r, expect_gate=True)[0] == "HOLD"
    assert train_report.verdict(r, expect_gate=False)[0] == "OK"
