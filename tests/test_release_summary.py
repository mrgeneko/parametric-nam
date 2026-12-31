import release_summary as rs


def test_summary_of_a_full_release(tmp_path):
    (tmp_path / "dataset_params.csv").write_text("idx,Gain,ok\n0,0.1,1\n1,0.5,1\n2,1.0,0\n")
    (tmp_path / "per_combo_esr_w8.csv").write_text("Gain,Tone,esr\n0.1,0.5,0.01\n0.5,0.5,0.03\n1.0,0.2,0.05\n")
    (tmp_path / "CHECKS.md").write_text("# Post-training checks\n\n## Gates\n\n| Gate | Result |\n|---|---|\n| strict | PASS |\n\n"
                                        "strict:\n```\nclean\n```\n\n## Against the circuit\n\n8 knob settings.\n")
    text = rs.write(tmp_path).read_text()
    assert "Knob settings trained on: 2" in text            # the row that failed to render does not count
    assert "| 8 | 3 | 0.0100 | 0.0300 | 0.0300 | 0.0460 | 0.0500 |" in text
    assert "best at: Gain=0.1, Tone=0.5" in text and "worst at: Gain=1, Tone=0.2" in text
    assert "| strict | PASS |" in text
    assert "strict:\n- clean" in text                        # the gate's own lines (the worst raw peak is among them)
    assert "8 knob settings." in text


def test_what_is_missing_is_said(tmp_path):
    text = rs.summary(tmp_path)
    assert "Knob settings trained on: not recorded" in text
    assert "Per-setting error: not recorded." in text and "Gates: not recorded." in text
