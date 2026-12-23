"""job.py: named background jobs that can be waited for and stopped as a whole process tree."""
import os
import signal
import subprocess
import sys
import time

import pytest

import job


def _run(d, *a):
    return job.main(["--dir", str(d), *a])


def test_a_finished_job_leaves_its_exit_code_and_log(tmp_path, capsys):
    assert _run(tmp_path, "start", "ok", "--", sys.executable, "-c", "print('hello'); raise SystemExit(3)") == 0
    assert job.wait(tmp_path, "ok", timeout=20, poll=0.05) == 3
    assert (tmp_path / "ok.done").read_text().splitlines()[0] == "exit 3"
    assert "hello" in (tmp_path / "ok.log").read_text()
    capsys.readouterr()
    assert _run(tmp_path, "status", "ok") == 0
    assert "exit 3" in capsys.readouterr().out


def test_wait_exit_code_is_the_jobs_and_124_on_timeout(tmp_path):
    _run(tmp_path, "start", "slow", "--", sys.executable, "-c", "import time; time.sleep(30)")
    try:
        assert job.wait(tmp_path, "slow", timeout=0.3, poll=0.05) == 124
    finally:
        job.stop(tmp_path, "slow", grace=3)
    assert job.wait(tmp_path, "missing", timeout=1) == 125


def test_stop_kills_the_whole_process_tree_and_still_writes_the_marker(tmp_path):
    # a shell with two background children: the generator-with-workers shape
    _run(tmp_path, "start", "tree", "--", "sh", "-c", "sleep 60 & sleep 60 & wait")
    meta = job._read_meta(tmp_path, "tree")
    pgid = meta["pgid"]
    time.sleep(0.3)
    assert job._group_alive(pgid)
    ok, msg = job.stop(tmp_path, "tree", grace=5)
    assert ok, msg
    assert not job._group_alive(pgid)
    for _ in range(100):
        if (tmp_path / "tree.done").exists():
            break
        time.sleep(0.05)
    lines = (tmp_path / "tree.done").read_text().splitlines()
    assert lines[0] == "exit 143" and "stopped by job.py stop" in lines[1]


def test_stop_escalates_to_sigkill_when_sigterm_is_ignored(tmp_path):
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    _run(tmp_path, "start", "stubborn", "--", sys.executable, "-c", code)
    time.sleep(0.4)
    ok, msg = job.stop(tmp_path, "stubborn", grace=0.5)
    assert ok and "needed SIGKILL" in msg


def test_starting_a_running_job_is_refused_and_a_finished_one_can_restart(tmp_path):
    _run(tmp_path, "start", "j", "--", sys.executable, "-c", "import time; time.sleep(30)")
    try:
        with pytest.raises(SystemExit):
            _run(tmp_path, "start", "j", "--", "true")
    finally:
        job.stop(tmp_path, "j", grace=3)
    job.wait(tmp_path, "j", timeout=10, poll=0.05)
    _run(tmp_path, "start", "j", "--", "true")
    assert job.wait(tmp_path, "j", timeout=10, poll=0.05) == 0


def test_on_done_runs_with_the_exit_code_in_its_environment(tmp_path):
    marker = tmp_path / "notified"
    _run(tmp_path, "start", "n", "--on-done", f'echo "$JOB_NAME $JOB_EXIT" > {marker}', "--", "sh", "-c", "exit 7")
    job.wait(tmp_path, "n", timeout=10, poll=0.05)
    for _ in range(100):
        if marker.exists():
            break
        time.sleep(0.05)
    assert marker.read_text().strip() == "n 7"


def test_a_job_whose_supervisor_died_is_lost_not_running(tmp_path):
    _run(tmp_path, "start", "orph", "--", sys.executable, "-c", "import time; time.sleep(30)")
    meta = job._read_meta(tmp_path, "orph")
    os.kill(meta["supervisor"], signal.SIGKILL)
    for _ in range(100):
        if job.state(tmp_path, "orph")[0] == "lost":
            break
        time.sleep(0.05)
    assert job.state(tmp_path, "orph")[0] == "lost"
    assert job.wait(tmp_path, "orph", timeout=1) == 125
    os.killpg(meta["pgid"], signal.SIGKILL)


def test_a_command_that_cannot_start_reports_exit_127(tmp_path):
    _run(tmp_path, "start", "bad", "--", "/no/such/binary")
    assert job.wait(tmp_path, "bad", timeout=10, poll=0.05) == 127


def test_list_and_unknown_status(tmp_path, capsys):
    assert _run(tmp_path, "status", "ghost") == 1
    _run(tmp_path, "start", "a", "--", "true")
    job.wait(tmp_path, "a", timeout=10, poll=0.05)
    capsys.readouterr()
    _run(tmp_path, "list")
    assert "a" in capsys.readouterr().out
