#!/usr/bin/env python3
"""Run a long command as a named background job: start it, see how it is doing, wait for it, stop the WHOLE process tree.

    python job.py start joyo-train --cwd ~/work/pnam -- python run_pipeline.py --config c.toml ...
    python job.py status joyo-train           # running / exit 0 / exit 2 / lost, elapsed, the last log lines
    python job.py wait joyo-train             # blocks; exits with the job's own exit code (124 on --timeout)
    python job.py stop joyo-train             # SIGTERM to the job's process group, SIGKILL after --grace, then checks none are left
    python job.py list

WHY THIS EXISTS (2026-12-23). Every long job this session was launched by a hand-written go.sh that wrote its own `X.done` marker, and
stopped by hunting PIDs with `ps | grep`: stopping the Fuzz Face run took three passes (the run_pipeline, its generator and ten acm_run
workers each needed killing, one SIGTERM was ignored), and a wrapper shell that dies with its group never writes the marker. The
contract here is the one those scripts already used, kept simple:

  <dir>/<name>.log    the command's stdout and stderr
  <dir>/<name>.json   the command, cwd, host, start time and the pids
  <dir>/<name>.done   written when the job ends: first line `exit N` (a signal death is 128+signal, as in a shell), second line
                      says when it was stopped by `job.py stop`. Absent while it runs.

The command runs in its own session under a small supervisor process that is NOT in the job's process group, so stopping the group
cannot stop the supervisor from writing the marker. `stop` signals the group, so the job's children (a generator's render workers)
go with it, then verifies the group is empty. A job whose supervisor died without writing a marker (the machine rebooted) reports
`lost`. `--on-done CMD` runs CMD in a shell when the job ends, with JOB_NAME, JOB_EXIT and JOB_LOG in its environment.

The state directory is --dir, else $PNAM_JOB_DIR, else ~/.cache/parametric-nam/jobs. Over ssh, run it with python3 directly (the
remote shell may be zsh; this script has no shell quoting of its own): ssh HOST 'python3 ~/work/parametric-nam/job.py wait NAME'.
POSIX only (Linux and macOS).
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_DIR = Path(os.environ.get("PNAM_JOB_DIR", "~/.cache/parametric-nam/jobs")).expanduser()


def _paths(d, name):
    d = Path(d).expanduser()
    return d / f"{name}.json", d / f"{name}.log", d / f"{name}.done"


def _alive(pid):
    """True when `pid` exists and is not a zombie (a killed child its parent has not reaped still answers kill -0)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    stat = r.stdout.strip()
    return bool(stat) and not stat.startswith("Z")      # empty: the process went away between kill -0 and ps


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_meta(d, name):
    j, _, _ = _paths(d, name)
    try:
        return json.loads(j.read_text())
    except (OSError, ValueError):
        return None


def state(d, name):
    """('running'|'done'|'lost'|'unknown', info). done's info is the marker's text."""
    meta = _read_meta(d, name)
    _, _, done = _paths(d, name)
    if done.exists():
        return "done", done.read_text().strip()
    if meta is None:
        return "unknown", "no such job"
    if _alive(meta.get("supervisor", -1)):
        return "running", ""
    return "lost", "the supervisor is gone and left no marker (reboot or kill -9)"


def start(d, name, cmd, cwd=None, on_done=None):
    d = Path(d).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    st, _ = state(d, name)
    if st == "running":
        raise SystemExit(f"job {name!r} is already running (job.py status {name})")
    j, log, done = _paths(d, name)
    for f in (done, j):
        f.unlink(missing_ok=True)
    sup = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_supervise", str(d), name, json.dumps(cmd),
                            str(Path(cwd).expanduser()) if cwd else "", on_done or ""],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(100):                         # the supervisor writes the .json once the child is up
        if j.exists():
            break
        time.sleep(0.05)
    return sup.pid


def _supervise(d, name, cmd_json, cwd, on_done):
    d = Path(d)
    j, log, done = _paths(d, name)
    cmd = json.loads(cmd_json)
    started = time.time()
    with open(log, "ab") as lf:
        try:
            child = subprocess.Popen(cmd, cwd=cwd or None, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        except OSError as e:
            done.write_text(f"exit 127\ncould not start: {e}\n")
            return
        j.write_text(json.dumps({"name": name, "cmd": cmd, "cwd": cwd or os.getcwd(), "host": socket.gethostname(),
                                 "started": started, "supervisor": os.getpid(), "pid": child.pid, "pgid": child.pid}))
        rc = child.wait()
    code = 128 - rc if rc < 0 else rc            # Popen reports a signal death as -N
    stopped = (d / f"{name}.stopping").exists()
    done.write_text(f"exit {code}\n" + ("stopped by job.py stop\n" if stopped else ""))
    (d / f"{name}.stopping").unlink(missing_ok=True)
    if on_done:
        env = dict(os.environ, JOB_NAME=name, JOB_EXIT=str(code), JOB_LOG=str(log))
        subprocess.run(on_done, shell=True, env=env)


def tail(path, n):
    try:
        return path.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def stop(d, name, grace=10.0):
    """SIGTERM the job's process group, SIGKILL it after `grace` s, and verify nothing is left. Returns (ok, message)."""
    meta = _read_meta(d, name)
    st, _ = state(d, name)
    if meta is None or st != "running":
        return True, f"job {name!r} is not running ({st})"
    pgid = meta["pgid"]
    (Path(d).expanduser() / f"{name}.stopping").write_text("1")
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    end = time.time() + grace
    while time.time() < end and _group_alive(pgid):
        time.sleep(0.1)
    killed = False
    if _group_alive(pgid):
        killed = True
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for _ in range(50):
            if not _group_alive(pgid):
                break
            time.sleep(0.1)
    if _group_alive(pgid):
        return False, f"process group {pgid} still has members after SIGKILL"
    return True, f"stopped job {name!r} (group {pgid} empty" + (", needed SIGKILL)" if killed else ")")


def wait(d, name, timeout=None, poll=1.0):
    """Block until the job is done. Returns its exit code, 124 on timeout, 125 if it was lost or never existed."""
    end = None if timeout is None else time.time() + timeout
    while True:
        st, info = state(d, name)
        if st == "done":
            first = info.splitlines()[0] if info else "exit 125"
            try:
                return int(first.split()[1])
            except (IndexError, ValueError):
                return 125
        if st in ("lost", "unknown"):
            return 125
        if end is not None and time.time() >= end:
            return 124
        time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="state directory (default $PNAM_JOB_DIR or ~/.cache/parametric-nam/jobs)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start", help="start NAME running CMD in the background (CMD after --)")
    p.add_argument("name")
    p.add_argument("--cwd")
    p.add_argument("--on-done", help="shell command run when the job ends (JOB_NAME, JOB_EXIT, JOB_LOG in its environment)")
    p = sub.add_parser("status")
    p.add_argument("name")
    p.add_argument("--tail", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("wait")
    p.add_argument("name")
    p.add_argument("--timeout", type=float)
    p.add_argument("--poll", type=float, default=1.0)
    p = sub.add_parser("stop")
    p.add_argument("name")
    p.add_argument("--grace", type=float, default=10.0)
    sub.add_parser("list")
    p = sub.add_parser("_supervise")
    for a in ("dir_", "name", "cmd_json", "cwd", "on_done"):
        p.add_argument(a)
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:                       # everything after the first -- is the command, untouched (argparse would eat its options)
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    args = ap.parse_args(argv)
    d = Path(args.dir).expanduser()

    if args.cmd == "_supervise":
        _supervise(args.dir_, args.name, args.cmd_json, args.cwd, args.on_done)
        return 0
    if args.cmd == "start":
        if not rest:
            ap.error("start needs a command after --")
        start(d, args.name, rest, args.cwd, args.on_done)
        print(f"started {args.name}  (log {_paths(d, args.name)[1]})")
        return 0
    if args.cmd == "status":
        st, info = state(d, args.name)
        meta = _read_meta(d, args.name) or {}
        elapsed = None
        if meta.get("started"):
            _, _, done = _paths(d, args.name)
            elapsed = (done.stat().st_mtime if st == "done" else time.time()) - meta["started"]
        lines = tail(_paths(d, args.name)[1], args.tail)
        if args.json:
            print(json.dumps({"name": args.name, "state": st, "info": info, "elapsed_s": elapsed, "pid": meta.get("pgid"), "tail": lines}))
        else:
            label = info.splitlines()[0] if st == "done" and info else st
            print(f"{args.name}: {label}" + (f"  ({elapsed / 60:.1f} min)" if elapsed is not None else "") +
                  (f"  pid {meta.get('pgid')}" if st == "running" else ""))
            if st in ("lost", "unknown"):
                print(f"  {info}")
            for ln in lines:
                print(f"  | {ln[:200]}")
        return 0 if st in ("running", "done") else 1
    if args.cmd == "wait":
        rc = wait(d, args.name, args.timeout, args.poll)
        st, info = state(d, args.name)
        print(f"{args.name}: {info.splitlines()[0] if st == 'done' and info else st}")
        return rc
    if args.cmd == "stop":
        ok, msg = stop(d, args.name, args.grace)
        print(msg)
        return 0 if ok else 1
    if args.cmd == "list":
        for j in sorted(d.glob("*.json")):
            name = j.stem
            st, info = state(d, name)
            print(f"{name:30s} {info.splitlines()[0] if st == 'done' and info else st}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
