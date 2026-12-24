#!/usr/bin/env python3
"""Record what a training run did, so training defaults can be set from evidence.

One row per run goes into docs/run-log/runs.csv (upserted by run_id) and the validation-ESR curve (every 10th
epoch plus the best epoch) into docs/run-log/curves/<run_id>.json. A run_summary.json is also written next to the
run's metrics.csv when that directory is writable. Everything is derived from files the run already produced;
nothing is hand-typed. Hostnames and file paths are not recorded (the hardware is a short label).

Live run (run_pipeline.py calls this at the end of every training stage, success or not):
  python record_run.py --checkpoint-dir CKPT [--dataset-dir DS] [--log pipeline.log] [--kind fresh|finetune|resume|probe]
                       [--parent RUN_ID] [--hardware "RX 9070 XT"] [--notes "..."] [--run-id ID]

Backfill from the published models repo (one row per release bundle):
  python record_run.py --backfill-models ~/work/parametric-nam-models

See docs/training-length.md for how the table is meant to be used.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / "docs" / "run-log"
COLUMNS = [
    "run_id", "date", "circuit", "kind", "parent", "status",
    "widths", "n_knobs", "knobs", "fixed", "combos", "dataset_gb", "oversample", "backend",
    "input_peak_v", "onset_v",
    "trainer", "trainer_rev", "device", "precision", "hardware",
    "epochs_planned", "epochs_run", "batch", "steps_per_epoch", "lr0", "lr_gamma", "lr_final", "crop_len",
    "best_esr", "best_epoch", "exported_epoch", "final_esr", "ep_to_10pct", "ep_to_3pct", "tiers_best",
    "sec_per_step", "sec_per_epoch", "total_hours",
    "combo_median_esr", "combo_max_esr", "runaway_flagged", "recipe_json", "notes",
]
CURVE_EVERY = 10


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _tier_rank(label):
    """Order val_esr_* tier labels narrow to wide: lite < w<N> (by N) < full."""
    if label == "lite":
        return -1
    if label == "full":
        return 10 ** 6
    m = re.fullmatch(r"w(\d+)", label)
    return int(m.group(1)) if m else 0


def read_metrics(path):
    """-> (rows, tier_cols) where tier_cols maps tier label -> list of floats (None where missing)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    tiers = {}
    if rows:
        for c in rows[0]:
            m = re.fullmatch(r"val_esr_(\w+)", c)
            if m:
                tiers[m.group(1)] = [_f(r.get(c)) for r in rows]
    return rows, tiers


def esr_stats(rows, tiers):
    """Best/ final / epochs-to-within figures for the widest tier, plus the best of every tier."""
    out = {"epochs_run": len(rows)}
    if not tiers:
        return out, []
    wide = max(tiers, key=_tier_rank)
    v = tiers[wide]
    good = [(i, x) for i, x in enumerate(v) if x is not None]
    if not good:
        return out, []
    bi, best = min(good, key=lambda t: t[1])
    epochs = [_f(r.get("epoch")) or (i + 1) for i, r in enumerate(rows)]

    def first_within(p):
        for i, x in good:
            if x <= best * (1 + p):
                return int(epochs[i])
    out.update(best_esr=best, best_epoch=int(epochs[bi]), final_esr=good[-1][1],
               ep_to_10pct=first_within(0.10), ep_to_3pct=first_within(0.03),
               tiers_best=json.dumps({k: min(x for x in t if x is not None) for k, t in tiers.items()
                                      if any(x is not None for x in t)}))
    lr = [_f(r.get("lr")) for r in rows]
    lr = [x for x in lr if x is not None]
    if lr:
        out["lr0"], out["lr_final"] = lr[0], lr[-1]
    el = [_f(r.get("elapsed_s")) for r in rows]
    el = [x for x in el if x is not None]
    if el and len(rows) > 1:
        out["total_hours"] = round(el[-1] / 3600, 3)
        out["sec_per_epoch"] = round(el[-1] / len(rows), 2)
    curve = [[int(epochs[i]), round(x, 6)] for i, x in good if i % CURVE_EVERY == 0 or i == bi or i == len(rows) - 1]
    return out, curve


def parse_flags(text):
    """--flag value pairs from a command line / reproduce.sh (value-less flags map to True)."""
    flags = {}
    for m in re.finditer(r"(?<![\w-])--([a-z][\w-]*)(?:[ =]+(?!--)([^\s\\]+))?", text):
        flags[m.group(1)] = m.group(2) if m.group(2) is not None else True
    return flags


def dataset_facts(cfg, ds_dir=None, params_csv=None):
    out = {}
    if not cfg:
        return out
    out["circuit"] = cfg.get("circuit")
    knobs = cfg.get("knobs") or []
    out["n_knobs"] = len(knobs)
    out["knobs"] = ",".join(knobs)
    out["fixed"] = cfg.get("fixed_params") or ""
    out["combos"] = cfg.get("combination_count")
    if out["combos"] is None and params_csv and Path(params_csv).exists():
        with open(params_csv) as fh:
            out["combos"] = max(sum(1 for _ in fh) - 1, 0)
    out["oversample"] = cfg.get("oversample")
    out["backend"] = cfg.get("backend")
    if ds_dir and (Path(ds_dir) / "outputs.npy").exists():
        out["dataset_gb"] = round((Path(ds_dir) / "outputs.npy").stat().st_size / 1e9, 2)

    def find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        elif isinstance(d, list):
            for v in d:
                r = find(v, key)
                if r is not None:
                    return r
    levels = find(cfg.get("input"), "chirp_levels")
    if levels:
        out["input_peak_v"] = max(levels)
    onset = find(cfg, "worst_case_onset_v") or find(cfg, "worst_case_onset")
    if onset:
        out["onset_v"] = onset
    return out


def combo_stats(ckpt_dir):
    """Median and max of the per-combination ESR file (esr is the LAST column) for the widest width."""
    files = sorted(Path(ckpt_dir).glob("per_combo_esr_w*.csv"),
                   key=lambda p: int(re.search(r"w(\d+)", p.name).group(1)))
    if not files:
        return {}
    vals = []
    with open(files[-1], newline="") as fh:
        for r in csv.reader(fh):
            x = _f(r[-1]) if r else None
            if x is not None:
                vals.append(x)
    if not vals:
        return {}
    vals.sort()
    return {"combo_median_esr": vals[len(vals) // 2], "combo_max_esr": vals[-1]}


def log_facts(text):
    """Trainer, device, hardware, speed and scan result from a pipeline/training log."""
    out = {}
    m = re.search(r"trainer: (\w+) \(pnam-train ([^)]*)\)", text)
    if m:
        out["trainer"] = "pnam-train"
        rev = re.search(r"(?:pnam-trainer-|trainer-)([0-9a-f]{7,10})", m.group(2))
        if rev:
            out["trainer_rev"] = rev.group(1)
    m = re.search(r"^device: (.+)$", text, re.M)
    if m:
        out["hardware"] = m.group(1).strip()
    m = re.search(r"Device: (\w+), (\d+) threads", text)
    if m:
        out["device"] = m.group(1)
        out.setdefault("hardware", f"{m.group(2)} threads")
    sp = re.findall(r"([0-9.]+) s/step", text)
    if sp:
        out["sec_per_step"] = float(sp[-1])
    fl = re.findall(r"(\d+) total flagged window", text)
    if fl:
        out["runaway_flagged"] = int(fl[-1])
    elif re.search(r"FiLM-runaway scan[^\n]*: clean", text):
        out["runaway_flagged"] = 0
    # best_esr / best_epoch are the minimum over metrics.csv; the model actually exported is the export gate's pick, which can be an earlier
    # epoch (2026-12-24 review). The last "Exporting the epoch-N best" line says which.
    ex = re.findall(r"Exporting the epoch-(\d+) best", text)
    if ex:
        out["exported_epoch"] = int(ex[-1])
    cmd = re.search(r"CMD: \S*pnam-train (.*)", text)
    if cmd:
        out["_flags"] = parse_flags(cmd.group(1))
    return out


def build_row(ckpt_dir, ds_dir=None, log_path=None, cfg_path=None, kind="fresh", parent="", hardware=None,
              notes="", run_id=None, status="finished"):
    ckpt_dir = Path(ckpt_dir)
    rows, tiers = read_metrics(ckpt_dir / "metrics.csv")
    row = {c: "" for c in COLUMNS}
    stats, curve = esr_stats(rows, tiers)
    row.update(stats)
    row.update(combo_stats(ckpt_dir))
    flags = {}
    best = ckpt_dir / "best.ckpt"
    if best.exists():
        try:
            from ckpt_format import cpp_args, read_cpp_header
            flags.update({k: v for k, v in cpp_args(read_cpp_header(best)).items()})
        except Exception:
            pass
    text = Path(log_path).read_text(errors="replace") if log_path and Path(log_path).exists() else ""
    lf = log_facts(text)
    flags = {**{k.replace("-", "_"): v for k, v in lf.pop("_flags", {}).items()}, **flags}
    row.update(lf)
    cfg = None
    for cand in ([Path(ds_dir) / "config.json"] if ds_dir else []):
        if cand.exists():
            cfg = json.loads(cand.read_text())
    row.update({k: v for k, v in dataset_facts(cfg, ds_dir, Path(ds_dir) / "params.csv" if ds_dir else None).items()
                if v is not None})
    g = lambda *ks: next((flags[k] for k in ks if k in flags and flags[k] not in (None, "")), "")
    row.update(epochs_planned=g("epochs"), batch=g("batch_size"), steps_per_epoch=g("steps_per_epoch"),
               lr_gamma=g("lr_gamma"), crop_len=g("crop_len"), precision=g("gpu_precision") or g("amp"),
               widths=g("widths"))
    if not row["device"]:
        row["device"] = g("device")
    if hardware:
        row["hardware"] = hardware
    row.update(kind=kind, parent=parent, status=status, notes=notes)
    row["recipe_json"] = json.dumps({k: v for k, v in sorted(flags.items())}, default=str)
    mt = (ckpt_dir / "metrics.csv").stat().st_mtime
    row["date"] = datetime.fromtimestamp(mt, timezone.utc).strftime("%Y-%m-%d")
    if not row["circuit"]:
        row["circuit"] = ckpt_dir.parent.name
    if not row["widths"]:
        row["widths"] = ",".join(re.sub("^w", "", t) for t in sorted(tiers, key=_tier_rank))
    row["run_id"] = run_id or f"{re.sub(r'[^a-z0-9]+', '-', str(row['circuit']).lower()).strip('-')}_{row['date']}_" + \
        hashlib.sha1(str(ckpt_dir.resolve()).encode()).hexdigest()[:6]
    return row, curve


def same_run(a: str, b: str) -> bool:
    """The same run under two ids: build_row's id is `<circuit>_<date>_<hash of the checkpoint dir>` and the date comes from metrics.csv's
    mtime, so a run stopped on one day and resumed on the next got a second row. The circuit and the hash identify it."""
    if a == b:
        return True
    pat = re.compile(r"(.+)_(\d{4}-\d\d-\d\d)_([0-9a-f]{6})")
    ma, mb = pat.fullmatch(a), pat.fullmatch(b)
    return bool(ma and mb and ma.group(1) == mb.group(1) and ma.group(3) == mb.group(3))


def upsert(row, curve, log_dir=LOG_DIR):
    """Insert or replace the run's row. Two pipelines finishing together (a fleet, an atexit hook) did read-modify-write on the same
    file with no lock and could lose a row or leave a truncated runs.csv: take an exclusive lock for the whole update and replace the
    file atomically."""
    import fcntl
    import os
    log_dir = Path(log_dir)
    (log_dir / "curves").mkdir(parents=True, exist_ok=True)
    path = log_dir / "runs.csv"
    with open(log_dir / ".runs.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        if path.exists():
            with open(path, newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if not same_run(r["run_id"], row["run_id"])]
        rows.append({c: ("" if row.get(c) is None else row.get(c)) for c in COLUMNS})
        rows.sort(key=lambda r: (r["date"], r["run_id"]))
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", restval="")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        (log_dir / "curves" / (re.sub(r"[^\w.-]+", "_", row["run_id"]) + ".json")).write_text(
            json.dumps({"run_id": row["run_id"], "every": CURVE_EVERY, "curve": curve}))


def backfill_models(models, log_dir=LOG_DIR):
    n = 0
    for m in sorted(Path(models).glob("*/*/20*/metrics.csv")):
        b = m.parent
        try:
            cfgp = b / "dataset_config.json"
            cfg = json.loads(cfgp.read_text()) if cfgp.exists() else None
            rows, tiers = read_metrics(m)
            if not tiers or len(rows) < 3:
                continue
            row = {c: "" for c in COLUMNS}
            stats, curve = esr_stats(rows, tiers)
            row.update(stats)
            row.update(combo_stats(b))
            row.update({k: v for k, v in dataset_facts(cfg, None, b / "dataset_params.csv").items() if v is not None})
            flags = {}
            rs = b / "reproduce.sh"
            if rs.exists():
                flags = {k.replace("-", "_"): v for k, v in parse_flags(rs.read_text()).items()}
            man = (b / "MANIFEST.md").read_text(errors="replace") if (b / "MANIFEST.md").exists() else ""
            tr = re.search(r"Training code:\*{0,2}\s*`?parametric-nam @ ([0-9a-f]{7,10})", man)
            hw = ("MPS" if "MPS" in man else "CUDA" if "CUDA" in man else "ROCm" if "ROCm" in man
                  else "Vulkan" if "Vulkan" in man else "CPU" if re.search(r"\bCPU\b", man) else "")
            g = lambda k: flags.get(k, "")
            row.update(trainer="pnam-train" if (b / "best.ckpt").exists() or "pnam-train" in man else "param_train.py",
                       trainer_rev=tr.group(1) if tr else "", device=hw.lower(), hardware=hw,
                       epochs_planned=g("epochs"), batch=g("batch_size"), steps_per_epoch=g("steps_per_epoch"),
                       lr_gamma=g("lr_gamma"), crop_len=g("crop_len"), kind="published", status="published",
                       widths=",".join(re.sub("^w", "", t) for t in sorted(tiers, key=_tier_rank)),
                       recipe_json=json.dumps(flags, default=str, sort_keys=True))
            if not row["circuit"]:
                row["circuit"] = b.parent.name
            row["date"] = b.name[:10]
            row["run_id"] = f"{b.parent.parent.name}/{b.parent.name}/{b.name}"
            upsert(row, curve, log_dir)
            n += 1
        except Exception as e:
            print(f"skip {b}: {e}", file=sys.stderr)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint-dir")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--log")
    ap.add_argument("--kind", default="fresh", choices=["fresh", "finetune", "resume", "probe", "published"])
    ap.add_argument("--parent", default="")
    ap.add_argument("--hardware")
    ap.add_argument("--notes", default="")
    ap.add_argument("--run-id")
    ap.add_argument("--status", default="finished", help="finished | failed | stopped")
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--backfill-models")
    a = ap.parse_args(argv)
    if a.backfill_models:
        print(f"backfilled {backfill_models(a.backfill_models, a.log_dir)} bundle(s) into {a.log_dir}")
        return 0
    if not a.checkpoint_dir:
        ap.error("--checkpoint-dir or --backfill-models is required")
    row, curve = build_row(a.checkpoint_dir, a.dataset_dir, a.log, None, a.kind, a.parent, a.hardware,
                           a.notes, a.run_id, a.status)
    if not row.get("epochs_run"):
        print(f"not recorded: {a.checkpoint_dir} has no completed epochs")
        return 0
    upsert(row, curve, a.log_dir)
    try:
        (Path(a.checkpoint_dir) / "run_summary.json").write_text(json.dumps({**row, "curve": curve}, indent=1))
    except OSError:
        pass
    print(f"recorded {row['run_id']}: best {row.get('best_esr')} at epoch {row.get('best_epoch')} "
          f"({row.get('epochs_run')} epochs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
