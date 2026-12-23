#!/usr/bin/env python3
"""Summarise a finished pnam-train run from its log: the lines that have to be read BEFORE a run is called done.

    python train_report.py RUN/train.log                    # or pipeline.log / pipeline.out
    python train_report.py RUN/train.log --csv-dir RUN/ws/checkpoints --top 10

WHY THIS EXISTS (2026-12-23). After every run the same greps were typed by hand: why it stopped, which epoch was exported, the
export gate, the per-combination ESR, the runaway scans. Skipping that once cost a day: the Orange FAC3 run exported with three
combinations beyond the export gate (per-combination ESR 6196, 600, 386), was reported finished, passed the scans and the level
gate (the reference clip never reaches those combinations), and failed only at the release strict gate hours later. The report
puts the export-gate result first and says HOLD whenever it is missing or failed.

It never says a model may be released; the verdicts are only about whether the TRAINING result is sound enough to start the
release gates. run_pipeline.py prints this report at the end of every training run and writes it to train_report.txt.

Verdicts, most severe first:
  HOLD    the export gate is missing or failed (a combination beyond it), or a knob does nothing
  REVIEW  a runaway scan flagged windows (informational above the trained range, but look), or no recipe beside the .nam
  OK      none of the above: go on to the release gates
"""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

TS = re.compile(r"^\[\d\d:\d\d:\d\d\]\s?")
EPOCH = re.compile(r"\[\s*(\d+)/(\d+)\]\s+train=([-+0-9.eE]+)\s+val_loss=([-+0-9.eE]+)\s+ESR\[(.*?)\]\s+lr=(\S+)\s+\(([0-9.]+)h")
GATE_HEAD = re.compile(r"Export gate: per-combination ESR of the last (\d+) best\(s\), pass = none above ([0-9.]+)x the median")
GATE_ROW = re.compile(r"best of epoch (\d+): median ESR ([-+0-9.eE]+), max ([-+0-9.eE]+), (\d+) combination\(s\) beyond the gate -> (PASS|fail)")
GATE_NONE = re.compile(r"WARNING: no recent best passes the export gate; exporting the epoch-(\d+) best, which has the fewest \((\d+)\)")
GATE_EXPORT = re.compile(r"Exporting the epoch-(\d+) best \(passes the gate\)")
TIER_HEAD = re.compile(r"^(\S+) tier, (\d+) combinations")
TIER_STATS = re.compile(r"mean=([-+0-9.eE]+)\s+median=([-+0-9.eE]+)\s+std=([-+0-9.eE]+)")
TIER_WORST = re.compile(r"worst:\s*(\{.*\})")
SCAN_HEAD = re.compile(r"^(?:FiLM-)?[Rr]unaway scan at (.+?):?\s*$")
SCAN_FLAGGED = re.compile(r"(\d+) total flagged window\(s\)")
SCAN_PEAK = re.compile(r"peak=\s*([0-9.eE+-]+)\s+corner=(.*?)\s+t=")
STOP = re.compile(r"\[stop\]\s*(.*)")
GUARD = re.compile(r"Guard summary:\s*(.*)")
BEST_TIER = re.compile(r"Best validation ESR by tier:\s*(.*)")
RECORDED = re.compile(r"recorded (\S+): best ([0-9.eE+-]+) at epoch (\d+) \((\d+) epochs\)")
IDENTICAL = re.compile(r"WARNING: outputs \d+ and \d+ are identical")
NOT_CHANGING = re.compile(r"WARNING:\s*\[(\S+)\] (.+?): output doesn't change with this param")
NO_RECIPE = re.compile(r"no excitation recipe beside the \.nam -- ASSUMING a (\d+) Hz sweep floor")
CKPT_DIR = re.compile(r"--checkpoint-dir\s+(\S+)")


def parse_log(text):
    """The facts of one training run, from its log text. Missing sections stay None / empty."""
    r = {"epochs": None, "epoch_limit": None, "last": None, "stop": None, "guard": None, "best_by_tier": None, "recorded": None,
         "gate_head": None, "gate_rows": [], "gate_none": None, "gate_export": None, "tiers": [], "scans": [],
         "not_changing": [], "identical": 0, "no_recipe_floor": None, "checkpoint_dir": None, "hours": None}
    scan = None
    tier = None
    for raw in text.splitlines():
        line = TS.sub("", raw).rstrip()
        s = line.strip()
        m = EPOCH.search(line)
        if m:
            r["epochs"], r["epoch_limit"] = int(m.group(1)), int(m.group(2))
            r["last"] = {"epoch": int(m.group(1)), "train": float(m.group(3)), "val_loss": float(m.group(4)),
                         "esr": m.group(5).replace("*", ""), "lr": m.group(6)}
            r["hours"] = float(m.group(7))
            continue
        if (m := STOP.search(line)):
            r["stop"] = m.group(1).strip()
        elif (m := GUARD.search(line)):
            r["guard"] = m.group(1).strip()
        elif (m := BEST_TIER.search(line)):
            r["best_by_tier"] = m.group(1).strip()
        elif (m := RECORDED.search(line)):
            r["recorded"] = {"name": m.group(1), "best": float(m.group(2)), "epoch": int(m.group(3)), "epochs": int(m.group(4))}
        elif (m := GATE_HEAD.search(line)):
            r["gate_head"] = {"keep": int(m.group(1)), "factor": float(m.group(2))}
        elif (m := GATE_ROW.search(line)):
            r["gate_rows"].append({"epoch": int(m.group(1)), "median": float(m.group(2)), "max": float(m.group(3)),
                                   "beyond": int(m.group(4)), "pass": m.group(5) == "PASS"})
        elif (m := GATE_NONE.search(line)):
            r["gate_none"] = {"epoch": int(m.group(1)), "beyond": int(m.group(2))}
        elif (m := GATE_EXPORT.search(line)):
            r["gate_export"] = int(m.group(1))
        elif (m := TIER_HEAD.match(s)):
            tier = {"name": m.group(1), "combos": int(m.group(2)), "worst": None, "mean": None, "median": None, "std": None}
            r["tiers"].append(tier)
        elif tier is not None and (m := TIER_WORST.search(s)):
            tier["worst"] = m.group(1)
        elif tier is not None and (m := TIER_STATS.search(s)):
            tier["mean"], tier["median"], tier["std"] = (float(m.group(i)) for i in (1, 2, 3))
        elif (m := NOT_CHANGING.search(line)):
            r["not_changing"].append(f"{m.group(1)} {m.group(2)}")
        elif IDENTICAL.search(line):
            r["identical"] += 1
        elif (m := NO_RECIPE.search(line)):
            r["no_recipe_floor"] = int(m.group(1))
        if (m := CKPT_DIR.search(line)) and r["checkpoint_dir"] is None:
            r["checkpoint_dir"] = m.group(1)
        m = SCAN_HEAD.match(s)
        if m and "clean." not in s and "FLAGGED" not in s:
            scan = {"where": m.group(1), "clean": None, "flagged": 0, "peaks": [], "crashed": False}
            r["scans"].append(scan)
        elif scan is not None:
            if "Traceback (most recent call last)" in s:
                scan["crashed"] = True
            if "all tiers clean" in s:
                scan["clean"] = True
            elif (m := SCAN_FLAGGED.search(s)):
                scan["clean"], scan["flagged"] = False, int(m.group(1))
            elif (m := SCAN_PEAK.search(s)):
                scan["peaks"].append((float(m.group(1)), m.group(2).strip()))
    return r


def verdict(r, expect_gate=True):
    """(label, [reasons]) -- HOLD / REVIEW / OK, with the reasons in the order they should be read."""
    hold, review = [], []
    if expect_gate:
        if not r["gate_rows"] and not r["gate_none"]:
            hold.append("no export-gate lines in the log: the exported epoch was never scored per combination")
    if r["gate_none"]:
        hold.append(f"no recent best passes the export gate; exported epoch {r['gate_none']['epoch']} with "
                    f"{r['gate_none']['beyond']} combination(s) beyond it")
    elif r["gate_rows"] and not any(g["pass"] for g in r["gate_rows"]):
        hold.append("every scored best has combinations beyond the export gate")
    if r["not_changing"]:
        hold.append("output does not change with: " + ", ".join(r["not_changing"]) + " (the model may be ignoring knobs)")
    for sc in r["scans"]:
        if sc["clean"] is False:
            worst = max((p for p, _ in sc["peaks"]), default=None)
            review.append(f"runaway scan {sc['where']}: {sc['flagged']} flagged window(s)" + (f", worst peak {worst:.4g}" if worst else ""))
    for sc in r["scans"]:
        if sc["clean"] is None and not sc["flagged"]:
            review.append(f"runaway scan {sc['where']}: " + ("crashed before giving a result, so nothing was checked" if sc.get("crashed")
                          else "no result yet (still running, or the log ends here), so nothing was checked"))
    if r["no_recipe_floor"]:
        review.append(f"the scans found no excitation recipe beside the .nam and assumed a {r['no_recipe_floor']} Hz sweep floor")
    if hold:
        return "HOLD", hold + review
    if review:
        return "REVIEW", review
    return "OK", []


def per_combo(csv_path, top=8):
    """Median / p90 / max and the worst settings (grouped by the knob values) from a per_combo_esr_*.csv."""
    rows = list(csv.DictReader(open(csv_path)))
    knobs = [k for k in rows[0] if k.lower() != "esr"]
    vals = sorted(float(x["esr"]) for x in rows)

    def pct(p):
        return vals[min(len(vals) - 1, int(p * len(vals)))]
    groups = {}
    for x in rows:
        groups.setdefault(tuple(round(float(x[k]), 2) for k in knobs), []).append(float(x["esr"]))
    worst = sorted(groups.items(), key=lambda kv: -max(kv[1]))[:top]
    return {"n": len(rows), "knobs": knobs, "median": statistics.median(vals), "p90": pct(0.9), "p99": pct(0.99), "max": vals[-1],
            "worst": [(dict(zip(knobs, k)), len(v), max(v)) for k, v in worst]}


def format_report(r, per_combo_by_file=None, expect_gate=True):
    label, reasons = verdict(r, expect_gate)
    out = [f"TRAIN REPORT   verdict: {label}"]
    out += [f"  - {x}" for x in reasons]
    out.append("")
    out.append("Export gate (read this first)")
    if r["gate_head"]:
        out.append(f"  last {r['gate_head']['keep']} bests, pass = no combination above {r['gate_head']['factor']:g}x the median")
    for g in r["gate_rows"]:
        out.append(f"  best of epoch {g['epoch']}: median ESR {g['median']:.4g}, max {g['max']:.4g}, "
                   f"{g['beyond']} combination(s) beyond -> {'PASS' if g['pass'] else 'FAIL'}")
    if r["gate_export"] is not None:
        out.append(f"  exported: epoch {r['gate_export']} (passes the gate)")
    if r["gate_none"]:
        out.append(f"  exported: epoch {r['gate_none']['epoch']} WITH {r['gate_none']['beyond']} combination(s) beyond the gate")
    if not r["gate_rows"] and not r["gate_none"]:
        out.append("  (none found)")
    out.append("")
    out.append("Run")
    if r["epochs"] is not None:
        last = r["last"]
        out.append(f"  epochs {r['epochs']}/{r['epoch_limit']}, {r['hours']:.2f} h; last: ESR[{last['esr']}] lr {last['lr']}")
    out.append(f"  stop: {r['stop'] or 'none logged (ran to the epoch limit, or the log is incomplete)'}")
    if r["best_by_tier"]:
        out.append(f"  best validation ESR by tier: {r['best_by_tier']}")
    if r["recorded"]:
        rc = r["recorded"]
        out.append(f"  recorded: best {rc['best']:.6g} at epoch {rc['epoch']} ({rc['epochs']} epochs)")
    if r["guard"]:
        out.append(f"  guard: {r['guard']}")
    if r["identical"]:
        out.append(f"  dataset: {r['identical']} 'outputs are identical' warning(s) (expected when corner combinations are repeated)")
    if r["tiers"]:
        out.append("")
        out.append("Per-combination ESR (training log)")
        for t in r["tiers"]:
            if t["median"] is None:
                continue
            out.append(f"  {t['name']}: {t['combos']} combinations, median {t['median']:.4g}, mean {t['mean']:.4g}, std {t['std']:.4g}")
            if t["worst"]:
                out.append(f"      worst: {t['worst']}")
    for name, pc in (per_combo_by_file or {}).items():
        out.append("")
        out.append(f"Per-combination ESR ({name}): {pc['n']} rows, median {pc['median']:.4g}, p90 {pc['p90']:.4g}, "
                   f"p99 {pc['p99']:.4g}, max {pc['max']:.4g}")
        for k, n, mx in pc["worst"]:
            out.append(f"      {mx:.4g}  x{n}  " + " ".join(f"{a}={b:g}" for a, b in k.items()))
    if r["scans"]:
        out.append("")
        out.append("Runaway scans after training")
        for sc in r["scans"]:
            if sc["clean"]:
                out.append(f"  {sc['where']}: clean")
            elif sc["clean"] is False:
                out.append(f"  {sc['where']}: {sc['flagged']} flagged window(s)" +
                           "".join(f"\n      peak {p:.4g} at {c}" for p, c in sorted(sc["peaks"], reverse=True)[:4]))
            else:
                out.append(f"  {sc['where']}: no result line")
    if r["not_changing"]:
        out.append("")
        out.append("Parameter sensitivity: output does not change with " + ", ".join(r["not_changing"]))
    return "\n".join(out)


def last_run(text):
    """The log from its last pnam-train command on: a pipeline.log is appended to, so it can hold earlier runs."""
    idx = None
    for m in re.finditer(r"^.*CMD: \S*pnam-train\s.*--dataset\s", text, re.M):
        idx = m.start()
    return text if idx is None else text[idx:]


def build(log_path, csv_dir=None, top=8, expect_gate=True):
    r = parse_log(last_run(Path(log_path).read_text(errors="replace")))
    files = {}
    d = Path(csv_dir) if csv_dir else (Path(r["checkpoint_dir"]) if r["checkpoint_dir"] else None)
    if d and d.is_dir():
        for f in sorted(d.glob("per_combo_esr_*.csv")):
            try:
                files[f.name] = per_combo(f, top)
            except (OSError, KeyError, ValueError, IndexError):
                pass
    return format_report(r, files, expect_gate), verdict(r, expect_gate)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="the training log (train.log, pipeline.log or pipeline.out)")
    ap.add_argument("--csv-dir", help="directory holding per_combo_esr_*.csv (default: the log's --checkpoint-dir)")
    ap.add_argument("--top", type=int, default=8, help="how many worst settings to list (default 8)")
    ap.add_argument("--no-gate-expected", action="store_true", help="the run had no export gate (static mode): do not HOLD on its absence")
    args = ap.parse_args()
    text, label = build(args.log, args.csv_dir, args.top, not args.no_gate_expected)
    print(text)
    sys.exit({"OK": 0, "REVIEW": 1, "HOLD": 2}[label])


if __name__ == "__main__":
    main()
