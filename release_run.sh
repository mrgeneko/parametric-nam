#!/usr/bin/env bash
#
# Package a finished (or killed) training run into a verified release bundle: VALIDATE
# the .nam payloads, compose the "optimal" container, measure what it buys. Publishing
# that bundle into some archive is a separate, later, entirely optional step -- this
# script has no git/network dependency and works the same whether or not you have one.
# (If you do use a parametric-nam-models-style archive, its own add-run.sh takes the
# staged bundle this script produces -- see the suggested command it prints at the end.)
#
# Nothing about the model shape is hardcoded. Tiers, widths, and the whole training
# config are DERIVED from the run itself:
#   * tier labels + order  <- metrics.csv header ("val_esr_<label>", ascending width)
#   * channel widths       <- the .nam submodels' config.layers
#   * training config      <- the run's arguments: best.pt's args_dict (torch) or best.ckpt's header "args" (C++)
#   * circuit + knobs      <- the dataset's config.json
# So [3,5,8], [3,4,8], [3,8] and [2,4,6,8] all work without edits.
#
# Two things it refuses to pass as valid, because both have already bitten us:
#   * NAM version != 0.7.0   -> the host app rejects the file as "A1"
#   * head_mode != "skip"    -> legacy residual head; renders the wrong function
#   * anomalous output at a TRAINED knob combination (the stability gate, step 5.5) -> a
#     published Mesa RED bundle passed every other check here and still produced 17,671x
#     peaks on 9 of its 72 trained combinations. ESR gave no warning. --skip-stability
#     overrides deliberately.
#
# Usage:
#   ./release_run.sh [--skip-verify] [--skip-stability] [--blurb FILE]
#
# Override via env: RUN, CKPT, DS, SCHX, CATEGORY, CIRCUIT, PREFIX, MODELS, PY_BIN
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUN="${RUN:-$HOME/work/tmp/large_muffin_v4}"             # <RUN>.best_<tier>.param.nam + <RUN>.log
CKPT="${CKPT:-${RUN}_ckpt}"                              # best.pt, best_<tier>.pt, metrics.csv
DS="${DS:-$HOME/work/tmp/large_muffin_v4_ds}"
SCHX="${SCHX:-$HOME/work/parametric-devices/pedals/Large Muffin.schx}"
MODELS="${MODELS:-$HOME/work/parametric-nam-models}"
CATEGORY="${CATEGORY:-pedals}"
CIRCUIT="${CIRCUIT:-large-muffin}"
PREFIX="${PREFIX:-large_muffin}"
# training config, for reproduce.sh -- lives in parametric-nam-models, not here.
# VARIANT-AWARE, and deliberately refuses to fall back to the bare config.toml: for a
# variant-keyed circuit that file describes the PARENT device. Mesa Orange, 2026-09-14: staging
# the 2-knob gain-master variant produced a reproduce.sh pointing at the 5-knob config, which
# would have regenerated a 576-combination dataset for a different device. It is a silent
# wrong-value, not an error -- the file exists, so the -f guard below passes.
# config.toml.<variant> is an existing convention (dumble-ots-183-full carries four).
CONFIG_DEFAULT="$MODELS/$CATEGORY/$CIRCUIT/config.toml"
[ -n "${VARIANT:-}" ] && CONFIG_DEFAULT="$MODELS/$CATEGORY/$CIRCUIT/config.toml.$VARIANT"
CONFIG="${CONFIG:-$CONFIG_DEFAULT}"
PY_BIN="${PY_BIN:-$HERE/.venv/bin/python}"
STAGE="${STAGE:-$HOME/work/tmp/${PREFIX}_release}"
# Moved up from the args-construction site (its only other use) so PRIOR_STATE detection below
# can also see it -- a variant-keyed circuit's prior release lives under CURRENT.<variant>, not
# the bare CURRENT, and PRIOR_STATE needs to run before this var existed to find it.
VARIANT="${VARIANT:-}"

verify=1 BLURB="" stability=1
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-verify) verify=0; shift;;
    --skip-stability) stability=0; shift;;
    --blurb)       BLURB="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
if [ ! -f "$CONFIG" ]; then
  echo "no training config at $CONFIG (set CONFIG=)" >&2
  if [ -n "${VARIANT:-}" ] && [ -f "$MODELS/$CATEGORY/$CIRCUIT/config.toml" ]; then
    echo "  NOTE: $MODELS/$CATEGORY/$CIRCUIT/config.toml exists, but it is the PARENT circuit's" >&2
    echo "        config, not variant '$VARIANT'. Using it would publish a reproduce.sh that" >&2
    echo "        rebuilds a different device, so it is not used as a fallback. Pass CONFIG=" >&2
    echo "        explicitly, or add config.toml.$VARIANT beside it." >&2
  fi
  exit 1
fi
[ -f "$CKPT/metrics.csv" ] || { echo "no metrics.csv in $CKPT" >&2; exit 1; }
# Which trainer wrote this run: pnam-train writes best.ckpt (its own format, magic PNAMCKP1);
# param_train.py writes best.pt (torch). The C++ path needs no torch at all.
if [ -f "$CKPT/best.ckpt" ];   then TRAINER_BACKEND=cpu
elif [ -f "$CKPT/best.pt" ];   then TRAINER_BACKEND=torch
else echo "no best.ckpt or best.pt in $CKPT" >&2; exit 1; fi
echo "==> trainer backend: $TRAINER_BACKEND"

# ---------------------------------------------------------------------------
# 1. DERIVE the facts. Nothing below is hand-typed.
# ---------------------------------------------------------------------------
TMPD="$(mktemp -d)"; trap 'rm -rf "$TMPD"' EXIT
cat > "$TMPD/facts.py" <<'PY'
import csv, json, re, sys, shlex
from pathlib import Path

ckpt, ds, logp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, sys.argv[4])          # repo root — for `import param_train` (torch runs only)
backend = sys.argv[5]                    # cpu (pnam-train, best.ckpt) or torch (param_train, best.pt)

if backend == "cpu":
    # pnam-train checkpoint: the header's "args" is the run's own argument dict (ckpt_format.py).
    from ckpt_format import CheckpointError, cpp_args, read_cpp_header
    try:
        a = cpp_args(read_cpp_header(ckpt / "best.ckpt"))
    except CheckpointError as e:
        sys.exit(str(e))
else:
    import torch
    a = torch.load(str(ckpt / "best.pt"), map_location="cpu", weights_only=False).get("args_dict", {})
# Gate on `widths`, NOT on `slimmable`: the --slimmable flag was removed when the
# non-slimmable path was dropped (8b9bce3), so new checkpoints have no such key.
# A run with no widths is a legacy single-width model — no tiers to compose.
raw_widths = a.get("widths")
if not raw_widths:
    # --widths itself defaults to None at the argparse level (the real [4, 8] default is
    # applied later in param_train.py, not recorded into args_dict) -- a run launched via
    # run_pipeline.py's config.toml path with no explicit --widths override hits this every
    # time, and it is NOT a legacy single-width model, just one that never typed the flag.
    # Fall back to deriving widths from metrics.csv's own val_esr_w<N> column headers
    # (written for every tier regardless of how widths was set) rather than hard-failing a
    # perfectly normal multi-tier run. Only actually legacy (single-width, no val_esr_w*
    # columns at all) still fails below.
    header_probe = next(csv.reader(open(ckpt / "metrics.csv")))
    inferred = sorted(int(m.group(1)) for c in header_probe
                       if (m := re.match(r"val_esr_w(\d+)$", c)))
    if not inferred:
        sys.exit("this run has no --widths AND no val_esr_w<N> columns in metrics.csv "
                  "(legacy single-width model) — no tiers to compose")
    widths = inferred
else:
    widths = [int(w) for w in str(raw_widths).split(",") if w.strip()]

# Tier labels come from the model's OWN rule, so they cannot drift from param_train.
# Do NOT infer them from metrics.csv column order — that order is not guaranteed
# ascending (e.g. jcm800_preamp_v2 wrote "val_esr_full,val_esr_lite").
if backend == "cpu":
    from ckpt_format import tier_labels   # same rule as param_train's tier_labels()
    tiers = tier_labels(widths)
else:
    from param_train import SlimmableParametricA2
    tiers = SlimmableParametricA2(1, widths=widths).tier_labels()

# Resolve each tier's metrics column. param_train now writes val_esr_w<width> for EVERY
# tier (the w<N> console/metrics rename, 2f89fee) -- so the endpoints are val_esr_w3 /
# val_esr_w8, NOT val_esr_lite / val_esr_full. Older runs wrote val_esr_<tierlabel>.
# Resolve by width first, then fall back to the label, so both layouts publish.
rows = list(csv.DictReader(open(ckpt / "metrics.csv")))
hdr = rows[0]
def col_for(tier, width):
    for cand in (f"val_esr_w{width}", f"val_esr_{tier}"):
        if cand in hdr:
            return cand
    return None
cols = {t: col_for(t, w) for t, w in zip(tiers, widths)}
missing = [t for t, c in cols.items() if c is None]
if missing:
    sys.exit(f"metrics.csv has no column(s) for tier(s) {missing}; "
             f"header={[c for c in hdr if c.startswith('val_esr_')]}")

esrs, epochs = [], []
for t in tiers:                       # look up BY NAME/width, never by position
    c = cols[t]
    r = min(rows, key=lambda r: float(r[c]))
    esrs.append(f"{float(r[c]):.5f}")
    epochs.append(r["epoch"])
last = max(int(r["epoch"]) for r in rows)

cfg = json.loads((ds / "config.json").read_text())
knobs = cfg.get("knobs", [])
# THREE dataset provenances, not two. schx=null alone used to mean "capture-sourced" -- wrong
# for an ngspice-deck/ltspice-deck run (gen_dataset_from_schx.py --backend ngspice-deck / a
# --module pedal): those ALSO have no .schx (they render from a Python-defined netlist instead
# of a LiveSPICE circuit), but they are a real circuit simulation, not a real-hardware capture.
# Confirmed as a real bug, not a hypothetical (2026-09-21, Boss OD-3 ngspice-deck release): the
# old `is_capture = schx is None` put a deck-sourced run through the capture branch, which would
# have printed "N real captured .nam files (not a circuit simulation)" -- N=0, since deck runs
# have no source_files either -- into a published MANIFEST.md. backend=="capture" is what
# gen_dataset_from_captures.py actually writes; deck backends write their own backend name
# instead, so that's the correct discriminator, not schx's presence.
is_capture = cfg.get("backend") == "capture"
is_deck = (not is_capture) and cfg.get("schx") is None
# Everything schx-specific below (bundling the schematic, deriving its git revision, the
# tone-response ground-truth overlay, the registry handoff) needs a REAL schx file, which
# means neither of the above.
has_schx = (not is_capture) and (not is_deck)

def emit(k, v): print(f"{k}={shlex.quote(str(v))}")
def emit_arr(k, vs): print(f"{k}=({' '.join(shlex.quote(str(v)) for v in vs)})")

emit_arr("TIERS", tiers)
emit_arr("WIDTHS", widths)
emit_arr("ESRS", esrs)
emit_arr("EPOCHS", epochs)
emit_arr("KNOBS", knobs)
emit("NTIERS", len(tiers))
emit("LAST", last)
emit("PLANNED", a.get("epochs", "?"))
emit("BATCH", a.get("batch_size", "?"))
emit("LR", a.get("lr", "?"))
emit("CROP", a.get("crop_len", "?"))
emit("REPEATS", a.get("repeats", "?"))
emit("WIDTHS_CSV", a.get("widths") or ",".join(str(w) for w in widths))
emit("CIRCUIT_NAME", cfg.get("circuit", "?"))
emit("OVERSAMPLE", cfg.get("oversample", "?"))
emit("BACKEND", cfg.get("backend", "?"))
emit("NCOMBO", cfg.get("combination_count", "?"))
emit("INPUT_WAV", Path(str(cfg.get("input_wav", "?"))).name)
# Build-recipe surfacing (2026-08-01): if the input excitation was constructed by
# build_excitation.py, input_provenance() (gen_dataset_from_schx.py) embeds the sidecar recipe
# under cfg["input"]["build_recipe"] -- name the source file here so it's visible in MANIFEST.md
# without opening dataset_config.json; the full recipe (every arg, both hashes) lives there.
_recipe = (cfg.get("input") or {}).get("build_recipe")
emit("RECIPE_NOTE",
     f" (built via `build_excitation.py` from `{_recipe['source']['name']}`; full recipe in `dataset_config.json`'s `input.build_recipe`)"
     if _recipe else "")
emit("FIXED", cfg.get("fixed_params", "") or "none")
emit("IS_CAPTURE", "1" if is_capture else "0")
emit("IS_DECK", "1" if is_deck else "0")
emit("HAS_SCHX", "1" if has_schx else "0")
emit("GEAR_MAKE", cfg.get("gear_make", "?"))
emit("GEAR_MODEL", cfg.get("gear_model", "?"))
emit("GEAR_TYPE", cfg.get("gear_type", "?"))
emit("N_SOURCE_FILES", len(cfg.get("source_files") or []))
PY
FACTS="$("$PY_BIN" "$TMPD/facts.py" "$CKPT" "$DS" "$RUN.log" "$HERE" "$TRAINER_BACKEND")"
eval "$FACTS"

echo "==> derived: ${NTIERS} tiers ${TIERS[*]}  widths [${WIDTHS[*]}]  (nothing hardcoded)"

# tier -> checkpoint / .nam filename conventions (param_train.py:1104)
ckpt_of() {
  if [ "$TRAINER_BACKEND" = cpu ]; then
    [ "$1" = "full" ] && echo "$CKPT/best.ckpt" || echo "$CKPT/best_$1.ckpt"
  else
    [ "$1" = "full" ] && echo "$CKPT/best.pt" || echo "$CKPT/best_$1.pt"
  fi
}

for t in "${TIERS[@]}"; do
  [ -f "$RUN.best_$t.param.nam" ] || { echo "MISSING: $RUN.best_$t.param.nam" >&2; exit 1; }
  [ -f "$(ckpt_of "$t")" ]        || { echo "MISSING: $(ckpt_of "$t")" >&2; exit 1; }
done

rm -rf "$STAGE"; mkdir -p "$STAGE"
echo "==> staging $STAGE"

# ---------------------------------------------------------------------------
# 2. VALIDATE the source snapshots, THEN compose, THEN validate the composite.
# ---------------------------------------------------------------------------
cat > "$TMPD/validate.py" <<'PY'
import json, sys
run, names = sys.argv[1], sys.argv[2:]
bad = 0
for t in names:
    p = f"{run}.optimal.param.nam" if t == "optimal" else f"{run}.best_{t}.param.nam"
    d = json.load(open(p))
    errs = []
    if d.get("version") != "0.7.0":
        errs.append(f"version={d.get('version')!r} (the host app rejects <0.7.0 as 'A1')")
    subs = d.get("config", {}).get("submodels", [])
    if not subs:
        errs.append("no submodels")
    for i, s in enumerate(subs):
        m = s.get("model", {})
        par = m.get("config", {}).get("parametric", {})
        if par.get("head_mode") != "skip":
            errs.append(f"tier{i} head_mode={par.get('head_mode')!r} (must be 'skip')")
        # schema_version: 1 = FiLM-only, 2 = FiLM+LoRA, 3 = FiLM+knob encoder, 4 = soft bounds,
        # 5 = limiter (param_train.py K_PARAM_SCHEMA_VERSION_*; pnam-train writes 1, 3, 4). Every
        # version this repo defines is known-good; only a NEWER (unknown) one is a real problem,
        # the same fail-loud-on-newer-not-guess contract as check_parametric_schema.
        sv = par.get("schema_version")
        if sv not in (1, 2, 3, 4, 5):
            errs.append(f"tier{i} schema_version={sv!r} (must be 1 to 5)")
        if not m.get("weights"):
            errs.append(f"tier{i} has no weights")
    if errs:
        bad = 1
        print(f"  FAIL {t}:")
        for e in errs:
            print(f"        - {e}")
    else:
        l = [s["model"]["config"]["layers"] for s in subs]
        w = [len(s["model"]["weights"]) for s in subs]
        svs = sorted({s["model"]["config"]["parametric"].get("schema_version") for s in subs})
        print(f"  ok   {t:<8} v0.7.0  skip  schema={','.join(map(str, svs))}  widths={l}  weights={w}")
if bad:
    print("\nREFUSING TO PUBLISH: payload validation failed.")
    sys.exit(1)
PY

# Validate the per-tier snapshots FIRST, before composing. They carry the true
# provenance of how the run was trained. export_checkpoint.py rebuilds the model with
# TODAY's code, so composing a legacy residual run would mint a container stamped
# head_mode="skip" over weights trained for the residual forward — correct metadata on
# a wrong model. Refuse before that file can exist.
echo "==> validating source snapshots (before composing) ..."
"$PY_BIN" "$TMPD/validate.py" "$RUN" "${TIERS[@]}" || exit 1

# ---------------------------------------------------------------------------
# 3. Compose the "optimal" container: every tier at ITS OWN best epoch.
#    Same splice param_train.py does at the end of a completed run; we do it here
#    because the run may have been killed before reaching that step. Valid because
#    slimmable tiers share no weights (every state key lives under a tier prefix).
# ---------------------------------------------------------------------------
if [ "$TRAINER_BACKEND" = cpu ]; then
  # pnam-train writes optimal.param.nam itself, once every tier has a best state: each tier at its
  # own best epoch, spliced into one container. Nothing to compose here.
  if [ ! -f "$RUN.optimal.param.nam" ] && [ "${#TIERS[@]}" -eq 1 ]; then
    # A single tier has nothing to splice: its best epoch is the optimal model. The trainer writes
    # no optimal file for one tier, so copy the tier's own best container.
    cp "$RUN.best_${TIERS[0]}.param.nam" "$RUN.optimal.param.nam"
  fi
  [ -f "$RUN.optimal.param.nam" ] || { echo "MISSING: $RUN.optimal.param.nam (pnam-train writes it only when every tier has a best state)" >&2; exit 1; }
  echo "==> using the trainer's optimal container: $RUN.optimal.param.nam"
else
  spec=""
  for t in "${TIERS[@]}"; do spec="${spec:+$spec,}$t=$(ckpt_of "$t")"; done
  echo "==> composing optimal container: $spec"
  "$PY_BIN" "$HERE/export_checkpoint.py" --compose "$spec" --dataset "$DS" \
            --output "$RUN.optimal.param.nam"
fi

echo "==> validating the composite ..."
"$PY_BIN" "$TMPD/validate.py" "$RUN" optimal || exit 1
echo "==> payloads validated"

# ---------------------------------------------------------------------------
# 4. Measure what the composite actually buys (so the MANIFEST can't overclaim).
#    Evaluates composite vs the plain best_full snapshot on IDENTICAL fixed val
#    crops. --skip-verify falls back to a weights-only (exact, but ESR-free) check.
# ---------------------------------------------------------------------------
if [ "$TRAINER_BACKEND" = cpu ]; then
  # verify.py rebuilds the model in torch, so it can't check a pnam-train run. The trainer's own
  # per-tier validation is the record for these runs, and the manifest says so.
  verify=0; VERIFY_SKIPPED_REASON="C++ run: the composite is not re-evaluated in torch; see the trainer's metrics.csv"
fi
if [ "$verify" -eq 1 ]; then
  echo "==> measuring composite vs best_full on identical fixed val crops ..."
  cat > "$TMPD/verify.py" <<'PY'
import csv, re, sys, numpy as np, torch, torch.nn as nn
from pathlib import Path

sys.path.insert(0, sys.argv[4])          # repo root — MUST precede the param_train import
from param_train import SlimmableParametricA2, ParamDataset, validate

ckpt, ds_dir, run = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
a = torch.load(str(ckpt / "best.pt"), map_location="cpu", weights_only=False)
args = a.get("args_dict", {})
# See facts.py's own comment above (same script, step 1): --widths defaults to None at the
# argparse level, so a run that never typed the flag has no explicit value here even though
# it is a perfectly normal multi-tier run. Fall back to metrics.csv's val_esr_w<N> columns.
if args.get("widths"):
    widths = [int(w) for w in str(args["widths"]).split(",")]
else:
    header_probe = next(csv.reader(open(ckpt / "metrics.csv")))
    widths = sorted(int(m.group(1)) for c in header_probe
                     if (m := re.match(r"val_esr_w(\d+)$", c)))
dev = "mps" if torch.backends.mps.is_available() else "cpu"

ds = ParamDataset(ds_dir, crop_len=args["crop_len"], repeats=args["repeats"], mmap=True)
n_val = max(1, int(len(ds) * args["val_split"])); n_train = len(ds) - n_val
_, val_ds = torch.utils.data.random_split(
    ds, [n_train, n_val], generator=torch.Generator().manual_seed(args["seed"]))
loader = torch.utils.data.DataLoader(val_ds, batch_size=args["batch_size"],
                                     shuffle=False, num_workers=0)
# Must match the checkpoint's own training-time construction (internal engineering notes
# "A2") or load_state_dict() can't match keys at all: a spectral_norm-trained checkpoint's
# state dict carries "*.parametrizations.weight.original"/"_u"/"_v" keys that only exist once
# enable_spectral_norm() has wrapped conv/mixin/l1x1 -- a plain (unwrapped) construction has
# "*.weight" directly instead, a hard mismatch, not a numerical difference. Confirmed via a real
# run of this script against a spectral_norm=True checkpoint (2026-08-04): the old unconditional
# `SlimmableParametricA2(..., widths=widths)` here crashed load_state_dict with every conv/
# mixin/l1x1 key mismatched. Same class of bug for lora_rank (missed until a real LoRA
# checkpoint hit this script, 2026-08-21): an unrolled construction with lora_rank=0 has no
# "*.lora.net_A/net_B" keys at all, so a LoRA checkpoint's state dict fails to load entirely,
# not just numerically differs.
m = SlimmableParametricA2(len(ds.param_names), widths=widths,
                          spectral_norm=args.get("spectral_norm", False),
                          lora_rank=args.get("lora_rank", 0)).to(dev)
labels = m.tier_labels()

def state(p):
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    return ck["model"] if "model" in ck else ck

full = state(ckpt / "best.pt")
comp = {k: v.clone() for k, v in full.items()}
for i, lbl in enumerate(labels):
    src = full if lbl == "full" else state(ckpt / f"best_{lbl}.pt")
    pref = m.tier_state_prefix(i)
    for k, v in src.items():
        if k.startswith(pref):
            comp[k] = v.clone()

def run_eval(st):
    m.load_state_dict(st); m.to(dev)
    np.random.seed(1234)                     # identical crops for both models
    return validate(m, loader, nn.MSELoss(), dev)[1]

e_full, e_comp = run_eval(full), run_eval(comp)
better = [(l, f - c) for l, c, f in zip(labels, e_comp, e_full) if f - c > 1e-6]
same   = [l for l, c, f in zip(labels, e_comp, e_full) if abs(f - c) <= 1e-6]

if better:
    gains = "; ".join(f"**{l}** by {d:.5f} ESR" for l, d in better)
    s = f"Measured on identical fixed val crops, the composite beats the plain " \
        f"`best_full` snapshot on {gains}"
    if same:
        s += f", and is bit-identical on {', '.join(same)} (those tiers peaked at the same epoch as full)"
    print(s + ".")
else:
    print("Measured on identical fixed val crops, the composite is **indistinguishable from "
          "`best_full`** — every tier peaked at (or effectively at) the full-best epoch.")
PY
  COMPOSITE_NOTE="$("$PY_BIN" "$TMPD/verify.py" "$CKPT" "$DS" "$RUN" "$HERE")"
else
  COMPOSITE_NOTE="(composite not ESR-verified: ${VERIFY_SKIPPED_REASON:---skip-verify})"
fi
echo "==> $COMPOSITE_NOTE"

# ---------------------------------------------------------------------------
# 5. Assemble the bundle.
# ---------------------------------------------------------------------------
for t in "${TIERS[@]}"; do
  cp "$RUN.best_$t.param.nam" "$STAGE/${PREFIX}_best_$t.param.nam"
done
cp "$RUN.optimal.param.nam" "$STAGE/${PREFIX}_optimal.param.nam"
cp "$CKPT/metrics.csv" "$STAGE/metrics.csv"
# BUNDLE THE CONFIG. reproduce.sh used to embed an absolute path to a file outside the bundle,
# so a published run was not self-contained -- add-run.sh warns about exactly this, and the
# 5-knob Mesa Orange release had its config copied in BY HAND afterwards without the generator
# ever being fixed. Of eight variant-keyed releases audited on 2026-09-14, seven referenced a
# config by a path that does not resolve on another machine (one pointed into another machine's
# home directory).
cp "$CONFIG" "$STAGE/config.toml"
# Per-combination ESR: written by param_train into $CKPT, carried by the 5-knob release, but
# never copied by this script -- so it too was being added by hand.
for f in "$CKPT"/per_combo_esr_*.csv; do [ -f "$f" ] && cp "$f" "$STAGE/"; done
cp "$DS/config.json"   "$STAGE/dataset_config.json"
cp "$DS/params.csv"    "$STAGE/dataset_params.csv"
# Capture-sourced AND deck-sourced runs (IS_CAPTURE=1 / IS_DECK=1) have no .schx to bundle --
# config.json's own schx=null says so for both, and $SCHX is just this script's schx-path
# default in that case, not a real file for this run.
[ "$HAS_SCHX" -eq 1 ] && cp "$SCHX" "$STAGE/"
# An acm dataset was rendered from the circuit file, not from $SCHX: ship it too (it may be $SCHX itself).
ACMOD="${SCHX%.*}.acmod"
if [ "$HAS_SCHX" -eq 1 ] && { [ "$BACKEND" = acm ] || [ "$BACKEND" = cm ]; } && [ "$ACMOD" != "$SCHX" ] && [ -f "$ACMOD" ]; then
  cp "$ACMOD" "$STAGE/"
fi

# Tone-response documentation: small-signal magnitude frequency response of the shipped
# composite, per tier, at each tone knob's min/max -- rendered through the real C++ product
# path (render_parametric) via Farina deconvolution. With --schx (passed here), it ALSO
# renders the circuit with the dataset's own renderer (acm or livespice) and overlays each
# tier's knob effect against that render + reports the per-knob fidelity error. Best-effort: needs the
# C++ binary (set RENDER_PARAMETRIC, or render_parametric on PATH / the fork's build/tools);
# the schx overlay additionally needs that renderer ($ACM_RUN, or $LIVESPICE_CLI). If
# the render binary is unavailable the tool prints a warning and exits 0; if only the renderer
# is missing it falls back to the model-only chart. Non-fatal on error too, so a broken
# chart never blocks a publish.
# Capture-sourced and deck-sourced runs have no .schx to overlay against -- plot_tone_response.py
# already falls back to a model-only chart when the schx/oracle side is unavailable, so just omit
# --schx rather than pointing it at a schx that isn't this run's source.
TONE_SCHX_ARGS=()
[ "$HAS_SCHX" -eq 1 ] && TONE_SCHX_ARGS=(--schx "$SCHX")

TONE_CHART=0
if "$PY_BIN" "$HERE/plot_tone_response.py" \
      --model  "$RUN.optimal.param.nam" \
      --dataset-config "$DS/config.json" \
      ${TONE_SCHX_ARGS[@]+"${TONE_SCHX_ARGS[@]}"} \
      --out    "$STAGE/tone_response.svg" \
      --summary "$STAGE/tone_response.md" && [ -f "$STAGE/tone_response.svg" ]; then
  TONE_CHART=1
  echo "==> tone-response chart: tone_response.svg"
else
  echo "==> tone-response chart skipped (render_parametric unavailable or errored)"
fi

if [ "$HAS_SCHX" -eq 1 ]; then
  SCHX_REPO="$(git -C "$(dirname "$SCHX")" rev-parse --show-toplevel)"
  SCHX_REV="$(git -C "$SCHX_REPO" rev-parse --short HEAD)"
else
  # No schematic for a capture-sourced or deck-sourced run -- see PROVENANCE_LINE below for
  # what's shown instead.
  SCHX_REPO=""
  SCHX_REV=""
fi
CODE_REV="$(git -C "$HERE" rev-parse --short HEAD)"

LAST_I=$((NTIERS - 1))
FULL_ESR="${ESRS[$LAST_I]}"
# NB: "${arr[*]}" joins on the FIRST CHARACTER of IFS only, so IFS=', ' gives ",".
# Join explicitly instead.
join_with() { local sep="$1"; shift; local out=""; local x
  for x in "$@"; do out="${out:+$out$sep}$x"; done; printf '%s' "$out"; }
WIDTH_LIST="$(join_with ', ' "${WIDTHS[@]}")"
CH_SUM="$(join_with 'ch + ' "${WIDTHS[@]}")ch"
KNOB_LIST="$(join_with ', ' "${KNOBS[@]}")"
# Open-ended SGDR runs carry epochs=0 (no fixed budget) -- describe them honestly, not "of 0".
STOPPED=""
if [ "$PLANNED" = "0" ] || [ "$PLANNED" = "?" ]; then
  # Don't claim HOW it stopped (manual `touch STOP` vs. the --stale-cycles auto-stop) --
  # param_train.py doesn't persist the stop reason anywhere this script can read (only prints it
  # to the run's own stderr log), so asserting "manually" here would be a guess stated as fact.
  EPOCHS_LINE="open-ended SGDR (restart every 50 epochs) — no fixed budget, stopped at epoch $LAST"
  REACHED="**epoch $LAST** (open-ended SGDR run — no fixed epoch budget)"
else
  EPOCHS_LINE="epochs $PLANNED planned"
  REACHED="**epoch $LAST of $PLANNED**"
  [ "$LAST" != "$PLANNED" ] && STOPPED="**The run was stopped at epoch $LAST of $PLANNED.**"
fi

# per-tier table rows (generated — works for any number of tiers)
tier_rows=""; esr_rows=""
for i in $(seq 0 $LAST_I); do
  t="${TIERS[$i]}"; w="${WIDTHS[$i]}"; e="${ESRS[$i]}"; ep="${EPOCHS[$i]}"
  tier_rows="$tier_rows| \`${PREFIX}_best_$t.param.nam\` | snapshot @ $t-best (${w}ch) | $ep | $e |
"
  esr_rows="$esr_rows| $t | ${w}ch | $e | $ep |
"
done
best_eps="$(IFS='/'; echo "${EPOCHS[*]}")"
esr_inline=""
for i in $(seq 0 $LAST_I); do esr_inline="${esr_inline:+$esr_inline · }${TIERS[$i]} ${ESRS[$i]}"; done

# The framing depends on what the CURRENTLY published bundle (if any) was trained as -- and it is
# DETECTED, not assumed. "Supersedes the residual-head bundles / first correct forward" is only true
# if the prior bundle was actually residual. Once a circuit has migrated to skip (as Large Muffin did on
# 2026-07-13), a newer run merely fits the SAME forward better and the prior skip run IS a valid
# baseline; claiming otherwise would be a false provenance claim in a permanent record. So read the
# prior bundle's head_mode rather than treating "a bundle exists" as "residual".
CIRCDIR="$MODELS/$CATEGORY/$CIRCUIT"
PRIOR_STATE=none
if [ -d "$CIRCDIR" ] && [ -n "$(ls -A "$CIRCDIR" 2>/dev/null)" ]; then
  # A variant-keyed circuit's CURRENT pointer is CURRENT.<variant> (models-repo add-run.sh's own
  # convention -- see its "A device with SWITCHES needs a --variant" comment), not the bare
  # CURRENT -- that file doesn't even exist for such a circuit (confirmed: a real switched amp's
  # entry has only CURRENT.rock-2knob on disk, no bare CURRENT). Falling back to bare CURRENT keeps this working for
  # switchless/no-variant circuits, unchanged.
  _cur="$(cat "$CIRCDIR/CURRENT${VARIANT:+.$VARIANT}" 2>/dev/null || cat "$CIRCDIR/CURRENT" 2>/dev/null || true)"
  _pn=""
  [ -n "$_cur" ] && _pn="$(ls "$CIRCDIR/$_cur"/*optimal*.param.nam "$CIRCDIR/$_cur"/*best_full*.param.nam 2>/dev/null | head -1 || true)"
  if [ -n "$_pn" ]; then
    PRIOR_STATE="$("$PY_BIN" - "$_pn" 2>/dev/null <<'PYX'
import json, sys
d = json.load(open(sys.argv[1]))
subs = d.get("config", {}).get("submodels", [])
modes = set()
for s in subs:
    modes.add(s.get("model", {}).get("config", {}).get("parametric", {}).get("head_mode"))
if not subs:                                   # single-model (non-container) .nam
    modes.add(d.get("config", {}).get("parametric", {}).get("head_mode"))
print("skip" if modes == {"skip"} else "residual" if "residual" in modes else "unknown")
PYX
)" || PRIOR_STATE=unknown
    [ -n "$PRIOR_STATE" ] || PRIOR_STATE=unknown
  elif [ -n "$_cur" ]; then
    # A CURRENT pointer exists for this variant but its .nam couldn't be located -- a genuinely
    # broken/unreadable state, not "no prior release". Flag it rather than silently calling this
    # a first release.
    PRIOR_STATE=unknown
  fi
  # else: no CURRENT/CURRENT.<variant> pointer found at all -- correctly "none" (first release of
  # THIS variant), even though the circuit directory has content from a SIBLING variant's release.
fi
echo "==> prior published bundle for $CIRCUIT: $PRIOR_STATE"

CAUSAL='- The head is **strictly causal** (left-padded, K−1) — **zero added latency**, so the model
  stays sample-aligned when summed with parallel paths (no comb filtering).'

case "$PRIOR_STATE" in
  residual)
    supersede_section='## Supersedes the residual-head bundles — this is the first CORRECT forward
Earlier bundles for this circuit were trained with a **residual-only** head while the
product renders **skip-accumulating** (== NAM standard). They compute different functions
from the same weights, so their reported ESRs did not reflect in-product sound. This run
trains the skip head directly:

- `config.parametric.head_mode = "skip"`, `schema_version = 1` on every tier.
'"$CAUSAL"'
- The ESRs below are therefore measured under the **same forward the product runs**.
  Earlier bundles'"'"' ESRs are **not** a valid baseline for these numbers.'
    reading_section='## Reading these numbers
These are the first '"$CIRCUIT_NAME"' ESRs measured under the **correct forward**
(skip-accumulating, matching the product). The residual-head bundles reported numbers under
a forward that never ships, so **they are not a valid baseline** — a tier that looks "worse"
than an older run is not necessarily a regression; the two were never measuring the same thing.'
    ;;
  skip)
    supersede_section='## Supersedes the previous skip-head bundle
The current published bundle for this circuit was **already** trained on the correct
**skip-accumulating** forward (== NAM standard) with a strictly causal head; this run uses the
identical forward and simply fits it better:

- `config.parametric.head_mode = "skip"`, `schema_version = 1` on every tier.
'"$CAUSAL"'
- ESRs are measured under the **same forward** as the previous bundle, so the numbers below are a
  like-for-like comparison — a genuine improvement, not a change in what "ESR" measures.'
    reading_section='## Reading these numbers
Measured under the same **skip-accumulating** forward as the previous '"$CIRCUIT_NAME"' bundle, so
these ESRs are directly comparable to it — lower is a genuine, like-for-like improvement. The
residual-vs-skip migration already happened in an earlier run, so no such caveat applies here.'
    ;;
  none)
    supersede_section='## First release for this circuit
`config.parametric.head_mode = "skip"`, `schema_version = 1` on every tier -- trained
directly against the skip-accumulating forward the product runs (== NAM standard), so
there is no residual-vs-skip baseline mismatch to call out here.

'"$CAUSAL"
    reading_section='## Reading these numbers
First release for this circuit — no earlier bundle exists, so there is no baseline
mismatch to flag. Trained directly against the skip-accumulating forward the product
runs (== NAM standard).'
    ;;
  *)  # bundle exists but head mode unreadable -- make NO residual-vs-skip claim either way
    supersede_section='## Supersedes the previous bundle for this circuit
`config.parametric.head_mode = "skip"`, `schema_version = 1` on every tier -- trained against the
skip-accumulating forward the product runs (== NAM standard). (The previous bundle'"'"'s head mode
could not be read, so no residual-vs-skip baseline claim is made here.)

'"$CAUSAL"
    reading_section='## Reading these numbers
Trained against the skip-accumulating forward the product runs (== NAM standard). The previous
bundle'"'"'s head mode could not be confirmed, so treat cross-run ESR comparisons with care.'
    ;;
esac

# Provenance line: a real .schx + git revision for a schx-sourced run, an ngspice-deck/
# ltspice-deck module for a deck-sourced one (IS_DECK -- a real circuit simulation, just not a
# LiveSPICE .schx), or the source .nam captures' own gear metadata for a capture-sourced one
# (IS_CAPTURE, see facts.py) -- there is no schematic to cite for the latter two, config.json
# already records that as schx=null for both, but they must not be conflated: a deck run
# printed through the capture branch would falsely claim "real captured .nam files (not a
# circuit simulation)" for a run that IS a circuit simulation (confirmed 2026-09-21, Boss OD-3).
if [ "$HAS_SCHX" -eq 1 ]; then
  PROVENANCE_LINE="- **Schematic:** \`parametric-devices @ $SCHX_REV\` — \`$(basename "$SCHX")\`."
elif [ "$IS_DECK" -eq 1 ]; then
  PROVENANCE_LINE="- **Source:** \`$BACKEND\` circuit simulation — module \`$CIRCUIT_NAME\` (parametric-devices, no \`.schx\`; deck backends render from a Python-defined netlist, not a LiveSPICE schematic) — $GEAR_MAKE $GEAR_MODEL ($GEAR_TYPE)."
else
  PROVENANCE_LINE="- **Source:** $N_SOURCE_FILES real captured \`.nam\` files (not a circuit simulation) — $GEAR_MAKE $GEAR_MODEL ($GEAR_TYPE)."
fi

# ---------------------------------------------------------------------------
# 6. MANIFEST.md
# ---------------------------------------------------------------------------
{
cat <<EOF
# $CIRCUIT_NAME — ${NTIERS}-tier slimmable parametric NAM (skip + causal head)

One SlimmableContainer holding **$CH_SUM** tiers, FiLM-conditioned on ${#KNOBS[@]} knobs.

$supersede_section

## Provenance
$PROVENANCE_LINE
- **Training code:** \`parametric-nam @ $CODE_REV\`.
- **Backend:** \`$BACKEND\`, \`--oversample $OVERSAMPLE\`.

## Circuit / knobs
- **Parameters (${#KNOBS[@]}):** \`$KNOB_LIST\`.  **Fixed:** \`$FIXED\`.

## Dataset
- **Grid:** $NCOMBO combinations. Input \`$INPUT_WAV\`$RECIPE_NOTE.
  See \`dataset_config.json\` / \`dataset_params.csv\`.

## Training
- Slimmable A2, widths **[$WIDTH_LIST]**, FiLM, **skip + causal head**.
- $EPOCHS_LINE, batch $BATCH, lr $LR (cosine), crop-len $CROP, repeats $REPEATS.
  No early stopping (removed 2026-07-19 -- it fired once and cost a 17-22% improvement
  from a cosine tail it cut short). Apple Silicon (MPS).
EOF
[ -n "$STOPPED" ] && echo "- $STOPPED"
cat <<EOF

## Models in this bundle
| file | tier(s) | best epoch(s) | ESR |
|---|---|---|---|
| **\`${PREFIX}_optimal.param.nam\`** | composite ($CH_SUM) | $best_eps | $esr_inline |
$tier_rows
Recommended: **\`${PREFIX}_optimal.param.nam\`** — every tier at its own best epoch.

> **How the composite was made.** $( if [ "$TRAINER_BACKEND" = cpu ] && [ "${#TIERS[@]}" -eq 1 ]; then echo "Single tier: the optimal container is that tier's own best-epoch snapshot, copied unchanged."; elif [ "$TRAINER_BACKEND" = cpu ]; then echo "pnam-train wrote this container itself: each tier at its own best epoch, spliced into one file at the end of the run."; else echo "$( [ -n "$STOPPED" ] && echo "The run was stopped before its own compose step, so this container was spliced afterwards" || echo "This container was spliced" ) from the per-tier checkpoints (\`export_checkpoint.py --compose\`) — the identical operation \`param_train.py\` performs at the end of a completed run, and valid for the same reason (slimmable tiers share no weights; every state key lives under a tier prefix)."; fi )
>
> $COMPOSITE_NOTE

See \`ESR_RECORD.md\` and \`reproduce.sh\`.
EOF
[ -n "$BLURB" ] && { echo; echo "## Circuit notes"; echo; cat "$BLURB"; }
} > "$STAGE/MANIFEST.md"

# RECORD THE ABSENCE, NOT JUST THE PRESENCE. The tone chart is best-effort and exits 0 when
# render_parametric is missing, so a release could ship with the C++ product path unexercised
# and nothing in the artifact saying so -- visible only in console scrollback nobody keeps.
# That is the same shape as ab_realtime_playback.py being dead for months: a check nobody can
# run looks exactly like a check that passed. setup.sh now locates/builds the binary.
if [ "$TONE_CHART" -eq 0 ]; then
  {
    echo
    echo "## Tone response — NOT GENERATED"
    echo
    echo "\`render_parametric\` was unavailable when this bundle was staged, so the C++ product"
    echo "path was not exercised for this release. Set \`\$RENDER_PARAMETRIC\` (or run"
    echo "\`setup.sh\`, which locates or builds it) and re-stage to produce the chart."
  } >> "$STAGE/MANIFEST.md"
fi

# Tone-response section (only if the chart was generated above).
if [ "$TONE_CHART" -eq 1 ]; then
  {
    echo
    echo "## Tone response (small-signal)"
    echo
    echo "Magnitude frequency response of \`${PREFIX}_optimal.param.nam\`, measured through the"
    echo "C++ product path with Farina deconvolution (immune to the sweep's HF energy taper;"
    echo "distortion products time-separated out). When the dataset's renderer (acm or livespice) was"
    echo "available, the chart overlays each tier's knob effect against the circuit as that renderer"
    echo "simulates it and the table reports per-knob error; otherwise it is the model's own response."
    echo "Drive held low so the curves reflect EQ shaping, not distortion. See \`tone_response.svg\`."
    echo
    cat "$STAGE/tone_response.md"
  } >> "$STAGE/MANIFEST.md"
fi

# ---------------------------------------------------------------------------
# 7. ESR_RECORD.md
# ---------------------------------------------------------------------------
cat > "$STAGE/ESR_RECORD.md" <<EOF
# ESR record — $CIRCUIT_NAME, ${NTIERS}-tier [$WIDTH_LIST], skip + causal head

ESR = error-to-signal ratio (val split), from \`metrics.csv\`.
Reached $REACHED.

| tier | width | ESR | best epoch |
|---|---|---:|---|
$esr_rows
Recommended file: **\`${PREFIX}_optimal.param.nam\`** (composite — each tier at its own best epoch).

$COMPOSITE_NOTE

$reading_section

The head is **strictly causal** — 0 added latency (validated: Python↔C++ A/B corr 1.000000,
ESR 2.0e-12, lag 0).
EOF

# ---------------------------------------------------------------------------
# 8. reproduce.sh
# ---------------------------------------------------------------------------
if [ "$HAS_SCHX" -eq 1 ]; then
  REPRO_PROV_LINE="#   schematic : parametric-devices @ $SCHX_REV  ($(basename "$SCHX"))"
elif [ "$IS_DECK" -eq 1 ]; then
  REPRO_PROV_LINE="#   source    : $BACKEND circuit simulation -- module $CIRCUIT_NAME (parametric-devices, no .schx)"
else
  REPRO_PROV_LINE="#   source    : $N_SOURCE_FILES real captured .nam files -- $GEAR_MAKE $GEAR_MODEL"
fi
cat > "$STAGE/reproduce.sh" <<EOF
#!/usr/bin/env bash
# Reproduce $CIRCUIT_NAME — ${NTIERS}-tier slimmable [$WIDTH_LIST], skip + causal head.
#
# Provenance (see MANIFEST.md):
$REPRO_PROV_LINE
#   code      : parametric-nam  @ $CODE_REV
#   backend   : $BACKEND, --oversample $OVERSAMPLE
#
$( [ -n "$STOPPED" ] && echo "# The published bundle stopped at epoch $LAST/$PLANNED; this runs the full schedule." )
# Expect roughly: $esr_inline
set -euo pipefail

SPICE_TO_NAM="\${SPICE_TO_NAM:-\$HOME/work/parametric-nam}"
OUT="\${OUT:-\$HOME/work/tmp/${PREFIX}_rerun}"
cd "\$SPICE_TO_NAM"

# --config resolves against THIS script's directory: the config is bundled beside it, so the
# command works from any checkout on any machine. --dataset-dir is overridable for the same
# reason -- the original absolute path is recorded in MANIFEST.md, not baked in here.
python run_pipeline.py --config "\$(cd "\$(dirname "\$0")" && pwd)/config.toml" \\
  --dataset-dir "\${DATASET:-\$HOME/work/tmp/${PREFIX}_ds}" \\
  --nam-output  "\$OUT.param.nam" \\
  --checkpoint-dir "\${OUT}_ckpt" \\
  --widths $WIDTHS_CSV \\
  --epochs $PLANNED
EOF
chmod +x "$STAGE/reproduce.sh"

# ---------------------------------------------------------------------------
# 5.5 STABILITY GATE. Refuse to release a model that blows up on its OWN trained grid.
#
# WHY THIS EXISTS (2026-09-17). Until today this script validated NAM version and head_mode
# and nothing about what the model actually DOES. A Mesa RED gain-master bundle published
# that morning passed every check here and then produced peaks of 17,671 -- roughly 19,600x
# the loudest content it was trained on -- on 9 of its 72 TRAINED knob combinations, against
# a real guitar DI. Its ESR was excellent and gave no hint: in a matched pair, the arm with
# the BEST accuracy (0.0289 per-combo) was also the WORST for stability (13/72), so training
# metrics carry no information about this failure mode. Only a scan finds it.
#
# HARD FAIL, not a warning. "Warn and continue" is functionally what existed before (nothing),
# and the broken bundle shipped anyway. --skip-stability is the deliberate override for when
# a human has looked at the finding and decided to publish regardless; it prints what it is
# skipping so the decision is recorded rather than silent.
#
# Scans the staged bundle, not the run directory, so it sees exactly what will be published --
# and so scan_film_runaway.py picks up dataset_params.csv (the exact trained combinations) and
# dataset_config.json (this device's own input.peak) from beside the .nam. Both were staged in
# step 5 above. Without them the scan falls back to a 0/1 hypercube at raw clip level, which
# probes knob values and amplitudes the model was never trained on and reports EXTRAPOLATION
# as instability -- that produced three false alarms in one afternoon's fleet scan.
# ---------------------------------------------------------------------------
# THE GATES MUST RUN THE PRODUCT'S ENGINE. Their ceiling is a statement about what plays, and what plays is NeuralAmpModelerCore
# (render_parametric), which ends every model in a 20 Hz DC blocker. The PyTorch fallback now applies the same blocker
# (core_infer.dc_block), but a release that quietly fell back to it on a machine with no core is not what was checked: the
# 5150 Lead passed the Studio's gates on PyTorch at 0.937 and read 1.022 (over the 1.0 ceiling) on the core. So a stability,
# strict or level gate with no render_parametric stops here; ALLOW_TORCH_GATES=1 is the deliberate override and is recorded.
CORE_BIN=$("$PY_BIN" -c "import sys; sys.path.insert(0, sys.argv[1]); import core_infer; print(core_infer.find_binary() or '')" "$HERE" 2>/dev/null || true)
if [ "$stability" -eq 1 ] && [ -z "$CORE_BIN" ]; then
  if [ "${ALLOW_TORCH_GATES:-0}" = "1" ]; then
    echo "==> GATES ON PYTORCH (ALLOW_TORCH_GATES=1): no render_parametric found -- the verdict is NOT the product's engine"
    ENGINE_NOTE="PyTorch with the DC blocker (no render_parametric; ALLOW_TORCH_GATES=1)"
  else
    echo "==> no render_parametric binary (set RENDER_PARAMETRIC=, put it on PATH, or build NeuralAmpModelerCore with" >&2
    echo "    -DNAM_NATIVE_ARCH=ON beside this repo). The gates judge the product's engine and will not fall back to PyTorch" >&2
    echo "    silently. To run them on PyTorch anyway, deliberately: ALLOW_TORCH_GATES=1" >&2
    exit 1
  fi
else
  echo "==> gates run on the core: ${CORE_BIN:-n/a}"
  ENGINE_NOTE="NeuralAmpModelerCore render_parametric"
fi
# A gate that fails leaves the staged bundle complete and indistinguishable from a good one (2026-12-24 review): mark it.
trap 'rc=$?; rm -rf "$TMPD"; if [ "$rc" -ne 0 ] && [ -d "${STAGE:-}" ]; then echo "the release gates did not pass (exit $rc): do not publish this bundle" > "$STAGE/GATES_FAILED"; fi' EXIT
STABILITY_REF="${STABILITY_REF:-$HERE/reference/film_runaway_reference.wav}"
# The stability scan saves every window's peak so the strict gate below does not recompute the first clip over the same corners
# (strict_gate.py --peaks-from reuses the file only if the model, clip, level and corners match, and says so when it does not).
PEAKS_FILE="$TMPD/stability_peaks.npz"
if [ "$stability" -eq 0 ]; then
  echo "==> STABILITY GATE SKIPPED (--skip-stability) -- this bundle is NOT known to be stable"
  STABILITY_NOTE="not run (--skip-stability)"
elif [ ! -f "$STABILITY_REF" ]; then
  echo "==> stability gate: no reference clip at $STABILITY_REF (set STABILITY_REF=)" >&2
  echo "    Refusing to pass a bundle as stable without scanning it. Use --skip-stability to" >&2
  echo "    publish anyway, deliberately." >&2
  exit 1
else
  echo "==> stability gate: scanning the staged bundle against $(basename "$STABILITY_REF") ..."
  SCAN_OUT="$TMPD/stability.txt"
  if ! "$PY_BIN" "$HERE/scan_film_runaway.py" --nam "$STAGE/${PREFIX}_optimal.param.nam" \
        --reference "$STABILITY_REF" --freq-probe 1 --peaks-out "$PEAKS_FILE" > "$SCAN_OUT" 2>&1; then
    : # non-zero exit just means flagged windows; the parse below decides
  fi
  sed 's/^/    /' "$SCAN_OUT" | tail -25
  if grep -q "EXTRAPOLATION" "$SCAN_OUT"; then
    echo "==> STABILITY GATE FAILED: the scan could not use this device's trained grid," >&2
    echo "    so its findings would be extrapolation rather than a verdict on the model." >&2
    echo "    Expected dataset_params.csv in the staged bundle -- step 5 should have copied it." >&2
    exit 1
  fi
  if grep -q "total flagged window" "$SCAN_OUT"; then
    echo "==> STABILITY GATE FAILED: this model produces anomalous output at combinations it" >&2
    echo "    was TRAINED on (see the scan above, and the frequency probe for whether it is" >&2
    echo "    transient-triggered or broadband)." >&2
    echo "    Remedy: retrain the affected tier with --spectral-norm (param_train.py), keeping" >&2
    echo "    clean tiers via --freeze-tiers + merge_tiers.py, then re-stage." >&2
    echo "    To publish regardless, re-run with --skip-stability." >&2
    exit 1
  fi
  # PASS needs the scan's own clean line: a scan that crashed prints neither a flag count nor "clean", and that is "could not run".
  if ! grep -q "all tiers clean" "$SCAN_OUT"; then
    echo "==> STABILITY GATE could not run -- the scan ended without a verdict (see the output above)." >&2
    exit 1
  fi
  echo "==> stability gate PASSED -- clean on every trained combination"
  STABILITY_NOTE="scanned clean against $(basename "$STABILITY_REF") on every trained combination"
fi

# ---------------------------------------------------------------------------
# 5.6 STRICT GATE (docs/release-criterion.md). Limiter OFF, every tier, every trained corner,
# both reference clips: a model fails if any raw output window exceeds 1.0. The release rule
# is that a model which passes only with the output limiter on has failed, so the limiter is
# disabled here regardless of what the bundle declares. Same --skip-stability override as 5.5.
# Exit status 2 from strict_gate.py means it could not run (no trained grid, bad bundle); that
# is a refusal, not a pass.
# ---------------------------------------------------------------------------
STRICT_REFS=("$HERE/reference/film_runaway_reference.wav" "$HERE/reference/film_runaway_reference_v2.wav")
if [ "$stability" -eq 0 ]; then
  echo "==> STRICT GATE SKIPPED (--skip-stability) -- this bundle is NOT known to be strict-stable"
  STRICT_NOTE="not run (--skip-stability)"
else
  for r in "${STRICT_REFS[@]}"; do
    if [ ! -f "$r" ]; then
      echo "==> strict gate: reference clip missing: $r" >&2
      echo "    Refusing to pass a bundle as strict-stable without both clips. Use --skip-stability" >&2
      echo "    to publish anyway, deliberately." >&2
      exit 1
    fi
  done
  echo "==> strict gate: limiter off, $(basename "${STRICT_REFS[0]}") + $(basename "${STRICT_REFS[1]}"), every trained corner ..."
  STRICT_OUT="$TMPD/strict.txt"
  strict_rc=0
  STRICT_PEAKS=()
  [ -f "$PEAKS_FILE" ] && STRICT_PEAKS=(--peaks-from "$PEAKS_FILE")
  "$PY_BIN" "$HERE/strict_gate.py" --nam "$STAGE/${PREFIX}_optimal.param.nam" \
      --reference "${STRICT_REFS[0]}" --reference "${STRICT_REFS[1]}" ${STRICT_PEAKS[@]+"${STRICT_PEAKS[@]}"} > "$STRICT_OUT" 2>&1 || strict_rc=$?
  sed 's/^/    /' "$STRICT_OUT" | tail -40
  case "$strict_rc" in
    0) echo "==> strict gate PASSED -- every trained corner, both clips, limiter off"
       STRICT_NOTE="strict gate passed (limiter off, both reference clips, every trained corner; engine: ${ENGINE_NOTE:-unknown})" ;;
    1) if ! grep -q "STRICT GATE: FAIL" "$STRICT_OUT"; then
         echo "==> STRICT GATE could not run (exit 1, no verdict line) -- see the output above." >&2
         exit 1
       fi
       echo "==> STRICT GATE FAILED: raw output exceeds 1.0 at a trained combination with the" >&2
       echo "    limiter off. A model that needs the limiter to pass has failed (release criterion)." >&2
       echo "    To publish regardless, re-run with --skip-stability." >&2
       exit 1 ;;
    *) echo "==> STRICT GATE could not run (exit $strict_rc) -- see the output above." >&2
       exit 1 ;;
  esac
fi

# ---------------------------------------------------------------------------
# 5.7 LEVEL GATE (level_gate.py). Sweeps 1 kHz sines from -40 to 0 dBFS (0 dBFS = 1 V peak, the level hosts probe
# with) through every tier at the default knobs, the knob extremes and the trained combinations. FAILS a model whose
# output grows faster than its input (a runaway) or whose raw peak exceeds 2.0. Added 2026-12-20: the Mark V passed 5.5 and
# 5.6 at its trained 0.53 V peak but gives +143 dB RMS at -1 dBFS; Chainsmith's analysis probes exactly there, averages the
# gain into `gainDB` and normalizes by it, so one blown-up reading made the model ~40 dB too quiet (dynamic range read
# 148.7 dB; the next highest model: 50.7). Metadata cannot compensate for that. Same --skip-stability override.
# Exit status 2 means it could not run; that is a refusal, not a pass.
# ---------------------------------------------------------------------------
if [ "$stability" -eq 0 ]; then
  echo "==> LEVEL GATE SKIPPED (--skip-stability) -- this bundle is NOT known to behave up to 0 dBFS"
  LEVEL_NOTE="not run (--skip-stability)"
else
  echo "==> level gate: 1 kHz sines -40..0 dBFS (1 V peak), every tier, default/extreme/trained knobs ..."
  LEVEL_OUT="$TMPD/level.txt"
  level_rc=0
  "$PY_BIN" "$HERE/level_gate.py" --nam "$STAGE/${PREFIX}_optimal.param.nam" > "$LEVEL_OUT" 2>&1 || level_rc=$?
  sed 's/^/    /' "$LEVEL_OUT" | tail -30
  case "$level_rc" in
    0) echo "==> level gate PASSED -- compressive and bounded up to 0 dBFS"
       LEVEL_NOTE="level gate passed (1 kHz sines -40..0 dBFS, every tier; compressive and bounded at 1 V peak)" ;;
    1) if ! grep -q "LEVEL GATE: FAIL" "$LEVEL_OUT"; then
         echo "==> LEVEL GATE could not run (exit 1, no verdict line) -- see the output above." >&2
         exit 1
       fi
       echo "==> LEVEL GATE FAILED: the model expands or blows up between -40 and 0 dBFS (a 1 V peak input)." >&2
       echo "    Hosts that probe it there will mis-normalize it. Remedy: retrain with hotter input in the excitation" >&2
       echo "    and/or --spectral-norm. To publish regardless, re-run with --skip-stability." >&2
       exit 1 ;;
    *) echo "==> LEVEL GATE could not run (exit $level_rc) -- see the output above." >&2
       exit 1 ;;
  esac
fi

# ---------------------------------------------------------------------------
# 5.8 BURST PROBE (burst_probe.py). Hard-gated tone bursts at every 1/12 octave from 80 to 6000 Hz, at every trained corner,
# at the device's trained input peak, through the core. FAILS a model whose raw output exceeds 2.0 on any of them. Added
# 2026-12-23: the Dartford 30 (Vox AC30) passed the strict and level gates and every scan, and gave 46-147 V on gated
# 2.7-2.9 kHz bursts (the circuit gives 0.4 V); the Orange gives 4.3 V at 1.6 kHz. Needs the core: it is 150 renders of 6 s per
# corner, hours on PyTorch, so with no render_parametric it is refused unless ALLOW_TORCH_GATES=1 (then recorded as not run).
# Exit status 2 means it could not run; that is a refusal, not a pass. Same --skip-stability override.
# ---------------------------------------------------------------------------
if [ "$stability" -eq 0 ]; then
  echo "==> BURST PROBE SKIPPED (--skip-stability) -- this bundle is NOT known to survive hard-gated bursts"
  BURST_NOTE="not run (--skip-stability)"
elif [ -z "$CORE_BIN" ]; then
  echo "==> BURST PROBE NOT RUN (ALLOW_TORCH_GATES=1, no render_parametric): this bundle is NOT known to survive hard-gated bursts"
  BURST_NOTE="not run (no render_parametric; ALLOW_TORCH_GATES=1)"
else
  echo "==> burst probe: hard-gated 80-6000 Hz bursts at 1/12 octave, trained input peak, every trained corner ..."
  BURST_OUT="$TMPD/burst.txt"
  burst_rc=0
  "$PY_BIN" "$HERE/burst_probe.py" --nam "$STAGE/${PREFIX}_optimal.param.nam" --render-parametric "$CORE_BIN" > "$BURST_OUT" 2>&1 || burst_rc=$?
  sed 's/^/    /' "$BURST_OUT" | tail -30
  case "$burst_rc" in
    0) echo "==> burst probe PASSED -- no gated burst or held level up to the trained input level exceeds 2.0"
       BURST_NOTE="burst probe passed (hard-gated 80-6000 Hz bursts, 1/12 octave, trained input peak, every trained corner; engine: ${ENGINE_NOTE:-unknown})" ;;
    1) if ! grep -q "BURST PROBE: FAIL" "$BURST_OUT"; then
         echo "==> BURST PROBE could not run (exit 1, no verdict line) -- see the output above." >&2
         exit 1
       fi
       echo "==> BURST PROBE FAILED: a hard-gated tone burst at or below the trained input level drives the raw output" >&2
       echo "    above 2.0 at a trained combination. Remedy: retrain with the dense gated bursts in the excitation" >&2
       echo "    (prepare_excitation.py adds them by default). To publish regardless, re-run with --skip-stability." >&2
       exit 1 ;;
    *) echo "==> BURST PROBE could not run (exit $burst_rc) -- see the output above." >&2
       exit 1 ;;
  esac
fi

# RECORD WHAT RAN. The *_NOTE strings above were assigned and never written anywhere, so a --skip-stability bundle or one gated on
# PyTorch looked exactly like a fully gated one (2026-12-24 review). MANIFEST.md is written before the gates, so append.
{
  echo
  echo "## Gate results"
  echo
  echo "- stability scan: ${STABILITY_NOTE:-not recorded}"
  echo "- strict gate: ${STRICT_NOTE:-not recorded}"
  echo "- level gate: ${LEVEL_NOTE:-not recorded}"
  echo "- burst and held-level probe: ${BURST_NOTE:-not recorded}"
  echo "- engine: ${ENGINE_NOTE:-not recorded}"
  echo "- scope: only \`${PREFIX}_optimal.param.nam\` was gated. The \`${PREFIX}_best_<tier>.param.nam\` files are each tier's own"
  echo "  best epoch and were NOT scanned or gated; use the optimal file."
} >> "$STAGE/MANIFEST.md"

echo "==> bundle ready at $STAGE:"
ls -1 "$STAGE" | sed 's/^/      /'

# ---------------------------------------------------------------------------
# That's the whole job -- this script never touches git or any other repo.
# Publishing $STAGE into some archive (parametric-nam-models-style or your own) is a
# separate, optional step. If you have a parametric-nam-models-style archive's own
# add-run.sh (--release/--category/--circuit/--schx-repo/--variant/--commit/--push),
# here's the command it would need, for reference -- not run automatically:
# ---------------------------------------------------------------------------
if [ "$HAS_SCHX" -eq 1 ]; then
  args=(--release "$STAGE" --category "$CATEGORY" --circuit "$CIRCUIT" --schx-repo "$SCHX_REPO")
else
  # add-run.sh's --capture-source only ever meant "no schx to validate against devices.toml,
  # skip that check" (confirmed by reading it, 2026-09-21) -- true for a deck-sourced run too,
  # even though the flag's NAME says "capture". Reused here rather than inventing an unverified
  # --deck-source flag that script doesn't actually have; if add-run.sh's own output text ever
  # asserts "real capture" specifically (not just "no schx"), it needs the same IS_DECK-vs-
  # IS_CAPTURE split this file just got.
  args=(--release "$STAGE" --category "$CATEGORY" --circuit "$CIRCUIT" --capture-source)
fi
[ -n "$VARIANT" ] && args+=(--variant "$VARIANT")
echo
echo "==> to publish into a parametric-nam-models-style archive:"
echo "    <path-to-your-archive>/add-run.sh ${args[*]} [--commit] [--push]"
echo
echo "    NOTE: HISTORY.md's table has only 'ESR full' and 'ESR lite' columns, so any"
echo "    middle tiers (${TIERS[*]}) are recorded in ESR_RECORD.md / MANIFEST.md only."
