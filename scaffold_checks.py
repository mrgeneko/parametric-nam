#!/usr/bin/env python3
"""Checks that look at a circuit's knob space BEFORE hours of rendering and training are spent on it.

WHY (2026-12-21). The Dumble OD124 retrain-from-scratch dataset (8 knobs, 1000 combinations) spanned 55 dB of
output level: its all-min corner (every knob at 0.1) came out 30 dB quieter than any other combination, and the
trained model could not reproduce it (level gate: raw peak 4.7 against a ceiling of 2; per-combination ESR 20).
Nothing caught it until a 22 h run had finished. The same run had 8 knobs and 2.4 sample points per knob axis, and
six of those knobs moved the output by under 2 dB. All three facts were available from the saturation sweeps
prepare_excitation.py already renders at every corner; this module reads them.

Pure functions, no rendering, no numpy needed except where noted. Every check returns data plus a human message and
is advisory: a 40 dB level spread can be the amp's real Master range, so these warn with the numbers and name the
knob, they never block.
"""
import math

from knob_classify import TONE_LIKE_KINDS, classify

REF_INPUTS_V = (0.1, 0.5, 1.0)       # 200 Hz probe input amplitudes the level checks read the sweep curve at
WARN_BELOW_MEDIAN_DB = 30.0           # a corner this far below the median corner output is flagged
WARN_BELOW_LOUDEST_DB = 40.0          # ... or this far below the loudest
MIN_KNOB_SWING_DB = 2.0               # a knob moving the 200 Hz output by less than this, at every probe level, is flagged
MIN_POINTS_PER_AXIS = 3.0
OUTLIER_BELOW_MEDIAN_DB = 25.0        # post-render: a combination this far below the median RMS


def _db(x):
    return 20.0 * math.log10(max(x, 1e-12))


def output_at(curve, v):
    """Output RMS at input amplitude `v`, log-log interpolated on a saturation curve [(in_v, out_rms), ...].
    None when `v` lies outside the curve's input range (no extrapolation)."""
    pts = sorted((a, r) for a, r in curve if a > 0 and r > 0)
    if len(pts) < 2 or v < pts[0][0] or v > pts[-1][0]:
        return None
    for (a0, r0), (a1, r1) in zip(pts, pts[1:]):
        if a0 <= v <= a1:
            if a1 == a0:
                return r0
            t = (math.log(v) - math.log(a0)) / (math.log(a1) - math.log(a0))
            return math.exp(math.log(r0) + t * (math.log(r1) - math.log(r0)))
    return None


RAIL_CAP_V = 4.0   # physical input cap for the rail search (decided 2026-12-26)


def level_probe(sat):
    """The per-corner record kept from a find_saturation_point result: output level (dB) at each reference input and at
    the ceiling. None when the sweep has no curve."""
    if not sat or not sat.get("curve"):
        return None
    out = {}
    for v in REF_INPUTS_V:
        r = output_at(sat["curve"], v)
        if r is not None:
            out["%g" % v] = round(_db(r), 2)
    ceil = sat.get("ceiling_rms")
    if ceil:
        out["ceiling"] = round(_db(ceil), 2)
        # rail_v: the lowest input (V) at which the output reaches 99% of this corner's own ceiling. The
        # level-setting rule uses the worst corner's rail as its ceiling term (docs/level-policy-findings.md).
        pts = sorted((a, r) for a, r in sat["curve"] if a and r is not None)
        rail = next((a for a, r in pts if r >= 0.99 * ceil), None)
        # Only a rail at or below RAIL_CAP_V counts (4 V, chosen 2026-12-26): above that the input is not a
        # physical level and the corner is flagged unresolved instead of recorded at the sweep top.
        if rail is not None and rail <= RAIL_CAP_V:
            out["rail_v"] = round(rail, 6)
        else:
            out["rail_v"] = None
            out["rail_unresolved"] = True
    return out or None


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def level_spread(rows, key="0.5"):
    """Output level (dB, `key` = a reference input in volts or "ceiling") across the corners that have a probe.
    Returns {spread_db, median_db, loudest_db, flagged:[{corner, db, below_median, below_loudest}]} or None."""
    pts = [(r["corner"], r["level_probe"][key]) for r in rows if r.get("level_probe") and key in r["level_probe"]]
    if len(pts) < 3:
        return None
    dbs = [d for _, d in pts]
    med, top = _median(dbs), max(dbs)
    flagged = [dict(corner=c, db=d, below_median=round(med - d, 1), below_loudest=round(top - d, 1))
               for c, d in pts if med - d >= WARN_BELOW_MEDIAN_DB or top - d >= WARN_BELOW_LOUDEST_DB]
    flagged.sort(key=lambda f: f["db"])
    return dict(key=key, spread_db=round(top - min(dbs), 1), median_db=round(med, 1), loudest_db=round(top, 1),
                quietest_db=round(min(dbs), 1), n=len(pts), flagged=flagged)


def knob_swings(rows, knob_ranges):
    """Per knob: how far the 200 Hz output moves between the knob's min and max with every other knob held at a
    min/max corner (paired hypercube corners), median over the pairs, per probe level. Tone knobs (hi/lo/mid) are
    reported but marked `tone`: a 200 Hz probe says little about them. Returns {knob: {swing_db, by_level, pairs, tone}}."""
    names = list(knob_ranges)
    lo = {n: min(knob_ranges[n]) for n in names}
    hi = {n: max(knob_ranges[n]) for n in names}

    def corner_key(params):
        key = []
        for n in names:
            v = params.get(n)
            if v is None:
                return None
            if math.isclose(v, lo[n], abs_tol=1e-9):
                key.append(0)
            elif math.isclose(v, hi[n], abs_tol=1e-9):
                key.append(1)
            else:
                return None
        return tuple(key)

    table = {}
    for r in rows:
        k = corner_key(r.get("params") or {})
        if k is not None and r.get("level_probe"):
            table[k] = r["level_probe"]
    out = {}
    for i, n in enumerate(names):
        by_level = {}
        for lvl in ["%g" % v for v in REF_INPUTS_V] + ["ceiling"]:
            diffs = []
            for k, probe in table.items():
                if k[i] == 0:
                    k1 = k[:i] + (1,) + k[i + 1:]
                    if k1 in table and lvl in probe and lvl in table[k1]:
                        diffs.append(abs(table[k1][lvl] - probe[lvl]))
            if diffs:
                by_level[lvl] = round(_median(diffs), 1)
        kind = classify(n)[0]
        out[n] = dict(swing_db=max(by_level.values()) if by_level else None, by_level=by_level,
                      pairs=len([1 for k in table if k[i] == 0]), tone=kind in TONE_LIKE_KINDS)
    return out


def points_per_axis(combinations, knobs):
    return combinations ** (1.0 / knobs) if combinations > 0 and knobs > 0 else 0.0


def dimension_note(knobs, combinations=None, budgets=(500, 1000)):
    """A warning string when the knob count leaves too few sample points per knob axis, else None. With `combinations`
    it judges that count; without it, the usual 500 and 1000 budgets."""
    counts = [combinations] if combinations else list(budgets)
    worst = min(points_per_axis(c, knobs) for c in counts)
    if worst >= MIN_POINTS_PER_AXIS:
        return None
    detail = ", ".join("%d combinations = %.1f points per knob" % (c, points_per_axis(c, knobs)) for c in counts)
    return ("%d knobs: %s. Below about %.0f points per axis almost every combination is a corner or an edge and the "
            "model must interpolate a space it barely sampled (the 4-knob amps trained at about 4.6 points per axis "
            "reached median ESR 0.006-0.014; the 7- and 8-knob ones at about 2.5 reached 0.033). Fix the knobs that "
            "barely change the sound at a default instead of training on them." % (knobs, detail, MIN_POINTS_PER_AXIS))


def format_report(rows, knob_ranges, combinations=None):
    """Printable lines for prepare_excitation.py: level spread, knob swings, dimensionality. Returns (lines, record)
    where `record` is what goes in the recipe's sizing block."""
    lines, record = [], {}
    ls = level_spread(rows)
    if ls:
        record["level_spread"] = ls
        lines.append("  level check (200 Hz, 0.5 V in): output spans %.1f dB across %d corners (median %.1f, loudest %.1f, "
                     "quietest %.1f dB)" % (ls["spread_db"], ls["n"], ls["median_db"], ls["loudest_db"], ls["quietest_db"]))
        for f in ls["flagged"][:6]:
            lines.append("    WARNING %s: %.1f dB, %.0f dB below the median corner (%.0f below the loudest) -- a model "
                         "has to reproduce a near-silent output here; consider a higher lower bound on the knob(s) that "
                         "make it so" % (f["corner"], f["db"], f["below_median"], f["below_loudest"]))
    sw = knob_swings(rows, knob_ranges)
    if sw:
        record["knob_swing_db"] = {n: v["swing_db"] for n, v in sw.items()}
        lines.append("  knob sensitivity (200 Hz output swing, min -> max, paired corners):")
        for n, v in sorted(sw.items(), key=lambda kv: -(kv[1]["swing_db"] or 0)):
            if v["swing_db"] is None:
                lines.append("    %-12s not measured" % n)
            elif v["tone"]:
                lines.append("    %-12s %5.1f dB  (tone knob: a 200 Hz probe says little about it; not judged)" % (n, v["swing_db"]))
            elif v["swing_db"] < MIN_KNOB_SWING_DB:
                lines.append("    %-12s %5.1f dB  WARNING barely moves the output at any probe level; candidate to fix at a "
                             "default (check distortion, not just level, before dropping it)" % (n, v["swing_db"]))
            else:
                lines.append("    %-12s %5.1f dB" % (n, v["swing_db"]))
    dn = dimension_note(len(knob_ranges), combinations)
    if dn:
        record["dimension_note"] = dn
        lines.append("  WARNING " + dn)
    return lines, record


def render_outliers(rms_db, below_median=OUTLIER_BELOW_MEDIAN_DB):
    """After rendering: combinations whose output RMS (dB) is far below the median. `rms_db` = {idx: dB}.
    Returns (median_db, [(idx, db, below)]) sorted quietest first."""
    if len(rms_db) < 5:
        return None, []
    med = _median(list(rms_db.values()))
    flagged = sorted(((i, d, med - d) for i, d in rms_db.items() if med - d >= below_median), key=lambda t: t[1])
    return med, flagged


# ---------------------------------------------------------------------------------------------------------------
# Lower-bound ramp: what happens to the output level as ONE knob approaches its lower bound.
# ---------------------------------------------------------------------------------------------------------------
RAMP_STEPS = 6
RAMP_PROBE_FRACS = (0.05, 0.15, 0.5)  # ladder as fractions of max(centre onset, RAMP_ONSET_FLOOR_V)
RAMP_ONSET_FLOOR_V = 0.02             # the measured onset is often the sweep floor (0.005 V), not a true onset
RAMP_PROBE_V = tuple(round(RAMP_ONSET_FLOOR_V * f, 6) for f in RAMP_PROBE_FRACS)   # 0.001, 0.003, 0.01 V when no onset is known
RAMP_ZERO_WARN_DB = 20.0             # a knob's true zero this far below its trained lower bound
RAMP_WARN_BELOW_MID_DB = 20.0        # level at the lower bound this far under the knob's mid value
RAMP_STEEP_FACTOR = 2.0              # first step steeper than this x the average slope over the range
RAMP_COMBINED_FLOOR_DB = 30.0        # sum of per-knob drops at the lower bounds (worst-case all-low corner)


def ramp_values(lo, hi, steps=RAMP_STEPS):
    return [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]


def ramp_analysis(ramps):
    """`ramps` = {knob: {probe_v: [(knob_value, level_db_or_None), ...]}} (values ascending from the lower bound).
    Per knob: the probe with the largest drop (lower bound vs mid value) and its curve. Also the combined all-low floor:
    for each probe level, the sum over knobs of that SAME probe's drop; the worst probe is reported."""
    out, by_probe = {}, {}
    for knob, per_v in ramps.items():
        best = None
        for v, pts in per_v.items():
            pts = [(x, d) for x, d in pts if d is not None]
            if len(pts) < 3:
                continue
            xs = [x for x, _ in pts]
            lo_db, mid_db = pts[0][1], pts[len(pts) // 2][1]
            drop = mid_db - lo_db
            span = xs[-1] - xs[0]
            first = (pts[1][1] - pts[0][1]) / max(xs[1] - xs[0], 1e-9)
            avg = (pts[-1][1] - pts[0][1]) / max(span, 1e-9)
            by_probe[v] = by_probe.get(v, 0.0) + max(drop, 0.0)
            rec = dict(probe_v=v, lo_value=xs[0], lo_db=round(lo_db, 1), mid_db=round(mid_db, 1),
                       drop_below_mid_db=round(drop, 1), first_step_db_per_unit=round(first, 1),
                       avg_db_per_unit=round(avg, 1),
                       curve=[(round(x, 4), round(d, 1)) for x, d in pts],
                       drop_by_probe={})
            rec["cliff"] = (drop >= RAMP_WARN_BELOW_MID_DB
                            or (avg > 1.0 and first > RAMP_STEEP_FACTOR * avg and drop >= 6.0))
            if best is None or drop > best["drop_below_mid_db"]:
                best = rec
        if best:
            best["drop_by_probe"] = {("%.3g" % v): round(max(
                (pts[len(pts) // 2][1] - pts[0][1]) if len([1 for _, d in pts if d is not None]) >= 3 else 0.0, 0.0), 1)
                for v, pts in ((v, [(x, d) for x, d in pp if d is not None]) for v, pp in per_v.items()) if pts}
            out[knob] = best
    combined = max(by_probe.values()) if by_probe else 0.0
    worst_probe = max(by_probe, key=by_probe.get) if by_probe else None
    out["__combined_probe_v__"] = worst_probe
    return out, round(combined, 1)


def suggest_lower_bound(curve, max_drop_db=RAMP_WARN_BELOW_MID_DB / 2):
    """First knob value whose level is within `max_drop_db` of the mid value; None if the curve never gets there."""
    if len(curve) < 3:
        return None
    mid = curve[len(curve) // 2][1]
    for x, d in curve:
        if mid - d <= max_drop_db:
            return x
    return None


def knob_ramp(level_fn, knob_ranges, center, probes=RAMP_PROBE_V, steps=RAMP_STEPS):
    """Render-free driver: `level_fn(params, probe_v) -> output RMS or None`. Others held at `center`."""
    ramps = {}
    for knob, vals in knob_ranges.items():
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            continue
        ramps[knob] = {}
        for v in probes:
            pts = []
            for x in ramp_values(lo, hi, steps):
                p = dict(center); p[knob] = x
                r = level_fn(p, v)
                pts.append((x, None if not r or r <= 0 else _db(r)))
            ramps[knob][v] = pts
    return ramps


def probe_levels(onset_v=None):
    """Ramp probe ladder (V), below the clipped plateau where gain knobs show. Fixed volts above the plateau hid every gain
    knob (Dumble OD124: Volume/FETTrim read 0.0 dB at 0.1 and 0.5 V, 14 dB apart at 0.003 V); a ladder scaled to a floor-limited
    onset (0.005 V) collapsed to 0.0001 V, in the linear region where every gain knob looks like a cliff. So scale to
    max(onset, 0.02 V): 0.001, 0.003, 0.01 V for a circuit that clips early, higher for one that clips later."""
    base = max(onset_v or 0.0, RAMP_ONSET_FLOOR_V)
    return tuple(round(base * f, 6) for f in RAMP_PROBE_FRACS)


def zero_levels(level_fn, knob_ranges, center, probes):
    """Level (dB) with each knob at its physical zero, for knobs whose trained lower bound is above zero.
    {knob: {probe_v: db_or_None}}"""
    out = {}
    for knob, vals in knob_ranges.items():
        if min(vals) <= 0:
            continue
        out[knob] = {}
        for v in probes:
            p = dict(center); p[knob] = 0.0
            r = level_fn(p, v)
            out[knob][v] = None if not r or r <= 0 else _db(r)
    return out


def format_ramp_report(ramps, zeros=None):
    analysis, combined = ramp_analysis(ramps)
    lines = ["  lower-bound ramp (200 Hz tone below the plateau, other knobs at centre; level at the knob's lower bound vs its mid value):"]
    record = {"combined_floor_db": combined, "knobs": {}}
    cprobe = analysis.pop("__combined_probe_v__", None)
    record["combined_probe_v"] = cprobe
    for knob, r in sorted(analysis.items(), key=lambda kv: -kv[1]["drop_below_mid_db"]):
        record["knobs"][knob] = {k: v for k, v in r.items() if k != "curve"}
        txt = "    %-12s lower bound %.3g: %5.1f dB under mid at %.3g V in  (by probe: %s)" % (
            knob, r["lo_value"], r["drop_below_mid_db"], r["probe_v"],
            ", ".join("%s V %.0f" % kv for kv in r["drop_by_probe"].items()))
        if r["cliff"]:
            sug = suggest_lower_bound(r["curve"])
            txt += "  WARNING steep drop near the bound" + (
                "; a lower bound of about %.2g keeps it within %.0f dB of mid" % (sug, RAMP_WARN_BELOW_MID_DB / 2) if sug else "")
        lines.append(txt)
    for knob, per_v in (zeros or {}).items():
        r = analysis.get(knob)
        if not r:
            continue
        z = per_v.get(r["probe_v"])
        if z is None:
            z = next((d for d in per_v.values() if d is not None), None)
        if z is None:
            continue
        gap = r["lo_db"] - z
        record["knobs"][knob]["zero_db"] = round(z, 1)
        record["knobs"][knob]["zero_gap_db"] = round(gap, 1)
        if gap >= RAMP_ZERO_WARN_DB:
            lines.append("    note    %-12s at 0 the circuit is %.0f dB below its trained lower bound (%.3g). The model is not "
                         "trained there; the plugin/host should mute (or attenuate) at the bottom of the knob instead of "
                         "relying on the model." % (knob, gap, r["lo_value"]))
        else:
            lines.append("    %-12s at 0: %.0f dB below the lower bound (%.3g): no cliff outside the trained range" % (knob, gap, r["lo_value"]))
    if combined >= RAMP_COMBINED_FLOOR_DB:
        lines.append("    WARNING the lower-bound drops add up to %.0f dB: the all-low corner could sit about that far below "
                     "the centre at %.3g V in (more than %.0f dB is hard for a model to match)" % (combined, cprobe or 0, RAMP_COMBINED_FLOOR_DB))
    else:
        lines.append("    combined all-low drop: %.0f dB (sum of each knob's drop at the same input, %.3g V)" % (combined, cprobe or 0))
    return lines, record
