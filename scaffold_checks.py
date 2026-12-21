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

REF_INPUTS_V = (0.1, 0.5, 1.0)       # 1 kHz probe input amplitudes the level checks read the sweep curve at
WARN_BELOW_MEDIAN_DB = 30.0           # a corner this far below the median corner output is flagged
WARN_BELOW_LOUDEST_DB = 40.0          # ... or this far below the loudest
MIN_KNOB_SWING_DB = 2.0               # a knob moving the 1 kHz output by less than this, at every probe level, is flagged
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
    """Per knob: how far the 1 kHz output moves between the knob's min and max with every other knob held at a
    min/max corner (paired hypercube corners), median over the pairs, per probe level. Tone knobs (hi/lo/mid) are
    reported but marked `tone`: a 1 kHz probe says little about them. Returns {knob: {swing_db, by_level, pairs, tone}}."""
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
        lines.append("  level check (1 kHz, 0.5 V in): output spans %.1f dB across %d corners (median %.1f, loudest %.1f, "
                     "quietest %.1f dB)" % (ls["spread_db"], ls["n"], ls["median_db"], ls["loudest_db"], ls["quietest_db"]))
        for f in ls["flagged"][:6]:
            lines.append("    WARNING %s: %.1f dB, %.0f dB below the median corner (%.0f below the loudest) -- a model "
                         "has to reproduce a near-silent output here; consider a higher lower bound on the knob(s) that "
                         "make it so" % (f["corner"], f["db"], f["below_median"], f["below_loudest"]))
    sw = knob_swings(rows, knob_ranges)
    if sw:
        record["knob_swing_db"] = {n: v["swing_db"] for n, v in sw.items()}
        lines.append("  knob sensitivity (1 kHz output swing, min -> max, paired corners):")
        for n, v in sorted(sw.items(), key=lambda kv: -(kv[1]["swing_db"] or 0)):
            if v["swing_db"] is None:
                lines.append("    %-12s not measured" % n)
            elif v["tone"]:
                lines.append("    %-12s %5.1f dB  (tone knob: a 1 kHz probe says little about it; not judged)" % (n, v["swing_db"]))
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
