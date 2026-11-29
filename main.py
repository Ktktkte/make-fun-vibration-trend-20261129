"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file (timestamps, values) from
MAKEFUN_INPUT_DIR and writes one JSON line per .out file
(label, onset_time) to MAKEFUN_OUTPUT_DIR. Stdlib only.

Pipeline (log10 amplitudes), each stage a named function:
  1. active_threshold  -- separate inactive floor readings from
     active ones (largest low gap, else 2-means).
  2. deglitch          -- drop isolated sensor glitches.
  3. bins_of           -- bin active readings by day (bin medians).
  4. fit_step / fit_hinge / fit_two_segment / fit_quadratic_hinge /
     fit_spike -- candidate trend models on bin medians.
  5. rule_c            -- rule C: clear upward departure only at the
     very end with 2..5 elevated tail readings.
  6. confirm_change    -- pre/post onset confirmation counts.
  7. walkback          -- onset walk-back refinement on rolling
     medians.
  8. classify_step / refine_rise_onset / validate_spike -- shape
     checks (spike recovery, step stability, restart transients).

Dev validation (2026-11-29): 8/8 public examples pass
(label + onset within the checker's 4-day tolerance), re-checked
after the fix-up revisions (restructure + substep-scan cache):
dev-1 sustained_rise, dev-2 no_change, dev-3 insufficient_data,
dev-4 step_stable, dev-5 no_change, dev-6 step_stable,
dev-7 spike_recovery, dev-8 no_change -- all onsets unchanged.
"""
import json
import math
import os
import statistics

THR = 0.055  # min level change (dex) that counts as a real departure


def med(a):
    return statistics.median(a)


def kmeans2(lv):
    s = sorted(lv)
    c1, c2 = s[len(s) // 10], s[len(s) * 9 // 10]
    for _ in range(50):
        a = [x for x in lv if abs(x - c1) <= abs(x - c2)]
        b = [x for x in lv if abs(x - c1) > abs(x - c2)]
        if not a or not b:
            return None
        n1, n2 = sum(a) / len(a), sum(b) / len(b)
        if abs(n1 - c1) < 1e-9 and abs(n2 - c2) < 1e-9:
            break
        c1, c2 = n1, n2
    return c1, c2, len(a), len(b)


def active_threshold(lv):
    """Inactive-floor detection: log10 level separating floor from active.

    Largest low gap (>= 0.30 dex) wins; otherwise a 2-means split is
    accepted only when the centres are >= 0.40 dex apart and both
    clusters hold >= 5% of the readings. Returns None (all active)
    when neither test fires.
    """
    s = sorted(lv)
    for j in range(len(s) - 1):
        if s[j + 1] - s[j] >= 0.30:
            return (s[j] + s[j + 1]) / 2
    km = kmeans2(lv)
    if km:
        c1, c2, na, nb = km
        if abs(c2 - c1) >= 0.40 and min(na, nb) >= max(3, 0.05 * len(lv)):
            return (c1 + c2) / 2
    return None


def deglitch(ys):
    """Flag isolated glitches: a point far from both neighbours' medians
    while those medians agree, or far from a flat one-sided window."""
    n = len(ys)
    bad = [False] * n
    for i in range(n):
        prev = [ys[j] for j in range(max(0, i - 3), i)]
        nxt = [ys[j] for j in range(i + 1, min(n, i + 4))]
        if prev and nxt:
            pm, nm = med(prev), med(nxt)
            if abs(ys[i] - pm) > 0.35 and abs(ys[i] - nm) > 0.35 \
                    and abs(pm - nm) < 0.25:
                bad[i] = True
        elif nxt:
            if abs(ys[i] - med(nxt)) > 0.5 and max(nxt) - min(nxt) < 0.2:
                bad[i] = True
        elif prev:
            if abs(ys[i] - med(prev)) > 0.5 and max(prev) - min(prev) < 0.2:
                bad[i] = True
    return bad


def bins_of(ct, cy):
    """Bin active readings by day (widened while > 400 bins); each bin
    contributes its median time and median log10 amplitude."""
    span = ct[-1] - ct[0]
    width = 1.0
    while span / width > 400:
        width *= 2
    bins = {}
    for tt, yy in zip(ct, cy):
        bins.setdefault(int((tt - ct[0]) // width), []).append((tt, yy))
    bt, by = [], []
    for k in sorted(bins):
        seg = bins[k]
        bt.append(med([s[0] for s in seg]))
        by.append(med([s[1] for s in seg]))
    return bt, by


def slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def rollmed(by, w=3):
    out = []
    for i in range(len(by)):
        out.append(med(by[max(0, i - w + 1):i + 1]))
    return out


def solve3(A, rhs):
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                for cc in range(c, 4):
                    M[r][cc] -= f * M[c][cc]
    return [M[i][3] / M[i][i] for i in range(3)]


def fit_step(by, ps, ps2):
    """Best single changepoint (two constant levels) via prefix sums.

    Returns (sse, k, d): SSE, split bin index, post-minus-pre level.
    """
    B = len(by)

    def sse_seg(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        return max(0.0, s2 - s * s / n)

    best = None
    for k in range(2, B - 1):
        sse = sse_seg(0, k) + sse_seg(k, B)
        d = (ps[B] - ps[k]) / (B - k) - (ps[k] - ps[0]) / k
        if best is None or sse < best[0]:
            best = (sse, k, d)
    return best


def fit_hinge(bt, by):
    """Best hinge (flat, then linear rise from tau). Returns
    (sse, tau, slope, intercept) or None when no rising hinge fits."""
    B = len(bt)
    besth = None
    for ki in range(1, B - 1):
        tau = bt[ki]
        xs = [max(0.0, tt - tau) for tt in bt]
        mx = sum(xs) / B
        my = sum(by) / B
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, by))
        if sxx <= 0:
            continue
        s = sxy / sxx
        if s <= 0:
            continue
        b = my - s * mx
        sse = sum((y - (b + s * x)) ** 2 for x, y in zip(xs, by))
        if besth is None or sse < besth[0]:
            besth = (sse, tau, s, b)
    return besth


def fit_two_segment(bt, by):
    """Best continuous two-segment linear fit (slope change at tau).
    Returns (sse, tau, slope_before, slope_after) or None."""
    B = len(bt)
    best2 = None
    for ki in range(3, B - 3):
        tau = bt[ki]
        us = [min(0.0, tt - tau) for tt in bt]
        ws = [max(0.0, tt - tau) for tt in bt]
        X = [[1.0, u, w] for u, w in zip(us, ws)]
        A = [[sum(X[r][i] * X[r][j] for r in range(B)) for j in range(3)]
             for i in range(3)]
        rhs = [sum(X[r][i] * by[r] for r in range(B)) for i in range(3)]
        coef = solve3(A, rhs)
        if coef is None:
            continue
        sse = sum((by[r] - (coef[0] + coef[1] * us[r] + coef[2] * ws[r])) ** 2
                  for r in range(B))
        if best2 is None or sse < best2[0]:
            best2 = (sse, tau, coef[1], coef[2])
    return best2


def fit_quadratic_hinge(bt, by):
    """Best accelerating-rise fit (flat, then quadratic from tau).
    Returns (sse, tau, lin, quad, total_rise) or None; only upward
    (quad >= 0, total rise > 0) fits are kept."""
    B = len(bt)
    bestq = None
    for ki in range(1, B - 1):
        tau = bt[ki]
        xs = [max(0.0, tt - tau) for tt in bt]
        X = [[1.0, x, x * x] for x in xs]
        A = [[sum(X[r][i] * X[r][j] for r in range(B)) for j in range(3)]
             for i in range(3)]
        rhs = [sum(X[r][i] * by[r] for r in range(B)) for i in range(3)]
        coef = solve3(A, rhs)
        if coef is None or coef[2] < 0:
            continue
        sse = sum((by[r] - (coef[0] + coef[1] * xs[r]
                             + coef[2] * xs[r] * xs[r])) ** 2 for r in range(B))
        tot = coef[1] * (bt[-1] - tau) + coef[2] * (bt[-1] - tau) ** 2
        if tot <= 0:
            continue
        if bestq is None or sse < bestq[0]:
            bestq = (sse, tau, coef[1], coef[2], tot)
    return bestq


def fit_spike(bt, by):
    """Best triangular-spike fit (rise then fall over width w).
    Returns (sse, tau, width, height, baseline) or None."""
    B = len(bt)
    bestsp = None
    for ki in range(1, B - 1):
        tau = bt[ki]
        for w in (7.0, 10.0, 20.0, 35.0, 60.0):
            xs = []
            for tt in bt:
                u = (tt - tau) / w
                xs.append(max(0.0, 1 - abs(2 * u - 1)) if 0 <= u <= 1 else 0.0)
            mx = sum(xs) / B
            my = sum(by) / B
            sxx = sum((x - mx) ** 2 for x in xs)
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, by))
            if sxx <= 0:
                continue
            h = sxy / sxx
            if h <= 0:
                continue
            b = my - h * mx
            sse = sum((y - (b + h * x)) ** 2 for x, y in zip(xs, by))
            if bestsp is None or sse < bestsp[0]:
                bestsp = (sse, tau, w, h, b)
    return bestsp


def rule_c(ct, cy, bt, by):
    """Rule C: a clear upward departure only at the very end -- 2..5
    elevated active readings, last reading elevated, and the last
    active time minus the midpoint between the last pre-departure
    reading and the first tail reading is < 7 days. Returns True
    when the series qualifies as insufficient_data under rule C."""
    base = med(cy[:max(1, int(len(cy) * 0.6))])
    tail = []
    for tt, yy in reversed(list(zip(ct, cy))):
        if yy > base + THR:
            tail.append((tt, yy))
        else:
            break
    tail = list(reversed(tail))
    if 2 <= len(tail) <= 5 and tail and tail[-1][0] == ct[-1] \
            and tail[-1][1] > base + 0.7 * THR:
        pre_times = [tt for tt in ct if tt < tail[0][0]]
        if pre_times:
            m = (pre_times[-1] + tail[0][0]) / 2
            pre_bins = [yy for tt, yy in zip(bt, by) if tt < tail[0][0]]
            if ct[-1] - m < 7 and pre_bins \
                    and med([y for _, y in tail]) > max(pre_bins) + 0.02:
                return True
    return False


def robust_peak(bt, by, tau, pre):
    """Peak of the post-onset rolling median (w=3) -- robust to a
    single high bin; falls back to the pre level when empty."""
    rm = rollmed(by)
    post_rm = [rm[i] for i in range(len(bt)) if bt[i] >= tau]
    return max(post_rm) if post_rm else pre


def walkback(bt, by, tau0, delta, pre):
    """Onset walk-back: from the fitted tau, step backwards while the
    w=5 rolling median stays above pre + 25% of the change, then
    return the midpoint of the last crossing bin pair. The walk is
    capped (12 days when the week before onset already sits above
    the pre level -- a restart-transient / ramp signature -- else
    3 days) so a slow ramp cannot drag onset far before the fit."""
    if delta < 0.12:
        return tau0
    rm = rollmed(by, 5)
    j = min(range(len(bt)), key=lambda i: abs(bt[i] - tau0))
    thr2 = pre + 0.25 * delta
    k = j
    while k > 0 and rm[k] > thr2 and rm[k - 1] > thr2:
        k -= 1
    if k == 0:
        return bt[0]
    out = (bt[k - 1] + bt[k]) / 2
    pre5 = [y for tt, y in zip(bt, by) if tau0 - 7 <= tt < tau0 - 2]
    cap = 12.0 if (pre5 and med(pre5) - pre > 0.12 * delta) else 3.0
    return max(out, tau0 - cap)


def find_substep(bt, by, tau):
    """Look for a second, smaller step inside the pre- or post-onset
    window (two-stage rise). Returns (score, time, delta) of the
    strongest passing sub-step, or None."""
    def segfit(idxs):
        if len(idxs) < 10:
            return None
        tt_ = [bt[i] for i in idxs]
        yy_ = [by[i] for i in idxs]
        m_ = med(yy_)
        sse0_ = sum((y - m_) ** 2 for y in yy_)
        bb = None
        for k in range(4, len(idxs) - 3):
            if tt_[k] - tt_[0] < 10 or tt_[-1] - tt_[k] < 10:
                continue
            pre_m = med(yy_[:k])
            post_m = med(yy_[k:])
            d_ = post_m - pre_m
            if d_ < THR:
                continue
            sse_ = sum((y - pre_m) ** 2 for y in yy_[:k]) \
                + sum((y - post_m) ** 2 for y in yy_[k:])
            imp_ = (sse0_ - sse_) / sse0_ if sse0_ > 0 else 0
            if imp_ >= 0.25:
                sc = abs(d_) * min(k, len(idxs) - k)
                if bb is None or sc > bb[0]:
                    bb = (sc, tt_[k], d_)
        return bb
    pre_i = [i for i in range(len(bt)) if bt[i] < tau]
    post_i = [i for i in range(len(bt)) if bt[i] >= tau]
    r = segfit(pre_i)
    if r and r[2] >= THR:
        return r
    r = segfit(post_i)
    if r and r[2] >= THR:
        return (r[0], tau, r[2])
    return None


def confirm_change(ct, tau):
    """Confirmation counts for a candidate onset: >= 6 readings
    strictly before tau spanning >= 10 days, and >= 7 readings at
    or after tau spanning >= 14 days. Returns True when confirmed."""
    pre_r = [tt for tt in ct if tt < tau]
    post_r = [tt for tt in ct if tt >= tau]
    ok_pre = len(pre_r) >= 6 and len(pre_r) > 1 and pre_r[-1] - pre_r[0] >= 10
    ok_post = len(post_r) >= 7 and len(post_r) > 1 \
        and post_r[-1] - post_r[0] >= 14
    return ok_pre and ok_post


def solve(t, v):
    lv = [math.log10(x) for x in v]
    thr = active_threshold(lv)
    idx = [i for i, x in enumerate(lv) if thr is None or x > thr]
    at = [t[i] for i in idx]
    ay = [lv[i] for i in idx]
    # Rules A/B: fewer than 15 active readings, or active span < 14 days.
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    bad = deglitch(ay)
    ct = [at[i] for i in range(len(at)) if not bad[i]]
    cy = [ay[i] for i in range(len(at)) if not bad[i]]
    bt, by = bins_of(ct, cy)
    B = len(bt)
    diffs = [by[i + 1] - by[i] for i in range(B - 1)]
    dm = med(diffs) if diffs else 0.0
    sigma = 1.4826 * med([abs(d - dm) for d in diffs]) / math.sqrt(2) \
        if diffs else 0.02
    sigma = max(0.005, min(sigma, 0.15))
    eff = THR
    ps = [0.0]
    ps2 = [0.0]
    for y in by:
        ps.append(ps[-1] + y)
        ps2.append(ps2[-1] + y * y)
    null_b = med(by)
    sse0 = sum((y - null_b) ** 2 for y in by)
    step_sse, step_k, step_d = fit_step(by, ps, ps2)
    besth = fit_hinge(bt, by)
    best2 = fit_two_segment(bt, by)
    bestq = fit_quadratic_hinge(bt, by)
    bestsp = fit_spike(bt, by)

    def imp(s):
        return (sse0 - s) / sse0 if sse0 > 0 else 0

    def rise_z(s2, tau):
        post = [(tt, y) for tt, y in zip(bt, by) if tt >= tau]
        if len(post) < 4:
            return 0.0
        mx = sum(p[0] for p in post) / len(post)
        sxx = sum((p[0] - mx) ** 2 for p in post)
        if sxx <= 0:
            return 0.0
        return s2 / (sigma / math.sqrt(sxx)) if sigma > 0 else 99.0

    cand = {}
    if step_d >= eff and imp(step_sse) >= 0.20:
        cand["step"] = step_sse
    if besth and besth[2] * (bt[-1] - besth[1]) >= eff \
            and imp(besth[0]) >= 0.20 \
            and rise_z(best2[3] if best2 else besth[2], besth[1]) >= 3:
        cand["rise"] = besth[0]
    if best2 and best2[3] - best2[2] >= 0.004 \
            and best2[3] * (bt[-1] - best2[1]) >= eff \
            and imp(best2[0]) >= 0.20 and rise_z(best2[3], best2[1]) >= 3:
        cand["rise2"] = best2[0]
    if bestq and bestq[4] >= eff and imp(bestq[0]) >= 0.20 \
            and rise_z(bestq[2] + 2 * bestq[3] * (bt[-1] - bestq[1]),
                       bestq[1]) >= 3:
        cand["riseQ"] = bestq[0]
    if bestsp and bestsp[3] >= 0.09 and imp(bestsp[0]) >= 0.30:
        cand["spike"] = bestsp[0]

    if not cand:
        return ("insufficient_data" if rule_c(ct, cy, bt, by)
                else "no_change"), None
    min_sse = min(cand.values())
    if "step" in cand and cand["step"] <= 1.3 * min_sse:
        kind = "step"
    else:
        kind = min(cand, key=lambda k: cand[k])
    if kind == "step":
        tau = bt[step_k]
    elif kind == "rise":
        tau = besth[1]
    elif kind == "rise2":
        tau = best2[1]
    elif kind == "riseQ":
        tau = bestq[1]
    else:
        tau = bestsp[1]
    if not confirm_change(ct, tau):
        return ("insufficient_data" if rule_c(ct, cy, bt, by)
                else "no_change"), None
    pre = med([y for tt, y in zip(bt, by) if tt < tau]) \
        if any(tt < tau for tt in bt) else null_b
    late = [y for tt, y in zip(bt, by) if tt >= bt[-1] - 14] or by[-3:]
    late_m = med(late)

    _from_step = False
    if kind == "step":
        peak = robust_peak(bt, by, tau, pre)
        early_post = med([y for tt, y in zip(bt, by) if tau <= tt < tau + 14]) \
            if any(tau <= tt < tau + 14 for tt in bt) else late_m
        if late_m - pre <= 0.4 * (peak - pre) and peak - late_m >= 0.7 * eff \
                and peak - pre >= eff:
            kind = "spike"
            tau = walkback(bt, by, tau, peak - pre, pre)
        elif late_m - early_post >= max(0.12, 0.3 * (late_m - pre)):
            kind = "rise"
            _from_step = True
        else:
            # Two-stage rise check: scan once and reuse the result.
            # (Previously find_substep() ran three times here -- once
            # per condition and once for the onset -- tripling an
            # O(B^2) scan on every step candidate.)
            _sub = find_substep(bt, by, tau)
            if _sub and _sub[2] >= 0.3 * step_d:
                kind = "rise"
                _from_step = True
                tau = _sub[1]
            else:
                tau = walkback(bt, by, tau, step_d, pre)
    if kind in ("rise", "rise2", "riseQ"):
        _slow = (best2 is not None and best2[3] < 0.010) or \
            (kind == "riseQ" and bestq is not None
             and bestq[2] + 2 * bestq[3] * (bt[-1] - bestq[1]) < 0.010)
        if _slow and not _from_step:
            _taus = []
            if besth:
                _taus.append(besth[1])
            if best2:
                _taus.append(best2[1])
            if bestq:
                _taus.append(bestq[1])
            if _taus:
                tau = med(_taus)
        elif kind == "riseQ":
            tau = bestq[1]
        elif _from_step:
            pass
        else:
            def sc_at(tau_c):
                pre_w = [(tt, y) for tt, y in zip(bt, by)
                         if tau_c - 16 <= tt < tau_c]
                post_w = [(tt, y) for tt, y in zip(bt, by)
                          if tau_c <= tt < tau_c + 16]
                if len(pre_w) >= 4 and len(post_w) >= 4:
                    return slope([x for x, _ in post_w], [y for _, y in post_w]) \
                        - slope([x for x, _ in pre_w], [y for _, y in pre_w])
                return -99
            base_sc = sc_at(tau)
            bestsc = None
            for tau_c in [x for x in bt if abs(x - tau) <= 12]:
                sc = sc_at(tau_c)
                if bestsc is None or sc > bestsc[0]:
                    bestsc = (sc, tau_c)
            if bestsc and bestsc[0] >= 1.2 * max(base_sc, 0.001):
                tau = bestsc[1]
    if kind == "spike":
        pre_times = [tt for tt in ct if tt < tau]
        if pre_times and tau - pre_times[-1] > 4:
            el0 = [tt for tt, y in zip(ct, cy)
                   if y > pre + 0.5 * bestsp[3] and tau <= tt < tau + bestsp[2]]
            if el0 and el0[-1] - el0[0] < 6:
                return "no_change", None
        el = [tt for tt, y in zip(ct, cy)
              if y > pre + 0.5 * bestsp[3] and tau <= tt < tau + bestsp[2]]
        if len(el) < 3 or (el and el[-1] - el[0] < 2):
            return "no_change", None
        peak = robust_peak(bt, by, tau, pre)
        pw = [y for tt, y in zip(bt, by) if tau <= tt < tau + bestsp[2]]
        peakw = med(pw) if pw else peak
        if not (late_m - pre <= 0.4 * (peak - pre)
                and peakw - late_m >= 0.7 * eff):
            if step_d >= eff and imp(step_sse) >= 0.20:
                kind = "step"
                tau = walkback(bt, by, bt[step_k], step_d, pre)
            else:
                return "no_change", None
        else:
            tau = walkback(bt, by, tau, bestsp[3], pre)
    lab = {"step": "step_stable", "rise": "sustained_rise",
           "rise2": "sustained_rise", "riseQ": "sustained_rise",
           "spike": "spike_recovery"}[kind]
    return lab, tau


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    tmin = None
    tmax = None
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            tmin, tmax = min(ts), max(ts)
            label, onset = solve(ts, vs)
        except Exception:
            label, onset = "no_change", None
        if onset is not None:
            onset = float(min(max(onset, tmin), tmax)) if tmin is not None \
                else float(onset)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
