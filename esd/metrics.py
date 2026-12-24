"""Window-level and event-level scores.

An alarm is a run of windows whose smoothed score passes the threshold. Alarms closer than
`merge_gap` seconds are one alarm. A seizure is detected if any alarm overlaps it, and an alarm
that overlaps no seizure is a false alarm. Thresholds are always chosen on validation data.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .constants import STEP_SEC, WINDOW_SEC


def window_metrics(y, p):
    if y.min() == y.max():
        return dict(auc=float("nan"), auprc=float("nan"), prevalence=float(y.mean()))
    return dict(auc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)),
                prevalence=float(y.mean()))


def operating_point(y, p, thr):
    hit = p >= thr
    tp, fp = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return dict(threshold=float(thr), sensitivity=tp / pos if pos else float("nan"),
                specificity=1 - fp / neg if neg else float("nan"),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                fp_windows_per_hour=fp / (neg * STEP_SEC / 3600) if neg else float("nan"))


def split_runs(record, start):
    """Slices of uninterrupted recording. Windows must be in time order within a record."""
    cut = np.where((record[1:] != record[:-1]) | (np.abs(np.diff(start) - STEP_SEC) > 0.5 * STEP_SEC))[0] + 1
    edges = np.concatenate([[0], cut, [len(record)]])
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def smooth(p, runs, k):
    """Causal moving average over the last k windows, restarted at every gap."""
    if k <= 1:
        return p.astype(np.float64)
    out = np.empty(len(p), dtype=np.float64)
    for r in runs:
        c = np.concatenate([[0.0], np.cumsum(p[r], dtype=np.float64)])
        i = np.arange(1, len(c))
        j = np.maximum(i - k, 0)
        out[r] = (c[i] - c[j]) / (i - j)
    return out


def find_alarms(hit, record, start, merge_gap):
    """[(record, first window start, last window end, time the alarm is raised)]"""
    alarms = []
    for i in np.flatnonzero(hit):
        r, s = record[i], float(start[i])
        if alarms and alarms[-1][0] == r and s - alarms[-1][2] <= merge_gap:
            alarms[-1][2] = s + WINDOW_SEC
        else:
            alarms.append([r, s, s + WINDOW_SEC, s + WINDOW_SEC])
    return alarms


def event_metrics(p_smooth, record, start, intervals, thr, merge_gap=30.0):
    alarms = find_alarms(p_smooth >= thr, record, start, merge_gap)
    by_rec = {}
    for a in alarms:
        by_rec.setdefault(str(a[0]), []).append(a)
    n_sz = detected = 0
    latency, used = [], set()
    for r in np.unique(record):
        for s, e in intervals.get(str(r), []):
            n_sz += 1
            hits = [a for a in by_rec.get(str(r), []) if a[1] < e and a[2] > s]
            used.update(id(a) for a in hits)
            if hits:
                detected += 1
                latency.append(max(0.0, min(a[3] for a in hits) - s))
    hours = len(record) * STEP_SEC / 3600
    false = sum(id(a) not in used for a in alarms)
    return dict(seizures=n_sz, detected=detected, false_alarms=false, hours=hours,
                event_sensitivity=detected / n_sz if n_sz else float("nan"),
                false_alarms_per_hour=false / hours,
                median_latency_sec=float(np.median(latency)) if latency else float("nan"))


def choose_event_threshold(p_smooth, record, start, intervals, max_fa_per_hour=1.0, merge_gap=30.0, grid=120):
    """Highest event sensitivity within the false-alarm budget; ties go to fewer false alarms."""
    # Thresholds near the top matter most, so the grid is logarithmic in the alarm fraction.
    q = 1 - np.logspace(np.log10(1 / max(len(p_smooth), 10)), np.log10(0.5), grid)
    best = None
    for thr in np.unique(np.quantile(p_smooth, q)):
        m = event_metrics(p_smooth, record, start, intervals, thr, merge_gap)
        if m["false_alarms_per_hour"] > max_fa_per_hour or not m["detected"]:
            continue
        key = (m["event_sensitivity"], -m["false_alarms_per_hour"], thr)
        if best is None or key > best:
            best = key
    # Nothing detectable within budget: alarm only above everything seen in validation.
    return float(best[2]) if best else float(np.nextafter(p_smooth.max(), np.inf))


def choose_window_threshold(y, p, min_specificity=0.99):
    """Lowest threshold that keeps the required specificity on validation background."""
    return float(np.nextafter(np.quantile(p[y == 0], min_specificity), np.inf))
