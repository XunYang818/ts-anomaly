"""Common point, incident and alarm burden metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from evaluation import event_metrics


def budget_threshold(normal, rate=0.01):
    """Largest allowed count, ties at the boundary stay negative."""
    values = np.asarray(normal, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Calibration requires a nonempty vector of finite scores")
    if not 0 <= rate < 1:
        raise ValueError("Expected 0 <= rate < 1")
    cutoff = len(values) - int(len(values) * rate) - 1
    return float(np.nextafter(np.partition(values, cutoff)[cutoff], np.inf))


def policies(y, scores, ref):
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Validation policies need both classes")
    p, r, th = precision_recall_curve(y, scores)
    f = 2 * p * r / np.maximum(p + r, 1e-15)
    return {
        "default": budget_threshold(ref) if len(ref) else 0.5,
        "val_f1": float(th[np.argmax(f[:-1])]),
        "val_fpr": budget_threshold(scores[y == 0]),
    }


def rank_metrics(y, scores):
    return dict(
        ap=float(average_precision_score(y, scores)),
        auc=float(roc_auc_score(y, scores)),
    )


def evaluate(y, t, scores, threshold, log):
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Scores and threshold must be finite")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Comparative evaluation requires both classes")
    pred = (scores.astype(float) >= threshold).astype("uint8")
    frame = pd.DataFrame(dict(timestamp=t, actual=y, predicted=pred))
    detail = event_metrics(frame, log)
    a = detail["logged_attacks"]
    false_times = t[(y == 0) & (pred == 1)]
    episodes = (
        1 + int((np.diff(false_times) != np.timedelta64(1, "s")).sum())
        if len(false_times)
        else 0
    )
    tn, fp, fn, tp = map(int, np.bincount(2 * y + pred, minlength=4))
    delays = [e["first_detection_seconds"] for e in a["events"] if e["hits"]]
    new = [
        e["first_new_alarm_seconds"]
        for e in a["events"]
        if e["first_new_alarm_seconds"] is not None
    ]
    row = dict(
        n=len(y),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=(tp + tn) / len(y),
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        fpr=fp / (fp + tn),
        balanced=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
        f1=2 * tp / (2 * tp + fp + fn),
        f2=5 * tp / (5 * tp + 4 * fn + fp),
        mcc=(tp * tn - fp * fn)
        / max(1, ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5),
        detected=a["detected"],
        events=a["count"],
        macro=a["macro_recall"],
        delay=float(np.median(delays)) if delays else None,
        new=len(new),
        new_delay=float(np.median(new)) if new else None,
        false_runs=episodes,
        false_runs_per_hour=episodes * 3600 / (tn + fp),
        longest_fp=detail["longest_false_alarm_seconds"],
    )
    return row, detail
