"""Point metrics, contiguous label runs and logged attack events."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

from swat_data import AttackInterval


def point_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp = matrix[0]
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0))
        if actual.any()
        else None,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else None,
        "all_normal_accuracy": float((actual == 0).mean()),
        "confusion_matrix_order": ["Normal", "Attack"],
        "confusion_matrix_rows": "actual",
        "confusion_matrix": matrix.tolist(),
    }


def run_bounds(mask: np.ndarray) -> np.ndarray:
    """Return half-open row ranges for consecutive true values."""
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def summarize_events(events: list[dict]) -> dict:
    detected = sum(event["hits"] > 0 for event in events)
    return {
        "count": len(events),
        "detected": detected,
        "detection_rate": detected / len(events) if events else None,
        "macro_recall": float(np.mean([event["recall"] for event in events]))
        if events
        else None,
        "events": events,
    }


def event_metrics(predictions: pd.DataFrame, intervals: list[AttackInterval]) -> dict:
    """Evaluate consecutive label runs and independent log entries on the same predictions."""
    timestamps = pd.DatetimeIndex(predictions["timestamp"]).as_unit("ns")
    actual = predictions["actual"].to_numpy()
    predicted = predictions["predicted"].to_numpy()
    positive = actual == 1
    hits = positive & (predicted == 1)
    # Require an observed transition. The first sample and gaps have no known prior state.
    adjacent = np.diff(timestamps) == np.timedelta64(1, "s")
    new_hits = np.zeros(len(hits), dtype=bool)
    new_hits[1:] = adjacent & (predicted[:-1] == 0) & hits[1:]

    def score(rows: slice, start: pd.Timestamp, end: pd.Timestamp) -> dict:
        count = int(positive[rows].sum())
        detected = np.flatnonzero(hits[rows])
        triggered = np.flatnonzero(new_hits[rows])
        prior = rows.start - 1
        active_before = None
        if prior >= 0 and start - timestamps[prior] == pd.Timedelta(seconds=1):
            active_before = bool(predicted[prior])

        def delay(indices: np.ndarray) -> float | None:
            return (
                (timestamps[rows][indices[0]] - start).total_seconds()
                if indices.size
                else None
            )

        return {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "anomalies": count,
            "hits": len(detected),
            "recall": len(detected) / count,
            "first_detection_seconds": delay(detected),
            "alarm_active_before_start": active_before,
            "first_new_alarm_seconds": delay(triggered),
        }

    # Consecutive rows may lie on opposite sides of a sampling gap.
    linked = positive[:-1] & positive[1:] & adjacent
    starts = np.flatnonzero(positive & ~np.r_[False, linked])
    stops = np.flatnonzero(positive & ~np.r_[linked, False]) + 1
    bounds = np.column_stack((starts, stops))
    runs = [score(slice(i, j), timestamps[i], timestamps[j - 1]) for i, j in bounds]
    longest_fraction = None
    keep = np.ones(len(actual), dtype=bool)
    if runs:
        longest = int(np.argmax([run["anomalies"] for run in runs]))
        longest_fraction = float(runs[longest]["anomalies"] / positive.sum())
        first, stop = bounds[longest]
        keep[first:stop] = False

    logged = []
    excluded = []
    for event in intervals:
        if (
            timestamps.empty
            or event.end < timestamps[0]
            or event.start > timestamps[-1]
        ):
            continue
        rows = event.sample_slice(timestamps)
        if not positive[rows].any():
            reason = "no_samples" if rows.start == rows.stop else "no_attack_labels"
            excluded.append({"attack_id": event.attack_id, "reason": reason})
            continue
        logged.append(
            {"attack_id": event.attack_id, **score(rows, event.start, event.end)}
        )

    # A sampling gap breaks a false alarm even when adjacent rows are both false positives.
    false_times = timestamps[~positive & (predicted == 1)]
    breaks = np.flatnonzero(np.diff(false_times) != np.timedelta64(1, "s")) + 1
    longest_alarm = int(np.diff(np.r_[0, breaks, len(false_times)]).max())
    return {
        "longest_false_alarm_seconds": longest_alarm,
        "label_runs": {
            **summarize_events(runs),
            "longest_run_anomaly_fraction": longest_fraction,
        },
        "logged_attacks": {**summarize_events(logged), "excluded": excluded},
        "without_longest_label_run": point_metrics(actual[keep], predicted[keep])
        if runs and keep.any()
        else None,
    }
