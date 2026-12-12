"""Independent checks on saved predictions. Never selects or fits a model."""

import numpy as np
import pandas as pd
from sklearn import metrics as sk

from swat_data import sha256
from .data import OUT, SOURCE, SEEDS, STOP, NORMAL, load, ends, intervals, read, save


def check_points(y, score, threshold, row):
    if not np.isfinite(score).all():
        raise ValueError("Non-finite score")
    pred = (score >= threshold).astype(int)
    expected = sk.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    np.testing.assert_array_equal(expected, [row.tn, row.fp, row.fn, row.tp])
    precision, recall, f1, _ = sk.precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    actual = [
        sk.accuracy_score(y, pred),
        precision,
        recall,
        f1,
        sk.fbeta_score(y, pred, beta=2),
        sk.balanced_accuracy_score(y, pred),
        sk.matthews_corrcoef(y, pred),
        sk.average_precision_score(y, score),
        sk.roc_auc_score(y, score),
        pred[y == 0].mean(),
    ]
    np.testing.assert_allclose(
        actual,
        [
            row.accuracy,
            row.precision,
            row.recall,
            row.f1,
            row.f2,
            row.balanced,
            row.mcc,
            row.ap,
            row.auc,
            row.fpr,
        ],
        rtol=1e-10,
        atol=1e-12,
    )
    return pred


def independent_limits(y, scores, reference):
    """Recompute all operating points via sorted counts, including score ties."""

    def limit(values):
        ordered = np.sort(np.asarray(values, dtype=float))[::-1]
        return np.nextafter(ordered[len(ordered) // 100], np.inf)

    values, group = np.unique(scores.astype(float), return_inverse=True)
    positives = np.bincount(group, weights=y)[::-1].cumsum()[::-1]
    predicted = np.bincount(group)[::-1].cumsum()[::-1]
    f1 = 2 * positives / (predicted + y.sum())
    return dict(
        default=limit(reference) if len(reference) else 0.5,
        val_f1=values[np.argmax(f1)],
        val_fpr=limit(scores[y == 0]),
    )


def check_validation(lock):
    _, labels, times = load("validation")
    table = pd.read_csv(OUT / "validation.csv", float_precision="round_trip")
    index = table.set_index(["model", "score", "policy"], verify_integrity=True)
    checked = set()
    for kind in ("trees", "neural"):
        root = OUT / kind
        for key, meta in read(root / "models.json").items():
            window = meta.get("window", 1)
            # Build eligible rows by counting consecutive observed seconds.
            pos = np.arange(len(times))
            starts = np.r_[True, np.diff(times) != np.timedelta64(1, "s")]
            age = pos - np.maximum.accumulate(np.where(starts, pos, 0)) + 1
            rows = np.flatnonzero(age >= max(window, 60))
            y = labels[rows]
            with np.load(root / f"{key}.npz") as f:
                if kind == "neural":
                    np.testing.assert_array_equal(
                        f["rows"], np.flatnonzero(age >= window)
                    )
                    select = age[f["rows"]] >= 60
                for mode in ("raw",) if kind == "trees" else ("mean", "top5", "norm"):
                    if mode == "raw":
                        s, ref = f["val"][rows], f["ref"]
                    else:
                        s, ref = f[mode][select], f["ref_" + mode]
                    s = s.astype(float)
                    rec = lock["models"].get(key)
                    for policy, threshold in independent_limits(y, s, ref).items():
                        ident = (key, mode, policy)
                        r = index.loc[ident]
                        np.testing.assert_equal(
                            r.threshold, threshold, err_msg=str(ident)
                        )
                        if rec and rec["mode"] == mode:
                            np.testing.assert_equal(rec["limits"][policy], threshold)
                        pred = s >= threshold
                        np.testing.assert_array_equal(
                            np.bincount(2 * y + pred, minlength=4),
                            [r.tn, r.fp, r.fn, r.tp],
                        )
                        checked.add(ident)
    if checked != set(index.index):
        raise ValueError("Validation table and score files do not match")
    return len(checked)


def event_check(y, t, pred, log, events):
    """Count hits directly using wall-clock comparisons instead of sample_slice."""
    active = pred.astype(bool)
    change = (
        active
        & ~np.r_[True, active[:-1]]
        & np.r_[False, np.diff(t) == np.timedelta64(1, "s")]
    )
    found = set()
    for attack in log:
        start, end = attack.start.to_datetime64(), attack.end.to_datetime64()
        mask = (t >= start) & (t <= end) & (y == 1)
        if not mask.any():
            continue
        found.add(attack.attack_id)
        e = events.loc[attack.attack_id]
        np.testing.assert_equal(attack.start, pd.Timestamp(e.start))
        np.testing.assert_equal(attack.end, pd.Timestamp(e.end))
        np.testing.assert_allclose(e.recall, active[mask].mean(), atol=1e-14, rtol=0)
        prior = t == start - np.timedelta64(1, "s")
        if prior.any():
            np.testing.assert_equal(
                bool(active[prior][0]), bool(e.alarm_active_before_start)
            )
        np.testing.assert_equal(
            [int(mask.sum()), int(active[mask].sum())], [e.anomalies, e.hits]
        )
        for condition, value in [
            (active, e.first_detection_seconds),
            (change, e.first_new_alarm_seconds),
        ]:
            hits = t[mask & condition]
            delay = (
                (hits.min() - start) / np.timedelta64(1, "s") if len(hits) else np.nan
            )
            np.testing.assert_equal(float(delay), float(value))
    if found != set(events.index) or events.index.has_duplicates:
        raise ValueError("Missing or duplicated attacks")


def coverage(events):
    early = events.first_new_alarm_seconds.lt(60)
    sustained = events.recall.ge(0.5)
    return dict(
        events=len(events),
        any_hit=int(events.hits.gt(0).sum()),
        new_alarm=int(events.first_new_alarm_seconds.notna().sum()),
        early=int(early.sum()),
        half_covered=int(sustained.sum()),
        early_and_half=int((early & sustained).sum()),
    )


def audit():
    lock = read(OUT / "lock.json")
    if lock["split_hash"] != sha256(SOURCE / "splits.json"):
        raise ValueError("Mismatched source")
    _, y, t = load("test")
    common = ends(t, 60)
    y, t = y[common], t[common]
    log = intervals()
    df = pd.read_csv(
        OUT / "predictions.csv.gz",
        parse_dates=["timestamp"],
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(df.actual, y)
    np.testing.assert_array_equal(df.timestamp.to_numpy(), t)
    results = pd.read_csv(OUT / "test.csv", float_precision="round_trip")
    attacks = pd.read_csv(OUT / "attacks.csv")
    expected = {
        (key, policy)
        for key in lock["models"]
        for policy in ("default", "val_f1", "val_fpr")
    }
    if (
        len(results) != len(expected)
        or set(zip(results.model, results.policy)) != expected
    ):
        raise ValueError("Missing or duplicate test rows")
    if set(attacks.model) != set(lock["models"]):
        raise ValueError("Unexpected model set in event table")
    covered = []
    for row in results.itertuples():
        key = row.model
        threshold = lock["models"][key]["limits"][row.policy]
        np.testing.assert_equal(row.threshold, threshold)
        pred = check_points(y, df[key].to_numpy(), threshold, row)
        fp = (y == 0) & (pred == 1)
        previous = np.r_[False, fp[:-1] & (np.diff(t) == np.timedelta64(1, "s"))]
        starts = fp & ~previous
        lengths = np.bincount(np.cumsum(starts)[fp], minlength=1)
        np.testing.assert_equal(int(starts.sum()), row.false_runs)
        np.testing.assert_equal(int(lengths.max()), row.longest_fp)
        np.testing.assert_allclose(
            starts.sum() * 3600 / (y == 0).sum(), row.false_runs_per_hour
        )
        if row.policy == "default":
            np.testing.assert_array_equal(df[key + "_pred"], pred)
            events = attacks[attacks.model == key].set_index("attack_id")
            event_check(y, t, pred, log, events)
            np.testing.assert_allclose(
                [row.macro, row.delay, row.new_delay],
                [
                    events.recall.mean(),
                    events.first_detection_seconds.dropna().median(),
                    events.first_new_alarm_seconds.dropna().median(),
                ],
                equal_nan=True,
            )
            stats = coverage(events)
            np.testing.assert_equal(
                [row.detected, row.new, row.events],
                [stats["any_hit"], stats["new_alarm"], stats["events"]],
            )
            covered.append(dict(model=key, primary=row.primary, **stats))
    pd.DataFrame(covered).to_csv(OUT / "coverage.csv", index=False)
    summary = dict(
        common=len(y),
        positives=int(y.sum()),
        validation_checked=check_validation(lock),
        points_checked=len(results),
        event_records_checked=len(attacks),
        split_hash=lock["split_hash"],
    )
    if (OUT / "history.csv").exists():
        summary["mixed_checked"] = check_history(y, t)
    save(OUT / "audit.json", summary)
    print(summary)


def check_history(y, t):
    """Inspect calibration labels only after training and threshold locking."""
    root = OUT / "history"
    protocol = read(root / "protocol.json")
    for name, digest in protocol["hashes"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Changed study file: {name}")
    table = pd.read_csv(OUT / "history.csv", float_precision="round_trip")
    _, train_labels, _ = load("train")
    rows = []
    for key, rec in protocol["models"].items():
        records = table[
            (table.model == key) & (table.history == "mixed") & (table.split == "test")
        ]
        (row,) = records.itertuples()
        threshold = rec["threshold"]
        np.testing.assert_equal(row.threshold, threshold)
        check_points(y, np.load(root / f"{key}_test.npy"), threshold, row)
        with np.load(root / f"{key}.npz") as arr:
            ref = arr["ref_top5" if key.startswith("AE") else "ref"].astype(float)
        cal_labels = train_labels[-(NORMAL - STOP) :]
        if key.startswith("AE"):
            cal_labels = cal_labels[59:]
        np.testing.assert_equal(
            threshold,
            np.nextafter(np.sort(ref.astype(float))[::-1][len(ref) // 100], np.inf),
        )
        selected = ref >= threshold
        rows.append(
            dict(
                model=key,
                n=len(ref),
                threshold=threshold,
                alarm_points=int(selected.sum()),
                anomaly_points=int(cal_labels.sum()),
                alarm_anomalies=int(cal_labels[selected].sum()),
                test_max=float(np.load(root / f"{key}_test.npy").max()),
            )
        )
    if len(rows) != 2 * len(SEEDS):
        raise ValueError("Incomplete history experiment")
    pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)
    return len(rows)


if __name__ == "__main__":
    audit()
