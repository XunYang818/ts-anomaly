"""Independent checks on the locked budgets, distances and time-aligned predictions."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from detection.data import load, read, save
from swat_data import sha256
from .protocol import FAMILIES, SEEDS, BUDGETS, SPLITS, MODES, WINDOW, RADIUS_FACTORS


def cutoff(scores, percent):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid calibration")
    return np.nextafter(np.sort(scores)[::-1][len(scores) * percent // 100], np.inf)


def budgets(lock, cal):
    groups = lock["groups"]
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(groups))
        for k in BUDGETS:
            expected = sorted(order[:k].tolist())
            for method in ["Proto", "XGB"]:
                key = f"{method}_{seed}_{k}"
                rec = lock["few"][key]
                np.testing.assert_equal(rec["groups"], expected)
                np.testing.assert_equal(rec["threshold"], cutoff(cal[key], 1))
    np.testing.assert_equal(lock["normal_radius"], cutoff(cal["normal"], 1))
    for f in FAMILIES:
        expected = [i for i, g in enumerate(groups) if f not in g["families"]]
        np.testing.assert_equal(lock["opened"][f]["groups"], expected)
        np.testing.assert_equal(lock["opened"][f]["radius"], cutoff(cal[f], 5))


def check_few(row, scores, y, lock):
    np.testing.assert_equal(row.threshold, lock["few"][row.key]["threshold"])
    pr, re, _ = precision_recall_curve(y, scores)
    np.testing.assert_allclose(row.ap, -np.dot(np.diff(re), pr[:-1]))
    return (scores >= row.threshold).astype(int)


def check_open(row, pred, y, intervals):
    actual = -y.copy()
    coverage = []
    for ii, families in intervals.values():
        unknown = row.family in families
        actual[ii] = 1 + int(unknown)
        if unknown:
            coverage.append((pred[ii] == 2).mean())
    keep = actual >= 0
    counts = np.bincount(3 * actual[keep] + pred[keep], minlength=9)
    np.testing.assert_equal(
        counts, [getattr(row, f"c{i}{j}") for i, j in np.ndindex(3, 3)]
    )
    np.testing.assert_equal(row.untyped, (~keep).sum())
    np.testing.assert_allclose(
        row.unknown_event_recall, np.mean(coverage) if coverage else np.nan
    )


def check_radii(table, lock, dn, known, y, intervals):
    alarm = dn >= lock["normal_radius"]
    for family in FAMILIES:
        rows = table[table.family == family].sort_values("factor")
        np.testing.assert_equal(rows.factor.to_numpy(), RADIUS_FACTORS)
        for row in rows.itertuples():
            radius = lock["opened"][family]["radius"] * row.factor
            np.testing.assert_allclose(row.radius, radius)
            pred = np.where(alarm, 1 + (known[family] >= radius), 0)
            check_open(row, pred, y, intervals)


def audit(out, lock):
    target = out / "tables"
    np.testing.assert_equal(
        read(target / "protocol.json"), {k: v for k, v in lock.items() if k != "hashes"}
    )
    with np.load(out / "calibration.npz") as cal:
        budgets(lock, cal)
    few = pd.read_csv(target / "few.csv", float_precision="round_trip")
    opened = pd.read_csv(target / "open.csv")
    radii = pd.read_csv(target / "radius.csv")
    events = pd.read_csv(target / "events.csv").set_index(
        ["split", "key", "id"], verify_integrity=True
    )
    keys = set(lock["few"]) | {
        f"{family}_{mode}" for family in FAMILIES for mode in MODES
    }
    data = pd.concat([few, opened], ignore_index=True)
    expected = [(split, key) for split in SPLITS for key in keys]
    np.testing.assert_equal(sorted(zip(data.split, data.key)), sorted(expected))
    result = {}
    lag = WINDOW - 1
    for split in SPLITS:
        _, y, t = load(split)
        idx = np.flatnonzero(t[lag:] - t[:-lag] == np.timedelta64(lag, "s")) + lag
        y, t = y[idx].astype(int), t[idx]
        intervals = {}
        for r in lock["records"]:
            a, b = (
                t.searchsorted(np.datetime64(r["start"])),
                t.searchsorted(np.datetime64(r["end"]), side="right"),
            )
            if b > a:
                intervals[r["id"]] = (np.flatnonzero(y[a:b]) + a, r["families"])
        split_events = events.loc[split]
        np.testing.assert_equal(len(split_events), len(keys) * len(intervals))
        with np.load(out / f"{split}.npz") as a:
            np.testing.assert_array_equal(a["time"], t)
            dn = a["normal"]
            known = {f: a[f] for f in FAMILIES}
            if any(not np.isfinite(v).all() for v in [dn, *known.values()]):
                raise ValueError("Nonfinite distances")
            check_radii(radii[radii.split == split], lock, dn, known, y, intervals)
            for row in data[data.split == split].itertuples():
                if row.key in lock["few"]:
                    pred = check_few(row, a[row.key], y, lock)
                else:
                    dk = known[row.family]
                    rn = lock["normal_radius"]
                    rk = lock["opened"][row.family]["radius"]
                    pred = (
                        dn >= rn if row.mode.startswith("gate") else dk * rn < dn * rk
                    ).astype(int)
                    if row.mode.endswith("open"):
                        pred[(dn >= rn) & (dk >= rk)] = 2
                    check_open(row, pred, y, intervals)
                alarm = pred != 0
                expected = np.bincount(2 * y + alarm, minlength=4)
                np.testing.assert_equal(expected, [row.tn, row.fp, row.fn, row.tp])
                recalls = []
                for i, (ii, _) in intervals.items():
                    event = split_events.loc[row.key, i]
                    np.testing.assert_equal(
                        [len(ii), alarm[ii].sum(), (pred[ii] == 2).sum()],
                        [event.points, event.hits, event.rejected],
                    )
                    recalls.append(alarm[ii].mean())
                np.testing.assert_allclose(row.macro, np.mean(recalls))
        result[split] = dict(
            n=len(idx),
            positives=int(y.sum()),
            events=len(intervals),
            predictions_sha256=sha256(out / f"{split}.npz"),
        )
    result.update(few=len(few), opened=len(opened), events=len(events))
    path = target / "audit.json"
    if path.exists():
        np.testing.assert_equal(result, read(path))
    else:
        save(path, result)
    print(result, "radius comparisons:", len(radii))
