"""Additional fixed-protocol study. No parameter selection or refitting on test."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from swat_data import sha256
from .data import OUT, FIT, STOP, NORMAL, SEEDS, ends, intervals, load, read, save
from .metrics import budget_threshold, evaluate, rank_metrics
from .neural import fit
from .tabular import score
from .experiment import infer

DEST = OUT / "history"


def train_history(x, t, v, vt, dest):
    """Use only the last 495,000 training observations. Labels are not arguments."""
    x, t = x[-NORMAL:], t[-NORMAL:]
    records = {}
    for seed in SEEDS:
        key = f"IF0_{seed}"
        model = IsolationForest(
            n_estimators=128, max_samples=1024, random_state=seed, n_jobs=6
        )
        model.fit(x[:FIT].astype("f"))
        ref = score(model, x[STOP:].astype("f"))
        joblib.dump(model, dest / f"{key}.joblib", compress=2)
        np.savez_compressed(
            dest / f"{key}.npz", val=score(model, v.astype("f")), ref=ref
        )
        records[key] = dict(
            meta=dict(level=0, seed=seed), mode="raw", threshold=budget_threshold(ref)
        )
        # A separate directory keeps keys paired with the same normal-reference run.
        key, meta = fit(x, t, v, vt, 60, 64, False, False, seed, dest, local=True)
        with np.load(dest / f"{key}.npz") as f:
            records[key] = dict(
                meta=meta, mode="top5", threshold=budget_threshold(f["ref_top5"])
            )
    return records


def history():
    from .data import SOURCE

    lock = read(OUT / "lock.json")
    if lock["split_hash"] != sha256(SOURCE / "splits.json"):
        raise ValueError("History study requires the original data split")
    normal = lock["models"]
    DEST.mkdir(parents=True)
    x, _, t = load("train")
    v, vy, vt = load("validation")
    records = train_history(x, t, v, vt, DEST)
    save(
        DEST / "protocol.json",
        dict(
            history="last 495000 training points, labels withheld",
            split_hash=lock["split_hash"],
            models=records,
            start=str(t[-NORMAL]),
            fit_end=str(t[-NORMAL + FIT - 1]),
            monitor_end=str(t[-NORMAL + STOP - 1]),
            calibration_end=str(t[-1]),
            hashes={p.name: sha256(p) for p in DEST.iterdir()},
        ),
    )
    log = intervals()
    rows = []
    for split, y, times in [("validation", vy, vt), ("test", None, None)]:
        if split == "test":
            test_x, y, times = load("test")
        common = ends(times, 60)
        frame = pd.read_csv(OUT / f"{split}.csv", float_precision="round_trip")
        for key, rec in records.items():
            if split == "validation":
                with np.load(DEST / f"{key}.npz") as f:
                    if key.startswith("AE"):
                        np.testing.assert_array_equal(f["rows"], common)
                        s = f["top5"].astype(float)
                    else:
                        s = f["val"][common]
            else:
                s = infer(key, rec, test_x, times, common, folder=DEST)
                if not key.startswith("AE"):
                    s = s[common]
                np.save(DEST / f"{key}_test.npy", s)
            metrics, _ = evaluate(y[common], times[common], s, rec["threshold"], log)
            metrics.update(rank_metrics(y[common], s))
            baseline = frame[
                (frame.model == key) & frame.primary & (frame.policy == "default")
            ].squeeze()
            for tag, th, row in [
                ("normal", normal[key]["limits"]["default"], baseline),
                ("mixed", rec["threshold"], metrics),
            ]:
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        history=tag,
                        threshold=th,
                        **{name: row[name] for name in metrics},
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "history.csv", index=False)


if __name__ == "__main__":
    history()
