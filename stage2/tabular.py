"""Train fixed, reproducible tree ablations and the stage-one baseline."""

from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .data import FIT, STOP, NORMAL, OUT, SEEDS, features, load, save, training_source


def score(model, x):
    if isinstance(model, IsolationForest):
        return -model.score_samples(x)
    return model.predict_proba(x)[:, 1]


def train():
    dest = OUT / "trees"
    dest.mkdir(parents=True)
    training_source(dest)
    x, y, t = load("train")
    v, _, vt = load("validation")
    records = {}
    for level in range(3):
        a, names = features(x, t, level)
        b, _ = features(v, vt, level)
        # Recompute normal-only calibration features without preceding training rows.
        cal, _ = features(x[STOP:NORMAL], t[STOP:NORMAL], level)
        for seed in SEEDS:
            jobs = []
            if level == 0 and seed == SEEDS[0]:
                jobs.append(
                    (
                        "LR",
                        make_pipeline(
                            StandardScaler(),
                            LogisticRegression(class_weight="balanced", max_iter=500),
                        ),
                        x,
                        y,
                    )
                )
            if seed == SEEDS[0] or level in (0, 2):
                strategies = ["weighted"]
                if level == 0:
                    strategies += ["plain", "downsample", "event"]
                if level == 0 and seed != SEEDS[0]:
                    strategies = ["downsample"]
                for strategy in strategies:
                    clf = XGBClassifier(
                        n_estimators=140,
                        max_depth=6,
                        learning_rate=0.07,
                        min_child_weight=5,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        tree_method="hist",
                        n_jobs=6,
                        random_state=seed,
                        scale_pos_weight=float((y == 0).sum() / y.sum())
                        if strategy == "weighted"
                        else 1,
                    )
                    jobs.append((f"XGB{level}_{strategy}", clf, a, y))
            if seed == SEEDS[0] or level == 0:
                for mixed in [False, True] if level == 2 else [False]:
                    forest = IsolationForest(
                        n_estimators=128, max_samples=1024, n_jobs=6, random_state=seed
                    )
                    jobs.append(
                        (
                            f"IF{level}" + ("_mixed" if mixed else ""),
                            forest,
                            a if mixed else a[:FIT],
                            None,
                        )
                    )
            for code, model, train_x, target in jobs:
                key = f"{code}_{seed}"
                print("Training", key, flush=True)
                start = perf_counter()
                kwargs = {}
                if code.endswith("downsample"):
                    rng = np.random.default_rng(seed)
                    rows = np.sort(
                        np.r_[
                            np.flatnonzero(y),
                            rng.choice(
                                np.flatnonzero(y == 0), int(y.sum()) * 5, replace=False
                            ),
                        ]
                    )
                    train_x, target = a[rows], y[rows]
                if code.endswith("event"):
                    from run_stage1 import run_bounds

                    runs = run_bounds(y == 1)
                    w = np.ones(len(y))
                    for left, right in runs:
                        w[left:right] = (y == 0).sum() / len(runs) / (right - left)
                    kwargs["sample_weight"] = w
                with threadpool_limits(limits=1, user_api="blas"):
                    model.fit(train_x, target, **kwargs)
                elapsed = perf_counter() - start
                val = score(model, v if code == "LR" else b)
                # A mixed forest saw the entire training set. Its reference is also mixed.
                ref = (
                    score(model, a if code.endswith("mixed") else cal)
                    if target is None
                    else []
                )
                np.savez_compressed(dest / f"{key}.npz", val=val, ref=ref)
                joblib.dump(model, dest / f"{key}.joblib", compress=2)
                records[key] = dict(
                    level=level,
                    train_seconds=elapsed,
                    rows=len(train_x),
                    columns=names,
                    seed=seed,
                )
                save(dest / "progress.json", records)
        del a, b, cal, jobs
    save(dest / "models.json", records)


if __name__ == "__main__":
    train()
