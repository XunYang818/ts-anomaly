"""One-factor validation sensitivity and native XGBoost TreeSHAP."""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from xgboost import DMatrix

from .data import (
    OUT,
    FIT,
    STOP,
    NORMAL,
    SIGNALS,
    SEEDS,
    SOURCE,
    read,
    load,
    intervals,
    ends,
)
from swat_data import sha256
from .metrics import budget_threshold, policies, evaluate, rank_metrics
from .tabular import score


def study():
    x, y, _ = load("train")
    v, actual, t = load("validation")
    log = intervals()
    common = ends(t, 60)
    v, actual, t = v[common].astype("f"), actual[common], t[common]
    table = []
    for name, grid in [
        (
            "XGB0_downsample_42",
            [
                {},
                {"max_depth": 3},
                {"max_depth": 9},
                {"learning_rate": 0.03},
                {"learning_rate": 0.12},
            ],
        ),
        (
            "IF0_42",
            [
                {},
                {"n_estimators": 64},
                {"n_estimators": 256},
                {"max_samples": 256},
                {"max_samples": 4096},
                {"max_features": 0.6},
            ],
        ),
    ]:
        print("Study", name, flush=True)
        base = joblib.load(OUT / "trees" / f"{name}.joblib")
        if name.startswith("XGB"):
            sample = v[::12]
            contrib = base.get_booster().predict(DMatrix(sample), pred_contribs=True)
            np.testing.assert_allclose(
                contrib.sum(axis=1), base.predict(sample, output_margin=True), atol=1e-4
            )
            pd.DataFrame(
                dict(
                    signal=SIGNALS,
                    gain=base.feature_importances_,
                    mean_abs_shap=abs(contrib[:, :-1]).mean(axis=0),
                )
            ).sort_values("mean_abs_shap", ascending=False).to_csv(
                OUT / "importance.csv", index=False
            )
            idx = np.sort(
                np.r_[
                    np.flatnonzero(y),
                    np.random.default_rng(42).choice(
                        np.flatnonzero(y == 0), int(y.sum()) * 5, replace=False
                    ),
                ]
            )
            a, b = x[idx].astype("f"), y[idx]
        else:
            a, b = x[:FIT].astype("f"), None
        for change in grid:
            print(change, flush=True)
            model = clone(base).set_params(**change).fit(a, b) if change else base
            s = score(model, v).astype(float)
            ref = score(model, x[STOP:NORMAL].astype("f")) if b is None else []
            th = policies(actual, s, ref)["default"]
            row, _ = evaluate(actual, t, s, th, log)
            table.append(
                dict(
                    model=name,
                    changed=str(change),
                    threshold=th,
                    **rank_metrics(actual, s),
                    **row,
                )
            )
    pd.DataFrame(table).to_csv(OUT / "sensitivity.csv", index=False)


def sampling():
    """Train on past rows only. Keep the same attacks and nested normal samples."""
    x, y, t = load("train")
    log = intervals()
    rows = []
    for day in ("2015-12-29", "2015-12-30"):
        start = np.datetime64(day)
        cut, stop = t.searchsorted([start, start + np.timedelta64(1, "D")])
        attacks = np.flatnonzero(y[:cut])
        normal = np.flatnonzero(y[:cut] == 0)
        for seed in SEEDS:
            # clone copies the hyperparameters but discards all fitted trees
            base = joblib.load(OUT / "trees" / f"XGB0_downsample_{seed}.joblib")
            pool = np.random.default_rng(seed).permutation(normal)
            for ratio in (1, 5, 20):
                idx = np.sort(np.r_[attacks, pool[: ratio * len(attacks)]])
                model = clone(base).fit(x[idx].astype("f"), y[idx])
                s = score(model, x[cut:stop].astype("f"))
                metrics, _ = evaluate(y[cut:stop], t[cut:stop], s, 0.5, log)
                rows.append(
                    dict(
                        day=day,
                        seed=seed,
                        ratio=ratio,
                        ap=rank_metrics(y[cut:stop], s)["ap"],
                        train_attack=len(attacks),
                        train_normal=len(idx) - len(attacks),
                        **metrics,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sampling.csv", index=False)


def confirm(active, t):
    """Require three consecutive observed seconds. Never backfill the first two."""
    adjacent = np.diff(t) == np.timedelta64(1, "s")
    alarm = np.zeros(len(t), dtype=bool)
    alarm[2:] = active[2:] & active[1:-1] & active[:-2] & adjacent[1:] & adjacent[:-1]
    return alarm


def alarm_study():
    from .neural import DEVICE, LSTMAE, detrend, normalize, windows, errors
    import torch

    lock = read(OUT / "lock.json")
    if lock["split_hash"] != sha256(SOURCE / "splits.json"):
        raise ValueError("Data split changed")
    x, _, t = load("train")
    cal = detrend(x[STOP:NORMAL], t[STOP:NORMAL])
    val, vy, vt = load("validation")
    val = detrend(val, vt)
    _, ty, tt = load("test")
    idx = ends(tt, 60)
    test = pd.read_csv(
        OUT / "predictions.csv.gz",
        parse_dates=["timestamp"],
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(tt[idx], test.timestamp.to_numpy())
    np.testing.assert_array_equal(ty[idx], test.actual)
    log = intervals()
    table = []
    events = []
    for seed in SEEDS:
        key = f"AE60_local_h64_{seed}"
        forest = f"IF0_{seed}"
        net = OUT / "neural"
        weights, prep = net / f"{key}.pt", net / f"{key}_prep.npz"
        rec = lock["models"][key]
        if rec["hashes"] != [sha256(weights), sha256(prep)]:
            raise ValueError("Changed LSTM checkpoint")
        model = LSTMAE(len(SIGNALS), rec["meta"]["width"]).to(DEVICE)
        model.load_state_dict(
            torch.load(weights, map_location=DEVICE, weights_only=True)
        )
        with np.load(prep) as p:
            ref = errors(model, windows(normalize(cal, p), t[STOP:NORMAL], 60), 60)
            valid_err = errors(model, windows(normalize(val, p), vt, 60), 60)
        with np.load(OUT / f"errors_{key}.npz") as f:
            test_err = f["errors"]
        with np.load(OUT / "trees" / f"{forest}.npz") as f:
            valid_if = f["val"][ends(vt, 60)]
        # Median of the five largest errors is the third largest error.
        median_cut = budget_threshold(np.partition(ref, -3, axis=1)[:, -3])
        for split, y, times, err, if_scores in [
            ("validation", vy, vt, valid_err, valid_if),
            ("test", ty, tt, test_err, test[forest].to_numpy()),
        ]:
            rows = ends(times, 60)
            top = np.partition(err, -5, axis=1)[:, -5:]
            for method, scores, cutoff in [
                ("IF", if_scores, lock["models"][forest]["limits"]["default"]),
                ("AE_mean", top.mean(axis=1), rec["limits"]["default"]),
                ("AE_median", np.median(top, axis=1), median_cut),
            ]:
                active = scores.astype(float) >= cutoff
                if split == "test" and method != "AE_median":
                    name = forest if method == "IF" else key
                    np.testing.assert_array_equal(active, test[name + "_pred"])
                for seconds in (1, 3):
                    alarm = active if seconds == 1 else confirm(active, times[rows])
                    metrics, detail = evaluate(y[rows], times[rows], alarm, 0.5, log)
                    for event in detail["logged_attacks"]["events"]:
                        events.append(
                            dict(
                                split=split,
                                method=method,
                                seed=seed,
                                seconds=seconds,
                                **event,
                            )
                        )
                    missed = [
                        str(e["attack_id"])
                        for e in detail["logged_attacks"]["events"]
                        if not e["hits"]
                    ]
                    table.append(
                        dict(
                            split=split,
                            method=method,
                            seed=seed,
                            seconds=seconds,
                            threshold=cutoff,
                            missed=" ".join(missed),
                            **metrics,
                        )
                    )
    pd.DataFrame(table).to_csv(OUT / "alarms.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "alarm_events.csv", index=False)


if __name__ == "__main__":
    study()
