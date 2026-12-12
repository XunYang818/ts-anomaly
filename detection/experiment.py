"""Validation ablations, configuration lock and separate final inference."""

from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from swat_data import sha256
from .data import (
    OUT,
    SOURCE,
    SEEDS,
    load,
    read,
    save,
    features,
    intervals,
    ends,
    verify_source,
)
from .metrics import evaluate, rank_metrics, policies
from .neural import DEVICE, LSTMAE, detrend, normalize, windows, errors, scores
from .tabular import score

TREES, NET = OUT / "trees", OUT / "neural"
PRIMARY = ("LR", "XGB0_downsample", "IF0", "AE60_local_h64")
SCORING = "top5"
EXTRA = ("IF2_mixed_42", "AE60_h64_mixed_42")


def candidates():
    for folder in (TREES, NET):
        verify_source(folder)
        for key, meta in read(folder / "models.json").items():
            with np.load(folder / f"{key}.npz") as f:
                if folder == TREES:
                    yield key, meta, "raw", np.arange(len(f["val"])), f["val"], f["ref"]
                else:
                    for mode in ("mean", "top5", "norm"):
                        yield key, meta, mode, f["rows"], f[mode], f["ref_" + mode]


def artifacts(key):
    if key.startswith("AE"):
        return [NET / f"{key}.pt", NET / f"{key}_prep.npz"]
    return [TREES / f"{key}.joblib"]


def freeze():
    if (OUT / "lock.json").exists():
        raise FileExistsError("Choose a new SWAT_OUT for a new experiment")
    _, y, t = load("validation")
    log = intervals()
    table, selected, detail = [], {}, {}
    common = ends(t, 60)
    for key, meta, mode, rows, s, ref in candidates():
        primary = key.rsplit("_", 1)[0] in PRIMARY and mode in ("raw", SCORING)
        chosen = primary or (key in EXTRA and mode in ("raw", SCORING))
        np.testing.assert_array_equal(rows, ends(t, meta.get("window", 1)))
        if (
            len(rows) != len(s)
            or not np.isfinite(s).all()
            or not np.isfinite(ref).all()
        ):
            raise ValueError(f"Invalid validation scores: {key}")
        if meta.get("window", 1) <= 60:
            s = s[np.searchsorted(rows, common)]
            rows = common
        s = s.astype(float)
        limits = policies(y[rows], s, ref)
        ranks = rank_metrics(y[rows], s)
        if chosen:
            selected[key] = dict(
                primary=primary,
                meta=meta,
                mode=mode,
                limits=limits,
                hashes=[sha256(p) for p in artifacts(key)],
            )
        for policy, th in limits.items():
            row, events = evaluate(y[rows], t[rows], s, th, log)
            table.append(
                dict(
                    model=key,
                    score=mode,
                    policy=policy,
                    threshold=th,
                    primary=primary,
                    **ranks,
                    **row,
                )
            )
            if policy == "default":
                detail[f"{key}_{mode}"] = events
    expected = {"LR_42", *EXTRA} | {
        f"{model}_{seed}" for model in PRIMARY[1:] for seed in SEEDS
    }
    if set(selected) != expected:
        raise ValueError("Incomplete model set")
    pd.DataFrame(table).to_csv(OUT / "validation.csv", index=False)
    save(OUT / "validation_events.json", detail)
    save(
        OUT / "lock.json",
        dict(models=selected, split_hash=sha256(SOURCE / "splits.json")),
    )


def infer(key, record, x, t, common, folder=None):
    root = folder or (NET if key.startswith("AE") else TREES)
    meta = record["meta"]
    if key.startswith("AE"):
        prep = dict(np.load(root / f"{key}_prep.npz"))
        model = LSTMAE(len(prep["cols"]), meta["width"]).to(DEVICE)
        model.load_state_dict(
            torch.load(root / f"{key}.pt", weights_only=True, map_location=DEVICE)
        )
        if meta.get("local"):
            x = detrend(x, t)
        data = windows(normalize(x, prep), t, meta["window"])
        np.testing.assert_array_equal(data[1], common)
        err = errors(model, data, meta["window"])
        np.savez_compressed((folder or OUT) / f"errors_{key}.npz", errors=err)
        return scores(err, prep["scale"])[record["mode"]].astype(float)
    model = joblib.load(root / f"{key}.joblib")
    values = x if key.startswith("LR") else features(x, t, meta["level"])[0]
    return score(model, values).astype(float)


def test():
    lock = read(OUT / "lock.json")
    if sha256(SOURCE / "splits.json") != lock["split_hash"]:
        raise ValueError("Splits changed after validation")
    for key, rec in lock["models"].items():
        if rec["hashes"] != [sha256(p) for p in artifacts(key)]:
            raise ValueError("Checkpoint changed: " + key)
    x, y, t = load("test")
    common = ends(t, 60)
    log = intervals()
    table, detail, preds, full, attacks = (
        [],
        {},
        dict(timestamp=t[common], actual=y[common]),
        [],
        [],
    )
    for key, rec in lock["models"].items():
        print("Test", key, flush=True)
        start = perf_counter()
        s = infer(key, rec, x, t, common)
        elapsed = perf_counter() - start
        if not np.isfinite(s).all():
            raise ValueError(f"Non-finite test scores for {key}")
        if not key.startswith("AE"):
            row, _ = evaluate(y, t, s, rec["limits"]["default"], log)
            full.append(dict(model=key, **rank_metrics(y, s), **row))
            s = s[common]
        preds[key] = s
        ranks = rank_metrics(y[common], s)
        for policy, th in rec["limits"].items():
            row, events = evaluate(y[common], t[common], s, th, log)
            table.append(
                dict(
                    model=key,
                    primary=rec["primary"],
                    policy=policy,
                    threshold=th,
                    **ranks,
                    **row,
                    train_s=rec["meta"]["train_seconds"],
                    infer_s=elapsed,
                )
            )
            detail[f"{key}_{policy}"] = events
            if policy == "default":
                preds[key + "_pred"] = (s >= th).astype("uint8")
                attacks.extend(
                    dict(model=key, **e) for e in events["logged_attacks"]["events"]
                )
    save(OUT / "test_events.json", detail)
    pd.DataFrame(attacks).to_csv(OUT / "attacks.csv", index=False)
    pd.DataFrame(preds).to_csv(OUT / "predictions.csv.gz", index=False)
    pd.DataFrame(full).to_csv(OUT / "full_points.csv", index=False)
    result = pd.DataFrame(table)
    result.to_csv(OUT / "test.csv", index=False)
    summary = result.query("primary and policy == 'default'").copy()
    summary["family"] = summary.model.str.rsplit("_", n=1).str[0]
    stats = summary.groupby("family")[
        ["accuracy", "precision", "recall", "f1", "ap", "fpr", "macro", "detected"]
    ].agg(["mean", "std"])
    stats.columns = [f"{name}_{stat}" for name, stat in stats.columns]
    stats.to_csv(OUT / "seed_summary.csv")
    print(
        summary[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "ap",
                "fpr",
                "detected",
                "macro",
            ]
        ]
    )
