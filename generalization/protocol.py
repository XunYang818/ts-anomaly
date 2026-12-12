"""Time alignment, recorded target families and independent annotation budgets."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from detection.data import (
    attack_log_path,
    FIT,
    STOP,
    NORMAL,
    ends,
    intervals,
    load,
    read,
    manifest_sha256,
    source_hashes,
)
from swat_data import SIGNALS

FAMILIES = ("LIT", "FIT", "AIT", "P")
SPLITS = ("validation", "test")
MODES = ("closed", "open", "gate_closed", "gate_open")
RADIUS_FACTORS = (0.8, 0.9, 1.0, 1.1, 1.2)
BUDGETS = (1, 3, 5, 10, 19)
WINDOW = 60
SEEDS = (42, 73, 2026, 7, 123)
SNAPSHOT = Path("docs/detection/lock.json")


def check_source():
    hashes = source_hashes()
    digest = hashes["splits.json"]
    if digest != read(SNAPSHOT)["split_hash"]:
        raise ValueError("Expected the same time split as the detection experiment")
    return dict(
        split_hash=digest,
        detection_lock=manifest_sha256(SNAPSHOT),
        audit_hash=hashes["data_audit.json"],
    )


def families(target):
    result = set()
    for token in re.split("[,;]", target.upper()):
        match = re.fullmatch(r"\s*([A-Z]+)-?(\d+)\s*", token)
        if not match:
            raise ValueError(target)
        result.add(match[1])
    return sorted(result)


def catalog():
    df = pd.read_excel(attack_log_path(), engine="calamine")
    targets = df.set_index("Attack #")["Attack Point"]
    records = []
    for e in intervals():
        target = targets.loc[e.attack_id]
        records.append(
            dict(
                id=e.attack_id,
                start=e.start.isoformat(),
                end=e.end.isoformat(),
                target=target,
                families=families(target),
            )
        )
    return records


def group_events(records):
    groups = []
    for r in sorted(records, key=lambda v: v["start"]):
        if not groups or groups[-1]["end"] < r["start"]:
            groups.append(dict(start=r["start"], end=r["end"], ids=[], families=[]))
        g = groups[-1]
        g["end"] = max(g["end"], r["end"])
        g["ids"].append(r["id"])
        g["families"] = sorted(set(g["families"] + r["families"]))
    return groups


def anchors(t, y, group, count):
    left, right = (
        np.searchsorted(t, np.datetime64(group["start"])),
        np.searchsorted(t, np.datetime64(group["end"]), side="right"),
    )
    if (
        right - left < 3 * WINDOW
        or not y[left:right].all()
        or not (np.diff(t[left:right]) == np.timedelta64(1, "s")).all()
    ):
        raise ValueError(f"Unusable interval: {group}")
    return np.linspace(left + WINDOW - 1, right - 1, count, dtype=int)


def raw(x, rows):
    return np.hstack([x[rows], x[rows] - x[rows - WINDOW + 1]])


def transform(x, rows, prep):
    z = np.clip((raw(x, rows) - prep["center"]) / prep["scale"], -8, 8).astype("f")
    if prep["variant"] == "delta":
        z[:, [i for i, name in enumerate(SIGNALS) if name.startswith("AIT")]] = 0
    return z


def training(records, variant):
    x, y, t = load("train")
    groups = group_events([r for r in records if np.datetime64(r["end"]) <= t[-1]])
    if len(groups) < max(BUDGETS):
        raise ValueError(f"Need {max(BUDGETS)} training groups, found {len(groups)}")
    fit_rows = ends(t[:FIT], WINDOW, WINDOW)
    base = raw(x, fit_rows)
    sd = base.std(axis=0)
    prep = dict(
        variant=variant, center=base.mean(axis=0), scale=np.where(sd < 1e-8, 1, sd)
    )
    normal = transform(
        x, fit_rows[np.linspace(0, len(fit_rows) - 1, 2048, dtype=int)], prep
    )
    cal = transform(x, STOP + ends(t[STOP:NORMAL], WINDOW), prep)
    attacks = {}
    for count in (3, 12):
        idx = np.stack([anchors(t, y, g, count) for g in groups])
        attacks[count] = transform(x, idx.ravel(), prep).reshape(len(groups), count, -1)
    return groups, prep, normal, cal, attacks


def truth(y, t, records):
    ids = np.zeros(len(t), dtype=int)
    for r in records:
        mask = (
            (t >= np.datetime64(r["start"])) & (t <= np.datetime64(r["end"])) & (y == 1)
        )
        if ids[mask].any():
            raise ValueError("Ambiguous evaluation event")
        ids[mask] = r["id"]
    return ids


def labels(y, ids, records, family):
    unknown = [r["id"] for r in records if family in r["families"]]
    return np.where(
        y == 0, 0, np.where(ids == 0, -1, np.where(np.isin(ids, unknown), 2, 1))
    )
