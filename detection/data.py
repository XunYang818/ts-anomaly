"""SWaT split files and causal features."""

import json
import os
from hashlib import sha256 as hash_bytes
from pathlib import Path

import numpy as np
import pandas as pd

from swat_data import sha256, SIGNALS, ATTACK_LOG, load_attack_intervals, raw_directory

SOURCE = Path(os.getenv("SWAT_SOURCE", "outputs/baseline"))
OUT = Path(os.getenv("SWAT_OUT", "outputs/detection"))
SEEDS = (42, 73, 2026)
FIT, STOP, NORMAL = 405000, 450000, 495000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def manifest_sha256(path: Path) -> str:
    """Use the published manifests' CRLF convention on every platform."""
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hash_bytes(content).hexdigest()


def split_hash():
    return manifest_sha256(SOURCE / "splits.json")


def source_hashes():
    return {
        "splits.json": split_hash(),
        "data_audit.json": manifest_sha256(SOURCE / "data_audit.json"),
    }


def training_source(folder):
    """Pin training scores to their actual split and attack log before fitting."""
    save(folder / "source.json", source_hashes())


def verify_source(folder):
    recorded = read(folder / "source.json")
    if recorded != source_hashes():
        raise ValueError(f"Data changed since training in {folder}")


def attack_log_path():
    return raw_directory() / ATTACK_LOG


def intervals():
    log, audit = load_attack_intervals(attack_log_path())
    if (
        audit["sha256"]
        != read(SOURCE / "data_audit.json")["attack_log_comparison"]["sha256"]
    ):
        raise ValueError("Attack log changed")
    return log


def load(split):
    record = read(SOURCE / "splits.json")["splits"][split]
    path = SOURCE / record["file"]
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Split changed: {split}")
    with np.load(path) as f:
        x, y, t = f["signals"], f["labels"], f["timestamps"]
        if tuple(f["feature_names"]) != SIGNALS:
            raise ValueError("Unexpected signal order")
    if split == "train" and (
        y[:NORMAL].any()
        or str(t[NORMAL - 1])
        != read(SOURCE / "data_audit.json")["recordings"]["normal_recording"]["end"]
    ):
        raise ValueError("Check the normal recording boundary")
    return x, y, t


def segments(t):
    cuts = np.flatnonzero(np.diff(t) != np.timedelta64(1, "s")) + 1
    return list(zip(np.r_[0, cuts], np.r_[cuts, len(t)]))


def ends(t, window, step=1):
    return np.concatenate([np.arange(i + window - 1, j, step) for i, j in segments(t)])


def features(x, t, level):
    """Short histories at startup use available points, never future samples."""
    if not level:
        return x.astype("f"), list(SIGNALS)
    blocks = []
    for a, b in segments(t):
        frame = pd.DataFrame(x[a:b], columns=SIGNALS)
        diff = frame.diff().fillna(0)
        parts = [frame, diff.add_prefix("d1_")]
        for lag in (10, 30):
            parts.append(
                (
                    frame - frame.shift(lag, fill_value=np.nan).fillna(frame.iloc[0])
                ).add_prefix(f"d{lag}_")
            )
        if level == 2:
            sensor = [
                c
                for c in SIGNALS
                if not (c.startswith(("MV", "UV")) or c[1:].isdigit())
            ]
            switch = [c for c in SIGNALS if c not in sensor]
            rolled = frame[sensor].rolling(60, min_periods=1)
            parts.extend(
                [
                    rolled.mean().add_prefix("mean_"),
                    rolled.std(ddof=0).add_prefix("sd_"),
                    (rolled.max() - rolled.min()).add_prefix("range_"),
                    diff[switch]
                    .ne(0)
                    .rolling(60, min_periods=1)
                    .sum()
                    .add_prefix("switch_"),
                ]
            )
        result = pd.concat(parts, axis=1)
        blocks.append(result.to_numpy(dtype="f"))
    return np.vstack(blocks), list(result.columns)
