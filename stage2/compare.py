"""Compare a full rerun against the original predictions without relying on row order."""

import argparse
from pathlib import Path

import pandas as pd

from .data import OUT, read, save

TABLES = {
    "test.csv": ["model", "policy"],
    "validation.csv": ["model", "score", "policy"],
    "attacks.csv": ["model", "attack_id"],
    "sensitivity.csv": ["model", "changed"],
    "predictions.csv.gz": ["timestamp"],
}


def canonical(folder, name, keys):
    table = pd.read_csv(folder / name, float_precision="round_trip")
    if name == "test.csv":
        table = table.drop(columns=["train_s", "infer_s"])
    return table.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1)


def compare(first, repeat):
    if first.resolve() == repeat.resolve():
        raise ValueError("Select two different runs")
    split = read(first / "lock.json")["split_hash"]
    if split != read(repeat / "lock.json")["split_hash"]:
        raise ValueError("Different input splits")
    checked = {}
    for name, keys in TABLES.items():
        left = canonical(first, name, keys)
        right = canonical(repeat, name, keys)
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        checked[name] = len(left)
    result = dict(
        split_hash=split, exact_match_rows=checked, excluded=["train_s", "infer_s"]
    )
    save(repeat / "repeat_check.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    compare(OUT, args.repeat)
