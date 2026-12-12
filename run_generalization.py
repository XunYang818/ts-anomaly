"""Train once, freeze, then evaluate the time splits and audit without refitting."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from detection.data import ends, load, read, save
from detection.metrics import budget_threshold
from generalization import protocol as p
from generalization.models import nearest, protonet, radii, score, trees
from swat_data import sha256


def train(out, variant):
    source = p.check_source()
    records = p.catalog()
    out.mkdir(parents=True, exist_ok=False)
    groups, prep, normal, cal, attacks = p.training(records, variant)
    joblib.dump((prep, normal), out / "inputs.joblib")
    few, opened, calibration = {}, {}, {}
    for seed in p.SEEDS:
        order = np.random.default_rng(seed).permutation(len(groups))
        for k in p.BUDGETS:
            chosen = sorted(order[:k].tolist())
            for method, fit in [("Proto", protonet), ("XGB", trees)]:
                key = f"{method}_{seed}_{k}"
                model = fit(normal, attacks[3][chosen], seed)
                calibration[key] = score(method, model, cal)
                cutoff = budget_threshold(calibration[key])
                few[key] = dict(
                    seed=seed, k=k, method=method, groups=chosen, threshold=cutoff
                )
                joblib.dump(model, out / f"{key}.joblib")
        print("Completed support draws", seed, flush=True)
    calibration["normal"] = nearest(cal, normal)
    for f in p.FAMILIES:
        chosen = [i for i, g in enumerate(groups) if f not in g["families"]]
        known = attacks[12][chosen]
        limit, calibration[f] = radii(known)
        opened[f] = dict(groups=chosen, radius=limit)
        np.save(out / f"{f}.npy", known.reshape(-1, normal.shape[1]))
    np.savez(out / "calibration.npz", **calibration)
    lock = dict(
        **source,
        variant=variant,
        records=records,
        groups=groups,
        few=few,
        opened=opened,
        normal_radius=budget_threshold(calibration["normal"]),
        hashes={file.name: sha256(file) for file in out.iterdir()},
    )
    save(out / "protocol.json", lock)
    return lock


def verify(out, step, variant=None):
    lock = read(out / "protocol.json")
    if variant is not None and variant != lock["variant"]:
        raise ValueError(
            f"--variant {variant} conflicts with {out / 'protocol.json'} "
            f"(trained with {lock['variant']})"
        )
    for key, value in p.check_source().items():
        if lock[key] != value:
            raise ValueError(f"Data source differs from the training record: {key}")
    if lock["records"] != p.catalog():
        raise ValueError("Changed catalog")
    if step == "predict":
        files = [
            "inputs.joblib",
            *(f"{key}.joblib" for key in lock["few"]),
            *(f"{f}.npy" for f in lock["opened"]),
        ]
    elif step == "audit":
        files = ["calibration.npz"]
    else:
        files = []
    for name in files:
        if sha256(out / name) != lock["hashes"][name]:
            raise ValueError(f"Changed file: {name}")
    return lock


def predict(out, lock):
    prep, normal = joblib.load(out / "inputs.joblib")
    models = {key: joblib.load(out / f"{key}.joblib") for key in lock["few"]}
    refs = {f: np.load(out / f"{f}.npy") for f in lock["opened"]}
    for split in p.SPLITS:
        x, _, t = load(split)
        rows = ends(t, p.WINDOW)
        z = p.transform(x, rows, prep)
        scores = dict(time=t[rows], normal=nearest(z, normal))
        for key, model in models.items():
            scores[key] = score(lock["few"][key]["method"], model, z)
        for f, ref in refs.items():
            scores[f] = nearest(z, ref)
        np.savez(out / f"{split}.npz", **scores)
        print("Saved", split, len(z), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "predict", "report", "audit", "all"])
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--variant",
        choices=["base", "delta"],
        help="Default: base for training, saved variant for an existing --out",
    )
    args = parser.parse_args()
    variant = args.variant or "base"
    out, step = args.out or Path(f"outputs/generalization-{variant}"), args.step
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        if step in ("train", "all"):
            lock = train(out, variant)
        else:
            lock = verify(out, step, args.variant)
        if step in ("predict", "all"):
            if any((out / f"{s}.npz").exists() for s in p.SPLITS):
                raise FileExistsError("Use a new output directory")
            predict(out, lock)
        if step in ("report", "all"):
            from generalization.report import report

            report(out, lock)
        if step in ("audit", "all"):
            from generalization.audit import audit

            audit(out, lock)


if __name__ == "__main__":
    main()
