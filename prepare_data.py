import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluation import event_metrics, point_metrics, run_bounds
from swat_data import (
    LABEL_COLUMN,
    SPLIT_STARTS,
    load_swat,
    raw_directory,
    recording_stats,
    sha256,
)


NORMAL_COLOR = "#267681"
ATTACK_COLOR = "#b64c36"


def save_json(path: Path, content: dict) -> None:
    path.write_text(
        json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_splits(output_dir: Path, splits: dict[str, pd.DataFrame]) -> dict:
    summary = {
        "boundary_starts": {
            name: value.isoformat() for name, value in SPLIT_STARTS.items()
        },
        "splits": {},
    }
    for name, frame in splits.items():
        signals = frame.drop(columns=LABEL_COLUMN)
        path = output_dir / f"{name}.npz"
        np.savez_compressed(
            path,
            timestamps=frame.index.to_numpy(dtype="datetime64[s]"),
            signals=signals.to_numpy(dtype="float64"),
            feature_names=signals.columns.to_numpy(dtype="str"),
            labels=frame[LABEL_COLUMN].to_numpy(dtype="uint8"),
        )
        summary["splits"][name] = {
            **recording_stats(frame),
            "file": path.name,
            "sha256": sha256(path),
        }
    return summary


def fit_baseline(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    features = train.columns.drop(LABEL_COLUMN)
    train_labels = train[LABEL_COLUMN]
    validation_labels = validation[LABEL_COLUMN]
    if train_labels.nunique() != 2 or validation_labels.nunique() != 2:
        raise ValueError("Train and validation must each have both label classes")

    classifier = LogisticRegression(
        solver="lbfgs", class_weight="balanced", C=1.0, max_iter=500
    )
    pipeline = make_pipeline(StandardScaler(), classifier)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(train[features], train_labels)
        attack_scores = pipeline.predict_proba(validation[features])[:, 1]

    threshold = 0.5
    predictions = (attack_scores >= threshold).astype("uint8")
    scaler = pipeline.named_steps["standardscaler"]
    metrics = {
        "evaluated_split": "validation",
        "model": {
            "name": "LogisticRegression",
            "solver": classifier.solver,
            "class_weight": classifier.class_weight,
            "C": classifier.C,
            "max_iter": classifier.max_iter,
            "iterations": int(classifier.n_iter_[0]),
        },
        "threshold": threshold,
        "preprocessing": {
            "name": "StandardScaler",
            "fit_split": "train",
            "feature_count": len(features),
            "constant_training_features": features[scaler.var_ == 0].tolist(),
        },
        **point_metrics(validation_labels.to_numpy(), predictions),
    }
    details = pd.DataFrame(
        {
            "timestamp": validation.index,
            "actual": validation_labels.to_numpy(),
            "predicted": predictions,
            "attack_score": attack_scores,
        }
    )
    return metrics, details


def plot_class_distribution(output_dir: Path, stats: dict) -> None:
    names = [name.title() for name in stats]
    normal = [item["normal"] for item in stats.values()]
    attack = [item["anomalies"] for item in stats.values()]
    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    ax.bar(positions - 0.19, normal, width=0.34, color=NORMAL_COLOR, label="Normal")
    anomaly_bars = ax.bar(
        positions + 0.19, attack, width=0.34, color=ATTACK_COLOR, label="Attack"
    )
    rates = [f"{item['anomaly_fraction']:.1%}" for item in stats.values()]
    ax.bar_label(anomaly_bars, labels=rates, padding=4)
    ax.set(
        xticks=positions,
        xticklabels=names,
        ylabel="Samples",
        title="SWaT class distribution by split",
    )
    ax.ticklabel_format(axis="y", style="plain")
    ax.margins(y=0.14)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output_dir / "class_distribution.png", dpi=170)
    plt.close(fig)


@matplotlib.rc_context({"timezone": "UTC"})
def plot_signal_examples(output_dir: Path, validation: pd.DataFrame) -> None:
    # Format the workbook's naive timestamps as recorded, regardless of the local plotting timezone.
    first_attack = validation.index[validation[LABEL_COLUMN].eq(1)][0]
    example = validation.loc[
        first_attack - pd.Timedelta(minutes=20) : first_attack
        + pd.Timedelta(minutes=30)
    ]
    # Insert missing rows for display only, so lines and label shading stop at sampling gaps.
    example = example.asfreq("s")
    labels = example[LABEL_COLUMN].eq(1).to_numpy()
    bounds = run_bounds(labels)
    end_of_sample = example.index[-1] + pd.Timedelta(seconds=1)
    edges = example.index.append(pd.DatetimeIndex([end_of_sample]))
    tags = ["FIT101", "LIT301", "AIT402", "MV201"]

    fig, axes = plt.subplots(
        len(tags), 1, sharex=True, figsize=(10, 6.8), layout="constrained"
    )
    for tag, ax in zip(tags, axes):
        drawstyle = "steps-post" if tag.startswith("MV") else "default"
        ax.plot(
            example.index,
            example[tag],
            color=NORMAL_COLOR,
            linewidth=1,
            drawstyle=drawstyle,
        )
        for start, stop in bounds:
            ax.axvspan(
                edges[start], edges[stop], color=ATTACK_COLOR, alpha=0.15, linewidth=0
            )
        ax.set_ylabel(tag)
        ax.grid(axis="y", alpha=0.18)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set(
        xlim=(example.index[0], end_of_sample),
        xlabel=f"{first_attack.date()}  (recorded time)",
    )
    fig.suptitle(
        "Validation signals around the first labeled anomaly\nShading indicates Attack labels"
    )
    fig.savefig(output_dir / "signal_examples.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare SWaT and evaluate a pointwise baseline."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=raw_directory(),
        help="Directory containing the three XLSX files (default: SWAT_RAW_DIR or data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for splits, plots and validation outputs",
    )
    args = parser.parse_args()
    output_exists = (
        f"Choose a new output directory. The path already exists: {args.output_dir}"
    )
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(output_exists)

    try:
        splits, audit, intervals = load_swat(args.raw_dir)
    except (FileNotFoundError, NotADirectoryError) as error:
        parser.error(f"Cannot read the input workbooks: {error}")
    print("Fitting the supervised baseline", flush=True)
    metrics, predictions = fit_baseline(splits["train"], splits["validation"])
    metrics.update(event_metrics(predictions, intervals))

    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(output_exists)
    except OSError as error:
        parser.error(f"Cannot create the output directory: {error}")

    save_json(args.output_dir / "data_audit.json", audit)
    save_json(args.output_dir / "validation_metrics.json", metrics)
    predictions.to_csv(
        args.output_dir / "validation_predictions.csv",
        index=False,
        float_format="%.17g",
    )
    print("Exporting the chronological splits and figures", flush=True)
    split_summary = save_splits(args.output_dir, splits)
    plot_class_distribution(args.output_dir, split_summary["splits"])
    plot_signal_examples(args.output_dir, splits["validation"])
    save_json(args.output_dir / "splits.json", split_summary)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
