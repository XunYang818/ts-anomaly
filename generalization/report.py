"""Paired metrics and per-event evidence for few-shot and open-set detection."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from detection.data import ends, load, save
from .models import decide
from .protocol import labels, truth, WINDOW, MODES, SPLITS, RADIUS_FACTORS


def ratio(a, b):
    return a / b if b else 0.0


def metrics(y, pred, events):
    alarm = pred > 0
    tp = np.count_nonzero(alarm & (y == 1))
    fp = np.count_nonzero(alarm) - tp
    fn = np.count_nonzero(y) - tp
    tn = len(y) - tp - fp - fn
    coverage = [e["hits"] / e["points"] for e in events]
    return dict(
        n=len(y),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=(tn + tp) / len(y),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=fp / (fp + tn),
        events=len(events),
        detected=np.count_nonzero(coverage),
        macro=np.mean(coverage),
    )


def three_way(actual, pred):
    keep = actual >= 0
    c = confusion_matrix(actual[keep], pred[keep], labels=[0, 1, 2])
    f = [ratio(2 * c[i, i], c[i].sum() + c[:, i].sum()) for i in range(3)]
    return dict(
        **{f"c{i}{j}": c[i, j] for i, j in np.ndindex(3, 3)},
        untyped=(~keep).sum(),
        known_recall=ratio(c[1, 1], c[1].sum()),
        unknown_detection=ratio(c[2, 1:].sum(), c[2].sum()) if c[2].sum() else np.nan,
        unknown_recall=ratio(c[2, 2], c[2].sum()) if c[2].sum() else np.nan,
        unknown_precision=ratio(c[2, 2], c[:, 2].sum()),
        unknown_f1=f[2] if c[2].sum() else np.nan,
        macro_f1=np.mean(f) if c[2].sum() else np.nan,
    )


def event_rows(split, key, indices, pred, actual):
    rows = []
    for i, idx in indices.items():
        values = pred[idx]
        rows.append(
            dict(
                split=split,
                key=key,
                id=i,
                actual=actual[idx[0]],
                points=len(idx),
                hits=np.count_nonzero(values),
                rejected=np.count_nonzero(values == 2),
            )
        )
    return rows


def unknown_coverage(events):
    rates = [e["rejected"] / e["points"] for e in events if e["actual"] == 2]
    return np.mean(rates) if rates else np.nan


def radius_study(split, family, normal, known, rn, rk, indices, actual):
    """Vary only the known-class radius. The normal gate stays fixed."""
    for factor in RADIUS_FACTORS:
        radius = rk * factor
        pred = decide(normal, known, rn, radius, reject=True, gate=True)
        detail = event_rows(split, family, indices, pred, actual)
        stats = three_way(actual, pred)
        yield dict(
            split=split,
            family=family,
            factor=factor,
            radius=radius,
            unknown_event_recall=unknown_coverage(detail),
            **stats,
        )


def summarize(out, lock):
    few, opened, events, sensitivity = [], [], [], []
    records = lock["records"]
    for split in SPLITS:
        _, y, t = load(split)
        rows = ends(t, WINDOW)
        y, t = y[rows], t[rows]
        ids = truth(y, t, records)
        indices = {i: np.flatnonzero(ids == i) for i in np.unique(ids[ids > 0])}
        with np.load(out / f"{split}.npz") as a:
            np.testing.assert_array_equal(t, a["time"])
            for key, rec in lock["few"].items():
                s = a[key]
                pred = (s >= rec["threshold"]).astype(int)
                detail = event_rows(split, key, indices, pred, y)
                events.extend(detail)
                few.append(
                    dict(
                        split=split,
                        key=key,
                        **{k: v for k, v in rec.items() if k != "groups"},
                        ap=average_precision_score(y, s),
                        **metrics(y, pred, detail),
                    )
                )
            normal = a["normal"]
            for family, rec in lock["opened"].items():
                actual = labels(y, ids, records, family)
                known = a[family]
                sensitivity.extend(
                    radius_study(
                        split,
                        family,
                        normal,
                        known,
                        lock["normal_radius"],
                        rec["radius"],
                        indices,
                        actual,
                    )
                )
                for mode in MODES:
                    key = f"{family}_{mode}"
                    pred = decide(
                        normal,
                        known,
                        lock["normal_radius"],
                        rec["radius"],
                        mode.endswith("open"),
                        mode.startswith("gate"),
                    )
                    detail = event_rows(split, key, indices, pred, actual)
                    events.extend(detail)
                    opened.append(
                        dict(
                            split=split,
                            key=key,
                            family=family,
                            mode=mode,
                            training_groups=len(rec["groups"]),
                            **metrics(y, pred, detail),
                            **three_way(actual, pred),
                            unknown_event_recall=unknown_coverage(detail),
                        )
                    )
    return tuple(pd.DataFrame(rows) for rows in (few, opened, events, sensitivity))


def figures(out, avg, opened):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#acb9c8",
            "text.color": "#172e46",
            "axes.titlecolor": "#172e46",
        }
    )
    colors = ["#087e80", "#c05426"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, col, title in zip(
        axes, ["ap", "f1", "fpr"], ["平均精度 AP", "逐点 F1", "正常点误报率"]
    ):
        for color, method in zip(colors, ["Proto", "XGB"]):
            g = avg[(avg.split == "test") & (avg.method == method)]
            ax.errorbar(
                range(len(g)),
                100 * g[col + "_mean"],
                yerr=100 * g[col + "_std"],
                color=color,
                capsize=3,
                marker="o",
                label=method,
            )
        ax.set_xticks(range(len(g)), g.k)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("训练异常事件组数")
    axes[-1].legend(frameon=False)
    fig.suptitle(
        "小样本对照   /   测试集，五次运行均值 ± 样本标准差（%）",
        x=0.04,
        ha="left",
        weight="bold",
    )
    fig.tight_layout(pad=1.5)
    fig.savefig(out / "few.png", dpi=180)
    plt.close(fig)
    g = opened[(opened.split == "test") & (opened["mode"] == "gate_open")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6))
    for ax, row in zip(axes, g.itertuples()):
        c = np.array([[getattr(row, f"c{i}{j}") for j in range(3)] for i in range(3)])
        z = c / c.sum(1, keepdims=True)
        ax.imshow(z, cmap="Blues", vmin=0, vmax=1)
        ax.set_title("留出 " + row.family)
        for i, j in np.ndindex(3, 3):
            ax.text(
                j,
                i,
                f"{z[i, j]:.1%}",
                ha="center",
                va="center",
                color="white" if z[i, j] > 0.55 else "#172e46",
            )
        ax.set_xticks(range(3), ["正常", "已知", "未知"])
        ax.set_yticks(range(3), ["正常", "已知", "未知"] if ax == axes[0] else [])
        ax.tick_params(length=0)
    fig.suptitle(
        "开放集拒识   /   测试集按真实类别逐行归一化，列为预测类别",
        x=0.04,
        ha="left",
        weight="bold",
    )
    fig.tight_layout(pad=1.3)
    fig.savefig(out / "open.png", dpi=180)
    plt.close(fig)


def report(out, lock):
    few, opened, events, sensitivity = summarize(out, lock)
    avg = few.groupby(["split", "method", "k"])[
        ["accuracy", "precision", "recall", "f1", "ap", "fpr", "macro", "detected"]
    ].agg(["mean", "std"])
    avg.columns = ["_".join(col) for col in avg.columns]
    avg = avg.reset_index()
    target = out / "tables"
    target.mkdir(exist_ok=True)
    for name, data in [
        ("few", few),
        ("summary", avg),
        ("open", opened),
        ("events", events),
        ("radius", sensitivity),
    ]:
        data.to_csv(target / f"{name}.csv", index=False)
    save(target / "protocol.json", {k: v for k, v in lock.items() if k != "hashes"})
    figures(target, avg, opened)
