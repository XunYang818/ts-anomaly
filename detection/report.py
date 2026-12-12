"""Build report panels and secondary analyses from frozen predictions."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation import run_bounds
from .data import OUT, SIGNALS, read, load, ends

KEYS = ["LR_42", "XGB0_downsample_42", "IF0_42", "AE60_local_h64_42"]
NAMES = ["LR", "XGBoost", "iForest", "LSTM-AE"]
COLORS = ["#395781", "#c35932", "#1a8278", "#7950a0"]
FIG = OUT / "figures"


def panel(title, rows=1, cols=1, size=(10, 4.6), **kw):
    fig, axes = plt.subplots(rows, cols, layout="constrained", figsize=size, **kw)
    fig.suptitle(title, fontsize=15, weight="bold", color="#173554")
    for ax in np.atleast_1d(axes).flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.16)
    return fig, axes


def finish(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def bar(ax, summary, col, title):
    means = summary[col + "_mean"].to_numpy()
    sd = summary[col + "_std"].to_numpy()
    x = np.arange(len(means))
    ax.bar(x, means, tick_label=NAMES, color=COLORS, width=0.62)
    repeated = np.isfinite(sd)
    ax.errorbar(
        x[repeated],
        means[repeated],
        yerr=sd[repeated],
        fmt="none",
        color="#192f49",
        capsize=4,
        lw=1.3,
    )
    tops = means + np.nan_to_num(sd)
    for i, top in enumerate(tops):
        ax.annotate(
            f"{means[i]:.2%}",
            (i, top),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, max(tops) * 1.22)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title)


def plot_style():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#23405c",
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def main_figure():
    summary = pd.read_csv(OUT / "seed_summary.csv", index_col="family")
    summary = summary.loc[[k.rsplit("_", 1)[0] for k in KEYS]]
    fig, axes = panel(
        "测试集表现   |   LR 为单次基线，其余为三次均值，误差线表示样本标准差",
        2,
        3,
        (12, 6.3),
    )
    for ax, (col, title) in zip(
        axes.flat,
        [
            ("accuracy", "准确率"),
            ("precision", "精确率"),
            ("recall", "召回率"),
            ("f1", "F1"),
            ("macro", "事件等权召回率"),
            ("fpr", "正常点误报率"),
        ],
    ):
        bar(ax, summary, col, title)
    finish(fig, "01_metrics")


def report():
    plot_style()
    test = pd.read_csv(OUT / "test.csv")
    val = pd.read_csv(OUT / "validation.csv")
    a = pd.read_csv(OUT / "attacks.csv")
    pred = pd.read_csv(
        OUT / "predictions.csv.gz",
        parse_dates=["timestamp"],
        float_precision="round_trip",
    )
    y = pred.actual.to_numpy()
    main = test.query("policy=='default'").set_index("model").loc[KEYS]
    valid = val.query("primary and policy=='default'").set_index("model").loc[KEYS]
    x, labels, t = load("test")
    idx = ends(t, 60)
    np.testing.assert_array_equal(labels[idx], y)
    np.testing.assert_array_equal(t[idx], pred.timestamp.to_numpy())
    main_figure()
    fig, axes = panel("测试集   |   阈值变化下的检测能力", 1, 2, (11, 4.8))
    for k, n, c in zip(KEYS, NAMES, COLORS):
        p, r, _ = precision_recall_curve(y, pred[k])
        f, h, _ = roc_curve(y, pred[k])
        axes[0].plot(r, p, c=c, label=f"{n}   AP {main.loc[k, 'ap']:.3f}", lw=1.4)
        axes[1].plot(f, h, c=c, label=f"{n}   AUC {main.loc[k, 'auc']:.3f}", lw=1.4)
    axes[0].axhline(y.mean(), ls="--", c="grey", label=f"异常占比 {y.mean():.2%}")
    axes[1].plot([0, 1], [0, 1], ls="--", c="grey")
    for ax, lx, ly in zip(axes, ["召回率", "误报率"], ["精确率", "召回率"]):
        ax.set(xlabel=lx, ylabel=ly, xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="upper right" if ax == axes[0] else "lower right", fontsize=9)
    finish(fig, "02_curves")
    mat = a.pivot(index="model", columns="attack_id", values="recall").loc[KEYS]
    lengths = a[a.model == KEYS[0]].set_index("attack_id").anomalies
    fig, ax = panel("测试集   |   每次攻击中被正确报警的异常点占比", size=(12, 3.6))
    ax.grid(False)
    ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set(
        yticks=range(4),
        yticklabels=NAMES,
        xticks=range(len(lengths)),
        xticklabels=[f"#{i}\n{lengths[i]} 秒" for i in mat.columns],
    )
    for (i, j), v in np.ndenumerate(mat.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.1%}",
            ha="center",
            va="center",
            color="white" if v > 0.55 else "#153049",
        )
    ax.set_xlabel("攻击编号与日志内异常样本数（每秒一个样本）")
    finish(fig, "03_events")
    tail = []
    for split, df in [("validation", valid), ("test", main)]:
        events = read(OUT / f"{split}_events.json")
        for k in KEYS:
            suffix = (
                "default"
                if split == "test"
                else ("top5" if k.startswith("AE") else "raw")
            )
            item = events[k + "_" + suffix]
            w = item["without_longest_label_run"]
            tail.append(
                dict(
                    split=split,
                    model=k,
                    recall=df.loc[k, "recall"],
                    precision=df.loc[k, "precision"],
                    reduced_recall=w["recall"],
                    reduced_precision=w["precision"],
                    largest_share=item["label_runs"]["longest_run_anomaly_fraction"],
                )
            )
    tail = pd.DataFrame(tail)
    tail.to_csv(OUT / "long_tail.csv", index=False)
    fig, axes = panel(
        "长异常段对逐点召回率的影响   |   固定预测，仅改变统计范围", 1, 2, (11, 4.6)
    )
    for ax, split, tag in zip(axes, ["validation", "test"], ["验证集", "测试集"]):
        rows = tail[tail.split == split]
        for i, (c, label) in enumerate(
            [("recall", "全部样本"), ("reduced_recall", "排除最长段")]
        ):
            b = ax.bar(
                np.arange(4) + 0.36 * (i - 0.5),
                rows[c],
                0.35,
                label=label,
                color=["#295982", "#df864a"][i],
            )
            ax.bar_label(b, labels=[f"{v:.1%}" for v in rows[c]], fontsize=9)
        ax.set(
            title=f"{tag}最长段占异常点 {rows.largest_share.iloc[0]:.2%}",
            xticks=range(4),
            xticklabels=NAMES,
            ylim=(0, 1.18),
        )
        ax.legend(ncol=2)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, "04_tail")
    fig, axes = panel("测试集   |   同一模型在三种校准策略下的表现", 1, 2, (11, 4.6))
    for ax, col, title in zip(axes, ["recall", "fpr"], ["召回率", "误报率"]):
        for j, (policy, tag) in enumerate(
            [
                ("default", "默认"),
                ("val_f1", "验证 F1 最优"),
                ("val_fpr", "验证误报率 ≤ 1%"),
            ]
        ):
            values = test[test.policy == policy].set_index("model").loc[KEYS, col]
            ax.bar(
                np.arange(4) + 0.25 * (j - 1),
                values,
                0.24,
                label=tag,
                color=["#2e597d", "#df864a", "#278578"][j],
            )
        ax.set(xticks=range(4), xticklabels=NAMES, title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper left", fontsize=9)
    finish(fig, "05_threshold")
    fig, axes = panel("LSTM-AE   |   训练过程与仪表去趋势对照", 1, 2, (11, 4.5))
    rec = read(OUT / "neural/models.json")[KEYS[-1]]
    hist = np.array(rec["loss"])
    for col, tag in enumerate(["训练", "早停监测"]):
        axes[0].plot(np.arange(1, len(hist) + 1), hist[:, col], label=tag)
    axes[0].axvline(rec["best_epoch"], color="grey", ls="--", label="选用轮次")
    axes[0].set(xlabel="轮次", ylabel="窗口重构均方误差", yscale="log")
    axes[0].legend()
    for j, k in enumerate(["AE60_h64_42", KEYS[-1]]):
        r = val[
            (val.model == k) & (val.policy == "default") & (val.score == "top5")
        ].iloc[0]
        axes[1].bar(
            np.arange(3) + 0.34 * (j - 0.5),
            [r.fpr, r.recall, r.f1],
            0.33,
            label=["原始信号", "AIT 去趋势"][j],
            color=["#ab6046", "#217b76"][j],
        )
    axes[1].set(
        xticks=range(3),
        xticklabels=["误报率", "召回率", "F1"],
        ylim=(0, 1.23),
        title="验证集",
    )
    axes[1].legend(ncol=2)
    finish(fig, "06_training")
    imp = pd.read_csv(OUT / "importance.csv")
    fig, axes = panel("XGBoost   |   训练分裂增益与验证集特征贡献", 1, 2, (10, 5))
    for ax, col, title in zip(
        axes,
        ["gain", "mean_abs_shap"],
        ["归一化增益", "平均绝对 TreeSHAP 值（对数几率）"],
    ):
        top = imp.nlargest(10, col).iloc[::-1]
        ax.barh(top.signal, top[col], color="#267681")
        ax.set_xlabel(title)
    finish(fig, "07_importance")
    case_plots(a, pred, x[idx], main)
    extra_plots(pred, main, val, a)


def case_plots(a, pred, x, main):
    k = KEYS[-1]
    fp = (pred[k + "_pred"] == 1) & (pred.actual == 0)
    spans = run_bounds(fp.to_numpy())
    start, stop = max(spans, key=lambda pair: pair[1] - pair[0])
    with np.load(OUT / f"errors_{k}.npz") as raw:
        profile = raw["errors"][start:stop].mean(axis=0)
    pd.DataFrame(dict(signal=SIGNALS, mean_squared_error=profile)).sort_values(
        "mean_squared_error", ascending=False
    ).to_csv(OUT / "false_alarm_channels.csv", index=False)
    cases = [(34, "P101"), (37, "P501"), (38, "AIT402"), (41, "LIT301"), (0, "AIT201")]
    for i, tag in cases:
        if i:
            row = a[(a.model == k) & (a.attack_id == i)].iloc[0]
            begin, end = pd.Timestamp(row.start), pd.Timestamp(row.end)
        else:
            begin, end = pred.timestamp[start], pred.timestamp[stop - 1]
        section = pred[
            (pred.timestamp >= begin - pd.Timedelta(seconds=90))
            & (pred.timestamp <= end + pd.Timedelta(seconds=90))
        ]
        sec = (section.timestamp - begin).dt.total_seconds()
        title = f"第 {i} 次攻击" if i else "LSTM-AE 最长连续误报"
        fig, axes = panel(
            f"{title}   |   {begin} 起，阴影为逐点异常标签",
            5,
            1,
            (11, 6.5),
            sharex=True,
        )
        axes[0].plot(sec, x[section.index, SIGNALS.index(tag)], c="#1b3548")
        axes[0].set_ylabel(tag, rotation=0, labelpad=31)
        axes[0].ticklabel_format(useOffset=False, style="plain", axis="y")
        for ax, key, n, c in zip(axes[1:], KEYS, NAMES, COLORS):
            ax.plot(sec, section[key] / main.loc[key, "threshold"], color=c, lw=1.15)
            ax.axhline(1, c="#39475a", ls="--", lw=1)
            ax.set_ylabel(n, rotation=0, labelpad=32)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(0, max(1.4, ax.get_ylim()[1]))
            ax.set_yticks([0, 1], ["0", "1"])
        for ax in axes:
            for left, right in run_bounds(section.actual.to_numpy() == 1):
                ax.axvspan(
                    sec.iloc[left], sec.iloc[right - 1] + 1, color="#eb9c4d", alpha=0.2
                )
            ax.set_xlim(sec.iloc[0], sec.iloc[-1])
        axes[-1].set_xlabel(
            "相对起点（秒）  ·  下四行是得分与阈值之比，虚线为报警阈值，超过 1 后采用对数刻度"
        )
        finish(fig, f"case_{i or 'false'}")


def extra_plots(pred, main, val, a):
    fig, axes = panel("测试集   |   正常点与异常点的得分分布", 2, 2, (11, 6))
    for ax, k, n in zip(axes.flat, KEYS, NAMES):
        z = np.log10(np.maximum(pred[k] / main.loc[k, "threshold"], 1e-9))
        bins = np.linspace(min(-0.1, z.min()), max(0.1, z.max()), 75)
        for i, tag, c in [(0, "正常", "#216c76"), (1, "异常", "#c45c39")]:
            values = z[pred.actual == i]
            ax.hist(
                values,
                bins,
                weights=np.ones(len(values)) / len(values),
                label=tag,
                alpha=0.66,
                color=c,
            )
        ax.axvline(0, ls="--", c="black", lw=1)
        ax.set(title=n, xlabel="log10（得分 / 阈值）", ylabel="类内占比")
        ax.legend()
    finish(fig, "08_scores")
    fig, axes = panel(
        "测试集   |   三个种子的逐点 F1 与事件等权召回率", 1, 2, (10, 4.6)
    )
    test = pd.read_csv(OUT / "test.csv")
    test = test.query("primary and policy=='default'")
    for ax, col in zip(axes, ["f1", "macro"]):
        for j, key in enumerate(KEYS):
            sub = test[test.model.str.startswith(key[:-2])]
            ax.scatter(
                j + np.linspace(-0.07, 0.07, len(sub)), sub[col], color=COLORS[j], s=48
            )
            ax.hlines(sub[col].mean(), j - 0.22, j + 0.22, color="#193a58")
        ax.set(
            xticks=range(4),
            xticklabels=NAMES,
            title="F1" if col == "f1" else "事件等权召回率",
            ylabel="点为单次运行，横线为均值",
        )
        ax.set_ylim(bottom=0)
    finish(fig, "09_seeds")
    summary = []
    for key in test.model:
        rows = a[a.model == key]
        for tag, group in rows.groupby(
            pd.cut(
                rows.anomalies,
                [0, 300, 600, np.inf],
                labels=["1-300", "301-600", ">600"],
            ),
            observed=True,
        ):
            summary.append(
                dict(
                    model=key,
                    seconds=tag,
                    events=len(group),
                    detected=int((group.hits > 0).sum()),
                    macro=group.recall.mean(),
                    recall=group.hits.sum() / group.anomalies.sum(),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "duration.csv", index=False)
    fig, axes = panel("XGBoost   |   类别不平衡处理对验证结果的影响", 1, 2, (11, 4.6))
    sub = (
        val.query("policy=='default'")
        .set_index("model")
        .loc[
            ["XGB0_" + s + "_42" for s in ("plain", "weighted", "event", "downsample")]
        ]
    )
    for ax, col, title in zip(axes, ["f1", "macro"], ["逐点 F1", "事件等权召回率"]):
        ax.bar(["不加权", "类别加权", "事件均衡", "正常下采样"], sub[col], color=COLORS)
        ax.set(title=title, ylim=(0, 1))
        ax.bar_label(ax.containers[0], labels=[f"{v:.1%}" for v in sub[col]])
    finish(fig, "10_balance")
