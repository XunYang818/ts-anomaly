"""Recompute published metrics from the bundled tables."""

import csv
import json
from pathlib import Path
from statistics import mean
from unittest import TestCase

DOCS = Path(__file__).resolve().parents[1] / "docs" / "detection"


def rows(filename):
    with (DOCS / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Snapshot(TestCase):
    def test_baseline_document(self):
        folder = DOCS.parent / "baseline"
        record = json.loads(
            (folder / "validation_metrics.json").read_text(encoding="utf8")
        )
        document = (DOCS.parent / "数据准备与基线.md").read_text(encoding="utf8")
        (tn, fp), (fn, tp) = record["confusion_matrix"]
        for value in [
            (tn + tp) / (tn + fp + fn + tp),
            tp / (tp + fp),
            tp / (tp + fn),
            fp / (tn + fp),
        ]:
            self.assertIn(f"**{value:.2%}**", document)
        for label, values in zip(["Normal", "Attack"], record["confusion_matrix"]):
            self.assertIn(f"| {label} | {values[0]:,} | {values[1]:,} |", document)

    def test_reported_points(self):
        for file in [
            "validation.csv",
            "test.csv",
            "history.csv",
            "sensitivity.csv",
            "full_points.csv",
            "sampling.csv",
            "alarms.csv",
        ]:
            for row in rows(file):
                with self.subTest(
                    file=file, case=row.get("model", row.get("method", row.get("day")))
                ):
                    tn, fp, fn, tp = (int(row[k]) for k in ["tn", "fp", "fn", "tp"])
                    n = tn + fp + fn + tp
                    self.assertEqual(int(row["n"]), n)
                    self.assertAlmostEqual(float(row["accuracy"]), (tp + tn) / n)
                    self.assertAlmostEqual(
                        float(row["precision"]), tp / max(1, tp + fp)
                    )
                    self.assertAlmostEqual(float(row["recall"]), tp / (tp + fn))
                    self.assertAlmostEqual(
                        float(row["f1"]), 2 * tp / (2 * tp + fp + fn)
                    )
                    self.assertAlmostEqual(float(row["fpr"]), fp / (tn + fp))
                    if file == "validation.csv" and row["policy"] == "val_fpr":
                        self.assertLessEqual(fp * 100, tn + fp)

    def test_frozen_thresholds(self):
        lock = json.loads((DOCS / "lock.json").read_text(encoding="utf-8"))["models"]
        tests = rows("test.csv")
        validation = rows("validation.csv")
        self.assertEqual(len(tests), 3 * len(lock))
        self.assertEqual(len({(r["model"], r["policy"]) for r in tests}), len(tests))
        for r in tests:
            meta = lock[r["model"]]
            (val,) = [
                v
                for v in validation
                if v["model"] == r["model"]
                and v["policy"] == r["policy"]
                and v["score"] == meta["mode"]
            ]
            self.assertEqual(float(r["threshold"]), meta["limits"][r["policy"]])
            self.assertEqual(float(val["threshold"]), float(r["threshold"]))
            self.assertEqual(int(r["n"]), 140341)
            self.assertEqual(int(r["tp"]) + int(r["fn"]), 5305)

    def test_event_table(self):
        events = rows("attacks.csv")
        cover = {r["model"]: r for r in rows("coverage.csv")}
        for r in rows("test.csv"):
            if r["policy"] != "default":
                continue
            ev = [e for e in events if e["model"] == r["model"]]
            self.assertEqual(len(ev), int(r["events"]))
            self.assertEqual({int(e["attack_id"]) for e in ev}, set(range(32, 42)))
            self.assertEqual(int(r["detected"]), sum(int(e["hits"]) > 0 for e in ev))
            self.assertAlmostEqual(
                float(r["macro"]),
                mean(int(e["hits"]) / int(e["anomalies"]) for e in ev),
            )
            timely = [
                e
                for e in ev
                if e["first_new_alarm_seconds"]
                and float(e["first_new_alarm_seconds"]) < 60
            ]
            self.assertEqual(
                int(cover[r["model"]]["early_and_half"]),
                sum(int(e["hits"]) * 2 >= int(e["anomalies"]) for e in timely),
            )

    def test_matched_history(self):
        experiment = rows("history.csv")
        self.assertEqual(len(experiment), 24)
        for split in ("validation", "test"):
            for family in ("IF0", "AE60_local_h64"):
                for seed in (42, 73, 2026):
                    subset = [
                        r
                        for r in experiment
                        if r["split"] == split and r["model"] == f"{family}_{seed}"
                    ]
                    self.assertEqual(
                        {r["history"] for r in subset}, {"normal", "mixed"}
                    )
                    self.assertEqual(len({r["n"] for r in subset}), 1)

    def test_main_table_and_seed_statistics(self):
        from statistics import stdev

        document = (DOCS.parent / "异常检测与长尾分析.md").read_text(
            encoding="utf-8-sig"
        )
        table = rows("test.csv")
        families = {
            "LR": "LR",
            "XGB0_downsample": "XGBoost",
            "IF0": "iForest",
            "AE60_local_h64": "LSTM-AE",
        }
        stats = {r["family"]: r for r in rows("seed_summary.csv")}
        self.assertEqual(set(families), set(stats))
        for family, label in families.items():
            group = [
                r
                for r in table
                if r["policy"] == "default"
                and r["primary"] == "True"
                and r["model"].rsplit("_", 1)[0] == family
            ]
            group.sort(key=lambda r: int(r["model"].rsplit("_", 1)[1]))
            self.assertEqual(len(group), 1 if family == "LR" else 3)
            cells = [label]
            for name in (
                "accuracy",
                "precision",
                "recall",
                "f1",
                "ap",
                "fpr",
                "macro",
                "detected",
            ):
                values = [float(r[name]) for r in group]
                self.assertAlmostEqual(
                    mean(values), float(stats[family][name + "_mean"])
                )
                if len(values) > 1:
                    self.assertAlmostEqual(
                        stdev(values), float(stats[family][name + "_std"])
                    )
                if name == "detected":
                    cells.append("、".join(str(int(v)) for v in values))
                else:
                    value = f"{mean(values):.2%}"
                    if name == "f1" and len(values) > 1:
                        value += f" ± {100 * stdev(values):.2f}"
                    cells.append(value)
            self.assertIn("| " + " | ".join(cells) + " |", document)

    def test_snapshot_inventory(self):
        summary = json.loads((DOCS / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["validation_checked"], len(rows("validation.csv")))
        self.assertEqual(summary["points_checked"], len(rows("test.csv")))
        self.assertEqual(summary["event_records_checked"], len(rows("attacks.csv")))
        import re

        for path in [DOCS.parents[1] / "README.md", *DOCS.parent.glob("*.md")]:
            for link in re.findall(
                r"\]\(([^)]+)\)", path.read_text(encoding="utf-8-sig")
            ):
                if "://" not in link and not link.startswith("#"):
                    self.assertTrue((path.parent / link.split("#")[0]).exists(), link)

    def test_extra_controls(self):
        sampling = rows("sampling.csv")
        self.assertEqual(len(sampling), 18)
        for r in sampling:
            self.assertEqual(
                int(r["train_attack"]) * int(r["ratio"]), int(r["train_normal"])
            )
        alarms = rows("alarms.csv")
        self.assertEqual(len(alarms), 36)
        for split in ("validation", "test"):
            original = {
                r["model"]: r
                for r in rows(split + ".csv")
                if r["primary"] == "True" and r["policy"] == "default"
            }
            for seed in ("42", "73", "2026"):
                for method in ("IF", "AE_mean", "AE_median"):
                    pair = {
                        r["seconds"]: r
                        for r in alarms
                        if r["seed"] == seed
                        and r["method"] == method
                        and r["split"] == split
                    }
                    self.assertEqual(pair["1"]["threshold"], pair["3"]["threshold"])
                    for col in ("tp", "fp", "detected"):
                        self.assertLessEqual(int(pair["3"][col]), int(pair["1"][col]))
                    if method != "AE_median":
                        key = ("IF0_" if method == "IF" else "AE60_local_h64_") + seed
                        for col in ("tp", "fp", "tn", "fn", "new", "false_runs"):
                            self.assertEqual(pair["1"][col], original[key][col])

    def test_event_confirmation(self):
        from statistics import median

        events = rows("alarm_events.csv")
        self.assertEqual(len(events), 288)
        before = {}
        for e in events:
            key = (e["split"], e["method"], e["seed"], e["attack_id"])
            if e["seconds"] == "1":
                before[key] = e
        for e in events:
            if e["seconds"] == "3":
                first = before[e["split"], e["method"], e["seed"], e["attack_id"]]
                self.assertLessEqual(int(e["hits"]), int(first["hits"]))
                if int(e["hits"]):
                    self.assertGreaterEqual(
                        float(e["first_detection_seconds"]),
                        float(first["first_detection_seconds"]),
                    )
        for r in rows("alarms.csv"):
            group = [
                e
                for e in events
                if all(e[k] == r[k] for k in ("split", "method", "seed", "seconds"))
            ]
            self.assertEqual(len(group), int(r["events"]))
            self.assertEqual(len({e["attack_id"] for e in group}), len(group))
            self.assertEqual(sum(int(e["hits"]) > 0 for e in group), int(r["detected"]))
            self.assertAlmostEqual(
                mean(int(e["hits"]) / int(e["anomalies"]) for e in group),
                float(r["macro"]),
            )
            for field, summary in [
                ("first_detection_seconds", "delay"),
                ("first_new_alarm_seconds", "new_delay"),
            ]:
                observed = [float(e[field]) for e in group if e[field]]
                if observed:
                    self.assertEqual(median(observed), float(r[summary]))
                else:
                    self.assertEqual(r[summary], "")
