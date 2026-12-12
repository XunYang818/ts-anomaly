"""Check the shared numerical results without workbooks or ML packages."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "docs"
DIRS = [ROOT / "generalization" / name for name in ("base", "delta")]


def rows(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def protocol(folder):
    return json.loads((folder / "protocol.json").read_text(encoding="utf8"))


class GeneralizationSnapshot(TestCase):
    def test_input_hashes(self):
        files = {
            "split_hash": ROOT / "baseline" / "splits.json",
            "audit_hash": ROOT / "baseline" / "data_audit.json",
            "detection_lock": ROOT / "detection" / "lock.json",
        }
        for folder in DIRS:
            run = protocol(folder)
            for key, path in files.items():
                with self.subTest(variant=folder.name, file=path.name):
                    text = path.read_text(encoding="utf8").replace("\n", "\r\n")
                    self.assertEqual(run[key], sha256(text.encode("utf8")).hexdigest())

    def test_matched_splits(self):
        base, delta = map(protocol, DIRS)
        source = json.loads(
            (ROOT / "detection" / "lock.json").read_text(encoding="utf8")
        )
        for run in [base, delta]:
            self.assertEqual(run["split_hash"], source["split_hash"])
            self.assertEqual(len(run["groups"]), 19)
            self.assertIn([10, 11], [g["ids"] for g in run["groups"]])
            for f, rec in run["opened"].items():
                self.assertEqual(
                    rec["groups"],
                    [i for i, g in enumerate(run["groups"]) if f not in g["families"]],
                )
            for key, rec in run["few"].items():
                self.assertEqual(rec["groups"], base["few"][key]["groups"])
                self.assertEqual(
                    rec["groups"], run["few"][key.replace("Proto", "XGB")]["groups"]
                )
                self.assertEqual(len(set(rec["groups"])), rec["k"])

    def test_aggregates(self):
        for folder in DIRS:
            raw = rows(folder, "few")
            summary = rows(folder, "summary")
            self.assertEqual(len(summary), 20)
            for r in summary:
                group = [
                    a
                    for a in raw
                    if all(a[k] == r[k] for k in ("split", "method", "k"))
                ]
                self.assertEqual(len({a["seed"] for a in group}), 5)
                for field in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "ap",
                    "fpr",
                    "macro",
                    "detected",
                ):
                    data = [float(a[field]) for a in group]
                    self.assertAlmostEqual(mean(data), float(r[field + "_mean"]))
                    self.assertAlmostEqual(stdev(data), float(r[field + "_std"]))

    def test_radius_comparisons(self):
        for folder in DIRS:
            reference = {
                (r["split"], r["family"]): r
                for r in rows(folder, "open")
                if r["mode"] == "gate_open"
            }
            table = rows(folder, "radius")
            self.assertEqual(len(table), len(reference) * 5)
            for key, main in reference.items():
                group = [r for r in table if (r["split"], r["family"]) == key]
                self.assertEqual(
                    [float(r["factor"]) for r in group], [0.8, 0.9, 1, 1.1, 1.2]
                )
                for field in ("c02", "c12", "c22"):
                    counts = [int(r[field]) for r in group]
                    self.assertEqual(counts, sorted(counts, reverse=True))
                for field in ("c00", "c10", "c20"):
                    self.assertEqual({r[field] for r in group}, {main[field]})
                for field in ("unknown_recall", "unknown_event_recall", "macro_f1"):
                    self.assertEqual(group[2][field], main[field])

    def test_counts(self):
        for folder in DIRS:
            events = rows(folder, "events")
            self.assertEqual(len(events), 1056)
            for r in rows(folder, "few") + rows(folder, "open"):
                n, tn, fp, fn, tp = [int(r[k]) for k in ("n", "tn", "fp", "fn", "tp")]
                self.assertEqual(n, tn + fp + fn + tp)
                self.assertEqual(
                    (n, tp + fn),
                    (140341, 5305) if r["split"] == "test" else (129401, 39004),
                )
                for col, val in dict(
                    accuracy=(tp + tn) / n,
                    precision=tp / max(tp + fp, 1),
                    recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn),
                    fpr=fp / (fp + tn),
                ).items():
                    self.assertAlmostEqual(float(r[col]), val)
                group = [
                    a
                    for a in events
                    if (r["key"], r["split"]) == (a["key"], a["split"])
                ]
                self.assertEqual(len(group), int(r["events"]))
                self.assertEqual(
                    sum(int(a["hits"]) > 0 for a in group), int(r["detected"])
                )
                if "mode" not in r:
                    continue
                rates = [
                    int(e["rejected"]) / int(e["points"])
                    for e in group
                    if e["actual"] == "2"
                ]
                if rates:
                    self.assertAlmostEqual(
                        float(r["unknown_event_recall"]), mean(rates)
                    )
                else:
                    self.assertEqual(r["unknown_event_recall"], "")
                c = [[int(r[f"c{i}{j}"]) for j in range(3)] for i in range(3)]
                self.assertEqual(n, sum(map(sum, c)) + int(r["untyped"]))
                self.assertEqual(c[0], [tn, fp - c[0][2], c[0][2]])
                if r["mode"].endswith("closed"):
                    self.assertEqual(sum(v[2] for v in c), 0)
                for i in (1, 2):
                    data = [a for a in group if int(a["actual"]) == i]
                    self.assertEqual(sum(c[i]), sum(int(a["points"]) for a in data))
                    self.assertEqual(c[i][2], sum(int(a["rejected"]) for a in data))
                if sum(c[2]):
                    self.assertAlmostEqual(
                        float(r["unknown_detection"]), 1 - c[2][0] / sum(c[2])
                    )
                    self.assertAlmostEqual(
                        float(r["unknown_recall"]), c[2][2] / sum(c[2])
                    )
                    self.assertAlmostEqual(
                        float(r["unknown_precision"]),
                        c[2][2] / max(1, sum(v[2] for v in c)),
                    )
                    self.assertAlmostEqual(
                        float(r["macro_f1"]),
                        mean(
                            2 * c[i][i] / (sum(c[i]) + sum(v[i] for v in c))
                            for i in range(3)
                        ),
                    )
