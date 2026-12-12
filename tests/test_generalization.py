from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from generalization.models import decide, episode, nearest
from generalization.protocol import anchors, families, group_events, labels, transform
from generalization.report import event_rows, metrics, three_way
from swat_data import SIGNALS


class ProtocolTests(TestCase):
    def test_conflicting_variant_rejected_before_accessing_data(self):
        import run_generalization as run

        for step in ("predict", "report", "audit"):
            with (
                self.subTest(step=step),
                patch.object(run, "read", return_value={"variant": "base"}),
                patch.object(run.p, "check_source") as source,
                self.assertRaisesRegex(ValueError, "delta.*base"),
            ):
                run.verify(Path("existing"), step, "delta")
            source.assert_not_called()

    def test_report_uses_saved_variant_if_unspecified(self):
        import run_generalization as run

        lock = {"variant": "delta", "records": []}
        with (
            patch.object(run, "read", return_value=lock),
            patch.object(run.p, "check_source", return_value={}),
            patch.object(run.p, "catalog", return_value=[]),
        ):
            for variant in (None, "delta"):
                self.assertEqual(run.verify(Path("existing"), "report", variant), lock)

    def test_multitarget(self):
        self.assertEqual(families("P-501, FIT-502; P-502"), ["FIT", "P"])
        self.assertEqual(families("Mv-303"), ["MV"])
        with self.assertRaises(ValueError):
            families("Unknown")

    def test_shared_second(self):
        records = [
            dict(id=i, start=a, end=b, families=[f])
            for i, a, b, f in [
                (10, "10", "15", "P"),
                (11, "15", "20", "FIT"),
                (12, "21", "22", "P"),
            ]
        ]
        groups = group_events(records)
        self.assertEqual([g["ids"] for g in groups], [[10, 11], [12]])
        self.assertEqual(groups[0]["families"], ["FIT", "P"])

    def test_windows(self):
        t = np.datetime64("2016-01-01T00:00:00") + np.arange(200)
        g = dict(start=str(t[0]), end=str(t[-1]))
        np.testing.assert_equal(anchors(t, np.ones(len(t)), g, 3), [59, 129, 199])
        with self.assertRaises(ValueError):
            anchors(np.delete(t, 63), np.ones(199), g, 3)

    def test_untyped(self):
        result = labels(
            np.array([0, 1, 1, 1]),
            np.array([0, 0, 1, 2]),
            [dict(id=1, families=["P"]), dict(id=2, families=["P", "FIT"])],
            "FIT",
        )
        np.testing.assert_equal(result, [0, -1, 1, 2])
        m = three_way(result, np.array([0, 2, 1, 2]))
        self.assertEqual(m["untyped"], 1)
        self.assertEqual(m["macro_f1"], 1)

    def test_episodes(self):
        for k in (1, 3, 5, 10, 19):
            s, q = episode(k, np.random.default_rng(1))
            self.assertFalse(set(s) & set(q))
            self.assertEqual(len(s) + len(q), k * 3)
            if k > 1:
                self.assertFalse(set(s // 3) & set(q // 3))

    def test_reject_boundary(self):
        n = np.array([0.1, 0.8, 1, 1.1, 1.2])
        k = np.array([0.5, 0.2, 1, 0.9, 1.5])
        np.testing.assert_equal(decide(n, k, 1, 1, True), [0, 1, 2, 1, 2])
        np.testing.assert_equal(decide(n, k, 1, 1, True, True), [0, 0, 2, 1, 2])
        np.testing.assert_equal(decide(n, k, 1, 1, False, True), [0, 0, 1, 1, 1])

    def test_nearest_across_batches(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(4101, 5))
        ref = rng.normal(size=(8, 5))
        expected = np.linalg.norm(x[:, None] - ref, axis=2).min(axis=1)
        np.testing.assert_allclose(nearest(x, ref), expected)

    def test_event_coverage_and_untyped_point(self):
        y = np.array([0, 1, 1, 0, 1, 1])
        pred = np.array([0, 1, 2, 2, 0, 1])
        indices = {32: np.array([1, 2]), 34: np.array([4])}
        events = event_rows("test", "FIT_gate_open", indices, pred, y)
        self.assertEqual(events[0]["rejected"], 1)
        result = metrics(y, pred, events)
        self.assertEqual(result["detected"], 1)
        self.assertEqual(result["macro"], 0.5)
        self.assertEqual(result["recall"], 0.75)
        self.assertEqual(result["fp"], 1)

    def test_no_future_or_ait_level(self):
        x = np.zeros((90, len(SIGNALS)))
        i = SIGNALS.index("AIT201")
        x[59, i] = 4
        prep = dict(center=0, scale=1, variant="delta")
        z = transform(x, np.array([59]), prep)
        self.assertEqual(z[0, i], 0)
        self.assertEqual(z[0, i + len(SIGNALS)], 4)
        x[60:] = 100
        np.testing.assert_equal(z, transform(x, np.array([59]), prep))
