from unittest import TestCase

import numpy as np
import pandas as pd

from detection.data import ends, features, SIGNALS
from detection.metrics import budget_threshold, evaluate, policies
from detection.neural import detrend, windows, scores as ae_scores
from swat_data import AttackInterval


class DetectionTests(TestCase):
    def setUp(self):
        self.x = np.random.default_rng(12).normal(size=(12, len(SIGNALS)))
        self.t = np.arange(12).astype("datetime64[s]")
        self.t[6:] += np.timedelta64(81, "s")

    def test_window_alignment_and_gap(self):
        view, idx = windows(self.x, self.t, 4)
        np.testing.assert_array_equal(idx, [3, 4, 5, 9, 10, 11])
        np.testing.assert_allclose(view[idx - 3, -1].cpu(), self.x[idx], atol=1e-6)
        self.assertEqual(len(ends(self.t, 7)), 0)

    def test_no_lookahead_or_gap_bridge(self):
        for transform in [detrend, lambda x, t: features(x, t, 2)[0]]:
            before = transform(self.x, self.t)
            other = self.x.copy()
            other[4:] += 100
            np.testing.assert_allclose(transform(other, self.t)[:4], before[:4])
            np.testing.assert_allclose(transform(self.x[6:], self.t[6:]), before[6:])

    def test_cutoff_ties_and_labels(self):
        a = np.array([1, 2, 2, 2, 3], dtype="f")
        self.assertEqual((a.astype(float) >= budget_threshold(a, 0.4)).sum(), 1)
        self.assertGreater(budget_threshold(a, 0.01), 3)
        thresholds = policies(
            np.array([0, 0, 1, 1]), np.array([0.0, 0.1, 0.8, 0.9]), []
        )
        self.assertEqual(thresholds["val_f1"], 0.8)
        self.assertEqual(thresholds["default"], 0.5)

    def test_alarm_episodes_and_existing_alarm(self):
        y = np.zeros(12, dtype="uint8")
        y[7:10] = 1
        log = [AttackInterval(1, pd.Timestamp(self.t[7]), pd.Timestamp(self.t[9]))]
        row, _ = evaluate(y, self.t, np.ones(12), 0.5, log)
        self.assertEqual((row["false_runs"], row["longest_fp"]), (3, 6))
        self.assertEqual((row["detected"], row["new"], row["delay"]), (1, 0, 0))
        row, _ = evaluate(y, self.t, np.zeros(12), 0.5, log)
        self.assertIsNone(row["delay"])
        self.assertEqual(row["f1"], 0)

    def test_top_five_and_normalization(self):
        result = ae_scores(np.arange(7)[None, :], np.ones(7) * 2)
        self.assertEqual(result["top5"][0], 4)
        self.assertEqual(result["norm"][0], 2)

    def test_invalid_calibration_is_rejected(self):
        for ref in [[], [float("nan")], [float("inf")], [[1, 2]]]:
            with self.assertRaises(ValueError):
                budget_threshold(ref)
        for rate in [-0.01, 1]:
            with self.assertRaises(ValueError):
                budget_threshold([1, 2], rate)
        with self.assertRaises(ValueError):
            policies(np.array([0, 0]), np.array([0.1, 0.2]), [])

    def test_finite_sample_false_alarm_budget(self):
        rng = np.random.default_rng(7)
        for n in [1, 99, 100, 101, 2000]:
            for scores in (rng.normal(size=n), rng.integers(0, 10, n)):
                th = budget_threshold(scores)
                self.assertLessEqual(np.count_nonzero(scores >= th), n // 100)

    def test_manifest_hash_preserves_published_digest_across_line_endings(self):
        from hashlib import sha256
        from unittest.mock import Mock
        from detection.data import manifest_sha256

        path = Mock()
        original = b'{\r\n  "samples": 42\r\n}\r\n'
        expected = sha256(original).hexdigest()
        for content in (original, original.replace(b"\r\n", b"\n")):
            path.read_bytes.return_value = content
            self.assertEqual(manifest_sha256(path), expected)
        path.read_bytes.return_value = original.replace(b"42", b"43")
        self.assertNotEqual(manifest_sha256(path), expected)

    def test_metadata_change_before_freeze(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from detection.data import training_source, verify_source

        with (
            TemporaryDirectory() as folder,
            patch("detection.data.SOURCE", Path(folder)),
        ):
            root = Path(folder)
            for name in ("data_audit.json", "splits.json"):
                (root / name).write_text("{}")
            training_source(root)
            verify_source(root)
            (root / "splits.json").write_text("changed")
            with self.assertRaises(ValueError):
                verify_source(root)

    def test_event_coverage_boundaries(self):
        from detection.audit import coverage

        d = pd.DataFrame(
            dict(
                first_new_alarm_seconds=[59, 60, np.nan, np.nan],
                recall=[0.5, 0.99, 1.0, 0.0],
                hits=[1, 99, 100, 0],
            )
        )
        self.assertEqual(
            coverage(d),
            dict(
                events=4,
                any_hit=3,
                new_alarm=2,
                early=1,
                half_covered=3,
                early_and_half=1,
            ),
        )

    def test_metrics_against_sklearn(self):
        from types import SimpleNamespace
        from detection.audit import check_points

        y = (np.arange(12) % 3 == 0).astype("uint8")
        for scores in [np.zeros(12), np.ones(12), np.linspace(0, 1, 12)]:
            row, _ = evaluate(y, self.t, scores, 0.5, [])
            from detection.metrics import rank_metrics

            check_points(
                y, scores, 0.5, SimpleNamespace(**row, **rank_metrics(y, scores))
            )

    def test_gap_does_not_create_new_alarm(self):
        y = np.zeros(12, dtype="uint8")
        y[6:9] = 1
        log = [AttackInterval(1, pd.Timestamp(self.t[6]), pd.Timestamp(self.t[8]))]
        row, _ = evaluate(y, self.t, y, 0.5, log)
        self.assertEqual((row["detected"], row["new"]), (1, 0))

    def test_single_signal_difference_and_switch(self):
        x = np.zeros_like(self.x)
        x[2:, SIGNALS.index("P101")] = 2
        table, names = features(x, self.t, 2)
        np.testing.assert_array_equal(
            table[:, names.index("switch_P101")], [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        )
        self.assertEqual(table[2, names.index("d1_P101")], 2)
        self.assertEqual(table[6, names.index("d10_P101")], 0)

    def test_anomaly_runs_stop_at_sampling_gaps(self):
        from swat_data import LABEL_COLUMN, recording_stats

        y = np.zeros(12, dtype="uint8")
        y[4:9] = 1
        log = [AttackInterval(1, pd.Timestamp(self.t[4]), pd.Timestamp(self.t[8]))]
        _, detail = evaluate(y, self.t, y, 0.5, log)
        self.assertEqual(detail["logged_attacks"]["count"], 1)
        self.assertEqual(
            [e["anomalies"] for e in detail["label_runs"]["events"]], [2, 3]
        )
        self.assertEqual(detail["label_runs"]["longest_run_anomaly_fraction"], 0.6)
        frame = pd.DataFrame({LABEL_COLUMN: y}, index=pd.DatetimeIndex(self.t))
        self.assertEqual(recording_stats(frame)["positive_runs"], 2)

    def test_independent_calibration_with_ties(self):
        from detection.audit import independent_limits

        y = np.tile([0, 0, 0, 1], 100)
        values = np.arange(len(y)) % 11
        ref = np.repeat(np.arange(30), 10)
        self.assertEqual(policies(y, values, ref), independent_limits(y, values, ref))

    def test_confirmation_is_causal_and_resets_at_gap(self):
        from detection.study import confirm

        raw = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
        np.testing.assert_array_equal(
            confirm(raw, self.t), [0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0]
        )
        np.testing.assert_array_equal(confirm(raw[:2], self.t[:2]), [0, 0])
