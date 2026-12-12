from contextlib import redirect_stderr
from datetime import datetime, time
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import evaluation
import prepare_data
import swat_data
from swat_data import AttackInterval


def sample_recording() -> pd.DataFrame:
    columns = [" Timestamp", *swat_data.SIGNALS, swat_data.LABEL_COLUMN]
    return pd.DataFrame(
        [
            ["30/12/2015 12:00:01 PM", *range(51), "A ttack"],
            ["30/12/2015 12:00:00 PM", *range(51), "Normal"],
        ],
        columns=columns,
    ).rename(columns={"MV101": " MV101"})


def load_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    with patch.object(swat_data, "read_workbook", return_value=(frame, "checksum")):
        return swat_data.load_recording(Path("sample.xlsx"), "sample")


def load_log_rows(columns: dict) -> tuple[list, dict]:
    with (
        patch.object(swat_data.pd, "read_excel", return_value=pd.DataFrame(columns)),
        patch.object(Path, "read_bytes", return_value=b"test-log"),
    ):
        return swat_data.load_attack_intervals(Path("log.xlsx"))


class DataTests(TestCase):
    def test_clean_headers_labels_sort_and_remove_exact_duplicates(self):
        frame = sample_recording()
        values, audit = load_rows(pd.concat([frame, frame.iloc[:1]], ignore_index=True))
        self.assertEqual(
            values.columns.tolist(), [*swat_data.SIGNALS, swat_data.LABEL_COLUMN]
        )
        self.assertEqual(values[swat_data.LABEL_COLUMN].tolist(), [0, 1])
        self.assertEqual(
            audit["trimmed_headers"], {" Timestamp": "Timestamp", " MV101": "MV101"}
        )
        self.assertEqual(audit["dropped_exact_duplicates"], 1)
        self.assertEqual(audit["backward_timestamp_steps"], 1)

    def test_wrong_signal_names_and_duplicates_are_rejected(self):
        for replacement, message in [
            ("FIT999", "FIT101.*extra=.*FIT999"),
            ("LIT101", "duplicates=.*LIT101"),
        ]:
            with (
                self.subTest(replacement=replacement),
                self.assertRaisesRegex(ValueError, message),
            ):
                load_rows(sample_recording().rename(columns={"FIT101": replacement}))

    def test_conflicting_duplicates_are_rejected(self):
        for column, value in [("FIT101", 100), (swat_data.LABEL_COLUMN, "Normal")]:
            frame = sample_recording()
            frame.loc[2] = frame.loc[0]
            frame.loc[2, column] = value
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, "Conflicting measurements"),
            ):
                load_rows(frame)

    def test_bad_labels_and_non_finite_signals_are_rejected(self):
        for value in [np.nan, np.inf, -np.inf]:
            frame = sample_recording().astype({"FIT101": float})
            frame.loc[0, "FIT101"] = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "non-finite.*FIT101"),
            ):
                load_rows(frame)
        frame = sample_recording()
        frame.loc[0, swat_data.LABEL_COLUMN] = "unknown"
        with self.assertRaisesRegex(ValueError, "Invalid labels"):
            load_rows(frame)

    def test_workbook_checksum_matches_the_bytes_used_by_the_parser(self):
        workbook = b"original workbook bytes"
        frame = pd.DataFrame({"value": [1]})

        def parse(stream, *, engine, sheet_name):
            self.assertEqual(stream.read(), workbook)
            self.assertEqual(engine, "calamine")
            self.assertEqual(sheet_name, "sample")
            return frame

        with (
            patch.object(
                Path, "read_bytes", side_effect=[workbook, b"modified workbook bytes"]
            ) as read,
            patch.object(swat_data.pd, "read_excel", side_effect=parse),
        ):
            parsed, checksum = swat_data.read_workbook(
                Path("sample.xlsx"), sheet_name="sample"
            )
        read.assert_called_once()
        self.assertIs(parsed, frame)
        self.assertEqual(checksum, sha256(workbook).hexdigest())

    def test_midnight_and_noon(self):
        timestamps = pd.Series(["22/12/2015 12:00:00 AM", "22/12/2015 12:00:00 PM"])
        parsed = swat_data.parse_recording_timestamps(timestamps)
        self.assertEqual(parsed.dt.hour.tolist(), [0, 12])

    def test_invalid_second_does_not_roll_over(self):
        with self.assertRaisesRegex(ValueError, "Invalid or missing"):
            swat_data.parse_recording_timestamps(pd.Series(["22/12/2015 11:59:60 AM"]))

    def test_log_columns_can_be_reordered(self):
        intervals, audit = load_log_rows(
            {
                "End Time": [time(11, 10), None, None],
                "Attack #": [1, 2, None],
                "Start Time": [
                    datetime(2015, 1, 2, 11),
                    datetime(2016, 1, 2, 12),
                    "Notes",
                ],
            }
        )
        self.assertEqual(
            intervals,
            [
                AttackInterval(
                    1,
                    pd.Timestamp("2016-01-02 11:00"),
                    pd.Timestamp("2016-01-02 11:10"),
                )
            ],
        )
        self.assertEqual(audit["without_end"], 1)
        self.assertEqual(audit["corrected_2015_jan_02_to_2016"], 1)

    def test_missing_intervals_and_bad_log_entries_are_rejected(self):
        valid_start = datetime(2015, 12, 28, 10)
        cases = [
            ([1], [valid_start], [None], "No complete attack intervals"),
            ([1], [42366.42], [time(10, 1)], "Expected an Excel start date"),
            ([1], [pd.NaT], [time(10, 1)], "Expected an Excel start date"),
            (["1a"], [valid_start], [time(10, 1)], "no valid attack number"),
            (
                [1, "bad"],
                [valid_start, "2015-12-28 11:00"],
                [time(10, 1), time(11, 1)],
                "no valid attack number",
            ),
            (
                [1, 1],
                [valid_start, valid_start],
                [time(10, 1)] * 2,
                "unique positive integer",
            ),
        ]
        for ids, starts, ends, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                load_log_rows({"Attack #": ids, "Start Time": starts, "End Time": ends})

    def test_log_interval_uses_inclusive_bounds_at_sample_times(self):
        start = pd.Timestamp("2015-12-28 10:00:00")
        attack = pd.DataFrame(
            {swat_data.LABEL_COLUMN: [1, 1, 1]},
            index=pd.date_range(start, periods=3, freq="s"),
        )
        end = start + pd.Timedelta(seconds=1)
        stats = swat_data.compare_labels_to_log(
            attack, [AttackInterval(1, start + pd.Timedelta(milliseconds=500), end)]
        )
        self.assertEqual(stats["attack_rows_inside_logged_intervals"], 1)
        self.assertEqual(stats["attack_rows_outside_logged_intervals"], 2)
        with self.assertRaisesRegex(ValueError, "falls outside"):
            swat_data.compare_labels_to_log(
                attack, [AttackInterval(1, start - pd.Timedelta(seconds=1), end)]
            )

    def test_missing_samples_are_reported_as_a_gap(self):
        index = pd.Timestamp("2015-12-31 21:00:35") + pd.to_timedelta(
            [0, 1, 83], unit="s"
        )
        frame = pd.DataFrame({swat_data.LABEL_COLUMN: [0, 0, 0]}, index=index)
        stats = swat_data.recording_stats(frame)
        self.assertEqual(stats["samples"], 3)
        self.assertEqual(stats["timestamp_gaps"], 1)
        self.assertEqual(stats["seconds_missing_between_rows"], 81)

    def test_boundary_cannot_cut_point_labels_or_logged_interval(self):
        start = pd.Timestamp("2015-12-28 10:00:00")
        index = pd.date_range(start, periods=6, freq="s")
        with patch.object(
            swat_data, "SPLIT_STARTS", {"validation": index[2], "test": index[4]}
        ):
            frame = pd.DataFrame(
                {swat_data.LABEL_COLUMN: [0, 1, 1, 0, 0, 0]}, index=index
            )
            with self.assertRaisesRegex(ValueError, "cuts a run"):
                swat_data.chronological_split(frame, [])
            frame[swat_data.LABEL_COLUMN] = 0
            with self.assertRaisesRegex(ValueError, "cuts a logged interval"):
                swat_data.chronological_split(
                    frame, [AttackInterval(1, index[1], index[2])]
                )

    def test_split_assigns_each_sample_once_in_time_order(self):
        val, test = swat_data.SPLIT_STARTS.values()
        second = pd.Timedelta(seconds=1)
        index = pd.DatetimeIndex(
            [val - second, val, val + second, test - second, test, test + second]
        )
        frame = pd.DataFrame({swat_data.LABEL_COLUMN: [0, 1, 1, 0, 1, 0]}, index=index)
        parts = swat_data.chronological_split(
            frame, [AttackInterval(7, val, val + second)]
        )
        self.assertEqual(list(parts), ["train", "validation", "test"])
        self.assertEqual([len(part) for part in parts.values()], [1, 3, 2])
        pd.testing.assert_frame_equal(pd.concat(parts.values()), frame)


class BaselineTests(TestCase):
    def test_point_metrics_use_attack_as_positive_class(self):
        result = evaluation.point_metrics(
            np.array([0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 1, 1, 0, 0, 0])
        )
        self.assertEqual(result["confusion_matrix"], [[2, 1], [3, 1]])
        self.assertAlmostEqual(result["accuracy"], 3 / 7)
        self.assertAlmostEqual(result["precision"], 1 / 2)
        self.assertAlmostEqual(result["recall"], 1 / 4)
        self.assertAlmostEqual(result["false_positive_rate"], 1 / 3)

    def test_adjacent_attacks_are_independent_and_longest_run_can_be_excluded(self):
        times = pd.date_range("2015-12-31", periods=7, freq="s")
        predictions = pd.DataFrame(
            {
                "timestamp": times,
                "actual": [1, 1, 1, 1, 0, 0, 1],
                "predicted": [0, 0, 0, 1, 1, 0, 1],
            }
        )
        intervals = [
            AttackInterval(27, times[0], times[1]),
            AttackInterval(28, times[2], times[3]),
            AttackInterval(29, times[4], times[6]),
            AttackInterval(
                30, times[6] + pd.Timedelta(days=1), times[6] + pd.Timedelta(days=2)
            ),
        ]
        result = evaluation.event_metrics(predictions, intervals)
        runs = result["label_runs"]
        self.assertEqual(runs["count"], 2)
        self.assertAlmostEqual(runs["longest_run_anomaly_fraction"], 4 / 5)
        self.assertAlmostEqual(runs["macro_recall"], (1 / 4 + 1) / 2)
        self.assertEqual(runs["events"][0]["first_detection_seconds"], 3)
        logged = result["logged_attacks"]
        self.assertEqual([item["attack_id"] for item in logged["events"]], [27, 28, 29])
        self.assertEqual(logged["excluded"], [])
        self.assertEqual(
            [item["first_detection_seconds"] for item in logged["events"]], [None, 1, 2]
        )
        self.assertAlmostEqual(logged["detection_rate"], 2 / 3)
        self.assertAlmostEqual(logged["macro_recall"], 0.5)
        self.assertEqual(
            result["without_longest_label_run"]["confusion_matrix"], [[1, 1], [0, 1]]
        )

    def test_existing_alarm_and_new_trigger_have_separate_delays(self):
        times = pd.date_range("2015-12-31", periods=7, freq="s")
        predictions = pd.DataFrame(
            {
                "timestamp": times,
                "actual": [0, 1, 1, 1, 1, 0, 1],
                "predicted": [1, 1, 1, 0, 1, 0, 1],
            }
        )
        intervals = [
            AttackInterval(1, times[1], times[2]),
            AttackInterval(2, times[3], times[4]),
            AttackInterval(3, times[6], times[6]),
        ]
        result = evaluation.event_metrics(predictions, intervals)
        events = result["logged_attacks"]["events"]
        self.assertEqual(
            [e["alarm_active_before_start"] for e in events], [True, True, False]
        )
        self.assertEqual([e["first_detection_seconds"] for e in events], [0, 1, 0])
        self.assertEqual([e["first_new_alarm_seconds"] for e in events], [None, 1, 0])
        self.assertEqual(
            result["label_runs"]["events"][0]["first_new_alarm_seconds"], 3
        )

    def test_gap_is_not_a_trigger_and_unscored_intervals_are_reported(self):
        times = pd.Timestamp("2015-12-31") + pd.to_timedelta([0, 1, 5, 6], unit="s")
        predictions = pd.DataFrame(
            {"timestamp": times, "actual": [1, 0, 1, 0], "predicted": [1, 0, 1, 0]}
        )
        intervals = [
            AttackInterval(1, times[0], times[0]),
            AttackInterval(2, times[1], times[1]),
            AttackInterval(
                3,
                times[1] + pd.Timedelta(seconds=1),
                times[2] - pd.Timedelta(seconds=1),
            ),
            AttackInterval(4, times[2], times[3]),
        ]
        logged = evaluation.event_metrics(predictions, intervals)["logged_attacks"]
        self.assertEqual(
            logged["excluded"],
            [
                {"attack_id": 2, "reason": "no_attack_labels"},
                {"attack_id": 3, "reason": "no_samples"},
            ],
        )
        self.assertEqual(logged["count"], 2)
        self.assertEqual(logged["detection_rate"], 1)
        for event in logged["events"]:
            self.assertIsNone(event["alarm_active_before_start"])
            self.assertIsNone(event["first_new_alarm_seconds"])

    def test_single_class_period_has_no_longest_run_comparison(self):
        times = pd.date_range("2015-12-31", periods=3, freq="s")
        for label in (0, 1):
            with self.subTest(label=label):
                predictions = pd.DataFrame(
                    {"timestamp": times, "actual": label, "predicted": 1}
                )
                result = evaluation.event_metrics(
                    predictions, [AttackInterval(1, times[0], times[-1])]
                )
                self.assertEqual(result["label_runs"]["count"], label)
                self.assertIsNone(result["without_longest_label_run"])
                self.assertEqual(len(result["logged_attacks"]["excluded"]), 1 - label)

    def test_sampling_gaps_break_false_alarms_and_missing_events_have_no_rate(self):
        times = pd.Timestamp("2015-12-31") + pd.to_timedelta([0, 1, 5, 6, 7], unit="s")
        predictions = pd.DataFrame(
            {
                "timestamp": times,
                "actual": [0, 0, 0, 1, 1],
                "predicted": [1, 1, 1, 0, 0],
            }
        )
        result = evaluation.event_metrics(predictions, [])
        self.assertEqual(result["longest_false_alarm_seconds"], 2)
        self.assertEqual(result["label_runs"]["detected"], 0)
        self.assertIsNone(result["logged_attacks"]["detection_rate"])
        self.assertIsNone(result["without_longest_label_run"]["recall"])

    def test_new_validation_points_do_not_change_existing_scores(self):
        train = pd.DataFrame(
            {"FIT101": [0.0, 1.0, 2.0, 3.0], swat_data.LABEL_COLUMN: [0, 0, 1, 1]}
        )
        validation = pd.DataFrame(
            {"FIT101": [1.25, 1.75], swat_data.LABEL_COLUMN: [0, 1]}
        )
        outlier = pd.DataFrame({"FIT101": [1000.0], swat_data.LABEL_COLUMN: [0]})
        augmented = pd.concat([validation, outlier], ignore_index=True)

        _, original = prepare_data.fit_baseline(train, validation)
        _, expanded = prepare_data.fit_baseline(train, augmented)
        np.testing.assert_allclose(
            original["attack_score"], expanded["attack_score"].iloc[: len(validation)]
        )


class PlotTests(TestCase):
    def test_clock_and_missing_samples(self):
        start = pd.Timestamp("2015-12-30 16:40:00")
        index = start + pd.to_timedelta([0, 1, 4, 5], unit="s")
        frame = pd.DataFrame(
            {tag: [0, 1, 1, 0] for tag in ("FIT101", "LIT301", "AIT402", "MV201")},
            index=index,
        )
        frame[swat_data.LABEL_COLUMN] = [0, 1, 1, 0]

        def check_figure(figure, *args, **kwargs):
            formatter = figure.axes[-1].xaxis.get_major_formatter()
            self.assertEqual(formatter(mdates.date2num(start)), "16:40")
            for axis in figure.axes:
                np.testing.assert_array_equal(
                    np.isnan(axis.lines[0].get_ydata()),
                    [False, False, True, True, False, False],
                )
                self.assertEqual(len(axis.patches), 2)

        with (
            matplotlib.rc_context({"timezone": "Asia/Shanghai"}),
            patch.object(
                Figure, "savefig", autospec=True, side_effect=check_figure
            ) as save,
        ):
            prepare_data.plot_signal_examples(Path("unused"), frame)
            save.assert_called_once()
            self.assertEqual(matplotlib.rcParams["timezone"], "Asia/Shanghai")


class OutputTests(TestCase):
    def test_split_archive_round_trip(self):
        frame, _ = load_rows(sample_recording())
        archive = BytesIO()
        save = np.savez_compressed

        def write_archive(path, **arrays):
            self.assertEqual(path, Path("unused/train.npz"))
            save(archive, **arrays)

        with (
            patch.object(np, "savez_compressed", side_effect=write_archive),
            patch.object(
                Path, "open", side_effect=lambda mode: BytesIO(archive.getvalue())
            ),
        ):
            summary = prepare_data.save_splits(Path("unused"), {"train": frame})
        self.assertEqual(
            summary["splits"]["train"]["sha256"], sha256(archive.getvalue()).hexdigest()
        )
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as data:
            self.assertEqual(data["timestamps"].dtype, np.dtype("datetime64[s]"))
            np.testing.assert_array_equal(data["timestamps"], frame.index.to_numpy())
            np.testing.assert_array_equal(data["feature_names"], swat_data.SIGNALS)
            np.testing.assert_array_equal(
                data["signals"], frame.drop(columns=swat_data.LABEL_COLUMN).to_numpy()
            )
            np.testing.assert_array_equal(data["labels"], [0, 1])

    def test_raw_directory_from_environment_and_cli(self):
        from detection.data import attack_log_path

        with patch.dict("os.environ", SWAT_RAW_DIR="custom"):
            self.assertEqual(attack_log_path(), Path("custom") / swat_data.ATTACK_LOG)
            for extra, expected in [([], "custom"), (["--raw-dir", "other"], "other")]:
                argv = ["prepare_data.py", "--output-dir", "unused", *extra]
                with (
                    patch("sys.argv", argv),
                    patch.object(Path, "exists", return_value=False),
                    patch.object(Path, "is_symlink", return_value=False),
                    patch.object(
                        prepare_data, "load_swat", side_effect=RuntimeError
                    ) as load,
                    self.assertRaises(RuntimeError),
                ):
                    prepare_data.main()
                load.assert_called_once_with(Path(expected))

    def test_existing_output_is_rejected_before_reading_workbooks(self):
        with (
            patch("sys.argv", ["prepare_data.py", "--output-dir", "existing"]),
            patch.object(Path, "exists", return_value=True),
            patch.object(prepare_data, "load_swat") as load,
            redirect_stderr(StringIO()),
        ):
            with self.assertRaises(SystemExit) as caught:
                prepare_data.main()
            self.assertEqual(caught.exception.code, 2)
            load.assert_not_called()

    def test_fit_failure_leaves_output_path_available(self):
        with (
            patch("sys.argv", ["prepare_data.py", "--output-dir", "unused"]),
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "is_symlink", return_value=False),
            patch.object(Path, "mkdir") as mkdir,
            patch.object(
                prepare_data,
                "load_swat",
                return_value=({"train": None, "validation": None}, {}, []),
            ),
            patch.object(
                prepare_data,
                "fit_baseline",
                side_effect=RuntimeError("test fit failure"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "test fit failure"):
                prepare_data.main()
            mkdir.assert_not_called()
