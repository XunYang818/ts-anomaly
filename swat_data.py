import os
from datetime import datetime, time
from hashlib import file_digest, sha256 as hash_bytes
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd


NORMAL_BOOK = "SWaT_Dataset_Normal_v1.xlsx"
ATTACK_BOOK = "SWaT_Dataset_Attack_v0.xlsx"
ATTACK_LOG = "List_of_attacks_Final.xlsx"
LABEL_COLUMN = "Normal/Attack"
TIMESTAMP_COLUMN = "Timestamp"
SIGNALS = (
    "FIT101",
    "LIT101",
    "MV101",
    "P101",
    "P102",
    "AIT201",
    "AIT202",
    "AIT203",
    "FIT201",
    "MV201",
    "P201",
    "P202",
    "P203",
    "P204",
    "P205",
    "P206",
    "DPIT301",
    "FIT301",
    "LIT301",
    "MV301",
    "MV302",
    "MV303",
    "MV304",
    "P301",
    "P302",
    "AIT401",
    "AIT402",
    "FIT401",
    "LIT401",
    "P401",
    "P402",
    "P403",
    "P404",
    "UV401",
    "AIT501",
    "AIT502",
    "AIT503",
    "AIT504",
    "FIT501",
    "FIT502",
    "FIT503",
    "FIT504",
    "P501",
    "P502",
    "PIT501",
    "PIT502",
    "PIT503",
    "FIT601",
    "P601",
    "P602",
    "P603",
)
SPLIT_STARTS = {
    "validation": pd.Timestamp("2015-12-30 12:00:00"),
    "test": pd.Timestamp("2016-01-01 00:00:00"),
}


class AttackInterval(NamedTuple):
    attack_id: int
    start: pd.Timestamp
    end: pd.Timestamp

    def sample_slice(self, timestamps: pd.DatetimeIndex) -> slice:
        return slice(
            timestamps.searchsorted(self.start),
            timestamps.searchsorted(self.end, side="right"),
        )


def raw_directory() -> Path:
    return Path(os.getenv("SWAT_RAW_DIR", "data/raw"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_workbook(path: Path, **options) -> tuple[pd.DataFrame, str]:
    # Parse and hash the same bytes even if another application updates the workbook.
    source = path.read_bytes()
    checksum = hash_bytes(source).hexdigest()
    with BytesIO(source) as stream:
        return pd.read_excel(stream, engine="calamine", **options), checksum


def parse_recording_timestamps(raw: pd.Series) -> pd.Series:
    # The workbooks use English AM/PM even on systems with another time locale.
    parts = (
        raw.astype("string")
        .str.strip()
        .str.extract(
            r"^(?P<date>\d{1,2}/\d{1,2}/\d{4})\s+(?P<hour>0?[1-9]|1[0-2]):"
            r"(?P<minute_second>[0-5]\d:[0-5]\d)\s+(?P<period>AM|PM)$"
        )
    )
    invalid = parts["date"].isna()
    if invalid.any():
        raise ValueError(
            f"Invalid or missing SWaT timestamps: {raw[invalid].head(3).tolist()}"
        )
    hours = parts["hour"].astype("int16") % 12
    hours += 12 * parts["period"].eq("PM")
    normalized = (
        parts["date"]
        + " "
        + hours.astype("string").str.zfill(2)
        + ":"
        + parts["minute_second"]
    )
    return pd.to_datetime(normalized, format="%d/%m/%Y %H:%M:%S", errors="raise")


def load_recording(path: Path, sheet: str) -> tuple[pd.DataFrame, dict]:
    frame, checksum = read_workbook(path, sheet_name=sheet, header=1)
    if frame.empty:
        raise ValueError(f"No data rows in {path.name} [{sheet}]")
    raw_columns = frame.columns
    frame.columns = raw_columns.astype("string").str.strip()
    signals = frame.columns[1:-1]
    if frame.columns[0] != TIMESTAMP_COLUMN or frame.columns[-1] != LABEL_COLUMN:
        raise ValueError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    absent = sorted(set(SIGNALS) - set(signals))
    extra = sorted(set(signals) - set(SIGNALS))
    duplicates = signals[signals.duplicated()].tolist()
    if absent or extra or duplicates:
        raise ValueError(
            f"Unexpected signals in {path.name}: missing={absent}, extra={extra}, duplicates={duplicates}"
        )

    missing = frame.isna().sum()
    raw_labels = frame[LABEL_COLUMN].astype("string")
    labels = raw_labels.str.replace(r"\s+", "", regex=True).map(
        {"Normal": 0, "Attack": 1}
    )
    if labels.isna().any():
        raise ValueError(
            f"Invalid labels in {path.name}: {raw_labels[labels.isna()].unique()}"
        )
    try:
        timestamp = parse_recording_timestamps(frame[TIMESTAMP_COLUMN])
    except ValueError as error:
        raise ValueError(f"{path.name} [{sheet}]: {error}") from error
    values = frame[signals].apply(pd.to_numeric, errors="raise").astype("float64")
    invalid = ~np.isfinite(values.to_numpy()).all(axis=0)
    if invalid.any():
        raise ValueError(
            f"Missing or non-finite signals in {path.name}: {list(signals[invalid])}"
        )

    values[LABEL_COLUMN] = labels.astype("uint8")
    values.index = pd.DatetimeIndex(timestamp, name=TIMESTAMP_COLUMN)
    repeated = values.index.duplicated(keep=False)
    repeated_rows = values.loc[repeated].reset_index()
    unique_repeats = repeated_rows.drop_duplicates()
    if unique_repeats[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError(
            f"Conflicting measurements at a repeated timestamp in {path.name}"
        )
    audit = {
        "file": path.name,
        "sha256": checksum,
        "sheet": sheet,
        "raw_rows": len(frame),
        "raw_label_counts": {
            str(name): int(count) for name, count in raw_labels.value_counts().items()
        },
        "trimmed_headers": {
            raw: clean for raw, clean in zip(raw_columns, frame.columns) if raw != clean
        },
        "missing_by_field": {name: int(count) for name, count in missing.items()},
        "raw_signal_dtypes": {
            name: str(dtype) for name, dtype in frame[signals].dtypes.items()
        },
        "backward_timestamp_steps": int((timestamp.diff() < pd.Timedelta(0)).sum()),
        "repeated_timestamp_rows": int(repeated.sum()),
        "dropped_exact_duplicates": len(repeated_rows) - len(unique_repeats),
    }
    values = values.loc[~values.index.duplicated()].sort_index()
    audit.update(recording_stats(values))
    return values, audit


def recording_stats(frame: pd.DataFrame) -> dict:
    labels = frame[LABEL_COLUMN].to_numpy()
    positives = labels == 1
    elapsed = np.diff(frame.index.to_numpy(dtype="datetime64[s]")).astype("int64")
    return {
        "start": frame.index[0].isoformat(),
        "end": frame.index[-1].isoformat(),
        "samples": len(frame),
        "normal": int((~positives).sum()),
        "anomalies": int(positives.sum()),
        "anomaly_fraction": float(positives.mean()),
        "positive_runs": int(
            (positives & ~np.r_[False, positives[:-1] & (elapsed == 1)]).sum()
        ),
        "timestamp_gaps": int((elapsed > 1).sum()),
        "seconds_missing_between_rows": int(np.maximum(elapsed - 1, 0).sum()),
    }


def load_attack_intervals(path: Path) -> tuple[list[AttackInterval], dict]:
    columns = ["Attack #", "Start Time", "End Time"]
    log, checksum = read_workbook(path, sheet_name="Sheet1", usecols=columns)
    entry_ids = pd.to_numeric(log["Attack #"], errors="coerce").dropna()
    if not entry_ids.is_unique or not ((entry_ids >= 1) & (entry_ids % 1 == 0)).all():
        raise ValueError(
            f"Expected unique positive integer attack numbers in {path.name}"
        )
    # Legend rows contain text in Start Time but never have an end time.
    unnumbered = log.loc[~log.index.isin(entry_ids.index)]
    dated = any(
        isinstance(value, datetime) for value in unnumbered["Start Time"].dropna()
    )
    if dated or unnumbered["End Time"].notna().any():
        raise ValueError(f"A dated row has no valid attack number in {path.name}")
    entries = log.loc[entry_ids.index, columns].copy()
    entries["Attack #"] = entry_ids.astype("int64")
    intervals = []
    year_corrections = 0
    missing_ends = 0
    for entry_id, raw_start, raw_end in entries.itertuples(index=False, name=None):
        if (
            pd.isna(raw_start)
            or not isinstance(raw_start, datetime)
            or raw_start.tzinfo is not None
        ):
            raise ValueError(
                f"Expected an Excel start date and time for attack {entry_id} in {path.name}"
            )
        if pd.isna(raw_end):
            missing_ends += 1
            continue
        start = pd.Timestamp(raw_start)
        if start.date().isoformat() == "2015-01-02":
            start = start.replace(year=2016)
            year_corrections += 1
        try:
            end_time = (
                raw_end
                if isinstance(raw_end, time)
                else time.fromisoformat(str(raw_end))
            )
        except ValueError as error:
            raise ValueError(
                f"Invalid end time for attack {entry_id} in {path.name}"
            ) from error
        if end_time.tzinfo is not None:
            raise ValueError(
                f"Unexpected end time zone for attack {entry_id} in {path.name}"
            )
        end = pd.Timestamp(datetime.combine(start.date(), end_time))
        if end < start:
            end += pd.Timedelta(days=1)
        intervals.append(AttackInterval(entry_id, start, end))
    if not intervals:
        raise ValueError(f"No complete attack intervals in {path.name}")
    return intervals, {
        "file": path.name,
        "sha256": checksum,
        "entries": len(entries),
        "without_end": missing_ends,
        "corrected_2015_jan_02_to_2016": year_corrections,
    }


def compare_labels_to_log(
    attack: pd.DataFrame, intervals: list[AttackInterval]
) -> dict:
    logged = np.zeros(len(attack), dtype=bool)
    timestamps = attack.index.as_unit("ns")
    for event in intervals:
        if event.start < timestamps[0] or event.end > timestamps[-1]:
            raise ValueError(
                f"Logged interval falls outside the attack recording: {event}"
            )
        logged[event.sample_slice(timestamps)] = True
    positive = attack[LABEL_COLUMN].to_numpy() == 1
    return {
        "intervals_with_end": len(intervals),
        "rows_in_logged_intervals": int(logged.sum()),
        "attack_rows_inside_logged_intervals": int((logged & positive).sum()),
        "normal_rows_inside_logged_intervals": int((logged & ~positive).sum()),
        "attack_rows_outside_logged_intervals": int((~logged & positive).sum()),
    }


def chronological_split(
    frame: pd.DataFrame, intervals: list[AttackInterval]
) -> dict[str, pd.DataFrame]:
    labels = frame[LABEL_COLUMN].to_numpy()
    cuts = [0]
    for boundary in SPLIT_STARTS.values():
        cut = frame.index.searchsorted(boundary)
        if not cuts[-1] < cut < len(frame):
            raise ValueError(f"Split has no samples at boundary {boundary}")
        if labels[cut - 1] == labels[cut] == 1:
            raise ValueError(f"Split boundary cuts a run of Attack labels: {boundary}")
        if any(event.start < boundary <= event.end for event in intervals):
            raise ValueError(f"Split boundary cuts a logged interval: {boundary}")
        cuts.append(cut)
    cuts.append(len(frame))
    names = ["train", *SPLIT_STARTS]
    return {
        name: frame.iloc[start:stop] for name, start, stop in zip(names, cuts, cuts[1:])
    }


def load_swat(
    raw_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict, list[AttackInterval]]:
    print(f"Reading {NORMAL_BOOK}", flush=True)
    normal, normal_audit = load_recording(raw_dir / NORMAL_BOOK, "Normal.csv")
    print(f"Reading {ATTACK_BOOK}", flush=True)
    attack, attack_audit = load_recording(raw_dir / ATTACK_BOOK, "Combined Data")
    if not normal.columns.equals(attack.columns):
        raise ValueError(
            "The two recordings have different signal columns or column order"
        )
    if normal.index[-1] >= attack.index[0] or normal[LABEL_COLUMN].any():
        raise ValueError(
            "Unexpected SWaT recording order or labels in the normal recording"
        )

    intervals, log_audit = load_attack_intervals(raw_dir / ATTACK_LOG)
    log_audit.update(compare_labels_to_log(attack, intervals))
    recording = pd.concat([normal, attack])
    splits = chronological_split(recording, intervals)
    tags = recording.columns.drop(LABEL_COLUMN)
    signal_info = {
        tag: "actuator_state"
        if tag.startswith(("MV", "UV")) or tag[1:].isdigit()
        else "sensor_reading"
        for tag in tags
    }
    audit = {
        "recordings": {
            "normal_recording": normal_audit,
            "attack_recording": attack_audit,
        },
        "signal_types": signal_info,
        "recording_transition_seconds": int(
            (attack.index[0] - normal.index[-1]).total_seconds()
        ),
        "attack_log_comparison": log_audit,
    }
    return splits, audit, intervals
