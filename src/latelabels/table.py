"""Input: one row per scored event, checked once so the rest of the code can trust it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NO_LABEL = np.iinfo(np.int64).max
_UNITS = {"min": 60, "h": 3600, "d": 86400, "w": 604800}


class InputError(ValueError):
    """The data or the settings cannot give a meaningful answer."""


def parse_duration(text: str | int) -> int:
    """'90d', '6h', '2w', '30min' -> seconds."""
    if isinstance(text, int):
        seconds = text
    else:
        match = re.fullmatch(r"\s*(\d+)\s*(min|h|d|w)\s*", text)
        if not match:
            raise InputError(f"cannot read duration {text!r}; write it like 90d, 6h, 2w or 30min")
        seconds = int(match[1]) * _UNITS[match[2]]
    if seconds <= 0:
        raise InputError("durations must be longer than zero")
    return seconds


def format_duration(seconds: int) -> str:
    for name in ("d", "h", "min"):
        if seconds % _UNITS[name] == 0:
            return f"{seconds // _UNITS[name]}{name}"
    return f"{seconds}s"


def to_epoch(values: pd.Series, name: str, *, allow_missing: bool) -> np.ndarray:
    """Seconds since 1970 (UTC). Missing values become NO_LABEL."""
    blank = values.isna()
    if pd.api.types.is_numeric_dtype(values) and not blank.all():
        raise InputError(
            f"column {name!r} holds plain numbers; convert it to dates first "
            "(for epoch seconds: pd.to_datetime(col, unit='s'))"
        )
    if values.dtype == object or pd.api.types.is_string_dtype(values):
        blank = blank | (values.astype("string").str.strip() == "").fillna(True)
    if blank.all():
        if not allow_missing:
            raise InputError(f"column {name!r} is empty")
        return np.full(len(values), NO_LABEL, dtype=np.int64)
    parsed = (
        pd.to_datetime(values.where(~blank), utc=True, errors="coerce", format="ISO8601")
        if not pd.api.types.is_datetime64_any_dtype(values)
        else pd.to_datetime(values, utc=True)
    )
    bad = parsed.isna() & ~blank
    if bad.any():
        example = values[bad].iloc[0]
        raise InputError(f"{int(bad.sum())} values in {name!r} are not ISO dates, e.g. {example!r}")
    if blank.any() and not allow_missing:
        raise InputError(f"{int(blank.sum())} rows have no {name!r}")
    out = np.full(len(values), NO_LABEL, dtype=np.int64)
    good = ~blank.to_numpy(dtype=bool)
    out[good] = (
        parsed[good].dt.tz_localize(None).to_numpy().astype("datetime64[s]").astype(np.int64)
    )
    return out


@dataclass(frozen=True)
class Events:
    """Scored events. `label` is when a positive label ARRIVED, or NO_LABEL."""

    event: np.ndarray
    label: np.ndarray
    score: np.ndarray | None = None
    segment: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.event) == 0:
            raise InputError("there are no events")
        early = (self.label != NO_LABEL) & (self.label < self.event)
        if early.any():
            raise InputError(
                f"{int(early.sum())} labels arrive before their event; "
                "check that the label column holds the time the label ARRIVED"
            )
        if self.score is not None and not np.isfinite(self.score).all():
            raise InputError("some scores are missing or not finite")

    def __len__(self) -> int:
        return len(self.event)

    def take(self, mask: np.ndarray) -> Events:
        return Events(
            self.event[mask],
            self.label[mask],
            None if self.score is None else self.score[mask],
            None if self.segment is None else self.segment[mask],
        )

    def known_at(self, as_of: int) -> Events:
        """What the table looked like at `as_of`: later events gone, later labels blank."""
        cut = self.take(self.event < as_of)
        label = np.where(cut.label < as_of, cut.label, NO_LABEL)
        return Events(cut.event, label, cut.score, cut.segment)


def from_frame(
    frame: pd.DataFrame,
    event_time: str = "event_time",
    label_time: str = "label_time",
    score: str | None = None,
    segment: str | None = None,
) -> Events:
    wanted = [c for c in (event_time, label_time, score, segment) if c]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        have = ", ".join(map(str, frame.columns))
        raise InputError(f"no column named {', '.join(missing)}; the file has: {have}")
    scores = None
    if score:
        scores = pd.to_numeric(frame[score], errors="coerce").to_numpy(dtype=float)
    segments = None
    if segment:
        segments = frame[segment].astype("string").fillna("(blank)").to_numpy(dtype=object)
    return Events(
        to_epoch(frame[event_time], event_time, allow_missing=False),
        to_epoch(frame[label_time], label_time, allow_missing=True),
        scores,
        segments,
    )


def read(path: str | Path, **columns: str | None) -> Events:
    path = Path(path)
    if not path.exists():
        raise InputError(f"no such file: {path}")
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return from_frame(frame, **columns)  # type: ignore[arg-type]
