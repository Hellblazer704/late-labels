"""Public data with real delays, downloaded on demand and never redistributed.

None of it is payment fraud. The nearest is the small-business loan data, where the late
label is a charge-off. Licences and sources: bench/README.md.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from latelabels.estimate import Settings
from latelabels.table import NO_LABEL, Events

HF = "https://huggingface.co/datasets/"
DAY = 86400


@dataclass
class Case:
    name: str
    events: Events
    settings: Settings
    as_ofs: list[int]
    now: int


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return path


def _seconds(s: pd.Series) -> np.ndarray:
    out = np.full(len(s), NO_LABEL, dtype=np.int64)
    ok = s.notna().to_numpy()
    out[ok] = s[ok].to_numpy().astype("datetime64[s]").astype(np.int64)
    return out


def _day(text: str) -> int:
    return int(np.datetime64(text, "s").astype(np.int64))


def _within(event: np.ndarray, label: np.ndarray, horizon: int) -> np.ndarray:
    return (label != NO_LABEL) & (np.where(label == NO_LABEL, 0, label) - event < horizon)


def loans(root: Path, part: str) -> Case:
    """SBA 7(a) loans. Label: charged off within three years. Score: a model fitted on
    loans approved up to September 2011, whose outcomes were known by October 2014."""
    path = fetch(
        HF + "thedauns/sba-loans-2010-2026/resolve/main/sba_dataset(2010-2026).csv",
        root / "sba.csv",
    )
    d = pd.read_csv(path, low_memory=False)

    def date(name: str) -> pd.Series:
        return pd.to_datetime(
            pd.DataFrame(
                {"year": d[f"{name}Year"], "month": d[f"{name}Month"], "day": d[f"{name}Day"]}
            )
        )

    event, label = _seconds(date("ApprovalDate")), _seconds(date("ChargeOffDate"))
    ok = (label == NO_LABEL) | (label >= event)
    x = pd.DataFrame(
        {
            "amount": np.log1p(d.GrossApproval),
            "rate": d.InitialInterestRate,
            "term": d.TermInMonths,
            "sector": d.NaicsCode // 10000,
            "type": d.BusinessType,
            "age": d.BusinessAge,
            "revolver": (d.RevolverStatus == "Y") * 1,
        }
    )
    y = _within(event, label, 1080 * DAY)
    train = (event < _day("2011-10-01")) & ok
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=0)
    score = model.fit(x[train], y[train]).predict_proba(x)[:, 1]
    threshold = float(np.quantile(score[train], 0.9))
    now = _day("2026-04-01")
    settings = Settings("1080d", "90d", threshold=threshold)
    if part == "dev":  # approvals to the end of 2017, and only what followed within horizon
        keep = ok & (event < _day("2018-01-01"))
        as_ofs = [_day("2014-10-01") + k * 90 * DAY for k in range(13)]
    else:  # judge only periods approved from 2018 on; earlier ones serve as history
        keep = ok
        as_ofs = [_day("2019-01-01") + k * 90 * DAY for k in range(17)]
    return Case(
        f"loans-{part}", Events(event[keep], label[keep], score[keep]), settings, as_ofs, now
    )


def requests(root: Path, year: int) -> Case:
    """Los Angeles service requests. Label: closed within 28 days. Score: a model fitted on
    requests from January and February."""
    columns = ["CreatedDate", "ClosedDate", "RequestType", "RequestSource", "Owner"]
    url = HF + f"edwinjue/311-data-{year}/resolve/main/{year}"
    if year == 2020:  # published as CSV only
        d = pd.read_csv(fetch(f"{url}.csv", root / f"la{year}.csv"), usecols=columns)
        for name in ("CreatedDate", "ClosedDate"):
            d[name] = pd.to_datetime(d[name])
    else:
        d = pd.read_parquet(fetch(f"{url}.parquet", root / f"la{year}.parquet"), columns=columns)
    event, label = _seconds(d.CreatedDate), _seconds(d.ClosedDate)
    ok = (event != NO_LABEL) & ((label == NO_LABEL) | (label >= event))
    y = _within(event, label, 28 * DAY)
    x = d[["RequestType", "RequestSource", "Owner"]].astype(str)
    train = ok & (event < _day(f"{year}-03-01"))
    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", min_frequency=50), list(x.columns))
    )
    model = make_pipeline(encode, LogisticRegression(max_iter=300))
    score = model.fit(x[train], y[train]).predict_proba(x)[:, 1]
    # flag the requests expected to be slow to close least often: the top half
    threshold = float(np.quantile(score[train], 0.5))
    settings = Settings("28d", "7d", threshold=threshold)
    as_ofs = [_day(f"{year}-04-15") + k * 14 * DAY for k in range(16)]
    return Case(
        f"requests-{year}",
        Events(event[ok], label[ok], score[ok]),
        settings,
        as_ofs,
        _day(f"{year + 1}-01-01"),
    )


def ads(root: Path) -> Case:
    """Criteo clicks. Label: a conversion within 7 days. Score: a model fitted on the first
    three days, left out of the evaluation."""
    path = fetch(
        HF + "criteo/criteo-attribution-dataset/resolve/main/criteo_attribution_dataset.tsv.gz",
        root / "criteo.tsv.gz",
    )
    cats = [f"cat{i}" for i in range(1, 10)]
    d = pd.read_csv(
        path, sep="\t", usecols=["timestamp", "campaign", "conversion_timestamp", "click", *cats]
    )
    d = d[d.click == 1]
    event = d.timestamp.to_numpy(np.int64)
    raw = d.conversion_timestamp.to_numpy(np.int64)
    label = np.where(raw >= 0, raw, NO_LABEL)
    ok = label >= event
    y = _within(event, label, 7 * DAY)
    x = d[["campaign", *cats]]
    train = ok & (event < 3 * DAY)
    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", min_frequency=100), list(x.columns))
    )
    model = make_pipeline(encode, LogisticRegression(max_iter=200, C=0.3))
    score = model.fit(x[train], y[train]).predict_proba(x)[:, 1]
    threshold = float(np.quantile(score[train], 0.9))
    settings = Settings("7d", "1d", threshold=threshold)
    keep = ok & (event >= 3 * DAY)
    return Case(
        "ads",
        Events(event[keep], label[keep], score[keep]),
        settings,
        [k * DAY for k in range(14, 31)],
        61 * DAY,
    )
