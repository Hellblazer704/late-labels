"""Faults found when the project was reviewed on other data."""

import json

import numpy as np
import pandas as pd
import pytest

from latelabels import demo
from latelabels.backtest import last_complete
from latelabels.cli import main
from latelabels.estimate import METHODS, Settings, estimate
from latelabels.table import InputError, from_frame

DAY = 86400
START = pd.Timestamp("2025-01-06")


def cut(frame, day, labels_until=None):
    now = START + pd.Timedelta(days=day)
    f = frame[frame.event_time < now].copy()
    f.loc[f.label_time >= START + pd.Timedelta(days=labels_until or day), "label_time"] = pd.NaT
    return f


@pytest.fixture(scope="module")
def frame():
    return demo.make(days=330, per_day=700)


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    p = tmp_path_factory.mktemp("review") / "p.csv"
    cut(frame, 301).to_csv(p, index=False)
    return p


@pytest.mark.parametrize("method", [m for m in METHODS if m != "level"])
def test_a_single_number_never_gets_a_range(path, tmp_path, capsys, method):
    j, h = tmp_path / "r.json", tmp_path / "r.html"
    args = ["report", str(path), "--horizon", "60d", "--method", method]
    assert main([*args, "--json", str(j), "--html", str(h)]) == 0
    assert "no range" in capsys.readouterr().out
    newest = json.loads(j.read_text())["all events"]["periods"][0]
    assert newest["low"] is None and newest["high"] is None
    assert "80% range" not in h.read_text().split("</style>")[1]


@pytest.mark.parametrize("ahead", [11, 27000])
@pytest.mark.parametrize("column", ["event_time", "label_time"])
def test_one_stray_date_is_refused_by_name(frame, ahead, column):
    f = cut(frame, 301)
    stray = f.label_time.dropna().index[-1] if column == "label_time" else f.index[-1]
    f.loc[stray, column] = START + pd.Timedelta(days=301 + ahead)
    if column == "event_time":
        f.loc[stray, "label_time"] = pd.NaT
    with pytest.raises(InputError, match=r"1 (event|label) time\(s\) dated long after"):
        last_complete(from_frame(f), DAY)


def test_ordinary_data_is_not_refused(frame):
    assert last_complete(from_frame(cut(frame, 301)), DAY) > 0
    sparse = frame.iloc[:: len(frame) // 60]
    assert last_complete(from_frame(sparse), DAY) > 0
    # events exported to one date, labels still coming in for months after it
    assert last_complete(from_frame(frame), DAY) > 0


def test_an_as_of_date_past_the_data_is_pointed_out(path, capsys):
    late = ["--as-of", "2025-11-25", "--horizon", "60d", "--no-check"]
    assert main(["report", str(path), *late]) == 0
    assert "after the last date in the data" in capsys.readouterr().out
    assert main(["report", str(path), "--horizon", "60d", "--no-check"]) == 0
    assert "after the last date in the data" not in capsys.readouterr().out


def test_a_paused_feed_is_named_and_the_advice_works(frame):
    s = Settings("60d", "7d")
    paused = from_frame(cut(frame, 301, labels_until=287))
    as_of = int(START.timestamp()) + 301 * DAY
    result = estimate(paused, as_of, s)
    said = " ".join(result.warnings)
    assert "No label has arrived in the last" in said
    assert "far too low" in said
    assert "old pattern" not in said
    date = said.split("as-of date to ")[1][:10]
    then = int(np.datetime64(date, "s").astype(np.int64))
    better = estimate(paused, then, s)
    assert not any("No label has arrived" in w for w in better.warnings)
    truth = frame[
        (frame.event_time >= pd.Timestamp(date) - pd.Timedelta(days=7))
        & (frame.event_time < pd.Timestamp(date))
    ]
    final = ((truth.label_time - truth.event_time) < pd.Timedelta(days=60)).mean()
    assert abs(better.get("rate")[0].estimate - final) < 0.35 * final
    assert result.get("rate")[0].estimate < 0.5 * final


@pytest.mark.parametrize("day", range(240, 330, 9))
def test_weekends_are_not_a_paused_feed(frame, day):
    events = from_frame(frame)
    result = estimate(events, int(START.timestamp()) + day * DAY, Settings("60d", "7d"))
    assert not any("No label has arrived" in w for w in result.warnings)


def test_a_blank_label_column_is_called_blank(path, tmp_path, capsys):
    f = pd.read_csv(path)
    f["label_time"] = np.nan
    f.to_csv(tmp_path / "blank.csv", index=False)
    assert main(["report", str(tmp_path / "blank.csv"), "--horizon", "60d"]) == 2
    err = capsys.readouterr().err
    assert "only 0 labels" in err and "plain numbers" not in err
    f["event_time"] = np.nan
    f.to_csv(tmp_path / "none.csv", index=False)
    assert main(["report", str(tmp_path / "none.csv")]) == 2
    assert "'event_time' is empty" in capsys.readouterr().err
