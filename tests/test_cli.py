import json
import re

import pandas as pd
import pytest

from latelabels import demo
from latelabels.cli import main

SCORE = ["--score", "score", "--threshold", "0.4"]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli")
    f = demo.make(days=330, per_day=700)
    now = f.event_time.min().normalize() + pd.Timedelta(days=301)
    f = f[f.event_time < now].copy()
    f.loc[f.label_time >= now, "label_time"] = pd.NaT
    f.loc[f.index[:3], "segment"] = '<b>"tiny"</b>'
    f.to_csv(d / "p.csv", index=False)
    f.to_parquet(d / "p.parquet")
    return d


def test_report_from_csv_and_parquet_agree(folder, capsys):
    out = []
    for name in ("p.csv", "p.parquet"):
        args = ["report", str(folder / name), *SCORE, "--horizon", "60d", "--no-check"]
        assert main([*args, "--json", str(folder / "r.json")]) == 0
        out.append(json.loads((folder / "r.json").read_text()))
        assert "will be" in capsys.readouterr().out
    assert out[0] == out[1]
    newest = out[0]["all events"]["periods"][0]
    assert newest["so_far"] < newest["low"] <= newest["estimate"] <= newest["high"]


def test_page_is_self_contained_and_escapes_names(folder, capsys):
    page = folder / "r.html"
    args = ["report", str(folder / "p.csv"), *SCORE, "--segment", "segment", "--no-check"]
    assert main([*args, "--horizon", "60d", "--html", str(page)]) == 0
    text = page.read_text()
    assert '<b>"tiny"' not in text
    assert not re.search(r"(src|href)=|https?://", text)
    assert text.count("<svg") == 9  # everything, card and wallet, or the tiny one left out
    assert "left out" in text


def test_backtest_says_which_method_won(folder, capsys):
    assert main(["backtest", str(folder / "p.csv"), *SCORE, "--horizon", "60d"]) == 0
    out = capsys.readouterr().out
    assert out.count("lowest mean miss here:") == 3
    assert "the raw number" in out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["report", "nowhere.csv"], "no such file"),
        (["report", "FILE", "--score", "score"], "go together"),
        (["report", "FILE", "--event-time", "when"], "no column named when"),
        (["report", "FILE", "--horizon", "soon"], "cannot read duration"),
        (["report", "FILE", "--as-of", "June"], "cannot read date"),
        (["report", "FILE", "--horizon", "400d"], "nothing to learn"),
        (["backtest", "FILE", "--horizon", "200d"], "not enough history"),
        (["demo", "FILE"], "already exists"),
    ],
)
def test_mistakes_get_one_clear_line(folder, capsys, args, message):
    args = [str(folder / "p.csv") if a == "FILE" else a for a in args]
    assert main(args) == 2
    err = capsys.readouterr().err
    assert message in err
    assert "Traceback" not in err


def test_demo_file_works_as_printed(tmp_path, capsys):
    path = tmp_path / "d.csv"
    assert main(["demo", str(path)]) == 0
    assert main(["report", str(path), *SCORE, "--no-check"]) == 0
