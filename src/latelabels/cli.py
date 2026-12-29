"""late-labels report | backtest | serve | demo"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from . import __version__, demo, report
from .backtest import dates, last_complete, run, summary
from .estimate import METHODS, MODEL_METHODS, Settings, estimate
from .segments import by_segment
from .table import NO_LABEL, Events, InputError, read


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="late-labels",
        description="What will recent fraud figures be once the late labels are in?",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("file", type=Path, help="CSV or Parquet, one row per scored event")
    data.add_argument("--event-time", default="event_time", metavar="COLUMN")
    data.add_argument(
        "--label-time",
        default="label_time",
        metavar="COLUMN",
        help="when the positive label ARRIVED; blank if none has",
    )
    data.add_argument("--score", metavar="COLUMN", help="needed for precision and recall")
    data.add_argument("--threshold", type=float, help="flagged when score >= threshold")
    data.add_argument("--horizon", default="90d", help="a later label does not count (90d)")
    data.add_argument("--period", default="7d", help="one row of the report (7d)")
    data.add_argument("--coverage", type=float, default=0.8, help="of the ranges (0.8)")
    data.add_argument("--window", type=int, help="past periods behind the delay curve")
    data.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("report", parents=[data], help="corrected recent figures")
    r.add_argument("--segment", metavar="COLUMN", help="also report each value of this column")
    r.add_argument("--as-of", help="stand at this date (UTC); default: the newest whole day")
    r.add_argument("--method", choices=METHODS + MODEL_METHODS, default="level")
    r.add_argument(
        "--no-check", action="store_true", help="skip checking the ranges against the past (faster)"
    )
    r.add_argument("--html", type=Path, metavar="FILE")
    r.add_argument("--json", type=Path, metavar="FILE")

    b = sub.add_parser("backtest", parents=[data], help="how good is this on your own past?")
    b.add_argument("--dates", type=int, default=12, help="past dates to stand at (12)")
    b.add_argument("--model", action="store_true", help="include the PyTorch methods")
    b.add_argument("--csv", type=Path, metavar="FILE", help="every single comparison")

    s = sub.add_parser("serve", parents=[data], help="HTTP service with /metrics")
    s.add_argument("--segment", metavar="COLUMN")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8099)

    d = sub.add_parser("demo", help="write made-up payments to try this on")
    d.add_argument("file", type=Path)
    return p


def _settings(a: argparse.Namespace) -> Settings:
    if (a.threshold is None) != (a.score is None):
        raise InputError("--score and --threshold go together")
    s = Settings(a.horizon, a.period, a.threshold, a.window, a.coverage, seed=a.seed)
    s.check()
    return s


def _read(a: argparse.Namespace, path: Path, segment: str | None = None) -> Events:
    return read(
        path, event_time=a.event_time, label_time=a.label_time, score=a.score, segment=segment
    )


def _newest(events: Events, settings: Settings) -> int:
    return last_complete(events, min(86400, settings.seconds()[1]))


def _date(text: str) -> int:
    try:
        return int(np.datetime64(text, "s").astype(np.int64))
    except ValueError as e:
        raise InputError(f"cannot read date {text!r}; write it like 2025-06-30") from e


def _report(a: argparse.Namespace) -> None:
    settings = _settings(a)
    events = _read(a, a.file, a.segment)
    as_of = _date(a.as_of) if a.as_of else _newest(events, settings)
    known = events.label[events.label != NO_LABEL]
    ends = max([int(events.event.max()), int(known.max(initial=0))])
    past = (as_of - ends) // 86400
    if a.method == "level":
        results = by_segment(events, as_of, settings, check=not a.no_check)
    else:
        if a.segment:
            raise InputError("--segment works with the default method only")
        results = {"all events": estimate(events, as_of, settings, a.method)}
        if a.method == "level+score":
            results["all events"].warnings.append(
                "The ranges of this method are not checked against the past."
            )
    if past >= 1:
        next(iter(results.values())).warnings.insert(
            0,
            f"The as-of date is {past} days after the last date in the data, so labels that are "
            "simply not in the file look late.",
        )
    for name, result in results.items():
        if len(results) > 1:
            print(f"\n=== {name} ===")
        print(report.text(result))
    if a.html:
        a.html.write_text(report.page(results, f"Late labels: {a.file.name}"), encoding="utf-8")
        print(f"\nWrote {a.html}")
    if a.json:
        body = {name: report.as_dict(r) for name, r in results.items()}
        a.json.write_text(json.dumps(body, indent=1), encoding="utf-8")
        print(f"\nWrote {a.json}")


def _backtest(a: argparse.Namespace) -> None:
    settings = _settings(a)
    events = _read(a, a.file)
    now = _newest(events, settings)
    when = dates(events, now, settings, a.dates)
    if not when:
        raise InputError("not enough history: a past date needs one horizon before and after it")
    table = run(events, when, now, settings, METHODS + (MODEL_METHODS if a.model else ()))
    if table.empty:
        raise InputError("no past date had enough labels to compare")
    s = summary(table)
    print(f"Stood at {table.as_of.nunique()} past dates and compared with what finally arrived.")
    print("Misses are in percentage points. The dates overlap, so cases are not independent.\n")
    for metric in ("rate", "precision", "recall"):
        t = s[s.metric == metric]
        if t.empty:
            continue
        print(metric.upper())
        wide = t.pivot(index="method", columns="arrived_band", values=["mean_miss", "worst_miss"])
        wide = (100 * wide).round(2)
        wide.columns = [f"{str(c[0]).split('_')[0]} {_band(str(c[1]))}" for c in wide.columns]
        wide.index.name = None
        print(wide.reindex([m for m in METHODS + MODEL_METHODS if m in wide.index]).to_string())
        mean = (
            table[(table.metric == metric)]
            .assign(miss=lambda d: (d.estimate - d.final).abs())
            .groupby("method")
            .miss
        )
        whole = mean.mean()[mean.count() == mean.count().max()]
        print(f"lowest mean miss here: {whole.idxmin()}\n")
    print(trust_text(table, settings))
    if a.csv:
        table.to_csv(a.csv, index=False)
        print(f"Wrote {a.csv}")


def _band(name: str) -> str:
    low, high = name.strip("([]").split(",")
    return f"{max(0.0, float(low)):.0%}-{float(high):.0%}"


def trust_text(table, settings: Settings) -> str:
    ages = report.trust(table)
    period = settings.period

    def say(k: int | None) -> str:
        if k is None:
            return "unknown"
        if k >= settings.spans()[0]:
            return "only once final"
        return "as soon as a period ends" if k == 0 else f"{k} periods of {period} after it ends"

    return (
        "Rate within a tenth of its final value in 9 of 10 past cases:\n"
        f"  the raw number:   {say(ages['raw'])}\n"
        f"  the estimate:     {say(ages['level'])}"
    )


def _serve(a: argparse.Namespace) -> None:
    from .service import Latest, create_app

    settings = _settings(a)

    def load(path: Path) -> tuple[Events, int]:
        events = _read(a, path, a.segment)
        return events, _newest(events, settings)

    app = create_app(Latest(a.file, load, settings))
    import uvicorn

    uvicorn.run(app, host=a.host, port=a.port)


def _demo(a: argparse.Namespace) -> None:
    if a.file.exists():
        raise InputError(f"{a.file} already exists")
    frame = demo.make()
    # Stop the clock at day 392, as a real export would: nothing later is known.
    now = frame.event_time.min().normalize() + np.timedelta64(392, "D")
    frame = frame[frame.event_time < now].copy()
    frame.loc[frame.label_time >= now, "label_time"] = None
    frame.to_csv(a.file, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    print(
        f"Wrote {len(frame):,} made-up payments to {a.file}. Try:\n"
        f"  late-labels report {a.file} --score score --threshold 0.4 --html report.html"
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    a = _parser().parse_args(argv)
    try:
        {"report": _report, "backtest": _backtest, "serve": _serve, "demo": _demo}[a.command](a)
    except InputError as error:
        print(f"late-labels: {error}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
