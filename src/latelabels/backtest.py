"""Stand at past dates, estimate, and compare with what finally arrived."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pandas as pd

from .estimate import METHODS, Result, Settings, estimate
from .table import NO_LABEL, Events, InputError

COLUMNS = [
    "as_of",
    "method",
    "metric",
    "index",
    "arrived",
    "events",
    "raw",
    "estimate",
    "low",
    "high",
    "final",
]


def _newest(times: np.ndarray, unit: int, what: str) -> int:
    """The latest time, refusing a few stray dates far after all the others.

    One bad date would move the as-of date, and every recent label would look missing.
    """
    times = np.sort(times)
    few = max(1, len(times) // 1000)
    gaps = np.diff(times)
    if len(gaps) >= 20:
        tail = gaps[-few:]
        k = int(np.argmax(tail))
        if tail[k] > max(7 * unit, 20 * float(np.median(gaps)), 3 * int(gaps[:-few].max())):
            stray = len(tail) - k
            before, last = (np.datetime64(int(times[i]), "s") for i in (-stray - 1, -1))
            raise InputError(
                f"{stray} {what} dated long after all the others (up to {last}, the rest end "
                f"at {before}); fix the dates or give an as-of date"
            )
    return int(times[-1])


def last_complete(events: Events, unit: int) -> int:
    """End of the last whole unit covered by the data."""
    newest = _newest(events.event, unit, "event time(s)")
    arrived = events.label[events.label != NO_LABEL]
    if len(arrived):
        newest = max(newest, _newest(arrived, unit, "label time(s)"))
    return (newest + 1) // unit * unit


def finals(
    events: Events, as_of: int, now: int, settings: Settings
) -> dict[tuple[str, int], float]:
    """True final figures of the periods before `as_of`, using everything known at `now`."""
    horizon, period = settings.seconds()
    if as_of + horizon > now:
        raise InputError("the final labels for this date have not arrived yet")
    known = events.known_at(as_of)
    late = events.label[events.event < as_of]
    hit = (late != NO_LABEL) & (late <= now)
    hit[hit] = (late[hit] - known.event[hit]) < horizon
    c = (as_of - 1 - known.event) // period
    size = int(c.max()) + 1
    n = np.bincount(c, minlength=size)
    pos = np.bincount(c[hit], minlength=size)
    out: dict[tuple[str, int], float] = {("rate", k): pos[k] / n[k] for k in range(size) if n[k]}
    if settings.threshold is not None and known.score is not None:
        flag = known.score >= settings.threshold
        nf = np.bincount(c[flag], minlength=size)
        tp = np.bincount(c[flag & hit], minlength=size)
        out |= {("precision", k): tp[k] / nf[k] for k in range(size) if nf[k]}
        out |= {("recall", k): tp[k] / pos[k] for k in range(size) if pos[k]}
    return out


def dates(events: Events, now: int, settings: Settings, count: int, step: int | None = None):
    """Up to `count` past dates whose recent periods have all become final by `now`."""
    horizon, period = settings.seconds()
    start = int(events.event.min()) + horizon + 2 * period
    step = step or period
    wanted = [now - horizon - k * step for k in range(count)]
    return [d for d in wanted if d >= start]


def run(
    events: Events,
    as_ofs: Iterable[int],
    now: int,
    settings: Settings,
    methods: Iterable[str] = METHODS,
) -> pd.DataFrame:
    """One row per date, method, metric and unfinished period."""
    rows = []
    for as_of in as_ofs:
        truth = finals(events, as_of, now, settings)
        for method in methods:
            try:
                result = estimate(events, as_of, settings, method)
            except InputError:
                continue  # too little history that far back
            for r in result.rows:
                final = truth.get((r.metric, r.index))
                if r.mature or final is None:
                    continue
                rows.append(
                    (
                        as_of,
                        method,
                        r.metric,
                        r.index,
                        r.arrived,
                        r.events,
                        r.raw,
                        r.estimate,
                        r.low,
                        r.high,
                        final,
                    )
                )
    return pd.DataFrame(rows, columns=COLUMNS)


def _logit(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    edge = 0.5 / np.maximum(n, 1)
    p = np.clip(p, edge, 1 - edge)
    return np.log(p / (1 - p))


def _young(index: np.ndarray | int, settings: Settings):
    return index < settings.spans()[0] / 2


def stretch(table: pd.DataFrame, settings: Settings) -> dict[tuple[str, bool], float]:
    """How much wider the ranges had to be to cover the past as promised.

    Kept apart for periods in the first and second half of the horizon: the youngest are
    the hardest, and the easy ones would hide that.
    """
    out = {}
    level = table[(table.method == "level") & table.final.notna() & table.estimate.notna()]
    for (metric, young), t in level.groupby(
        ["metric", _young(level["index"].to_numpy(), settings)]
    ):
        n = t.events.to_numpy(float)
        mid, low, high, final = (
            _logit(t[c].to_numpy(float), n) for c in ("estimate", "low", "high", "final")
        )
        side = np.where(final >= mid, high - mid, mid - low)
        ratio = np.abs(final - mid) / np.maximum(side, 1e-6)
        out[str(metric), bool(young)] = max(1.0, float(np.quantile(ratio, settings.coverage)))
    return out


def widen(result: Result, factors: dict[tuple[str, bool], float]) -> Result:
    rows = []
    for r in result.rows:
        k = factors.get((r.metric, bool(_young(r.index, result.settings))), 1.0)
        if r.mature or k <= 1 or not np.isfinite(r.estimate):
            rows.append(r)
            continue
        n = np.array(float(r.events))
        mid, lo, hi = (float(_logit(np.array(v), n)) for v in (r.estimate, r.low, r.high))
        low = 1 / (1 + np.exp(-(mid - k * (mid - lo))))
        high = 1 / (1 + np.exp(-(mid + k * (hi - mid))))
        rows.append(replace(r, low=min(r.low, float(low)), high=max(r.high, float(high))))
    return replace(result, rows=rows)


def calibrated(
    events: Events, as_of: int, settings: Settings, past: int = 8, minimum: int = 20
) -> Result:
    """`estimate`, with ranges widened by how the method did on this data before `as_of`."""
    result = estimate(events, as_of, settings)
    known = events.known_at(as_of)
    table = run(known, dates(known, as_of, settings, past), as_of, settings, ["level"])
    if len(table) < minimum:
        result.warnings.append(
            "Too little past to check the ranges against; treat them as optimistic."
        )
        return result
    return widen(result, stretch(table, settings))


def summary(
    table: pd.DataFrame, bins: tuple[float, ...] = (0, 0.25, 0.5, 0.75, 1.0)
) -> pd.DataFrame:
    """Mean and worst miss by method and by how much of the truth had arrived."""
    t = table.dropna(subset=["final"]).copy()
    t["miss"] = (t.estimate - t.final).abs()
    t["relative"] = t.miss / t.final.where(t.final > 0)
    held = (t.low <= t.final) & (t.final <= t.high)
    t["covered"] = held.astype(float).where(t.low.notna())
    t["arrived_band"] = pd.cut(t.arrived.clip(0, 1), list(bins), include_lowest=True).astype(str)
    keys = ["metric", "method", "arrived_band"]
    return (
        t.groupby(keys)
        .agg(
            cases=("miss", "size"),
            mean_miss=("miss", "mean"),
            worst_miss=("miss", "max"),
            mean_relative=("relative", "mean"),
            worst_relative=("relative", "max"),
            covered=("covered", "mean"),
        )
        .reset_index()
    )
