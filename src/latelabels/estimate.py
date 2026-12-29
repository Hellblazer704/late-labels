"""From events to corrected rate, precision and recall, with ranges."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import level
from .table import Events, InputError, format_duration, parse_duration
from .triangle import Curve, Triangle, build, fit_curve

METRICS = ("rate", "precision", "recall")
OWN_CURVE = 100  # labels on finished periods before a group gets a delay curve of its own
METHODS = ("level", "chain-ladder", "last-mature", "blend", "raw")
MODEL_METHODS = ("hazard", "level+score")  # need PyTorch


@dataclass(frozen=True)
class Settings:
    horizon: str | int = "90d"  # a label later than this no longer counts
    period: str | int = "7d"  # one row of the report
    threshold: float | None = None  # flagged when score >= threshold
    window: int | None = None  # past periods behind each step of the delay curve
    coverage: float = 0.8
    draws: int = 2000
    seed: int = 0

    def seconds(self) -> tuple[int, int]:
        h, p = parse_duration(self.horizon), parse_duration(self.period)
        if h < p:
            raise InputError("the horizon is shorter than one period: labels are not late here")
        if h > 400 * p:
            raise InputError("more than 400 periods in the horizon; use a longer period")
        return h, p

    def spans(self) -> tuple[int, int, int]:
        """Periods until final, periods behind each curve step, periods used in all."""
        h, p = self.seconds()
        steps = -(-h // p)
        window = self.window or max(steps, 12)
        return steps, window, steps + 2 * window

    def check(self) -> None:
        self.seconds()
        if not 0.5 <= self.coverage < 1:
            raise InputError("coverage must be at least 0.5 and below 1")
        if self.draws < 200:
            raise InputError("use at least 200 draws")
        if self.window is not None and self.window < 2:
            raise InputError("window must be at least 2 periods")


@dataclass
class Row:
    """One period of one metric. Period 0 is the newest."""

    metric: str
    index: int
    start: int
    end: int
    events: int  # rows in the denominator that are known now
    labels: int  # positive labels behind the metric so far
    raw: float
    estimate: float
    low: float
    high: float
    mature: bool
    arrived: float  # estimated share of the final labels already here


@dataclass
class Result:
    as_of: int
    settings: Settings
    rows: list[Row]
    curve: Curve
    warnings: list[str] = field(default_factory=list)

    def get(self, metric: str) -> list[Row]:
        return [r for r in self.rows if r.metric == metric]


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _groups(events: Events, as_of: int, settings: Settings) -> dict[str, Triangle]:
    """Flagged and unflagged events apart: their labels may come at different speeds."""
    horizon, period = settings.seconds()
    periods = settings.spans()[2]
    if settings.threshold is None:
        return {"all": build(events, as_of, period, horizon, periods)}
    if events.score is None:
        raise InputError("a threshold needs a score column")
    flagged = events.score >= settings.threshold
    return {
        "flagged": build(events.take(flagged), as_of, period, horizon, periods),
        "rest": build(events.take(~flagged), as_of, period, horizon, periods),
    }


def check_history(tri: Triangle) -> list[str]:
    """Refuse what cannot be answered, warn about what is thin."""
    h = tri.horizon
    if tri.n[h:].sum() == 0:
        raise InputError(
            "no events are older than the horizon, so there is nothing to learn the delay "
            "from; use a shorter horizon or more history"
        )
    now = tri.now()
    labels = now[h:].sum()
    if labels < 20:
        raise InputError(
            f"only {int(labels)} labels on events older than the horizon; at least 20 are needed"
        )
    out = []
    if labels < 200:
        out.append(f"Only {int(labels)} labels on finished periods: the ranges are rough.")
    if (tri.n[h:] > 0).sum() < 4:
        out.append("Fewer than four finished periods: how much delays vary is a guess.")
    if tri.n[:h].sum() and now[:h].sum() == 0:
        out.append("No label has arrived for any recent event. Is the label feed running?")
    return out


RECENT = 4  # periods pooled when asking whether the delay has changed


def _growth(tri: Triangle, back: int, steps: np.ndarray, window: int) -> tuple[float, float]:
    """Labels that arrived in the RECENT periods ending `back` periods ago, and how many
    the periods before those say should have."""
    new = usual = 0.0
    for k in steps:
        now = slice(k + back, k + back + RECENT)
        before = slice(k + back + RECENT, k + back + RECENT + window)
        base = tri.seen[before, k].sum()
        if base == 0:
            continue
        share = (base - tri.seen[before, k - 1].sum()) / base
        after = tri.seen[now, k].sum()
        new += after - tri.seen[now, k - 1].sum()
        usual += after * share
    return new, usual


def delay_change(tri: Triangle, window: int) -> str | None:
    """Did the newest labels arrive on the same schedule as the ones before them?

    Young and old periods are looked at apart: a slower feed shows first in the young.
    How far apart is unusual is judged from the same comparison made at earlier dates.
    """
    h = tri.horizon
    last = int(np.flatnonzero(tri.n > 0).max(initial=0))
    half = max(1, h // 2)
    for steps in (np.arange(1, half + 1), np.arange(half + 1, h + 1)):
        if len(steps) == 0:
            continue
        gaps = []
        for back in range(last - int(steps[-1]) - RECENT - 3):
            new, usual = _growth(tri, back, steps, window)
            if usual >= 15:
                gaps.append(np.log((new + 0.5) / usual))
        past = np.array(gaps[RECENT:])
        if len(past) < 5:
            continue
        new, usual = _growth(tri, 0, steps, window)
        if usual < 15:
            continue
        middle = np.median(past)
        spread = 1.4826 * np.median(np.abs(past - middle))
        if abs(gaps[0] - middle) < 4 * max(spread, 1 / np.sqrt(usual), 0.02):
            continue
        side, risk = (
            ("more", "recent estimates may be off in either direction")
            if new > usual
            else ("fewer", "if labels are slower or held up, recent estimates may be far too low")
        )
        return (
            f"{new:.0f} labels arrived over the last {RECENT} periods where earlier periods "
            f"suggest about {usual:.0f}: {side} than usual. The delay or the label feed may have "
            f"changed; {risk}."
        )
    return None


def feed_stopped(events: Events, as_of: int, settings: Settings) -> str | None:
    """Has nothing arrived for longer than chance and the usual quiet spells explain?"""
    horizon, _ = settings.seconds()
    times = np.sort(events.label[events.label < as_of])
    times = times[times >= as_of - 2 * horizon]
    if len(times) < 20:
        return None
    last = int(times[-1])
    silent = as_of - last
    missing = silent * len(times) / max(1, last - int(times[0]))
    if missing < 10 or silent < 2 * int(np.diff(times).max()):
        return None
    day = 86400
    resume = min(as_of, -(-(last + 1) // day) * day)
    date = np.datetime64(resume, "s").astype("datetime64[D]")
    return (
        f"No label has arrived in the last {silent / day:.1f} days, where about {missing:.0f} "
        "would be usual. If the label feed is paused, the figures here may be far too low: "
        f"set the as-of date to {date}, when it stopped, and read those instead."
    )


def second_opinion(rows: list[Row], simple: np.ndarray, steps: int) -> str | None:
    """Say so when carrying the past rate forward gives a clearly different answer.

    Fewer labels than usual can mean fewer frauds or slower labels. Label times alone
    cannot tell the two apart, and the two methods lean opposite ways.
    """
    young = [r for r in rows if r.metric == "rate" and r.index < max(1, steps / 2)]
    out = [r for r in young if not r.low <= simple[r.index] <= r.high]
    if not young or len(out) < len(young) / 2:
        return None
    r = young[0]
    if abs(r.estimate - simple[r.index]) < 0.2 * max(r.estimate, simple[r.index]):
        return None  # outside the range but not by enough to act on
    side = "lower" if r.estimate < simple[r.index] else "higher"
    return (
        f"Recent labels point {side} than past periods do: {100 * r.estimate:.2f}% here for the "
        f"newest period, {100 * simple[r.index]:.2f}% if the usual rate still holds. Either the "
        "rate moved or labels are arriving at another speed. Label times cannot tell which, so "
        "check the label feed."
    )


def _point(tri: Triangle, curve: Curve, method: str) -> np.ndarray:
    """Final counts by the simple methods we compare against."""
    n, now, h = tri.n, tri.now(), tri.horizon
    if method == "raw":
        return now
    share = curve.share[np.minimum(np.arange(len(n)), h)]
    if method == "chain-ladder":
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.clip(np.where(share > 0, now / share, np.nan), now, n)
    done = np.flatnonzero(n[h:] > 0) + h
    if len(done) == 0:
        return np.full(len(n), np.nan)
    if method == "last-mature":
        usual = now[done[0]] / n[done[0]]
        return np.where(np.arange(len(n)) >= h, now, usual * n)
    recent = done[: max(4, h)]
    usual = now[recent].sum() / n[recent].sum()
    return np.clip(now + usual * n * (1 - share), now, n)  # blend: Bornhuetter-Ferguson


def _draws(
    tri: Triangle, curve: Curve, settings: Settings, seed: int, usual: np.ndarray | None = None
) -> np.ndarray:
    used = int(np.flatnonzero(tri.n > 0).max()) + 1
    order = slice(None, None, -1)
    at = np.minimum(np.arange(used), tri.horizon)
    n, y = tri.n[:used][order], np.minimum(tri.now(), tri.n)[:used][order]
    offset = np.zeros(used)
    if usual is not None:  # what the mix of scores alone would change
        u = np.clip(np.nan_to_num(usual[:used], nan=np.nanmean(usual)), 1e-7, 1 - 1e-7)
        offset = np.log(u / (1 - u))
        offset = (offset - offset.mean())[order]
    post = level.fit(n, y, curve.share[at][order], curve.spread[at][order], offset)
    rng = np.random.default_rng(seed)
    out = np.zeros((settings.draws, len(tri.n)))
    out[:, :used] = level.final_counts(post, n, y, settings.draws, rng)[:, order]
    return out


def estimate(
    events: Events,
    as_of: int,
    settings: Settings,
    method: str = "level",
    curve_events: Events | None = None,
) -> Result:
    """Final rate (and precision and recall, with a threshold) of each period.

    `curve_events` lends its delay curve when `events` is a small segment.
    """
    settings.check()
    if method not in METHODS + MODEL_METHODS:
        raise InputError(
            f"unknown method {method!r}; choose from {', '.join(METHODS + MODEL_METHODS)}"
        )
    _, period = settings.seconds()
    h, window, total = settings.spans()
    groups = _groups(events, as_of, settings)
    pooled = sum(list(groups.values())[1:], next(iter(groups.values())))
    if pooled.n.sum() == 0:
        raise InputError("no events in the time covered by the settings")
    lent = _groups(curve_events, as_of, settings) if curve_events is not None else groups
    base = sum(list(lent.values())[1:], next(iter(lent.values())))
    warnings = check_history(base)
    curve = fit_curve(base, window)
    source = curve_events if curve_events is not None else events
    stopped = feed_stopped(source, as_of, settings)
    if stopped:
        warnings.append(stopped)
    changed = None if stopped else delay_change(base, window)
    if changed:
        warnings.append(changed)

    model = None
    if method in MODEL_METHODS:
        from .hazard import predict

        model = predict(events, as_of, settings)
    finals: dict[str, np.ndarray] = {}
    for i, (name, tri) in enumerate(groups.items()):
        # A group's own curve once it has the labels for one, the shared curve until then.
        own = next((t for t in (tri, lent[name]) if t.now()[h:].sum() >= OWN_CURVE), base)
        c = fit_curve(own, window)
        if tri.n.sum() == 0:
            finals[name] = np.zeros((1, total))
        elif method == "level":
            finals[name] = _draws(tri, c, settings, settings.seed + i)
        elif method == "level+score" and model:
            finals[name] = _draws(tri, c, settings, settings.seed + i, model.usual[name])
        elif method == "hazard" and model:
            finals[name] = model.final[name][None]
        else:
            finals[name] = _point(tri, c, method)[None]

    n_all, seen_all = pooled.n, pooled.now()
    final_all = np.asarray(sum(finals.values()))
    arrived = curve.share[np.minimum(np.arange(total), h)]
    out = {"rate": (n_all, seen_all, _divide(seen_all, n_all), _divide(final_all, n_all))}
    if settings.threshold is not None:
        n_f, s_f, d_f = groups["flagged"].n, groups["flagged"].now(), finals["flagged"]
        out["precision"] = (n_f, s_f, _divide(s_f, n_f), _divide(d_f, n_f))
        out["recall"] = (seen_all, s_f, _divide(s_f, seen_all), _divide(d_f, final_all))
    tail = (1 - settings.coverage) / 2
    rows = []
    for metric, (n, s, raw, draws) in out.items():
        for k in np.flatnonzero(n_all > 0):
            v = draws[:, k][np.isfinite(draws[:, k])]
            low, mid, high = np.quantile(v, [tail, 0.5, 1 - tail]) if len(v) else (np.nan,) * 3
            if len(draws) == 1:
                low = high = np.nan  # a single number, so there is no range to show
            mature = k >= h
            if mature:
                low = mid = high = raw[k]
            end = as_of - int(k) * period
            rows.append(
                Row(
                    metric,
                    int(k),
                    end - period,
                    end,
                    int(n[k]),
                    int(s[k]),
                    float(raw[k]),
                    float(mid),
                    float(low),
                    float(high),
                    bool(mature),
                    float(arrived[k]),
                )
            )
    if method == "level":
        counts = sum(_point(t, fit_curve(t, window), "blend") for t in groups.values())
        differs = second_opinion(rows, _divide(np.asarray(counts), n_all), h)
        if differs:
            warnings.append(differs)
    return Result(as_of, settings, rows, curve, warnings)


def describe(settings: Settings) -> str:
    h, p = settings.seconds()
    return f"labels count for {format_duration(h)}, one row per {format_duration(p)}"
