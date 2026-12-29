"""How complete was each past period when it was as young as this one is now?

Periods are counted backwards from the as-of date, so period 0 has only just ended.
`seen[j, k]` is how many of period j's labels had arrived k periods after it ended. All
periods are looked at at the same point of their life, on the same weekday if the period
is whole weeks, so a weekend lull in the label feed does not look like a trend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .table import NO_LABEL, Events


@dataclass(frozen=True)
class Triangle:
    n: np.ndarray  # events per period, newest first, length P
    seen: np.ndarray  # P x (H + 1); only k <= j is known, the rest is NaN

    @property
    def horizon(self) -> int:
        """Periods until every period is final."""
        return self.seen.shape[1] - 1

    def now(self) -> np.ndarray:
        """Labels that have arrived so far, per period."""
        j = np.arange(len(self.n))
        return self.seen[j, np.minimum(j, self.horizon)]

    def __add__(self, other: Triangle) -> Triangle:
        return Triangle(self.n + other.n, self.seen + other.seen)


def build(events: Events, as_of: int, period: int, horizon: int, periods: int) -> Triangle:
    """Never looks at an event or a label from after `as_of`. Durations in seconds."""
    known = events.known_at(as_of)
    j = (as_of - 1 - known.event) // period
    recent = j < periods
    j, event, label = j[recent], known.event[recent], known.label[recent]
    n = np.bincount(j, minlength=periods).astype(float)
    counts = (label != NO_LABEL) & (np.where(label == NO_LABEL, event, label) - event < horizon)
    j, label = j[counts], label[counts]
    steps = -(-horizon // period)
    end = as_of - j * period
    k = np.maximum(0, (label - end) // period + 1)  # first snapshot that shows the label
    cells = np.bincount(j * (steps + 1) + k, minlength=periods * (steps + 1))
    seen = np.cumsum(cells.reshape(periods, steps + 1), axis=1).astype(float)
    future = np.arange(steps + 1)[None, :] > np.arange(periods)[:, None]
    seen[future] = np.nan
    return Triangle(n, seen)


@dataclass(frozen=True)
class Curve:
    """Share of the final labels that have arrived k periods after a period ends."""

    share: np.ndarray  # length H + 1, last entry 1
    spread: np.ndarray  # how much single periods differ from it, sd on the logit scale
    finished: int  # finished periods the spread was judged from


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def chain_ladder(tri: Triangle, window: int) -> np.ndarray:
    """Each step's growth, from the `window` newest periods old enough to have shown it."""
    h = tri.horizon
    share = np.ones(h + 1)
    for k in range(h - 1, -1, -1):
        rows = slice(k + 1, k + 1 + window)
        before, after = tri.seen[rows, k].sum(), tri.seen[rows, k + 1].sum()
        share[k] = share[k + 1] * (before / after if after > 0 else 1.0)
    return share


def fit_curve(tri: Triangle, window: int) -> Curve:
    share = chain_ladder(tri, window)
    h, periods = tri.horizon, len(tri.n)
    now = tri.now()
    here = share[np.minimum(np.arange(periods), h)]
    labels = max(now.sum(), 1.0)
    centre = _logit(np.clip(share[:h], 0.25 / labels, 1 - 0.25 / labels))
    total, weight = np.zeros(h), np.zeros(h)
    for k in range(h):
        # Periods past k and nearly finished, scaled to what they should end at.
        rows = [
            j
            for j in range(k + 1, min(k + 1 + 2 * window, periods))
            if here[j] >= 0.8 and now[j] >= 5
        ]
        if len(rows) < 3:
            continue
        final = now[rows] / here[rows]
        q = np.clip((tri.seen[rows, k] + 0.25) / (final + 0.5), 1e-6, 1 - 1e-6)
        p = 1 / (1 + np.exp(-centre[k]))
        chance = 1 / (final * p * (1 - p))
        extra = np.minimum((_logit(q) - centre[k]) ** 2, 9.0) - chance
        total[k], weight[k] = max(extra.mean(), 0.0), len(rows)
    finished = int((tri.n[h:] > 0).sum())
    if weight.sum() == 0:
        return Curve(share, np.append(np.full(h, 0.5), 0.0), finished)
    # A single age has few periods behind it, so lean on the other ages.
    usual = (total * weight).sum() / weight.sum()
    variance = (total * weight + 4 * usual) / (weight + 4)
    variance *= 1 + 1 / np.maximum(np.minimum(weight, window), 1)  # the curve is an estimate too
    return Curve(share, np.append(np.sqrt(variance), 0.0), finished)
