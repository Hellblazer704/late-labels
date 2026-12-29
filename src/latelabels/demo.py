"""Made-up payments with a known truth, for the demo and the tests. Not real data."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400


def make(
    days: int = 420,
    per_day: int = 1500,
    rate: float = 0.012,
    drift: float = 0.08,
    mean_delay: float = 26.0,
    seed: int = 0,
    slower_after: int | None = None,
    start: str = "2025-01-06",
) -> pd.DataFrame:
    """One row per payment. `label_time` is when the chargeback arrived, blank if none did.

    The fraud rate wanders from week to week. High scores are likelier to be fraud and are
    disputed sooner. No chargebacks are processed at weekends. From day `slower_after`,
    chargebacks take twice as long.
    """
    rng = np.random.default_rng(seed)
    n = rng.poisson(per_day, days)
    day = np.repeat(np.arange(days), n)
    second = day * DAY + rng.integers(0, DAY, len(day))
    week = day // 7
    base = np.log(rate) + np.cumsum(rng.normal(0, drift, week.max() + 1))[week]
    risk = rng.normal(0, 1, len(day))
    segment = np.where(rng.random(len(day)) < 0.3, "wallet", "card")
    p = np.minimum(np.exp(base + 1.1 * risk - 0.6 + 0.4 * (segment == "wallet")), 0.95)
    fraud = rng.random(len(day)) < p
    delay = rng.gamma(2.0, mean_delay / 2 * np.exp(-0.15 * risk))
    if slower_after is not None:
        delay = np.where(day >= slower_after, 2 * delay, delay)
    arrives = second + (delay * DAY).astype(np.int64)
    # day 0 is a Monday: what lands on a weekend is processed the next Monday
    weekday = arrives // DAY % 7
    arrives = np.where(weekday >= 5, (arrives // DAY + 7 - weekday) * DAY + arrives % DAY, arrives)
    origin = np.datetime64(start, "s")
    label = np.where(fraud, arrives, np.iinfo(np.int64).min).astype("timedelta64[s]")
    frame = pd.DataFrame(
        {
            "event_time": origin + second.astype("timedelta64[s]"),
            "label_time": origin + label,
            "score": np.round(1 / (1 + np.exp(-(risk + rng.normal(0, 0.5, len(day)) - 2))), 4),
            "segment": segment,
        }
    )
    return frame.sort_values("event_time", ignore_index=True)
