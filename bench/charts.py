"""Draw the README charts from real runs. Each uses the last date of its evaluation, except
the loans chart, which shows the date in the middle of the 2020-2022 payment relief."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import DAY, Case, _day, ads, loans

from latelabels.backtest import calibrated, finals

BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"


def draw(case: Case, as_of: int, metric: str, label: str, title: str, path: Path) -> None:
    result = calibrated(case.events, as_of, case.settings)
    truth = finals(case.events, as_of, case.now, case.settings)
    rows = result.get(metric)[: case.settings.spans()[0] + 2][::-1]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.6, 3.7), dpi=160)
    ax.fill_between(
        x,
        [100 * r.low for r in rows],
        [100 * r.high for r in rows],
        color=BLUE,
        alpha=0.18,
        linewidth=0,
    )
    raw = [100 * r.raw for r in rows]
    est = [100 * r.estimate for r in rows]
    final = [100 * truth[metric, r.index] for r in rows]
    ax.plot(x, raw, color=ORANGE, lw=2, label="on that day: labels so far")
    ax.plot(x, est, color=BLUE, lw=2, label="on that day: late-labels estimate and 80% range")
    ax.plot(x, final, "o", color=INK, ms=5, label="what it became once every label was in")
    ax.set_ylim(0, None)
    ax.set_xticks(
        x,
        [
            label.format(
                d=int(r.start // DAY), q=np.datetime64(r.start, "s").astype("datetime64[M]")
            )
            for r in rows
        ],
        fontsize=8,
    )
    if len(rows) > 10:
        for i, t in enumerate(ax.get_xticklabels()):
            t.set_visible(i % 2 == 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.grid(axis="y", color="#e3e3e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=SOFT)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=SOFT, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    out = Path(__file__).parent.parent / "docs"
    c = ads(root)
    draw(
        c,
        c.as_ofs[-1],
        "rate",
        "day {d}",
        "Conversion rate of ad clicks, seen on day 30 (Criteo data, 7-day horizon)",
        out / "ads.png",
    )
    c = loans(root, "heldout")
    mid = min(c.as_ofs, key=lambda t: abs(t - _day("2022-03-01")))
    draw(
        c,
        mid,
        "rate",
        "{q}",
        "Where it fails: loan charge-off rate, seen in March 2022 (SBA data, 3-year horizon)",
        out / "loans.png",
    )
