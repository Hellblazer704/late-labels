"""Print the README tables from bench/results/*.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ORDER = ["raw", "last-mature", "chain-ladder", "blend", "level", "hazard", "level+score"]


def load(names: list[str]) -> pd.DataFrame:
    t = pd.concat(pd.read_csv(Path(__file__).parent / "results" / f"{n}.csv") for n in names)
    t["miss"] = 100 * (t.estimate - t.final).abs()
    t["covered"] = (t.low <= t.final) & (t.final <= t.high)
    t["age"] = (t["index"] < t.horizon_periods / 2).map({True: "young", False: "older"})
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    t = load(sys.argv[1:])
    for how in ("mean", "max"):
        print(f"\n{how} miss, percentage points")
        print(
            t.pivot_table(
                index=["dataset", "metric", "age"], columns="method", values="miss", aggfunc=how
            )[ORDER]
            .round(2)
            .to_string()
        )
    level = t[t.method == "level"].groupby(["dataset", "metric", "age"])
    print(
        "\n",
        level.agg(
            cases=("miss", "size"),
            dates=("as_of", "nunique"),
            covered=("covered", "mean"),
            final=("final", "mean"),
        ).round(3),
    )
