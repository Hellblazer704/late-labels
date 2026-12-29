"""Choose settings. Development data only: requests 2023 and loans approved up to 2017."""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd
from datasets import Case, loans, requests

from latelabels.backtest import run
from latelabels.estimate import METHODS, MODEL_METHODS

pd.set_option("display.width", 220, "display.max_rows", 500)


def score(job: tuple[Case, int | None]) -> pd.DataFrame:
    case, window = job
    t = run(
        case.events,
        case.as_ofs,
        case.now,
        replace(case.settings, window=window),
        METHODS + MODEL_METHODS,
    )
    t["miss"] = (t.estimate - t.final).abs()
    t["covered"] = (t.low <= t.final) & (t.final <= t.high)
    t["young"] = t["index"] < case.settings.spans()[0] / 2
    out = t.pivot_table(
        index=["metric", "young"], columns="method", values="miss", aggfunc=["mean", "max"]
    )
    out[("covered", "level")] = t[t.method == "level"].groupby(["metric", "young"]).covered.mean()
    return pd.concat({(case.name, str(window)): out})


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    windows = [int(a) if a != "default" else None for a in sys.argv[2:]] or [None]
    with ProcessPoolExecutor(4) as pool:
        cases = [
            f.result() for f in (pool.submit(loans, root, "dev"), pool.submit(requests, root, 2023))
        ]
        for table in pool.map(score, [(c, w) for c in cases for w in windows]):
            print(table.round(4).to_string(), "\n")
