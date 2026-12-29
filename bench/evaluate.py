"""Score every method on real data at many past dates.

python bench/evaluate.py dev       development data, used to make choices
python bench/evaluate.py heldout   data kept aside; scored once, after the method was frozen
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from datasets import Case, _day, ads, loans, requests

from latelabels.backtest import calibrated, run
from latelabels.estimate import METHODS, MODEL_METHODS

CASES = {
    "dev": [(loans, "dev"), (requests, 2023)],
    "heldout": [(loans, "heldout"), (requests, 2020), (ads,)],
}
_case: Case | None = None


def one_date(as_of: int) -> pd.DataFrame:
    assert _case is not None
    c = _case
    table = run(c.events, [as_of], c.now, c.settings, METHODS + MODEL_METHODS)
    # The ranges a user sees: widened by how the method did before this date.
    seen = {(r.metric, r.index): r for r in calibrated(c.events, as_of, c.settings).rows}
    for i, r in table[table.method == "level"].iterrows():
        row = seen[(r.metric, r["index"])]
        table.loc[i, ["low", "high"]] = row.low, row.high
    return table


def main(part: str, root: Path, only: str = "") -> None:
    global _case
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    for load, *args in CASES[part]:
        if only and load.__name__ != only:
            continue
        _case = load(root, *args)
        with ProcessPoolExecutor(os.cpu_count()) as pool:  # workers inherit the loaded case
            table = pd.concat(pool.map(one_date, _case.as_ofs), ignore_index=True)
        if _case.name == "loans-heldout":  # periods from before 2018 were development data
            period = _case.settings.seconds()[1]
            table = table[table.as_of - (table["index"] + 1) * period >= _day("2018-01-01")]
        table["as_of"] = pd.to_datetime(table.as_of, unit="s")
        table.insert(0, "dataset", _case.name)
        table["horizon_periods"] = _case.settings.spans()[0]
        table.to_csv(out / f"{_case.name}.csv", index=False, float_format="%.6g")
        print(_case.name, len(table), "rows", len(_case.events), "events", flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    main(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "data"), *sys.argv[3:4])
