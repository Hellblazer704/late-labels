import numpy as np
import pytest

pytest.importorskip("torch")

from latelabels import demo
from latelabels.backtest import finals
from latelabels.estimate import MODEL_METHODS, Settings, estimate
from latelabels.table import from_frame

DAY = 86400
START = int(np.datetime64("2025-01-06", "s").astype(np.int64))
SETTINGS = Settings("60d", "7d", threshold=0.4)


def exact(result):
    """Every digit of every row, with "no value" equal to itself."""
    return [repr(row) for row in result.rows]


@pytest.fixture(scope="module")
def events():
    return from_frame(demo.make(days=260, per_day=800), score="score", segment="segment")


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_model_methods_do_not_see_the_future(events, method):
    as_of = START + 190 * DAY
    full = estimate(events, as_of, SETTINGS, method)
    cut = estimate(events.known_at(as_of), as_of, SETTINGS, method)
    assert exact(full) == exact(cut)


@pytest.mark.parametrize("method", MODEL_METHODS)
def test_model_methods_recover_a_known_truth(events, method):
    as_of = START + 190 * DAY
    truth = finals(events, as_of, as_of + 60 * DAY, SETTINGS)
    rows = [r for r in estimate(events, as_of, SETTINGS, method).get("rate") if not r.mature]
    miss = np.mean([abs(r.estimate - truth["rate", r.index]) for r in rows])
    raw = np.mean([abs(r.raw - truth["rate", r.index]) for r in rows])
    assert miss < 0.5 * raw
