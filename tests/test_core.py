import numpy as np
import pandas as pd
import pytest

from latelabels import demo
from latelabels.backtest import calibrated, finals, run
from latelabels.estimate import METHODS, Settings, estimate
from latelabels.table import NO_LABEL, Events, InputError, from_frame, parse_duration
from latelabels.triangle import build, chain_ladder

DAY = 86400
START = int(np.datetime64("2025-01-06", "s").astype(np.int64))


def exact(result):
    """Every digit of every row, with "no value" equal to itself."""
    return [repr(row) for row in result.rows]


@pytest.fixture(scope="module")
def frame():
    return demo.make()


@pytest.fixture(scope="module")
def events(frame):
    return from_frame(frame, score="score", segment="segment")


SETTINGS = Settings("90d", "7d", threshold=0.4)


@pytest.mark.parametrize("method", METHODS)
def test_the_future_cannot_change_an_estimate(events, method):
    """Cut the data at the date, or scramble all that came later: same answer."""
    as_of = START + 280 * DAY
    whole = estimate(events, as_of, SETTINGS, method)
    cut = events.known_at(as_of)
    rng = np.random.default_rng(3)
    label = events.label.copy()
    later = (label >= as_of) & (label != NO_LABEL)
    label[later] += rng.integers(0, 90 * DAY, later.sum())
    blank = np.flatnonzero(label == NO_LABEL)[::50]
    label[blank] = np.maximum(events.event[blank], as_of) + 5
    changed = Events(events.event, label, events.score, events.segment)
    for other in (cut, changed):
        assert exact(estimate(other, as_of, SETTINGS, method)) == exact(whole)


def test_calibration_uses_only_the_past(events):
    as_of = START + 350 * DAY
    s = Settings("60d", "7d")
    cut = calibrated(events.known_at(as_of), as_of, s)
    assert exact(calibrated(events, as_of, s)) == exact(cut)


def test_triangle_matches_counting_by_hand(events):
    as_of, period, horizon = START + 200 * DAY, 7 * DAY, 30 * DAY
    tri = build(events, as_of, period, horizon, 12)
    for j in range(12):
        end = as_of - j * period
        inside = (events.event >= end - period) & (events.event < end)
        assert tri.n[j] == inside.sum()
        for k in range(tri.horizon + 1):
            if k > j:
                assert np.isnan(tri.seen[j, k])
                continue
            snapshot = end + k * period
            e, lab = events.event[inside], events.label[inside]
            ok = (lab != NO_LABEL) & (lab < snapshot)
            assert tri.seen[j, k] == (lab[ok] - e[ok] < horizon).sum()


def test_finals_match_counting_by_hand(events):
    as_of = START + 200 * DAY
    truth = finals(events, as_of, as_of + 90 * DAY, SETTINGS)
    inside = (events.event >= as_of - 7 * DAY) & (events.event < as_of)
    lab, e, score = (x[inside] for x in (events.label, events.event, events.score))
    hit = np.array([a != NO_LABEL and a - b < 90 * DAY for a, b in zip(lab, e, strict=True)])
    assert truth["rate", 0] == pytest.approx(hit.mean())
    assert truth["precision", 0] == pytest.approx(hit[score >= 0.4].mean())
    assert truth["recall", 0] == pytest.approx((score[hit] >= 0.4).mean())


def test_the_answer_is_refused_before_the_labels_are_in(events):
    with pytest.raises(InputError, match="not arrived"):
        finals(events, START + 200 * DAY, START + 220 * DAY, SETTINGS)


def test_chain_ladder_on_a_table_worked_by_hand():
    # Every period ends with 100 labels: 20 at once, 60 after one more period.
    n = np.full(6, 1000.0)
    seen = np.tile([20.0, 60.0, 100.0], (6, 1))
    seen[0, 1:] = np.nan
    seen[1, 2:] = np.nan
    from latelabels.triangle import Triangle

    assert chain_ladder(Triangle(n, seen), 4) == pytest.approx([0.2, 0.6, 1.0])


def test_estimates_beat_the_raw_number_and_ranges_hold(events):
    as_ofs = [START + d * DAY for d in range(238, 330, 7)]
    t = run(events, as_ofs, START + 430 * DAY, SETTINGS, ["raw", "level"])
    miss = (t.estimate - t.final).abs().groupby([t.metric, t.method]).mean()
    for metric in ("rate", "precision"):
        assert miss[metric, "level"] < 0.4 * miss[metric, "raw"]
    level = t[t.method == "level"]
    covered = ((level.low <= level.final) & (level.final <= level.high)).mean()
    assert 0.7 <= covered <= 0.98


def test_a_finished_period_is_reported_as_it_is(events):
    result = estimate(events, START + 300 * DAY, SETTINGS)
    done = [r for r in result.rows if r.mature]
    assert done
    assert all(r.raw == r.estimate == r.low == r.high or np.isnan(r.raw) for r in done)


def test_never_fewer_than_already_seen(events):
    for r in estimate(events, START + 300 * DAY, SETTINGS).get("rate"):
        assert r.raw <= r.low <= r.estimate <= r.high <= 1


def test_a_period_with_no_labels_yet_still_gets_a_sensible_answer(frame):
    f = frame.copy()
    as_of = pd.Timestamp("2025-01-06") + pd.Timedelta(days=300)
    recent = f.event_time >= as_of - pd.Timedelta(days=7)
    f.loc[recent, "label_time"] = pd.NaT
    result = estimate(from_frame(f), START + 300 * DAY, Settings("90d", "7d"))
    newest = result.get("rate")[0]
    assert newest.raw == 0
    assert 0.003 < newest.estimate < 0.04


@pytest.mark.parametrize("seed", range(4))
def test_warns_when_labels_slow_down_and_not_otherwise(seed):
    """Delays double at day 320. The warning takes weeks: young periods have few labels."""
    s = Settings("90d", "7d")

    def warned(events, day):
        said = estimate(events, START + day * DAY, s).warnings
        return any("earlier periods suggest" in w for w in said)

    slow = from_frame(demo.make(seed=seed, slower_after=320))
    same = from_frame(demo.make(seed=seed))
    assert not warned(slow, 322)
    assert warned(slow, 392)
    assert not any(warned(same, d) for d in range(300, 393, 23))


def test_warns_when_the_label_feed_stops(frame):
    f = frame.copy()
    f.loc[f.label_time >= pd.Timestamp("2025-10-01"), "label_time"] = pd.NaT
    result = estimate(from_frame(f), START + 300 * DAY, Settings("90d", "7d"))
    assert any("No label has arrived in the last" in w for w in result.warnings)


def test_refusals():
    t = np.arange(0, 400 * DAY, DAY)
    none = np.full(len(t), NO_LABEL)
    with pytest.raises(InputError, match="older than the horizon"):
        estimate(Events(t[-10:], none[-10:]), 400 * DAY, Settings("90d", "7d"))
    with pytest.raises(InputError, match="at least 20"):
        estimate(Events(t, none), 400 * DAY, Settings("90d", "7d"))
    with pytest.raises(InputError, match="ARRIVED"):
        Events(t, t - 5)
    with pytest.raises(InputError, match="threshold needs"):
        estimate(Events(t, none), 400 * DAY, SETTINGS)
    with pytest.raises(InputError, match="shorter than one period"):
        Settings("3d", "7d").check()
    for bad in ("7", "d", "-3d", "0d", "1.5d"):
        with pytest.raises(InputError):
            parse_duration(bad)


def test_reading_dates():
    ok = pd.DataFrame(
        {
            "event_time": ["2025-01-01", "2025-01-02T10:00:00+05:30"],
            "label_time": ["", "2025-01-03"],
        }
    )
    e = from_frame(ok)
    assert e.label[0] == NO_LABEL
    assert e.event[1] == int(np.datetime64("2025-01-02T04:30", "s").astype(np.int64))
    with pytest.raises(InputError, match="not ISO dates"):
        from_frame(ok.assign(label_time=["soon", ""]))
    with pytest.raises(InputError, match="no column named"):
        from_frame(ok, score="p")
    with pytest.raises(InputError, match="plain numbers"):
        from_frame(ok.assign(event_time=[1, 2]))
