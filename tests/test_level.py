import numpy as np
import pytest

from latelabels import level


def _run(rates, n=1_000_000, share=None, spread=None):
    n = np.full(len(rates), float(n))
    share = np.ones(len(rates)) if share is None else np.array(share)
    spread = np.zeros(len(rates)) if spread is None else np.array(spread)
    y = np.round(n * rates * share)
    post = level.fit(n, y, share, spread)
    return level.final_counts(post, n, y, 2000, np.random.default_rng(0)) / n


def test_a_sudden_jump_with_huge_counts_is_followed_not_lost():
    """Tiny sampling error around a jump once emptied the grid and gave nonsense."""
    rates = np.array([0.01] * 8 + [0.6, 0.6, 0.01, 0.01])
    draws = _run(rates, share=[1.0] * 11 + [0.9], spread=[0.0] * 11 + [0.02])
    assert np.isfinite(draws).all()
    assert np.median(draws, axis=0) == pytest.approx(rates, rel=0.05)


def test_with_nothing_arrived_it_carries_the_level_forward():
    draws = _run(np.full(12, 0.02), n=50_000, share=[1.0] * 11 + [1e-6], spread=[0.0] * 11 + [0.3])
    assert np.median(draws[:, -1]) == pytest.approx(0.02, rel=0.1)


def test_with_nearly_all_arrived_it_trusts_the_data():
    rates = np.array([0.02] * 11 + [0.05])
    draws = _run(rates, n=100_000, share=[1.0] * 11 + [0.9], spread=[0.0] * 11 + [0.02])
    assert np.median(draws[:, -1]) == pytest.approx(0.05, rel=0.05)
