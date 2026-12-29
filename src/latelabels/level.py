"""The rate of each period: a level that drifts, seen through labels that are still arriving.

On the logit scale, for period c with n events and y labels so far:

    level_c = level_{c-1} + N(0, drift^2)        rate_c = level_c + N(0, noise^2)
    y ~ Binomial(n, rate_c * share_c)            share_c = usual share, give or take its spread

With most labels in, the data decides and the answer is close to the chain ladder's. With
almost none, the level decides and the answer is close to "same as last time". Everything
is summed on a grid, so there is no sampler to tune and no convergence to check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DRIFTS = (0.01, 0.03, 0.06, 0.1, 0.2, 0.4, 0.8)
NOISES = (0.0, 0.05, 0.1, 0.2, 0.4)
GRID = 301
NODES = 31
JUMP = 1e-6  # chance per period of a jump to any rate; keeps the posterior from emptying


@dataclass(frozen=True)
class Posterior:
    rate: np.ndarray  # C x GRID, the rates the weights belong to
    shares: np.ndarray  # C x NODES
    weight: np.ndarray  # C x NODES x GRID, each period sums to 1
    drift: float
    noise: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _kernel(grid: np.ndarray, sd: float) -> np.ndarray:
    if sd <= 0:
        return np.eye(len(grid))
    k = np.exp(-0.5 * ((grid[:, None] - grid[None, :]) / sd) ** 2)
    return k / k.sum(axis=1, keepdims=True)


def _nodes(share: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.linspace(-3, 3, NODES)
    w = np.exp(-0.5 * z**2)
    s = np.clip(share, 1e-9, 1 - 1e-9)
    shares = _sigmoid(np.log(s / (1 - s))[:, None] + spread[:, None] * z)
    shares = np.where((share >= 1)[:, None], 1.0, shares)
    return shares, w / w.sum()


def _grid(n: np.ndarray, y: np.ndarray, share: np.ndarray) -> np.ndarray:
    pooled = (y.sum() + 0.5) / ((n * share).sum() + 1.0)
    rates = np.append((y + 20 * pooled) / (n * share + 20), pooled)
    rates = np.clip(rates, 1e-7, 1 - 1e-5)
    logit = np.log(rates / (1 - rates))
    return np.linspace(logit.min() - 1.5, logit.max() + 1.5, GRID)


def _filter(like: np.ndarray, drift: np.ndarray, noise: np.ndarray) -> tuple[np.ndarray, float]:
    """Oldest period first. Returns the prior of each period's rate and the log evidence."""
    level = np.full(like.shape[1], 1 / like.shape[1])
    prior = np.empty_like(like)
    evidence = 0.0
    for c, l_c in enumerate(like):
        if c:
            level = (1 - JUMP) * (level @ drift) + JUMP / len(level)
        prior[c] = level @ noise
        level = level * (noise @ l_c)
        total = level.sum()
        evidence += np.log(total)
        level /= total
    return prior, evidence


def fit(
    n: np.ndarray,
    y: np.ndarray,
    share: np.ndarray,
    spread: np.ndarray,
    offset: np.ndarray | None = None,
) -> Posterior:
    """All arrays have one entry per period, oldest first. `offset` moves a period's rate
    (logit scale) for reasons that are known, such as a riskier mix of events."""
    offset = np.zeros(len(n)) if offset is None else offset
    grid = _grid(n, y, share)
    shares, w = _nodes(share, spread)
    rate = _sigmoid(grid[None, :] + offset[:, None])
    p = np.clip(shares[:, :, None] * rate[:, None, :], 1e-300, 1 - 1e-12)
    ll = y[:, None, None] * np.log(p) + (n - y)[:, None, None] * np.log1p(-p)
    peak = ll.max(axis=(1, 2), keepdims=True)
    joint = np.exp(ll - peak) * w[None, :, None]
    like = joint.sum(axis=1)
    noises = [(s, _kernel(grid, s)) for s in NOISES]
    best: tuple[float, float, float, np.ndarray] | None = None
    # Drift and noise: whichever predicted each period best from the ones before it.
    for drift in DRIFTS:
        k = _kernel(grid, drift)
        for noise, kn in noises:
            prior, evidence = _filter(like, k, kn)
            if best is None or evidence > best[0]:
                best = (evidence, drift, noise, prior)
    assert best is not None
    weight = joint * best[3][:, None, :]
    weight /= weight.sum(axis=(1, 2), keepdims=True)
    return Posterior(rate, shares, weight, best[1], best[2])


def final_counts(
    post: Posterior, n: np.ndarray, y: np.ndarray, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Draws x periods: labels so far plus those still to come."""
    out = np.empty((draws, len(n)))
    for c in range(len(n)):
        cdf = np.cumsum(post.weight[c].ravel())
        cell = np.minimum(np.searchsorted(cdf, rng.random(draws) * cdf[-1]), len(cdf) - 1)
        share = post.shares[c][cell // GRID]
        rate = post.rate[c][cell % GRID]
        late = np.clip(rate * (1 - share) / np.maximum(1 - rate * share, 1e-12), 0, 1)
        out[:, c] = y[c] + rng.binomial(int(n[c] - y[c]), late)
    return out
