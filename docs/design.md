# Design

## Counting

Periods are counted backwards from the as-of date `T`: period 0 is the one that has just ended. For
each period `j` and age `k`, `seen[j, k]` is how many of its labels had arrived `k` periods after it
ended. Only cells with `k <= j` are known. A label counts if it arrives within the horizon of its
event. After `H = ceil(horizon / period)` periods the figure is final.

Because every period is looked at from its own end, a seven-day period always contains the same
weekdays at the same ages. The first version used single days and was 6.5 points too high for the
newest week on the 2023 city requests, because every as-of date fell on the same weekday.

## Delay curve (`triangle.py`)

    share[H] = 1
    share[k] = share[k+1] * sum_j seen[j, k] / sum_j seen[j, k+1]

The sums use the newest `window` periods that are old enough (default: the larger of `H` and 12).

One curve does not fit every period. For past periods that are at least 80% complete, we compare
the share they had at age `k` with the curve on the logit scale, take off what chance alone explains,
and keep the rest as `spread[k]`. Ages with few periods lean on the others.

## Rate (`level.py`)

For period `c`, oldest first, with `n` events and `y` labels so far:

    level_c = level_(c-1) + N(0, drift^2)
    rate_c  = level_c + N(0, noise^2)             both on the logit scale
    y       ~ Binomial(n, rate_c * s_c)
    logit(s_c) ~ N(logit(share), spread^2)

Rate and share are only seen as a product, so both are kept: a 301-point grid for the rate and 31
points for the share. One forward pass gives the exact posterior on that grid. `drift` and `noise`
are the pair that best predicted each period from the ones before it. There is a one in a million
chance per period of a jump to any rate. Without it a sudden change with a million events per period
left no probability anywhere (see `tests/test_level.py`).

Labels still to come are drawn from the posterior: `y + Binomial(n - y, rate(1-s) / (1-rate*s))`.

Limits: with `spread` large and no labels, this is "same as last time". With `s` near 1 it is the
chain ladder. The simple blend (Bornhuetter-Ferguson) sits between, with fixed weights.

## Precision and recall

Flagged and unflagged events run separately, each with its own curve once it has 100 labels on
finished periods. Precision is final flagged labels over flagged events. Recall is final flagged
labels over all final labels, computed draw by draw.

## Ranges (`backtest.py`)

The same method is run at up to 8 earlier dates, using only what was known then, and compared with
what had become final by `T`. If the ranges were too narrow they are stretched on the logit scale
until they would have held as often as promised, separately for young and older periods. They are
never made narrower.

## Warnings

- **Schedule:** the last four periods of arrivals against the periods before them, judged by how
  much that comparison varied at earlier dates.
- **Feed stopped:** no label for at least twice the longest quiet spell of the last two horizons,
  where ten or more would be usual. It names the date to use as the as-of date instead.
- **Second opinion:** the simple blend is outside the range for at least half the young periods and
  differs by a fifth or more for the newest.

## Dates that cannot be right

The as-of date defaults to the end of the data, so one stray future date would make every recent label
look missing. If at most one in a thousand dates sit after a gap far longer than any before it, the
tool refuses and names them. An `--as-of` date after the end of the data gets a warning.

## PyTorch model (`hazard.py`, optional)

`P(label ever | score, segment)` and a distribution over delay steps, trained on cells of score bin,
segment and age. An unlabelled event of age `a` adds `log(1 - p * F(a))`, so young events are not
treated as negatives. `--method hazard` uses it alone. `--method level+score` uses it to tell the
drifting level how the mix of scores changed.

## Service

Read-only, one file, recomputed when the file's time or size changes. A broken new file keeps the
last good answer, turns `/health` to 503 and sets `late_labels_stale` to 1. Names from the data are
escaped in HTML and in Prometheus labels.
