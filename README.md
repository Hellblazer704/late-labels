# late-labels

**Last week's fraud rate looks great because the chargebacks haven't arrived yet. What will it be
once they have?**

![Conversion rate seen on day 30: labels so far, the estimate, and what it became](docs/ads.png)

A real run on Criteo's public ad data. On day 30 the newest day showed a 3.9% conversion rate. The
estimate was 8.5%. It ended at 8.6%.

```
pip install git+https://github.com/Hellblazer704/late-labels
late-labels demo payments.csv
late-labels report payments.csv --score score --threshold 0.4 --html report.html
```

## The problem

A fraud model scores a payment today. The chargeback that proves it wrong arrives weeks later. Until
then the payment counts as good, so on every dashboard the most recent weeks show too little fraud
and too low precision. Lending (charge-offs), ads (conversions) and support (reopened tickets) have
the same problem.

## Why it matters

The newest weeks are the ones people act on. If they always look good, a real rise in fraud is seen
late, and a new model or threshold seems better than it is. The usual fix is to look only at weeks
old enough to be final, which means running a 90-day-old dashboard.

## What it does

- Corrects **rate, precision and recall at your threshold**, per period and per segment.
- Gives each figure a range, widened by how the ranges did on your own past.
- `backtest` stands at past dates in your data and shows how far off every method was, including
  the simple ones, and how old a period must be before you can trust it.
- Warns when labels stop arriving on their usual schedule, or when a simpler method gives a clearly
  different answer.
- Never uses a label that had not arrived yet. A test scrambles everything after the date and checks
  that no figure changes.

## How it works

```mermaid
flowchart LR
  A[CSV or Parquet<br>event time, label time,<br>score, segment] --> B[Counts by period<br>and age]
  B --> C[Delay curve<br>chain ladder, plus how much<br>single periods differ]
  B --> D[Rate that drifts<br>from period to period]
  C --> D
  D --> E[Final counts, as draws<br>flagged and not flagged]
  E --> F[Rate, precision, recall<br>with ranges]
  G[Same method at<br>past dates] --> F
  F --> H[Terminal, HTML, JSON,<br>HTTP and Prometheus]
```

1. **Delay curve.** For periods that were once as young as this one: what share of their labels had
   arrived? This is the chain ladder that insurers use for late claims.
2. **Drifting rate.** With few labels in, dividing by that share is wild: 2 labels at 1% complete
   "means" 200. So the final rate is modelled as a level that drifts from period to period. Early on
   the estimate stays near recent periods, and it moves to the data as labels arrive.
3. **Flagged and unflagged events apart**, because high scores are often disputed sooner. Precision
   and recall come from the two together.

The maths is in [docs/design.md](docs/design.md). What went wrong on the way is in
[docs/write-up.md](docs/write-up.md).

**Built with** Python, NumPy and pandas. Optional: PyTorch (a delay model that uses the score),
FastAPI (the service).

## Usage

One row per scored event. The label column holds **when the positive label arrived**, not when the
fraud happened, and is blank if none has.

| event_time | label_time | score | segment |
|---|---|---|---|
| 2026-01-03T10:02:11 | 2026-01-29T08:00:00 | 0.91 | card |
| 2026-01-03T10:02:15 | | 0.04 | wallet |

```
late-labels report payments.csv --score score --threshold 0.4 --segment segment
late-labels report payments.csv --as-of 2025-11-01        # what would it have said then?
late-labels backtest payments.csv --score score --threshold 0.4
late-labels serve payments.csv --score score --threshold 0.4
```

`--horizon` (90d) is how late a label may be and still count. `--period` (7d) is one row. Use whole
weeks if labels are processed on weekdays only.

```
RATE
period from         so far  will be  80% range         arrived
2026-01-25          0.057%    2.04%  1.76% to 2.31%         3%
2026-01-18           0.33%    1.93%  1.73% to 2.16%        22%
2026-01-11           0.95%    2.14%  1.95% to 2.32%        44%
```

From Python:

```python
import latelabels as ll

events = ll.read("payments.csv", score="score")
result = ll.calibrated(events, as_of=1769904000, settings=ll.Settings("90d", "7d", threshold=0.4))
for row in result.get("precision")[:4]:
    print(row.raw, row.estimate, row.low, row.high)
```

The service (`pip install "late-labels[serve] @ git+https://github.com/Hellblazer704/late-labels"`)
reads the file again when it changes:

| Path | Returns |
|---|---|
| `/` | the HTML report |
| `/estimate?segment=card` | JSON |
| `/metrics` | Prometheus gauges for each unfinished period |
| `/health` | 503 if the newest file could not be used; the last good answer stays up |

It listens on 127.0.0.1 and has no login. Put it behind your own proxy.

## Results on real data

**None of this is payment fraud.** We found no public fraud data that records when each label arrived.
We used three public datasets with real delays, stood at 16 or 17 past dates in each, and compared
with what finally arrived. The method was chosen on other data (loans up to 2017, city requests of
2023) and frozen before these were scored. The scoring exposed a numerical fault. We fixed it and
scored again, and the table shows the second run. No average of the default method moved by more than
0.07 points.

Mean miss (worst miss) in percentage points, for periods in the **first half** of the horizon:

| Kept-aside data | Metric | Labels so far | Last finished period | Chain ladder | Simple blend | **late-labels** | 80% range held |
|---|---|---|---|---|---|---|---|
| Ads, 5.4M clicks | rate | 3.05 (4.87) | 0.30 (0.85) | 0.20 (0.66) | 0.18 (0.68) | **0.18 (0.58)** | 82% |
| | precision | 12.50 (20.93) | 1.36 (4.15) | 0.95 (4.11) | 0.69 (2.20) | **0.63 (2.46)** | 85% |
| | recall | 5.62 (11.05) | 1.85 (6.34) | **0.63 (2.09)** | 0.81 (2.15) | 0.66 (2.38) | 79% |
| City requests 2020, 1.5M | rate | 22.29 (44.75) | 0.61 (3.24) | 1.54 (6.88) | 1.16 (4.66) | **0.33 (0.89)** | 97% |
| | precision | 3.49 (41.17) | 0.32 (1.85) | 0.58 (10.73) | 0.45 (6.68) | **0.22 (1.30)** | 91% |
| | recall | 4.87 (12.08) | 0.14 (0.71) | 0.34 (2.33) | 0.25 (1.47) | **0.06 (0.23)** | 91% |
| Loans from 2018 | rate | 2.12 (10.19) | 0.82 (9.01) | 1.91 (38.46) | **0.73 (8.55)** | 1.19 (8.00) | **53%** |
| | precision | 14.33 (46.89) | 11.22 (40.95) | 12.21 (94.77) | **8.52 (34.09)** | 11.11 (38.59) | **32%** |
| | recall | 23.28 (76.67) | 27.47 (61.97) | 22.53 (76.67) | 20.60 (58.67) | **19.26 (43.41)** | **52%** |

The chain ladder gives no answer while nothing has arrived. On loans that is 131 of its cases, and
they are left out of its average. The dates overlap, so cases are not independent. Tables for the
second half of the horizon and for the PyTorch methods, which were no better overall, come from
`bench/tables.py`; every single comparison is in `bench/results/`.

### Where it fails

![Loan charge-off rate seen in March 2022: the estimate stays far below what it became](docs/loans.png)

It went wrong twice, in opposite directions.

**Too high in 2019.** At the four dates in 2019 before the payment relief, all 21 estimates for young
loans were too high: 3.2% on average against 2.0% in the end. The mean miss was 1.24 points, against
0.19 for the simple blend, and the range held 2 of 21 times. Early charge-offs were running ahead of the
usual pace, and the tool read that as a higher loss rate. The relief that came later may also have
lowered some of those final figures.

**Too low from 2020.** In 2020 and 2021 the US government [made payments on these loans](https://www.sba.gov/funding-programs/loans/covid-19-relief-options/sba-debt-relief),
and few were charged off. The tool took that for a lower loss rate. Losses then rose far past
anything in its history. The simple blend, which trusts recent labels less, was better in both stretches,
and our ranges were much too narrow.

Part of this is a limit of the data. **Fewer labels can mean less fraud or slower labels, more can
mean more fraud or faster labels, and label times alone cannot tell you which.** After seeing this we added a warning for when
the two methods disagree clearly. It changes no estimate. It fires on 11 of the 17 loan dates and on
none of the 33 others. It is a reason to check the label feed, not to switch method.

**If your label feed was paused,** recent figures will be far too low. The tool says so when nothing at
all has arrived for an unusual time, and names the date to use with `--as-of`: the day the feed stopped.

**Speed:** 0.64 s for one estimate on 5.4 million events and 5.7 s with the ranges checked against
the past (median of 5; 4 virtual cores of an Intel Xeon at 2.1 GHz, 16 GB, Python 3.12, NumPy 2.6).

Reproduce with [bench/README.md](bench/README.md). The data is downloaded, not included.

## Other tools

- [NannyML](https://github.com/NannyML/nannyml) estimates performance with no labels, from the
  model's own calibrated scores. Use it when labels never come. This tool uses the labels that have
  come, so it does not need calibrated scores.
- Insurance and epidemic nowcasting packages, such as
  [baselinenowcast](https://cran.r-project.org/package=baselinenowcast), solve the same delay problem
  for counts. We borrow their core idea. They do not give precision and recall at a threshold.
- The simple blend is the Bornhuetter-Ferguson method, also from insurance.

## Known limits

- It cannot see fraud that is never reported, or payments your model blocked: those get no label.
  Recall means recall among accepted payments whose label arrives within the horizon.
- One label time per event. Labels that are later withdrawn, such as won disputes, are not modelled.
- It needs events older than the horizon and at least 20 labels among them.
- It is slow to notice a changed delay. In a simulation where delays doubled, the warning took 7 to
  9 weeks.
- Ranges assume the future is like the past. The loans show what happens when it is not.

## Trade-offs

- A grid instead of a sampler: exact, repeatable and fast, but only one drifting level per group.
- Whole periods instead of single days: weekday patterns cancel out, but a period's first days are
  not used earlier.
- The default needs no PyTorch, because the neural model did not earn its place in the tests.

## Later

Withdrawn labels, a feed-pause switch that ignores chosen dates, SQL input.

## Tests

```
pip install -e ".[dev]"
pytest                     # the PyTorch tests are skipped if it is not installed
```

They check counts against counting by hand, a worked chain-ladder example, that the future never
leaks in, ranges on made-up data with a known truth, the command line, the page and the service.

MIT licence. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
