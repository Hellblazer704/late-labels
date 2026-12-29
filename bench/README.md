# Evaluation

Nothing here is payment fraud: no public fraud dataset we found records when each label arrived.
These datasets have real, recorded delays instead. They are downloaded when you run the scripts
and are not in this repository.

| Name | Rows used | Late label | Counts for | Row | Source and licence |
|---|---|---|---|---|---|
| loans | US small-business (SBA 7(a)) loans approved since October 2009 | charge-off | 1,080 days | 90 days | Hugging Face `thedauns/sba-loans-2010-2026`; US government records; the mirror states no licence |
| requests | Los Angeles 311 requests | request closed | 28 days | 7 days | Hugging Face `edwinjue/311-data-2020`, `-2023`; city open data; the mirror says GPL-3.0 |
| ads | clicks in the Criteo attribution dataset | conversion | 7 days | 1 day | Hugging Face `criteo/criteo-attribution-dataset`; CC BY-NC-SA 4.0 |

## Plan, written before the kept-aside data was scored

- Development data: loans approved up to 2017, requests of 2023. Every choice was made on these.
- Kept aside: loans approved from 2018, requests of 2020, all of ads. Scored once, with the method
  frozen in the commit that adds this file.
- The default method is `level`. It had the lowest mean miss, or was within a few hundredths of a
  point of it, in 11 of 12 development groups. The exception was recall on young loans, where
  carrying the last finished figure forward was better (6.4 against 7.0 points).
- The PyTorch methods did not clearly beat it, so they are optional.
- Reported for every method: mean and worst miss in percentage points, and how often the 80% range
  held the final figure. "Young" means the first half of the horizon.
- The dates overlap, so the cases are not independent.

```
python bench/evaluate.py dev data
python bench/evaluate.py heldout data
python bench/tables.py loans-heldout requests-2020 ads
```
