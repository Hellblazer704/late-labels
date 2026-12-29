"""Alert on the corrected rate instead of the raw one.

python examples/alert.py payments.csv 0.025
"""

import sys

import latelabels as ll
from latelabels.backtest import last_complete

events = ll.read(sys.argv[1])
limit = float(sys.argv[2])
result = ll.calibrated(events, last_complete(events, 86400), ll.Settings("90d", "7d"))
newest = result.get("rate")[0]
print(f"so far {newest.raw:.2%}, will be {newest.estimate:.2%}, at least {newest.low:.2%}")
for warning in result.warnings:
    print("note:", warning)
sys.exit(1 if newest.low > limit else 0)  # only when even the low end is over the limit
