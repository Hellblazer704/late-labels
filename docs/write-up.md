# Your newest fraud numbers are always wrong in the same direction

Chargebacks take weeks. Until one arrives, a fraudulent payment is counted as a good one. So the
newest weeks always show less fraud, and lower precision, than they will end up with.

Insurers solved the counting half of this long ago. If past weeks had 22% of their claims at this
age, divide by 0.22. This project applies that to the figures a model owner reads, and checks it on
public data with real delays. Three things were less obvious than expected.

## Dividing is the wrong move when it matters most

At 1% complete, two labels become 200 and zero labels become nothing. On loans the chain ladder's
worst miss was 38 percentage points for a rate that is normally 2%. "Same as last month" is dull and
much safer. Then, as labels arrive, it becomes the worse choice.

So the rate is treated as a level that drifts, seen through incomplete labels. How far to trust the
data is not a setting: it follows from how much past weeks drifted and how much their delays varied.
On 2020 city requests this cut the mean miss for young weeks to 0.33 points, against 1.54 for the
chain ladder and 0.61 for the last finished week. On ads it only matched the old Bornhuetter-Ferguson
blend for the rate (0.18 each).

## Weekdays ruined the first version

It measured delay in days. On city requests the newest week came out 6.5 points too high, every time,
with a confident range. All the test dates were Saturdays. The newest days in the data were always
Thursday and Friday, and what is opened then waits for the weekend. The curve averaged over all
weekdays.

The fix removed code. Compare whole weeks at the same point of their life, and each weekday is
compared with itself. With that, and with room for delays to
vary between weeks, the mean miss for the newest week fell from 6.5 points to 0.8 on that data.

## The failure worth knowing about

Everything was chosen on older data, frozen, and then scored once on data kept aside. Two of the three
sets went well. On US small-business loans it did badly: 80% ranges held for the rate about half the
time.

It was wrong in both directions. At four dates in 2019, all 21 estimates for young loans came out too
high, 3.2% on average against 2.0% in the end, because charge-offs were arriving ahead of the usual
pace. The relief described next may have lowered some of those final figures too.

Then, in 2020 and 2021, the government made payments on those loans. Charge-offs nearly stopped, and the tool read
that as a safer book. In March 2022 it put the newest quarter at 0.7%. It ended at 3.7%.

No cleverer curve fixes this. If half as many chargebacks arrive this month, there may be half as much
fraud, or the processor may have a backlog. The label times look the same. A method has to lean one way,
ours leans towards "the rate fell", and the simple blend leans towards "nothing changed". On the loans
the blend was better in both stretches.

So the tool now computes both and says when they disagree clearly, because someone who can call the
payments team can settle in a minute what the data cannot. That warning was added after seeing the
result. It was tuned on the development data, and it fires on 11 of 17 loan dates and none of the 33
others.

## The neural network did not earn its place

A PyTorch model that learns delay from the score was meant to be the main method. On the kept-aside
data it was better in some rows, such as young loans, and worse in others: 0.30 against 0.18 on the ads
rate. Overall there was no case for making everyone install PyTorch. It stays as an option.

## What scoring once also found

One optional method was wildly wrong on one dataset, by up to 26 points. The cause was a numerical
fault: with tens of thousands of events a week, a sudden change put all the probability between grid points
and the sums became zero. The fix is one line. It changed the default method's city figures by less than 0.01
points, its loan figures by up to 1.1 points in single cases, and none of its averages by more than
0.07. The tables show the results after the fix; the first scoring is in the git history.

## Try it on your own past

`late-labels backtest` stands at past dates in your data and shows every method's misses, including
the dull ones. If a dull one wins, use it.
