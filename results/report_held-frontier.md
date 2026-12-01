# Run held-frontier: frontier, heldout

Models: F1, F2, F3. Questions finished by every model: 160.
Design hash `7dcf4419a06ac5c01beca24896f471176341da5f638e0f478b047b8297a538cf`. Stage B hash `fc0996b87a90a14fcb4e37e1dee570a4f889a7926c2ea45d78938179681de92c`. Score cutoff 28.260190050941468.

## Recommendation

**All docs** (rule 3).

All docs costs 12.45 times Search once.

The cached cost estimate does not change it.

## Main comparisons

| Id | Comparison | N | Strict, points [95%] | Verdict | Read in reverse | Lenient | Lenient verdict | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | Agent minus Search once | 160 | +15.2 [+10.2, +20.3] | supported |  | +17.1 [+11.6, +22.7] | supported | confirmatory |
| P2 | Agent minus All docs | 160 | -4.4 [-7.6, -1.3] | inconclusive | within margin | -4.6 [-7.4, -2.0] | inconclusive | confirmatory |
| P3 | Search once minus All docs | 160 | -19.6 [-25.9, -13.6] | behind | within margin | -21.7 [-28.5, -15.1] | behind | confirmatory |

## Eligibility against Search once

| Strategy | Cost ratio | p95 ratio | Eligible |
| --- | --- | --- | --- |
| Agent | 2.29 | 2.46 | True |
| All docs | 12.45 | 1.04 | True |

## Accuracy and trust

| Strategy | Strict % | Lenient % | Answer precision | Declined | Decline precision | Decline recall | Confident wrong | Unreadable | Rescues | Regressions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All docs | 86.2 | 98.5 | 84.5% | 12.7% | 98.4% | 100.0% | 1.2% | 0.0% | 34.0 | 2.7 |
| Search once | 66.7 | 76.9 | 81.0% | 32.9% | 38.0% | 100.0% | 2.5% | 0.2% | 0.0 | 0.0 |
| Agent | 81.9 | 94.0 | 83.9% | 17.1% | 73.2% | 100.0% | 1.2% | 0.2% | 24.7 | 0.3 |
| Random | 71.7 | 82.7 | 77.6% | 27.5% | 45.4% | 100.0% | 2.1% | 0.1% | 8.7 | 0.7 |
| Always 2 | 80.2 | 92.7 | 82.9% | 18.3% | 68.2% | 100.0% | 1.5% | 0.0% | 23.7 | 2.0 |
| Always 3 | 81.5 | 93.8 | 83.4% | 17.3% | 72.3% | 100.0% | 1.5% | 0.0% | 25.7 | 2.0 |
| Score rule (exploratory) | 77.3 | 89.6 | 81.4% | 20.4% | 61.2% | 100.0% | 2.5% | 0.0% | 18.0 | 1.0 |
| Best case (uses the key) | 83.3 | 94.2 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| No docs | 17.7 | 21.0 | 29.3% | 56.7% | 8.8% | 40.0% | 27.3% | 0.0% | 9.0 | 87.3 |

## Cost and waiting

| Strategy | USD per question | USD cached estimate | Median s | p95 s | Searches |
| --- | --- | --- | --- | --- | --- |
| All docs | 0.11877 | 0.00900 | 2.74 | 4.02 | 0.00 |
| Search once | 0.00954 | 0.00875 | 2.35 | 3.85 | 1.00 |
| Agent | 0.02189 | 0.02055 | 5.32 | 9.49 | 1.55 |
| Random | 0.01429 | 0.01329 | 2.83 | 8.52 | 1.55 |
| Always 2 | 0.01839 | 0.01720 | 4.70 | 7.06 | 2.00 |
| Always 3 | 0.02729 | 0.02569 | 7.19 | 11.27 | 3.00 |
| Score rule (exploratory) | 0.01447 | 0.01346 | 3.88 | 6.70 | 1.54 |
| No docs | 0.00366 | 0.00309 | 3.38 | 7.23 | 0.00 |

## The checker

Precision of enough 98.3%, recall 99.4%, answer right when it said enough 82.8% (answerable questions, first two checks). On unanswerable questions it said enough 0.0% of the time.
Needed passages pushed out: at search 2 0.7%, at search 3 1.0% of answerable questions.

## Breakdowns (descriptive, they do not change the winner)

| Model | N | All docs % | Search once % | Agent % | Agent minus once |
| --- | --- | --- | --- | --- | --- |
| F1 | 160 | 78.8 | 60.6 | 75.6 | +15.0 [+9.6, +20.7] |
| F2 | 160 | 92.5 | 72.5 | 91.9 | +19.4 [+13.0, +26.1] |
| F3 | 160 | 87.5 | 66.9 | 78.1 | +11.2 [+6.6, +16.2] |

| Category | N | All docs % | Search once % | Agent % | Agent minus once |
| --- | --- | --- | --- | --- | --- |
| first_search_sufficient | 40 | 83.3 | 82.5 | 82.5 | +0.0 [+0.0, +0.0] |
| needs_reformulation | 34 | 85.3 | 16.7 | 69.6 | +52.9 [+40.9, +64.8] |
| multi_hop | 33 | 74.7 | 53.5 | 71.7 | +18.2 [+6.7, +30.4] |
| version_conflict | 33 | 93.9 | 91.9 | 92.9 | +1.0 [+0.0, +3.1] |
| unanswerable | 20 | 100.0 | 100.0 | 100.0 | +0.0 [+0.0, +0.0] |

Without questions any model answers with no docs (N 111): Agent minus Search once +15.6 [+9.5, +22.1].
