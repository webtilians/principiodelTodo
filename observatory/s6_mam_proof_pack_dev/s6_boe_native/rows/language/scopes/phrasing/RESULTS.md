# DEV #377: province punctuation, dates and exclusions

| Case group | Exact 771cf0e | Conservative wrapper | Wrong citations before → after |
|---|---:|---:|---:|
| Comma-qualified province | 5/8 | 8/8 | 3 → 0 |
| Edition vs publication wording | 1/8 | 8/8 | 3 → 0 |
| Explicit exclusions | 1/8 | 3/8 | 5 → 0 |
| Total new cases | 7/24 | 19/24 | 11 → 0 |

All 68 inherited queries produce unchanged correct/incorrect outcomes.
The wrapper gives the valid supported row in 9 of 14 positive new cases;
it abstains on five genuine requests, all involving an exclusion. It fails
the frozen 90% positive-coverage gate and should not be promoted. A negative
clause such as “no la Tesorería” can complete, rather than invalidate, the
request. The next comparison needs to separate excluded and selected fields,
including reversals, with no silent fallback to the other edition.

Replay after fetching both parent sources: `sha256sum -c frozen.sha256 &&
python audit.py`. Same 680-byte cap. No legal inference, new corpus,
transcript analysis, S6 ranking, or deployment.
