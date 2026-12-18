# DEV #377: the exact S6 token cap can fit a verified change note
The hash-checked published S6 CSV gives 117 unsuccessful H cases of 150 cancel/reprioritize cases at 512 records and 50% density. In 42 H included a link to the answer but no link to another record, and the exact override was absent from the whole packet in all 42 (25 cancellation, 17 reprioritization). The literal action was nevertheless already right in 40. H and W agree on all checked columns in these 150. This identifies an evidence gap, not 42 recoverable cases or a cache error.

On the frozen **new** 24-case bank at the exact 2,000 GPT-2 token cap, with 512 records and precomputed candidate order:
- Unchanged order and field diversity: 16/24 complete; scoped reserve: 24/24.
- The eight gains are previously absent verified change notes; the access detail is kept in all 24. Twelve note priorities in total, four of which already had the note. No promotion on the twelve wrong-field, unverified/future or tied controls. Those controls test preservation and nonpromotion, not an actual model choosing the right action.
- The reserve displaced 38 original packet entries across the bank, none labeled as necessary in this bank; the diverse control displaced zero. Exact recount peaks: 1,998/1,998/2,000. Fast equals full-recount; replay in reversed arrival order produced identical results.

DEV packer gate passes. Not evidence of improvement on the 42 published H cases, no live H/W semantic ranker, no override extraction, no model answer, no deployment. Best next control: multiple equally valid notes plus competing useful facts near the actual boundary; neither a clean positive nor a re-run of S6.

Reproduction from this directory with Python and tokenizers 0.21.4:
1. Fetch csv and observatory/s5_arms.py from GitHub commit 53bd783e19080f0b213d62b681fcfe8171c54fe0 and HF GPT-2 tokenizer.json from 607a30d783dfa663caf39e06633721c8d4cfcd7e. Scripts require exact blobs/digest.
2. Run `sha256sum -c frozen.sha256`, `python audit_published.py S6.pinned.csv | cmp - audit.json`, and `python experiment.py s5_arms.pinned.py tokenizer.json > result.json; sha256sum -c replay.sha256`.
