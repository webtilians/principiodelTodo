# AMS DEV: reclaiming unused write bytes without claiming semantic value

Compare closed, authorized shadow batches with identical wire budgets and hybrid TOP 4.
Use existing Strava/Apple and Python 3.12 public-document paraphrase banks, their
existing questions and eight permutations, at 60% and 80% of original UTF-8 bytes.
Test with and without injected exact replays. All finite arms see the same stable
event/source/body identity; repeats are removed before comparison, preserving order of
first occurrence and never coalescing distinct origins. Save-all here means all unique
events, an over-budget evidence ceiling. No real writes are dropped.

Compare FIFO that uses only a recent contiguous suffix; recent-fit that can skip
a nonfitting record and keep earlier ones; and exact maximum record count at the
same capacity, breaking ties in favor of a lexicographically newer selection.
No method receives the later queries. Count measured retained/recovered evidence,
complete queries, used wire bytes and target-label gains/losses before retrieval,
not only bytes filled or number of events. Require a net retrieval gain in both
no-replay corpora at both capacities with zero target-label losses versus FIFO,
otherwise do not promote. For contaminated identity none of these methods should
ever be read as authorizing production deduplication. No SQLite size/online latency
or production classifier claim. Reused development banks, not independent holdout.
