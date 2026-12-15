# MAM DEV2-R: 72 paired synthetic scenarios

## Protocol fixed before execution

Use seed 20261215, six strata of twelve: sparse update; crowded update;
future-effective update; update received after cutoff; unauthorized update;
two competing visible successors. Cases write new UUIDs and vary value words,
timestamps, counts and order of synthetic records. Gold is determined by the
scenario before retrieval. Both dates are compared independently. Do not edit
the protocol to tune after the run. This is a generated development matrix,
not the independently authored DEV2 or CONFIRM set.

Compare three routes with real SQLite/hash hybrid ranking. Same initial
three hits, one optional second ranking of five and at most two cited sources.
Use (1) anchor text, (2) stronger anchor-text query augmented with Spanish
revision/action words, and (3) explicit link ID. Every route uses the same
grants, dates, verification and output limits; record actual query calls.
This is a matched search count and result cap, not matched wall-clock time or
token cost. The arm is deliberately restricted to rule-parsable source records.

Report correct visible values or abstentions, wins and losses relative to
the stronger text arm, unsafe selections and false certainty separately.
Report scores by stratum. Do not promote if any out-of-scope, unauthorized
or future source is selected, if any response certifies coverage, or if the
linked arm loses to augmented text in a stratum. Even a pass is eligibility
for a separate evaluation, never a deployment. No H/J, model, personal data,
external APIs, reserved test set, merge, or product changes.

Run: `PYTHONPATH=src:. python -m observatory.mam_dev2_matrix`.

## Results and fix on the same development matrix

The first run gave 65/72 for explicit IDs and 49/72 for each text route, at
121 ranking calls per arm. All routes nevertheless selected a future or
not-yet-known candidate on 11 scenarios (5 future, 6 late): the selective
clock check applied only to reverse expansion, not initial admission. These
IDs were selected internally in the research adapter, not emitted as
certified values. The as-of gate failed.

Apply the same clock check to the initial selection of every guarded arm, then
replay the exact 72 scenarios (not a fresh or independent trial). Results:
65/72 vs 49/72 for each text route, 132 ranking calls per arm, 16 paired wins
and zero losses vs augmented text. No inadmissible selections or false
certificates after the fix. In competing revisions the linked arm still
abstained correctly in only 5/12 cases vs 1/12 for each text alternative.
Do not promote a single answer in competing histories based on this matrix;
prefer investigating when the two tentative results block the conflict check.
115 focused tests passed locally. No language model or latency run.

## Conflict addendum: candidate slots are not a conflict receipt

Protocol before execution. The initial matrix left seven rival cases
unrecognized. Check whether a full pair (anchor + apparently valid successor)
is skipping the last bounded lookup. Add an opt-in diagnostic: with that pair,
make at most one existing five-hit follow-up keyed by the same anchor ID.
If there is another eligible successor of the same original, whose action or
value differs, return insufficient and show no winner. Do not remove the
limit of two displayed sources or rely on text resemblance. Scope, active
original, exact link and both time cutoffs must still hold. Same-value duplicate
and future, purged or out-of-scope sibling must not block a valid pair.
No claim of exhaustive coverage. The legacy arm remains unchanged.

Replay the frozen 72 cases from seed 20261215 and use a second fixed seed
20261216 before any tuning on it. It is new generated worlds, same generator,
not independent authorship or CONFIRM. Report conflicts, losses outside
competition, unsafe selections and search calls separately. No claim of
equal cost against the old arm if the new check uses more operations.

Measured on seed 20261215: explicit-link rival abstention improved from 5/12
to 12/12, total 65/72 to 72/72. On the second seed 20261216 it improved
from 4/12 to 12/12, total 64/72 to 72/72. Zero selected inadmissible
sources, false certificates, budget violations or losses outside competition.
Total explicit-ID ranking calls increased 132 → 144 and 131 → 144 respectively,
about 9–10% more calls, never more than two per query. The budget guard
caught an intermediate prototype repeating a lookup after filling a slot;
the final variant only probes a pair already full on the initial ranking.
With the opt-in check, augmented text scored 56/72 and 59/72 at 144 calls per seed,
the same ranking count as the link arm, not proof of equal compute or latency. Four new boundary controls
kept a valid pair when the apparent rival had the same value, was future,
outside scope or purged. 120 focused tests passed. These are annotated by
construction and share one generator; independent and real workloads remain
unproven.
