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
