# AMS-MCP-DEV: measure the real admission surface before a learned filter

## Protocol (fixed before the run)

Question: does the permissive text-entry baseline in #212 match what an OAuth
assistant can actually store via `remember`? If not, would applying the text
gate as-is silently drop concise evidence supplied with explicit work metadata?

Compare the same invented Spanish statements submitted to the actual local
HTTP/OAuth MCP entry point, with and without explicit metadata. Use separate
accounts to avoid deduplication between arms. A different OAuth client for
each account must reopen accepted IDs, with the original statement preserved
explicitly or as the suffix of the documented project prefix. Do not equate
agent-supplied metadata with a human instruction to save.

Use four deliberately short task-relevant facts, one normal statement, two
acknowledgements, a pure question, a forget request, and one existing synthetic
secret fixture. The gold status is assigned in the fixture before the tool call.
An accepted acknowledgement counts as noise, not evidence that the policy is
better. No personal data, external services, models, production writes, changes
to safety rules, or use of a sealed benchmark.

Decision rule: any necessary fact accepted with metadata but refused without
it falsifies using the existing bare-text gate unmodified as a replacement for
the work route. A safeguard accepted, accepted ID not reopenable, or missing
expected refusals invalidates the run. The follow-up is to compare retrieval
under the same budget with originals retained and selective promotion, not
throw away originals. If both routes behave identically on necessary facts,
prioritize a broader study with rare evidence and long delays instead. This is
a boundary test, not a population estimate or independent AMS CONFIRM.

Run:
```sh
python -m pytest -q tests/test_remote_ams_entrypoints_v3.py
```

## Results (15 December)

Local HTTP/OAuth test on base `f0bbde33`: independent readers reopened
all IDs reported by the writers. The bare route kept 1/5 necessary facts and
0/2 acknowledgements; with metadata the work route kept 5/5 necessary facts
and 2/2 acknowledgements. Both refused all three safeguards (question, forget
request, and synthetic secret). This small, intentionally contrasting fixture
falsifies transferring the bare-text gate unmodified, not adaptive selection
in general.

Replayed #212 on its original three DEV seeds as a separate check: permissive
kept 1,005/1,005 required items and 398/398 complete task evidence sets;
adaptive shadow 768/1,005 and 216/398 (34.0% fewer stored bytes); retained-only
702/1,005 and 180/398; count-matched random 744/1,005 and 200/398. The shadow
arm falls well short of the proposed 99% evidence retention threshold; the
volume reduction is not a pass. These are DEV fixtures, not a held-out result,
and task evidence coverage is not measured user task success.
