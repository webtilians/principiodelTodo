# B100 R2-E.2 | Independent review before batch comparison

Base 5e06a99, first request only, same packets as run 49830910557.
No new model outputs or labels are assumed. CI rebuilds and checks the packets
against pinned hashes and exercises the planner interface with empty mock answers.
It does not score this simulation.

## Independent readers

Give each reader only the three JSON packets from the blind-review-packets artifact.
No history, source links, earlier selections or other reader's labels. Both use the
embedded rubric verbatim. Save ordered arrays of [turn,start,end,label,superseded,reason]
to reviews/0054-A.json etc. Use A and B per case. Superseded is boolean. Use
original Python character offsets, even for mixed spans. Do not label separators
outside supplied spans. Record reviewer provenance separately.

## Label lock

Run `python -m scripts.bemula100_r2e2 freeze review reviews lock.json`.
Record the printed hash before seeing any scores. Align split boundaries by union.
Differences in label or supersession remain UNCERTAIN. Count disputed original
spans separately. Retain both reviews. Report unresolved coverage alongside errors.
Never use favorable model outputs to break ties. Compare the same locked intervals
across arms. Neither these profiles nor their anchors are unseen confirmation.

## Replays and prospective runs

Restore run 49822207859 paired-4, paired-7 and paired-8 to frozen/4, frozen/7 and
frozen/8 respectively. Verify their hashes with
`python -m scripts.bemula100_r2e2 audit review lock.json frozen HASH`.
A REMOVE interval partially left counts as a miss, any KEEP overlap as damage.
Exclude UNCERTAIN intervals from both. Report paired per-trial counts.

Run `python -m scripts.bemula100_r2e2_batches review dryrun` without API access.
Only after locking labels, explicit --live lock.json HASH uses the existing provider.
Keep output directories distinct. 125 planned calls, 30 plans, sizes 40 and 20
alternating first position across five trials per case. Same model, policy,
temperature, clause IDs and source order. No judge model or Lite requests.
Follow the acceptance rule in B100_R2E_PROTOCOL.md. An interrupted run is incomplete.
