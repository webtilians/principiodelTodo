# MAM-S1.7A | Who should decide?

[Plan](MAM_S17A_PROTOCOL.md) · [Archived replay](https://github.com/webtilians/principiodelTodo/actions/runs/50119899265)
· code 605c5b1. 23 tests passed. SHA-256 verified all S1.6 response
archives and the original preflight reproduced the S1.5 baseline.
The original S1.6 result remains rejected. This retrospective comparison
only qualifies the hybrid for new testing.

## Common structured panel

336/336 selections retained across the unchanged structured path.
Compare the remaining 90 states on the same recorded inputs, using the
original model IDs where applicable. No inference calls were issued.

| Decision path | Original 60 | Probe 30 | Combined /426 | Prior wins lost | Invalid | Wrong links | Withdrawal misses | Collateral damage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1.6 strict |56|26|418|0|8|0|6|0|
| Unique candidate alone |36|24|396|30|0|30|0|30|
| Code binds literal for model ID |58|30|424|0|2|0|0|0|
| Same with explicit pending on empty set |60|30|426|0|0|0|0|0|

Only the last arm passed this **offline** gate. It would have bypassed
12/60 and 12/30 decision calls (24/90, 26.7%). Of these, 18 were first
turns in which the S1.6 candidate builder always returns empty by design.
The remaining six were negative clues. This does not measure token, latency
or monetary savings. Initial event extraction still requires a model.
A first message can contain clear evidence in real use. Do not generalize
the first-turn shortcut to all conversations.

## Decision boundary

1. Code controls account permissions, source versions, eligible turns,
   exact spans and ID generation. Bind accepted evidence using the turn,
   start, end and literal slice. Reject invalid selections. Veto contradictory
   evidence or stale references before a write.
2. With no admissible evidence, keep the detail pending in these ambiguous
   initial states. In a general reader, distinguish absent evidence from
   explicit retraction and unrelated updates. Never automatically clear an
   existing association just because the latest turn lacks a clue.
3. With eligible candidates, the model judges whether the utterance
   actually asserts, negates, corrects or merely mentions the relation.
   Request a constrained selection or abstention. Code verifies and records
   the source. Never ask the model to transcribe IDs or offsets unnecessarily.
4. Ledger propagation, preservation of independent facts and replay are
   deterministic. Withdrawal here is simulated, not physical erasure.

The literal-only control lost 12 unrelated mentions and 18 unresolved
conflicts. A unique mention does not establish a relationship. Existing
S1.6 checks include English-specific negative-clause rules. The recorded
model saw the original citation prompt, and later states retained the
original decisions. None of these 426 cases is new evidence of generalization.

## Next gate

Preregister a separate live comparison on all 426 regressions plus unseen
histories. Require zero regression, unsupported links and collateral damage.
Include unequivocal initial assignments, unrelated follow-ups to an existing
link, negations, repeated mentions with different polarity, corrections
across turns and multilingual examples. Test state evolution from each
candidate's own decisions. Measure request count, tokens and latency end
to end. Keep the prior reader unchanged until independently confirmed.
