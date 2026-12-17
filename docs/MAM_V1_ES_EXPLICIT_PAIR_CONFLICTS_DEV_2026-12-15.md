# DEV2-R: detect explicit incompatible Spanish statements

Protocol before execution. Extend the opt-in lab with a separate read-only
pair detector, not a semantic adjudicator or memory update. Test the four
existing natural pairs and two new pairs. Required: exact original spans and
IDs; distinct active originals; both authorized non-proposals with verified
authority, same scope, same explicitly exclusive property and same trusted
effective interval. Require both known at the requested cutoff. Missing or
different scope/slot/interval means abstain, not infer. A weekday or explicit
daypart must match if either record mentions it. Only a narrow set of
affirmative patterns for hour, location, door, and delivery medium; recognise
harmless aliases and reject hypotheticals, reported speech and negation.
Return both excerpts as an observed conflict; never choose the later text
as true, create a Claim or change status. Verify across real SQLite original
reads. No H/J, external inference, data from Enrique, deploy, or CONFIRM.
A passing fixture set does not establish language-wide generalization.

Observed: 6/6 positive pairs returned both exact spans (four from the prior
diagnostic and two new); 23 safeguards passed. Among them are same value,
different weekday/daypart, different scope or validity windows, proposed,
unauthorized, unseen or purged inputs, and a source that changes on reread.
The previous tests remain unchanged: the default extractor does not gain
new authority or write Claims. 185 focused tests passed. Instant and scope
alignment are fixture inputs, not inferred from free text; external ordinary
dialogue and production integration are unproven.

## Follow-up: overlapping effective windows

For the same trusted canonical occurrence and exclusive property, compare
two different values only at instants where both apply. Compare UTC instants
in half-open intervals: a new instruction beginning when the old one expires
is not a contradiction. This supersedes the earlier requirement for identical
intervals. The caller must still supply verified intervals and occurrence IDs.
A timestamp alone does not establish that one instruction replaced another.

Nine new synthetic controls cover overlap entry/exit, adjacent revisions and
the two occurrences of 02:40 on the Madrid fall-back day. Three positive
controls were missed before the fix; all nine passed after it. The focused
suite passed 193 tests; no conversation corpus, product integration, or write
policy was tested.

## Follow-up: effective time is not arrival time

SQLite stores caller-supplied original creation dates. On the same later
snapshot, the previous reader showed a backdated source both before and after
its simulated receipt. Require a caller-verified receipt for each cited source
revision: scope, exact ID, SHA-256 of stored text, and UTC arrival instant.
Do not trust receipt-like fields in the memory body or metadata. No verified
receipt means no detection, not a clean bill of health. The experiment assumes
the supplied receipt has already been checked; it does not mint receipts or
reconstruct historical visibility, deletion or permissions from snapshots.

Test controls checked pre-receipt, exact receipt and post-receipt cutoffs,
missing proof, and a receipt with wrong scope, ID, bytes or a naive datetime.
198 focused tests passed. No live receipt or ingestion integration was tested.

## Follow-up: explicit denial is not a competing positive value

Compare an affirmative and an explicit denial only when both name the same
value, same predicate and qualifiers. This permits "Empezamos a las ocho"
versus "No empezamos a las ocho", but not "No empezamos a las nueve". A
confirmed schedule is not the same predicate as whether an event started.
Both negative statements, questions, conditional wording and qualified
denials do not produce a detected conflict under these rules. Cite each
entire matched statement as well as the value span so the negation cannot be
lost in the displayed evidence. The detector still gives no winner and
requires both original, authorized revisions with their verified receipts.

Four constructed witnesses were missed by the old reader and all four pass
now. Nine negative controls pass, and the focused total is 211 tests.
This does not certify conversational coverage or add production behavior.

### Precision gate: same attribute family is not the same claim (16 Dec)

The earlier positive fixture included two pairs whose predicate is ambiguous:
a start time versus a confirmed schedule, and the medium of the last version
versus the medium of the general delivery. Same slot and broad field did not
settle those meanings. Both originally fired. The pair detector now requires
the same parsed predicate for two affirmations, just as for affirmations
versus denials. Both ambiguous pairs abstain in both orders. Same-predicate
controls for start time and final-version medium still return the two exact
citations; authority, receipt and time checks are unchanged. This corrects the
interpretation of those two earlier positives; it is not a new independent
corpus result, a general Spanish inference claim, or a coverage gain.
