# DEV-PROV-12: confirm exactly the Teams proposal displayed

Baseline #273: submit identical wording on the web and the app proposal remains
a proposal. Candidate: a dedicated page action to confirm a selected record, with
no change to text normalization. An owner or active space manager confirms the
displayed wording. Current session and role are checked again on submission.
The exact wording and ID determine the revision; reinforcement of the same
wording must not invalidate it. Store confirmation and its proposer in the
same encrypted memory as the unchanged text. An authorized assistant sees one
record with the person who confirmed and the original proposer. This is not a
general company_correct API, version chain, or proof of who composed the text.

Gate in synthetic Teams: owner and active manager confirm normally; member and
administrator without a seat cannot, and role changes take effect immediately;
different wording or a removed record requires an updated view; repeated submit
or benign identical app repeat creates no extra decision or confirmation.
Normalized equivalents need not mean the same thing: compare exact UTF-8 bytes
for the displayed revision, without changing ordinary reinforcement in this PR.
No effect on app grants or non-Teams writes. Run existing Teams/keys and core
suites. No deployment.

## Interrupted audit projection

Inject one failure saving the organization audit after the encrypted space
write. Baseline: a reader already sees the decision, but replaying the
original page submit does not restore the organization audit entry. Candidate:
treat the sealed confirmation as authoritative and make its content-free
organization audit projection reconstructable on an authorized resubmit.
Gate: one confirmation, original actor and time, and one audit event even
if another currently eligible person retries. Outside the bounded audit
retention window only the sealed receipt remains authoritative. This is
not atomic cross-file commit, offline recovery, or autonomous reconciliation.
