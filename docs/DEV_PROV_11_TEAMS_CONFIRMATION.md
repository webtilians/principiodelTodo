# DEV-PROV-11: proposal and human confirmation with the same wording

Question: can an independent authorized reader in Teams distinguish the
app's proposal from the person's later recording of the decision?

Frozen synthetic matrix, using one project and separate writer/reader apps:
- App only: one proposal, not a decision.
- Person only: one decision attributed to the person.
- App then person, identical words: one decision, attributable to the
  person; the fact it began as a proposal should be recoverable.
- Person then app, identical words: one decision still attributed to the
  person; the app reproduction is not a new decision.
- App then person, different real dates in wording: two records, only the
  person's is a decision, not an endorsement of the app's date.

Baseline is the unmodified /teams page and company_* MCP over local synthetic
accounts. Compare full company_recall against the expectations with a stable
limit of two records. Test decision-only on the authorized backend since MCP
does not expose that filter (measurement adaptation, labels unchanged). Verify page success, original record ID when
deduplication applies, app-only guard and correct writer. Report decision loss,
false approvals, ability to recover both contributions, and duplicate text.
If a later human write is lost, test a narrow confirmation operation carrying
both attributions; do not turn an app replay into an approval or silently
replace attribution on ordinary replays. Tests only, no Teams feature change,
no live workspaces. This is a fidelity check, not a retrieval superiority claim.
