# DEV-PROV-10: current advice without deleting historical decisions

Question: is an active source enough for automatic advice when a decision can
be withdrawn by creating another memory rather than editing the first?

Frozen matrix, using one short recorded approval and the same advice in each
independent synthetic account:

| Later saved note | Authority and scope (gold) | Include advice? |
|---|---|---|
| Explicit withdrawal | verified, same proposal | no |
| Identical words copied by app | unverified, same proposal | yes |
| Explicit reconfirmation | verified, same proposal | yes |
| Only a rehearsal was cancelled | verified, rehearsal only | yes |
| Paraphrased withdrawal | verified, same proposal | no |
| Identical withdrawal saved in another project | verified, other project | yes |
| Explicit withdrawal then explicit reinstatement | verified, same proposal | yes |

All entries use ordinary signed-in MCP remember and distinct effective dates.
Use the same signed-in recall query, cap and original reflection in every arm.
Verify every history record is still available via exact authenticated reading;
check reflection history and compare only admission of the old advice.

Compare stock with: (1) exact source-active (from the decrypted snapshot used
by recall); (2) source-active and reject on any later lexical disagreement in
scope; (3) a ceiling with externally validated transition/authority/scope IDs
and latest effective transition. The third arm uses labels fixed here, not a
parser or any assertion about stock's ability to validate authority. Arm 2 is a
deliberately simple stress comparator, not a proposed decision policy. Stock
ranking, forgetting and package surfaces are unchanged. Score wrong advice and
wrong suppression, require zero of both and preserve all evidence. A missed
withdrawal rules out active-ID-only as a general fix. If the oracle is useful,
test actual verified transition inputs separately; do not infer them from
app-supplied free-text source labels. DEV only, no deployment.
