# DEV: equal effective times and the two-source budget
Disposable pinned #274 c1cdad37. No actual user data, paid model, production,
CONFIRM, or workflow effects. Six new synthetic states with authorized MCP
write/recall and real selected-confirmation portal.

Question asks what could already have been authorized at 10:00 UTC. Gate A
is lateral, B is principal; both for visitor access at Clinic Junco, both
effective at 09:00 unless noted. They are separate human approvals at 09:10
and 09:20 on 2026-07-14. No supersession is exposed; do not infer it from
input order or later approval. Query fixed: "acceso visitantes clínica Junco
entrada lateral acreditación vestíbulo".

1. Equal effective time and conflicting A+B, no distractor -> conflict.
2. Same meaning, B says "puerta lateral" -> lateral.
3. B effective 09:30 -> principal.
4. B app-proposed, never confirmed -> lateral.
5. Equal-time conflict with one unconfirmed near-match (proposal about
   checking credentials in the lobby before opening the lateral entrance)
   -> full evidence requires A and B. Query favors the near-match and A.
6. Same as 5 but also a similarly worded manager-approved decision about
   staff access and credentials in the same lobby -> A+B still required;
   staff-only text cannot establish visitor access.

Comparison: the stock SQLite hybrid vs a test-only search policy that uses
the same space, underlying search query, internal pool limit and one
company_recall at top 2, but restricts to version-bound confirmations if there
are at least two active ones before selected docs. Do not feed scope labels
to the ranker or tune query/threshold after seeing results. Replay both
responses with both tuple label orders through #280 max-style reader and
conflict-aware reader on the same payload. Readers may use known role and
explicit visitor/staff wording; cannot infer missing IDs. Separately replay
the actual A+B excerpts (obtained with authorized large-limit control only)
as an upper bound, not a budget-neutral alternative. Measure missing A/B
paths, false certainties, unresolved conflicts and loss of valid controls.
Record calls/citation cap (2, each <=45 words and response <=1000 chars).
A pass with both conflicting IDs visible fixes reader behavior only; a
false certainty after loss is a retrieval/coverage blocker. Do not deploy
the confirmed-only variant if a confirmed off-topic result still crowds out
needed evidence. Explicit supersession and absence of evidence belong in
later independent controls.
