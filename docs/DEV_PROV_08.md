# DEV-PROV-08: open evidence after remote recall under a fixed first-pass budget

Question: can an app actually open the proposal and review evidence after the
authenticated MCP recall is trimmed? Keep the query, retrieval and two selected
memories fixed across variants. Use real local INFINITO MCP, OAuth fixtures, and
two different sessions with fake accounts. Use a W5c proposal created from local
Git with a fake model, and a real verifier event from the local Orchestrator.

Frozen cases:
- Print the opaque references at the end of two long recall records. With 1000
  characters, both memory IDs remain but neither reference reaches the reader.
- Print the refs immediately after the memory IDs. Both refs survive the same
  budget. Being visible still does not mean either source was opened.
- Read by the two active IDs from a fresh authorized app session, then open
  their distinct metadata-bound sources. Return at most two short citations,
  with the byte-verified proposal and the actual review event as separate facts.
- Repeat lookup by ID in a second account with no share. Both exact lookups
  fail and the test reader opens zero evidence.

Use lab-only injection for bound metadata: no new exposed endpoint or
permission path. Keep the same two IDs and budget for both initial passes.
Exact lookup is measured as additional calls and bytes, not a free improvement
at equal aggregate context or latency. Source text stays in local fixture and
test code; neither output names who applied the change. Derived-reflection
invalidation is separate and not tested here.
