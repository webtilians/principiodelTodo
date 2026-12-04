# Cognition inventory: count is not identity (offline DEV)

Question: can an inventory appear complete when it has a wrong ID, and
does a cursor ordered by receipt time and ID reconcile with the server?
Compare the existing Cycle.inventory against remote_reflections.context and
an isolated SQLite reference using receipt time. Use synthetic memories,
including a retroactive claim, a same-day record saved before the cutoff,
timestamps exactly equal to the cutoff and to each other, and >200 new rows.

Gate: exact ordered IDs match the receipt-time reference on small pages
and larger data; no duplicates or losses at timestamp ties. Show if the
existing engine's count-only gate passes despite the wrong membership.
This is a fixed test snapshot, not a production protocol: the equivalent
real endpoint must preserve active-only authorization and bind a snapshot
or invalidate/restart when matching data changes; do not advance a live
checkpoint from a partial response. Separate source coverage from context
truncation. No model calls, credential access, runtime change or deployment.
