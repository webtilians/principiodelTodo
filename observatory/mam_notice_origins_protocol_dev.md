# DEV2-R: are two copies two witnesses?
Frozen before implementation/runs, Dec 17. Fictional notes only, inspired by a municipal
agenda and its subscribed calendar. No benchmark or production data. One field and
equal authority. Both temporal and scope eligibility use the same ordinal cutoff.
A visible row declaring itself an origin is distinct from a row with unknown origin.
Copy edges are supplied, not inferred; one declared parent per copy.

For two visible records use the same witnesses budget for all arms (at most two IDs):
* Record-count: each visible record is a separate origin.
* Direct-parent: a visible in-scope parent is treated as an origin without traversal.
* Root-aware: follow the named parent to a visible, in-scope, same-value declared root.
* Flat certified-root: alongside the candidate rows, supply independently labelled
  root IDs or unknown for the exact snapshot and compare to root-aware.

Status: no eligible record = unknown; incompatible values = conflict, never settle
by votes; otherwise distinguish one known origin, two known origins, and unknown
independence. Unknown need not prevent displaying a value as reported. Do not equate
unknown with independent or use timestamps to override explicit conflict. Test root +
copy, two copies of a root, a copy of a copy, independent roots with the same value,
missing, future and out-of-scope roots, contradictory values, invalid links to a
different value, and a cycle. Run each case in both input orders. Accept only exact
expected statuses, zero false corroboration and matching flat certified-root output.
No claim of a graph advantage over equivalent metadata, or of better answer retrieval.
