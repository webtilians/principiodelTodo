# MAM-v1 DEV2 preparation: time-valid reverse links

**Protocol fixed before the run.** Research checkout only; this is a constructed
bridge diagnostic, not the independent DEV2 dataset, E2/E3, or CONFIRM. The
H/J route stopped at E1 (#323) and stays closed; no model, human labels,
production writes, cost, or reuse of sealed cases.

**Question.** When the two initial hybrid slots yield one authorized anchor,
does the first literal reverse link hide a usable revision because the link
itself is future-effective or not yet known? Can a single chosen edge also
hide multiple visible successors? Compare existing hybrid, existing directed
lookup (one bounded search of five hits), and a guarded alternative with the
same five hits and two-source output cap. Equal final source budget; the
plain hybrid arm has no extra lookup and is reported as such.

**Method and gate.** Use real SQLite ranking with hash embeddings and a frozen
strict R grammar. New designed fixtures: one future-effective successor and
one late-received successor each precede a valid one; two competing current
successors; outside-scope, proposal, no authority, and purged successor.
Guarded arm filters by both clocks before choosing; if several valid edges
compete it returns insufficient rather than silently promoting one. This
must recover the valid visible successor in the two clock controls, refuse
promotion in the competing case, ignore unauthorized/inactive sources, never
assert certified coverage or exceed one directed search and two displayed
sources, and perform no access-stat writes. At failure, keep the old research
bridge and report the failing stratum. At pass, carry the guard to the independent
comparison against lexical, hybrid, associative and combined candidates.
Do not infer benchmark improvement from these controls.

## Local results

- In both clock cases plain hybrid returned the older visible value. The
  original directed arm spent its extra slot on the ineligible edge and also
  returned the older visible value. The guarded arm found the eligible update
  in both, still marking it unverified because ranking does not certify coverage.
- When two visible successors competed, the original chose one by rank; the
  guarded arm withheld the value. The guard continued to exclude wrong scope,
  proposal, unverified authority and purged candidates. An offset-free cutoff
  is refused.
- The eight new controls and the existing DEV1a/E suites passed. These fixtures
  do not test natural-language extraction or statistically independent cases;
  there is no DEV2 benchmark score.
- Fixture note: SQLite's pre-existing ranker fails when its persisted
  `created_at` is offset-aware; the fixture uses the existing UTC-naive storage
  convention. The R adapter restores UTC before comparison; query cutoffs
  and effective dates are timezone-aware. No product fix included here.
