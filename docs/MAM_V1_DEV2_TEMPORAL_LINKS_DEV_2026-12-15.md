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

## DEV addendum: authorization before the evidence cap

Fix the comparison before executing: make two higher-ranked rows ineligible
and the authoritative anchor third, with an explicit revision outside those
three. Compare both hybrid and hybrid plus one bounded reverse lookup at the
same initial shortlist (two, then three) and the existing cap of two cited
sources. Test out-of-scope, proposal and unverified-authority rows. The
additional reverse search is a measured extra operation, not equal compute.
No ineligible sources, no certification, and no mutations. These are designed
DEV controls, not an independent DEV2 sample.

Measured: at two initial candidates neither arm obtained an eligible anchor in
the three constructed strata. At three, plain hybrid exposed only the old
authorized value; the extra reverse lookup found the newer authorized value
in all three, explicitly unverified. No foreign, proposed or unverified row
entered the citations; access state did not change. 112 focused tests passed.
A separate follow-up must measure the latency and compare with a stronger
candidate budget at matched compute.

## DEV addendum: matched second query (protocol before the new run)

Compare the existing reverse query by authenticated anchor ID with a second
ordinary hybrid search by the anchor's text. Both arms use the same SQLite
snapshot, one initial ranking of two, one second ranking of five and at most
two displayed sources. Apply exactly the same post-ranking grant, clock and
explicit-target checks. Count both rankings; equal call count is not measured
latency. Construct one short chain as a tie control and one with lexically
similar inadmissible distractors as a diagnostic ceiling. No certified state,
ad hoc expansion, writes, natural-language benchmark, or H/J claims.

Measured: the two-query arms tied in the short chain. With five similar
out-of-scope rows, the text route missed the eligible revision and returned
the earlier visible value; querying the exact linked ID found the relevant
revision in the same five-hit window. Both ran the same two SQLite rankings
and used the same two-source cap, no coverage certificate. 114 focused tests
passed. This establishes a controlled advantage when an explicit link
exists, not a population result or matching latency.
