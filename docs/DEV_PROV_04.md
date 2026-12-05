# DEV-PROV-04: bind a worker proposal to its recorded scope

Do not infer authorship from identical bytes, a Git committer, or a pasted URL.
Can the existing W5c artifact support the narrower statement "this worker job
proposed these exact bytes for this path at this base", without implying who
applied it or who ultimately authored the final version?

## Frozen matrix

Generate the actual W5c artifact in the existing temporary Git test fixture
using its fake model. Use the actual sandboxed Orchestrator review receipt
retrieved under the fixture account and project. The validator always compares
against the separately provided receipt and approved manifest, not against a
digest extracted from the candidate bytes. Inspect bytes, SHA-256, job and fence,
manifest and base commit, approved original hash/routing, and requested path.
Use read-only Git blob comparison for final content, with synthetic commits.
No payment, real identity tokens, production server or generated code execution.

Case | Witnesses exact proposal for requested path | Final blob matches byte-for-byte | Who applied
---|---|---|---
Original artifact; final commit includes the exact proposed file | yes | yes | unknown
Identical proposed bytes in a different path in the final commit | no | no | unknown
One-byte change to artifact, same receipt | no | no | unknown
Later commit changes the proposed file | yes | no | unknown
Artifact with no independently retrieved receipt | no | no | unknown
Another work attempt under the same source scope | no | no | unknown
Original artifact with wrong project context | no | no | unknown

Baseline matching only the candidate bytes cannot distinguish copied bytes in
other paths or establish the generating job. Report both false promotions and
valid proposal evidence retained. Do not equate exact-match with causation,
partial matching with attribution, or the test fixture's account with real
OAuth enforcement. The test only checks whole-file proposals and a local
authority; real authorization, approval/application provenance, source
minimization, and revision-level evidence diversity remain separate gates.
