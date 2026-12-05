# DEV-PROV-03: which observations survive the four-pair cap?

Question: can retention protect source-scoped evidence which arrives late,
without letting a pasted link or a commit footer become authorship? This is
a synthetic experiment scoped to one already-retrieved record, not search.

## Frozen protocol

At most four unique observations stored per text, at most two citations of
45 whitespace words each. Inputs have the same ordering for both policies.
Baseline is the first-four policy tested by DEV-PROV-02. Candidate reserves
capacity for a prevalidated, claim-specific declaration by evicting an
unverified capture when full; replay does not add a pair. When all slots
are already occupied by validated evidence, the next validated observation
sets an explicit saturation flag. Both readers use the same frozen fixture
registry, resolve only retained pointers, and use the same role/conflict
logic and two citation limit. The registry simulates an independent
inspection out of band; it is not a real verifier. An unaudited URL, an
app label or a declared-assistance trailer isn't a witness of code
authorship. Scope includes hunk and claim; another hunk isn't a witness.
Also run a conservative FIFO reference that abstains on any overflow.
A saturated candidate abstains rather than hiding possible disagreement.

Labels frozen before execution. The target claim is code authorship of the
unchanged target hunk. Evidence can indicate human or assistant.

Case | Required answer
---|---
Decisive human declaration first with four unrelated captures | human
Same observations reversed (decisive declaration fifth) | human
Fifth pointer is a bare plausible link | abstain
Retained evidence records only declared assistant involvement | abstain
Late assistant declaration specific to target hunk | assistant
Late source verified but scoped to another hunk | abstain
Human early and assistant late, both scoped to same hunk | abstain
Five verified human observations, all agree | human
Fifth verified evidence contradicts four human observations | abstain
Repeated exact capture before decisive evidence | human

Report exact matches, unsupported claims and supported answers withheld.
A strict promotion gate requires fewer unsupported claims, no new loss
relative to FIFO, and no citation/budget violations. Quantify any safety/
coverage trade-off instead of calling it a win. If the full validation
saturation case causes loss, keep the low-evidence eviction hypothesis but
do not promote this policy as sole authority. Investigate keeping evidence
diversity and tamper-resistant evidence status at equal budget next. No
production classes, user data, paid calls or CONFIRM partition.
