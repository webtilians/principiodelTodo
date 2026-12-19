# AMS DEV, frozen 17 Dec: can explicit question boundaries route split E5?
Previous evidence used supplied subquestions. Keep documents/model/packer fixed;
new Spanish queries, not independent source documents. Use five total slots and
the same UTF-8 caps (355/525) in every arm. Compare unsplit, splitting on semicolons
or before a fresh opening question mark, a guard that splits only 2–3 well-formed
explicit questions with no surrounding prose, and gold supplied components.
One query with two related requests may still be one intent. Include colon/semicolon
scope, linked questions, and compound prose without punctuation. Use eight insertion
orders. Report actual split/gold match, retrieval calls, useful IDs, complete cases
and per-case evidence loss versus unsplit. Proceed only if guarded has zero losses
on single-intent and improves complete mixed cases without losing expected IDs.
No writing, deletion, or deployment, and no tuning on this set.
