# DEV-PROV-07: verify that evidence follows the claim, not its free-text source

Question: can an evidence pointer participate in the authorized active memory
view and cursor without surviving correction, deletion, or copying to another
person? Use a test-only projection of an opaque synthetic observation. Real
AgentMemory recall, exact getter, pagination, portal correction, forget, and
encrypted share boxes run on synthetic data. No production API is changed.

Frozen cases:
- Add evidence to active record A without changing its text or scalar source.
  Vanilla JSON ignores the change; the evidence-aware page rejects the old
  cursor. The exact getter and recall show the same bounded reference for A.
- Correct A to B via the actual portal helper. The source string survives and
  the new item is recorded as saved by the user. No reference can justify B;
  A is not active and its old cursor is rejected.
- Forget an active, bound row. The same row and observation are no longer in
  recall/exact/page or a freshly serialized active database.
- Share A in a real encrypted fixture box and propagate B and then forgetting.
  The recipient receives only selected text/date and existing share identifiers,
  not source metadata or evidence, including when a failed share update briefly
  leaves the old text.

The trusted test writer attaches metadata server-side inside the memory row.
This is not a new exposed write path. Bound evidence is visible only in the
candidate private projection; client free-text does not confer trust. Real
OAuth, restore/older archives, and privacy of external evidence registries
are separate questions. No deployment, user code or live accounts.
