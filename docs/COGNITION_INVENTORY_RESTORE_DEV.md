# Cognition inventory lineage across restored images

Test the actual backup/restore and sealed-memory helpers in a temporary
directory with generated data only. Keep the receiver's checkpoint outside
the backup. Compare checkpointing by sequence alone, a guard that detects
only high-water regression, and a restoration generation paired with sequence.
Freeze two recovery conditions: restored maximum still lower; restored maximum
already equal or higher after new writes. Restore the exact same archive a
second time. The new first scan must cover all active IDs; earlier cursors
must be rejected before the test reader opens or returns a page.

For this offline DEV the generation change is only a test seam after the
real restore call; it is not installed or persisted in production. No
claim of crash consistency. A production design must couple the marker
and restoration under a maintenance barrier, coordinate cursors, fail closed
on an incomplete restore, and support safe migration from unversioned
checkpoints. Keep the date of the fact for calendar/UI. No production
data, credential access, paid inference, or deployment.
