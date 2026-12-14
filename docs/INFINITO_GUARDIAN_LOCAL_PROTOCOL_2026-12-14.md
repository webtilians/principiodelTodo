# INFINITO Guardian — observation pilot, before continuous Windows collection

Question: can Desktop build a useful, private timeline for one explicitly
selected working directory, without inspecting file contents or publishing
events? Control: a plain directory listing has no persistent baseline or
coverage status. The pilot makes no antivirus or performance claims.

Gate: create a baseline without fake events; repeat against a fixture with
created, changed, removed, and renamed files; run across independent processes.
An interrupted or unreadable scan leaves the previous baseline unchanged and
does not invent deletions. Ignore links, reparse points, mounted roots and
obvious secret-related names. All commands are manual; no background starts,
uploads, remote checks, registry changes, or remediation.

For the next phase use scoped Windows directory notifications for timely
updates and evaluate a read-only NTFS USN Journal adapter for reconnect/reboot
coverage. Do not initialize, reset, or alter the volume journal. Microsoft
[Change Journals](https://learn.microsoft.com/windows/win32/fileio/change-journals)
documents volume-level records, not previous file content. Any native adapter
must account for invalidated cursors, journal rollover, reparse points, paths
outside consent and missing coverage; validate it on Windows before enabling it.
Process attribution and previous content require separate evidence and design.

## Try against a disposable directory

```text
python desktop/infinito-desktop.pyw --guardian snapshot PATH_TO_TEST_DIRECTORY --db PATH_OUTSIDE_IT
python desktop/infinito-desktop.pyw --guardian history PATH_TO_TEST_DIRECTORY --db PATH_OUTSIDE_IT
```

Name an actual subdirectory, not the home or volume root. With no `--db`,
Desktop uses `guardian.sqlite3` in its normal local data directory. This file
contains relative names and metadata in local SQLite; it is not DPAPI-sealed,
uploaded, or a backup of the content. Use a user-private location and don't
use it on a shared machine with untrusted local access. Commands return JSON.
Run manually only; do not wire it into a task, worker, tray start or normal
Desktop sensors. Run via console Python for visible output.

Only stable file metadata at each completed snapshot is compared. A change
that is reverted between snapshots may be invisible. A move is a candidate
based on one stable identity and unchanged size/mtime, never a guaranteed
operation or attribution. A directory changing during the check is not a
volume snapshot. No automatic #319 updates: an inferred move is insufficient
evidence to replace a registered file reference.

### NTFS coverage acceptance

A tracked folder is moved temporarily outside the fixture and a Windows
junction to a different directory takes its old name. The observation must
report lost coverage, retain the previous baseline and emit no deletion or move.
After removing only the test junction and restoring the original folder, the
next capture remains unchanged; a subsequent file rename should yield the one
candidate move. The Windows test verifies the filesystem name is NTFS before
running. It does not initialize or read the USN Journal.
