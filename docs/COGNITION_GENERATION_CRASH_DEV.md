# CE-STATE DEV: visibility is not durability

Use synthetic files and a subprocess to publish a verified generation.
Terminate before syncing the temporary pointer, immediately before
replacement, and immediately after replacement. Inject a directory-sync
exception as a separate outcome. A fresh reader must return only the
previous complete generation or the new verified generation. If the
pointer is visible but the publication receipt is not reconciled, it
must stop rather than accepting a new review cursor. On recovery verify
the actual IDs and sync before recording publication; add an ID mismatch
case. Preserve the previously published state until the switch.

Offline test seam only. A subprocess exit with the OS running is not
a power cut. No storage benchmark, live backups, changes to deployment,
production or accounts. Keep the sealed restore checks from #259
separate. Run on POSIX; stop without claiming another operating system.
