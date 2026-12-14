# File references (Personal): experimental acceptance protocol

Goal: find the registered current location of a particular file from a second
authorized assistant, without sending INFINITO the file or checking a path on
someone else's computer. The control is an ordinary memory with a path: it has
no explicit current revision or distinction between a location and a verified file.
This is a product contract check, not a semantic/ranking benchmark.

Pass: an independent OAuth client reopens the same reference for a real harmless
fixture in an isolated test account; exact project and alias select one current
record; an old revision cannot overwrite a newer one; a different account cannot
see it, and read-only clients cannot write. A returned location is explicitly
unverified, including when a device is offline or a file is moved. Neither POST
nor lookup reads file bytes or fetches URLs. An invalid or secret-bearing
reference is refused without echo. Any failure blocks deployment.

Use explicit registration, not a background crawler. Do not copy bytes, add
shared/Teams permissions, probe a remote machine, or deploy as part of this test.

## Enable on an isolated server only

Set `INFINITO_FILE_REFS_ENABLED=1` on an isolated account-capable service and
refresh its MCP tools. Call `file_ref_put` with a project, alias, location, and
device name for a local path. Optional `version` is a human label (not proof of
the file's contents). Another signed-in client calls `file_ref_get` with the
same project and alias. When updating, pass the revision received from the
latest read. The tool can only say what location was registered, not whether the
phone or PC is reachable, the link is accessible, or the file moved. Never store
credential-bearing or bearer-access links, even if they look like ordinary URLs.

A client with Read can resolve, Read and add can register or replace after
checking the revision, and Everything can also forget the catalog entry on
request. Forgetting the reference never deletes the file. The catalog belongs to
Personal, not Teams; the project string separates lookup keys, not app grants.
It is backed up as sealed metadata; like other sealed records, backup retention
is independent of live forgetting. Removing the flag disables the tools without
erasing existing catalog records.
