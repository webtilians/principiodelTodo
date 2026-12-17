# PostZen · operator CLI

## P1 · drafts

Run from the repository root with Python 3.10+. No additional packages, MCP
tools, background jobs or shared server credentials. This is a single-operator
CLI. It does not read memory, schedule or publish. Connect accounts in PostZen
first. Use a profile-scoped POSTZEN_API_KEY from the server secret manager
(read-only for discovery, read/write for save). Never paste keys into arguments.

### Draft example (PowerShell)

Use a UTF-8 text file and replace the example IDs with the PostZen profile
and account IDs. Only the accounts command and save contact PostZen.

```powershell
python -m src.infinito3.postzen accounts --profile PROFILE
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$targets = @('--profile','PROFILE','--target','linkedin:ACCOUNT1','--target','instagram:ACCOUNT2')
Get-Content -Raw -Encoding utf8 draft.txt | python -m src.infinito3.postzen preview @targets
```

Review the exact text and destinations locally. Trailing line breaks are
stripped. The preview prints the content, so keep it out of shared logs.
Only after approval, replace DIGEST with the displayed confirmation.

```powershell
Get-Content -Raw -Encoding utf8 draft.txt | python -m src.infinito3.postzen save @targets --confirm DIGEST
```

Save sends the text to PostZen as a draft. The digest binds the reviewed
profile, targets and text and doubles as x-request-id. It detects changes,
not the identity of the approver. Identical retries reuse the same ID.
Check the dashboard after an uncertain result. Never assume a timeout means
nothing happened. Attach media in PostZen before publishing on Instagram.

Run offline tests with `python -m pytest -q tests/test_postzen_v3.py`.
The [API contract](https://docs.postzen.dev/api/openapi) is mocked in tests.
Live acceptance requires checking the returned draft ID, content, status and
destinations in a dedicated PostZen profile. No real account is required for preview.

## P2 · publish, schedule and review

Run the separate module below on a trusted operator terminal. Keep the key
restricted to the intended profile. Use the P1 accounts command for IDs.
A read-only key suffices for history and analytics (subject to plan access).
The send command needs write access and can cause real public posts and charges.

### Preview offline

```powershell
$module = 'src.infinito3.postzen_publish'
$plan = @('--target','linkedin:ACCOUNT1','--target','instagram:ACCOUNT2','--file','draft.txt','--media','https://cdn.example.org/photo.jpg','--when','2099-01-02T10:00:00+01:00')
python -m $module --profile PROFILE preview @plan
```

Replace the example date, URL and IDs before sending. Use the offset valid
on the selected date. The preview shows UTC. Allow at least 60 seconds
after confirmation. Use `--when now` for immediate publication. Repeat
`--media` for up to ten distinct public HTTPS image or video URLs. Instagram
requires media. LinkedIn also supports text alone. No file upload or signed
query strings. PostZen fetches the media, so use immutable public URLs you
control. Confirmation covers the URL, not the bytes behind it. The provider
checks file type, size and platform rules.

### Review and approve in the local INFINITO terminal

Only when ready to publish or schedule, run
`python -m $module --profile PROFILE send @plan`. Read the displayed plan,
then type the requested action and 12-character prefix. Anything else cancels.
Do not pipe approvals. This is a local operator check, not web authentication.
Keep the write key and the Python process outside agent control. The digest
is public and is not an authorization credential. The network call rechecks
accounts and time and supplies the full digest as x-request-id. Identical
requests can return the previous post. A publishing status is pending.
On timeout, mismatch or partial failure, inspect all destinations before
retrying. Do not edit the request to bypass deduplication.

### Read-only reports

```powershell
python -m $module --profile PROFILE history --page 1 --limit 20
python -m $module --profile PROFILE analytics --page 1 --limit 20
```

History lists IDs, state and scheduled times. Analytics returns grouped
per-post metrics, sync state and totals for the API default window (90 days).
A zero can also mean an unsupported metric. Check truncation and sync state.
PostZen can include a cross-profile post if one of its accounts matches.
Use a dedicated profile and scoped key. Reports omit post text.

### Optional cognitive proposal (Python)

Pass an existing, trusted INFINITO CognitiveLoop with an appropriate memory
scope and LLM adapter. The operator brief and aggregate counters enter the
loop, which may use its normal memory and model provider. No returned post
text, account IDs or media URLs are added to the prompt by the adapter.

```python
from src.infinito3.postzen_publish import suggest

body, fingerprint = suggest(loop, "PROFILE", "Anuncia la nueva versión",
                            ["linkedin:ACCOUNT1"], [], when="now")
```

This returns preview bytes and a fingerprint only. Review the proposed
content, save the approved text to the local input file and review the
final CLI plan. No background job, automatic learning, web approval page
or additional MCP tools are installed.

Offline verification: `python -m pytest -q tests/test_postzen_v3.py tests/test_postzen_publish_v3.py`.
Live delivery has not been tested. Use a dedicated test profile and explicit
operator approval for any live test.
