# PostZen · operator preview and remote drafts

Run from the repository root with Python 3.10+. No additional packages, MCP
tools, background jobs or shared server credentials. This is a single-operator
CLI. It does not read memory, schedule or publish. Connect accounts in PostZen
first. Use a profile-scoped POSTZEN_API_KEY from the server secret manager
(read-only for discovery, read/write for save). Never paste keys into arguments.

## Example (PowerShell)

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
