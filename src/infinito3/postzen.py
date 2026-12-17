"""Operator-only PostZen adapter. No publisher, scheduler or MCP registration."""
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
from urllib.parse import urlencode

from .safety import SensitiveInformationFilter
from .types import SafetyLevel


class PostZenError(Exception):
    """Message safe to show to the operator."""


def _request(path, body=None, request_id=None):
    key = os.environ.get("POSTZEN_API_KEY", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
        raise PostZenError("Set POSTZEN_API_KEY in the server environment.")
    headers = {"Authorization": f"Bearer {key}"}
    if body is not None:
        headers.update({"Content-Type": "application/json", "x-request-id": request_id})
    # Fixed origin, no redirects and no implicit retries on ambiguous writes.
    conn = http.client.HTTPSConnection("api.postzen.dev", timeout=15)
    try:
        conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
        response = conn.getresponse()
        if response.status not in (200, 201):
            raise PostZenError(f"PostZen HTTP {response.status}. Check dashboard before retrying.")
        raw = response.read(1_048_577)
        if len(raw) > 1_048_576:
            raise PostZenError("Oversized response. Check dashboard.")
        data = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        raise PostZenError("Unknown result. Check PostZen before retrying.") from None
    finally:
        conn.close()
    if not isinstance(data, dict):
        raise PostZenError("Unexpected PostZen response.")
    return data


def accounts(profile):
    if not profile.strip():
        raise PostZenError("Profile required.")
    query = urlencode({"profileId": profile, "status": "connected"})
    rows = _request("/v1/accounts?" + query).get("accounts")
    if not isinstance(rows, list):
        raise PostZenError("Missing accounts list.")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        owner = row.get("profileId")
        if isinstance(owner, dict):
            owner = owner.get("_id")
        account = row.get("_id")
        if (owner == profile and row.get("status") == "connected" and row.get("isActive") is True
                and row.get("platform") in ("linkedin", "instagram", "youtube") and isinstance(account, str) and account):
            result[account] = row["platform"]
    return result


def preview(profile, targets, content):
    if not profile.strip() or not targets or len(set(targets)) != len(targets):
        raise PostZenError("Specify a profile and distinct target accounts.")
    if not content.strip() or "pzn_live_" in content or (
            SensitiveInformationFilter().inspect(content).level != SafetyLevel.SAFE):
        raise PostZenError("Empty or sensitive content refused.")
    platforms = []
    for target in sorted(targets):
        platform, _, account = target.partition(":")
        if platform not in ("linkedin", "instagram", "youtube") or not re.fullmatch(r"[A-Za-z0-9_-]+", account):
            raise PostZenError("Use linkedin:ACCOUNT_ID, instagram:ACCOUNT_ID or youtube:ACCOUNT_ID.")
        platforms.append({"platform": platform, "accountId": account})
    payload = {"isDraft": True, "content": content, "platforms": platforms}
    body = json.dumps(payload, sort_keys=True).encode()
    digest = hashlib.sha256(profile.encode() + b"\0" + body).hexdigest()
    return body, digest


def save_draft(profile, targets, content, confirmation):
    body, digest = preview(profile, targets, content)
    if confirmation != digest:
        raise PostZenError("Preview changed or confirmation missing.")
    connected = accounts(profile)
    for target in json.loads(body)["platforms"]:
        if connected.get(target["accountId"]) != target["platform"]:
            raise PostZenError("Account unavailable for this profile or platform.")
    data = _request("/v1/posts", body, digest)
    post = data.get("post", data.get("existingPost"))
    if (not isinstance(post, dict) or post.get("status") != "draft" or post.get("scheduledFor")
            or not isinstance(post.get("_id"), str) or not post["_id"]):
        raise PostZenError("Draft not confirmed. Check PostZen before retrying.")
    return post["_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["accounts", "preview", "save"])
    parser.add_argument("--profile", required=True)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--confirm")
    args = parser.parse_args()
    try:
        if args.action == "accounts":
            result = accounts(args.profile)
        else:
            content = sys.stdin.buffer.read().decode("utf-8").rstrip("\r\n")
            if args.action == "preview":
                body, digest = preview(args.profile, args.target, content)
                result = {"profile": args.profile, "draft": json.loads(body), "confirmation": digest}
            else:
                result = {"draftId": save_draft(args.profile, args.target, content, args.confirm)}
        print(json.dumps(result, indent=2))
    except (PostZenError, UnicodeError) as error:
        parser.exit(1, (str(error) if isinstance(error, PostZenError) else "Expected UTF-8.") + "\n")


if __name__ == "__main__":
    main()
