"""Operator-controlled delivery and read-only reporting for PostZen."""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from . import postzen
from .cognitive_loop import CognitiveLoop
from .postzen import PostZenError

_METRICS = ("impressions", "reach", "likes", "comments", "shares", "views", "clicks", "saves")


def _profile(profile):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", profile) or profile.lower() == "all":
        raise PostZenError("Select one PostZen profile.")


def _media(url):
    # No local fetch. PostZen resolves the host and downloads the resource.
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if (parts.scheme != "https" or parts.netloc != host or "." not in host
                or not re.fullmatch(r"[a-z0-9.-]+[.][a-z]+", host)
                or host.endswith((".local", ".localhost", ".internal"))
                or any(c in url for c in "?#\\") or not url.isascii()
                or any(ord(c) <= 32 or ord(c) == 127 for c in url)
                or "pzn_live_" in url):
            raise PostZenError("Use a public HTTPS media URL without credentials or query parameters.")
    except ValueError:
        raise PostZenError("Invalid media URL.") from None
    return {"url": url}


def _utc(value):
    try:
        dt = datetime.fromisoformat(value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else ""))
        if dt.tzinfo is None or dt.microsecond:
            raise ValueError
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError, AttributeError, TypeError):
        raise PostZenError("Use ISO 8601 with an explicit UTC offset and whole seconds.") from None


def _check_time(payload):
    if "scheduledFor" in payload and _utc(payload["scheduledFor"]) < datetime.now(timezone.utc) + timedelta(seconds=60):
        raise PostZenError("Schedule at least 60 seconds ahead.")


def plan(profile, targets, content, media=(), *, when=None, title=None, privacy="private"):
    """Build the exact wire body offline. Explicit 'now' is required for immediate delivery."""
    _profile(profile)
    draft, _ = postzen.preview(profile, targets, content)
    payload = json.loads(draft)
    del payload["isDraft"]
    if len(media) > 10 or len(set(media)) != len(media):
        raise PostZenError("Use at most ten distinct media URLs.")
    if media:
        payload["mediaItems"] = [_media(url) for url in media]
    elif any(item["platform"] == "instagram" for item in payload["platforms"]):
        raise PostZenError("Instagram requires media.")
    youtube = [target for target in payload["platforms"] if target["platform"] == "youtube"]
    if youtube:
        if len(media) != 1 or not media[0].lower().endswith((".mp4", ".mov", ".webm")):
            raise PostZenError("YouTube requires one video URL (.mp4, .mov or .webm).")
        if not title or not title.strip() or len(title) > 100 or any(c in title for c in "<>"):
            raise PostZenError("Provide a YouTube title of 1-100 characters without angle brackets.")
        if privacy not in ("private", "unlisted", "public"):
            raise PostZenError("Invalid YouTube visibility.")
        if privacy != "public" and len(youtube) != len(payload["platforms"]):
            raise PostZenError("Review non-public YouTube videos separately from other networks.")
        postzen.preview(profile, targets, title)
        for target in youtube:
            target["settings"] = {"title": title, "privacyStatus": privacy}
    elif title is not None or privacy != "private":
        raise PostZenError("YouTube options require a YouTube destination.")
    if when == "now":
        payload["publishNow"] = True
    else:
        payload["scheduledFor"] = _utc(when).isoformat().replace("+00:00", "Z")
        _check_time(payload)
    body = json.dumps(payload, sort_keys=True).encode()
    digest = hashlib.sha256(b"postzen-v2\0" + profile.encode() + b"\0" + body).hexdigest()
    return body, digest


def deliver(profile, targets, content, media, *, when, confirmation, title=None, privacy="private"):
    body, digest = plan(profile, targets, content, media, when=when, title=title, privacy=privacy)
    if confirmation != digest:
        raise PostZenError("Review and confirm this exact plan first.")
    payload = json.loads(body)
    connected = postzen.accounts(profile)
    for target in payload["platforms"]:
        if connected.get(target["accountId"]) != target["platform"]:
            raise PostZenError("Target unavailable for this profile or platform.")
    _check_time(payload)
    result = postzen._request("/v1/posts", body, digest)
    replay = "existingPost" in result
    post = result.get("existingPost" if replay else "post")
    if not isinstance(post, dict) or not isinstance(post.get("_id"), str) or not post["_id"]:
        raise PostZenError("Unconfirmed delivery. Inspect PostZen before retrying.")
    actual = []
    destinations = post.get("platforms")
    if isinstance(destinations, list):
        for item in destinations:
            if isinstance(item, dict):
                account = item.get("accountId")
                if isinstance(account, dict):
                    account = account.get("_id")
                actual.append({"accountId": account, "platform": item.get("platform")})
    expected = [{"platform": t["platform"], "accountId": t["accountId"]} for t in payload["platforms"]]
    if len(actual) != len(expected) or any(t not in actual for t in expected):
        raise PostZenError("Unexpected destinations. Inspect PostZen before retrying.")
    status = post.get("status")
    if "scheduledFor" in payload:
        if (status != "scheduled" or not post.get("scheduledFor")
                or _utc(post["scheduledFor"]) != _utc(payload["scheduledFor"])):
            raise PostZenError("Schedule not confirmed. Inspect PostZen before retrying.")
    elif status not in ("published", "publishing"):
        raise PostZenError("Publication not confirmed. Inspect PostZen before retrying.")
    return {"postId": post["_id"], "status": status, "replay": replay}


def _metrics(data):
    if not isinstance(data, dict):
        raise PostZenError("Missing analytics.")
    return {name: data[name] for name in _METRICS
            if type(data.get(name)) in (int, float) and 0 <= data[name] <= 1e18}


def report(profile, *, analytics=False, page=1, limit=20):
    """Only expose identifiers, timestamps, state and counters, never remote post text."""
    _profile(profile)
    if not 1 <= limit <= 100 or page < 1:
        raise PostZenError("Use page >= 1 and limit 1..100.")
    path = "/v1/analytics" if analytics else "/v1/posts"
    data = postzen._request(path + "?" + urlencode({"profileId": profile, "page": page, "limit": limit}))
    if not isinstance(data.get("posts"), list):
        raise PostZenError("Missing post list.")
    result = {"page": page, "posts": []}
    for row in data["posts"]:
        if not isinstance(row, dict):
            raise PostZenError("Malformed post.")
        item = {"id": row.get("postId" if analytics else "_id"), "status": row.get("status"),
                "scheduledFor": row.get("scheduledFor")}
        if analytics:
            item.update(metrics=_metrics(row.get("analytics")), sync=row.get("syncStatus"),
                        publishedAt=row.get("publishedAt"))
        result["posts"].append(item)
    if analytics:
        overview = data.get("overview")
        if not isinstance(overview, dict):
            raise PostZenError("Missing analytics overview.")
        result.update(totals=_metrics(overview.get("totals")), truncated=data.get("truncated") is not False)
    return result


def suggest(loop: CognitiveLoop, profile, brief, targets, media, *, when, title=None, privacy="private"):
    """Explicit opt-in. Only counters and the operator brief enter the cognitive loop."""
    plan(profile, targets, brief, media, when=when, title=title, privacy=privacy)
    stats = report(profile, analytics=True)
    platforms = sorted({target.split(":")[0] for target in targets})
    prompt = ("Write only a proposed social post for " + ", ".join(platforms)
              + ". Use the brief's language. Do not include private details. "
              "PostZen aggregate counters (zero may mean unavailable, sample may be partial): "
              + json.dumps(stats["totals"]) + "\nBrief: " + brief)
    turn = loop.turn(prompt, use_cognition=True)
    if turn.blocked or not turn.response:
        raise PostZenError("No cognitive proposal available.")
    return plan(profile, targets, turn.response.text, media, when=when, title=title, privacy=privacy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("history", "analytics"):
        read = actions.add_parser(name)
        read.add_argument("--page", type=int, default=1)
        read.add_argument("--limit", type=int, default=20)
    for name in ("preview", "send"):
        write = actions.add_parser(name)
        write.add_argument("--target", action="append", required=True)
        write.add_argument("--media", action="append", default=[])
        write.add_argument("--when", required=True, help="now or ISO 8601 timestamp with offset")
        write.add_argument("--youtube-title")
        write.add_argument("--youtube-privacy", choices=["private", "unlisted", "public"], default="private")
        write.add_argument("--file", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action in ("history", "analytics"):
            output = report(args.profile, analytics=args.action == "analytics", page=args.page, limit=args.limit)
        else:
            text = args.file.read_text(encoding="utf-8-sig").rstrip("\r\n")
            params = (args.profile, args.target, text, args.media)
            options = dict(when=args.when, title=args.youtube_title, privacy=args.youtube_privacy)
            body, digest = plan(*params, **options)
            print(json.dumps({"profile": args.profile, "plan": json.loads(body), "confirmation": digest}, indent=2))
            if args.action == "preview":
                return
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise PostZenError("Interactive approval required.")
            verb = "PUBLISH" if args.when == "now" else "SCHEDULE"
            if input(f"Type {verb} and the first 12 confirmation characters separated by a space: ") != (
                    verb + " " + digest[:12]):
                raise PostZenError("Canceled.")
            output = deliver(*params, confirmation=digest, **options)
        print(json.dumps(output, indent=2))
    except PostZenError as error:
        parser.exit(1, str(error) + "\n")
    except (OSError, EOFError, UnicodeError):
        parser.exit(1, "Check the UTF-8 input file and terminal. Check PostZen before retrying.\n")


if __name__ == "__main__":
    main()
