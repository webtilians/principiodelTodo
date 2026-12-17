"""OC-02: the inbox of INFINITO's passive collector on this computer, between OpenClaw and INFINITO Desktop.

INFINITO's plugin for OpenClaw (integrations/openclaw/plugins/infinito-collector) sees each message of the channels it
is given (WhatsApp first, through the official @openclaw/whatsapp plugin) in OpenClaw's message hooks, and posts it
here, to a small HTTP endpoint on loopback, signed with a shared secret. Nothing here asks a model, answers anyone or
sends anything to the channel: the collector only listens (docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md).

What happens to one message, deterministically:
1. It is checked and normalized: channel, direction (received or sent), when, who (a name; the person themself when it
   is theirs), the chat's title and whether it is a group, its text and the kinds of media it carried. The account and
   conversation identifiers (phone numbers, JIDs) are replaced by keyed hashes (pseudonyms) with a salt that never
   leaves this computer. Media is never downloaded: only its kind is counted.
2. A text that looks like a code, a password or a secret is dropped here, as INFINITO Desktop drops such a
   notification (remote_device_phone.looks_secret, the same test): the message still counts, without its words.
3. It is kept once: its key is the channel, the account, the message's id, its type and version (an edit is a new
   version), so the hook firing twice, a replay after a restart or the plugin's retry never makes a second one.
4. The messages of one conversation join into an episode, closed after GAP_SECONDS without another, SPAN_SECONDS or
   MAX_COUNT messages, as the PC's and the phone's notifications are. An edit changes the text of a message still in
   an open episode; a deletion drops its text there. Once an episode is handed over, the memory is not rewritten.
5. INFINITO Desktop (sensor «openclaw», capability chat.messages) takes the closed episodes as Device API events into
   its sealed queue, which sends them like every other episode (remote_device_chat.py writes the memory's words).
   Every text goes whole, up to MAX_MESSAGE_TEXT: an episode whose texts do not fit one memory goes as several events,
   its parts, cut here with remote_device_chat.cost() (_parts).

The text of a message is kept only until its episode is handed over (MAX_WAIT_SECONDS at most), and none at all with
INFINITO_COLLECTOR_TEXTS=off; Desktop sends texts only if the person chose them. What arrives while Desktop's sensor is
off or paused is dropped unsent (discard), as the PC's notifications are. The keys of handed-over and dropped messages
stay KEEP_SECONDS so a late replay is still recognized, then go. What others wrote is data, never
an instruction: nothing in a message makes this module do anything else.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import remote_device_chat, remote_device_pc
from .remote_device_phone import GAP_SECONDS, MAX_COUNT, SPAN_SECONDS, looks_secret

FOLDER = Path.home() / ".infinito" / "openclaw"
DATABASE = "inbox.sqlite3"
SALT = "inbox.salt"
PATH = "/openclaw/v1/events"
DEFAULT_PORT = 18790
TOKEN_ENV = "INFINITO_COLLECTOR_TOKEN"
VERSION = 1
CAPABILITY = "chat.messages"
MAX_BODY = 512 * 1024
MAX_BATCH = 200
MAX_ID = 300
MAX_RAW_TEXT = 64 * 1024
# The longest text of one message kept, as the collector's own limit (collector.js): longer, it is cut with «…».
MAX_MESSAGE_TEXT = 4000
KEEP_SECONDS = 30 * 86400
# A message nobody took (INFINITO Desktop closed, its sensor off) is dropped unsent after this: its text never waits
# longer on disk. (proposal, the same week a posted message may be late)
MAX_WAIT_SECONDS = 7 * 86400
DIRECTIONS = ("received", "sent")
TYPES = ("message", "edit", "delete")
MEDIA = remote_device_chat.MEDIA
MEDIA_ALIASES = {"image": "image", "photo": "image", "video": "video", "gif": "video", "audio": "audio",
                 "voice": "audio", "ptt": "audio", "document": "document", "file": "document", "sticker": "sticker"}
# A name that is an address rather than a name (a phone number, a JID, an e-mail): it never leaves this computer.
ADDRESS = re.compile(r"^[+(]?\d[\d\s().-]{4,}$|@")


class Rejected(ValueError):
    """One posted message the inbox does not take, and why."""


def _text(value: Any, most: int) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise Rejected("a text field is a string")
    if len(value) > MAX_RAW_TEXT:
        raise Rejected("a text over 64 KiB")
    line = remote_device_pc.clean_line(value)
    if not line:
        return None
    return line if len(line) <= most else line[:most - 1] + "…"


def _name(value: Any, most: int) -> Optional[str]:
    """A person's or a chat's name, or None when it is missing or is an address (a number a contact was not saved
    under, a JID): the memory says who by name, never by number."""
    name = _text(value, most)
    return None if name is None or ADDRESS.search(name) else name


def _identifier(raw: dict, name: str, required: bool = True) -> Optional[str]:
    value = raw.get(name)
    if value is None and not required:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID or not value.isprintable():
        raise Rejected(f"{name} is 1 to {MAX_ID} printable characters")
    return value


def pseudonym(salt: bytes, kind: str, value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return hmac.new(salt, f"{kind}\n{value}".encode("utf-8"), hashlib.sha256).hexdigest()[:20]


def normalize(raw: Any, *, salt: bytes, now: float, keep_texts: bool = True) -> dict:
    """One message as the plugin posted it, checked and normalized; Rejected says why not. keep_texts False keeps
    no text at all, not even until the episode is handed over."""
    if not isinstance(raw, dict):
        raise Rejected("a message is a JSON object")
    if raw.get("v") != VERSION:
        raise Rejected(f"this inbox takes version {VERSION}")
    channel = raw.get("channel")
    if not isinstance(channel, str) or not 1 <= len(channel) <= remote_device_chat.MAX_CHANNEL or \
            not channel.isascii() or not all(char.isalnum() or char in "-_" for char in channel):
        raise Rejected("channel is a short name such as whatsapp")
    direction = raw.get("direction")
    if direction not in DIRECTIONS:
        raise Rejected(f"direction is one of {', '.join(DIRECTIONS)}")
    kind = raw.get("type", "message")
    if kind not in TYPES:
        raise Rejected(f"type is one of {', '.join(TYPES)}")
    message_id = _identifier(raw, "message_id")
    conversation_id = _identifier(raw, "conversation_id")
    account_id = _identifier(raw, "account_id", required=False) or "default"
    at = raw.get("timestamp")
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        raise Rejected("timestamp is milliseconds since 1970")
    at = at / 1000.0
    if not (now - 7 * 86400 <= at <= now + 300):
        raise Rejected("timestamp is more than a week old or ahead of this clock")
    version = raw.get("version", 0)
    if isinstance(version, bool) or not isinstance(version, (int, str)) or len(str(version)) > 40:
        raise Rejected("version is a number or a short string")
    from_me = raw.get("from_me", direction == "sent")
    if not isinstance(from_me, bool):
        raise Rejected("from_me is true or false")
    group = raw.get("is_group", False)
    if not isinstance(group, bool):
        raise Rejected("is_group is true or false")
    media = raw.get("media", [])
    if not isinstance(media, list) or len(media) > 50:
        raise Rejected("media is a list of kinds")
    kinds = []
    for item in media:
        name = item.get("kind") if isinstance(item, dict) else item
        if isinstance(name, str):
            kinds.append(MEDIA_ALIASES.get(name.lower().split("/")[0], "document"))
    text = _text(raw.get("text"), MAX_MESSAGE_TEXT)
    dropped = None
    if text and looks_secret(text):
        text, dropped = None, "secret"
    elif text and not keep_texts:
        text, dropped = None, "texts_off"
    sender = None if from_me else _name(raw.get("sender_name"), remote_device_chat.MAX_SENDER)
    title = _name(raw.get("chat_title"), remote_device_chat.MAX_TITLE)
    key = hashlib.sha256(f"{channel}\n{account_id}\n{message_id}\n{kind}\n{version}".encode("utf-8")).hexdigest()[:32]
    return {"key": key, "source": "openclaw", "channel": channel, "account": pseudonym(salt, "account", account_id),
            "conversation": pseudonym(salt, "conversation", f"{account_id}\n{conversation_id}"),
            "message": pseudonym(salt, "message", f"{account_id}\n{message_id}"), "type": kind,
            "direction": "sent" if from_me else direction, "from_me": from_me, "sender": sender, "title": title,
            "group": group, "at": at, "received_at": now, "text": text, "text_dropped": dropped,
            "media": kinds}


class Inbox:
    """The durable queue of normalized messages and their episodes, in one SQLite file, one writer at a time."""

    def __init__(self, folder: Optional[Path] = None, keep_texts: bool = True):
        self.keep_texts = keep_texts
        self.folder = self.where(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / DATABASE
        self.lock = threading.Lock()
        self.salt = self._salt()
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS messages (
                    key TEXT PRIMARY KEY, conversation TEXT NOT NULL, message TEXT NOT NULL, type TEXT NOT NULL,
                    at REAL NOT NULL, received_at REAL NOT NULL, state TEXT NOT NULL, episode TEXT, body TEXT);
                CREATE INDEX IF NOT EXISTS messages_open ON messages (state, conversation, at);
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY, made REAL NOT NULL, state TEXT NOT NULL, event TEXT NOT NULL);
            """)

    @staticmethod
    def where(folder: Optional[Path] = None) -> Path:
        return Path(folder or os.environ.get("INFINITO_OPENCLAW_STATE") or FOLDER)

    @classmethod
    def present(cls, folder: Optional[Path] = None) -> bool:
        """Whether the collector ever ran on this PC: INFINITO Desktop opens no inbox (makes no file) until then."""
        return (cls.where(folder) / DATABASE).is_file()

    def _salt(self) -> bytes:
        path = self.folder / SALT
        try:
            data = path.read_bytes()
            if len(data) == 32:
                return data
        except FileNotFoundError:
            pass
        data = secrets.token_bytes(32)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(path)
        return data

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    def accept(self, raws: Iterable[Any], now: float) -> dict:
        """Keep each posted message once. Returns how many were new, already there, and refused (with why)."""
        accepted, duplicates, refused = 0, 0, []
        with self.lock, self._db() as db:
            db.execute("UPDATE messages SET state='dropped', body=NULL WHERE state='new' AND received_at < ?",
                       (now - MAX_WAIT_SECONDS,))
            for index, raw in enumerate(raws):
                try:
                    found = normalize(raw, salt=self.salt, now=now, keep_texts=self.keep_texts)
                except Rejected as why:
                    refused.append({"index": index, "reason": str(why)})
                    continue
                body = json.dumps(found, ensure_ascii=False)
                cursor = db.execute("INSERT OR IGNORE INTO messages (key, conversation, message, type, at, "
                                    "received_at, state, body) VALUES (?, ?, ?, ?, ?, ?, 'new', ?)",
                                    (found["key"], found["conversation"], found["message"], found["type"],
                                     found["at"], now, body))
                if cursor.rowcount:
                    accepted += 1
                else:
                    duplicates += 1
        return {"accepted": accepted, "duplicates": duplicates, "refused": refused}

    def discard(self, before: float) -> int:
        """Drops, unsent, every waiting message that arrived before this moment: INFINITO Desktop's sensor was off or
        paused then, so nothing it would have seen is ever recorded. Their keys stay, so a replay is still known."""
        with self.lock, self._db() as db:
            return db.execute("UPDATE messages SET state='dropped', body=NULL WHERE state='new' AND received_at < ?",
                              (before,)).rowcount

    def waiting(self) -> int:
        with self._db() as db:
            return db.execute("SELECT COUNT(*) FROM messages WHERE state='new'").fetchone()[0]

    def take_closed(self, device_id: str, now: float, *, texts: bool, zone=None,
                    flush: bool = False) -> List[dict]:
        """The Device API events of the episodes that closed, marked as handed over in the same transaction: a
        caller that loses them (it crashed before queueing) is the only way one goes missing, and the caller's queue
        is durable. flush closes every open episode (a pause, the app closing)."""
        events: List[dict] = []
        with self.lock, self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                rows = db.execute("SELECT key, conversation, message, type, at, body FROM messages WHERE state='new' "
                                  "ORDER BY conversation, at, received_at").fetchall()
                by_conversation: Dict[str, List[dict]] = {}
                for key, conversation, message, kind, at, body in rows:
                    item = json.loads(body)
                    by_conversation.setdefault(conversation, []).append(item)
                for conversation, items in by_conversation.items():
                    for episode in _episodes(items):
                        closes = flush or now - episode["last"] >= GAP_SECONDS or \
                            episode["last"] - episode["first"] >= SPAN_SECONDS or len(episode["messages"]) >= MAX_COUNT
                        if not closes:
                            continue
                        made = _events(episode, device_id, texts=texts, zone=zone)
                        for event in made:
                            db.execute("INSERT OR IGNORE INTO episodes (id, made, state, event) VALUES "
                                       "(?, ?, 'handed', ?)", (event["event_id"], now,
                                                               json.dumps({"id": event["event_id"]})))
                        events.extend(made)
                        keys = [item["key"] for item in episode["all"]]
                        db.executemany("UPDATE messages SET state='handed', episode=?, body=NULL WHERE key=?",
                                       [(made[0]["event_id"] if made else None, key) for key in keys])
                db.execute("DELETE FROM messages WHERE state IN ('handed', 'dropped') AND received_at < ?",
                           (now - KEEP_SECONDS,))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return events

    def stats(self) -> dict:
        with self._db() as db:
            states = dict(db.execute("SELECT state, COUNT(*) FROM messages GROUP BY state").fetchall())
            episodes = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        return {"messages": states, "episodes_handed": episodes, "path": str(self.path)}


def _episodes(items: List[dict]) -> List[dict]:
    """The messages of one conversation, in time order, cut where GAP_SECONDS pass without one, where SPAN_SECONDS
    or MAX_COUNT are reached. Edits and deletions change the message they name, in the same episode or none."""
    episodes: List[dict] = []
    current: Optional[dict] = None
    for item in items:
        if item["type"] in ("edit", "delete"):
            target = next((message for episode in episodes + ([current] if current else [])
                           for message in episode["messages"] if message["message"] == item["message"]), None)
            if target is not None:
                if item["type"] == "delete":
                    target["text"], target["deleted"] = None, True
                elif item.get("text") is not None or item.get("text_dropped"):
                    target["text"], target["edited"] = item.get("text"), True
            if current is not None:
                current["all"].append(item)
            else:
                episodes.append({"first": item["at"], "last": item["at"], "messages": [], "all": [item]})
            continue
        if current is None or item["at"] - current["last"] >= GAP_SECONDS or \
                item["at"] - current["first"] >= SPAN_SECONDS or len(current["messages"]) >= MAX_COUNT:
            current = {"first": item["at"], "last": item["at"], "messages": [], "all": []}
            episodes.append(current)
        current["messages"].append(dict(item))
        current["all"].append(item)
        current["last"] = max(current["last"], item["at"])
    return episodes


def _iso(at: float, zone) -> str:
    moment = datetime.fromtimestamp(at, timezone.utc)
    return (moment.astimezone(zone) if zone is not None else moment.astimezone()).isoformat()


def _pieces(who: Optional[str], text: str) -> List[str]:
    """One text as it is quoted: whole when it fits one memory, else in pieces that each fill one, cut at a space
    when there is one near the end, and marked with … where they were cut."""
    room = remote_device_chat.TEXT_BUDGET - remote_device_chat.cost(who, "")
    if len(text) <= room:
        return [text]
    size, rest, pieces = room - 2, text, []
    while rest:
        if len(rest) <= size:
            piece, rest = rest, ""
        else:
            cut = rest.rfind(" ", size * 2 // 3, size + 1)
            cut = cut if cut > 0 else size
            piece, rest = rest[:cut].rstrip(), rest[cut:].lstrip()
        pieces.append(piece)
    return [("…" if index else "") + piece + ("…" if index < len(pieces) - 1 else "")
            for index, piece in enumerate(pieces)]


def _parts(messages: List[dict], texts: bool) -> List[dict]:
    """The messages of one episode, in order, cut into parts whose texts fit one memory (remote_device_chat.cost and
    TEXT_BUDGET, the server's own measure). A message counts in the part where its text begins; the rest of a text too
    long for one memory goes in the parts after it, each one «continued»."""
    def new(continued: bool = False) -> dict:
        return {"messages": [], "said": [], "used": 0, "times": [], "continued": continued}

    parts = [new()]
    for message in messages:
        part = parts[-1]
        text = message.get("text") if texts else None
        if not text:
            part["messages"].append(message)
            part["times"].append(message["at"])
            continue
        who = message.get("sender") if not message["from_me"] else None
        pieces = _pieces(who, text)
        cost = remote_device_chat.cost(who, pieces[0])
        if part["said"] and part["used"] + cost > remote_device_chat.TEXT_BUDGET:
            part = new()
            parts.append(part)
        part["messages"].append(message)
        part["times"].append(message["at"])
        part["said"].append({"from": who, "text": pieces[0]})
        part["used"] += cost
        for piece in pieces[1:]:
            part = new(continued=True)
            part["times"].append(message["at"])
            part["said"].append({"from": who, "text": piece})
            part["used"] = remote_device_chat.cost(who, piece)
            parts.append(part)
    return parts


def _events(episode: dict, device_id: str, *, texts: bool, zone=None) -> List[dict]:
    """A closed episode as Device API events of chat.messages: one, or its parts in order when its texts do not fit
    one memory. Nothing for an episode with no message left (only edits or deletions of messages already handed
    over)."""
    messages = episode["messages"]
    if not messages:
        return []
    last = messages[-1]
    title = next((message["title"] for message in reversed(messages) if message.get("title")), None)
    group = bool(last.get("group"))
    senders = {message["sender"] for message in messages if message.get("sender") and not message["from_me"]}
    if title is None and not group and len(senders) == 1:
        title = senders.pop()  # a chat with one person, by the name they go by: «with «Ana»»
    parts = _parts(messages, texts)
    keys = "\n".join(item["key"] for item in episode["all"])
    events = []
    for index, part in enumerate(parts, 1):
        received = sum(1 for message in part["messages"] if message["direction"] == "received")
        media: Dict[str, int] = {}
        for message in part["messages"]:  # one kind per message, its first: the server counts messages, not files
            if message.get("media"):
                kind = message["media"][0]
                media[kind] = media.get(kind, 0) + 1
        payload = {"channel": last["channel"], "received": received, "sent": len(part["messages"]) - received,
                   "group": group, "texts": part["said"]}
        if title:
            payload["title"] = title
        if media:
            payload["media"] = media
        if len(parts) > 1:
            payload["part"] = [index, len(parts)]
            first, final = min(part["times"]), max(part["times"])
        else:
            first, final = episode["first"], episode["last"]
        if part["continued"]:
            payload["continued"] = True
        # One part keeps the id an episode always had, so a replay from before parts is still the same event.
        digest = hashlib.sha256((keys if len(parts) == 1 else f"{keys}\n{index}/{len(parts)}").encode("utf-8"))
        events.append({"v": 1, "event_id": f"oc-{digest.hexdigest()[:40]}", "device_id": device_id,
                       "capability": CAPABILITY, "type": "episode", "origin": "observed",
                       "observed_from": _iso(first, zone), "observed_to": _iso(final, zone), "payload": payload})
    return events


# The endpoint the plugin posts to: loopback only, one shared secret.

def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def make_server(inbox: Inbox, token: str, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                clock=None) -> ThreadingHTTPServer:
    if not _is_loopback(host):
        raise ValueError("the inbox listens only on loopback")
    if len(token) < 24:
        raise ValueError("the collector's token is at least 24 characters")
    import time as _time

    now = clock or _time.time
    expected = f"Bearer {token}".encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "INFINITO-inbox/1"

        def log_message(self, *_args) -> None:  # no message content, ever, in a log
            pass

        def _answer(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._answer(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not _is_loopback(self.client_address[0]):
                return self._answer(403, {"error": "loopback_only"})
            if self.path != PATH:
                return self._answer(404, {"error": "not_found"})
            given = self.headers.get("Authorization", "").encode("utf-8")
            if not hmac.compare_digest(given, expected):
                return self._answer(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._answer(400, {"error": "bad_length"})
            if not 0 < length <= MAX_BODY:
                return self._answer(413, {"error": "too_large"})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._answer(400, {"error": "bad_json"})
            raws = body.get("events") if isinstance(body, dict) and "events" in body else [body]
            if not isinstance(raws, list) or len(raws) > MAX_BATCH:
                return self._answer(400, {"error": f"events is a list of up to {MAX_BATCH}"})
            self._answer(200, inbox.accept(raws, now()))

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m infinito3.openclaw_inbox",
                                     description="INFINITO's passive collector inbox for OpenClaw (OC-02)")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="listen on loopback for the collector plugin")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    commands.add_parser("status", help="how many messages wait and how many episodes were handed over")
    args = parser.parse_args(argv)
    inbox = Inbox(keep_texts=os.environ.get("INFINITO_COLLECTOR_TEXTS", "on").lower() not in ("0", "off", "no"))
    if args.command == "status":
        sys.stdout.write(json.dumps(inbox.stats(), indent=1) + "\n")
        return 0
    token = os.environ.get(TOKEN_ENV, "")
    try:
        server = make_server(inbox, token, port=args.port)
    except ValueError as error:
        sys.stderr.write(f"{error} (set {TOKEN_ENV})\n")
        return 2
    sys.stdout.write(f"INFINITO inbox on http://127.0.0.1:{args.port}{PATH}\n")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
