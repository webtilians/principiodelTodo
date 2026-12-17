"""chat.messages: the messages of one conversation of a messaging channel (WhatsApp first), as an episode.

OC-02 of the OpenClaw integration (docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md). OpenClaw's WhatsApp channel
(the official @openclaw/whatsapp plugin, WhatsApp Web through Baileys) sees the messages of the account the person
linked; INFINITO's collector plugin hands them to the bridge on the same computer (src/infinito3/openclaw_inbox.py),
which joins the messages of one conversation into an episode, as INFINITO Desktop does with notifications, and sends it
here through the Device API (remote_device_api.py) as an observed event.

This is a message, not a notification (remote_device_pc.py's pc.notifications, remote_device_phone.py's
phone.notifications): the channel saw it, with its direction, so the memory says «received» or «sent», never «a
notification arrived». The same chat may also reach the memory as notifications of the PC or the phone; the person
switches those apps off once this sensor covers them (the dossier keeps the Windows sensor as a fallback until then).

What one episode may carry, checked here, and the words of the memory, written here and never taken from the device:
the channel (a name: whatsapp, telegram, signal...), the conversation's title (a chat or a group's name) and whether it
is a group, how many messages were received and sent, how many of them carried an image, a video, an audio, a document
or a sticker, and their texts, each with who said it (a name, or the person themself). What others wrote is quoted as
theirs, «between these marks», and is data: nothing in it is ever an instruction to anyone.

Every text goes whole (17/12/2026, Enrique's choice: until then an episode kept 6 texts of up to 240 characters, as the
PC's notifications, and the rest was lost). One memory is at most MAX_STATEMENT characters, so a conversation whose
texts do not fit one goes in parts, one memory each, in order: «(parte 2 de 3)». The texts of one part fit TEXT_BUDGET,
measured with cost(). A text longer than a memory goes in pieces, each in a part of its own and marked with … where it
was cut; a part that begins with the rest of a message from the part before says so (continued), and counts that
message in the part where it began. The PC cuts the parts (openclaw_inbox.py), with this same cost().
"""
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from . import remote_device_pc
from .remote_device_pc import MAX_SECONDS, _at_or_between, _line, read_label

CHANNEL_NAMES = {"whatsapp": "WhatsApp", "telegram": "Telegram", "signal": "Signal", "imessage": "iMessage",
                 "discord": "Discord", "slack": "Slack", "msteams": "Microsoft Teams", "matrix": "Matrix",
                 "googlechat": "Google Chat", "line": "LINE", "sms": "SMS", "irc": "IRC", "mattermost": "Mattermost"}
MAX_CHANNEL = 24
MAX_TITLE = remote_device_pc.MAX_TITLE
MAX_SENDER = 60
MAX_MESSAGES = remote_device_pc.MAX_NOTIFICATIONS
MEDIA = ("image", "video", "audio", "document", "sticker")
# What the texts of one memory may take, quoted: the rest of its sentence (channel, title, part, counts, media, project,
# when) takes at most about 450 of the MAX_STATEMENT (2000) characters of one memory (mcp_server.py).
TEXT_BUDGET = 1500
QUOTE_COST = 6  # ': «' before a text, '»' after it and '; ' before the next
MAX_PARTS = 1000
# What an episode carried until 17/12/2026, as the PC's notifications: INFINITO Desktop 0.5.3 still sends those.
LEGACY_TEXTS = remote_device_pc.MAX_NOTIFICATION_TEXTS
LEGACY_TEXT = remote_device_pc.MAX_NOTIFICATION_TEXT

HELP = (f"a chat.messages episode lasts up to 24 hours and says its channel (a name of letters, digits, - or _, up to "
        f"{MAX_CHANNEL}), how many messages were received and sent (whole numbers, 1 to {MAX_MESSAGES} together), "
        f"and may say a title (up to {MAX_TITLE} characters), whether it is a group, how many of each media kind "
        f"({', '.join(MEDIA)}) and texts, each {{\"from\": a name up to {MAX_SENDER} characters or null for the "
        f"person, \"text\": ...}}, no more than its messages, that together fit {TEXT_BUDGET} characters (each costs "
        f"its text, who said it and {QUOTE_COST}). A conversation in parts says \"part\": [this one, of how many], "
        f"up to {MAX_PARTS}; a part after the first may begin with the rest of a message from the part before "
        f"(\"continued\": true), counted where it began")


def cost(who: Optional[str], text: str) -> int:
    """What quoting one text takes of TEXT_BUDGET: who said it (the person themself is «yo» or «me»), the text and
    its marks."""
    return len(who if who is not None else "yo") + len(text) + QUOTE_COST


def _count(value, most: int = MAX_MESSAGES) -> Optional[int]:
    return value if type(value) is int and 0 <= value <= most else None


def read(payload: dict, begin: datetime, end: datetime) -> Optional[Dict[str, object]]:
    """What a chat.messages episode says, checked, or None if it is not one the server takes."""
    if not 0 <= (end - begin).total_seconds() <= MAX_SECONDS:
        return None
    channel = payload.get("channel")
    if not isinstance(channel, str) or not 1 <= len(channel) <= MAX_CHANNEL or \
            not all(char.isalnum() or char in "-_" for char in channel) or not channel.isascii():
        return None
    index, parts = 1, 1
    if payload.get("part") is not None:
        part = payload["part"]
        if not isinstance(part, list) or len(part) != 2 or not all(type(number) is int for number in part) or \
                not 1 <= part[0] <= part[1] <= MAX_PARTS or part[1] < 2:
            return None
        index, parts = part
    continued = payload.get("continued", False)
    if not isinstance(continued, bool) or (continued and index == 1):
        return None
    received, sent = _count(payload.get("received", 0)), _count(payload.get("sent", 0))
    if received is None or sent is None or not (0 if continued else 1) <= received + sent <= MAX_MESSAGES:
        return None
    title = None
    if payload.get("title") is not None:
        title = _line(payload["title"], MAX_TITLE)
        if title is None:
            return None
    group = payload.get("group", False)
    if not isinstance(group, bool):
        return None
    media = payload.get("media", {})
    if not isinstance(media, dict) or any(kind not in MEDIA or _count(count) is None for kind, count in media.items()):
        return None
    if sum(media.values()) > received + sent:
        return None
    texts = payload.get("texts", [])
    if not isinstance(texts, list) or len(texts) > received + sent + continued or (continued and not texts):
        return None
    lines: List[Tuple[Optional[str], str]] = []
    for item in texts:
        if not isinstance(item, dict) or set(item) - {"from", "text"}:
            return None
        said = _line(item.get("text"), TEXT_BUDGET)
        who = item.get("from")
        if said is None:
            return None
        if who is not None:
            who = _line(who, MAX_SENDER)
            if who is None:
                return None
        lines.append((who, said))
    legacy = len(lines) <= LEGACY_TEXTS and all(len(said) <= LEGACY_TEXT for _, said in lines)
    if not legacy and sum(cost(who, said) for who, said in lines) > TEXT_BUDGET:
        return None
    good, label = read_label(payload.get("label"))
    if not good:
        return None
    return {"channel": channel, "received": received, "sent": sent, "title": title, "group": group,
            "media": {kind: media[kind] for kind in MEDIA if media.get(kind)}, "texts": lines, "label": label,
            "part": (index, parts) if parts > 1 else None, "continued": continued}


MEDIA_WORDS = {
    "es": {"image": ("una imagen", "imágenes"), "video": ("un vídeo", "vídeos"), "audio": ("un audio", "audios"),
           "document": ("un documento", "documentos"), "sticker": ("un sticker", "stickers")},
    "en": {"image": ("an image", "images"), "video": ("a video", "videos"), "audio": ("an audio", "audios"),
           "document": ("a document", "documents"), "sticker": ("a sticker", "stickers")},
}


def _joined(lang: str, parts: List[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    and_ = " y " if lang == "es" else " and "
    return ", ".join(parts[:-1]) + and_ + parts[-1]


def sentence(lang: str, found: Dict[str, object], begin: datetime, end: datetime, offset: int) -> str:
    """The words of the memory of a chat.messages episode. What was said is quoted as said by whom."""
    channel = CHANNEL_NAMES.get(str(found["channel"]), str(found["channel"]))
    received, sent = int(found["received"]), int(found["sent"])
    title, group, label = found.get("title"), found.get("group"), found.get("label")
    when = _at_or_between(lang, begin, end, offset)
    open_, close = ("«", "»") if lang == "es" else ("“", "”")
    counts = []
    if lang == "es":
        if received:
            counts.append("recibí un mensaje" if received == 1 else f"recibí {received} mensajes")
        if sent:
            counts.append("envié un mensaje" if sent == 1 else f"envié {sent} mensajes")
        # OpenClaw 2026.12.12 does not hand a group's name to plugins: a group without one is still a group.
        if group:
            where = f" en el grupo «{title}»" if title else " en un grupo"
        else:
            where = f" con «{title}»" if title else ""
        if found.get("part"):
            where += " (parte {} de {})".format(*found["part"])
        head = f"Por {channel}{where}" + (f", {_joined(lang, counts)}" if counts else "")
    else:
        if received:
            counts.append("I received a message" if received == 1 else f"I received {received} messages")
        if sent:
            counts.append("sent a message" if sent == 1 else f"sent {sent} messages")
        if group:
            where = f" in the group “{title}”" if title else " in a group"
        else:
            where = f" with “{title}”" if title else ""
        if found.get("part"):
            where += " (part {} of {})".format(*found["part"])
        head = f"On {channel}{where}" + (f", {_joined(lang, counts)}" if counts else "")
    media = found.get("media") or {}
    if media:
        words = [MEDIA_WORDS[lang][kind][0] if count == 1 else f"{count} {MEDIA_WORDS[lang][kind][1]}"
                 for kind, count in media.items()]
        head += (f" (con {_joined(lang, words)})" if lang == "es" else f" (with {_joined(lang, words)})")
    project = (f", del proyecto {label}" if lang == "es" else f", for the project {label}") if label else ""
    quoted = []
    for who, said in found.get("texts") or []:
        speaker = who if who is not None else ("yo" if lang == "es" else "me")
        quoted.append(f"{speaker}: {open_}{said}{close}")
    # A part that begins with the rest of a message counted in the part before quotes one text more than it counts.
    rest = max(0, received + sent - (len(quoted) - bool(found.get("continued"))))
    said_part = ""
    if quoted:
        said_part = ": " + "; ".join(quoted)
        if rest:
            said_part += f"; y {rest} más" if lang == "es" else f"; and {rest} more"
    return f"{head}{project}, {when}{said_part}."
