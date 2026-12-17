"""OC-02: INFINITO's passive collector for OpenClaw's WhatsApp channel, without OpenClaw or WhatsApp.

The collector plugin's logic runs in Node (integrations/openclaw/plugins/infinito-collector, node --test); here the
inbox on the PC (src/infinito3/openclaw_inbox.py), the chat.messages capability of the Device API and the chats sensor
of INFINITO Desktop, and, if Node is installed, the plugin posting to a real inbox. The live acceptance (a gateway, a
test account, 30 or more real events) is the checklist of docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md.
"""
import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.infinito3 import openclaw_inbox, remote_device_chat, remote_devices
from src.infinito3.openclaw_inbox import GAP_SECONDS, Inbox, Rejected, normalize

MADRID = timezone(timedelta(hours=1))
DEVICE = "3b1e2f60-1c2d-4e5f-8a9b-0c1d2e3f4a5b"
BASE = datetime(2026, 12, 15, 18, 0, tzinfo=MADRID).timestamp()
PHONE = "34600000000@s.whatsapp.net"
SALT = b"s" * 32
TOKEN = "k" * 32
ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "integrations" / "openclaw" / "plugins" / "infinito-collector"


def message(at=BASE, **extra) -> dict:
    raw = {"v": 1, "channel": "whatsapp", "direction": "received", "message_id": "M1", "conversation_id": PHONE,
           "account_id": "test", "timestamp": int(at * 1000), "sender_name": "Ana", "text": "¿Vienes a cenar?"}
    raw.update(extra)
    return raw


def a_chat(inbox: Inbox, start=BASE, tag="A") -> None:
    """Two messages from Ana and one answer with a photo, a minute apart."""
    said = inbox.accept([message(start, message_id=f"{tag}1"),
                         message(start + 60, message_id=f"{tag}2", text="Trae pan"),
                         message(start + 120, message_id=f"{tag}3", direction="sent", from_me=True, text="Voy",
                                 media=[{"kind": "image"}])], now=start + 121)
    assert said == {"accepted": 3, "duplicates": 0, "refused": []}


def between(event):
    return (datetime.fromisoformat(event["observed_from"]), datetime.fromisoformat(event["observed_to"]))


# The inbox: what it keeps of a message, and what never.

def test_a_message_keeps_no_number_and_the_same_chat_has_the_same_pseudonym():
    found = normalize(message(sender_name="+34 600 00 00 00", chat_title=PHONE), salt=SALT, now=BASE + 1)
    kept = json.dumps(found)
    assert "600" not in kept and "whatsapp.net" not in kept and "test" not in kept.replace("text", "")
    assert found["sender"] is None and found["title"] is None
    again = normalize(message(message_id="M2"), salt=SALT, now=BASE + 1)
    assert again["conversation"] == found["conversation"] and again["message"] != found["message"]
    assert normalize(message(), salt=b"o" * 32, now=BASE + 1)["conversation"] != found["conversation"]
    assert found["sender"] is None and normalize(message(), salt=SALT, now=BASE + 1)["sender"] == "Ana"
    assert normalize(message(sender_name="ana@example.com"), salt=SALT, now=BASE + 1)["sender"] is None


@pytest.mark.parametrize("change, why", [
    ({"v": 2}, "version 1"),
    ({"channel": "whats app"}, "channel"),
    ({"channel": "w" * 30}, "channel"),
    ({"direction": "forwarded"}, "direction"),
    ({"type": "reaction"}, "type"),
    ({"message_id": ""}, "message_id"),
    ({"message_id": "x" * 301}, "message_id"),
    ({"conversation_id": None}, "conversation_id"),
    ({"timestamp": "ayer"}, "timestamp"),
    ({"timestamp": True}, "timestamp"),
    ({"timestamp": int((BASE - 8 * 86400) * 1000)}, "a week old"),
    ({"timestamp": int((BASE + 3600) * 1000)}, "ahead"),
    ({"from_me": "yes"}, "from_me"),
    ({"is_group": 1}, "is_group"),
    ({"media": "image"}, "media"),
    ({"text": 42}, "string"),
    ({"text": "x" * (70 * 1024)}, "64 KiB"),
])
def test_the_inbox_says_why_it_refuses_a_message(change, why):
    with pytest.raises(Rejected, match=why):
        normalize(message(**change), salt=SALT, now=BASE + 1)
    with pytest.raises(Rejected):
        normalize(["not", "an", "object"], salt=SALT, now=BASE + 1)


def test_a_code_or_a_secret_is_dropped_on_the_pc_but_the_message_counts():
    code = normalize(message(text="Tu código de verificación de WhatsApp es 482-913"), salt=SALT, now=BASE + 1)
    assert code["text"] is None and code["text_dropped"] == "secret"
    card = normalize(message(text="mi tarjeta 4111 1111 1111 1111 caduca 12/29"), salt=SALT, now=BASE + 1)
    assert card["text"] is None and card["text_dropped"] == "secret"
    plain = normalize(message(text="Quedamos en 2026 a las 21:30"), salt=SALT, now=BASE + 1)
    assert plain["text"] == "Quedamos en 2026 a las 21:30"
    off = normalize(message(), salt=SALT, now=BASE + 1, keep_texts=False)
    assert off["text"] is None and off["text_dropped"] == "texts_off"
    long = normalize(message(text="«hola»​ " + "a" * 400), salt=SALT, now=BASE + 1)
    assert long["text"] == '"hola" ' + "a" * 400  # whole (until 17/12/2026, cut at 240)
    longest = normalize(message(text="b" * (openclaw_inbox.MAX_MESSAGE_TEXT + 50)), salt=SALT, now=BASE + 1)
    assert len(longest["text"]) == openclaw_inbox.MAX_MESSAGE_TEXT and longest["text"].endswith("b…")


def test_each_message_is_kept_once_and_an_edit_is_a_new_version(tmp_path):
    inbox = Inbox(tmp_path)
    assert inbox.accept([message()], now=BASE + 1)["accepted"] == 1
    assert inbox.accept([message(), message()], now=BASE + 2) == {"accepted": 0, "duplicates": 2, "refused": []}
    assert inbox.accept([message(type="edit", version=1, text="¿Vienes?")], now=BASE + 3)["accepted"] == 1
    assert inbox.accept([message(type="edit", version=1)], now=BASE + 4)["duplicates"] == 1
    said = inbox.accept([message(message_id="M9"), {"v": 1}], now=BASE + 5)
    assert said["accepted"] == 1 and said["refused"][0]["index"] == 1
    assert (tmp_path / openclaw_inbox.SALT).stat().st_size == 32 and inbox.waiting() == 3
    assert Inbox(tmp_path).salt == inbox.salt  # the same salt after a restart: the same pseudonyms


# Episodes: one per conversation, as the PC's notifications.

def test_a_conversation_closes_into_one_episode_the_device_api_reads(tmp_path):
    inbox = Inbox(tmp_path)
    a_chat(inbox)
    assert inbox.take_closed(DEVICE, BASE + 120 + 60, texts=True, zone=MADRID) == []  # still open
    [event] = inbox.take_closed(DEVICE, BASE + 120 + GAP_SECONDS, texts=True, zone=MADRID)
    assert event["capability"] == "chat.messages" and event["type"] == "episode" and event["origin"] == "observed"
    assert event["device_id"] == DEVICE and event["event_id"].startswith("oc-")
    assert event["payload"] == {"channel": "whatsapp", "received": 2, "sent": 1, "group": False, "title": "Ana",
                                "media": {"image": 1},
                                "texts": [{"from": "Ana", "text": "¿Vienes a cenar?"}, {"from": "Ana", "text": "Trae pan"},
                                          {"from": None, "text": "Voy"}]}
    begin, end = between(event)
    found = remote_device_chat.read(event["payload"], begin, end)
    assert remote_device_chat.sentence("es", found, begin, end, -60) == (
        "Por WhatsApp con «Ana», recibí 2 mensajes y envié un mensaje (con una imagen), el 15/12/2026 entre las "
        "18:00 y las 18:02: Ana: «¿Vienes a cenar?»; Ana: «Trae pan»; yo: «Voy».")
    assert remote_device_chat.sentence("en", found, begin, end, -60) == (
        "On WhatsApp with “Ana”, I received 2 messages and sent a message (with an image), on 2026-12-15 between "
        "18:00 and 18:02: Ana: “¿Vienes a cenar?”; Ana: “Trae pan”; me: “Voy”.")
    assert inbox.take_closed(DEVICE, BASE + 7200, texts=True) == []  # handed over once
    assert inbox.stats()["messages"] == {"handed": 3} and inbox.stats()["episodes_handed"] == 1
    assert inbox.accept([message(BASE, message_id="A1")], now=BASE + 7200)["duplicates"] == 1  # a late replay


def test_without_texts_only_counts_and_names_leave_and_nothing_waits_on_disk(tmp_path):
    inbox = Inbox(tmp_path)
    a_chat(inbox)
    [event] = inbox.take_closed(DEVICE, BASE + 120 + GAP_SECONDS, texts=False, zone=MADRID)
    assert event["payload"]["texts"] == []
    begin, end = between(event)
    assert remote_device_chat.sentence("es", remote_device_chat.read(event["payload"], begin, end), begin, end, -60) == (
        "Por WhatsApp con «Ana», recibí 2 mensajes y envié un mensaje (con una imagen), el 15/12/2026 entre las "
        "18:00 y las 18:02.")
    import sqlite3

    with sqlite3.connect(tmp_path / openclaw_inbox.DATABASE) as db:
        assert db.execute("SELECT COUNT(*) FROM messages WHERE body IS NOT NULL").fetchone()[0] == 0


def test_groups_edits_and_deletions(tmp_path):
    inbox = Inbox(tmp_path)
    group = {"conversation_id": "120363@g.us", "is_group": True, "chat_title": "Familia"}
    inbox.accept([message(BASE, message_id="G1", text="hola", **group),
                  message(BASE + 30, message_id="G1", type="edit", version="2", text="hola, ¿qué tal?", **group),
                  message(BASE + 40, message_id="G2", sender_name="Luis", text="me voy", **group),
                  message(BASE + 50, message_id="G2", type="delete", sender_name="Luis", **group),
                  message(BASE + 60, message_id="G3", sender_name="Luis", text="ya", media=["sticker", "audio"],
                          **group)], now=BASE + 61)
    [event] = inbox.take_closed(DEVICE, BASE + 60 + GAP_SECONDS, texts=True, zone=MADRID)
    assert event["payload"] == {"channel": "whatsapp", "received": 3, "sent": 0, "group": True, "title": "Familia",
                                "media": {"sticker": 1},
                                "texts": [{"from": "Ana", "text": "hola, ¿qué tal?"}, {"from": "Luis", "text": "ya"}]}
    begin, end = between(event)
    assert remote_device_chat.sentence("es", remote_device_chat.read(event["payload"], begin, end), begin, end, -60) == (
        "Por WhatsApp en el grupo «Familia», recibí 3 mensajes (con un sticker), el 15/12/2026 entre las "
        "18:00 y las 18:01: Ana: «hola, ¿qué tal?»; Luis: «ya»; y 1 más.")
    # Live on 16/12/2026: OpenClaw 2026.12.12 hands plugins no group name. The memory still says it was a group.
    nameless = remote_device_chat.read({**event["payload"], "title": None, "texts": []}, begin, end)
    assert remote_device_chat.sentence("es", nameless, begin, end, -60) == (
        "Por WhatsApp en un grupo, recibí 3 mensajes (con un sticker), el 15/12/2026 entre las 18:00 y las 18:01.")
    assert remote_device_chat.sentence("en", nameless, begin, end, -60).startswith("On WhatsApp in a group, I received")
    # An edit of a message already handed over changes nothing in the memory, and makes no empty episode.
    inbox.accept([message(BASE + 4000, message_id="G3", type="edit", version="3", text="ya voy", **group)],
                 now=BASE + 4001)
    assert inbox.take_closed(DEVICE, BASE + 9000, texts=True, zone=MADRID) == []


def test_long_conversations_are_cut_by_count_and_by_span(tmp_path, monkeypatch):
    monkeypatch.setattr(openclaw_inbox, "MAX_COUNT", 3)
    inbox = Inbox(tmp_path)
    inbox.accept([message(BASE + index, message_id=f"C{index}") for index in range(4)], now=BASE + 5)
    [first] = inbox.take_closed(DEVICE, BASE + 10, texts=False, zone=MADRID)  # full: it closes at once
    assert first["payload"]["received"] == 3 and inbox.waiting() == 1
    monkeypatch.setattr(openclaw_inbox, "MAX_COUNT", 200)
    monkeypatch.setattr(openclaw_inbox, "SPAN_SECONDS", 3600)
    other = Inbox(tmp_path / "span")
    other.accept([message(BASE + minute * 600, message_id=f"S{minute}") for minute in range(8)], now=BASE + 4800)
    closed = other.take_closed(DEVICE, BASE + 4300, texts=False, zone=MADRID)
    assert [event["payload"]["received"] for event in closed] == [6]  # the hour's span, the rest still open


def said_in(events) -> list:
    """Every text the events quote, in order, with a text cut into pieces joined again."""
    joined = []
    for event in events:
        for item in event["payload"]["texts"]:
            if item["text"].startswith("…") and joined:
                joined[-1] = (joined[-1][0], joined[-1][1][:-1] + " " + item["text"][1:])
            else:
                joined.append((item["from"], item["text"]))
    return joined


def test_a_long_conversation_goes_whole_in_parts_that_each_fit_one_memory(tmp_path):
    """17/12/2026: a WhatsApp conversation of 50 messages kept 6 texts; now every text goes, in as many parts as it
    takes, each one memory the server reads and writes in under MAX_STATEMENT characters."""
    from src.infinito3.mcp_server import MAX_STATEMENT

    inbox = Inbox(tmp_path / "inbox")
    sent = [message(BASE + index * 10, message_id=f"L{index}", direction="sent" if index % 3 == 0 else "received",
                    from_me=index % 3 == 0, text=f"mensaje {index}: " + "palabra " * 20,
                    media=[{"kind": "image"}] if index == 7 else [])
            for index in range(50)]
    assert inbox.accept(sent, now=BASE + 500)["accepted"] == 50
    events = inbox.take_closed(DEVICE, BASE + 490 + GAP_SECONDS, texts=True, zone=MADRID)
    assert len(events) > 1 and len({event["event_id"] for event in events}) == len(events)
    count = len(events)
    assert [event["payload"]["part"] for event in events] == [[index, count] for index in range(1, count + 1)]
    assert sum(event["payload"]["received"] + event["payload"]["sent"] for event in events) == 50
    assert sum(event["payload"].get("media", {}).get("image", 0) for event in events) == 1
    assert said_in(events) == [(None if index % 3 == 0 else "Ana", f"mensaje {index}: " + ("palabra " * 20).strip())
                               for index in range(50)]
    sentences = []
    for event in events:
        begin, end = between(event)
        assert begin <= end
        found = remote_device_chat.read(event["payload"], begin, end)
        assert found is not None and not event["payload"].get("continued")
        sentences.append(remote_device_chat.sentence("es", found, begin, end, -60))
    assert all(len(sentence) <= MAX_STATEMENT and " más." not in sentence for sentence in sentences)
    assert sentences[1].startswith(f"Por WhatsApp con «Ana» (parte 2 de {len(events)}), recibí ")
    assert inbox.take_closed(DEVICE, BASE + 9000, texts=True) == []  # handed over once
    # The server keeps each part once, as a memory of its own.
    memory, to_server = on_the_server(tmp_path, BASE + 490 + GAP_SECONDS + 5)
    kept = [to_server(event) for event in events]
    assert all(status == 200 for status, _, _ in kept), kept
    assert len({said["memory_id"] for _, said, _ in kept}) == len(events)
    assert to_server(events[0])[1]["duplicate"] is True
    memory.close()


def test_a_text_longer_than_one_memory_goes_in_pieces_counted_once(tmp_path):
    inbox = Inbox(tmp_path)
    words = " ".join(f"palabra{index}" for index in range(360))  # 3849 characters: three pieces
    inbox.accept([message(BASE, message_id="P1", text="antes"),
                  message(BASE + 5, message_id="P2", text=words),
                  message(BASE + 10, message_id="P3", direction="sent", from_me=True, text="vale")], now=BASE + 11)
    events = inbox.take_closed(DEVICE, BASE + 10 + GAP_SECONDS, texts=True, zone=MADRID)
    payloads = [event["payload"] for event in events]
    assert len(events) == 4
    assert [(payload["received"], payload["sent"], payload.get("continued", False)) for payload in payloads] == [
        (1, 0, False), (1, 0, False), (0, 0, True), (0, 1, True)]
    assert said_in(events) == [("Ana", "antes"), ("Ana", words), (None, "vale")]
    assert payloads[1]["texts"][0]["text"].endswith("…") and payloads[2]["texts"][0]["text"].startswith("…")
    begin, end = between(events[2])
    middle = remote_device_chat.sentence("es", remote_device_chat.read(payloads[2], begin, end), begin, end, -60)
    assert middle.startswith("Por WhatsApp con «Ana» (parte 3 de 4), el 15/12/2026 a las 18:00: Ana: «…palabra")
    begin, end = between(events[3])
    final = remote_device_chat.sentence("en", remote_device_chat.read(payloads[3], begin, end), begin, end, -60)
    assert final.startswith("On WhatsApp with “Ana” (part 4 of 4), sent a message,") and final.endswith("; me: “vale”.")
    assert " and " not in final.split(":")[0] and "more" not in final


def test_the_server_takes_what_desktop_0_5_3_sends_and_nothing_over_one_memory():
    from src.infinito3.mcp_server import MAX_STATEMENT

    begin = datetime(2026, 12, 15, 18, 0, tzinfo=MADRID)
    end = begin + timedelta(hours=23, minutes=59)
    read = remote_device_chat.read
    # Until 17/12/2026: up to 6 texts of up to 240 characters, whoever said them. Still taken.
    legacy = {"channel": "whatsapp", "received": 6, "texts": [{"from": "x" * 60, "text": "y" * 240}] * 6}
    assert read(legacy, begin, end) is not None
    assert read({**legacy, "texts": legacy["texts"] * 2, "received": 12}, begin, end) is None  # over the budget
    # The longest memory a part may make still fits one.
    room = remote_device_chat.TEXT_BUDGET - remote_device_chat.cost("z" * 60, "")
    widest = {"channel": "c" * remote_device_chat.MAX_CHANNEL, "received": 250, "sent": 249, "group": True,
              "title": "t" * remote_device_chat.MAX_TITLE, "part": [999, 1000], "continued": True,
              "media": {kind: 99 for kind in remote_device_chat.MEDIA},
              "label": "Aaaaaaaaa Bbbbbbbbb Ccccccccc Dddddddddd",
              "texts": [{"from": "z" * 60, "text": "w" * room}]}
    found = read(widest, begin, end)
    assert found is not None and found["texts"][0][1] == "w" * room
    for lang in ("es", "en"):
        assert len(remote_device_chat.sentence(lang, found, begin, end, -60)) <= MAX_STATEMENT
    assert read({**widest, "texts": [{"from": "z" * 60, "text": "w" * (room + 1)}]}, begin, end) is None
    one = {"channel": "whatsapp", "received": 1, "texts": [{"from": "Ana", "text": "hola"}]}
    for bad in ({"part": [1, 1]}, {"part": [3, 2]}, {"part": [0, 2]}, {"part": [1, 1001]}, {"part": "1/2"},
                {"part": [1, 2], "continued": True}, {"continued": True},
                {"part": [2, 2], "continued": True, "received": 0, "texts": []},
                {"part": [2, 2], "continued": "yes"},
                {"part": [2, 2], "received": 0},
                {"texts": [{"from": "Ana", "text": "a"}] * 2}):
        assert read({**one, **bad}, begin, end) is None, bad
    assert read({**one, "part": [2, 2], "continued": True, "received": 0}, begin, end)["continued"] is True
    assert read({**one, "part": [2, 2], "continued": True, "texts": one["texts"] * 2}, begin, end) is not None


def test_a_pause_hands_over_what_was_open_and_what_came_while_off_is_dropped(tmp_path):
    inbox = Inbox(tmp_path)
    inbox.accept([message(BASE, message_id="A1"), message(BASE + 60, message_id="A2")], now=BASE + 61)
    assert inbox.discard(BASE + 100) == 2  # what arrived before the sensor looked
    inbox.accept([message(BASE + 120, message_id="A3", direction="sent", from_me=True, text="Voy")], now=BASE + 121)
    [event] = inbox.take_closed(DEVICE, BASE + 200, texts=True, zone=MADRID, flush=True)  # a pause: open, but handed
    assert event["payload"]["received"] == 0 and event["payload"]["sent"] == 1
    assert inbox.accept([message(BASE, message_id="A1")], now=BASE + 300)["duplicates"] == 1  # dropped, still known


def test_a_message_nobody_takes_goes_unsent_after_a_week_and_old_keys_go(tmp_path):
    inbox = Inbox(tmp_path)
    inbox.accept([message(BASE)], now=BASE + 1)
    later = BASE + openclaw_inbox.MAX_WAIT_SECONDS + 10
    inbox.accept([message(later, message_id="M2")], now=later)
    assert inbox.stats()["messages"] == {"dropped": 1, "new": 1}
    much_later = BASE + 1 + openclaw_inbox.KEEP_SECONDS + 10
    inbox.take_closed(DEVICE, much_later, texts=False, flush=True)
    assert inbox.stats()["messages"] == {"handed": 1}  # the first one's key went; the handed one stays its month


# The server: chat.messages in the Device API.

def on_the_server(tmp_path, now: float):
    pytest.importorskip("cryptography")
    from src.infinito3.mcp_server import AgentMemory
    from src.infinito3.remote_device_api import SCOPE, handle

    memory = AgentMemory(str(tmp_path / "memory.db"))
    clock = [1000.0]
    pace = remote_devices.Pace(clock=lambda: clock[0])
    key, folder = os.urandom(32), tmp_path / "ana"

    def to_server(body: dict):
        clock[0] += 10
        return handle(folder=folder, key=key, account="ana", client_id="desktop", device="INFINITO Desktop en PORTATIL",
                      scopes=[SCOPE, f"{SCOPE}:chat.messages"], raw=json.dumps(body).encode(), lang="es", pace=pace,
                      use=lambda action, writes=True: action(memory), now=now)

    return memory, to_server


def test_the_server_keeps_each_chat_episode_once_in_its_own_words(tmp_path):
    inbox = Inbox(tmp_path / "inbox")
    a_chat(inbox)
    now = BASE + 120 + GAP_SECONDS
    [event] = inbox.take_closed(DEVICE, now, texts=True, zone=MADRID)
    memory, to_server = on_the_server(tmp_path, now + 5)
    status, said, _ = to_server(event)
    assert status == 200, said
    assert said["text"] == ("Por WhatsApp con «Ana», recibí 2 mensajes y envié un mensaje (con una imagen), el "
                            "15/12/2026 entre las 18:00 y las 18:02: Ana: «¿Vienes a cenar?»; Ana: «Trae pan»; yo: "
                            "«Voy».")
    assert to_server(event)[1] == {"saved": True, "duplicate": True, "memory_id": said["memory_id"]}
    [record] = memory._active()
    assert record.metadata["origin"] == "observed" and record.metadata["kind"] == "fact"
    assert record.metadata["source"] == "observado por INFINITO Desktop en PORTATIL (chats vistos por OpenClaw)"
    # What still looks like a code at the server goes without its words; a payload it cannot read is refused.
    secret = {**event, "event_id": "oc-secret", "payload": {**event["payload"], "texts": [
        {"from": "Banco", "text": "Tu código de acceso es 482913"}]}}
    status, said, _ = to_server(secret)
    assert status == 200 and "482913" not in said["text"] and "«" in said["text"]
    for bad in ({"channel": "whatsapp", "received": 0, "sent": 0}, {"channel": "what's", "received": 1},
                {"channel": "whatsapp", "received": 1, "texts": [{"from": None, "text": "a"}] * 2},
                {"channel": "whatsapp", "received": 1, "media": {"gif": 1}}):
        status, said, _ = to_server({**event, "event_id": f"oc-bad-{len(json.dumps(bad))}", "payload": bad})
        assert status == 400 and said["error"] == "bad_payload" and "chat.messages" in said["detail"]
    memory.close()


# The endpoint the plugin posts to.

@pytest.fixture
def endpoint(tmp_path):
    inbox = Inbox(tmp_path)
    server = openclaw_inbox.make_server(inbox, TOKEN, port=0, clock=lambda: BASE + 1)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield inbox, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url, body, token=TOKEN, path=openclaw_inbox.PATH, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(request, timeout=5) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_endpoint_takes_signed_batches_on_loopback_only(endpoint, capsys):
    inbox, url = endpoint
    assert post(url, {"events": [message()]}) == (200, {"accepted": 1, "duplicates": 0, "refused": []})
    assert post(url, message())[1]["duplicates"] == 1  # one message alone is a batch of one
    assert post(url, {"events": [message(message_id="M2")]}, token="w" * 32)[0] == 401
    assert post(url, {"events": [message(message_id="M2")]}, token=None)[0] == 401
    assert post(url, {"events": []}, path="/other")[0] == 404
    assert post(url, None, raw=b"{not json")[0] == 400
    assert post(url, {"events": [message()] * (openclaw_inbox.MAX_BATCH + 1)})[0] == 400
    import http.client  # a body over the limit is refused from its length alone, never read

    connection = http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=5)
    connection.putrequest("POST", openclaw_inbox.PATH)
    connection.putheader("Authorization", f"Bearer {TOKEN}")
    connection.putheader("Content-Length", str(openclaw_inbox.MAX_BODY + 1))
    connection.endheaders()
    assert connection.getresponse().status == 413
    connection.close()
    assert inbox.waiting() == 1
    assert capsys.readouterr().err == ""  # nothing of any request in a log
    with pytest.raises(ValueError, match="loopback"):
        openclaw_inbox.make_server(inbox, TOKEN, host="0.0.0.0", port=0)
    with pytest.raises(ValueError, match="24"):
        openclaw_inbox.make_server(inbox, "short", port=0)


def test_the_plugin_posts_to_a_real_inbox_end_to_end(endpoint):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    inbox, url = endpoint
    script = f"""
import {{ createCollector }} from {json.dumps((PLUGIN / "collector.js").as_uri())};
const collector = createCollector({{ inboxUrl: {json.dumps(url + openclaw_inbox.PATH)}, texts: true }},
  {{ env: process.env, fetch: globalThis.fetch }});
const ctx = {{ channelId: "whatsapp", accountId: "test", conversationId: {json.dumps(PHONE)} }};
const at = {int(BASE * 1000)};
collector.received({{ content: "¿Vienes a cenar?", timestamp: at, messageId: "P1", metadata: {{ pushName: "Ana" }} }}, ctx);
collector.received({{ content: "Voy", timestamp: at + 60000, messageId: "P2", metadata: {{ fromMe: true }} }}, ctx);
collector.received({{ content: "otro canal", timestamp: at, messageId: "T1" }}, {{ ...ctx, channelId: "telegram" }});
console.log(JSON.stringify({{ sent: await collector.flush(), stats: collector.stats() }}));
"""
    done = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, openclaw_inbox.TOKEN_ENV: TOKEN})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"sent": True, "stats": {"waiting": 0, "dropped": 0}}
    [event] = inbox.take_closed(DEVICE, BASE + 2, texts=True, zone=MADRID, flush=True)
    assert event["payload"] == {"channel": "whatsapp", "received": 1, "sent": 1, "group": False, "title": "Ana",
                                "texts": [{"from": "Ana", "text": "¿Vienes a cenar?"}, {"from": None, "text": "Voy"}]}
    assert "34600000000" not in (Path(inbox.path).read_bytes().decode("latin-1"))


def test_the_plugin_logic_passes_its_own_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    done = subprocess.run([node, "--test"], cwd=PLUGIN, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    manifest = json.loads((PLUGIN / "openclaw.plugin.json").read_text(encoding="utf-8"))
    assert manifest["id"] == "infinito-collector" and manifest["configSchema"]["type"] == "object"
    assert manifest["configSchema"]["properties"]["texts"]["default"] is False
    assert not {"token", "secret", "password", "apiKey"} & set(manifest["configSchema"]["properties"])


# INFINITO Desktop's chats sensor.

def test_the_desktop_sensor_starts_where_it_looks_and_hands_over_closed_chats(tmp_path):
    from desktop.infinito_desktop import panel, sensors
    from desktop.infinito_desktop.sensors import chats

    assert sensors.SENSORS["chats"]["capability"] == "chat.messages" == chats.CAPABILITY
    assert sensors.capabilities(["chats"]) == ["chat.messages"]
    nowhere = chats.Chats(tmp_path / "none")
    assert nowhere.look(True, True, DEVICE, MADRID, BASE) == [] and not (tmp_path / "none").exists()

    inbox = Inbox(tmp_path / "inbox")
    sensor = chats.Chats(tmp_path / "inbox")
    a_chat(inbox, BASE - 600)  # before it was switched on: never sent
    assert sensor.look(True, True, DEVICE, MADRID, BASE) == [] and inbox.waiting() == 0
    a_chat(inbox, BASE + 60, "B")
    assert sensor.waiting() == 3
    [event] = sensor.look(True, True, DEVICE, MADRID, BASE + 180 + GAP_SECONDS)
    assert event["payload"]["received"] == 2 and event["payload"]["texts"]
    a_chat(inbox, BASE + 3600, "C")
    assert sensor.look(False, True, DEVICE, MADRID, BASE + 3800) == [] and inbox.waiting() == 0  # off: unsent
    assert sensor.since is None and sensor.look(True, False, DEVICE, MADRID, BASE + 3850) == []
    a_chat(inbox, BASE + 3900, "D")
    [paused] = sensor.stop(DEVICE, MADRID, BASE + 4100)  # a pause: what was open goes, without texts as chosen
    assert paused["payload"]["texts"] == [] and sensor.since is None and sensor.stop(DEVICE, MADRID, BASE) == []

    words = ("Por WhatsApp en el grupo «Familia: casa», recibí 3 mensajes, el 15/12/2026 entre las 18:00 y las 18:01: "
             "Ana: «hola»; Luis: «ya»; y 1 más.")
    assert panel.without_messages(words) == ("Por WhatsApp en el grupo «Familia: casa», recibí 3 mensajes, el "
                                             "15/12/2026 entre las 18:00 y las 18:01.")
    kept = panel.remember_sent([], [{"capability": "chat.messages", "outcome": "kept", "event_id": "oc-1",
                                     "text": words}], datetime(2026, 12, 15, 19, 0))
    assert kept[0]["text"].endswith("18:01.") and "hola" not in kept[0]["text"]


def test_the_desktop_recorder_and_panel_know_the_chats_sensor(tmp_path):
    from desktop.infinito_desktop import panel, sensors
    from desktop.infinito_desktop.sensors import chats
    from desktop.infinito_desktop.state import State

    recorder = sensors.Recorder(tmp_path / "app", DEVICE, reader=None, zone=MADRID)
    recorder.chats = chats.Chats(tmp_path / "inbox")
    inbox = Inbox(tmp_path / "inbox")
    assert recorder.look_chats(True, True, BASE) == [] and recorder.looking()
    a_chat(inbox, BASE + 60)
    assert recorder.open_minutes()["chats"] == 3
    assert len(recorder.stop()) == 1 and not recorder.looking()
    assert "chats" not in json.loads((tmp_path / "app" / sensors.FILE).read_text(encoding="utf-8"))
    state = State(tmp_path / "state")
    assert state["sensors"]["chats"] is False and state["chat_text"] is False
    words = dict(panel.lines(state, 0, ["note"], {"chats": 4}, False, BASE))
    said = words["Sensor: Chats de OpenClaw (WhatsApp)"]
    assert said.startswith("Apagado.") and "Textos: no" in said and "abiertas: 4" in said
