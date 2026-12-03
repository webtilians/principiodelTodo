"""The iPhone's notifications through the Device API (phase N1): one at a time from a shortcut, signed with a send key
the person makes on their Apps page, and joined by the server into one memory per conversation."""
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.infinito3 import remote_device_api, remote_device_phone, remote_devices
from src.infinito3.remote_device_api import PATH, handle
from tests.test_remote_accounts_v3 import server  # noqa: F401  # a fixture
from tests.test_remote_devices_api_v3 import (DEVICE_ID, MADRID, NOW, device_sign_in, kept, mcp_call, opened,
                                              scope_of, send)
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter

httpx2 = pytest.importorskip("httpx2")
pytest.importorskip("cryptography")

SHORTCUTS = "Atajos del iPhone"
CAPS = ["phone.notifications"]


def notification(at: datetime, payload: dict, event_id=None) -> dict:
    """What the shortcut sends for one notification: it arrived at one moment, so it begins and ends then."""
    moment = at.astimezone(MADRID).isoformat()
    return {"v": 1, "event_id": event_id or str(uuid.uuid4()), "device_id": DEVICE_ID,
            "capability": "phone.notifications", "type": "notification", "origin": "observed",
            "observed_from": moment, "observed_to": moment, "payload": payload}


def whatsapp(title, text=None, **more) -> dict:
    return {"app": "WhatsApp", "title": title, **({"text": text} if text is not None else {}), **more}


def phone(tmp_path):
    """handle() as the route runs it for a send key's device, with a memory of its own and the server's clock in the
    test's hands (at)."""
    from src.infinito3.mcp_server import AgentMemory

    memory = AgentMemory(str(tmp_path / "memory.db"))
    clock = [1000.0]
    pace = remote_devices.Pace(clock=lambda: clock[0])
    key, folder = os.urandom(32), tmp_path / "ana"

    def to_server(body: dict, at: datetime, client: str = "shortcuts-1"):
        clock[0] += 1
        return handle(folder=folder, key=key, account="ana", client_id=client, device=SHORTCUTS,
                      scopes=scope_of(CAPS).split(), raw=json.dumps(body).encode(), lang="es", pace=pace,
                      use=lambda action, writes=True: action(memory), now=at.timestamp())

    return memory, folder, key, to_server


def test_the_notifications_of_one_chat_become_one_memory_once_it_goes_quiet(tmp_path):
    memory, folder, key, to_server = phone(tmp_path)
    first = notification(NOW - timedelta(minutes=20), whatsapp("Ana", "¿Vienes a cenar?"))
    sent = [first, notification(NOW - timedelta(minutes=15), whatsapp("Ana", "Trae pan")),
            notification(NOW - timedelta(minutes=10), whatsapp("Ana", "Te espero a las 21:30")),
            notification(NOW - timedelta(minutes=12), {"app": "Gmail", "category": "mail", "title": "Nacho",
                                                       "subtitle": "Presupuesto", "text": "Te lo mando mañana"})]
    for body in sent:
        assert to_server(body, NOW) == (200, {"saved": True, "grouped": True}, 0)
    assert memory._active() == []  # nothing is a memory while its chat goes on
    # Sent again (the answer was lost): the same answer, and the episode does not count it twice.
    assert to_server(first, NOW)[1] == {"saved": True, "duplicate": True, "memory_id": None}
    waiting = remote_device_api.read(folder, key, "ana")["open"]["shortcuts-1"]
    assert sorted(episode["count"] for episode in waiting.values()) == [1, 3]

    later = NOW + timedelta(minutes=20)  # Ana's chat and Nacho's mail have been quiet for more than 15 minutes
    status, answer, _ = to_server(notification(later, whatsapp("Luis", "Ya estoy")), later)
    assert status == 200 and answer["saved"] and len(answer["memory_ids"]) == 2
    records = {record.content: record for record in memory._active()}
    ana = ("Mi teléfono recibió 3 mensajes de WhatsApp de «Ana», el 27/11/2026 entre las 22:40 y las 22:50: "
           "«¿Vienes a cenar?», «Trae pan» y «Te espero a las 21:30».")
    nacho = ("Mi teléfono recibió un correo de Gmail de «Nacho», el 27/11/2026 a las 22:48: "
             "«Presupuesto: Te lo mando mañana».")
    assert sorted(records) == sorted([ana, nacho])
    metadata = records[ana].metadata
    assert metadata["author"] == SHORTCUTS and metadata["origin"] == "observed" and metadata["kind"] == "fact"
    assert metadata["source"] == f"observado por {SHORTCUTS} (notificaciones del iPhone)"
    assert records[ana].metadata["said_at"].startswith("2026-11-27T21:50")
    # Luis's goes on waiting, alone.
    [luis] = remote_device_api.read(folder, key, "ana")["open"]["shortcuts-1"].values()
    assert luis["title"] == "Luis" and luis["count"] == 1
    memory.close()


def test_an_episode_written_and_then_its_registry_lost_is_still_one_memory(tmp_path, monkeypatch):
    memory, folder, key, to_server = phone(tmp_path)
    to_server(notification(NOW, whatsapp("Ana", "Hola")), NOW)
    write = remote_device_api._write
    monkeypatch.setattr(remote_device_api, "_write", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    later = NOW + timedelta(minutes=30)
    with pytest.raises(OSError):  # the memory was written, the registry that closes the episode was not
        to_server(notification(later, whatsapp("Luis", "Hola")), later)
    assert len(memory._active()) == 1
    monkeypatch.setattr(remote_device_api, "_write", write)
    status, answer, _ = to_server(notification(later, whatsapp("Luis", "Hola")), later)
    assert status == 200 and len(memory._active()) == 1  # closed again: the same memory, found by its key
    memory.close()


def test_a_code_or_a_secret_is_dropped_whole_and_never_kept(tmp_path):
    memory, folder, key, to_server = phone(tmp_path)
    secrets_ = [whatsapp("Banco", "Tu código de verificación es 482913"),
                whatsapp("Amazon", "Use the code AB12CD to sign in"),
                whatsapp("Ana", "el pin es 4821"),
                whatsapp("Ana", "mi contraseña del banco es limonero77")]
    for payload in secrets_:
        assert to_server(notification(NOW, payload), NOW)[1] == {"saved": False, "reason": "looks_secret"}
    assert to_server(notification(NOW, whatsapp("Ana", "Nos vemos en 2026")), NOW)[1]["saved"] is True
    later = NOW + timedelta(minutes=30)
    to_server(notification(later, whatsapp("Luis", "Hola")), later)
    [record] = memory._active()
    assert record.content == "Mi teléfono recibió un mensaje de WhatsApp de «Ana», el 27/11/2026 a las 23:00: «Nos vemos en 2026»."
    sealed = (folder / remote_device_api.FILE).read_bytes()
    for word in (b"482913", b"AB12CD", b"limonero77", b"Luis", b"Hola"):
        assert word not in sealed  # the registry is sealed: nothing of what waits is readable on disk
    memory.close()


def test_a_notification_says_only_what_the_server_can_read(tmp_path):
    _, _, _, to_server = phone(tmp_path)
    wrong = [{}, {"app": ""}, {"app": "Whats<App>"}, {"app": "x" * 41}, whatsapp("Ana", 5),
             whatsapp("Ana", "Hola", category="sms"), whatsapp(["Ana"], "Hola"), whatsapp("Ana", "x" * 4001)]
    for payload in wrong:
        status, answer, _ = to_server(notification(NOW, payload), NOW)
        assert status == 400 and answer["error"] == "bad_payload", payload
    status, answer, _ = to_server({**notification(NOW, whatsapp("Ana", "Hola")), "type": "episode"}, NOW)
    assert status == 400 and answer["error"] == "bad_event"
    found = remote_device_phone.read_notification(
        {"app": "WhatsApp", "title": "Familia​ " + "x" * 100, "subtitle": "Ana", "text": "«Hola»\n" + "y" * 300},
        NOW, NOW)
    assert found["title"] == ("Familia " + "x" * 100)[:79] + "…" and len(found["text"]) == 240
    assert found["text"].startswith('Ana: "Hola" yyy') and found["text"].endswith("…")
    assert remote_device_phone.read_notification({"app": "WhatsApp"}, NOW, NOW) == {
        "app": "WhatsApp", "category": "message", "title": None, "text": None}


def test_a_full_or_a_crowded_device_closes_its_episodes_by_itself(tmp_path, monkeypatch):
    memory, folder, key, to_server = phone(tmp_path)
    monkeypatch.setattr(remote_device_phone, "MAX_COUNT", 3)
    monkeypatch.setattr(remote_device_phone, "MAX_OPEN", 2)
    for minute in range(3):
        to_server(notification(NOW - timedelta(minutes=3 - minute), whatsapp("Grupo", f"mensaje {minute}")), NOW)
    assert [record.content.split(":")[0] for record in memory._active()] == [
        "Mi teléfono recibió 3 mensajes de WhatsApp de «Grupo», el 27/11/2026 entre las 22"]
    for minutes, name in ((2, "Ana"), (1, "Luis"), (0, "Eva")):  # a third chat closes the one quiet the longest
        to_server(notification(NOW - timedelta(minutes=minutes), whatsapp(name, "Hola")), NOW)
    assert len(memory._active()) == 2 and any("«Ana»" in record.content for record in memory._active())
    assert sorted(episode["title"] for episode in remote_device_api.read(folder, key, "ana")["open"]["shortcuts-1"]
                  .values()) == ["Eva", "Luis"]
    memory.close()


def test_an_episode_the_memory_refuses_goes_and_never_holds_the_others_up(tmp_path, monkeypatch):
    memory, folder, key, to_server = phone(tmp_path)
    to_server(notification(NOW, whatsapp("Ana", "Hola")), NOW)
    monkeypatch.setattr(remote_device_phone, "sentence", lambda lang, episode: "mi contraseña del banco es limonero77")
    later = NOW + timedelta(minutes=30)
    status, answer, _ = to_server(notification(later, whatsapp("Luis", "Hola")), later)
    assert status == 200 and answer == {"saved": True, "grouped": True} and memory._active() == []
    assert [episode["title"] for episode in remote_device_api.read(folder, key, "ana")["open"]["shortcuts-1"]
            .values()] == ["Luis"]
    memory.close()


def test_notifications_have_a_pace_of_their_own(tmp_path, monkeypatch):
    monkeypatch.setattr(remote_devices.Pace, "PHONE_NOTIFICATIONS_PER_HOUR", 3)
    _, _, _, to_server = phone(tmp_path)
    for _ in range(3):
        assert to_server(notification(NOW, whatsapp("Ana", "Hola")), NOW)[0] == 200
    status, answer, retry = to_server(notification(NOW, whatsapp("Ana", "Hola")), NOW)
    assert (status, answer["error"], retry) == (429, "too_fast", 60)


def test_disconnecting_drops_what_was_waiting(tmp_path):
    memory, folder, key, to_server = phone(tmp_path)
    to_server(notification(NOW, whatsapp("Ana", "Hola")), NOW)
    assert "open" in remote_device_api.read(folder, key, "ana")
    remote_device_api.forget_device(folder, key, "ana", "shortcuts-1")
    assert remote_device_api.read(folder, key, "ana") == {"devices": {}, "seen": {}}
    memory.close()


def test_infinito_desktop_and_the_server_agree_on_what_looks_like_a_code():
    from desktop.infinito_desktop.sensors.notifications import looks_secret

    samples = ["Tu código de verificación es 482913", "Use the code AB12CD to sign in", "el pin es 4821",
               "mi contraseña del banco es limonero77", "Nos vemos en 2026", "El código postal es 46001",
               "Security alert: new sign in from Madrid", "Tu clave de acceso: 77 41 90", "Llego a las 21:30",
               "Pedido 12345678 enviado", "OTP 9981 para tu pago", "La clave es la constancia"]
    assert [remote_device_phone.looks_secret(text) for text in samples] == [looks_secret(text) for text in samples]


# Through the server: the send key, made by the person on their Apps page.

def make_key(base, name="Atajos de Ana"):
    """The person, signed in on their page, makes a send key; the page shows it once."""
    person = browser()
    enter(person, base, "ana")
    apps = person.get(f"{base}/memory", params={"view": "apps"})
    assert "Crear una clave de envío" in apps.text and "Atajos del iPhone" in apps.text
    made = person.post(f"{base}/memory", data={"action": "shortcuts_key", "csrf": csrf_of(apps), "name": name})
    assert made.status_code == 200, made.text
    found = re.search(r"Authorization: Bearer ([A-Za-z0-9_-]{20,})</code>", made.text)
    assert found and f"{base}{PATH}" in made.text and "no se vuelve a enseñar" in made.text
    return person, found.group(1), made


def test_a_send_key_sends_only_the_iphones_notifications_and_opens_nothing_else(server):
    base, _, folder = server
    device_sign_in(base, scope=scope_of(["note"]))  # ana's memory, with an app of hers
    person, key, made = make_key(base)
    assert "las notificaciones que lleguen al iPhone" in made.text and "Atajos de Ana" in made.text
    again = person.get(f"{base}/memory", params={"view": "apps"}).text
    assert key not in again  # shown once
    now = datetime.now(MADRID)
    answer = send(base, key, notification(now, whatsapp("Ana", "¿Vienes?")))
    assert answer.status_code == 200 and answer.json() == {"saved": True, "grouped": True}
    other = send(base, key, {**notification(now, {}), "capability": "phone.motion", "type": "episode",
                             "observed_from": (now - timedelta(seconds=2)).isoformat(),
                             "payload": {"shakes": 3, "position": "face_up"}})
    assert other.status_code == 403 and other.json()["error"] == "not_declared"
    assert mcp_call(base, key).status_code == 401  # never a way into the memory
    client_id = re.search(r'name="client" value="(shortcuts-[0-9a-f]{32})"', again).group(1)
    for asked in (httpx2.get(f"{base}/authorize", params={"response_type": "code", "client_id": client_id,
                                                          "redirect_uri": "com.infinitomemory.app:/oauth",
                                                          "code_challenge": "x" * 43, "code_challenge_method": "S256"}),
                  httpx2.post(f"{base}/token", data={"grant_type": "refresh_token", "refresh_token": key,
                                                     "client_id": client_id})):
        assert 400 <= asked.status_code < 500  # its client is no one the sign-in knows
    assert kept(folder) == []  # the chat goes on: nothing is a memory yet
    # The key opens this memory: a notification after the gap writes the chat that went quiet, in the person's memory,
    # and the person's own key reads the device in the registry.
    earlier = send(base, key, notification(now - timedelta(minutes=40), whatsapp("Luis", "¿Mañana?")))
    assert earlier.json() == {"saved": True, "grouped": True}
    closing = send(base, key, notification(now + timedelta(seconds=1), whatsapp("Eva", "Hola")))
    assert closing.status_code == 200 and len(closing.json()["memory_ids"]) == 1
    [(words, metadata)] = kept(folder)
    assert words.startswith("Mi teléfono recibió un mensaje de WhatsApp de «Luis»") and "«¿Mañana?»" in words
    assert metadata["author"] == "Atajos de Ana" and metadata["origin"] == "observed"
    accounts, memory_key = opened(folder)
    assert client_id in remote_device_api.read(accounts.memory_folder("ana"), memory_key, "ana")["devices"]
    # Disconnected, the key stops working.
    apps = person.get(f"{base}/memory", params={"view": "apps"})
    gone = person.post(f"{base}/memory", data={"action": "device_capabilities", "csrf": csrf_of(apps),
                                               "client": client_id, "what": "disconnect"})
    assert "Desconectado" in gone.text and "Atajos de Ana" not in gone.text.split("Atajos del iPhone</h2>")[0]
    assert send(base, key, notification(now, whatsapp("Ana", "Hola"))).status_code == 401
    assert remote_device_api.read(accounts.memory_folder("ana"), memory_key, "ana") == {"devices": {}, "seen": {}}
    assert len(kept(folder)) == 1  # what was a memory stays: it is the person's


def test_a_send_key_ends_on_its_day(server):
    base, _, folder = server
    device_sign_in(base, scope=scope_of(["note"]))
    _, key, _ = make_key(base)
    now = datetime.now(MADRID)
    assert send(base, key, notification(now, whatsapp("Ana", "Hola"))).status_code == 200
    with sqlite3.connect(str(folder / "grants.db")) as grants:
        grants.execute("UPDATE grants SET expires = 0 WHERE kind = ?", (remote_device_api.SEND_GRANT,))
    assert send(base, key, notification(now, whatsapp("Ana", "Hola"))).status_code == 401


def test_a_send_key_is_made_only_for_what_a_shortcut_sends():
    class Grants:
        def add_client(self, *args):
            raise AssertionError("no client for nothing")

    with pytest.raises(ValueError):
        remote_device_api.send_key(Grants(), "ana", os.urandom(32), "x", ["note", "phone.motion"])
