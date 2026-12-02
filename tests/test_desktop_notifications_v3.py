"""INFINITO Desktop, phase 6 (desktop/infinito_desktop/sensors/notifications.py): the notifications that reach the PC,
from the apps the person chooses, as episodes in the server's words.

Windows' notification database is made here with the same tables and columns as the real one (wpndatabase.db on
Windows 11, read on Enrique's PC on 02/12/2026), so the reading runs on any system; the real database is read on the PC
itself (the checklist of the pull request).
"""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from desktop.infinito_desktop import outbox, panel, sensors
from desktop.infinito_desktop.sensors import notifications
from desktop.infinito_desktop.sensors.notifications import Collector, looks_secret, name_of, parse, read_database
from desktop.infinito_desktop.state import State

MADRID = timezone(timedelta(hours=1))
DEVICE = "3b1e2f60-1c2d-4e5f-8a9b-0c1d2e3f4a5b"
NOW = datetime(2026, 12, 2, 15, 0, tzinfo=MADRID).timestamp()
WHATSAPP = "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"
OUTLOOK = "Microsoft.OutlookForWindows_8wekyb3d8bbwe!Microsoft.OutlookforWindows"
DEFENDER = "Windows.Defender.SecurityCenter"
CHROME = "Chrome"
CLAUDE = "Claude_pzs8sxrjxfjjc!Claude"
POWERSHELL = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
RULES = [{"contains": "Paszoom", "label": "Paszoom"}]

SCHEMA = """
CREATE TABLE [NotificationHandler] ( [RecordId] INTEGER PRIMARY KEY, [PrimaryId] TEXT NOT NULL COLLATE NOCASE,
  [WNSId] TEXT COLLATE NOCASE, [HandlerType] TEXT, [WNFEventName] INT64, [SystemDataPropertySet] BLOB,
  [CreatedTime] DATETIME, [ModifiedTime] DATETIME, [ParentId] TEXT COLLATE NOCASE, [ContainerSid] TEXT COLLATE NOCASE);
CREATE TABLE [Notification]( [Order] INTEGER NOT NULL PRIMARY KEY, [Id] INTEGER NOT NULL, [HandlerId] INTEGER
  CONSTRAINT[NotificationToHandler] REFERENCES[NotificationHandler]([RecordId]) ON DELETE CASCADE ON UPDATE CASCADE,
  [ActivityId] GUID,[Type] TEXT NOT NULL, [Payload] BLOB, [Tag] TEXT, [Group] TEXT, [ExpiryTime] INT64,
  [ArrivalTime] INT64, [DataVersion] INT64 DEFAULT '0', [PayloadType] TEXT NOT NULL, [BootId] INT64 DEFAULT '0',
  [ExpiresOnReboot] BOOLEAN DEFAULT 'FALSE', UNIQUE([Id]) ON CONFLICT REPLACE);
"""


def toast(*lines, attribution=None) -> bytes:
    texts = "".join(f"<text>{line}</text>" for line in lines)
    if attribution:
        texts += f'<text placement="attribution">{attribution}</text>'
    return (f'<toast launch="x"><visual><binding template="ToastGeneric">{texts}</binding></visual>'
            f'<actions><action content="Responder" arguments="r"/></actions></toast>').encode("utf-8")


def filetime(at: float) -> int:
    return int(at * 10_000_000) + notifications.FILETIME_EPOCH


class Windows:
    """Windows' notification centre, as a database the test fills."""

    def __init__(self, folder):
        self.path = folder / "wpndatabase.db"
        self.next = 165000
        with sqlite3.connect(self.path) as db:
            db.executescript(SCHEMA)
            for record, app_id in enumerate((WHATSAPP, OUTLOOK, DEFENDER, CHROME, CLAUDE, POWERSHELL), 1):
                db.execute("INSERT INTO NotificationHandler (RecordId, PrimaryId, HandlerType) VALUES (?, ?, 'app')",
                           (record, app_id))
        self.handlers = {app_id: record for record, app_id in
                         enumerate((WHATSAPP, OUTLOOK, DEFENDER, CHROME, CLAUDE, POWERSHELL), 1)}

    def arrive(self, app_id, payload, at, kind="toast"):
        self.next += 1
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO Notification (Id, HandlerId, Type, Payload, ArrivalTime, PayloadType) "
                       "VALUES (?, ?, ?, ?, ?, 'Xml')", (self.next, self.handlers[app_id], kind, payload,
                                                         filetime(at)))
        return self.next

    def withdraw(self, notification_id):
        with sqlite3.connect(self.path) as db:
            db.execute("DELETE FROM Notification WHERE Id = ?", (notification_id,))


class Reader:
    def __init__(self, windows):
        self.windows, self.calls = windows, []

    def notifications(self, after):
        self.calls.append(after)
        return read_database(self.windows.path, after)

    def app_name(self, app_id):
        return None


def local(at: float) -> str:
    return datetime.fromtimestamp(at, MADRID).isoformat()


def test_a_toast_says_its_lines_and_whose_it_is():
    assert parse(toast("Ana", "¿Vienes a cenar?")) == {"lines": ["Ana", "¿Vienes a cenar?"], "attribution": None}
    assert parse(toast("Ana", "Hola", attribution="web.whatsapp.com"))["attribution"] == "web.whatsapp.com"
    legacy = b'<toast><visual><binding template="ToastText02"><text id="1">Nacho</text><text id="2">Re: fechas</text>' \
             b'</binding></visual></toast>'
    assert parse(legacy)["lines"] == ["Nacho", "Re: fechas"]
    bomb = b'<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><toast><visual><binding><text>&b;</text>' \
           b'</binding></visual></toast>'
    for wrong in (bomb, b"<tile/>", b"not xml", None, 7, b"x" * (notifications.MAX_PAYLOAD + 1)):
        assert parse(wrong) is None
    assert name_of(WHATSAPP) == ("WhatsApp", "message")
    assert name_of(OUTLOOK) == ("Outlook", "mail")
    assert name_of("microsoft.windowscommunicationsapps_8wekyb3d8bbwe!microsoft.windowslive.mail") == ("Correo", "mail")
    assert name_of("microsoft.windowscommunicationsapps_8wekyb3d8bbwe!microsoft.windowslive.calendar") == (
        "Calendario", "calendar")
    assert name_of(DEFENDER) == ("Seguridad de Windows", "system")
    assert name_of(POWERSHELL) == ("PowerShell", "system")
    assert name_of(CLAUDE) == ("Claude", "other") and name_of("OpenAI.Codex_2p2nqsd0c76g0!App") == ("Codex", "other")
    # A browser's notification is the site's that sent it.
    assert name_of(CHROME, "web.whatsapp.com") == ("WhatsApp", "message")
    assert name_of("MSEdge", "via mail.google.com") == ("Gmail", "mail")
    assert name_of(CHROME, "github.com") == ("github.com", "other") and name_of(CHROME) == ("Google Chrome", "other")
    # What Windows keeps as an app's name, when its id does not say it.
    assert name_of("308046B0AF4A39CB", display=lambda app_id: "Mozilla Thunderbird") == ("Thunderbird", "mail")
    assert name_of("308046B0AF4A39CB", display=lambda app_id: "Firefox") == ("Firefox", "other")


def test_codes_and_secrets_are_dropped_on_the_pc():
    for secret in ("Tu código de verificación es 482913", "Your Google verification code is G-123456",
                   "Código de acceso: 123 456", "Use 7781 as your login code", "Tu PIN es 4321",
                   "La contraseña del wifi es Limonero77", "Security code: AB12CD", "OTP 99887766",
                   "Mi DNI es 12345678Z"):
        assert looks_secret(secret), secret
    for message in ("¿Vienes a cenar?", "Te espero a las 21:30", "El código del proyecto está en GitHub",
                    "Reunión el 15/12/2026 a las 10:00", "Nos vemos en 2026 con el código nuevo",
                    "Pedido 4 unidades"):
        assert not looks_secret(message), message


def test_whatsapp_messages_of_one_chat_become_one_episode_with_their_texts(tmp_path):
    windows = Windows(tmp_path)
    reader = Reader(windows)
    recorder = sensors.Recorder(tmp_path, DEVICE, reader, zone=MADRID)
    before = windows.arrive(WHATSAPP, toast("Ana", "Esto llegó antes de encender el sensor"), NOW - 600)
    assert recorder.look_notifications(True, {}, True, RULES, now=NOW) == []  # the first look only finds where it is
    assert recorder.notifications.after == before
    windows.arrive(WHATSAPP, toast("Ana", "¿Vienes a cenar?"), NOW + 5)
    windows.arrive(WHATSAPP, toast("Ana", "Trae pan"), NOW + 65)
    windows.arrive(WHATSAPP, toast("Equipo Paszoom", "Nacho: el presupuesto ya está"), NOW + 70)
    windows.arrive(WHATSAPP, toast("Ana", "Tu código de verificación es 482913"), NOW + 80)  # dropped whole
    windows.arrive(DEFENDER, toast("Seguridad de Windows", "Análisis completado"), NOW + 90)  # not chosen
    withdrawn = windows.arrive(WHATSAPP, toast("Ana", "Leído antes de mirar"), NOW + 95)
    windows.withdraw(withdrawn)  # WhatsApp withdrew it when the chat was opened: never seen
    windows.arrive(WHATSAPP, toast("Ana", "Trae pan"), NOW + 99)  # the same toast again: once
    windows.arrive(WHATSAPP, b"", NOW + 100, kind="badge")  # a badge is not a notification
    assert recorder.look_notifications(True, {}, True, RULES, now=NOW + 100) == []
    assert recorder.notifications.waiting() == 3 and recorder.notifications.dropped == 1
    kept = (tmp_path / sensors.FILE).read_text(encoding="utf-8")
    assert "pan" not in kept and "Ana" not in kept and "Paszoom" not in kept  # only an id stays on disk
    windows.arrive(WHATSAPP, toast("Ana", "Te espero"), NOW + 600)
    assert recorder.look_notifications(True, {}, True, RULES, now=NOW + 600) == []
    closed = recorder.look_notifications(True, {}, True, RULES, now=NOW + 600 + 15 * 60 + 1)  # 15 minutes of quiet
    assert [event["payload"] for event in closed] == [
        {"app": "WhatsApp", "category": "message", "count": 3, "title": "Ana",
         "texts": ["¿Vienes a cenar?", "Trae pan", "Te espero"]},
        {"app": "WhatsApp", "category": "message", "count": 1, "title": "Equipo Paszoom",
         "texts": ["Nacho: el presupuesto ya está"], "label": "Paszoom"}]
    ana = closed[0]
    assert ana["capability"] == "pc.notifications" and ana["type"] == "episode" and ana["origin"] == "observed"
    assert ana["observed_from"] == local(NOW + 5) and ana["observed_to"] == local(NOW + 600)
    every = json.dumps(closed)
    for never in ("482913", "Análisis", "Leído antes", "antes de encender"):
        assert never not in every


def test_the_person_chooses_the_apps_and_whether_their_texts_go(tmp_path):
    windows = Windows(tmp_path)
    recorder = sensors.Recorder(tmp_path, DEVICE, Reader(windows), zone=MADRID)
    recorder.look_notifications(True, {}, False, [], now=NOW)
    windows.arrive(WHATSAPP, toast("Ana", "Hola"), NOW + 1)
    windows.arrive(OUTLOOK, toast("Nacho", "Presupuesto"), NOW + 2)
    windows.arrive(CLAUDE, toast("Claude", "Tarea terminada"), NOW + 3)
    windows.arrive(CHROME, toast("Luis", "¿Hablamos?", attribution="web.whatsapp.com"), NOW + 4)
    chosen = {"Outlook": False, "Claude": True}  # Outlook unticked, Claude ticked, WhatsApp as it comes
    recorder.look_notifications(True, chosen, False, [], now=NOW + 5)
    closed = recorder.stop()  # a pause: each open episode goes as it is
    assert [(event["payload"]["app"], event["payload"].get("title"), event["payload"].get("texts"))
            for event in closed] == [("WhatsApp", "Ana", None), ("Claude", "Claude", None), ("WhatsApp", "Luis", None)]
    assert recorder.notifications.after is None  # what arrives during the pause is never read
    windows.arrive(WHATSAPP, toast("Ana", "Durante la pausa"), NOW + 10)
    assert recorder.look_notifications(True, {}, True, [], now=NOW + 20) == []
    assert recorder.notifications.waiting() == 0
    # Switched off, it reads nothing, and what it had open goes unsent.
    windows.arrive(WHATSAPP, toast("Ana", "Ya encendido"), NOW + 30)
    recorder.look_notifications(True, {}, True, [], now=NOW + 40)
    assert recorder.notifications.waiting() == 1
    reader_calls = len(recorder.reader.calls)
    assert recorder.look_notifications(False, {}, True, [], now=NOW + 50) == []
    assert recorder.notifications.waiting() == 0 and len(recorder.reader.calls) == reader_calls
    assert recorder.stop() == []


def test_an_episode_ends_at_its_limits_and_a_database_that_cannot_be_read_loses_nothing(tmp_path):
    collector = Collector(after=1)
    rows = [{"id": index, "app_id": WHATSAPP, "at": NOW + index, "payload": toast("Ana", f"Mensaje {index}")}
            for index in range(notifications.MAX_COUNT + 1)]
    closed = collector.add(rows, {}, True, [], NOW + notifications.MAX_COUNT)
    assert [episode["count"] for episode in closed] == [notifications.MAX_COUNT]
    assert len(closed[0]["texts"]) == notifications.MAX_TEXTS and collector.waiting() == 1
    late = [{"id": 999, "app_id": WHATSAPP, "at": NOW + 13 * 3600, "payload": toast("Ana", "Mucho después")}]
    assert [episode["count"] for episode in collector.add(late, {}, True, [], NOW + 13 * 3600)] == [1]
    long = "palabra " * 100
    collector = Collector(after=1)
    collector.add([{"id": 2, "app_id": WHATSAPP, "at": None, "payload": toast("«Ana»​", long)}], {}, True, [], NOW)
    [episode] = collector.close()
    assert episode["title"] == '"Ana"' and episode["start"] == NOW  # cleaned as the server cleans it
    assert len(episode["texts"][0]) == notifications.MAX_TEXT and episode["texts"][0].endswith("…")

    windows = Windows(tmp_path)
    assert read_database(tmp_path / "missing.db", 5) is None
    assert read_database(windows.path, None) == (0, [])  # nothing in it yet
    first = windows.arrive(WHATSAPP, toast("Ana", "Hola"), NOW)
    assert read_database(windows.path, 999_999) == (first, [])  # Windows emptied it: start afresh
    for index in range(5):
        windows.arrive(WHATSAPP, toast("Ana", f"{index}"), NOW + index)
    upto, found = read_database(windows.path, first, limit=3)
    assert upto == first + 3 and len(found) == 3  # the next look goes on from there
    assert read_database(windows.path, upto)[0] == first + 5

    class Broken:
        def notifications(self, after):
            return None

    recorder = sensors.Recorder(tmp_path, DEVICE, Broken(), zone=MADRID)
    recorder.notifications.after = 7
    assert recorder.look_notifications(True, {}, True, [], now=NOW) == [] and recorder.notifications.after == 7


def test_the_events_are_ones_the_server_takes_and_writes(tmp_path):
    from infinito3 import remote_device_pc

    windows = Windows(tmp_path)
    recorder = sensors.Recorder(tmp_path, DEVICE, Reader(windows), zone=MADRID)
    recorder.look_notifications(True, {}, True, RULES, now=NOW)
    for index in range(9):
        windows.arrive(OUTLOOK, toast("Nacho «Paszoom»", f"Correo {index}\n" + "x" * 300), NOW + 60 * index)
    windows.arrive(WHATSAPP, toast("Ana 😀‍👍", "Hola"), NOW + 30)
    recorder.look_notifications(True, {}, True, RULES, now=NOW + 600)
    for event in recorder.stop():
        begin = datetime.fromisoformat(event["observed_from"])
        end = datetime.fromisoformat(event["observed_to"])
        words, label = remote_device_pc.read("es", event["capability"], event["payload"], begin, end, -60)
        assert words, event["payload"]
        if event["payload"]["app"] == "Outlook":
            assert words.startswith('Mi PC recibió 9 correos de Outlook de «Nacho "Paszoom"», del proyecto Paszoom, '
                                    'el 02/12/2026 entre las 15:00 y las 15:08: «Correo 0 xxx')
            assert words.endswith(" y 3 más.") and label == "Paszoom"
            assert panel.without_quotes(words) == ('Mi PC recibió 9 correos de Outlook de «Nacho "Paszoom"», del '
                                                   'proyecto Paszoom, el 02/12/2026 entre las 15:00 y las 15:08.')
        else:
            assert words == "Mi PC recibió un mensaje de WhatsApp de «Ana 😀👍», el 02/12/2026 a las 15:00: «Hola»."


def test_the_panel_says_what_it_collects_and_never_keeps_what_they_said(tmp_path):
    state = State(tmp_path)
    assert state["notification_apps"] == {} and state["notification_text"] is True
    words = dict(panel.lines(state, 0, ["note"], {}, False, NOW))
    said = words["Sensor: Notificaciones de apps"]
    assert said.startswith("Apagado.") and "las de mensajes, correo y calendario." in said
    state["sensors"] = {"notifications": True}
    state["notification_apps"] = {"Claude": True, "Outlook": False}
    state["notification_text"], state["notification_filtered"] = False, 2
    said = dict(panel.lines(state, 0, ["note", "pc.notifications"], {"notifications": 4}, False, NOW))[
        "Sensor: Notificaciones de apps"]
    assert said.startswith("Encendido.")
    for part in ("y además Claude; menos Outlook.", "Sin el texto", "su conversación: 4.",
                 "2 descartadas en el PC por parecer un código o un secreto."):
        assert part in said
    happened = [{"event_id": "n1", "capability": "pc.notifications", "outcome": "kept",
                 "text": "Mi PC recibió 2 mensajes de WhatsApp de «Ana», el 02/12/2026 entre las 15:00 y las 15:05: "
                         "«Hola» y «Trae pan»."},
                {"event_id": "n2", "capability": "pc.notifications", "outcome": "kept",
                 "text": "Mi PC recibió un aviso de Seguridad de Windows, el 02/12/2026 a las 15:00."}]
    episodes = panel.remember_sent([], happened, datetime(2026, 12, 2, 15, 20))
    assert [item["text"] for item in episodes] == [
        "Mi PC recibió un aviso de Seguridad de Windows, el 02/12/2026 a las 15:00.",
        "Mi PC recibió 2 mensajes de WhatsApp de «Ana», el 02/12/2026 entre las 15:00 y las 15:05."]
    apps = notifications.apps_seen([(WHATSAPP, False), (DEFENDER, True), (CLAUDE, False), (OUTLOOK, False)],
                                   {"Telegram": True})
    assert apps == [("Telegram", "message"), ("WhatsApp", "message"), ("Outlook", "mail"),
                    ("Seguridad de Windows", "system")]  # Claude: nothing now and not of messages


def test_an_event_the_server_does_not_know_yet_waits_for_it():
    assert outbox.outcome(400, {"error": "unknown_capability"})[0] == "later"
    assert outbox.outcome(400, {"error": "bad_payload", "detail": "x"})[0] == "refused"
    assert sensors.capabilities(["notifications"]) == ["pc.notifications"]
    assert sensors.working(["notifications"], ["note"]) == set()
    assert sensors.working(["notifications"], ["note", "pc.notifications"]) == {"notifications"}
    # A look a second (Enrique's decision, 02/12/2026): WhatsApp withdraws a notification as soon as its chat is read.
    assert notifications.NOTIFY_SECONDS == 1 and "Cada segundo" in sensors.SENSORS["notifications"]["reads"]


@pytest.mark.skipif(not notifications.database_path() or not notifications.database_path().is_file(),
                    reason="Windows' own notification database is only on Windows")
def test_windows_own_database_can_be_read_without_touching_it():
    """Read-only (mode=ro): the first look finds only where it is, and the apps come as ids, never what they said."""
    path = notifications.database_path()
    found = read_database(path, None)
    assert found is not None and found[0] >= 0 and found[1] == []
    assert all(isinstance(app_id, str) and isinstance(has, bool) for app_id, has in notifications.read_apps(path))
