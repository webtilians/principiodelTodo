"""HEALTH-8: Apple Health from the iPhone (phone.health). Every sample is kept once, sealed per device and day and
never as a memory; each closed day gets one memory in the server's words, which a later change replaces; erasing takes
the samples and their summaries, and the samples go in the backups. docs/INFINITO_HEALTH8_FULL_SYNC_2026-12-12.md."""
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from src.infinito3 import remote_backup, remote_device_api, remote_device_health, remote_devices
from src.infinito3.remote_device_api import SCOPE, handle

pytest.importorskip("cryptography")

MADRID = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)  # 11:00 in Madrid: the 12th is today, still open
DEVICE_ID = "3b1e2f60-1c2d-4e5f-8a9b-0c1d2e3f4a5b"
STEPS = "HKQuantityTypeIdentifierStepCount"
PULSE = "HKQuantityTypeIdentifierHeartRate"
SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
WORKOUT = "HKWorkoutTypeIdentifier"
HUAWEI = ["Salud Huawei: Europa", "com.huawei.health"]
PHONE = ["iPhone de Enrique", "com.apple.health.81A6"]


def at(day: int, hour: int, minute: int = 0) -> int:
    """Whole UTC seconds of a time in Madrid, December 2026."""
    return int(datetime(2026, 12, day, hour, minute, tzinfo=MADRID).timestamp())


def scopes(capabilities=("phone.health",)):
    return [SCOPE] + [f"{SCOPE}:{name}" for name in capabilities]


def body(kind="samples", payload=None, *, end=None, device=DEVICE_ID):
    end = end or NOW.astimezone(MADRID)
    return {"v": 1, "event_id": str(uuid.uuid4()), "device_id": device, "capability": "phone.health",
            "type": kind, "origin": "observed", "observed_from": end.isoformat(), "observed_to": end.isoformat(),
            "payload": {} if payload is None else payload}


def steps(*rows, sources=(HUAWEI, PHONE), named=STEPS, kind="cumulative", unit="count", tz="Europe/Madrid"):
    payload = {"type": named, "kind": kind, "sources": [list(source) for source in sources], "samples": [list(row) for row in rows]}
    if unit is not None:
        payload["unit"] = unit
    if tz:
        payload["tz"] = tz
    return payload


def sample_id() -> str:
    return str(uuid.uuid4()).upper()  # HealthKit's UUIDs come in capitals; the server keeps them in lower case


class Server:
    """One memory and one iPhone, as remote_device_api.handle serves them."""

    def __init__(self, tmp_path, client="c1"):
        from src.infinito3.mcp_server import AgentMemory

        self.memory = AgentMemory(str(tmp_path / "memory.db"))
        self.folder, self.key, self.client = tmp_path / "ana", os.urandom(32), client
        self.clock = [1000.0]
        self.pace = remote_devices.Pace(clock=lambda: self.clock[0])

    def send(self, event, *, granted=scopes(), now=NOW, client=None):
        self.clock[0] += 1
        return handle(folder=self.folder, key=self.key, account="ana", client_id=client or self.client,
                      device="INFINITO para iPhone", scopes=granted, raw=json.dumps(event).encode(), lang="es",
                      pace=self.pace, use=lambda action, writes=True: action(self.memory), now=now.timestamp())

    def ok(self, event, **kwargs):
        status, said, _ = self.send(event, **kwargs)
        assert status == 200, said
        return said

    def summaries(self):
        return sorted((record for record in self.memory._active() if record.content.startswith("Resumen de Apple Salud")),
                      key=lambda record: record.content)

    def base(self, client=None):
        return self.folder / remote_device_health.folder_name(client or self.client)


def test_a_batch_is_kept_sealed_per_day_once_and_never_as_memories(tmp_path):
    server = Server(tmp_path)
    first, second = sample_id(), sample_id()
    batch = steps([first, at(10, 9), at(10, 10), 4200, 0], [second, at(11, 23, 50), at(12, 0, 30), 300, 1])
    said = server.ok(body(payload=batch))
    assert said == {"saved": True, "added": 2, "duplicates": 0}
    assert server.memory._active() == []  # samples are not memories
    files = sorted(path.name for path in server.base().iterdir())
    # The second starts at 23:50 in Madrid, 22:50 UTC: it is in the UTC file of the 11th.
    assert files == ["2026-12-10.sealed", "2026-12-11.sealed", "state.sealed"]
    for path in server.base().iterdir():
        blob = path.read_bytes()
        assert blob.startswith(remote_device_health.MAGIC) and b"4200" not in blob and b"Huawei" not in blob
    # The same batch again, as after a lost answer: nothing new, and the registry of ids does not grow.
    assert server.ok(body(payload=batch)) == {"saved": True, "added": 0, "duplicates": 2}
    assert remote_device_api.read(server.folder, server.key, "ana")["seen"] == {}
    report = json.loads(remote_device_health.types_report(server.folder, server.key, "ana"))
    assert [(kept["type"], kept["samples"], kept["unit"]) for kept in report["types"]] == [(STEPS, 2, "count")]
    server.memory.close()


@pytest.mark.parametrize("payload", [
    steps(named="StepCount"),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], kind="sum"),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], unit=None),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], sources=()),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], sources=(["", "x"],)),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 5]),
    steps(["a1b2c3d4e5", at(10, 10), at(10, 9), 1, 0]),
    steps(["a1b2c3d4e5", 900_000_000, 900_000_060, 1, 0]),
    steps(["a1b2c3d4e5", at(10, 9), int(NOW.timestamp()) + 3600, 1, 0]),
    steps(["a1b2c3d4e5", at(1, 9), at(10, 9), 1, 0]),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), float("nan"), 0]),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), True, 0]),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1.5, 0], named=SLEEP, kind="category", unit=None),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], ["A1B2C3D4E5", at(10, 9), at(10, 10), 1, 0]),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0, {"Kcal": 3}]),
    steps(["a1b2c3d4e5", at(10, 9), at(10, 10), 1, 0], tz="Mars/Olympus"),
    steps(*[[f"sample-{n:05d}", at(10, 9), at(10, 10), 1, 0] for n in range(401)]),
])
def test_a_bad_batch_is_refused_before_anything_is_written(tmp_path, payload):
    server = Server(tmp_path)
    status, said, _ = server.send(body(payload=payload))
    assert status == 400 and said["error"] == "bad_payload", said
    assert not server.base().exists()
    server.memory.close()


def test_a_refused_sample_is_named_by_its_place_so_the_rest_of_its_batch_can_go(tmp_path):
    server = Server(tmp_path)
    good = [sample_id(), at(10, 9), at(10, 10), 10, 0]
    ahead = [sample_id(), at(10, 9), int(NOW.timestamp()) + 3600, 10, 0]
    status, said, _ = server.send(body(payload=steps(good, ahead)))
    assert status == 400 and said["detail"].startswith("sample 1: "), said
    status, said, _ = server.send(body(payload=steps(good, kind="sum")))
    assert status == 400 and not said["detail"].startswith("sample "), said  # the batch itself, not one sample
    assert not server.base().exists()
    assert server.ok(body(payload=steps(good)))["added"] == 1
    server.memory.close()


def test_a_type_keeps_its_unit_and_a_device_needs_the_capability(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 10, 0])))
    status, said, _ = server.send(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 10, 0], unit="km")))
    assert status == 400 and "count" in said["detail"]
    status, said, _ = server.send(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 10, 0])),
                                  granted=scopes(("phone.motion",)))
    assert status == 403 and said["error"] == "not_declared"


def test_the_whole_history_is_taken_but_not_before_2000_and_others_keep_their_week():
    now = NOW
    old = datetime(2015, 3, 1, 12, tzinfo=timezone.utc)
    assert remote_device_api.read_envelope(body(end=old), now)["capability"] == "phone.health"
    with pytest.raises(remote_device_api.Refused) as refused:
        remote_device_api.read_envelope(body(end=datetime(1999, 12, 31, tzinfo=timezone.utc)), now)
    assert refused.value.error == "too_old"
    motion = {**body(end=old), "capability": "phone.motion", "type": "episode"}
    with pytest.raises(remote_device_api.Refused):
        remote_device_api.read_envelope(motion, now)


def test_each_closed_day_is_one_memory_by_source_and_a_late_change_replaces_it(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4200, 0],
                                 [sample_id(), at(10, 18), at(10, 19), 800, 0],
                                 [sample_id(), at(10, 9), at(10, 10), 3900, 1],
                                 [sample_id(), at(11, 9), at(11, 10), 5000, 0],
                                 [sample_id(), at(12, 9), at(12, 10), 100, 0])))
    server.ok(body(payload=steps([sample_id(), at(10, 8), at(10, 8), 61, 0], [sample_id(), at(10, 20), at(10, 20), 75, 0],
                                 named=PULSE, kind="discrete", unit="count/min", sources=(HUAWEI,))))
    said = server.ok(body("synced"))
    assert said == {"saved": True, "summaries": 2, "refused": 0, "pending_days": 0}
    tenth, eleventh = server.summaries()
    assert tenth.content.startswith("Resumen de Apple Salud del 10/12/2026 (Europe/Madrid)")
    # Each source on its own: 5000 from the watch and 3900 from the phone, never 8900.
    assert "Pasos: 5.000 (Salud Huawei: Europa); 3.900 (iPhone de Enrique)" in tenth.content
    assert "8.900" not in tenth.content
    assert "Frecuencia cardíaca: media 68 lpm, mín. 61 lpm, máx. 75 lpm (2 medidas, Salud Huawei: Europa)" in tenth.content
    assert "no es un cero" in tenth.content and len(tenth.content) <= 2000
    assert "Pasos: 5.000 (Salud Huawei: Europa)" in eleventh.content
    assert tenth.metadata["origin"] == "observed" and tenth.metadata["author"] == "INFINITO para iPhone"
    assert not any("12/12/2026" in record.content for record in server.memory._active())  # today is still open
    # Asked again with nothing new: no other memory.
    assert server.ok(body("synced"))["summaries"] == 0 and len(server.memory._active()) == 2
    # A late sample of the 10th: a new summary, and the old one goes.
    server.ok(body(payload=steps([sample_id(), at(10, 21), at(10, 22), 1000, 0])))
    assert server.ok(body("synced"))["summaries"] == 1
    tenth_again = [record for record in server.summaries() if "10/12/2026" in record.content]
    assert len(tenth_again) == 1 and tenth_again[0].id != tenth.id
    assert "6.000 (Salud Huawei: Europa)" in tenth_again[0].content
    server.memory.close()


def test_a_nights_sleep_counts_on_the_day_the_person_woke_up(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 23, 30), at(11, 3), 3, 0], [sample_id(), at(11, 3), at(11, 4), 4, 0],
                                 [sample_id(), at(11, 4), at(11, 4, 10), 2, 0], [sample_id(), at(11, 4, 10), at(11, 6), 5, 0],
                                 named=SLEEP, kind="category", unit=None, sources=(HUAWEI,))))
    server.ok(body("synced"))
    [night] = server.summaries()
    assert "11/12/2026" in night.content
    assert "Sueño: dormido 6 h 20 min, profundo 1 h 00 min, REM 1 h 50 min, despierto 10 min" in night.content
    server.memory.close()


def test_a_workout_is_a_record_with_its_own_numbers(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(11, 18), at(11, 18, 45), 37, 0, {"kcal": 410, "m": 7200}],
                                 named=WORKOUT, kind="workout", unit=None, sources=(HUAWEI,))))
    server.ok(body("synced"))
    [day] = server.summaries()
    assert "Entrenamientos: 1 (carrera), 45 min, 410 kcal, 7,2 km (Salud Huawei: Europa)" in day.content
    page = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", WORKOUT, "2026-12-11",
                                                        "Europe/Madrid"))
    assert page["items"][0]["extras"] == {"kcal": 410, "m": 7200} and page["items"][0]["value"] == 37
    server.memory.close()


def test_a_summary_of_many_types_fits_in_one_memory(tmp_path):
    server = Server(tmp_path)
    for index in range(120):
        named = f"HKQuantityTypeIdentifierSomethingMeasuredNumber{index:03d}"
        server.ok(body(payload=steps([sample_id(), at(11, 9), at(11, 9), index + 0.25, 0], named=named,
                                     kind="discrete", unit="mg/dL")))
    server.ok(body("synced"))
    [day] = server.summaries()
    assert len(day.content) <= 2000 and "tipos más: el detalle está en health_samples" in day.content
    server.memory.close()


def test_a_deleted_sample_leaves_and_its_day_is_summed_up_again(tmp_path):
    server = Server(tmp_path)
    kept, dropped, alone = sample_id(), sample_id(), sample_id()
    server.ok(body(payload=steps([kept, at(10, 9), at(10, 10), 4000, 0], [dropped, at(10, 11), at(10, 12), 999, 0],
                                 [alone, at(11, 9), at(11, 10), 50, 0])))
    server.ok(body("synced"))
    assert len(server.summaries()) == 2
    # With its day, and without one (looked for in the recent days).
    deleted = {"type": STEPS, "deleted": [[dropped, "2026-12-10"], [alone, None], [sample_id(), None]]}
    assert server.ok(body("deleted", deleted))["deleted"] == 2
    server.ok(body("synced"))
    [tenth] = server.summaries()  # nothing is left of the 11th: its summary went
    assert "4.000 (Salud Huawei: Europa)" in tenth.content and "4.999" not in tenth.content
    page = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", STEPS, "2026-12-10",
                                                        "Europe/Madrid"))
    assert [item["id"] for item in page["items"]] == [kept.lower()]
    status, said, _ = server.send(body("deleted", {"type": STEPS, "deleted": [[kept, "10/12/2026"]]}))
    assert status == 400
    server.memory.close()


def test_erasing_takes_the_samples_and_their_summaries_but_disconnecting_keeps_the_summaries(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0])))
    server.ok(body("synced"))
    assert len(server.summaries()) == 1
    assert server.ok(body("erase")) == {"saved": True, "erased": True, "forgotten": 1}
    assert server.summaries() == [] and not server.base().exists()
    # Another iPhone: disconnecting it takes its samples, and its summaries stay as the person's memories.
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0])), client="c2")
    server.ok(body("synced"), client="c2")
    remote_device_api.forget_device(server.folder, server.key, "ana", "c2")
    assert not server.base("c2").exists() and len(server.summaries()) == 1
    server.memory.close()


def test_samples_of_a_local_day_come_by_pages_and_a_cursor_knows_when_they_changed(tmp_path):
    server = Server(tmp_path)
    rows = [[f"pulse-{n:04d}-0000-0000", at(11, 0) + n * 600, at(11, 0) + n * 600, 60 + n % 30, 0] for n in range(144)]
    rows.append(["pulse-late-0000-0000", at(11, 23, 59), at(11, 23, 59), 70, 0])
    rows.append(["pulse-next-0000-0000", at(12, 0, 1), at(12, 0, 1), 70, 0])
    for start in range(0, len(rows), 100):
        server.ok(body(payload=steps(*rows[start:start + 100], named=PULSE, kind="discrete", unit="count/min",
                                     sources=(HUAWEI,))))
    first = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", PULSE, "2026-12-11",
                                                         "Europe/Madrid", page_size=100, max_chars=32_000))
    assert first["total"] == 145 and len(first["items"]) == 100 and first["next_cursor"]
    assert first["items"][0]["start"] == "2026-12-11T00:00:00+01:00" and first["unit"] == "count/min"
    assert first["items"][0]["source"] == "Salud Huawei: Europa" and first["devices"] == ["INFINITO para iPhone"]
    assert first["sources"] == {"Salud Huawei: Europa": "com.huawei.health"} and "device" not in first["items"][0]
    rest = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", PULSE, "2026-12-11",
                                                        "Europe/Madrid", cursor=first["next_cursor"], page_size=100,
                                                        max_chars=32_000))
    assert len(rest["items"]) == 45 and rest["next_cursor"] is None
    assert rest["items"][-1]["id"] == "pulse-late-0000-0000"
    # In UTC the day is another: the sample of 00:01 in Madrid on the 12th is 23:01 UTC on the 11th.
    utc = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", PULSE, "2026-12-11",
                                                       page_size=200, max_chars=32_000))
    # The first six (00:00 to 00:50 in Madrid) are on the 10th in UTC.
    assert utc["total"] == 140 and utc["next_cursor"] is None
    assert "pulse-next-0000-0000" in [item["id"] for item in utc["items"]]
    assert "pulse-0005-0000-0000" not in [item["id"] for item in utc["items"]]
    server.ok(body(payload=steps(["pulse-new-0000-0000", at(11, 12, 5), at(11, 12, 5), 90, 0], named=PULSE,
                                 kind="discrete", unit="count/min", sources=(HUAWEI,))))
    stale = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", PULSE, "2026-12-11",
                                                         "Europe/Madrid", cursor=first["next_cursor"]))
    assert "error" in stale
    small = json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", PULSE, "2026-12-11",
                                                         "Europe/Madrid", page_size=200, max_chars=2000))
    assert 0 < len(small["items"]) < 146 and small["next_cursor"]
    for bad in (("HeartRate", "2026-12-11", "UTC"), (PULSE, "11/12/2026", "UTC"), (PULSE, "2026-12-11", "Nowhere/City")):
        assert "error" in json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", *bad))
    server.memory.close()


def test_a_key_that_cannot_open_the_samples_never_overwrites_them(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0])))
    before = (server.base() / "2026-12-10.sealed").read_bytes()
    server.key = os.urandom(32)
    with pytest.raises(OSError):
        server.send(body(payload=steps([sample_id(), at(10, 11), at(10, 12), 1, 0])))
    assert (server.base() / "2026-12-10.sealed").read_bytes() == before
    server.memory.close()


def test_the_samples_go_in_the_backups_and_come_back(tmp_path):
    data = tmp_path / "data"
    person = data / "accounts" / "ana"
    person.mkdir(parents=True)
    (person / "memory.sealed").write_bytes(b"INF1" + os.urandom(64))
    key = os.urandom(32)
    batch = remote_device_health.read_samples(steps([sample_id(), at(10, 9), at(10, 10), 4000, 0]), NOW.timestamp())
    remote_device_health.add(person, key, "ana", "c1", batch, device="INFINITO para iPhone", offset=-60)
    base = person / remote_device_health.folder_name("c1")
    (base / "notes.txt").write_text("never copied")
    said = remote_backup.backup(data, tmp_path / "copies")
    copy = next((tmp_path / "copies").iterdir())
    files = remote_backup._read(copy)
    names = sorted(name for name in files if "/health-" in name)
    assert names == [f"accounts/ana/{base.name}/2026-12-10.sealed", f"accounts/ana/{base.name}/state.sealed"]
    assert "Saved" in said
    restored = tmp_path / "restored"
    remote_backup.restore(copy, restored)
    page = json.loads(remote_device_health.samples_page(restored / "accounts" / "ana", key, "ana", STEPS, "2026-12-10",
                                                        "Europe/Madrid"))
    assert [item["value"] for item in page["items"]] == [4000]
    assert not remote_backup.MEMBER.fullmatch(f"accounts/ana/{base.name}/../memory.sealed")
    assert not remote_backup.MEMBER.fullmatch(f"accounts/ana/{base.name}/notes.txt")


def test_apple_health_keeps_a_pace_of_its_own_for_the_first_sending(tmp_path):
    server = Server(tmp_path)
    for index in range(50):  # one batch right after another, as the whole history goes
        server.clock[0] -= 1  # no time passes between them
        server.ok(body(payload=steps([sample_id(), at(10, 9) + index, at(10, 9) + index, 1, 0])))
    assert server.pace.event.allow("ana")  # the other events' pace is untouched
    server.memory.close()


NEW_DEVICE = "9f8e7d6c-5b4a-4321-9876-0fedcba98765"


def page_of(server, named, day):
    return json.loads(remote_device_health.samples_page(server.folder, server.key, "ana", named, day, "Europe/Madrid",
                                                        page_size=200))


def test_signing_in_again_goes_on_with_the_earlier_sign_ins_samples_instead_of_sending_them_again(tmp_path):
    server = Server(tmp_path)
    first, second = sample_id(), sample_id()
    batch = steps([first, at(10, 9), at(10, 10), 4000, 0], [second, at(11, 9), at(11, 10), 300, 1])
    server.ok(body(payload=batch))
    server.ok(body("synced"))
    [summary] = [record.id for record in server.summaries() if "10/12/2026" in record.content]
    # The same iPhone signs in again (a new OAuth client and a new device id) and asks first to go on with the earlier.
    adopt = {"client": "c1", "device": DEVICE_ID}
    said = server.ok(body("adopt", adopt, device=NEW_DEVICE), client="c2")
    assert said == {"saved": True, "known": True, "adopted": True, "samples": 2}
    assert not server.base("c1").exists() and (server.base("c2") / "state.sealed").exists()
    assert not list(server.folder.glob("*.adopting"))
    # Sealed again under the new folder's name: it reads, and the same batch from the new sign-in is nothing new.
    assert [item["id"] for item in page_of(server, STEPS, "2026-12-10")["items"]] == [first.lower()]
    assert server.ok(body(payload=batch, device=NEW_DEVICE), client="c2")["added"] == 0
    # A later change of the 10th replaces the summary the earlier sign-in wrote, instead of adding a second one.
    server.ok(body(payload=steps([sample_id(), at(10, 18), at(10, 19), 1000, 0]), device=NEW_DEVICE), client="c2")
    server.ok(body("synced", device=NEW_DEVICE), client="c2")
    tenth = [record for record in server.summaries() if "10/12/2026" in record.content]
    assert len(tenth) == 1 and tenth[0].id != summary
    # Once is enough: this sign-in now has its samples (and the earlier one was still this memory's).
    again = server.ok(body("adopt", adopt, device=NEW_DEVICE), client="c2")
    assert again["adopted"] is False and again["known"] is True
    server.memory.close()


@pytest.mark.parametrize("asked, known", [
    ({"client": "c1", "device": "0000aaaa-0000-0000-0000-000000000000"}, False),  # another device's id
    ({"client": "nobody", "device": DEVICE_ID}, False),  # not one of this memory's devices: the iPhone asks first
    ({"client": "c2", "device": NEW_DEVICE}, True),  # itself
])
def test_adopting_needs_one_of_this_memorys_devices_with_the_id_it_had(tmp_path, asked, known):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0])))
    server.ok(body(payload=steps([sample_id(), at(11, 9), at(11, 10), 1, 0]), device=NEW_DEVICE), client="c2")
    said = server.ok(body("adopt", asked, device=NEW_DEVICE), client="c2")
    assert said["adopted"] is False and said["known"] is known
    assert (server.base("c1") / "state.sealed").exists()
    server.memory.close()


def test_a_sign_in_that_already_sent_samples_does_not_adopt_and_a_bad_adopt_is_refused(tmp_path):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0])))
    server.ok(body(payload=steps([sample_id(), at(11, 9), at(11, 10), 1, 0]), device=NEW_DEVICE), client="c2")
    said = server.ok(body("adopt", {"client": "c1", "device": DEVICE_ID}, device=NEW_DEVICE), client="c2")
    assert said["adopted"] is False and (server.base("c1") / "state.sealed").exists()
    for bad in ({"client": "c1"}, {"client": "c1", "device": "short"}, {"client": "a b", "device": DEVICE_ID}):
        status, said, _ = server.send(body("adopt", bad, device=NEW_DEVICE), client="c2")
        assert status == 400 and said["error"] == "bad_payload", said
    server.memory.close()


def test_a_failure_while_adopting_leaves_the_earlier_folder_whole_and_it_is_asked_again(tmp_path, monkeypatch):
    server = Server(tmp_path)
    server.ok(body(payload=steps([sample_id(), at(10, 9), at(10, 10), 4000, 0], [sample_id(), at(11, 9), at(11, 10), 1, 0])))
    before = {path.name: path.read_bytes() for path in server.base("c1").iterdir()}
    real, calls = remote_device_health._write, []

    def failing(*args, **kwargs):
        calls.append(args[3])
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(remote_device_health, "_write", failing)
    with pytest.raises(OSError):
        server.send(body("adopt", {"client": "c1", "device": DEVICE_ID}, device=NEW_DEVICE), client="c2")
    monkeypatch.setattr(remote_device_health, "_write", real)
    assert {path.name: path.read_bytes() for path in server.base("c1").iterdir()} == before
    assert not server.base("c2").exists()
    # The half-made copy is not a device: nothing reads it twice.
    assert page_of(server, STEPS, "2026-12-10")["total"] == 1
    said = server.ok(body("adopt", {"client": "c1", "device": DEVICE_ID}, device=NEW_DEVICE), client="c2")
    assert said["adopted"] is True and not list(server.folder.glob("*.adopting"))
    server.memory.close()


def test_folders_an_earlier_sign_in_left_are_read_once_and_a_deletion_reaches_them_all(tmp_path):
    server = Server(tmp_path)
    kept, dropped = sample_id(), sample_id()
    batch = steps([kept, at(10, 9), at(10, 10), 4000, 0], [dropped, at(10, 11), at(10, 12), 999, 0])
    # Before adopt existed: each sign-in sent the whole history again into a folder of its own.
    server.ok(body(payload=batch))
    server.ok(body(payload=batch, device=NEW_DEVICE), client="c2")
    page = page_of(server, STEPS, "2026-12-10")
    assert page["total"] == 2 and sorted(item["id"] for item in page["items"]) == sorted([kept.lower(), dropped.lower()])
    report = json.loads(remote_device_health.types_report(server.folder, server.key, "ana"))
    assert [(kept_["type"], kept_["samples"]) for kept_ in report["types"]] == [(STEPS, 2)]
    # The new sign-in says a sample is gone: it goes from the earlier folder too, or it would still be read there.
    deleted = {"type": STEPS, "deleted": [[dropped, "2026-12-10"]]}
    assert server.ok(body("deleted", deleted, device=NEW_DEVICE), client="c2")["deleted"] == 1
    assert [item["id"] for item in page_of(server, STEPS, "2026-12-10")["items"]] == [kept.lower()]
    report = json.loads(remote_device_health.types_report(server.folder, server.key, "ana"))
    assert [(kept_["type"], kept_["samples"]) for kept_ in report["types"]] == [(STEPS, 1)]
    server.memory.close()
