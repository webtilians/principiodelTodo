import json

import pytest

from src.infinito3.mcp_server import AgentMemory
from src.infinito3.remote_apps import allowed

SOURCE = "observado por INFINITO para iPhone (visitas detectadas por el sistema)"


@pytest.fixture
def memory(tmp_path):
    m = AgentMemory(str(tmp_path / "memory.db"))
    try:
        yield m
    finally:
        m.close()


def observed(memory, text, begin, end, event, cap="phone.visit", source=SOURCE):
    answer = memory.remember(text, "fact", source, date=end, author="INFINITO para iPhone",
                             origin="observed", event=event,
                             observation={"capability": cap, "type": "completed",
                                          "observed_from": begin, "observed_to": end})
    assert answer.startswith("Remembered as ")
    return answer.split()[2].rstrip(".")


def day(memory, day="2026-12-09", **options):
    return json.loads(memory.device_timeline(day, tz="Europe/Madrid", **options))


def test_observed_order_and_day_overlap_not_upload_order(memory):
    late = observed(memory, "El teléfono detectó una visita posterior.", "2026-12-09T15:00:00+01:00",
                    "2026-12-09T16:00:00+01:00", "later")
    early = observed(memory, "El teléfono detectó una visita que cruza medianoche.",
                     "2026-12-08T23:45:00+01:00", "2026-12-09T00:15:00+01:00", "earlier")
    observed(memory, "El teléfono detectó una visita que termina justo a medianoche.",
             "2026-12-08T23:00:00+01:00", "2026-12-09T00:00:00+01:00", "previous")
    point = observed(memory, "El teléfono guardó una ubicación puntual.",
                     "2026-12-09T00:00:00+01:00", "2026-12-09T00:00:00+01:00", "point",
                     cap="phone.place")
    memory.remember("A plan for a visit.", "proposal", SOURCE, date="2026-12-09")
    response = day(memory)
    assert response["total"] == 3
    assert [r["memory_id"] for r in response["records"]] == [early, point, late]
    assert response["records"][0]["observed_from"] == "2026-12-08T23:45:00+01:00"


def test_repeated_text_different_devices_or_events_not_collapsed(memory):
    a = observed(memory, "El teléfono registró una estancia.", "2026-12-09T10:00:00Z",
                 "2026-12-09T11:00:00Z", "a")
    b = observed(memory, "El teléfono registró una estancia.", "2026-12-09T10:00:00Z",
                 "2026-12-09T11:00:00Z", "b")
    assert a != b and day(memory)["total"] == 2
    memory.remember("El teléfono registró una estancia.", "fact", "agent repeat")
    memory.store.consolidate()
    assert day(memory)["total"] == 2
    assert memory.forget([a], []).startswith("Deleted")
    assert [r["memory_id"] for r in day(memory)["records"]] == [b]


def test_legacy_record_only_uses_trusted_known_end(memory):
    memory.remember("Con el GPS activado, mi teléfono recorrió una distancia.", "fact",
                    "observado por INFINITO para iPhone (GPS)", date="2026-12-09T12:00:00+01:00",
                    author="INFINITO para iPhone", origin="observed", event="old")
    memory.remember("An agent says this was a trip.", "fact",
                    "observado por INFINITO para iPhone (GPS)", date="2026-12-09",
                    author="INFINITO para iPhone")
    result = day(memory)
    assert result["total"] == result["legacy_end_only_total"] == 1
    record = result["records"][0]
    assert record["observed_from"] is None and record["time_precision"] == "end_only"


def test_dst_days_pagination_and_snapshot_change(memory):
    day1 = "2026-10-25"
    for hour in (8, 9):
        observed(memory, f"El teléfono detectó estancia {hour}.", f"{day1}T{hour:02d}:00:00Z",
                 f"{day1}T{hour:02d}:30:00Z", str(hour))
    first = day(memory, day1, page_size=1)
    assert first["day_start"].endswith("+02:00") and first["day_end"].endswith("+01:00")
    second = day(memory, day1, cursor=first["next_cursor"], page_size=1)
    assert first["total"] == second["total"] == 2
    assert first["records"][0]["memory_id"] != second["records"][0]["memory_id"]
    assert second["next_cursor"] is None
    observed(memory, "El teléfono detectó otra estancia.", f"{day1}T11:00:00Z",
             f"{day1}T12:00:00Z", "11")
    assert day(memory, day1, cursor=first["next_cursor"])["reason"] == "snapshot_changed"


def test_input_limits_and_read_only_access(memory):
    assert json.loads(memory.device_timeline("20261209"))["reason"] == "invalid_day"
    assert json.loads(memory.device_timeline("2026-12-09", tz="Not/AZone"))["reason"] == "invalid_timezone"
    assert day(memory, page_size=0)["reason"] == "invalid_page_size"
    assert day(memory, cursor="bad")["reason"] == "invalid_cursor"
    assert day(memory, max_chars=500)["reason"] == "invalid_max_chars"
    assert allowed("read", "device_timeline")
    assert allowed("add", "device_timeline")


def test_day_summary_clips_and_unions_without_inventing_coverage(memory):
    observed(memory, "Visita estimada anterior al día.", "2026-12-08T23:30:00+01:00",
             "2026-12-09T01:00:00+01:00", "visit-a")
    observed(memory, "Visita estimada solapada.", "2026-12-09T00:30:00+01:00",
             "2026-12-09T02:00:00+01:00", "visit-b")
    observed(memory, "Sesión GPS con muestras.", "2026-12-09T01:00:00+01:00",
             "2026-12-09T03:00:00+01:00", "track", cap="phone.track")
    observed(memory, "Ubicación puntual guardada.", "2026-12-09T12:00:00+01:00",
             "2026-12-09T12:00:00+01:00", "point", cap="phone.place")
    memory.remember("Recorrido antiguo de mi teléfono.", "fact",
                    "observado por INFINITO para iPhone (GPS)",
                    date="2026-12-09T18:00:00+01:00", author="INFINITO para iPhone",
                    origin="observed", event="legacy")
    result = day(memory, page_size=1)
    summary = result["day_summary"]
    assert summary["scope"] == "all_matching_records"
    assert result["total"] == 5 and result["returned"] == 1
    assert summary["counts"] == {"phone.place": 1, "phone.track": 2, "phone.visit": 2}
    assert summary["visit_interval_seconds"] == 7200
    assert summary["trip_interval_seconds"] == 7200
    assert summary["visit_trip_overlap_seconds"] == 3600
    assert summary["union_interval_seconds"] == 10800
    assert summary["seconds_outside_known_intervals"] == 75600
    assert day(memory, cursor=result["next_cursor"], page_size=2)["day_summary"] == summary


@pytest.mark.parametrize("civil_day,seconds", [("2026-03-29", 82800), ("2026-10-25", 90000)])
def test_day_summary_respects_dst_and_empty_evidence(memory, civil_day, seconds):
    result = day(memory, civil_day)
    assert result["total"] == 0
    summary = result["day_summary"]
    assert summary["civil_day_seconds"] == seconds
    assert summary["union_interval_seconds"] == 0
    assert summary["seconds_outside_known_intervals"] == seconds
    assert "unknown, not inactivity" in summary["interpretation"]


def test_summary_recomputed_after_forget_without_saved_copy(memory):
    first = observed(memory, "Visita estimada de una hora.", "2026-12-09T09:00:00+01:00",
                     "2026-12-09T10:00:00+01:00", "visit-a")
    observed(memory, "Otra visita estimada de una hora.", "2026-12-09T11:00:00+01:00",
             "2026-12-09T12:00:00+01:00", "visit-b")
    before = day(memory, page_size=1)
    assert before["day_summary"]["union_interval_seconds"] == 7200
    memory.forget([first], [])
    assert day(memory, cursor=before["next_cursor"])["reason"] == "snapshot_changed"
    after = day(memory)
    assert after["total"] == 1
    assert after["day_summary"]["union_interval_seconds"] == 3600
    assert first not in json.dumps(after)


def test_empty_summary_obeys_budget(memory):
    response = day(memory, max_chars=1000)
    if response["status"] == "error":
        assert response["reason"] == "summary_exceeds_budget"
        response = day(memory, max_chars=response["required_chars"])
    assert response["status"] == "ok" and response["total"] == 0
