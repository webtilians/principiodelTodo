"""The portal's network (/memory?view=red): the landing's engine, drawn with a person's own memory and nothing else."""
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.infinito3 import remote_red

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
ATTACK = "</script><script>alert(1)</script> & <b>negrita</b>\u2028fin"
T = {"lang": "es", "kinds": {"fact": "Hecho", "decision": "Decisión", "pending": "Pendiente", "none": "Sobre ti"},
     "tasks_states": {"proposed": "propuesta", "done": "hecha, para revisar"}, **remote_red.TEXT["es"]}


def memory(n, text, *, kind="fact", project="", author="Claude", days=0, photo=False):
    return {"id": f"id-{n}", "text": text, "kind": kind, "project": project, "author": author,
            "when": NOW - timedelta(days=days), "photo": photo}


MEMORIES = [memory(1, "Presento el viernes ante dirección.", kind="pending", project="Trabajo"),
            memory(2, "Elegimos Postgres para el piloto.", kind="decision", project="Piloto", days=10),
            memory(3, ATTACK, author="the user", days=1),
            memory(4, "El atardecer en la cordillera.", photo=True, days=2, author="ChatGPT")]
APPS = [{"client_id": "c1", "name": "Claude", "host": "claude.ai", "since": "2026-11-02", "scopes": ["memory"]},
        {"client_id": "c2", "name": "Claude", "host": "claude.ai", "since": "2026-11-20", "scopes": ["memory"]},
        {"client_id": "c3", "name": "Cursor", "host": "localhost", "since": "2026-12-01", "scopes": ["memory"]},
        {"client_id": "d1", "name": "iPhone de Rita", "host": "", "since": "2026-12-03",
         "scopes": ["infinito:device", "infinito:device:phone.photos", "infinito:device:phone.motion"]}]
DEVICES = {"d1": {"last": (NOW - timedelta(hours=3)).timestamp()}}
TASKS = [{"id": "t1", "title": "Revisar el contrato", "state": "proposed", "by": "Claude", "changed": NOW.isoformat()}]
VAULT = [{"name": "Router de casa", "note": "la del salón"}]


def built(**changes):
    given = dict(memories=MEMORIES, apps=APPS, devices=DEVICES, tasks=TASKS, vault=VAULT)
    given.update(changes)
    return remote_red.config(T, given["memories"], given["apps"], given["devices"], given["tasks"], given["vault"], now=NOW)


def family(data, name):
    return next((f for f in data["families"] if f["id"] == name), None)


def test_every_point_is_something_of_this_memory_and_nothing_is_made_up():
    data = built()
    assert data["real"] is True and all("items" in f for f in data["families"])  # no anonymous points to fill
    for f in data["families"]:
        assert f["size"] == max(3, len(f.get("tools") or f.get("members") or []) + len(f["items"]))
    memories = [item["t"] for item in family(data, "memoria")["items"]]
    assert memories == ["Presento el viernes ante dirección.", ATTACK, "Elegimos Postgres para el piloto."]  # newest first
    assert [item["t"] for item in family(data, "fotos")["items"]] == ["El atardecer en la cordillera."]
    assert [item["t"] for item in family(data, "estado")["items"]] == ["Trabajo", "Piloto"]
    assert family(data, "estado")["items"][1]["s"].startswith("parado 10 días")
    assert [item["t"] for item in family(data, "tareas")["items"]] == ["Revisar el contrato"]
    assert family(data, "boveda")["items"] == [{"t": "Router de casa", "h": "Entrada de la bóveda", "k": "Entrada de la bóveda",
                                                "g": "", "s": T["red_vault_sub"], "href": "/memory?view=vault",
                                                "go": "Abrir la bóveda"}]  # the name only, never its note
    assert family(data, "empresa") is None  # the company's tools are only there with INFINITO Teams on
    assert family(built(vault=None), "boveda")["items"] == []


def test_the_apps_and_devices_are_the_ones_signed_in_each_once():
    data = built()
    assert family(data, "apps")["members"] == ["Claude", "Cursor"]
    assert family(data, "dispositivos")["members"] == ["iPhone de Rita"]
    claude, cursor = data["sections"]["apps"]["items"]
    assert claude["detail"].startswith("2 recuerdos firmados") and claude["when"] == "ahora" and not claude["stale"]
    assert cursor["when"] == "aún nada" and cursor["stale"]
    phone = data["sections"]["dispositivos"]["items"][0]
    assert phone["when"] == "hace 3 h" and phone["tools"] == ["device_timeline", "photo_search"]
    # An app's node reaches only what it signed; what the person saved themselves is theirs.
    signed = {item["t"]: item["a"] for item in family(data, "memoria")["items"]}
    assert signed[ATTACK] == "" and signed["Presento el viernes ante dirección."] == "Claude"
    alone = built(apps=[], devices={})
    assert family(alone, "apps") is None and alone["sections"] == {} and alone["barSections"] == []


def test_the_panels_say_what_this_memory_holds_and_link_only_to_the_portal():
    data = built()
    assert [card["title"] for card in data["recall"]["cards"]] == ["Pendiente · Trabajo", "Hecho", "Hecho",
                                                                    "Decisión · Piloto"]
    assert data["recall"]["cards"][0]["href"] == "/memory?edit=id-1" and data["recall"]["cards"][2]["href"] == "/memory?photo=id-4"
    metrics = {m["label"]: m for m in data["status"]["metrics"]}
    assert metrics["Recuerdos guardados esta semana"] == {"label": "Recuerdos guardados esta semana", "value": 3, "of": 4}
    assert metrics["Pendientes y por verificar abiertos"]["value"] == 1
    assert metrics["Clientes parados más de 7 días"]["value"] == 1 and metrics["Clientes parados más de 7 días"]["of"] == 2
    assert metrics["Tareas esperando tu visto bueno"]["value"] == 1
    links = re.findall(r'"href": *"([^"]*)"', json.dumps(data, ensure_ascii=False))
    assert links and all(link.startswith("/memory?") for link in links)


def test_no_text_of_a_memory_can_close_the_data_or_run():
    data = built()
    text = remote_red.data_json(data)
    assert "<" not in text and ">" not in text and "&" not in text and "\u2028" not in text
    assert json.loads(text) == data  # the same data, once the browser reads it
    page = remote_red.page(T, data, "abc123")
    assert page.count("<script") == 2 and page.count("</script>") == 2
    assert '<script type="application/json" id="red-data">' in page
    assert re.search(r'<script nonce="abc123" src="/memory/red\.js\?v=[0-9a-f]{12}"></script>', page)
    assert remote_red.policy("default-src 'none'", "abc123") == "default-src 'none'; script-src 'nonce-abc123'"


def test_the_portal_draws_with_the_landings_own_engine_and_catalogue():
    for asset, landing in (("red.js", "red.js"), ("red.css", "red.css"), ("red-herramientas.js", "herramientas.js")):
        ours = (ROOT / "src/infinito3/assets" / asset).read_text(encoding="utf-8").replace("\r\n", "\n")
        assert ours == (ROOT / "landing/red" / landing).read_text(encoding="utf-8").replace("\r\n", "\n"), asset
    engine = remote_red.SCRIPT_FILE.read_text(encoding="utf-8")
    assert "innerHTML" not in engine and "eval(" not in engine and "insertAdjacentHTML" not in engine
    assert 'getElementById("red-data")' in engine and "JSON.parse(given.textContent)" in engine
    assert "/^\\/memory(\\?|$)/.test" in engine  # the only links it makes go to the portal
    assert set(remote_red.catalogue()["tools"]) >= {"recall", "overview", "remember", "forget"}


def test_both_languages_have_every_word():
    es, en = remote_red.TEXT["es"], remote_red.TEXT["en"]
    assert set(es) == set(en) and set(es["red_words"]) == set(en["red_words"])
    assert len(es["red_metrics"]) == len(en["red_metrics"]) == 7 and len(en["red_months"]) == 12
    ids = {f["id"] for f in remote_red.catalogue()["families"]}
    assert set(en["red_families"]) == ids and set(en["red_access"]) == set(remote_red.catalogue()["access"])
    english = remote_red.config({**T, **en, "lang": "en"}, MEMORIES, APPS, DEVICES, TASKS, VAULT, now=NOW)
    assert family(english, "memoria")["name"] == "Memory" and english["access"]["lee"] == "Reads only"
