"""A person's own memory as an AI sees it (/memory?view=red): the landing's network, drawn with what this memory holds.

The landing's page (landing/red/) shows the network with examples, for anyone. This one is behind the portal's sign-in
and draws the same network with the person's own things: their memories, grouped by client, their photos, their
clients with their last activity, their tasks, the names in their vault (never a value), the apps signed in to their
memory and their devices. The tools are the same real ones, from the same catalogue.

The engine is the landing's own script, of which assets/ keeps a copy that a test holds equal to landing/red/. It
makes this the portal's second page with a script, and the page stays as safe as the others because:
- the script is a file of the package, the same for everyone, allowed by a nonce for this answer only;
- what is the person's travels as JSON in a script element of type application/json, which never runs, with <, >
  and & escaped so no text can close it;
- the script only ever writes that text as text (textContent), never as HTML, and links only to /memory.
"""
import functools
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import urlencode

ASSETS = Path(__file__).parent / "assets"
SCRIPT_FILE = ASSETS / "red.js"
STYLE_FILE = ASSETS / "red.css"
TOOLS_FILE = ASSETS / "red-herramientas.js"
SCRIPT_PATH = "/memory/red.js"
STALE_DAYS = 7
MAX_MEMORIES = 300   # the most recent: enough to see the shape of a memory without slowing a phone
MAX_PHOTOS = 40
MAX_PROJECTS = 30
MAX_TASKS = 40
MAX_VAULT = 40
RECALL_CARDS = 6
YOU = "the user"     # mcp_server.BY_THE_USER: what the person saved themselves

TEXT = {
    "es": {
        "nav_red": "Red", "red_title": "Tu memoria, como la ve una IA", "red_back": "← Tu portal",
        "red_hint_desk": "Arrastra para moverte · rueda para acercarte · pulsa un punto",
        "red_hint_touch": "Arrastra · pellizca · toca un punto",
        "red_sr": ("Cada punto de la red es algo de tu memoria: tus recuerdos, tus clientes, tus fotos, tus tareas y los "
                   "nombres de tu bóveda. Los puntos marcados son las herramientas con las que una IA lo alcanza. "
                   "La misma información está en las demás páginas de tu portal."),
        "red_tools": "Herramientas", "red_menu": "herramientas",
        "red_words": {"close": "cerrar", "closeLabel": "Cerrar ", "toolNote": "Lo que la IA lee de esta herramienta",
                      "access": "Acceso", "family": "Familia", "reach": "Alcanza", "points": " puntos de la red",
                      "via": "vía ", "of": " de ", "open": "Abrir en tu portal"},
        "red_recall_call": "Lo último que guardaste", "red_recall_note": "Tus recuerdos · solo tú los ves",
        "red_status_call": "¿Cómo va todo?", "red_status_note": "Tus datos, ahora mismo",
        "red_metrics": ["Recuerdos guardados esta semana", "Pendientes y por verificar abiertos",
                        "Clientes con actividad esta semana", "Clientes parados más de 7 días",
                        "Apps que guardaron algo esta semana", "Tareas esperando tu visto bueno", "Fotos en tu memoria"],
        "red_apps_title": "Apps conectadas", "red_apps_label": "App conectada",
        "red_apps_call": "Las apps con la sesión abierta en tu memoria", "red_apps_note": "Tus datos · cada recuerdo lo firma el servidor",
        "red_apps_foot": "Cambia su nivel o desconéctalas en Apps.",
        "red_devices_title": "Dispositivos", "red_devices_label": "Dispositivo",
        "red_devices_call": "Lo que tus dispositivos pueden mandar a tu memoria", "red_devices_note": "Tus datos",
        "red_devices_foot": "Apaga lo que no quieras que manden en Apps.",
        "red_signed": "{n} recuerdos firmados", "red_signed_one": "1 recuerdo firmado", "red_since": "desde {day}",
        "red_none_yet": "aún nada", "red_never": "sin noticias aún",
        "red_kind": "Tipo", "red_client": "Cliente", "red_by": "Guardado por", "red_date": "Fecha", "red_you": "Tú",
        "red_edit": "Corregir o borrar", "red_photo": "Foto", "red_see_photo": "Ver la foto",
        "red_project": "Cliente", "red_memories": "Recuerdos", "red_open": "Abiertos", "red_last": "Última actividad",
        "red_see_project": "Ver sus recuerdos", "red_quiet": "parado {n} días", "red_active": "activo",
        "red_open_n": "{n} abiertos",
        "red_task": "Tarea", "red_task_by": "propuesta por {who}", "red_see_tasks": "Ver tus tareas",
        "red_vault": "Entrada de la bóveda", "red_vault_sub": "Solo el nombre: el valor nunca sale de la bóveda",
        "red_see_vault": "Abrir la bóveda",
        "red_now": "ahora", "red_hours": "hace {n} h", "red_yesterday": "ayer", "red_days": "hace {n} días",
        "red_months": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic"],
        "red_families": {}, "red_access": {},
    },
    "en": {
        "nav_red": "Network", "red_title": "Your memory, as an AI sees it", "red_back": "← Your portal",
        "red_hint_desk": "Drag to move · scroll to zoom · click a point",
        "red_hint_touch": "Drag · pinch · tap a point",
        "red_sr": ("Each point of the network is something in your memory: your memories, your clients, your photos, your "
                   "tasks and the names in your vault. The marked points are the tools an AI reaches them with. The "
                   "same information is on the other pages of your portal."),
        "red_tools": "Tools", "red_menu": "tools",
        "red_words": {"close": "close", "closeLabel": "Close ", "toolNote": "What the AI reads of this tool (in Spanish)",
                      "access": "Access", "family": "Family", "reach": "Reaches", "points": " points of the network",
                      "via": "via ", "of": " of ", "open": "Open in your portal"},
        "red_recall_call": "What you saved last", "red_recall_note": "Your memories · only you see them",
        "red_status_call": "How is it all going?", "red_status_note": "Your figures, right now",
        "red_metrics": ["Memories saved this week", "Pending and to-verify still open", "Clients active this week",
                        "Clients quiet for over 7 days", "Apps that saved something this week",
                        "Tasks waiting for your approval", "Photos in your memory"],
        "red_apps_title": "Connected apps", "red_apps_label": "Connected app",
        "red_apps_call": "The apps signed in to your memory", "red_apps_note": "Your data · the server signs each memory",
        "red_apps_foot": "Change their level or disconnect them in Apps.",
        "red_devices_title": "Devices", "red_devices_label": "Device",
        "red_devices_call": "What your devices can send to your memory", "red_devices_note": "Your data",
        "red_devices_foot": "Switch off what they should not send in Apps.",
        "red_signed": "{n} memories signed", "red_signed_one": "1 memory signed", "red_since": "since {day}",
        "red_none_yet": "nothing yet", "red_never": "not heard from yet",
        "red_kind": "Kind", "red_client": "Client", "red_by": "Saved by", "red_date": "Date", "red_you": "You",
        "red_edit": "Correct or delete", "red_photo": "Photo", "red_see_photo": "See the photo",
        "red_project": "Client", "red_memories": "Memories", "red_open": "Open", "red_last": "Last activity",
        "red_see_project": "See its memories", "red_quiet": "quiet for {n} days", "red_active": "active",
        "red_open_n": "{n} open",
        "red_task": "Task", "red_task_by": "proposed by {who}", "red_see_tasks": "See your tasks",
        "red_vault": "Vault entry", "red_vault_sub": "Only the name: the value never leaves the vault",
        "red_see_vault": "Open the vault",
        "red_now": "now", "red_hours": "{n} h ago", "red_yesterday": "yesterday", "red_days": "{n} days ago",
        "red_months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "red_families": {"memoria": "Memory", "estado": "Status", "apps": "Connected apps", "personas": "People",
                         "fotos": "Photos", "dispositivos": "Devices", "salud": "Health", "archivos": "Files",
                         "boveda": "Vault", "empresa": "Company", "tareas": "Tasks", "cognicion": "Cognitive engine",
                         "reflexiones": "Reflections"},
        "red_access": {"lee": "Reads only", "escribe": "Writes to your memory", "borra": "Deletes from your memory",
                       "propone": "Proposes; you decide", "muestra": "Shows it to you, not to the AI",
                       "pide": "Asks your device"},
    },
}

# What each kind of device capability lets an AI read back, among the catalogue's tools.
_DEVICE_TOOLS = (("phone.photos", ("photo_search",)), ("phone.visual", ("photo_request",)), ("health", ("health_samples",)))


@functools.lru_cache(maxsize=1)
def catalogue() -> dict:
    """The tools and their families, as the landing draws them: the JSON assigned in red-herramientas.js."""
    text = TOOLS_FILE.read_text(encoding="utf-8")
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


@functools.lru_cache(maxsize=1)
def script() -> bytes:
    return SCRIPT_FILE.read_bytes()


def script_address() -> str:
    """Where the page loads the engine from, with its fingerprint, so a new version is never taken from a cache."""
    return f"{SCRIPT_PATH}?v={hashlib.sha256(script()).hexdigest()[:12]}"


def policy(base: str, nonce: str) -> str:
    """The portal's policy, and one script: the engine, by the nonce of this answer."""
    return f"{base}; script-src 'nonce-{nonce}'"


def _day(t: dict, moment: Optional[datetime]) -> str:
    if moment is None:
        return ""
    return f"{moment.day} {t['red_months'][moment.month - 1]} {moment.year}"


def _ago(t: dict, moment: Optional[datetime], now: datetime) -> str:
    if moment is None:
        return ""
    hours = int((now - moment).total_seconds() // 3600)
    if hours < 1:
        return t["red_now"]
    if hours < 24:
        return t["red_hours"].format(n=hours)
    return t["red_yesterday"] if hours < 48 else t["red_days"].format(n=hours // 24)


def _moment(value) -> Optional[datetime]:
    """A time as the tasks and devices keep it: seconds since 1970 or ISO text."""
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), timezone.utc)
        moment = datetime.fromisoformat(str(value))
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _who(t: dict, author: str) -> str:
    return t["red_you"] if not author or author == YOU else author


def _memory_item(t: dict, memory: dict, photo: bool) -> dict:
    kind, project, author = t["kinds"].get(memory["kind"], memory["kind"]), memory["project"], memory["author"]
    when = _day(t, memory["when"])
    rows = [[t["red_kind"], kind]] + ([[t["red_client"], project]] if project else [])
    rows += [[t["red_by"], _who(t, author)], [t["red_date"], when]]
    return {"t": memory["text"], "h": t["red_photo"] if photo else kind, "k": kind, "g": project,
            "s": " · ".join(part for part in (project, when, _who(t, author)) if part),
            "a": "" if author == YOU else author, "rows": rows,
            "href": "/memory?" + urlencode({"photo" if photo else "edit": memory["id"]}),
            "go": t["red_see_photo"] if photo else t["red_edit"]}


def _projects(t: dict, memories: Sequence[dict], now: datetime) -> List[dict]:
    groups: Dict[str, List[dict]] = {}
    for memory in memories:
        if memory["project"].strip():
            groups.setdefault(memory["project"].strip().casefold(), []).append(memory)
    found = []
    for group in sorted(groups.values(), key=lambda g: max(m["when"] for m in g), reverse=True)[:MAX_PROJECTS]:
        last = max(m["when"] for m in group)
        quiet = max((now - last).days, 0)
        still_open = sum(m["kind"] in ("pending", "to_verify") for m in group)
        name = max(group, key=lambda m: m["when"])["project"].strip()
        state = t["red_quiet"].format(n=quiet) if quiet >= STALE_DAYS else t["red_active"]
        found.append({"t": name, "h": t["red_project"], "k": t["red_project"], "g": "quiet" if quiet >= STALE_DAYS else "",
                      "s": " · ".join(part for part in (state, t["red_open_n"].format(n=still_open) if still_open else "")
                                      if part),
                      "rows": [[t["red_memories"], str(len(group))], [t["red_open"], str(still_open)],
                               [t["red_last"], _day(t, last)]],
                      "href": "/memory?" + urlencode({"project": name}), "go": t["red_see_project"],
                      "quiet": quiet})
    return found


def _task_item(t: dict, task: dict) -> dict:
    state = t.get("tasks_states", {}).get(task.get("state"), str(task.get("state") or ""))
    who = str(task.get("by") or "")
    when = _day(t, _moment(task.get("changed") or task.get("at")))
    return {"t": str(task.get("title") or ""), "h": t["red_task"], "k": state, "g": str(task.get("state") or ""),
            "s": " · ".join(part for part in (state, t["red_task_by"].format(who=who) if who else "", when) if part),
            "rows": [[t["red_kind"], state], [t["red_date"], when]], "href": "/memory?view=tasks", "go": t["red_see_tasks"]}


def _unique(name: str, taken: set) -> str:
    name, n = (name or "?").strip() or "?", 2
    found = name
    while found in taken:
        found, n = f"{name} ({n})", n + 1
    taken.add(found)
    return found


def config(t: dict, memories: Sequence[dict], apps: Sequence[dict], devices: Dict[str, dict], tasks: Sequence[dict],
           vault: Optional[Sequence[dict]], *, enterprise: bool = False, now: Optional[datetime] = None) -> dict:
    """What the engine draws, all of it this person's: memories are dicts of id, text, kind, project, author, when
    (an aware datetime) and photo; apps are the sign-ins of remote_accounts.apps_of; devices the registry of
    remote_device_api.read by client id; tasks those of remote_tasks; vault the entries' names, or None."""
    from . import remote_device_api

    now = now or datetime.now(timezone.utc)
    base = catalogue()
    memories = sorted(memories, key=lambda m: m["when"], reverse=True)
    photos = [m for m in memories if m["photo"]]
    plain = [m for m in memories if not m["photo"]]
    week = [m for m in memories if (now - m["when"]).days < STALE_DAYS]
    projects = _projects(t, memories, now)

    # Apps and devices, each name once: they are the network's nodes for who and what writes in the memory.
    taken = set(base["tools"])
    signed: Dict[str, List[datetime]] = {}
    for memory in memories:
        if memory["author"] and memory["author"] != YOU:
            signed.setdefault(memory["author"], []).append(memory["when"])
    app_items, device_items, seen_apps = [], [], set()
    caps = remote_device_api.TEXT[t["lang"]]["device_caps"]
    for app in apps:
        if remote_device_api.is_device(app.get("scopes")):
            heard = _moment((devices.get(app["client_id"]) or {}).get("last"))
            names = remote_device_api.capabilities(app.get("scopes"))
            tools = sorted({tool for name in names for part, found in _DEVICE_TOOLS if part in name for tool in found}
                           | ({"device_timeline"} if names else set()))
            device_items.append({"name": _unique(app["name"], taken),
                                 "detail": "; ".join(caps.get(name, name) for name in names) or app.get("host", ""),
                                 "when": _ago(t, heard, now) if heard else t["red_never"],
                                 "stale": heard is None or (now - heard).days >= STALE_DAYS,
                                 "tools": [tool for tool in tools if tool in base["tools"]]})
            continue
        if app["name"] in seen_apps:
            continue
        seen_apps.add(app["name"])
        mine = signed.get(app["name"], [])
        last = max(mine) if mine else None
        count = t["red_signed_one"] if len(mine) == 1 else t["red_signed"].format(n=len(mine))
        app_items.append({"name": _unique(app["name"], taken),
                          "detail": " · ".join(part for part in (count, t["red_since"].format(day=app.get("since", "")))),
                          "when": _ago(t, last, now) if last else t["red_none_yet"],
                          "stale": last is None or (now - last).days >= STALE_DAYS, "signed": app["name"]})

    items = {"memoria": [_memory_item(t, m, False) for m in plain[:MAX_MEMORIES]],
             "fotos": [_memory_item(t, m, True) for m in photos[:MAX_PHOTOS]],
             "estado": [{k: v for k, v in p.items() if k != "quiet"} for p in projects],
             "tareas": [_task_item(t, task) for task in sorted(tasks, key=lambda x: str(x.get("changed") or ""),
                                                                 reverse=True)[:MAX_TASKS]],
             "boveda": [{"t": str(entry.get("name") or ""), "h": t["red_vault"], "k": t["red_vault"], "g": "",
                         "s": t["red_vault_sub"], "href": "/memory?view=vault", "go": t["red_see_vault"]}
                        for entry in (vault or [])[:MAX_VAULT]]}
    # An app's node links to the memories it signed: the memories know it by the name it signed with.
    renamed = {item["signed"]: item["name"] for item in app_items}
    for item in items["memoria"]:
        item["a"] = renamed.get(item["a"], "")
    members = {"apps": [item["name"] for item in app_items], "dispositivos": [item["name"] for item in device_items]}
    families = []
    for family in base["families"]:
        if family["id"] == "empresa" and not enterprise:
            continue
        if family.get("section") and not members[family["id"]]:
            continue
        shaped = dict(family, items=items.get(family["id"], []),
                      name=t["red_families"].get(family["id"], family["name"]))
        if family.get("section"):
            shaped["members"] = members[family["id"]]
        hubs = len(shaped.get("tools") or shaped.get("members") or [])
        shaped["size"] = max(3, hubs + len(shaped["items"]))
        families.append(shaped)

    sections = {}
    for key, found in (("apps", app_items), ("dispositivos", device_items)):
        if found:
            short = "apps" if key == "apps" else "devices"
            sections[key] = {"title": t[f"red_{short}_title"], "label": t[f"red_{short}_label"],
                             "call": t[f"red_{short}_call"], "note": t[f"red_{short}_note"],
                             "footer": t[f"red_{short}_foot"],
                             "items": [{k: v for k, v in item.items() if k != "signed"} for item in found]}

    cards = []
    for memory in memories[:RECALL_CARDS]:
        kind = t["kinds"].get(memory["kind"], memory["kind"])
        meta = " · ".join(part for part in (f'{t["red_kind"]}: {kind}',
                                            f'{t["red_client"]}: {memory["project"]}' if memory["project"] else "") if part)
        cards.append({"title": " · ".join(part for part in (kind, memory["project"]) if part),
                      "body": memory["text"] if len(memory["text"]) <= 140 else memory["text"][:139].rstrip() + "…",
                      "full": [line for line in memory["text"].splitlines() if line.strip()] + [meta],
                      "when": " · ".join(part for part in (_day(t, memory["when"]), _who(t, memory["author"])) if part),
                      "href": "/memory?" + urlencode({"photo" if memory["photo"] else "edit": memory["id"]}),
                      "go": t["red_see_photo"] if memory["photo"] else t["red_edit"]})

    labels = t["red_metrics"]

    def part(label: str, value: int, whole: int) -> dict:
        return {"label": label, "value": value, **({"of": whole} if whole else {"max": 1})}

    waiting = sum(task.get("state") in ("proposed", "returned") for task in tasks)
    metrics = [part(labels[0], len(week), len(memories)),
               {"label": labels[1], "value": sum(m["kind"] in ("pending", "to_verify") for m in memories),
                "max": max(len(memories), 1)},
               part(labels[2], sum(p["quiet"] < STALE_DAYS for p in projects), len(projects)),
               part(labels[3], sum(p["quiet"] >= STALE_DAYS for p in projects), len(projects)),
               part(labels[4], sum(not item["stale"] for item in app_items), len(app_items)),
               part(labels[5], waiting, len(tasks)),
               {"label": labels[6], "value": len(photos), "max": max(len(memories), 1)}]

    return {"seed": base.get("seed", 1), "real": True, "words": t["red_words"], "bar": base["bar"],
            "barMinor": base.get("barMinor", []), "barSections": [key for key in base.get("barSections", []) if key in sections],
            "access": {**base["access"], **t["red_access"]}, "families": families, "sections": sections,
            "tools": base["tools"],
            "recall": {"call": t["red_recall_call"], "note": t["red_recall_note"], "cards": cards},
            "status": {"call": t["red_status_call"], "note": t["red_status_note"], "metrics": metrics}}


def data_json(data: dict) -> str:
    """The data as JSON that can sit inside a script element: nothing in it can close the element or open another."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for char, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"), ("\u2028", "\\u2028"),
                          ("\u2029", "\\u2029")):
        text = text.replace(char, escaped)
    return text


def page(t: dict, data: dict, nonce: str) -> str:
    """The whole page: the network fills the screen, as on the landing, with a way back to the portal."""
    e = html.escape
    return (f'<!doctype html><html lang="{e(t["lang"])}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{e(t["red_title"])} · INFINITO</title><meta name="theme-color" content="#02050b">'
            f'<style>{STYLE_FILE.read_text(encoding="utf-8")}</style></head><body>'
            f'<canvas class="net" aria-hidden="true"></canvas>'
            f'<header class="caption"><a class="caption-brand" href="/memory">{e(t["red_back"])}</a>'
            f'<h1 class="caption-title">{e(t["red_title"])}</h1>'
            f'<p class="caption-hint"><span class="hint-desk">{e(t["red_hint_desk"])}</span>'
            f'<span class="hint-touch">{e(t["red_hint_touch"])}</span></p></header>'
            f'<p class="sr-only">{e(t["red_sr"])}</p>'
            f'<div class="panels" aria-live="polite"></div>'
            f'<div class="tip" role="tooltip" hidden><span class="tip-name"></span><span class="tip-sub"></span></div>'
            f'<nav class="bar" aria-label="{e(t["red_tools"])}"><button class="bar-toggle" type="button" aria-expanded="false" '
            f'aria-controls="tools"><span class="burger" aria-hidden="true"><i></i><i></i><i></i></span>'
            f'<span>{e(t["red_menu"])}</span></button><ul class="bar-tools" id="tools"></ul></nav>'
            f'<script type="application/json" id="red-data">{data_json(data)}</script>'
            f'<script nonce="{e(nonce)}" src="{e(script_address())}"></script></body></html>')
