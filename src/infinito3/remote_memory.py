"""A person's own page for their memory: see it, search it, correct it and delete from it, with no AI in between.

An agent can only do what its app lets it, and ChatGPT refuses to run forget. So the memory tool memory_page answers
with a link here, where the person confirms the deletion themselves. The page is also how anyone sees what INFINITO
keeps about them, which no chat can show as plainly.

A link opens nothing by itself, because chat apps may fetch one first: it only names which memories to confirm, and
holds no key. The page always asks for the password, which is what unseals the memory. That key is then kept for a
quarter of an hour the same way an app's sign-in keeps it: wrapped under a token of which the server stores only a
hash, in a cookie that scripts cannot read and other sites cannot send. There are no scripts on the page, but for
the devices view, whose own script reads the phone's motion sensors (remote_devices.py), and the network view, which
draws the memory as an AI sees it with the landing's engine and only ever writes it as text (remote_red.py).

Whatever a person types to correct a memory goes through the same checks as what an agent sends (remember), so a
secret cannot reach the memory this way either, and what was typed is not sent back. The same goes for the words of a
photo, which the person adds here and which is kept sealed (remote_photos.py).
"""
import calendar as _calendar
import functools
import hmac
import html
import os
import re
import secrets
import unicodedata
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Sequence
from urllib.parse import urlencode

from . import (remote_apps, remote_cognition, remote_cognition_profile, remote_device_api, remote_devices, remote_guidelines, remote_photos,
               remote_portal, remote_red, remote_reflections, remote_shares, remote_tasks, remote_vault)
from .mcp_server import BY_THE_USER, KINDS, OPEN_KINDS, OVERVIEW_OPEN_ITEMS, STALE_DAYS, AgentMemory, _day
from .remote_accounts import (_HEADERS, MIN_PASSWORD, NAME, _STYLE as _BASE_STYLE, _page, _texts, client_address,
                              signup_guard_fields)
from .types import MemoryRecord

SESSION = "memory-session"
LINK = "memory-link"
SESSION_SECONDS = 900
ROLEPLAY_SESSION = "roleplay-session"  # opens the game tables and nothing else (remote_roleplay_page.py)
LINK_SECONDS = 600
PAGE_SIZE = 50
MAX_IDS = 500
COOKIE = "infinito_memory"
# Memories saved without saying what they are: mostly what someone told an app about themselves.
NO_KIND = "none"
NEURONS = KINDS + (NO_KIND,)
# The calendar: a month (2026-12) and a day (2026-12-02), as the page's links carry them.
MONTH = re.compile(r"\d{4}-\d{2}")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

TOOL_DESCRIPTION = ("A link to the page where the user sees their memory and searches, corrects or deletes it "
                    "themselves. Give it memory_ids to have them confirm deleting those: use it when your app blocks "
                    "or refuses forget, as ChatGPT does, or when they want to look before deleting. Find the ids first "
                    "with list_memories or recall. Nothing is deleted until the user confirms on that page.")
# It changes nothing by itself; only the person on the page can.
TOOL_HINTS = {"title": "Memory page", "readOnlyHint": True, "openWorldHint": False}
INSTRUCTIONS = """
- If your app blocks or refuses forget, do not give up and do not say it is deleted: call memory_page with those ids and
  give the user the link, so they confirm it themselves. It is also the page to offer when they want to see what is kept."""
NEEDS_ACCOUNT = "The memory page needs an INFINITO account with sign-in; this memory uses a private address."


def _adaptive():
    """S10's module (adaptive_shadow.py), only with INFINITO_ADAPTIVE_SHADOW=on: otherwise it is not even imported."""
    if os.environ.get("INFINITO_ADAPTIVE_SHADOW", "").strip().lower() != "on":
        return None
    from . import adaptive_shadow

    return adaptive_shadow


def server_instructions() -> str:
    """What every app is told when it connects to a server with sign-in: how to use a memory, the same for everyone. The
    memory page shows it word for word, next to the person's own guidelines."""
    from . import remote_guidelines, remote_reflections, remote_tasks
    from .mcp_server import INSTRUCTIONS as GENERAL

    return (GENERAL + INSTRUCTIONS + remote_guidelines.INSTRUCTIONS + remote_tasks.INSTRUCTIONS
            + remote_reflections.INSTRUCTIONS)

TEXT = {
    "es": {
        "title": "Tu memoria",
        "sign_in_note": "Escribe tu contraseña para abrirla. Antes, comprueba que esta dirección es la de tu INFINITO.",
        "asked": "Tu IA te pide que confirmes qué borrar. Lo verás aquí antes de que se borre nada.",
        "go_in": "Abrir mi memoria",
        "signup_note": "Solo necesitas un nombre y una contraseña: sin correo y sin invitación.",
        "signup_ready": "Tu memoria ya existe y está vacía. El siguiente paso es conectar tu primera IA.",
        "signup_connect": "Ya lo he guardado, conectar mi primera IA", "signup_open": "Ir a mi memoria",
        "session_over": "Tu sesión ha terminado. Vuelve a entrar.",
        "link_expired_title": "Este enlace ha caducado",
        "link_expired": "Pídele a tu IA uno nuevo, o <a href=\"/memory\">abre tu memoria</a> y hazlo desde ahí.",
        "other_memory": "Este enlace es de otra memoria. <a href=\"/memory\">Vuelve a la tuya</a>.",
        "count": "{n} recuerdos", "count_one": "1 recuerdo", "count_of": "{n} de {total} recuerdos",
        "empty": "Tu memoria está vacía. Lo que le cuentes a tus IAs aparecerá aquí.",
        "nothing_found": "No hay nada con esa búsqueda.",
        "search": "Buscar", "search_hint": "Palabras que contenga",
        "calendar_title": "Calendario", "calendar_prev": "Mes anterior", "calendar_next": "Mes siguiente",
        "calendar_today": "Hoy", "calendar_month": "{month} de {year}", "calendar_day": "{day} de {month} de {year}",
        "months": ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
                   "noviembre", "diciembre"),
        "weekdays": (("L", "lunes"), ("M", "martes"), ("X", "miércoles"), ("J", "jueves"), ("V", "viernes"),
                     ("S", "sábado"), ("D", "domingo")),
        "calendar_in_month": "{count} en {month}", "calendar_pick": "Pulsa un día para ver sus recuerdos.",
        "calendar_dated": "Cada recuerdo está en el día en que pasó o se dijo; si no se sabe, en el que se guardó. "
                          "Los días van en hora UTC.",
        "calendar_empty_day": "Ese día no tiene recuerdos con estos filtros.",
        "all_projects": "Todos los clientes", "all_kinds": "Todos los tipos", "clear": "Quitar filtros",
        "kinds": {"fact": "Hecho", "decision": "Decisión", "agreement": "Acuerdo", "pending": "Pendiente",
                  "proposal": "Propuesta", "assumption": "Suposición", "to_verify": "Por verificar", "none": "Sobre ti"},
        "kind_about": {"fact": "lo que es así", "decision": "lo que se decidió", "agreement": "lo acordado con alguien",
                       "pending": "lo que falta por hacer", "proposal": "ideas sin decidir",
                       "assumption": "lo que se da por supuesto", "to_verify": "lo que hay que comprobar",
                       "none": "lo que les has contado a tus IAs"},
        "menu": "Menú",
        "source": "fuente", "by": "guardado por", "by_you": "guardado por ti", "correct": "Corregir",
        "delete_marked": "Borrar los marcados", "delete_found": "Borrar los {n} de este filtro",
        "newer": "Más recientes", "older": "Más antiguos", "sign_out": "Cerrar sesión",
        "none_marked": "No has marcado ninguno.",
        "confirm_title": "¿Borrar para siempre?",
        "confirm": "Se borrarán {n} recuerdos, con los valores anteriores de esos hechos. Desmarca los que quieras "
                   "conservar.",
        "confirm_one": "Se borrará este recuerdo, con los valores anteriores de ese hecho.",
        "confirm_copies": "Las copias de seguridad lo conservan, sellado, hasta caducar: 14 días en el servidor y 30 en "
                          "el ordenador que las descargue.",
        "go_delete": "Borrar para siempre", "cancel": "Cancelar",
        "gone_title": "No queda nada que borrar",
        "gone": "Esos recuerdos ya no están en tu memoria.",
        "deleted_title": "Borrado",
        "deleted": "Se han borrado {n} recuerdos. Tus IAs dejarán de encontrarlos.",
        "deleted_one": "Se ha borrado 1 recuerdo. Tus IAs dejarán de encontrarlo.",
        "back": "Volver a tu memoria", "back_chat": "Ya puedes volver al chat.",
        "correct_title": "Corregir un recuerdo",
        "correct_note": "La versión anterior se borra, y tus IAs verán solo esta.",
        "text": "Qué debe recordar", "go_correct": "Guardar la corrección",
        "unchanged": "No has cambiado nada.",
        "refused": "No se ha guardado, y el recuerdo sigue como estaba: parece una clave o es una pregunta, y eso no "
                   "va en la memoria.",
        "corrected": "Corregido.",
        "missing_title": "Ese recuerdo ya no está",
        "bad_form": "Esta página se ha quedado antigua. Vuelve a abrir tu memoria.",
        "vault": "Tu bóveda", "vault_note": "Solo los nombres: para ver o borrar una clave te pedirá la clave maestra.",
        "vault_show": "Ver", "vault_delete": "Borrar",
        "photo_add": "Añadir una foto", "photo_file": "La foto o el pantallazo", "photo_about": "Qué es",
        "photo_about_hint": "Por ejemplo: el cartel del refugio en el viaje a la cordillera",
        "photo_project": "Cliente o proyecto (si quieres)",
        "photo_note": "JPG, PNG, WebP o GIF, hasta 20 MB. Se guarda cifrada, y tus IAs la encuentran por lo que escribas aquí.",
        "photo_go": "Guardar la foto", "photo_saved": "Foto guardada.", "photo_title": "Tu foto",
        "photo_empty": "No has elegido ninguna foto.", "photo_too_big": "Esa foto pasa de 20 MB y no se ha guardado.",
        "photo_heic": "Las fotos HEIC aún no se pueden guardar. Pásala a JPG o haz un pantallazo de ella.",
        "photo_unknown": "Ese archivo no es una imagen JPG, PNG, WebP o GIF, y no se ha guardado.",
        "photo_full": "Tu espacio para fotos está lleno. Borra alguna antes de añadir otra.",
        "photo_refused": "No se ha guardado: lo que has escrito parece una clave o es una pregunta, y eso no va en la "
                         "memoria.",
    },
    "en": {
        "title": "Your memory",
        "sign_in_note": "Type your password to open it. First, check that this address is your INFINITO's.",
        "asked": "Your AI asks you to confirm what to delete. You will see it here before anything is deleted.",
        "go_in": "Open my memory",
        "signup_note": "All you need is a name and a password: no email, no invitation.",
        "signup_ready": "Your memory exists and is empty. The next step is to connect your first AI.",
        "signup_connect": "I have kept it, connect my first AI", "signup_open": "Go to my memory",
        "session_over": "Your session has ended. Sign in again.",
        "link_expired_title": "This link has expired",
        "link_expired": "Ask your AI for a new one, or <a href=\"/memory\">open your memory</a> and do it from there.",
        "other_memory": "This link belongs to another memory. <a href=\"/memory\">Back to yours</a>.",
        "count": "{n} memories", "count_one": "1 memory", "count_of": "{n} of {total} memories",
        "empty": "Your memory is empty. What you tell your AIs will appear here.",
        "nothing_found": "Nothing matches that search.",
        "search": "Search", "search_hint": "Words it contains",
        "calendar_title": "Calendar", "calendar_prev": "Previous month", "calendar_next": "Next month",
        "calendar_today": "Today", "calendar_month": "{month} {year}", "calendar_day": "{month} {day}, {year}",
        "months": ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                   "November", "December"),
        "weekdays": (("M", "Monday"), ("T", "Tuesday"), ("W", "Wednesday"), ("T", "Thursday"), ("F", "Friday"),
                     ("S", "Saturday"), ("S", "Sunday")),
        "calendar_in_month": "{count} in {month}", "calendar_pick": "Click a day to see its memories.",
        "calendar_dated": "Each memory sits on the day it happened or was said; if that is not known, on the day it "
                          "was saved. Days are in UTC.",
        "calendar_empty_day": "That day has no memories with these filters.",
        "all_projects": "All clients", "all_kinds": "All kinds", "clear": "Clear filters",
        "kinds": {"fact": "Fact", "decision": "Decision", "agreement": "Agreement", "pending": "Pending",
                  "proposal": "Proposal", "assumption": "Assumption", "to_verify": "To verify", "none": "About you"},
        "kind_about": {"fact": "what is so", "decision": "what was decided", "agreement": "what was agreed with someone",
                       "pending": "what is still to do", "proposal": "ideas not decided yet",
                       "assumption": "what is taken for granted", "to_verify": "what needs checking",
                       "none": "what you told your AIs"},
        "menu": "Menu",
        "source": "source", "by": "saved by", "by_you": "saved by you", "correct": "Correct",
        "delete_marked": "Delete the marked ones", "delete_found": "Delete the {n} in this filter",
        "newer": "Newer", "older": "Older", "sign_out": "Sign out",
        "none_marked": "You marked none.",
        "confirm_title": "Delete for good?",
        "confirm": "{n} memories will be deleted, with the earlier values of those facts. Unmark any you want to keep.",
        "confirm_one": "This memory will be deleted, with the earlier values of that fact.",
        "confirm_copies": "Backups keep it, sealed, until they age out: 14 days on the server and 30 on a computer that "
                          "brings them.",
        "go_delete": "Delete for good", "cancel": "Cancel",
        "gone_title": "Nothing left to delete",
        "gone": "Those memories are no longer in your memory.",
        "deleted_title": "Deleted",
        "deleted": "{n} memories were deleted. Your AIs will no longer find them.",
        "deleted_one": "1 memory was deleted. Your AIs will no longer find it.",
        "back": "Back to your memory", "back_chat": "You can go back to the chat.",
        "correct_title": "Correct a memory",
        "correct_note": "The earlier version is deleted, and your AIs will see only this one.",
        "text": "What it should remember", "go_correct": "Save the correction",
        "unchanged": "You changed nothing.",
        "refused": "Not saved, and the memory stays as it was: it looks like a secret, or it is a question, and those "
                   "do not go in the memory.",
        "corrected": "Corrected.",
        "missing_title": "That memory is gone",
        "bad_form": "This page has gone stale. Open your memory again.",
        "vault": "Your vault", "vault_note": "Names only: seeing or deleting a secret asks for the master password.",
        "vault_show": "Show", "vault_delete": "Delete",
        "photo_add": "Add a photo", "photo_file": "The photo or screenshot", "photo_about": "What it is",
        "photo_about_hint": "For example: the sign at the refuge on the trip to the mountains",
        "photo_project": "Client or project (if you like)",
        "photo_note": "JPG, PNG, WebP or GIF, up to 20 MB. It is kept encrypted, and your AIs find it by what you write here.",
        "photo_go": "Save the photo", "photo_saved": "Photo saved.", "photo_title": "Your photo",
        "photo_empty": "You chose no photo.", "photo_too_big": "That photo is over 20 MB and was not saved.",
        "photo_heic": "HEIC photos cannot be kept yet. Turn it into a JPG or take a screenshot of it.",
        "photo_unknown": "That file is not a JPG, PNG, WebP or GIF picture, and was not saved.",
        "photo_full": "Your space for photos is full. Delete some before adding another.",
        "photo_refused": "Not saved: what you wrote looks like a secret, or it is a question, and those do not go in the "
                         "memory.",
    },
}

_STYLE = """
main { max-width: 46rem; }
h2 { font-size: 1.1rem; margin: 1.8rem 0 .3rem; }
.filters { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin-bottom: 1rem; }
.filters .wide { grid-column: 1 / -1; }
@media (max-width: 34rem) { .filters { grid-template-columns: 1fr; } .card { padding: 1.1rem; } }
.filters input[type=search], .filters select, textarea { width: 100%; padding: .55rem .7rem; font: inherit; color: inherit;
  background: transparent; border: 1px solid var(--line); border-radius: 9px; }
.filters select option { color: var(--ink); background: #101634; }
textarea { min-height: 7rem; resize: vertical; }
.filters button { margin: 0; }
.row { display: flex; align-items: center; justify-content: space-between; gap: .75rem; flex-wrap: wrap; }
.memo { display: flex; gap: .7rem; padding: .8rem 0; border-top: 1px solid var(--line); }
.memo input { margin: .3rem 0 0; flex: none; width: 1.05rem; height: 1.05rem; }
.memo label { font-weight: 400; margin: 0; overflow-wrap: anywhere; white-space: pre-wrap; }
.memo > div { min-width: 0; flex: 1; }
.meta { color: var(--soft); font-size: .86rem; margin: .2rem 0 0; overflow-wrap: anywhere; }
button.quiet { width: auto; margin: 0; padding: .4rem .8rem; font-weight: 500; color: var(--accent);
  background: transparent; border: 1px solid var(--line); }
button.bad, button.bad-quiet { width: auto; margin: 0; padding: .55rem 1rem; }
button.bad { color: #240a08; background: var(--bad); }
button.bad-quiet { font-weight: 500; color: var(--bad); background: transparent; border: 1px solid var(--line); }
.actions { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; align-items: center; }
.ok { font-weight: 600; margin: 0 0 1rem; }
.cal-head { display: flex; align-items: center; gap: .6rem; margin: 0 0 1rem; }
.cal-head h2 { margin: 0; flex: 1; text-align: center; font-size: 1.25rem; }
.cal-move, .cal-today { display: inline-flex; align-items: center; justify-content: center; min-width: 2.2rem;
  height: 2.2rem; padding: 0 .7rem; color: var(--accent); text-decoration: none; border: 1px solid var(--line);
  border-radius: 9px; font-size: 1.1rem; }
.cal-today { font-size: .9rem; font-weight: 600; }
.cal-move:hover, .cal-today:hover { background: rgba(103, 232, 249, .08); }
table.cal { width: 100%; table-layout: fixed; border-collapse: separate; border-spacing: .3rem; margin: .8rem 0 .3rem; }
.cal th { color: var(--soft); font-size: .8rem; font-weight: 600; padding: 0 0 .2rem; }
.cal th abbr { text-decoration: none; }
.cal td { height: 4.6rem; vertical-align: top; padding: 0; border: 1px solid var(--line); border-radius: 10px; }
.cal td.out { border-color: transparent; }
.cal td > span.n { display: block; padding: .35rem .45rem; color: var(--soft); font-size: .85rem; }
.cal td.has { background: rgba(103, 232, 249, .05); }
.cal td.today { border-color: var(--accent-2); }
.cal td.on { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; background: rgba(103, 232, 249, .12); }
.cal a { display: flex; flex-direction: column; height: 100%; padding: .35rem .45rem; color: var(--ink);
  text-decoration: none; border-radius: 10px; }
.cal a:hover { background: rgba(167, 139, 250, .12); }
.cal a .n { font-size: .85rem; color: var(--soft); }
.cal a .c { font-size: 1.15rem; font-weight: 700; line-height: 1.2; }
.cal .dots { display: flex; flex-wrap: wrap; gap: .2rem; margin-top: auto; }
.cal .dots i { width: .5rem; height: .5rem; border-radius: 50%; background: var(--c); }
@media (max-width: 34rem) { table.cal { border-spacing: .15rem; } .cal td { height: 3.4rem; }
  .cal a, .cal td > span.n { padding: .2rem .25rem; } .cal a .c { font-size: .95rem; } }
pre.preview { max-height: 22rem; overflow: auto; margin: .4rem 0 0; padding: .8rem .95rem; white-space: pre-wrap;
  overflow-wrap: anywhere; font: .82rem/1.5 ui-monospace, Consolas, monospace; background: rgba(5, 10, 30, .55);
  border: 1px solid var(--line); border-radius: 9px; }
"""


class _Refused(Exception):
    """What was typed cannot be a memory; raised inside a sealed use, so nothing is written."""


def answer_with_link(issuer: str, memory_ids: Sequence[str], known: Sequence[str], issue) -> str:
    """What the agent tells the person; the link only says which memories, and opens nothing by itself."""
    wanted = list(dict.fromkeys(memory_ids or []))
    if not wanted:
        return (f"Give the user this link and ask them to open it: {issuer}/memory\n"
                "They sign in there with their password and can see, search, correct and delete their memories.")
    if len(wanted) > MAX_IDS:
        return f"Not done: at most {MAX_IDS} memories in one link."
    kept = set(known)
    unknown = [memory_id for memory_id in wanted if memory_id not in kept]
    if unknown:
        return f"Not done: unknown ids: {', '.join(unknown)}. Find them with list_memories or recall."
    token = issue({"ids": wanted})
    return (f"Give the user this link and ask them to open it: {issuer}/memory?r={token}\n"
            f"They sign in there with their password and confirm deleting these {len(wanted)} memories themselves. It "
            f"lasts {LINK_SECONDS // 60} minutes. Nothing is deleted until they confirm, so do not say it is done: "
            "check with recall afterwards.")


def _counted(t: dict, key: str, n: int) -> str:
    return t[f"{key}_one"] if n == 1 else t[key].format(n=n)


def _plain(text: str) -> str:
    """Without capitals or accents, so "camion" finds "camión"."""
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c))


def _matches(record: MemoryRecord, words: Sequence[str]) -> bool:
    where = _plain(" ".join(str(part) for part in (record.content, record.metadata.get("project") or "",
                                                   record.metadata.get("source") or "",
                                                   record.metadata.get("author") or "")))
    return all(word in where for word in words)


def _kind_of(record: MemoryRecord) -> str:
    kind = record.metadata.get("kind")
    return kind if kind in KINDS else NO_KIND


def _found(memory: AgentMemory, query: str, project: str, kind: str, day: str = "") -> dict:
    """Newest first, since what someone comes to fix is usually what was just said. The neurons count what the search
    and the client leave, before choosing a kind, so choosing one does not empty the others. A day (2026-12-02) keeps
    only the memories of that day, as the calendar shows them."""
    records = memory._active()
    projects = sorted({str(r.metadata["project"]) for r in records if r.metadata.get("project")}, key=str.casefold)
    words = _plain(query).split()
    matching = [r for r in reversed(memory._active(project or None)) if _matches(r, words)
                and (not day or _day(r) == day)]
    kinds: Dict[str, int] = {}
    for record in matching:
        kinds[_kind_of(record)] = kinds.get(_kind_of(record), 0) + 1
    shown = [r for r in matching if _kind_of(r) == kind] if kind in NEURONS else matching
    return {"records": shown, "total": len(records), "projects": projects, "kinds": kinds}


def _when(record: MemoryRecord) -> datetime:
    """When it was said, always with a time zone; an imported email keeps its own date."""
    said = record.metadata.get("said_at")
    try:
        moment = datetime.fromisoformat(str(said)) if said else record.created_at
    except ValueError:
        moment = record.created_at
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _ago(t: dict, moment: datetime, now: datetime) -> str:
    hours = int((now - moment).total_seconds() // 3600)
    if hours < 1:
        return t["now"]
    if hours < 24:
        return t["hours_ago"].format(n=hours)
    return t["yesterday"] if hours < 48 else t["days_ago"].format(n=hours // 24)


def _home(t: dict, memory: AgentMemory, now: Optional[datetime] = None) -> dict:
    """What the vault home shows, all of it from this person's memory."""
    now = now or datetime.now(timezone.utc)
    records = memory._active()
    counts: Dict[str, int] = {}
    for record in records:
        counts[_kind_of(record)] = counts.get(_kind_of(record), 0) + 1
    recent = []
    for record in sorted(records, key=_when, reverse=True)[:3]:
        author = str(record.metadata.get("author") or "")
        recent.append({"id": record.id, "text": record.content, "kind": _kind_of(record),
                       "label": t["kinds"][_kind_of(record)], "ago": _ago(t, _when(record), now),
                       "photo": record.metadata.get("photo"),
                       "chip": str(record.metadata.get("project") or ("" if author == BY_THE_USER else author))})
    projects = {str(r.metadata["project"]).strip().casefold() for r in records if str(r.metadata.get("project") or "").strip()}
    return {"total": len(records), "counts": counts, "recent": recent, "projects": len(projects)}


def _projects(memory: AgentMemory, now: Optional[datetime] = None) -> List[dict]:
    """Each client with its last activity, its counts and what is still open, most recently active first."""
    now = now or datetime.now(timezone.utc)
    groups: Dict[str, List[MemoryRecord]] = {}
    for record in memory._active():
        name = str(record.metadata.get("project") or "").strip()
        if name:
            groups.setdefault(name.casefold(), []).append(record)
    found = []
    for records in sorted(groups.values(), key=lambda rs: max(_when(r) for r in rs), reverse=True):
        last = max(_when(record) for record in records)
        kinds: Dict[str, int] = {}
        for record in records:
            kinds[_kind_of(record)] = kinds.get(_kind_of(record), 0) + 1
        quiet = max((now - last).days, 0)
        still_open = [r.content for r in records if r.metadata.get("kind") in OPEN_KINDS][-OVERVIEW_OPEN_ITEMS:]
        found.append({"name": str(records[-1].metadata["project"]), "last": _day(max(records, key=_when)), "quiet": quiet,
                      "stale": quiet >= STALE_DAYS, "kinds": kinds, "open": still_open})
    return found


def _chosen(memory: AgentMemory, memory_ids: Sequence[str]) -> List[MemoryRecord]:
    wanted = set(memory_ids)
    return [record for record in reversed(memory._active()) if record.id in wanted]


def _delete(memory: AgentMemory, memory_ids: Sequence[str]) -> int:
    return memory.store.purge([record.id for record in _chosen(memory, memory_ids)])


def _correct(memory: AgentMemory, memory_id: str, text: str) -> str:
    """The new words take the place of the old ones; if they are refused nothing changes, since _Refused skips the
    write. The old memory goes first: deleting it afterwards would take the new one along, as a later value of it."""
    record = next((r for r in memory._active() if r.id == memory_id), None)
    if record is None:
        raise KeyError(memory_id)
    about = {name: record.metadata.get(name) for name in ("kind", "source", "project", "photo")}
    if text == record.content:
        return "unchanged"
    memory.store.purge([memory_id])
    said = record.metadata.get("said_at")
    answer = memory.remember(text, **about, date=str(said) if said else None, author=BY_THE_USER) \
        if any(about.values()) else memory.remember(text, author=BY_THE_USER)
    if not answer.startswith("Remembered"):
        raise _Refused()
    # The new words have a new id: a copy shared with someone goes along with them (remote_shares.py).
    memory.replaced = {memory_id: answer.split()[2].rstrip(".")}
    return "corrected"


def _meta(t: dict, record: MemoryRecord) -> str:
    e, about = html.escape, [_day(record)]
    if record.metadata.get("kind") in t["kinds"]:
        about.append(t["kinds"][record.metadata["kind"]])
    if record.metadata.get("project"):
        about.append(e(str(record.metadata["project"])))
    if record.metadata.get("source"):
        about.append(f'{t["source"]}: {e(str(record.metadata["source"]))}')
    author = record.metadata.get("author")
    if author:
        about.append(t["by_you"] if author == BY_THE_USER else f'{t["by"]} {e(str(author))}')
    return " · ".join(about)


def _item(t: dict, record: MemoryRecord, *, checked: bool = False, correct: bool = True, shared: Sequence[str] = ()) -> str:
    e = html.escape
    fix = f' · <a href="/memory?edit={e(record.id)}">{t["correct"]}</a>' if correct else ""
    photo = record.metadata.get("photo")
    if correct and not photo:  # a photo is not shared yet: only words are
        fix += f' · <a href="/memory?share={e(record.id)}">{t["share_link"]}</a>'
    if shared:
        fix = f' · {t["shared_with"].format(names=e(", ".join(shared)))}{fix}'
    thumb = (f'<a class="thumb" href="/memory?{urlencode({"photo": record.id})}">{remote_portal.photo_image(photo)}</a>'
             if photo else "")
    return (f'<div class="memo"><input type="checkbox" name="id" value="{e(record.id)}" id="m-{e(record.id)}"'
            f'{" checked" if checked else ""}>{thumb}<div><label for="m-{e(record.id)}">{e(record.content)}</label>'
            f'<p class="meta">{_meta(t, record)}{fix}</p></div></div>')


def _hidden(**fields: str) -> str:
    return "".join(f'<input type="hidden" name="{name}" value="{html.escape(value)}">' for name, value in fields.items())


def sign_in_body(t: dict, token: str, *, name: str = "", error: str = "") -> str:
    e = html.escape
    asked = f'<p class="note">{t["asked"]}</p>' if token else ""
    first_time = f'<div class="links"><a href="/memory?new=1">{t["to_signup"]}</a></div>' if not token else ""
    return (f'{asked}<p class="note">{t["sign_in_note"]}</p><form method="post" action="/memory">'
            + _hidden(action="signin", r=token)
            + f'<label for="name">{t["name"]}</label><input id="name" name="name" type="text" value="{e(name)}" '
              'autocomplete="username" autocapitalize="none" spellcheck="false" required>'
              f'<label for="password">{t["password"]}</label><input id="password" name="password" type="password" '
              'autocomplete="current-password" required>'
            + (f'<p class="error" role="alert">{e(error)}</p>' if error else "")
            + f'<button type="submit">{t["go_in"]}</button></form>{first_time}')


def signup_body(t: dict, stamp: str, *, name: str = "", error: str = "") -> str:
    """Anyone can create a memory here: a name and a password, with no invitation and no app to come from."""
    e = html.escape
    return (f'<p class="note">{t["signup_note"]}</p><form method="post" action="/memory">' + _hidden(action="signup")
            + signup_guard_fields(t, stamp)
            + f'<label for="name">{t["name"]}</label><input id="name" name="name" type="text" value="{e(name)}" '
              'autocomplete="username" autocapitalize="none" spellcheck="false" required>'
              f'<p class="hint">{t["name_hint"]}</p>'
              f'<label for="password">{t["password"]}</label><input id="password" name="password" type="password" '
              f'autocomplete="new-password" required><p class="hint">{t["password_hint"].format(n=MIN_PASSWORD)}</p>'
              f'<label for="repeat">{t["repeat"]}</label><input id="repeat" name="repeat" type="password" '
              'autocomplete="new-password" required>'
            + (f'<p class="error" role="alert">{e(error)}</p>' if error else "")
            + f'<button type="submit">{t["go_signup"]}</button></form>'
              f'<div class="links"><a href="/memory">{t["to_signin"]}</a></div>')


def signup_done_body(t: dict, code: str) -> str:
    """The recovery code, shown once, and then on to a first AI: a memory with nothing connected to it stays empty."""
    return (f'<p>{t["code_text"]}</p><div class="code">{html.escape(code)}</div><p class="note">{t["signup_ready"]}</p>'
            f'<form method="get" action="/#connect"><button type="submit">{t["signup_connect"]}</button></form>'
            f'<div class="links"><a href="/memory">{t["signup_open"]}</a></div>')


def photo_form(t: dict, csrf: str) -> str:
    return (f'<details class="add"><summary>{remote_portal.icon("image")}{t["photo_add"]}</summary>'
            f'<form method="post" action="/memory" enctype="multipart/form-data">{_hidden(csrf=csrf)}'
            f'<label for="photo">{t["photo_file"]}</label><input id="photo" name="photo" type="file" required '
            f'accept="{",".join(remote_photos.TYPES.values())}">'
            f'<label for="about">{t["photo_about"]}</label><input id="about" name="about" type="text" required '
            f'maxlength="2000" placeholder="{t["photo_about_hint"]}">'
            f'<label for="client">{t["photo_project"]}</label><input id="client" name="project" type="text" maxlength="200">'
            f'<p class="hint">{t["photo_note"]}</p><button type="submit">{t["photo_go"]}</button></form></details>')


def photo_body(t: dict, record: MemoryRecord) -> str:
    return (f'<figure class="large">{remote_portal.photo_image(record.metadata["photo"], record.content)}</figure>'
            f'<p>{html.escape(record.content)}</p><p class="meta">{_meta(t, record)} · '
            f'<a href="/memory?edit={html.escape(record.id)}">{t["correct"]}</a></p>'
            f'<p class="actions"><a href="/memory?view=memories">{t["back"]}</a></p>')


def list_body(t: dict, found: dict, csrf: str, *, query: str, project: str, kind: str, page: int, message: str = "",
              error: str = "", can_add_photo: bool = False, day: str = "", links: Optional[Dict[str, str]] = None,
              with_filters: bool = True) -> str:
    """The list of memories. The calendar shows a day's with it: its own filters above, and its view in every link
    (links), so a page of the day stays a page of the day."""
    e = html.escape
    records, total = found["records"], found["total"]
    filtering = bool(query or project or kind or day)
    pages = max(1, (len(records) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(max(1, page), pages)
    shown = records[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
    count = t["count_of"].format(n=len(records), total=total) if filtering else _counted(t, "count", total)

    def option(value: str, label: str, chosen: str) -> str:
        return f'<option value="{e(value)}"{" selected" if value == chosen else ""}>{e(label)}</option>'

    filters = (f'<form method="get" action="/memory" class="filters"><input class="wide" type="search" name="q" '
               f'value="{e(query)}" placeholder="{t["search_hint"]}" aria-label="{t["search_hint"]}">'
               f'<select name="project" aria-label="{t["all_projects"]}">{option("", t["all_projects"], project)}'
               + "".join(option(p, p, project) for p in found["projects"])
               + f'</select><select name="kind" aria-label="{t["all_kinds"]}">{option("", t["all_kinds"], kind)}'
               + "".join(option(k, t["kinds"][k], kind) for k in NEURONS)
               + f'</select><button class="wide" type="submit">{t["search"]}</button></form>')

    def link_to(number: int, label: str) -> str:
        wanted = {name: value for name, value in (("q", query), ("project", project), ("kind", kind), ("day", day))
                  if value}
        return f'<a href="/memory?{e(urlencode({**(links or {}), **wanted, "p": number}))}">{label}</a>'

    moves = []
    if page > 1:
        moves.append(link_to(page - 1, t["newer"]))
    if page < pages:
        moves.append(link_to(page + 1, t["older"]))
    # «Delete all of this filter» finds them again from these fields: the day goes with them, or it would take more.
    filter_fields = _hidden(q=query, project=project, kind=kind, **({"day": day} if day else {})) if filtering else ""
    delete_found = (f'<button class="bad-quiet" type="submit" name="action" value="review_found">'
                    f'{t["delete_found"].format(n=len(records))}</button>') if filtering and records else ""
    if shown:
        listing = (f'<form method="post" action="/memory">{_hidden(csrf=csrf)}{filter_fields}'
                   + "".join(_item(t, record, shared=found.get("shared", {}).get(record.id, ())) for record in shown)
                   + f'<div class="actions"><button class="bad" type="submit" name="action" value="review">'
                     f'{t["delete_marked"]}</button>{delete_found}</div></form>')
    else:
        listing = f'<p>{t["nothing_found"] if filtering else t["empty"]}</p>'
    clear = f' · <a href="/memory">{t["clear"]}</a>' if filtering and with_filters else ""
    head = f'<p class="note" style="margin:0">{count}{clear}</p>'
    notice = ((f'<p class="ok" role="status">{e(message)}</p>' if message else "")
              + (f'<p class="error" role="alert">{e(error)}</p>' if error else ""))
    add = photo_form(t, csrf) if can_add_photo and not filtering else ""
    return (f'{notice}{add}{filters if with_filters else ""}{head}{listing}'
            + (f'<p class="actions">{" · ".join(moves)}</p>' if moves else ""))


def valid_month(value) -> str:
    """A month of the calendar (2026-12), or "" for anything else."""
    value = str(value or "")
    return value if MONTH.fullmatch(value) and 1 <= int(value[:4]) <= 9999 and 1 <= int(value[5:]) <= 12 else ""


def valid_day(value) -> str:
    """A day that exists (2026-12-02), or "" for anything else."""
    value = str(value or "")
    if not DAY.fullmatch(value):
        return ""
    try:
        date.fromisoformat(value)
    except ValueError:
        return ""
    return value


def shift_month(month: str, step: int) -> str:
    """The month step months away; the calendar has no month before year 1 or after 9999, so there it stays."""
    index = int(month[:4]) * 12 + int(month[5:]) - 1 + step
    year, number = divmod(index, 12)
    return f"{year:04d}-{number + 1:02d}" if 1 <= year <= 9999 else month


def month_days(records: Sequence[MemoryRecord], month: str) -> Dict[str, Dict[str, int]]:
    """For each day of a month that has memories, how many of each kind: what each square of the calendar says."""
    days: Dict[str, Dict[str, int]] = {}
    for record in records:
        day = _day(record)
        if day[:7] == month:
            kinds = days.setdefault(day, {})
            kinds[_kind_of(record)] = kinds.get(_kind_of(record), 0) + 1
    return days


def _month_name(t: dict, month: str, title: bool = True) -> str:
    """«Diciembre de 2026» as a title, «diciembre de 2026» inside a sentence (English capitalises it anyway)."""
    name = t["calendar_month"].format(month=t["months"][int(month[5:]) - 1], year=int(month[:4]))
    return name[:1].upper() + name[1:] if title else name


def _day_name(t: dict, day: str) -> str:
    return t["calendar_day"].format(day=int(day[8:]), month=t["months"][int(day[5:7]) - 1], year=int(day[:4]))


def calendar_body(t: dict, found: dict, day_found: dict, csrf: str, *, month: str, day: str, today: str, query: str,
                  project: str, kind: str, page: int, message: str = "", error: str = "") -> str:
    """The month of the calendar: each day with how many memories it has and a dot of each kind's colour, the filters
    of the list, and under it the memories of the day chosen, with all the list can do with them."""
    e = html.escape
    wanted = {name: value for name, value in (("q", query), ("project", project), ("kind", kind)) if value}

    def href(**fields: str) -> str:
        return "/memory?" + e(urlencode({"view": "calendar", **wanted, **fields}))

    def option(value: str, label: str, chosen: str) -> str:
        return f'<option value="{e(value)}"{" selected" if value == chosen else ""}>{e(label)}</option>'

    days = month_days(found["records"], month)
    in_month = sum(sum(kinds.values()) for kinds in days.values())
    head = (f'<div class="cal-head"><a class="cal-move" href="{href(month=shift_month(month, -1))}" '
            f'aria-label="{t["calendar_prev"]}">&lsaquo;</a><h2>{e(_month_name(t, month))}</h2>'
            f'<a class="cal-move" href="{href(month=shift_month(month, 1))}" aria-label="{t["calendar_next"]}">&rsaquo;</a>'
            f'<a class="cal-today" href="{href(day=today)}">{t["calendar_today"]}</a></div>')
    filters = (f'<form method="get" action="/memory" class="filters">'
               + _hidden(view="calendar", month=month, **({"day": day} if day else {}))
               + f'<input class="wide" type="search" name="q" value="{e(query)}" placeholder="{t["search_hint"]}" '
                 f'aria-label="{t["search_hint"]}"><select name="project" aria-label="{t["all_projects"]}">'
               + option("", t["all_projects"], project) + "".join(option(p, p, project) for p in found["projects"])
               + f'</select><select name="kind" aria-label="{t["all_kinds"]}">{option("", t["all_kinds"], kind)}'
               + "".join(option(k, t["kinds"][k], kind) for k in NEURONS)
               + f'</select><button class="wide" type="submit">{t["search"]}</button></form>')
    kept = {"view": "calendar", "month": month, **({"day": day} if day else {})}
    clear = f' · <a href="/memory?{e(urlencode(kept))}">{t["clear"]}</a>' if wanted else ""
    count = t["calendar_in_month"].format(count=_counted(t, "count", in_month), month=_month_name(t, month, False))
    rows = []
    for week in _calendar.Calendar(firstweekday=0).monthdayscalendar(int(month[:4]), int(month[5:])):
        cells = []
        for number in week:
            if not number:
                cells.append('<td class="out"></td>')
                continue
            this = f"{month}-{number:02d}"
            kinds = days.get(this, {})
            classes = " ".join(name for name, on in (("has", kinds), ("today", this == today), ("on", this == day)) if on)
            mark = f' class="{classes}"' if classes else ""
            if not kinds:
                cells.append(f'<td{mark}><span class="n">{number}</span></td>')
                continue
            total = sum(kinds.values())
            dots = "".join(f'<i style="--c:{remote_portal.KIND_COLOURS[name]}" title="{e(t["kinds"][name])}: {n}"></i>'
                           for name, n in sorted(kinds.items(), key=lambda item: NEURONS.index(item[0])))
            label = f'{_day_name(t, this)}: {_counted(t, "count", total)}'
            current = ' aria-current="date"' if this == day else ""
            cells.append(f'<td{mark}><a href="{href(month=month, day=this)}" aria-label="{e(label)}"{current}>'
                         f'<span class="n">{number}</span><span class="c">{total}</span>'
                         f'<span class="dots">{dots}</span></a></td>')
        rows.append(f'<tr>{"".join(cells)}</tr>')
    weekdays = "".join(f'<th scope="col"><abbr title="{e(full)}">{e(short)}</abbr></th>' for short, full in t["weekdays"])
    grid = f'<table class="cal"><thead><tr>{weekdays}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    notice = ((f'<p class="ok" role="status">{e(message)}</p>' if message else "")
              + (f'<p class="error" role="alert">{e(error)}</p>' if error else ""))
    top = (f'{notice}{head}{filters}<p class="note" style="margin:0">{count}{clear}</p>{grid}'
           f'<p class="hint">{t["calendar_dated"]}</p>')
    if not day:
        return top + f'<p>{t["calendar_pick"]}</p>'
    if not day_found["records"]:
        return top + f'<h2>{e(_day_name(t, day))}</h2><p>{t["calendar_empty_day"]}</p>'
    return top + f'<h2>{e(_day_name(t, day))}</h2>' + list_body(
        t, day_found, csrf, query=query, project=project, kind=kind, page=page, day=day,
        links={"view": "calendar", "month": month}, with_filters=False)


def vault_body(t: dict, items: List[Dict[str, str]], csrf: str) -> str:
    e = html.escape
    rows = []
    for item in items:
        note = f'<p class="meta">{e(item["note"])}</p>' if item.get("note") else ""
        rows.append(f'<div class="memo"><div><div>{e(item["name"])}</div>{note}</div>'
                    f'<form method="post" action="/memory" class="actions" style="margin:0">'
                    f'{_hidden(action="vault", csrf=csrf, entry=item["name"])}'
                    f'<button class="quiet" type="submit" name="what" value="reveal">{t["vault_show"]}</button>'
                    f'<button class="bad-quiet" type="submit" name="what" value="delete">{t["vault_delete"]}</button>'
                    f'</form></div>')
    return f'<p class="note">{t["vault_note"]}</p>{"".join(rows)}'


def confirm_body(t: dict, records: List[MemoryRecord], csrf: str, token: str) -> str:
    return (f'<p>{_counted(t, "confirm", len(records))}</p><p class="note">{t["confirm_copies"]}</p>'
            f'<form method="post" action="/memory">{_hidden(action="delete", csrf=csrf, r=token)}'
            + "".join(_item(t, record, checked=True, correct=False) for record in records)
            + f'<div class="actions"><button class="bad" type="submit">{t["go_delete"]}</button>'
              f'<a href="/memory">{t["cancel"]}</a></div></form>')


def correct_body(t: dict, record: MemoryRecord, csrf: str, error: str = "") -> str:
    e = html.escape
    return (f'<p class="note">{_meta(t, record)}</p><form method="post" action="/memory">'
            f'{_hidden(action="correct", csrf=csrf, id=record.id)}'
            f'<label for="text">{t["text"]}</label><textarea id="text" name="text" required spellcheck="true">'
            f'{e(record.content)}</textarea><p class="hint">{t["correct_note"]}</p>'
            + (f'<p class="error" role="alert">{e(error)}</p>' if error else "")
            + f'<div class="actions"><button class="quiet" type="submit">{t["go_correct"]}</button>'
              f'<a href="/memory">{t["cancel"]}</a></div></form>')


def set_session_cookie(response, token: str, *, secure: bool) -> None:
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, path="/memory", secure=secure, httponly=True,
                        samesite="strict")


def routes(accounts, grants, memories, limiter, secure: bool, issuer: str = "", pace=None) -> list:
    """The page; memories opens each person's sealed memory, and limiter keeps one heavy password check at a time.
    pace is the devices' pace (remote_devices.Pace), shared with the devices' own apps (remote_device_api.py)."""
    import anyio
    from starlette.datastructures import UploadFile
    from starlette.formparsers import MultiPartParser
    from starlette.requests import ClientDisconnect
    from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
    from starlette.routing import Route

    # A photo waits in memory until it is sealed: past this the parser would put it in a plain temporary file.
    MultiPartParser.spool_max_size = remote_photos.MAX_FORM
    # What a phone's sensors send (remote_devices.py): one memory per episode, never a flood; the GPS route at its own
    # pace, and at most so many trips an hour. The same pace as the devices' own apps.
    pace = pace or remote_devices.Pace()
    device_throttle, point_throttle, trip_throttle = pace.event, pace.point, pace.trip
    pulse_throttle = pace.pulse

    # Only here: the sign-in page's form has to be able to send the browser on to the app that asked.
    policy = f"{_HEADERS['Content-Security-Policy']}; img-src 'self'; form-action 'self'; base-uri 'none'"

    def texts(request) -> dict:
        base = _texts(request)
        return {**base, **TEXT[base["lang"]], **remote_portal.TEXT[base["lang"]], **remote_apps.TEXT[base["lang"]],
                **remote_tasks.TEXT[base["lang"]], **remote_guidelines.TEXT[base["lang"]],
                **remote_reflections.TEXT[base["lang"]], **remote_shares.TEXT[base["lang"]],
                **remote_cognition.TEXT[base["lang"]], **remote_cognition_profile.TEXT[base["lang"]],
                **remote_devices.TEXT[base["lang"]], **remote_red.TEXT[base["lang"]]}

    def view(t: dict, title: str, body: str, status: int = 200):
        response = _page(t, title, body, status, style=_STYLE)
        response.headers["Content-Security-Policy"] = policy
        return response

    async def shown(t: dict, session: dict, title: str, body: str, status: int = 200, *, active: str = "memories",
                    query: str = "", whole: bool = False):
        """A page of the portal, for someone signed in. whole is for a page that lays itself out, as the home does."""
        pending = await use(session, lambda memory: len(memory._active(kind="pending")), writes=False)
        to_approve = sum(task["state"] in remote_tasks.WAITING for task in await queue(session))
        proposed = len((await guidelines_of(session))["proposed"])
        engine = await cognition_of(session)
        # While the cognitive engine has a review unread or a guideline waiting, every page says so.
        if active != "cognition":
            body = remote_cognition.notice(t, engine) + body
        inner = body if whole else (f'<div class="page"><h1>{html.escape(title)}</h1><div class="sheet">{body}</div></div>')
        page_html = remote_portal.shell(t, active, session["account"], session["data"]["csrf"], inner, _hidden,
                                        pending=pending, query=query, to_approve=to_approve, proposed=proposed,
                                        engine=remote_cognition.waiting(engine))
        response = HTMLResponse(
            f'<!doctype html><html lang="{t["lang"]}"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{html.escape(title)} · INFINITO</title>'
            f'<style>{_BASE_STYLE}{_STYLE}{remote_portal.STYLE}{remote_devices.STYLE}{remote_cognition_profile.STYLE}'
            f'</style></head>'
            f'<body class="app">{page_html}</body></html>',
            status_code=status, headers=_HEADERS)
        response.headers["Content-Security-Policy"] = policy
        return response

    async def brain_image(request):
        """The only picture: nothing of anyone's in it, so it needs no sign-in and can be kept by the browser."""
        if not remote_portal.BRAIN_FILE.exists():
            return Response(status_code=404)
        return Response(remote_portal.BRAIN_FILE.read_bytes(), media_type="image/webp",
                        headers={"Cache-Control": "public, max-age=86400", "X-Content-Type-Options": "nosniff"})

    async def red_script(request):
        """The network's engine: the same file for everyone, nothing of anyone's in it, so the browser may keep it."""
        return Response(remote_red.script(), media_type="text/javascript; charset=utf-8",
                        headers={"Cache-Control": "public, max-age=86400", "X-Content-Type-Options": "nosniff"})

    async def photo_file(request):
        """A person's own picture, to whoever holds their session and no one else: the key to open it is in the session."""
        session = signed_in(request)
        if session is None:
            return Response(status_code=401, headers=_HEADERS)
        data = await anyio.to_thread.run_sync(remote_photos.load, accounts.memory_folder(session["account"]), session["key"],
                                              request.query_params.get("id", ""))
        if data is None:
            return Response(status_code=404, headers=_HEADERS)
        return Response(data, media_type=remote_photos.TYPES[remote_photos.format_of(data[:16])],
                        headers={**_HEADERS, "X-Content-Type-Options": "nosniff"})

    def signed_in(request) -> Optional[dict]:
        token = request.cookies.get(COOKIE, "")
        found = grants.find(SESSION, token)
        if found is None or found["key"] is None or not accounts.exists(found["account"]):
            return None
        return {**found, "token": token}

    async def use(session: dict, action, *, writes: bool):
        work = functools.partial(memories.use, session["account"], session["key"], action, writes=writes)
        return await anyio.to_thread.run_sync(work)

    async def queue(session: dict, action=None):
        """The person's work queue (remote_tasks.py): read, or changed by action, sealed with their memory's key."""
        where = (accounts.memory_folder(session["account"]), session["key"], session["account"])
        if action is None:
            return await anyio.to_thread.run_sync(lambda: remote_tasks.read(*where))
        return await anyio.to_thread.run_sync(lambda: remote_tasks.change(*where, action))

    async def tasks_page(t: dict, session: dict, **notices):
        tasks = await queue(session)
        apps = [app["name"] for app in grants.apps_of(session["account"])]
        body = remote_tasks.tasks_body(t, tasks, apps, session["data"]["csrf"], _hidden, **notices)
        return await shown(t, session, t["tasks_title"], body, active="tasks")

    async def guidelines_of(session: dict, action=None):
        """The person's guidelines (remote_guidelines.py): read, or changed by action, sealed with their memory's key."""
        where = (accounts.memory_folder(session["account"]), session["key"], session["account"])
        if action is None:
            return await anyio.to_thread.run_sync(lambda: remote_guidelines.read(*where))
        return await anyio.to_thread.run_sync(lambda: remote_guidelines.change(*where, action))

    async def guidelines_page(t: dict, session: dict, *, message: str = "", error: str = "", status: int = 200):
        data = await guidelines_of(session)
        suggested = await use(session, lambda memory: remote_guidelines.suggestions(memory._active(), data), writes=False)
        rules = server_instructions()
        adaptive = _adaptive()
        if adaptive is not None:  # S10's period 2: the words this account's apps receive
            rules = adaptive.instructions_for(session["account"], rules)
        body = remote_guidelines.guidelines_body(t, data, suggested, session["data"]["csrf"], _hidden, message=message,
                                                 error=error, rules=rules, issuer=issuer)
        return await shown(t, session, t["guidelines_title"], body, status, active="guidelines")

    async def sombra_page(t: dict, session: dict, params):
        """S10's review (adaptive_shadow.py), only for an account in its trial: to anyone else, no such page."""
        csrf = session["data"]["csrf"]
        found = await use(session, lambda memory: memory.adaptive.page(memory, params, csrf, _hidden)
                          if getattr(memory, "adaptive", None) is not None else None, writes=False)
        if found is None:
            return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
        title, body = found
        return await shown(t, session, title, body, active="settings")

    async def on_sombra(t: dict, session: dict, form, action: str):
        going = await use(session, lambda memory: memory.adaptive.on_form(memory, form)
                          if getattr(memory, "adaptive", None) is not None else None,
                          writes=action in ("s10_backfill", "s10_end"))
        if going is None:
            return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
        return RedirectResponse(going, status_code=303, headers=_HEADERS)

    async def on_guidelines(t: dict, session: dict, form, action: str):
        """Only here, signed in with their password, does a person change what all their AIs follow."""
        wanted = str(form.get("id", ""))
        if action == "guideline_from_memory":
            found = await use(session, lambda memory: _chosen(memory, [wanted]), writes=False)
            if not found:
                return await guidelines_page(t, session, error=t["guidelines_gone"])
            words = found[0].content
            step, said = (lambda data: remote_guidelines.add(data, words)), "guidelines_accepted"
        else:
            text = str(form.get("text", ""))
            step, said = {
                "guidelines_save": (lambda data: remote_guidelines.replace(data, text), "guidelines_saved"),
                "guideline_accept": (lambda data: remote_guidelines.accept(data, wanted), "guidelines_accepted"),
                "guideline_discard": (lambda data: remote_guidelines.discard(data, wanted), "guidelines_discarded"),
            }[action]
        try:
            await guidelines_of(session, step)
        except remote_guidelines.Refused as refused:
            reason = str(refused)
            error = {"too_many": t["guidelines_too_many"].format(n=remote_guidelines.MAX_ITEMS),
                     "too_long": t["guidelines_too_long"].format(n=remote_guidelines.MAX_CHARS),
                     "secret": t["guidelines_refused"]}.get(reason, t["guidelines_gone"])
            # What was typed may hold a secret: the page goes back with the guidelines as they were.
            return await guidelines_page(t, session, error=error, status=400)
        return await guidelines_page(t, session, message=t[said])

    async def reflections_of(session: dict, action=None):
        """The agent's own reflections (remote_reflections.py), sealed with the memory's key."""
        where = (accounts.memory_folder(session["account"]), session["key"], session["account"])
        if action is None:
            return await anyio.to_thread.run_sync(lambda: remote_reflections.read(*where))
        return await anyio.to_thread.run_sync(lambda: remote_reflections.change(*where, action))

    async def reflections_page(t: dict, session: dict, *, message: str = "", error: str = "", status: int = 200):
        data = await reflections_of(session)
        cited = {source for reflection in data["reflections"] for source in reflection["sources"]}
        words = await use(session, lambda memory: {r.id: r.content for r in memory._active() if r.id in cited},
                          writes=False)
        body = remote_reflections.reflections_body(t, data, words, session["data"]["csrf"], _hidden, message=message,
                                                   error=error)
        return await shown(t, session, t["reflections_title"], body, status, active="reflections")

    async def on_reflections(t: dict, session: dict, form, action: str):
        """What the person does with the agent's reflections: comment, hide, delete, or ask for a new one."""
        wanted, text = str(form.get("id", "")), str(form.get("text", ""))
        steps = {
            "reflection_request": (lambda data: remote_reflections.request(data), "reflections_requested"),
            "reflection_comment": (lambda data: remote_reflections.comment(data, wanted, text), "reflections_commented"),
            "reflection_hide": (lambda data: remote_reflections.hide(data, wanted, True), "reflections_hidden_done"),
            "reflection_show": (lambda data: remote_reflections.hide(data, wanted, False), "reflections_shown_done"),
            "reflection_delete": (lambda data: remote_reflections.delete(data, wanted), "reflections_deleted"),
        }
        step, said = steps[action]
        try:
            await reflections_of(session, step)
        except remote_reflections.Refused as refused:
            # What was typed may hold a secret: it is not sent back.
            error = t["reflections_refused"] if "secret" in str(refused) else t["reflections_gone"]
            return await reflections_page(t, session, error=error, status=400)
        return await reflections_page(t, session, message=t[said])

    async def cognition_of(session: dict, action=None):
        """The cognitive engine's reviews (remote_cognition.py), sealed with the memory's key."""
        where = (accounts.memory_folder(session["account"]), session["key"], session["account"])
        if action is None:
            return await anyio.to_thread.run_sync(lambda: remote_cognition.read(*where))
        return await anyio.to_thread.run_sync(lambda: remote_cognition.change(*where, action))

    async def cognition_page(t: dict, session: dict, *, seen: bool = False, message: str = "", error: str = "",
                             status: int = 200):
        data = await cognition_of(session)
        body = (f'<p><a href="/memory?view=cognition_profile">{t["profile_link"]} →</a></p>'
                + remote_cognition.body(t, data, session["data"]["csrf"], _hidden, message=message, error=error))
        if seen and remote_cognition.unseen(data):  # shown as new this once, then read
            await cognition_of(session, remote_cognition.mark_seen)
        return await shown(t, session, t["cognition_title"], body, status, active="cognition")

    async def cognition_profile_page(t: dict, session: dict, *, message: str = "", error: str = "",
                                     shown_policy=None, status: int = 200):
        """Its own script, allowed by a nonce for this answer only: the credits calculator (remote_credits.py)."""
        data = await cognition_of(session)
        nonce = secrets.token_urlsafe(16)
        body = remote_cognition_profile.body(t, data, session["data"]["csrf"], _hidden, message=message, error=error,
                                             shown=shown_policy, nonce=nonce)
        response = await shown(t, session, t["profile_title"], body, status, active="cognition")
        response.headers["Content-Security-Policy"] = remote_cognition_profile.csp(policy, nonce)
        return response

    async def on_cognition_profile(t: dict, session: dict, form):
        """Only here, signed in with their password, does the person ask for a profile. It is a request: their PC
        confirms it, and consent to spend is given there."""
        try:
            made_from = int(str(form.get("version", "")))
        except ValueError:
            made_from = -1
        policy = remote_cognition_profile.from_form(form)
        try:
            version = await cognition_of(session, lambda data: remote_cognition_profile.request(data, policy,
                                                                                                made_from))
        except remote_cognition.Refused as refused:
            kept = None if str(refused) == "stale" else policy
            return await cognition_profile_page(t, session, error=remote_cognition_profile.error_text(t, refused),
                                                shown_policy=kept, status=400 if kept else 409)
        return await cognition_profile_page(t, session, message=t["profile_saved"].format(version=version))

    async def on_cognition(t: dict, session: dict, form, action: str):
        """Only here, signed in with their password, does the person decide on a guideline of the cognitive engine."""
        wanted, note = str(form.get("id", "")), str(form.get("text", ""))
        try:
            status = await cognition_of(session, lambda data: remote_cognition.decide(
                data, wanted, action.removeprefix("cognition_"), note))
        except remote_cognition.Refused as refused:
            # What was typed may hold a secret: it is not sent back.
            error = t["cognition_gone"] if str(refused) == "gone" else t["cognition_refused"]
            return await cognition_page(t, session, error=error, status=400)
        return await cognition_page(t, session, message=t["cognition_done"][status])

    def device_registry(session: dict):
        """The memory's devices (remote_device_api.py), sealed with its key: where and what to read or change."""
        return accounts.memory_folder(session["account"]), session["key"], session["account"]

    async def apps_page(t: dict, session: dict, message: str = "", created: Optional[dict] = None):
        apps = grants.apps_of(session["account"])
        live = {app["client_id"] for app in apps}

        def devices_now() -> dict:
            # What a device no longer signed in left waiting goes first (a send key past its day): no one else could.
            remote_device_api.drop_waiting(*device_registry(session), live)
            return remote_device_api.read(*device_registry(session))

        devices = await anyio.to_thread.run_sync(devices_now)
        body = remote_apps.apps_body(t, apps, accounts.app_levels(session["account"]),
                                     session["data"]["csrf"], _hidden, message=message, devices=devices["devices"],
                                     created=created, address=f"{issuer}{remote_device_api.PATH}")
        return await shown(t, session, t["apps_title"], body, active="apps")

    async def on_shortcuts_key(t: dict, session: dict, form):
        """A send key for the person's iPhone shortcuts: only here, signed in, and shown this once. The form's own value
        (once) makes a reloaded page show no second key, and a memory holds at most MAX_SEND_KEYS."""
        name = str(form.get("name", ""))[:remote_device_api.MAX_SHORTCUTS_NAME]
        once = str(form.get("once", ""))
        if not remote_device_api.ONCE.fullmatch(once):
            return await apps_page(t, session, message=t["bad_form"])
        words = remote_device_api.TEXT[t["lang"]]
        try:
            client_id, key = remote_device_api.send_key(grants, session["account"], session["key"], name,
                                                        lang=t["lang"], once=once)
        except remote_device_api.KeyRefused as refused:
            return await apps_page(t, session, message=words["shortcuts_" + refused.reason].format(
                n=remote_device_api.MAX_SEND_KEYS))
        app = next((app for app in grants.apps_of(session["account"]) if app["client_id"] == client_id), None)
        until = datetime.fromtimestamp(datetime.now(timezone.utc).timestamp() + remote_device_api.SEND_SECONDS,
                                       timezone.utc).date().isoformat()
        return await apps_page(t, session, created={"name": app["name"] if app else name, "key": key, "until": until})

    async def on_device(t: dict, session: dict, form):
        """What the person lets one of their devices send, or disconnecting it: only here, signed in."""
        client_id = str(form.get("client", ""))
        app = next((app for app in grants.apps_of(session["account"]) if app["client_id"] == client_id), None)
        if app is None or not remote_device_api.is_device(app["scopes"]):
            return await apps_page(t, session)
        if str(form.get("what", "")) == "disconnect":
            grants.drop_client(session["account"], client_id)
            accounts.set_app_level(session["account"], client_id, None)
            await anyio.to_thread.run_sync(lambda: remote_device_api.forget_device(*device_registry(session), client_id))
            return await apps_page(t, session, message=remote_device_api.TEXT[t["lang"]]["apps_device_disconnected"])
        on = {str(value) for value in form.getlist("on")}
        off = [name for name in remote_device_api.capabilities(app["scopes"]) if name not in on]
        await anyio.to_thread.run_sync(lambda: remote_device_api.switch_off(*device_registry(session), client_id, off))
        return await apps_page(t, session, message=t["apps_saved"])

    async def on_tasks(t: dict, session: dict, form, action: str):
        """What the person decides about their tasks. Only here, signed in with their password, is a task approved."""
        task_ids = [str(value) for value in form.getlist("id")][:remote_tasks.MAX_OPEN]
        if action in ("task_approve", "task_discard") and not task_ids:
            return await tasks_page(t, session, error=t["tasks_none_marked"])
        comment = str(form.get("comment", "")).strip()
        if action == "task_reopen" and not comment:
            return await tasks_page(t, session, error=t["tasks_comment_needed"])
        assign = {task_id: str(form.get(f"for:{task_id}", "")) for task_id in task_ids if f"for:{task_id}" in form}
        steps = {
            "task_approve": (lambda tasks: remote_tasks.approve(tasks, task_ids, assign), "tasks_approved"),
            "task_discard": (lambda tasks: remote_tasks.discard(tasks, task_ids), "tasks_discarded"),
            "task_cancel": (lambda tasks: remote_tasks.discard(tasks, task_ids), "tasks_cancelled"),
            "task_close": (lambda tasks: remote_tasks.close(tasks, task_ids[0] if task_ids else ""), "tasks_closed_one"),
            "task_reopen": (lambda tasks: remote_tasks.reopen(tasks, task_ids[0] if task_ids else "", comment),
                            "tasks_reopened"),
        }
        step, said = steps[action]
        try:
            done = await queue(session, step)
        except remote_tasks.Refused as refused:
            return await tasks_page(t, session, error=t["tasks_gone"] if str(refused) == "gone" else t["tasks_refused"])
        if isinstance(done, int) and not done:
            return await tasks_page(t, session, error=t["tasks_gone"])
        return await tasks_page(t, session, message=t[said].format(n=done) if isinstance(done, int) else t[said])

    def sign_in_page(t: dict, token: str = "", *, name: str = "", error: str = "", status: int = 200):
        return view(t, t["title"], sign_in_body(t, token, name=name, error=error), status)

    def signup_page(t: dict, *, name: str = "", error: str = "", status: int = 200):
        return view(t, t["signup"], signup_body(t, accounts.form_stamp(), name=name, error=error), status)

    async def on_shelf(session: dict, action):
        """The person's side of sharing (remote_shares.py), opened with their memory's key."""
        shelf = remote_shares.Shelf(accounts, session["account"], session["key"])
        return await anyio.to_thread.run_sync(lambda: action(shelf))

    async def shares_page(t: dict, session: dict, *, message: str = "", error: str = "", status: int = 200):
        people = await on_shelf(session, lambda shelf: shelf.people())
        body = remote_shares.shares_body(t, people, session["account"], issuer, session["data"]["csrf"], _hidden,
                                         me=session["account"], message=message, error=error)
        return await shown(t, session, t["shares_title"], body, status, active="shares")

    async def sharing(t: dict, session: dict, memory_id: str, *, error: str = "", status: int = 200):
        """What the person sees before a memory leaves: its exact words, and who can get them."""
        found = await use(session, lambda memory: _chosen(memory, [memory_id]), writes=False)
        if not found or found[0].metadata.get("photo"):
            return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
        people = await on_shelf(session, lambda shelf: shelf.people())
        has_it = {contact["box"] for contact in people for item in contact["items"]
                  if item["from"] == session["account"] and item["memory"] == memory_id}
        body = remote_shares.share_body(t, memory_id, found[0].content, _day(found[0]), people, has_it,
                                        session["data"]["csrf"], _hidden, error=error)
        return await shown(t, session, t["share_title"], body, status)

    def invitation_gone(t: dict):
        return view(t, t["invite_gone_title"], f'<p>{t["invite_gone"]}</p>', status=400)

    async def invitation(t: dict, request, token: str, *, name: str = "", error: str = "", status: int = 200,
                         creating: bool = False):
        """An invitation link. Opening one changes nothing, because chat apps fetch links first: it takes a person,
        signed in, pressing Accept."""
        offer = grants.find(remote_shares.INVITE, token)
        if offer is None:
            return invitation_gone(t)
        session = signed_in(request)
        if session is None:
            return view(t, t["invite_title"], remote_shares.gate_body(t, offer, token, _hidden, min_password=MIN_PASSWORD,
                                                                      name=name, error=error, creating=creating), status)
        if offer["account"] == session["account"]:
            return await shown(t, session, t["invite_title"], f'<p>{t["invite_own"]}</p>', active="shares")
        body = remote_shares.accept_body(t, offer, token, session["data"]["csrf"], _hidden)
        return await shown(t, session, t["invite_title"], body, active="shares")

    async def invite_signup(t: dict, request, form):
        """Someone invited who has no memory yet creates one here, as they would on the page an app sends them to."""
        token, name = str(form.get("invite", "")), str(form.get("name", "")).strip().lower()
        password = str(form.get("password", ""))
        if grants.find(remote_shares.INVITE, token) is None:
            return invitation_gone(t)
        wrong = signup_problem(t, name, password, str(form.get("repeat", "")))
        if wrong:
            return await invitation(t, request, token, name=name, error=wrong, status=400, creating=True)
        session, code = await new_memory(name, password)
        response = view(t, t["code_title"], remote_shares.recovery_body(t, code, token))
        set_session_cookie(response, session, secure=secure)
        return response

    def signup_problem(t: dict, name: str, password: str, repeat: str) -> str:
        """What is wrong with the name or password for a new memory, or nothing."""
        return (t["bad_name"] if not NAME.fullmatch(name)
                else t["wait"].format(n=accounts.waiting(name)) if accounts.waiting(name)
                else t["short"].format(n=MIN_PASSWORD) if len(password) < MIN_PASSWORD
                else t["differ"] if password != repeat
                else t["taken"] if accounts.exists(name) else "")

    async def new_memory(name: str, password: str) -> tuple:
        """Create a memory and open it: its session, and the recovery code to show once."""
        key, code = await anyio.to_thread.run_sync(accounts.create, name, password, limiter=limiter)
        return grants.issue(SESSION, client_id="", seconds=SESSION_SECONDS, account=name, key=key,
                            data={"csrf": secrets.token_urlsafe(24)}), code

    async def web_signup(t: dict, request, form):
        """Whoever wants one creates a memory here, with no invitation and without coming from an app."""
        name, password = str(form.get("name", "")).strip().lower(), str(form.get("password", ""))
        if accounts.signup_looks_automatic(form):
            return signup_page(t, name=name, error=t["too_fast"], status=400)
        wrong = signup_problem(t, name, password, str(form.get("repeat", "")))
        if wrong:
            return signup_page(t, name=name, error=wrong, status=400)
        wait = accounts.signup_wait(client_address(request))
        if wait:
            return signup_page(t, name=name, error=t["signups_busy"].format(n=wait // 60 + 1), status=429)
        session, code = await new_memory(name, password)
        response = view(t, t["code_title"], signup_done_body(t, code))
        set_session_cookie(response, session, secure=secure)
        return response

    async def on_shares(t: dict, session: dict, form, action: str):
        """Only here, signed in with their password, does anything leave a person's memory."""
        box = str(form.get("box", ""))
        if action == "share_invite":
            def issue(box_key: bytes, data: dict) -> str:
                return grants.issue(remote_shares.INVITE, client_id="", seconds=remote_shares.INVITE_SECONDS,
                                    account=session["account"], key=box_key, data=data)

            try:
                await on_shelf(session, lambda shelf: shelf.invite(str(form.get("calls", "")), str(form.get("me", "")), issue))
            except remote_shares.Refused as refused:
                return await shares_page(t, session, error=t[f"shares_{refused}"], status=400)
            return await shares_page(t, session, message=t["shares_invited"])
        if action == "share_send":
            memory_id, boxes = str(form.get("id", "")), [str(value) for value in form.getlist("box")]
            if not boxes:
                return await sharing(t, session, memory_id, error=t["share_none_marked"], status=400)
            found = await use(session, lambda memory: _chosen(memory, [memory_id]), writes=False)
            if not found or found[0].metadata.get("photo"):
                return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
            record = found[0]
            try:
                names = await on_shelf(session, lambda shelf: shelf.share(boxes, record.id, record.content, _day(record)))
            except remote_shares.Refused:
                return await sharing(t, session, memory_id, error=t["share_box_full"], status=400)
            if not names:
                return await shares_page(t, session, error=t["shares_gone"], status=400)
            return await listing(t, session, {}, message=t["share_done"].format(names=", ".join(names)))
        if action == "share_stop":
            done = await on_shelf(session, lambda shelf: shelf.stop(box, str(form.get("item", ""))))
            return await shares_page(t, session, message=t["shares_stopped"] if done else "",
                                     error="" if done else t["shares_gone"])
        if action == "share_remove_review":
            people = await on_shelf(session, lambda shelf: shelf.people())
            contact = next((c for c in people if c["box"] == box), None)
            if contact is None:
                return await shares_page(t, session, error=t["shares_gone"], status=400)
            body = remote_shares.remove_body(t, contact, session["data"]["csrf"], _hidden)
            return await shown(t, session, t["shares_remove_title"], body, active="shares")
        if action == "share_remove":
            gone = await on_shelf(session, lambda shelf: shelf.remove(box))
            if gone is None:
                return await shares_page(t, session, error=t["shares_gone"], status=400)
            if gone.get("invite"):
                grants.drop(gone["invite"])
            return await shares_page(t, session, message=t["shares_removed"])
        token = str(form.get("invite", ""))  # share_accept
        offer = grants.find(remote_shares.INVITE, token)
        if offer is None:
            return invitation_gone(t)
        if offer["account"] == session["account"]:
            return await shown(t, session, t["invite_title"], f'<p>{t["invite_own"]}</p>', active="shares")
        try:
            name = await on_shelf(session, lambda shelf: shelf.accept(offer))
        except remote_shares.Refused as refused:
            grants.drop(token)
            if str(refused) == "already":
                await on_shelf(session, lambda shelf: shelf.discard(offer))
                return await shares_page(t, session, message=t["invite_already"])
            return invitation_gone(t)
        grants.drop(token)
        body = (f'<p>{t["invite_done"].format(name=html.escape(name))}</p><p class="note">{t["invite_connect"]}</p>'
                f'<p class="actions"><a href="/memory?view=shares">{t["nav_shares"]}</a></p>')
        return await shown(t, session, t["invite_done_title"], body, active="shares")

    def vault_items(session: dict) -> Optional[List[Dict[str, str]]]:
        account = session["account"]
        if not accounts.vault_allowed(account):
            return None
        return remote_vault.ServerVault(accounts.memory_folder(account), account).listed(session["key"])

    async def listing(t: dict, session: dict, params, **notices):
        query, project = str(params.get("q", ""))[:200], str(params.get("project", ""))[:200]
        kind = str(params.get("kind", "")) if str(params.get("kind", "")) in NEURONS else ""
        day = valid_day(params.get("day"))
        try:
            page_number = int(str(params.get("p", "1")))
        except ValueError:
            page_number = 1
        found = await use(session, lambda memory: _found(memory, query, project, kind, day), writes=False)
        found["shared"] = await on_shelf(session, lambda shelf: remote_shares.index(shelf.people(), shelf.account))
        if str(params.get("added", "")):
            notices.setdefault("message", t["photo_saved"])
        body = list_body(t, found, session["data"]["csrf"], query=query, project=project, kind=kind, page=page_number,
                         can_add_photo=accounts.vault_allowed(session["account"]), day=day, **notices)
        searching = str(params.get("view", "")) == "search"
        return await shown(t, session, t["nav_search"] if searching else t["nav_memories"], body,
                           active="search" if searching else "memories", query=query)

    async def calendar_page(t: dict, session: dict, params):
        """The month of the calendar, with the list's filters, and the memories of the day chosen under it."""
        query, project = str(params.get("q", ""))[:200], str(params.get("project", ""))[:200]
        kind = str(params.get("kind", "")) if str(params.get("kind", "")) in NEURONS else ""
        today = datetime.now(timezone.utc).date().isoformat()
        day = valid_day(params.get("day"))
        month = day[:7] if day else (valid_month(params.get("month")) or today[:7])
        try:
            page_number = int(str(params.get("p", "1")))
        except ValueError:
            page_number = 1

        def read(memory):
            found = _found(memory, query, project, kind)
            return found, {**found, "records": [record for record in found["records"] if _day(record) == day]}

        found, day_found = await use(session, read, writes=False)
        day_found["shared"] = await on_shelf(session, lambda shelf: remote_shares.index(shelf.people(), shelf.account))
        body = calendar_body(t, found, day_found, session["data"]["csrf"], month=month, day=day, today=today,
                             query=query, project=project, kind=kind, page=page_number)
        return await shown(t, session, t["calendar_title"], body, active="calendar")

    async def home(t: dict, session: dict):
        data = await use(session, lambda memory: _home(t, memory), writes=False)
        data["vault"] = vault_items(session)
        body = remote_portal.dashboard(t, data, session["data"]["csrf"], _hidden)
        return await shown(t, session, t["nav_vault"], body, active="vault", whole=True)

    async def red_page(t: dict, session: dict):
        """The memory as an AI sees it, with this person's own things; its script by a nonce (remote_red.py)."""
        from .remote_teams import enabled as enterprise

        def gathered(memory: AgentMemory) -> List[dict]:
            return [{"id": record.id, "text": record.content, "kind": _kind_of(record),
                     "project": str(record.metadata.get("project") or ""), "author": str(record.metadata.get("author") or ""),
                     "when": _when(record), "photo": bool(record.metadata.get("photo"))} for record in memory._active()]

        memories = await use(session, gathered, writes=False)
        devices = await anyio.to_thread.run_sync(lambda: remote_device_api.read(*device_registry(session)))
        data = remote_red.config(t, memories, grants.apps_of(session["account"]), devices["devices"],
                                 await queue(session), vault_items(session), enterprise=enterprise())
        nonce = secrets.token_urlsafe(16)
        response = HTMLResponse(remote_red.page(t, data, nonce), headers=_HEADERS)
        response.headers["Content-Security-Policy"] = remote_red.policy(policy, nonce)
        return response

    async def devices_page(t: dict, session: dict):
        """The one page with a script: its own, allowed by a nonce for this answer only (remote_devices.py)."""
        saved = await use(session, remote_devices.recent, writes=False)
        nonce = secrets.token_urlsafe(16)
        response = await shown(t, session, t["devices_title"],
                               remote_devices.body(t, saved, session["data"]["csrf"], nonce), active="devices")
        response.headers["Content-Security-Policy"] = remote_devices.policy(policy, nonce)
        return response

    async def device_event(t: dict, request, form, action: str):
        """What the phone felt in one episode (device_event), where it is (device_place) or its GPS route
        (device_track_*), sent by the devices page; it answers the page's script in JSON."""
        session = signed_in(request)
        if session is None:
            return JSONResponse({"error": t["devices_session_over"]}, status_code=401, headers=_HEADERS)
        if not hmac.compare_digest(str(form.get("csrf", "")), session["data"]["csrf"]):
            return JSONResponse({"error": t["bad_form"]}, status_code=403, headers=_HEADERS)
        now = datetime.now(timezone.utc)
        if action.startswith("device_track_"):
            return await device_track(t, session, form, action, now.timestamp())
        throttle = device_throttle
        if action == "device_place":
            where = remote_devices.read_where(form)
            text = where and remote_devices.place_sentence(t["lang"], where, now)
            source, wrong = t["devices_place_source"], t["devices_bad_place"]
        elif action in ("device_pulse", "device_pulse_session"):
            if action == "device_pulse":
                pulse = remote_devices.read_pulse(form)
                text = pulse and remote_devices.pulse_sentence(t["lang"], pulse, now)
            else:  # the summary when the watch is disconnected may come right after a saved heart rate
                pulse, throttle = remote_devices.read_pulse_session(form), pulse_throttle
                text = pulse and remote_devices.pulse_session_sentence(t["lang"], pulse, now)
            source, wrong = t["devices_pulse_source"], t["devices_bad_pulse"]
        else:
            event = remote_devices.read_event(form)
            text = event and remote_devices.sentence(t["lang"], event, now)
            source, wrong = t["devices_source"], t["devices_bad_event"]
        if not text:
            return JSONResponse({"error": wrong}, status_code=400, headers=_HEADERS)
        if not throttle.allow(session["account"]):
            return JSONResponse({"error": t["devices_too_soon"]}, status_code=429, headers=_HEADERS)
        said = await use(session, lambda memory: memory.remember(text, "fact", source, None, None,
                                                                 remote_devices.AUTHOR), writes=True)
        if not said.startswith("Remembered"):
            return JSONResponse({"error": t["devices_not_saved"]}, status_code=400, headers=_HEADERS)
        return JSONResponse({"saved": True, "text": text}, headers=_HEADERS)

    async def device_track(t: dict, session: dict, form, action: str, now: float):
        """The GPS route: sealed with the memory's key, a day long, and one memory of each trip when it ends."""
        where = (accounts.memory_folder(session["account"]), session["key"], session["account"])

        def answer(data: dict, status: int = 200):
            return JSONResponse(data, status_code=status, headers=_HEADERS)

        async def change(step):
            return await anyio.to_thread.run_sync(lambda: remote_devices.track_change(*where, step, now=now))

        if action == "device_track_point":
            good, place = remote_devices.read_place(form, decimals=remote_devices.TRACK_DECIMALS)
            if not good or place is None:
                return answer({"error": t["devices_bad_place"]}, 400)
            if not point_throttle.allow(session["account"]):
                return answer({"error": t["devices_too_soon"]}, 429)
            await change(lambda track: remote_devices.add_point(track, place, now))
            return answer({"ok": True})
        if action == "device_track_start":
            await change(lambda track: remote_devices.start_trip(track, now))
            return answer({"ok": True})
        if action == "device_track_get":
            seconds = str(form.get("seconds", ""))
            if seconds not in {str(window) for window in remote_devices.TRACK_WINDOWS}:
                return answer({"error": t["devices_bad_window"]}, 400)
            track = await anyio.to_thread.run_sync(lambda: remote_devices.track_read(*where, now=now))
            return answer({"now": now, "points": remote_devices.points_since(track, int(seconds), now)})
        if action == "device_track_clear":
            await anyio.to_thread.run_sync(lambda: remote_devices.track_clear(where[0]))
            return answer({"ok": True})
        offset = remote_devices.read_offset(form)  # device_track_end
        trip = await change(lambda track: remote_devices.finish_trip(track, now))
        if trip is None or offset is None or not trip_throttle.allow(session["account"]):
            return answer({"saved": False})
        text = remote_devices.trip_sentence(t["lang"], trip, offset)
        said = await use(session, lambda memory: memory.remember(text, "fact", t["devices_track_source"], None, None,
                                                                 remote_devices.AUTHOR), writes=True)
        return answer({"saved": said.startswith("Remembered"), "text": text})

    async def projects(t: dict, session: dict):
        found = await use(session, _projects, writes=False)
        return await shown(t, session, t["projects_title"], remote_portal.projects_body(t, found), active="projects")

    async def keys(t: dict, session: dict):
        items = vault_items(session)
        body = vault_body(t, items, session["data"]["csrf"]) if items else f'<p>{t["no_keys_yet" if items is not None else "no_keys"]}</p>'
        return await shown(t, session, t["keys"], body, active="vault")

    async def confirming(t: dict, session: dict, memory_ids: Sequence[str], token: str = ""):
        records = await use(session, lambda memory: _chosen(memory, memory_ids), writes=False)
        if not records:
            if token:
                grants.drop(token)
            return await shown(t, session, t["gone_title"], f'<p>{t["gone"]}</p><p><a href="/memory">{t["back"]}</a></p>')
        return await shown(t, session, t["confirm_title"], confirm_body(t, records, session["data"]["csrf"], token))

    async def page(request):
        t, params = texts(request), request.query_params
        if params.get("invite"):
            return await invitation(t, request, params["invite"])
        token = params.get("r", "")
        link = grants.find(LINK, token) if token else None
        if token and link is None:
            return view(t, t["link_expired_title"], f'<p>{t["link_expired"]}</p>', status=400)
        session = signed_in(request)
        if session is None:  # a link alone shows nothing: chat apps may open it first, and it may reach anyone
            if params.get("new") and not token:
                return signup_page(t)
            return sign_in_page(t, token, name=link["account"] if link else "")
        if link is not None:
            if link["account"] != session["account"]:
                return view(t, t["title"], f'<p>{t["other_memory"]}</p>', status=403)
            return await confirming(t, session, link["data"]["ids"], token)
        if params.get("edit"):
            wanted = params["edit"]
            found = await use(session, lambda memory: _chosen(memory, [wanted]), writes=False)
            if not found:
                return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
            return await shown(t, session, t["correct_title"], correct_body(t, found[0], session["data"]["csrf"]))
        if params.get("share"):
            return await sharing(t, session, params["share"])
        if params.get("photo"):
            wanted = params["photo"]
            found = await use(session, lambda memory: _chosen(memory, [wanted]), writes=False)
            if not found or not found[0].metadata.get("photo"):
                return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
            return await shown(t, session, t["photo_title"], photo_body(t, found[0]))
        wanted = params.get("view", "")
        if wanted == "projects":
            return await projects(t, session)
        if wanted == "calendar":
            return await calendar_page(t, session, params)
        if wanted == "shares":
            return await shares_page(t, session)
        if wanted == "vault":
            return await keys(t, session)
        if wanted == "tasks":
            return await tasks_page(t, session)
        if wanted == "apps":
            return await apps_page(t, session)
        if wanted == "guidelines":
            return await guidelines_page(t, session)
        if wanted == "reflections":
            return await reflections_page(t, session)
        if wanted == "cognition":
            return await cognition_page(t, session, seen=True)
        if wanted == "cognition_profile":
            return await cognition_profile_page(t, session)
        if wanted == "devices":
            return await devices_page(t, session)
        if wanted == "red":
            return await red_page(t, session)
        if wanted == "sombra" and _adaptive() is not None:
            return await sombra_page(t, session, params)
        if wanted == "settings":
            return await shown(t, session, t["settings_title"], remote_portal.settings_body(t, session["account"]),
                               active="settings")
        if wanted in ("memories", "search") or any(name in params for name in ("q", "project", "kind", "p", "day")):
            return await listing(t, session, params)
        return await home(t, session)

    async def sign_in(t: dict, form, request):
        token, password = str(form.get("r", "")), str(form.get("password", ""))
        invite = str(form.get("invite", ""))
        name = str(form.get("name", "")).strip().lower()

        async def again(error: str, status: int):
            if invite:
                return await invitation(t, request, invite, name=name, error=error, status=status)
            return sign_in_page(t, token, name=name, error=error, status=status)

        if not NAME.fullmatch(name):
            return await again(t["bad_password"], 400)
        if accounts.waiting(name):
            return await again(t["wait"].format(n=accounts.waiting(name)), 429)
        key = await anyio.to_thread.run_sync(accounts.open, name, password, limiter=limiter)
        if key is None:
            return await again(t["bad_password"], 400)
        session = grants.issue(SESSION, client_id="", seconds=SESSION_SECONDS, account=name, key=key,
                               data={"csrf": secrets.token_urlsafe(24)})
        wanted = {"invite": invite} if invite else {"r": token} if token else {}
        target = f"/memory?{urlencode(wanted)}" if wanted else "/memory"
        response = RedirectResponse(target, status_code=303, headers=_HEADERS)
        set_session_cookie(response, session, secure=secure)
        return response

    async def add_photo(t: dict, request):
        """The one form with a file, and anyone can send one: nothing of it is read before knowing who sends it."""
        session = signed_in(request)
        if session is None:
            return sign_in_page(t, error=t["session_over"], status=401)
        length = request.headers.get("content-length", "")
        if not length.isdigit() or int(length) > remote_photos.MAX_FORM:
            try:
                async for _ in request.stream():  # dropped to the end: a browser still sending may not show the answer
                    pass
            except ClientDisconnect:
                pass
            return await listing(t, session, {}, error=t["photo_too_big"])
        async with request.form(max_files=1, max_fields=8) as form:
            if not hmac.compare_digest(str(form.get("csrf", "")), session["data"]["csrf"]):
                return await shown(t, session, t["title"], f'<p>{t["bad_form"]}</p><p><a href="/memory">{t["back"]}</a></p>',
                                   status=403)
            if not accounts.vault_allowed(session["account"]):
                return await listing(t, session, {}, error=t["bad_form"])
            upload = form.get("photo")
            data = await upload.read() if isinstance(upload, UploadFile) else b""
            about, project = str(form.get("about", "")), str(form.get("project", "")).strip()[:200]
        folder = accounts.memory_folder(session["account"])
        refused = remote_photos.refusal(folder, data)
        if refused:
            return await listing(t, session, {}, error=t[f"photo_{refused}"])
        saved = await use(session, lambda memory: remote_photos.keep(folder, session["key"], memory, data, about,
                                                                     project=project or None, author=BY_THE_USER), writes=True)
        if not saved.startswith("Remembered"):  # what was typed may hold a secret, so it does not come back
            return await listing(t, session, {}, error=t["photo_refused"])
        return RedirectResponse("/memory?view=memories&added=1", status_code=303, headers=_HEADERS)

    async def answer(request):
        t = texts(request)
        if request.headers.get("content-type", "").lower().startswith("multipart/"):
            return await add_photo(t, request)
        form = await request.form()
        action = str(form.get("action", ""))
        if action == "signin":
            return await sign_in(t, form, request)
        if action == "invite_signup":
            return await invite_signup(t, request, form)
        if action == "signup":
            return await web_signup(t, request, form)
        if action in remote_devices.ACTIONS:
            return await device_event(t, request, form, action)
        session = signed_in(request)
        if session is None:
            if form.get("invite"):
                return await invitation(t, request, str(form.get("invite")), error=t["session_over"], status=401)
            return sign_in_page(t, str(form.get("r", "")), error=t["session_over"], status=401)
        if not hmac.compare_digest(str(form.get("csrf", "")), session["data"]["csrf"]):
            return await shown(t, session, t["title"], f'<p>{t["bad_form"]}</p><p><a href="/memory">{t["back"]}</a></p>',
                               status=403)
        if action == "signout":
            grants.drop(session["token"])
            grants.drop_kind(session["account"], ROLEPLAY_SESSION)  # the longer one the games keep
            response = RedirectResponse("/memory", status_code=303, headers=_HEADERS)
            response.delete_cookie(COOKIE, path="/memory")
            return response
        if action == "review":
            memory_ids = [str(value) for value in form.getlist("id")][:MAX_IDS]
            if not memory_ids:
                return await listing(t, session, form, error=t["none_marked"])
            return await confirming(t, session, memory_ids)
        if action == "review_found":
            query, project = str(form.get("q", "")), str(form.get("project", ""))
            kind, day = str(form.get("kind", "")), valid_day(form.get("day"))
            found = await use(session, lambda memory: _found(memory, query, project, kind, day), writes=False)
            return await confirming(t, session, [record.id for record in found["records"]][:MAX_IDS])
        if action == "delete":
            memory_ids = [str(value) for value in form.getlist("id")][:MAX_IDS]
            if not memory_ids:
                return await listing(t, session, {}, error=t["none_marked"])
            deleted = await use(session, lambda memory: _delete(memory, memory_ids), writes=True)
            if deleted:  # what was built on a forgotten memory goes with it
                await reflections_of(session, lambda data: remote_reflections.drop_citing(data, memory_ids))
                await cognition_of(session, lambda data: remote_cognition.drop_citing(data, memory_ids))
            token = str(form.get("r", ""))
            link = grants.find(LINK, token) if token else None
            if link is not None and link["account"] == session["account"]:
                grants.drop(token)  # used up only now: chat apps may fetch a link first
            chat = f'<p class="note">{t["back_chat"]}</p>' if link is not None else ""
            return await shown(t, session, t["deleted_title"], f'<p>{_counted(t, "deleted", deleted)}</p>{chat}'
                                                               f'<p><a href="/memory">{t["back"]}</a></p>')
        if action == "correct":
            memory_id, text = str(form.get("id", "")), str(form.get("text", "")).strip()
            try:
                done = await use(session, lambda memory: _correct(memory, memory_id, text), writes=True)
            except KeyError:
                return await shown(t, session, t["missing_title"], f'<p><a href="/memory">{t["back"]}</a></p>', status=404)
            except _Refused:
                found = await use(session, lambda memory: _chosen(memory, [memory_id]), writes=False)
                # What was typed may hold a secret: the form goes back with the memory as it was.
                body = correct_body(t, found[0], session["data"]["csrf"], t["refused"])
                return await shown(t, session, t["correct_title"], body, status=400)
            return await listing(t, session, {}, message=t[done])
        if action in ("task_approve", "task_discard", "task_cancel", "task_close", "task_reopen"):
            return await on_tasks(t, session, form, action)
        if action in ("reflection_request", "reflection_comment", "reflection_hide", "reflection_show",
                      "reflection_delete"):
            return await on_reflections(t, session, form, action)
        if action in ("guidelines_save", "guideline_accept", "guideline_discard", "guideline_from_memory"):
            return await on_guidelines(t, session, form, action)
        if action in ("cognition_approve", "cognition_reject", "cognition_revoke"):
            return await on_cognition(t, session, form, action)
        if action == "cognition_profile_save":
            return await on_cognition_profile(t, session, form)
        if action in ("share_invite", "share_send", "share_stop", "share_remove_review", "share_remove", "share_accept"):
            return await on_shares(t, session, form, action)
        if action == "device_capabilities":
            return await on_device(t, session, form)
        if action == "shortcuts_key":
            return await on_shortcuts_key(t, session, form)
        if action in ("s10_needs", "s10_rate", "s10_reveal", "s10_backfill", "s10_end") and _adaptive() is not None:
            return await on_sombra(t, session, form, action)
        if action == "app_level":
            client_id, level = str(form.get("client", "")), str(form.get("level", ""))
            if client_id not in {app["client_id"] for app in grants.apps_of(session["account"])}:
                return await apps_page(t, session)
            if str(form.get("what", "")) == "disconnect":
                grants.drop_client(session["account"], client_id)
                accounts.set_app_level(session["account"], client_id, None)
                # A device disconnected this way goes from the registry too, with what it left waiting.
                await anyio.to_thread.run_sync(
                    lambda: remote_device_api.forget_device(*device_registry(session), client_id))
                return await apps_page(t, session, message=t["apps_disconnected"])
            if level not in remote_apps.LEVELS:
                return await apps_page(t, session)
            accounts.set_app_level(session["account"], client_id, level)
            return await apps_page(t, session, message=t["apps_saved"])
        if action == "vault":
            entry, what = str(form.get("entry", "")), str(form.get("what", ""))
            items = vault_items(session) or []
            if what not in ("reveal", "delete") or entry.casefold() not in {i["name"].casefold() for i in items}:
                return await listing(t, session, {}, error=t["bad_form"])
            link = grants.issue(remote_vault.GRANT, client_id="", seconds=remote_vault.LINK_SECONDS,
                                account=session["account"], key=session["key"],
                                data={"action": what, "entry": entry, "own": True})
            return RedirectResponse(f"/vault?{urlencode({'r': link})}", status_code=303, headers=_HEADERS)
        return await shown(t, session, t["title"], f'<p>{t["bad_form"]}</p><p><a href="/memory">{t["back"]}</a></p>', status=400)

    from . import remote_roleplay
    extra = []
    if remote_roleplay.enabled():
        from .remote_roleplay_page import routes as roleplay_routes
        extra = roleplay_routes(accounts, grants, signed_in, secure)
    return extra + [Route("/memory", page, methods=["GET"]), Route("/memory", answer, methods=["POST"]),
            Route(remote_portal.BRAIN_PATH, brain_image, methods=["GET"]),
            Route(remote_red.SCRIPT_PATH, red_script, methods=["GET"]),
            Route(remote_portal.PHOTO_PATH, photo_file, methods=["GET"])]
