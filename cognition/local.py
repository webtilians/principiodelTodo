"""The local worker (M3, part A; docs/INFINITO_M3_LOCAL_LABELS_PROTOCOL_2026-11-29.md): heavy work with a model on
this PC (Ollama), only while INFINITO Desktop says the PC is free, and given back the moment the person returns.

INFINITO Desktop's planner (desktop/infinito_desktop/planner.py) publishes the window in resources.json, with a lease
of a few seconds. Here:

- want() asks for the window (wanted.json); the planner reads nothing for this until someone asks.
- window() says whether it is open now. A missing, unreadable or lapsed file is closed: if Desktop stops, so does the
  work.
- generate() asks Ollama for one answer as a stream, in a thread of its own, and looks at the window every
  CHECK_EVERY seconds. If it closes, it cuts the connection, asks Ollama to unload the model and raises Cut. On
  Enrique's PC (29/11/2026, llama3.1:8b) Ollama stopped at once: the card went from 98 % to under 10 % within a second
  and freed its memory; the protocol's gate measures it over days.
- run() does units one after another, each one Ollama call. A unit that was cut keeps nothing and is done again later,
  so doing one twice never duplicates anything. It never runs while the engine is paused (PAUSED, the person's pause).
  keep_going() calls it again every little while until every unit is done.
- While a unit runs, Windows is asked not to sleep (SetThreadExecutionState), and the request ends with the unit.

The cloud engine (cycle.py) does not use any of this.
"""
import http.client
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

OLLAMA = "http://127.0.0.1:11434"
CHECK_EVERY = 1.0
ANSWER_LIMIT = 2_000_000  # characters of one answer, far above any unit's
CONNECT_TIMEOUT = 10
RESOURCES, WANTED = "resources.json", "wanted.json"

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
TRIES, TRY_WAIT = 10, 0.01  # Windows refuses to read or replace a file another process has open for that instant


class Cut(Exception):
    """The window closed while a unit ran: nothing of it is kept."""


class LocalError(Exception):
    """Ollama could not answer: unreachable, an error status or an answer that is not what it should be."""


def desktop_home() -> Path:
    """INFINITO Desktop's folder, where the window is published (the same rule as desktop/infinito_desktop/places.py)."""
    if os.environ.get("INFINITO_DESKTOP_HOME"):
        return Path(os.environ["INFINITO_DESKTOP_HOME"])
    return Path(os.environ.get("INFINITO_HOME") or Path.home() / ".infinito") / "desktop"


def _read(path: Path) -> str:
    """The file's text, trying again for a moment while INFINITO Desktop happens to be replacing it."""
    for attempt in range(TRIES):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise
        except PermissionError:
            if attempt == TRIES - 1:
                raise
            time.sleep(TRY_WAIT)
    raise PermissionError(path)


def _replace(temporary: Path, path: Path) -> None:
    for attempt in range(TRIES):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == TRIES - 1:
                raise
            time.sleep(TRY_WAIT)


def _now() -> datetime:
    return datetime.now().astimezone()


def _at(text, now: datetime) -> Optional[datetime]:
    try:
        moment = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=now.tzinfo)


def window(folder: Path, now: Optional[datetime] = None) -> Tuple[bool, str]:
    """(open, why) as INFINITO Desktop published it. Open only with its lease still running."""
    now = now or _now()
    try:
        said = json.loads(_read(Path(folder) / RESOURCES))
    except FileNotFoundError:
        return False, "INFINITO Desktop no está prestando el PC (no está abierto o el interruptor está apagado)."
    except (OSError, ValueError):
        return False, "No sé si el PC está libre: no se pudo leer la ventana."
    if not isinstance(said, dict) or said.get("version") != 1:
        return False, "No sé si el PC está libre: la ventana no tiene la forma esperada."
    if not said.get("open"):
        return False, str(said.get("reason") or "Cerrada.")
    lease = _at(said.get("lease_until"), now)
    if lease is None or now >= lease:
        return False, "La ventana caducó: INFINITO Desktop no la ha renovado."
    return True, str(said.get("reason") or "Libre.")


def want(folder: Path, by: str, now: Optional[datetime] = None) -> None:
    """Asks INFINITO Desktop for the window; the request lasts a quarter of an hour unless it is asked again."""
    now = now or _now()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / (WANTED + ".tmp")
    temporary.write_text(json.dumps({"version": 1, "wanted_at": now.isoformat(timespec="seconds"), "by": by[:40]}),
                         encoding="utf-8")
    _replace(temporary, folder / WANTED)


def done_wanting(folder: Path) -> None:
    try:
        (Path(folder) / WANTED).unlink()
    except FileNotFoundError:
        pass


@contextmanager
def awake():
    """Windows does not sleep while the block runs (the screen may still turn off). Elsewhere it does nothing."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
    except (ImportError, AttributeError, OSError):
        yield
        return
    kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def _connection(base: str) -> http.client.HTTPConnection:
    address = urlparse(base)
    if address.scheme != "http" or address.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise LocalError("only_local")  # the work never leaves this PC
    return http.client.HTTPConnection(address.hostname, address.port or 11434, timeout=CONNECT_TIMEOUT)


def unload(model: str, base: str = OLLAMA) -> bool:
    """Asks Ollama to free the model's memory now (keep_alive 0) instead of keeping it loaded for minutes."""
    try:
        connection = _connection(base)
        connection.request("POST", "/api/generate", body=json.dumps({"model": model, "keep_alive": 0}),
                           headers={"Content-Type": "application/json"})
        ok = connection.getresponse().status == 200
        connection.close()
        return ok
    except (OSError, LocalError, http.client.HTTPException):
        return False


def generate(model: str, prompt: str, still_open: Callable[[], bool], *, system: str = "",
             options: Optional[dict] = None, base: str = OLLAMA, check_every: float = CHECK_EVERY) -> str:
    """One answer of Ollama, cut as soon as still_open() says no. Raises Cut or LocalError."""
    body = {"model": model, "prompt": prompt, "stream": True, "options": options or {}}
    if system:
        body["system"] = system
    connection = _connection(base)
    parts: List[str] = []
    finished = threading.Event()
    failed: List[str] = []

    def read():
        try:
            connection.request("POST", "/api/generate", body=json.dumps(body),
                               headers={"Content-Type": "application/json"})
            connection.sock.settimeout(None)  # a long prompt may take minutes before its first word
            response = connection.getresponse()
            if response.status != 200:
                failed.append(f"http_{response.status}")
                return
            size = 0
            for line in response:
                if not line.strip():
                    continue
                piece = json.loads(line)
                if piece.get("error"):
                    failed.append("model_error")
                    return
                text = str(piece.get("response") or "")
                size += len(text)
                if size > ANSWER_LIMIT:
                    failed.append("too_long")
                    return
                parts.append(text)
                if piece.get("done"):
                    return
            failed.append("incomplete")
        except Exception:  # noqa: BLE001  # a cut connection fails in many ways inside http.client; all are expected
            failed.append("transport_error")
        finally:
            finished.set()

    try:
        connection.connect()  # here, so a cut from this thread always finds the socket
    except OSError:
        raise LocalError("unreachable") from None
    raw = connection.sock  # http.client lets go of it once a response will close the connection; this does not
    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    while not finished.wait(check_every):
        if not still_open():
            _cut(connection, raw)
            worker.join(10)
            unload(model, base)
            raise Cut()
    connection.close()
    if failed:
        raise LocalError(failed[0])
    return "".join(parts)


def _cut(connection: http.client.HTTPConnection, raw: socket.socket) -> None:
    """Ends the connection from this thread, so the reading one wakes at once and Ollama sees the client gone."""
    try:
        raw.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    raw.close()
    connection.close()


@dataclass
class Unit:
    key: str
    prompt: str
    system: str = ""


def published(folder: Path) -> dict:
    """What INFINITO Desktop last published, as it is, or {}."""
    try:
        said = json.loads(_read(Path(folder) / RESOURCES))
    except (OSError, ValueError):
        return {}
    return said if isinstance(said, dict) else {}


def _log(path: Optional[Path], **entry) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"at": _now().isoformat(timespec="milliseconds"), **entry}, ensure_ascii=False) + "\n")


def run(units: Iterable[Unit], model: str, keep: Callable[[Unit, str], None], *, cognition: Path,
        desktop: Optional[Path] = None, options: Optional[dict] = None, by: str = "cognition",
        log: Optional[Path] = None, base: str = OLLAMA, check_every: float = CHECK_EVERY) -> dict:
    """Does the units while the window is open, and stops at the first that cannot run now. Only a finished unit is
    kept (keep). Returns what happened: done, cut, and why it stopped."""
    desktop = desktop or desktop_home()
    said = {"done": 0, "cut": 0, "stopped": None}
    pending = iter(units)
    for unit in pending:
        if (Path(cognition) / "PAUSED").exists():
            said["stopped"] = "El motor está en pausa."
            break
        want(desktop, by)
        is_open, why = window(desktop)
        if not is_open:
            said["stopped"] = why
            break
        _log(log, event="start", unit=unit.key, window=why)
        try:
            with awake():
                text = generate(model, unit.prompt, lambda: window(desktop)[0], system=unit.system, options=options,
                                base=base, check_every=check_every)
        except Cut:
            said["cut"] += 1
            said["stopped"] = window(desktop)[1]
            _log(log, event="cut", unit=unit.key, why=said["stopped"],
                 returned_at=published(desktop).get("returned_at"))
            break
        keep(unit, text)
        said["done"] += 1
        _log(log, event="done", unit=unit.key)
    else:
        done_wanting(desktop)
    return said


def keep_going(units: List[Unit], model: str, keep: Callable[[Unit, str], None], *, cognition: Path,
               desktop: Optional[Path] = None, wait: float = 30, until: Optional[datetime] = None,
               sleep: Callable[[float], None] = time.sleep, **rest) -> dict:
    """run() again every wait seconds until every unit is done (or until), in order. Returns the totals."""
    desktop = desktop or desktop_home()
    left, total = list(units), {"done": 0, "cut": 0, "stopped": None}
    while left and (until is None or _now() < until):
        said = run(left, model, keep, cognition=cognition, desktop=desktop, **rest)
        total["done"] += said["done"]
        total["cut"] += said["cut"]
        total["stopped"] = said["stopped"]
        left = left[said["done"]:]
        if left:
            sleep(wait)
    if not left:
        done_wanting(desktop)
    return total
