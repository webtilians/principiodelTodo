"""The engine's local models in Ollama, on this PC only (127.0.0.1): which ones it has, downloading one, making one of
INFINITO's from its base, and taking one out. INFINITO Desktop uses it to switch the engine on (desktop/infinito_desktop/
engine.py, F1 of docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md); it lives with the engine, which already talks
to Ollama (local.py, providers.py), so the app's own package keeps talking only to INFINITO's server (server.py).

Nothing here reaches anywhere but Ollama on this PC, and Ollama downloads from its own library.
"""
import http.client
import json
from typing import Callable, Optional, Tuple

HOST, PORT = "127.0.0.1", 11434

# The local models INFINITO offers (provisional: ADR §7.4, Enrique decides the list). Both already ran on a PC for
# INFINITO; sizes as Ollama reported them on Enrique's PC on 01/12/2026. qwen3.8-motor is not in Ollama's library: it
# is qwen3.8:27b with a context of 40960 tokens (its Modelfile on that PC), because Ollama's default context would cut
# what the engine sends (up to 110000 characters a call); it is downloaded from its base and made the same way.
# vram_gb / ram_gb: what it asks of the graphics card, or else of the RAM (slow), to load at all.
MODELS = {
    "qwen3.8-motor": {"from": "qwen3.8:27b", "parameters": {"num_ctx": 40960}, "gb": 17.7, "vram_gb": 24,
                      "ram_gb": 32, "good_for": "los cuatro papeles; el motor ya trabajó con él en local"},
    "llama3.1:8b": {"gb": 4.9, "vram_gb": 8, "ram_gb": 16, "good_for": "ligero: etiquetas y observador"},
}
SPARE_GB = 2  # disk left free after a download, at the least
GONE = "Ollama no responde: ábrelo y vuelve a intentarlo."


def name(model: str) -> str:
    """Ollama's full name of a model: qwen3.8-motor is qwen3.8-motor:latest."""
    return model if ":" in model else f"{model}:latest"


def _number(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def _get(path: str) -> dict:
    connection = http.client.HTTPConnection(HOST, PORT, timeout=3)
    try:
        connection.request("GET", path)
        return json.loads(connection.getresponse().read().decode("utf-8"))
    finally:
        connection.close()


def _post(path: str, body: dict, method: str = "POST") -> Tuple[int, dict]:
    connection = http.client.HTTPConnection(HOST, PORT, timeout=600)
    try:
        connection.request(method, path, json.dumps(body), {"Content-Type": "application/json"})
        answer = connection.getresponse()
        raw = answer.read().decode("utf-8", errors="replace")
        try:
            said = json.loads(raw.strip().splitlines()[-1]) if raw.strip() else {}
        except ValueError:
            said = {"error": raw[:200]}
        return answer.status, said
    finally:
        connection.close()


def models(get: Optional[Callable[[str], dict]] = None) -> Optional[set]:
    """The models Ollama has (full names), or None when it does not answer here."""
    try:
        found = (get or _get)("/api/tags")
        return {name(str(item["name"])) for item in found.get("models") or []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        return None


def pull(model: str, progress: Callable[[Optional[float], str], None], stop: Callable[[], bool],
         connect: Optional[Callable[[], object]] = None) -> Tuple[bool, str]:
    """Ollama downloads a model from its library; progress(fraction or None, what it does) as it goes; stop() cuts
    it (Ollama keeps what it already had, and goes on from there next time)."""
    connection = connect() if connect else http.client.HTTPConnection(HOST, PORT, timeout=600)
    try:
        connection.request("POST", "/api/pull", json.dumps({"model": model, "stream": True}),
                           {"Content-Type": "application/json"})
        answer = connection.getresponse()
        if answer.status != 200:
            return False, f"Ollama respondió {answer.status}."
        for raw in answer:
            if stop():
                return False, "Descarga cancelada."
            try:
                said = json.loads(raw)
            except ValueError:
                continue
            if said.get("error"):
                return False, f"Ollama: {said['error']}"[:300]
            total, done = said.get("total"), said.get("completed")
            progress(done / total if total and done is not None else None, str(said.get("status") or ""))
            if said.get("status") == "success":
                return True, f"{model} ya está en este PC."
        return False, "Ollama cortó la descarga antes de terminar."
    except (OSError, http.client.HTTPException):
        return False, GONE
    finally:
        connection.close()


def install(model: str, progress: Callable[[Optional[float], str], None], stop: Callable[[], bool],
            free_gb: Optional[float] = None, puller: Optional[Callable] = None,
            post: Optional[Callable] = None) -> Tuple[bool, str]:
    """Has Ollama download a model; one of the catalogue made from a base (qwen3.8-motor) is made here the same way,
    with its context. Refused when the disk cannot hold it."""
    puller, post = puller or pull, post or _post
    known = MODELS.get(model) or {}
    if known and free_gb is not None and free_gb < known["gb"] + SPARE_GB:
        return False, f"No cabe: {model} ocupa ≈{_number(known['gb'])} GB y quedan {_number(free_gb)} GB libres."
    base = known.get("from")
    done, said = puller(base or model, progress, stop)
    if not done or not base:
        return done, said
    progress(None, f"Preparando {model} (contexto de {known['parameters']['num_ctx']} tokens)…")
    try:
        status, answer = post("/api/create", {"model": model, "from": base, "parameters": known["parameters"],
                                              "stream": False})
    except (OSError, http.client.HTTPException):
        return False, GONE
    if status != 200 or answer.get("error"):
        return False, f"Ollama no pudo preparar {model}: {answer.get('error') or status}"[:300]
    return True, f"{model} ya está en este PC."


def remove(model: str, post: Optional[Callable] = None) -> Tuple[bool, str]:
    """Takes a model of the catalogue out of Ollama, to free the disk or swap it for another. Only the catalogue's:
    whatever else the person has in Ollama is theirs."""
    if model not in MODELS:
        return False, "Desde aquí solo se quitan los modelos del catálogo de INFINITO."
    try:
        status, answer = (post or _post)("/api/delete", {"model": model}, "DELETE")
    except (OSError, http.client.HTTPException):
        return False, GONE
    if status != 200:
        return False, f"Ollama no pudo quitar {model}: {answer.get('error') or status}"[:300]
    return True, f"{model} quitado de este PC."
