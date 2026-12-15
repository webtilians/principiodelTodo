"""«Qué recojo y qué envío»: what the app reads on this PC, what it sends and where, said from what it really does.

The panel's words are built here, from the app's state, so a test reads them as the person does. Since phase 4 each
sensor says whether it is off, on, waiting for the person's permission or paused, what it reads and what it sends, and
the last episodes it sent, in the server's words, with «Me sirve» and «No me sirve»: the gate of each sensor counts them.
"""
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Tuple

from .planner import hours_said
from .sensors import SENSORS, working
from .waiting import MAX_DAYS

MAX_EPISODES = 30


def sensor_state(name: str, state, granted: Iterable[str], now: float) -> str:
    on = [key for key, value in dict(state["sensors"]).items() if value]
    if name not in on:
        return "Apagado."
    needs = SENSORS[name].get("needs")
    if needs and needs not in on:
        return f"Encendido, pero necesita «{SENSORS[needs]['title']}» encendido para funcionar."
    if name not in working(on, granted):
        return ("Encendido, esperando tu permiso: entra otra vez en tu cuenta desde Ajustes («Volver a entrar») y "
                "acéptalo en el navegador.")
    if state["paused"]:
        return "Encendido, en pausa: no registra nada."
    until = float(state["quiet_until"] or 0)
    if until > now:
        return f"Encendido, sin registrar hasta las {datetime.fromtimestamp(until):%H:%M}."
    return "Encendido."


def usefulness(episodes: List[dict], capability: Optional[str] = None) -> Tuple[int, int, int]:
    """(useful, not useful, not marked) of the episodes sent, for one capability or all."""
    chosen = [item for item in episodes if capability is None or item.get("capability") == capability]
    return (sum(item.get("useful") is True for item in chosen), sum(item.get("useful") is False for item in chosen),
            sum(item.get("useful") is None for item in chosen))


LEND_READS = ("si el PC está enchufado, cuánto hace que no lo usas, la CPU, la RAM y, solo cuando hay trabajo "
              "esperando y todo lo demás está libre, la temperatura de la gráfica.")
LEND_DOES = ("No envía nada. Abre en este PC una ventana para que el motor de INFINITO use un modelo local (Ollama) "
             "mientras no usas el PC, y la cierra en cuanto vuelves, al desenchufarlo o si se calienta. Mientras "
             "trabaja, pide a Windows que no suspenda.")


def notifications_line(state, waiting: int) -> str:
    """Which apps it collects, whether with their texts, what waits and what it dropped."""
    apps = dict(state["notification_apps"])
    ticked = sorted((name for name, on in apps.items() if on), key=str.casefold)
    unticked = sorted((name for name, on in apps.items() if not on), key=str.casefold)
    said = "Apps: las de mensajes, correo y calendario" + (f", y además {', '.join(ticked)}" if ticked else "")
    said += (f"; menos {', '.join(unticked)}." if unticked else ".")
    said += " Con el texto de cada una." if state["notification_text"] else " Sin el texto: solo de quién y cuántas."
    if waiting:
        said += f" Esperando a que termine su conversación: {waiting}."
    filtered = int(state["notification_filtered"] or 0)
    if filtered:
        said += (f" {filtered} descartada{'s' if filtered != 1 else ''} en el PC por parecer un código o un "
                 "secreto.")
    return said


def lend_line(state, lending: Optional[str]) -> str:
    if not state["lend"]:
        return f"Apagado. Si lo enciendes, lee: {LEND_READS} {LEND_DOES}"
    return (f"Encendido, {hours_said(state['lend_hours'])} y nunca con batería. Ahora: "
            f"{lending or 'aún no ha mirado.'} Lee: {LEND_READS} {LEND_DOES}")


def oldest_line(oldest: float) -> str:
    """Since when the oldest waits, and when it is lost if it does not leave (waiting.MAX_DAYS)."""
    lost = datetime.fromtimestamp(oldest + MAX_DAYS * 86400)
    return (f" El más antiguo espera desde el {datetime.fromtimestamp(oldest):%d/%m %H:%M}; si no sale, se perderá el "
            f"{lost:%d/%m} hacia las {lost:%H:%M}.")


def lines(state, waiting: int, granted: Iterable[str], open_minutes: Dict[str, int], hotkey_taken: bool,
          now: float, lending: Optional[str] = None, oldest: Optional[float] = None) -> List[Tuple[str, str]]:
    granted = list(granted)
    found = []
    for name, sensor in SENSORS.items():
        text = f"{sensor_state(name, state, granted, now)} Lee: {sensor['reads']} Envía: {sensor['sends']}"
        if name == "projects":
            rules = len(state["project_rules"])
            text += f" Tienes {rules} regla{'s' if rules != 1 else ''}."
        elif name == "notifications":
            text += " " + notifications_line(state, open_minutes.get(name, 0))
        elif name == "chats":
            text += " Textos: " + ("sí." if state["chat_text"] else "no (solo cuántos y de quién).")
            if open_minutes.get(name):
                text += f" Mensajes en conversaciones abiertas: {open_minutes[name]}."
        else:
            minutes = open_minutes.get(name, 0)
            if minutes:
                text += f" Rato en curso: {minutes} min."
        found.append((f"Sensor: {sensor['title']}", text))
    useful, useless, unmarked = usefulness(list(state["episodes"]))
    if useful or useless or unmarked:
        found.append(("Si te sirven", f"De los últimos episodios enviados, {useful} te sirven, {useless} no y "
                                      f"{unmarked} sin marcar."))
    found.append(("Prestar el PC", lend_line(state, lending)))
    found += [
        ("Qué lee en este PC", "Archivos de INFINITO: el estado del motor cognitivo, el registro de las copias, las "
                               "tareas programadas «INFINITO», si los hooks de Claude Code están en "
                               "~/.claude/settings.json y si tienen sesión (sin abrirla). Y lo que lean los sensores "
                               "que enciendas y el préstamo del PC, arriba."),
        ("Qué envía", "Lo que escribes o dictas en la captura rápida, como nota tuya, y los episodios de los sensores "
                      "encendidos, como observados por este PC. Solo a tu servidor de INFINITO. Antes de salir del PC, "
                      "la nota y cada notificación pasan por el filtro de secretos: lo que parezca una contraseña, una "
                      "clave, un código de verificación o un número de tarjeta no se guarda ni se envía."),
        ("Captura rápida", f"Ctrl+Alt+{state['hotkey']} desde cualquier sitio" + (
            " (ese atajo lo tiene otro programa: elige otra letra en Ajustes)." if hotkey_taken else ".")),
        ("Cola", (f"{waiting} envío{'s' if waiting != 1 else ''} esperando, cifrado{'s' if waiting != 1 else ''} en "
                  "este PC." if waiting else "Vacía.") + (oldest_line(oldest) if waiting and oldest else "") + (
            (" 1 episodio no cupo en la cola llena y no se envió." if state["dropped"] == 1 else
             f" {state['dropped']} episodios no cupieron en la cola llena y no se enviaron.") if state["dropped"]
            else "")),
        ("Último envío", state["last_sent"]),
        ("Pausa general", "Activada: no comprueba, no avisa y los sensores no registran." if state["paused"] else
         "Desactivada."),
    ]
    return found


def without_quotes(text: str) -> str:
    """A notifications episode's words up to what the notifications said: state.json, in plain text, never keeps it.
    The server cleans « and » out of every title and text, so the first «: «» is where the quotes begin."""
    head = text.split(": «", 1)[0]
    return head if head.endswith(".") else head + "."


def without_messages(text: str) -> str:
    """A chats episode's words up to what the messages said (remote_device_chat.sentence): they start at the first «: »
    out of quotes, since a chat's or a group's name, quoted, may hold one."""
    depth = 0
    for index, char in enumerate(text):
        if char in "«“":
            depth += 1
        elif char in "»”":
            depth = max(0, depth - 1)
        elif char == ":" and depth == 0 and text[index + 1:index + 2] == " ":
            return text[:index] + "."
    return text


def remember_sent(episodes: List[dict], happened: List[dict], now: datetime) -> List[dict]:
    """The episodes the server just kept, newest first, with the words it wrote; the person marks them later."""
    kept = list(episodes)
    for item in happened:
        capability = str(item.get("capability") or "")
        if (capability.startswith("pc.") or capability == "chat.messages") and item.get("outcome") == "kept" and \
                item.get("text"):
            text = (without_quotes(item["text"]) if capability == "pc.notifications" else
                    without_messages(item["text"]) if capability == "chat.messages" else item["text"])
            kept.insert(0, {"event_id": item["event_id"], "capability": item["capability"], "text": text,
                            "at": f"{now:%d/%m %H:%M}", "useful": None})
    return kept[:MAX_EPISODES]


def mark(episodes: List[dict], event_id: str, useful: Optional[bool]) -> List[dict]:
    return [{**item, "useful": useful} if item.get("event_id") == event_id else item for item in episodes]
