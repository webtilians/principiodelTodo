"""F1 of docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md: the cognitive engine switched on from INFINITO Desktop,
with no console.

The person chooses on their memory page what the engine uses (/memory?view=cognition_profile); this PC does the rest,
one step at a time, each with its button: connect the engine to their account (the browser opens INFINITO's page,
where they approve it: the password is never typed here), use the version their page asks for, have the local models
it needs in Ollama, give it permission to work, and leave it working by itself with the scheduled tasks. The steps are
the engine's own commands (cognition/__main__.py), run here in a thread with what they say kept for the window; the
built app carries the engine, and the scheduled task runs the app itself with --engine tick.

Everything that decides what to show is a pure function of the facts look() gathers (view()), so it is tested without
Windows, a network or a model. What touches the PC is in small functions apart: Ollama (through the engine's cognition/ollama.py) and
schtasks; this package's only way to the network is still server.py.
What this module never does: keep or show a key, download a program (Ollama is installed by the person from its own
page), or replace a scheduled task it did not make without the person saying so.
"""
import json
import ntpath
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from cognition import ollama

TASK = "INFINITO Motor cognitivo"
NIGHT_TASK = "INFINITO Motor cognitivo (noche)"
OLLAMA_DOWNLOAD = "https://ollama.com/download"
NO_WINDOW = 0x08000000
ROLES = ("observer", "investigator", "supervisor", "baseline")
ROLE_NAMES = {"observer": "observador", "investigator": "investigador", "supervisor": "supervisor",
              "baseline": "línea base"}
PROVIDERS = {"api.openai.com": "OpenAI", "api.deepseek.com": "DeepSeek", "generativelanguage.googleapis.com": "Gemini",
             "openrouter.ai": "OpenRouter", "aliyuncs.com": "Qwen (Alibaba)"}
FREQUENCIES = {"daily": "una vez al día", "night": "de noche", "continuous": "cada hora"}

NOMINAL = 0.95  # Windows reports a little less RAM than the PC has (32 GB shows as 31.5): what it keeps for itself

OK, WARN, TODO, FAIL = "ok", "warn", "todo", "fail"


@dataclass
class Step:
    key: str
    title: str
    state: str
    sentence: str
    actions: List[Tuple[str, str]] = field(default_factory=list)  # (button's words, action)


# --- the engine's own commands, without a console ------------------------------------------------------------------

def run(argv: List[str], main: Optional[Callable] = None) -> Tuple[int, str]:
    """One engine command (cognition/__main__.py) in this process: its code and what it said. Never raises."""
    if main is None:
        from cognition.__main__ import main
    said: List[str] = []
    try:
        code = main(list(argv), out=said)
    except Exception as error:  # noqa: BLE001  # the engine failing is said in the window, never the app's end
        return 1, "\n".join(said + [f"No se pudo ({type(error).__name__})."])
    return int(code or 0), "\n".join(said)


def read_request(runner: Callable = run) -> dict:
    """What the memory page asks for (cognition.__main__.requested), or {"error": why} when it cannot be read."""
    code, text = runner(["profile", "pull", "--json"])
    if code != 0:
        return {"error": text.replace("No se pudo leer lo que pide tu página: ", "") or "sin respuesta"}
    try:
        found = json.loads(text.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": "respuesta ilegible"}
    return found if isinstance(found, dict) else {"error": "respuesta ilegible"}


# --- what a profile uses -------------------------------------------------------------------------------------------

def _host(address: str) -> Tuple[str, Optional[int]]:
    """(host, port) of an address of the engine's configuration; only read, never reached from here."""
    place = str(address).split("://", 1)[-1].split("/", 1)[0].rsplit("@", 1)[-1].lower()
    if place.startswith("["):  # [::1]:11434
        host, _, rest = place[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
    else:
        host, _, port = place.partition(":")
    return host, int(port) if port.isdigit() else None


def _is_ollama(route: dict) -> bool:
    host, port = _host(route.get("base_url") or "")
    return route.get("provider") == "openai" and host in ("127.0.0.1", "localhost", "::1") and port == ollama.PORT


def _routes(profile: Optional[dict], conf: dict) -> Dict[str, dict]:
    """The route each role uses: the profile's first one, or the usual configuration's."""
    if profile is not None:
        return {role: profile["routes"][role][0] for role in ROLES}
    return {role: dict((conf.get("roles") or {}).get(role) or {}) for role in ROLES}


def local_models(profile: Optional[dict], conf: dict) -> List[str]:
    """The Ollama models the engine would call on this PC."""
    return sorted({route["model"] for route in _routes(profile, conf).values()
                   if route.get("model") and _is_ollama(route)})


def missing_keys(profile: Optional[dict], conf: dict, environ=os.environ) -> List[Tuple[str, str]]:
    """(provider, variable) for each remote route whose key is not on this PC. Only whether it is there is looked at."""
    found = []
    for route in _routes(profile, conf).values():
        if not route.get("model") or _is_ollama(route):
            continue
        name = route.get("key_name") or ("ANTHROPIC_API_KEY" if route.get("provider") == "anthropic"
                                         else "OPENAI_API_KEY")
        if not environ.get(name) and (where := where_runs(route)) and (where, name) not in found:
            found.append((where, name))
    return found


def where_runs(route: dict) -> str:
    if _is_ollama(route):
        return "en tu PC"
    if route.get("provider") == "anthropic":
        return "Anthropic"
    host = _host(route.get("base_url") or "https://api.openai.com/v1")[0]
    for known, name in PROVIDERS.items():
        if host == known or host.endswith("." + known):
            return name
    return ".".join(host.split(".")[-2:]) or "?"


def describe(profile: Optional[dict], conf: dict) -> str:
    """The profile in one paragraph of the person's words: where each role runs, how it is paid, how often."""
    together: Dict[str, List[str]] = {}  # the roles that use the same model, said once
    for role, route in _routes(profile, conf).items():
        together.setdefault(f"{route.get('model') or 'sin elegir'} ({where_runs(route)})", []).append(ROLE_NAMES[role])
    roles = "; ".join((", ".join(names[:-1]) + " y " + names[-1] if len(names) > 1 else names[0]) + f": {model}"
                      for model, names in together.items())
    roles = roles[:1].upper() + roles[1:]
    if profile is None:
        return f"Configuración clásica. {roles}."
    paid = ("sin gasto en dinero" if profile["payment"] == "free"
            else f"con tu clave, hasta {_eur(profile['monthly_limit_eur'])} € al mes")
    when = FREQUENCIES.get(profile["frequency"], profile["frequency"])
    if profile["frequency"] == "night":
        hours = profile.get("night_hours", [4, 8])
        when = f"de noche ({hours[0]}–{hours[1]} h)"
    return f"{roles}. {paid[:1].upper() + paid[1:]}; trabaja {when}."


def night_hour(profile: Optional[dict], conf: dict) -> Optional[int]:
    """The hour the night task starts, when the engine works at night."""
    if profile is not None:
        return profile.get("night_hours", [4, 8])[0] if profile["frequency"] == "night" else None
    hours = conf.get("night_hours")
    return int(hours[0]) if hours else None


# --- Ollama, on this PC: the engine talks to it (cognition/ollama.py); here, what the PC has for it ------------------

_name = ollama.name
LOCAL_MODELS = ollama.MODELS


def ollama_models() -> Optional[set]:
    return ollama.models()


def install_model(model: str, progress: Callable[[Optional[float], str], None], stop: Callable[[], bool],
                  found: Optional[dict] = None) -> Tuple[bool, str]:
    return ollama.install(model, progress, stop, (found or {}).get("free_gb"))


def remove_model(model: str) -> Tuple[bool, str]:
    return ollama.remove(model)


def ollama_app() -> Optional[Path]:
    """Where Ollama's app is installed, if it is."""
    place = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Programs" / "Ollama"
    for name in ("ollama app.exe", "ollama.exe"):
        if (place / name).exists():
            return place / name
    found = shutil.which("ollama")
    return Path(found) if found else None


def models_folder() -> Path:
    """Where Ollama keeps its models (OLLAMA_MODELS, or its usual folder)."""
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def hardware(memory_total: Optional[Callable] = None, gpu_total: Optional[Callable] = None,
             disk_free: Optional[Callable] = None) -> dict:
    """What this PC has for a local model: RAM, the graphics card's memory and the free disk where Ollama keeps
    models, in GB. What cannot be read is None, and is never taken as enough."""
    if memory_total is None or gpu_total is None:
        try:
            from .sensors import readings  # Windows' readers: elsewhere they cannot load, and so are «unknown»
        except (ImportError, ValueError, OSError):
            readings = None
        memory_total = memory_total or getattr(readings, "memory_total", lambda: None)
        gpu_total = gpu_total or getattr(readings, "gpu_memory_total", lambda: None)

    def free() -> Optional[float]:
        place = models_folder()
        while not place.exists() and place.parent != place:
            place = place.parent
        return shutil.disk_usage(place).free / 1024 ** 3

    found = {}
    for key, read in (("ram_gb", memory_total), ("vram_gb", gpu_total), ("free_gb", disk_free or free)):
        try:
            value = read()
            found[key] = round(float(value), 1) if value is not None else None
        except (OSError, ValueError, TypeError, AttributeError):
            found[key] = None
    return found


def fits(model: str, found: dict) -> Tuple[Optional[bool], str]:
    """Whether a model of the catalogue fits this PC: (True, False or None when unknown, why)."""
    known = LOCAL_MODELS.get(model)
    if known is None:
        return None, "no está en el catálogo de INFINITO: no sé qué pide"
    vram, ram, free = found.get("vram_gb"), found.get("ram_gb"), found.get("free_gb")
    if free is not None and free < known["gb"] + ollama.SPARE_GB:
        return False, f"ocupa ≈{_n(known['gb'])} GB y quedan {_n(free)} GB libres"
    if vram is not None and vram >= known["vram_gb"]:
        return True, "cabe en tu gráfica"
    if ram is not None and ram >= known["ram_gb"] * NOMINAL:
        return True, "cabe en la RAM, pero irá lento sin una gráfica grande"
    if vram is None and ram is None:
        return None, "no he podido leer la RAM ni la gráfica"
    return False, f"pide {known['vram_gb']} GB de gráfica o {known['ram_gb']} GB de RAM"


def recommended(found: dict) -> List[str]:
    """The catalogue's models that fit this PC, the most capable first."""
    return [model for model in LOCAL_MODELS if fits(model, found)[0]]


# --- the scheduled tasks -------------------------------------------------------------------------------------------

def task_command(frozen: Optional[bool] = None, executable: Optional[str] = None,
                 here: Optional[Path] = None) -> Tuple[str, str, str]:
    """(program, arguments, folder) the tasks run: the built app itself, or pythonw with this checkout's launcher."""
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    executable = executable or sys.executable
    if frozen:
        return executable, "--engine tick", str(Path(executable).parent)
    launcher = (here or Path(__file__).resolve()).parents[1] / "infinito-desktop.pyw"
    pythonw = Path(executable).with_name("pythonw.exe")
    return str(pythonw if pythonw.exists() else executable), f'"{launcher}" --engine tick', str(launcher.parent)


def task_xml(program: str, arguments: str, folder: str, hour: Optional[int] = None) -> str:
    """The task, as Windows' Task Scheduler reads it: every hour with no end date or, with hour, the night's start,
    which wakes the PC from sleep (the same as scripts/install_cognition_task.ps1)."""
    if hour is None:
        trigger = ("<CalendarTrigger><Repetition><Interval>PT1H</Interval><Duration>P1D</Duration>"
                   "<StopAtDurationEnd>false</StopAtDurationEnd></Repetition>"
                   "<StartBoundary>2026-01-01T00:05:00</StartBoundary><Enabled>true</Enabled>"
                   "<ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>")
        about, wake = "Motor cognitivo de INFINITO: revisión diaria y observador cada hora (INFINITO Desktop).", "false"
    else:
        trigger = (f"<CalendarTrigger><StartBoundary>2026-01-01T{int(hour):02d}:00:00</StartBoundary>"
                   "<Enabled>true</Enabled><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay>"
                   "</CalendarTrigger>")
        about, wake = "Motor cognitivo de INFINITO: empieza la noche y despierta el equipo (INFINITO Desktop).", "true"
    return ('<?xml version="1.0" encoding="UTF-16"?>\n'
            '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
            f"<RegistrationInfo><Description>{escape(about)}</Description></RegistrationInfo>"
            f"<Triggers>{trigger}</Triggers>"
            '<Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType>'
            "<RunLevel>LeastPrivilege</RunLevel></Principal></Principals>"
            "<Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>"
            "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"
            "<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><StartWhenAvailable>true</StartWhenAvailable>"
            f"<ExecutionTimeLimit>PT6H</ExecutionTimeLimit><WakeToRun>{wake}</WakeToRun><Enabled>true</Enabled>"
            "</Settings>"
            f'<Actions Context="Author"><Exec><Command>{escape(program)}</Command>'
            f"<Arguments>{escape(arguments)}</Arguments><WorkingDirectory>{escape(folder)}</WorkingDirectory>"
            "</Exec></Actions></Task>")


def read_task(xml: str) -> Optional[dict]:
    """The program and arguments of a task, from schtasks /query /xml."""
    try:
        root = ElementTree.fromstring(xml.split("?>", 1)[-1].strip())
    except ElementTree.ParseError:
        return None
    space = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    command = root.find(".//t:Exec/t:Command", space)
    if command is None:
        return None
    arguments = root.find(".//t:Exec/t:Arguments", space)
    return {"program": (command.text or "").strip(), "arguments": (arguments.text or "").strip()
            if arguments is not None else ""}


def is_ours(task: Optional[dict], program: str) -> bool:
    """Whether a task runs this app's engine. The paths are Windows' and compared as Windows does (any case, / or \\),
    on any system: the tasks only exist on Windows, but this is tested everywhere."""
    return bool(task) and ntpath.normcase(task["program"].strip('"')) == ntpath.normcase(program) and \
        "--engine tick" in task["arguments"]


def _schtasks(*arguments: str) -> Tuple[int, bytes]:
    done = subprocess.run(["schtasks", *arguments], capture_output=True, timeout=60, creationflags=NO_WINDOW)
    return done.returncode, done.stdout + done.stderr


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        import ctypes

        return raw.decode(f"cp{ctypes.windll.kernel32.GetOEMCP()}", errors="replace")


def current_task(name: str, schtasks: Callable = _schtasks) -> Optional[dict]:
    """The task with that name, if there is one on this PC."""
    if os.name != "nt" and schtasks is _schtasks:
        return None
    code, raw = schtasks("/query", "/tn", name, "/xml")
    return read_task(_decode(raw)) if code == 0 else None


def install_tasks(hour: Optional[int], schtasks: Callable = _schtasks,
                  command: Optional[Tuple[str, str, str]] = None) -> Tuple[bool, str]:
    """Leaves the engine working by itself: the hourly task and, when it works at night, the night's one. A night
    task of Desktop's that the profile no longer needs is taken away."""
    program, arguments, folder = command or task_command()
    wanted = [(TASK, None)] + ([(NIGHT_TASK, hour)] if hour is not None else [])
    for name, at in wanted:
        with tempfile.TemporaryDirectory() as place:
            path = Path(place) / "task.xml"
            path.write_text(task_xml(program, arguments, folder, at), encoding="utf-16")
            code, said = schtasks("/create", "/tn", name, "/xml", str(path), "/f")
        if code != 0:
            return False, f"Windows no dejó programar «{name}»: {_decode(said).strip()[:200]}"
    if hour is None and is_ours(current_task(NIGHT_TASK, schtasks), program):
        schtasks("/delete", "/tn", NIGHT_TASK, "/f")
    return True, ("Programado: cada hora" + (f", y la noche empieza a las {hour}:00 (despierta el equipo)"
                                             if hour is not None else "") + ".")


# --- one look, and the steps it shows ------------------------------------------------------------------------------

def look(folder: Path, runner: Callable = run, environ=os.environ) -> dict:
    """Everything the window needs, read once. Each part that fails is «no lo sé», never the end of the look."""
    from datetime import datetime

    from cognition import config as settings
    from cognition import profiles
    from cognition.ledger import Ledger

    conf = settings.load(folder)
    signed = (folder / "session.json").exists()
    request = read_request(runner) if signed else None
    applied = conf.get("execution_profile")
    pending = None
    if request and not request.get("error") and request.get("version") and \
            request["version"] != request.get("applied_version") and not request.get("problem"):
        pending = request.get("profile")
    wanted = pending if pending is not None else applied
    try:
        cap = Ledger(folder, profiles.configure(conf)).cap(datetime.now().date())
    except (ValueError, TypeError, OSError, KeyError):
        cap = None
    program = task_command()[0]
    return {
        "server": conf.get("server"), "signed": signed, "request": request, "applied": applied,
        "legacy_ready": all((conf["roles"].get(role) or {}).get("model") for role in ROLES),
        "describe_applied": describe(applied, conf), "describe_pending": describe(pending, conf) if pending else None,
        "authorized": profiles.authorized(conf), "cap_today": cap,
        "paused": (folder / "PAUSED").exists(),
        "needs_local": local_models(wanted, conf), "missing_keys": missing_keys(wanted, conf, environ),
        "ollama": ollama_models(), "ollama_app": str(ollama_app() or "") or None, "hardware": hardware(),
        "tasks": {"hourly": current_task(TASK), "night": current_task(NIGHT_TASK)},
        "program": program, "night_hour": night_hour(applied, conf),
    }


def view(facts: dict) -> List[Step]:
    """The steps, in order, each with what it says and the buttons that move it on."""
    steps = []
    page = f"{facts.get('server') or 'https://infinitomemory.com'}/memory?view=cognition_profile"
    if not facts["signed"]:
        steps.append(Step("connect", "Conectar con tu cuenta", TODO,
                          "Se abre tu navegador y lo apruebas en tu página de INFINITO. La contraseña no se escribe "
                          "aquí.", [("Conectar", "connect")]))
        steps.append(Step("profile", "Elegir qué modelos usa", TODO, "Primero conéctalo.", []))
    else:
        steps.append(Step("connect", "Conectar con tu cuenta", OK, f"Conectado a {facts['server']}."))
        steps.append(_profile_step(facts, page))
    if facts["needs_local"] or any(_name(model) in (facts["ollama"] or ()) for model in LOCAL_MODELS):
        steps.append(_local_step(facts))
    steps.append(_permission_step(facts))
    steps.append(_tasks_step(facts))
    for number, step in enumerate(steps, 1):
        step.title = f"{number}. {step.title}"
    steps.append(Step("pause", "Pausa", WARN, "Está en pausa: no trabaja hasta que lo reanudes.",
                      [("Reanudar", "resume")]) if facts["paused"] else
                 Step("pause", "Pausa", OK, "En marcha.", [("Pausar", "pause")]))
    return steps


def _profile_step(facts: dict, page: str) -> Step:
    title, request = "Elegir qué modelos usa", facts.get("request") or {}
    choose = [("Abrir mi página", f"open:{page}")]
    if request.get("error"):
        return Step("profile", title, WARN, f"No he podido leer lo que pide tu página: {request['error']}.",
                    [("Comprobar otra vez", "refresh")] + choose)
    version, applied = request.get("version") or 0, request.get("applied_version") or 0
    if not version:
        if facts["applied"] is None and facts["legacy_ready"]:
            return Step("profile", title, OK, facts["describe_applied"], choose)
        return Step("profile", title, TODO, "Elige en tu página dónde trabaja (en tu PC, en la nube o los dos) y con "
                                            "qué modelos; aquí verás lo que pidas.", choose)
    if version == applied:
        return Step("profile", title, OK, f"Usa la versión {version} de tu página. {facts['describe_applied']}",
                    choose)
    if request.get("problem"):
        return Step("profile", title, FAIL, f"Tu página pide la versión {version}, pero no se puede usar en este PC: "
                                            f"{request['problem']}.", choose + [("Rechazarla", f"decline:{version}")])
    return Step("profile", title, WARN, f"Tu página pide la versión {version}: {facts['describe_pending']} Al usarla, "
                                        "el permiso para trabajar se vuelve a pedir.",
                [("Usar esta versión", f"apply:{version}"), ("Rechazarla", f"decline:{version}")] + choose)


def _n(value: float) -> str:
    """A number as the person writes it (31,5)."""
    return f"{value:g}".replace(".", ",")


def _eur(value: float) -> str:
    """Euros as the person writes them: 1,50 and 5 (not 1.5 or 5.00)."""
    said = f"{float(value):.2f}".replace(".", ",")
    return said[:-3] if said.endswith(",00") else said


def _pc(found: dict) -> str:
    def gb(value, what):
        return f"{_n(value)} GB {what}" if value is not None else f"{what} sin leer"

    return (f"Tu PC: {gb(found.get('ram_gb'), 'de RAM')}, {gb(found.get('vram_gb'), 'de gráfica')}, "
            f"{gb(found.get('free_gb'), 'libres en disco')}.")


def _local_step(facts: dict) -> Step:
    """Ollama and the local models: what the configuration needs, whether it fits this PC, what to recommend instead,
    and the catalogue's models that are here unused, to take out (or swap: choose another on the page, then take
    the old one out)."""
    title, models, found = "Modelos en tu PC", facts["needs_local"], facts.get("hardware") or {}
    if facts["ollama"] is None:
        if facts.get("ollama_app"):
            return Step("local", title, WARN, "Ollama está instalado pero no responde: ábrelo.",
                        [("Abrir Ollama", "start_ollama"), ("Comprobar otra vez", "refresh")])
        return Step("local", title, TODO, "Los modelos de tu PC funcionan con Ollama, que se instala desde su página "
                                          f"(gratis). Después, vuelve aquí. {_pc(found)}",
                    [("Descargar Ollama", f"open:{OLLAMA_DOWNLOAD}"), ("Comprobar otra vez", "refresh")])
    missing = [model for model in models if _name(model) not in facts["ollama"]]
    unused = [model for model in LOCAL_MODELS if _name(model) in facts["ollama"] and model not in models]
    lines, actions, wrong = [_pc(found)], [], False
    if models and not missing:
        lines.append("Ollama ya tiene " + ", ".join(models) + ".")
    for model in missing:
        fit, why = fits(model, found)
        wrong = wrong or fit is False
        size = f"≈{_n(LOCAL_MODELS[model]['gb'])} GB" if model in LOCAL_MODELS else "tamaño sin saber"
        lines.append(f"Falta {model} ({size}): {why}.")
        if fit is not False:
            actions.append((f"Descargar {model}", f"pull:{model}"))
    if wrong:
        better = [model for model in recommended(found) if model not in models]
        lines.append(("Para tu PC te recomiendo " + ", ".join(better) + ": elígelo en tu página."
                      if better else "Ningún modelo del catálogo cabe en tu PC: elige uno en la nube en tu página."))
        unused = [model for model in unused if model not in better]  # never offer to take out what it recommends
    if unused:
        lines.append("Del catálogo, en este PC y sin uso del motor: " + ", ".join(unused) + ".")
        actions += [(f"Quitar {model}", f"remove:{model}") for model in unused]
    state = FAIL if wrong else TODO if missing else OK
    return Step("local", title, state, " ".join(lines), actions)


def _permission_step(facts: dict) -> Step:
    title = "Permiso para trabajar"
    if facts["applied"] is None and not facts["legacy_ready"]:
        return Step("permission", title, TODO, "Cuando elijas qué modelos usa, aquí le das permiso.")
    cap = facts.get("cap_today")
    money = ("No gasta dinero: solo modelos de tu PC o gratuitos." if (facts["applied"] or {}).get("payment") == "free"
             else f"Puede gastar hasta {_eur(cap)} € hoy" + (
                 f" y {_eur(facts['applied']['monthly_limit_eur'])} € al mes" if facts["applied"] else "") + "."
             if cap is not None else "")
    keys = facts.get("missing_keys") or []
    if keys:
        money += " Falta en este PC la clave de " + ", ".join(f"{who} ({name})" for who, name in keys) + \
                 ": sin ella esa parte no trabaja. Los modelos de la nube de INFINITO no la necesitan."
    if facts["authorized"]:
        return Step("permission", title, WARN if keys else OK, f"Tiene permiso. {money}".strip(),
                    [("Retirar el permiso", "deauthorize")])
    return Step("permission", title, TODO, f"Sin permiso solo hace pruebas, sin llamar a ningún modelo. {money}"
                .strip(), [("Dar permiso", "authorize")])


def _tasks_step(facts: dict) -> Step:
    title, program, hour = "Trabajar solo", facts["program"], facts.get("night_hour")
    hourly, night = facts["tasks"]["hourly"], facts["tasks"]["night"]
    plan = "cada hora" + (f", y de noche desde las {hour}:00" if hour is not None else "")
    foreign = [(name, task) for name, task in ((TASK, hourly), (NIGHT_TASK, night))
               if task is not None and not is_ours(task, program)]
    if foreign:  # never replaced unseen: the person says so, after reading what it runs now
        name, task = foreign[0]
        return Step("tasks", title, WARN, f"Ya hay una tarea «{name}» que no es de Desktop: ejecuta "
                                          f"«{task['program']} {task['arguments']}». Si la sustituyes, el motor "
                                          "pasa a funcionar con INFINITO Desktop.",
                    [("Sustituirla", "replace_tasks")])
    if hourly is None:
        return Step("tasks", title, TODO, f"Desktop deja programada la tarea «{TASK}» ({plan}). Mientras esté en "
                                          "pausa o sin permiso no gasta nada.", [("Programarla", "install_tasks")])
    if hour is not None and night is None:
        return Step("tasks", title, TODO, f"Falta la tarea de la noche (desde las {hour}:00).",
                    [("Programarla", "install_tasks")])
    return Step("tasks", title, OK, f"Trabaja solo: {plan}.")


# --- what each button does -----------------------------------------------------------------------------------------

DONE = {
    "connect": "Conectado. En tu página, en Apps, dale el nivel «Leer y añadir»: es todo lo que necesita.",
    "apply": "Versión aplicada. Ahora dale permiso para trabajar.",
    "decline": "Rechazada: tu página lo verá.",
    "authorize": "Tiene permiso: trabajará dentro de sus límites.",
    "deauthorize": "Permiso retirado: desde ahora solo pruebas, sin llamar a ningún modelo.",
    "pause": "En pausa: no trabaja hasta que lo reanudes.",
    "resume": "En marcha otra vez.",
}
COMMANDS = {"connect": ["login"], "authorize": ["authorize"], "deauthorize": ["deauthorize"], "pause": ["pause"],
            "resume": ["resume"]}


def consent(facts: dict) -> str:
    """What the person agrees to when they give the engine permission, in one question."""
    applied, cap = facts.get("applied"), facts.get("cap_today")
    if (applied or {}).get("payment") == "free":
        money = "No gastará dinero: solo modelos de tu PC o gratuitos."
    elif cap is not None:
        money = f"Podrá gastar hasta {_eur(cap)} € hoy" + (
            f" y {_eur(applied['monthly_limit_eur'])} € al mes" if applied else "") + ", con tus claves."
    else:
        money = "Gastará dentro de los límites de su configuración."
    return ("¿Das permiso al motor cognitivo para trabajar en este PC con tu memoria? Leerá tus recuerdos nuevos y "
            f"enviará cada uno solo al modelo elegido. {money} Puedes retirarlo cuando quieras desde aquí.")


def act(action: str, facts: dict, progress: Callable[[Optional[float], str], None] = lambda *_: None,
        stop: Callable[[], bool] = lambda: False, runner: Callable = run, schtasks: Callable = _schtasks,
        puller: Callable = install_model, remover: Callable = remove_model) -> Tuple[bool, str]:
    """One button: (whether it worked, what to say). The person has already confirmed what needs confirming."""
    name, _, argument = action.partition(":")
    if name in COMMANDS:
        code, said = runner(COMMANDS[name])
    elif name in ("apply", "decline"):
        if not argument.isdigit():
            return False, "No sé qué versión era."
        words = ["profile", "pull", f"--{name}", "--version", argument]
        code, said = runner(words + (["--why", "rechazada en INFINITO Desktop"] if name == "decline" else []))
    elif name in ("install_tasks", "replace_tasks"):
        return install_tasks(facts.get("night_hour"), schtasks)
    elif name == "pull" and argument:
        if argument not in facts.get("needs_local", []):
            return False, "Ese modelo no lo pide tu configuración: elígelo antes en tu página."
        return puller(argument, progress, stop, facts.get("hardware"))
    elif name == "remove" and argument:
        return remover(argument)
    else:
        return False, "No sé hacer eso."
    if code != 0:
        return False, said.strip() or "No se pudo."
    return True, DONE[name]
