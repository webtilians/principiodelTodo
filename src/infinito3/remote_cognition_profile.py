"""How the person's cognitive engine works, chosen on their memory page: in their PC, in the cloud with their own key,
or both. It is a request, versioned per account: the engine's PC brings it in, the person confirms it there, and only
then does the engine use it (cognition/profiles.py). Consent to spend is never given here: it stays on the PC
(«python -m cognition authorize», or INFINITO Desktop's «Motor cognitivo»), bound to the exact profile.

What this page writes is a policy, not the engine's configuration: each route names a provider from a closed catalogue
(CATALOG), a model, its prices and its limits. It never carries an address, an environment variable's name or a key:
the engine turns each provider into its vetted endpoint and key name with its own copy of the catalogue, so nothing
typed here can point the engine at another server. In this phase each role has one route and there is no fallback,
so no paid alternative can switch on without the person seeing it.

The engine tells back what it applied, whether it may spend, whether it is paused and what it estimates it spent
(cognition_profile_report), and the page shows that next to what was asked. Each save carries the version it was
made from, and a save over a newer version is refused, so two tabs never overwrite each other unseen.

The policy lives with the engine's reviews (remote_cognition.py), sealed with the memory's key.

The form is made to be understood at once (Enrique, 01/12/2026): each role is chosen from cards (free in the PC, or
one of INFINITO's cloud models, each with what one use costs), then when the engine works, and beside it the credits
calculator (remote_credits.py) says what that costs a day and a month and how long a balance lasts. The technical
fields (any provider, model, price and limit) stay under «Ajustes avanzados». The page runs one script of its own,
allowed by a nonce for that answer only; without it the cards and the form still work, and the figures shown are the
server's for what was saved.
"""
import html
import json
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

from . import remote_credits as credits
from .remote_cognition import Refused, _clean

ROLES = ("observer", "investigator", "supervisor", "baseline")
# id: (what the page calls it, whether it runs in the person's PC). cognition/profiles.py has the same ids, with
# their endpoints and key names; a test keeps the two lists equal.
CATALOG = {
    "ollama": ("Ollama, en tu PC", True),
    "anthropic": ("Anthropic (Claude)", False),
    "openai": ("OpenAI", False),
    "deepseek": ("DeepSeek", False),
    "gemini": ("Google Gemini", False),
    "openrouter": ("OpenRouter", False),
}
MODES = ("local", "cloud", "hybrid")
PAYMENTS = ("free", "byok")
FREQUENCIES = ("daily", "night", "continuous")
EFFORTS = ("", "none", "low", "medium", "high", "xhigh", "max")
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,199}")
LIMITS = {"max_input_chars": (1, 2_000_000), "max_output": (1, 200_000), "timeout": (1, 3600)}
DEFAULT_ROUTE = {"provider": "ollama", "model": "qwen3.8-motor", "price_in": 0, "price_out": 0,
                 "max_input_chars": 110000, "max_output": 12000, "timeout": 900}
DEFAULT_POLICY = {"mode": "local", "payment": "free", "monthly_limit_eur": 0, "frequency": "night",
                  "night_hours": [4, 8], "fallback": False, "routes": {role: [dict(DEFAULT_ROUTE)] for role in ROLES}}
STATUSES = ("applied", "declined")
# The PC tells the page how it stands on every hourly tick, paused or not: a longer silence means it is not running.
INACTIVE_HOURS = 3

TOOL_DESCRIPTIONS = {
    "cognition_profile": "Only for INFINITO's cognitive engine: the profile the user asked for on their memory page "
                         "(version, policy, when), as JSON. A request: the engine applies it only when the user "
                         "confirms it on the engine's PC, and consent to spend is given there, never here.",
    "cognition_profile_report": "Only for INFINITO's cognitive engine: tell the user's page what the engine applied, "
                                "whether it may spend, whether it is paused and its estimated spending. state is the "
                                "engine's JSON report. Answers with the version the page asks for.",
}
TOOL_HINTS = {
    "cognition_profile": {"title": "The profile the user asked for", "readOnlyHint": True, "openWorldHint": False},
    "cognition_profile_report": {"title": "Tell the page what the engine applied", "readOnlyHint": False,
                                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}

TEXT = {
    "es": {
        "profile_lang": "es",
        "profile_title": "Cómo trabaja tu motor cognitivo",
        "profile_link": "Elegir cómo trabaja y calcular cuánto te duran los créditos",
        "profile_note": "Elige con qué modelo trabaja cada papel de tu motor cognitivo y mira al momento cuánto cuesta "
                        "y para cuántos días te llegan los créditos. Puede trabajar gratis en tu PC, con INFINITO "
                        "Desktop, o en la nube de INFINITO. Lo que guardes es una petición: tu PC no la usa hasta que "
                        "la confirmas allí, y el permiso para gastar se da siempre en el PC.",
        "profile_now": "Tu motor ahora",
        "profile_states": {"unknown": "Aún no sabemos nada de tu PC", "off": "Sin señales de tu PC",
                           "paused": "En pausa", "waiting": "Esperando a que lo confirmes en tu PC",
                           "declined": "Tu PC no aceptó la última petición", "on": "Funcionando"},
        "profile_step_models": "Elige el modelo de cada papel",
        "profile_models_note": "La nube de INFINITO está en pruebas: los créditos aún no se pueden comprar y, por "
                               "ahora, solo funciona en los equipos de prueba. En tu PC es gratis y nada sale de él.",
        "profile_role_about": {"supervisor": "revisa el día entero y te propone pautas",
                               "investigator": "busca hipótesis y conexiones entre tus recuerdos",
                               "observer": "lee lo que has guardado de nuevo, con un segundo lector de control"},
        "profile_cards": {"local": ["En tu PC", "Con INFINITO Desktop"], "luna": ["Luna", "Económico"],
                          "sol": ["Sol", "Equilibrado"], "astra": ["Astra", "El más potente"],
                          "custom": ["Otro modelo", "(se elige en «Ajustes avanzados»)"]},
        "profile_free": "Gratis",
        "profile_each": "≈ {price} por {use}",
        "profile_uses": {"supervisor": ["revisión", "revisiones"], "investigator": ["tanda", "tandas"],
                         "observer": ["pasada", "pasadas"], "study": ["noche de estudio", "noches de estudio"],
                         "worker": ["tarea", "tareas"]},
        "profile_days": ["día", "días"],
        "profile_step_when": "Cuándo trabaja",
        "profile_when": {"daily": ["Una vez al día", "Una revisión de lo que guardaste"],
                         "night": ["De noche", "Revisión y estudio mientras duermes"],
                         "continuous": ["Cada hora", "Cuando haya recuerdos nuevos"]},
        "profile_reviews": "Para calcular: revisiones al día",
        "profile_reviews_note": "Cada hora, el motor solo revisa si hay recuerdos nuevos: el número real depende de "
                                "cuánto guardes, y el tope de gasto lo limita.",
        "profile_study_note": "De noche, el supervisor además estudia: unas 13 pasadas, que la calculadora cuenta "
                              "como una «noche de estudio».",
        "profile_step_workers": "Workers",
        "profile_workers_note": "Los workers aún no se activan desde aquí: añádelos para ver cuánto costarían sus "
                                "tareas. Lo que gasta una tarea aún no está medido, así que es una suposición.",
        "profile_worker": "Worker {n}", "profile_tasks": "Tareas al día",
        "profile_add_worker": "+ Añadir un worker", "profile_remove": "Quitar",
        "profile_less": "Uno menos", "profile_plus": "Uno más",
        "profile_step_limit": "Tope de gasto al mes",
        "profile_limit_hint": "Con lo que has elegido, el motor gastaría unos {monthly} al mes. Al llegar al tope, se "
                              "pausa hasta el mes siguiente.",
        "profile_limit_use": "Poner {limit} €",
        "profile_limit_free": "Todo en tu PC: es gratis y no hace falta tope.",
        "profile_result": "Lo que cuesta y cuánto te dura",
        "profile_balance": "Con un saldo de", "profile_other": "Otra cantidad", "profile_other_label": "Euros",
        "profile_lasts": "Con {balance} te llega para {days}.",
        "profile_lasts_none": "Con {balance} no te llega ni para un día.",
        "profile_all_free": "Todo en tu PC: gratis, sin gastar créditos.",
        "profile_per_day": "{daily} al día · {monthly} al mes",
        "profile_top": "Lo que más gasta: {who} con {model} ({share} %).",
        "profile_tip": "Para que dure más: si {who} usa {model}, te llega para {days}.",
        "profile_tip_local": "Para que dure más: si {who} trabaja en tu PC, te llega para {days}.",
        "profile_tip_free": "Si {who} trabaja en tu PC, todo queda gratis.",
        "profile_packs": "Qué te da cada saldo",
        "profile_packs_note": "Cuántos usos da cada cantidad en cada papel, y para cuántos días llega todo junto.",
        "profile_col_role": "Papel", "profile_col_each": "Por uso", "profile_col_day": "Al día",
        "profile_col_pack": "Con {euros} €", "profile_all_days": "Días con todo", "profile_unlimited": "sin límite",
        "profile_study": "Supervisor, estudio de noche",
        "profile_who": {"supervisor": "el supervisor", "investigator": "el investigador",
                        "observer": "el observador", "worker": "el worker {n}"},
        "profile_demo": "Demo: los créditos aún no se pueden comprar y no se cobra nada. Las cifras son estimaciones "
                        "con lo que ha gastado el motor de verdad, contadas por lo alto; el precio final de los "
                        "créditos puede ser otro.",
        "profile_pause": "Cuando se acaba el saldo, el motor se pausa: nunca deja deuda.",
        "profile_advanced": "Ajustes avanzados: otros modelos y límites",
        "profile_advanced_note": "Para usar otro proveedor o modelo en un papel, rellénalo aquí y elige «Otro "
                                 "modelo» en ese papel.",
        "profile_baseline_same": "El control usa el mismo modelo que el observador",
        "profile_pc": "En tu PC", "profile_asked": "Lo que pides",
        "profile_no_report": "Tu PC aún no ha contado qué usa. Lo hará en su próxima pasada, o al abrir «Motor "
                             "cognitivo» en INFINITO Desktop.",
        "profile_applied": "Usa la versión {version} de esta página, desde el {at}.",
        "profile_applied_local": "Usa una configuración propia del PC, no una versión de esta página.",
        "profile_legacy_used": "Funciona con la configuración de siempre, sin perfil.",
        "profile_declined": "Tu PC rechazó la versión {version}: {reason}",
        "profile_waiting": "Tu PC aún no ha confirmado la versión {version}. En el PC, abre «Motor cognitivo» en "
                           "INFINITO Desktop y pulsa «Usar esta versión».",
        "profile_authorized": {True: "Puede gastar: sí (lo autorizaste en el PC).",
                               False: "Puede gastar: no. Se le da permiso en el PC, en «Motor cognitivo» de INFINITO "
                                      "Desktop."},
        "profile_paused": {True: "En pausa.", False: "No está en pausa."},
        "profile_spent": "Gasto estimado: hoy {today} € de {cap} €; este mes {month} €{limit}.",
        "profile_spent_limit": " de {limit} €",
        "profile_reported": "Lo contó el {at} ({by}).",
        "profile_inactive": "Tu PC no da señales desde el {at}: puede estar apagado o sin conexión, y mientras "
                            "tanto tu motor no trabaja. Al volver, retoma lo pendiente sin repetir lo ya hecho.",
        "profile_none_asked": "Aún no has pedido ningún perfil: el motor sigue con su configuración de siempre.",
        "profile_version": "Versión {version}, guardada el {at}.",
        "profile_legacy_asked": "Pides volver a la configuración de siempre, sin perfil.",
        "profile_mode": "Dónde trabaja", "profile_payment": "Cómo se paga",
        "profile_modes": {"local": "En tu PC (local)", "cloud": "En la nube", "hybrid": "Mixto (PC y nube)"},
        "profile_payments": {"free": "Gratis", "byok": "Con gasto en la nube"},
        "profile_monthly": "Tope de gasto al mes (€)",
        "profile_frequency": "Cuándo trabaja",
        "profile_frequencies": {"daily": "Una revisión al día", "night": "Revisión y estudio por la noche",
                                "continuous": "Cada hora, cuando haya recuerdos nuevos"},
        "profile_night": "Horas de la noche: de las", "profile_night_to": "a las",
        "profile_route": "Modelo para los cuatro roles", "profile_provider": "Proveedor", "profile_model": "Modelo",
        "profile_price_in": "Precio de entrada ($ por millón de tokens)",
        "profile_price_out": "Precio de salida ($ por millón de tokens)",
        "profile_more": "Límites del modelo", "profile_context": "Contexto (caracteres)",
        "profile_output": "Salida máxima (tokens)", "profile_timeout": "Espera máxima (segundos)",
        "profile_effort": "Esfuerzo de razonamiento", "profile_effort_default": "el del modelo",
        "profile_per_role": "Usar otro modelo para algún rol",
        "profile_same": "(el de los cuatro roles)",
        "profile_roles": {"observer": "Observador", "investigator": "Investigador", "supervisor": "Supervisor",
                          "baseline": "Línea base"},
        "profile_no_fallback": "En esta versión no hay modelos de reserva: si un proveedor falla, esa llamada no se "
                               "hace, y nunca se pasa en silencio a otro de pago.",
        "profile_save": "Guardar y enviar a mi PC", "profile_legacy": "Volver a la configuración de siempre",
        "profile_saved": "Guardado como versión {version}. Tu PC la verá en su próxima pasada; confírmala allí.",
        "profile_stale": "Mientras editabas, llegó otra versión. Revisa lo que hay ahora y guarda de nuevo.",
        "profile_errors": {
            "mode": "Elige dónde trabaja.", "payment": "Elige cómo se paga.",
            "monthly": "El tope al mes es un número entre 0 y 100.000.",
            "free_limit": "Gratis o en tu PC, el tope de gasto al mes es 0.",
            "cloud_limit": "Con modelos en la nube, pon un tope al mes mayor que 0: con 0, el motor no puede gastar "
                           "nada y esos papeles no trabajan.",
            "local_free": "En tu PC, el motor es gratis: elige «Gratis».",
            "frequency": "Elige cuándo trabaja.", "night": "Las horas de la noche van de 0 a 24, y la primera antes.",
            "provider": "Elige un proveedor de la lista.", "model": "El nombre del modelo solo lleva letras, números "
            "y . _ : / @ -, sin espacios.",
            "price": "Los precios son números entre 0 y 10.000.",
            "local_price": "Un modelo en tu PC no tiene precio: déjalo en 0.",
            "free_price": "Gratis, los modelos en la nube tienen que tener precio 0.",
            "limit": "Los límites del modelo son números enteros positivos.",
            "effort": "Elige un esfuerzo de razonamiento de la lista.",
            "local_mode": "En tu PC, todos los roles usan Ollama.",
            "cloud_mode": "En la nube, ningún rol usa Ollama.",
            "hybrid_mode": "Mixto necesita al menos un rol en tu PC y otro en la nube.",
            "shape": "La petición no tiene la forma esperada.",
        },
    },
    "en": {
        "profile_lang": "en",
        "profile_title": "How your cognitive engine works",
        "profile_link": "Choose how it works and work out how long your credits last",
        "profile_note": "Choose the model each role of your cognitive engine works with, and see at once what it "
                        "costs and how many days your credits last. It can work for free in your PC, with INFINITO "
                        "Desktop, or in INFINITO's cloud. What you save is a request: your PC does not use it until "
                        "you confirm it there, and permission to spend is always given on the PC.",
        "profile_now": "Your engine now",
        "profile_states": {"unknown": "Nothing heard from your PC yet", "off": "No signal from your PC",
                           "paused": "Paused", "waiting": "Waiting for you to confirm it on your PC",
                           "declined": "Your PC did not accept the last request", "on": "Working"},
        "profile_step_models": "Choose each role's model",
        "profile_models_note": "INFINITO's cloud is being tested: credits cannot be bought yet and, for now, it only "
                               "works on test machines. In your PC it is free and nothing leaves it.",
        "profile_role_about": {"supervisor": "reviews the whole day and proposes guidelines to you",
                               "investigator": "looks for hypotheses and links between your memories",
                               "observer": "reads what you saved anew, with a second control reader"},
        "profile_cards": {"local": ["In your PC", "With INFINITO Desktop"], "luna": ["Luna", "Economical"],
                          "sol": ["Sol", "Balanced"], "astra": ["Astra", "The most capable"],
                          "custom": ["Another model", "(chosen in «Advanced settings»)"]},
        "profile_free": "Free",
        "profile_each": "≈ {price} per {use}",
        "profile_uses": {"supervisor": ["review", "reviews"], "investigator": ["round", "rounds"],
                         "observer": ["pass", "passes"], "study": ["night of study", "nights of study"],
                         "worker": ["task", "tasks"]},
        "profile_days": ["day", "days"],
        "profile_step_when": "When it works",
        "profile_when": {"daily": ["Once a day", "One review of what you saved"],
                         "night": ["At night", "Review and study while you sleep"],
                         "continuous": ["Every hour", "When there are new memories"]},
        "profile_reviews": "To work it out: reviews a day",
        "profile_reviews_note": "Every hour, the engine only reviews if there are new memories: the real number "
                                "depends on how much you save, and the spending cap limits it.",
        "profile_study_note": "At night the supervisor also studies: about 13 passes, which the calculator counts "
                              "as one «night of study».",
        "profile_step_workers": "Workers",
        "profile_workers_note": "Workers are not switched on from here yet: add them to see what their tasks would "
                                "cost. What a task spends is not measured yet, so it is an assumption.",
        "profile_worker": "Worker {n}", "profile_tasks": "Tasks a day",
        "profile_add_worker": "+ Add a worker", "profile_remove": "Remove",
        "profile_less": "One less", "profile_plus": "One more",
        "profile_step_limit": "Monthly spending cap",
        "profile_limit_hint": "With what you chose, the engine would spend about {monthly} a month. At the cap, it "
                              "pauses until the next month.",
        "profile_limit_use": "Set €{limit}",
        "profile_limit_free": "All in your PC: it is free and needs no cap.",
        "profile_result": "What it costs and how long it lasts",
        "profile_balance": "With a balance of", "profile_other": "Another amount", "profile_other_label": "Euros",
        "profile_lasts": "With {balance} it lasts {days}.",
        "profile_lasts_none": "With {balance} it does not last a day.",
        "profile_all_free": "All in your PC: free, no credits spent.",
        "profile_per_day": "{daily} a day · {monthly} a month",
        "profile_top": "What spends most: {who} with {model} ({share} %).",
        "profile_tip": "To make it last longer: if {who} uses {model}, it lasts {days}.",
        "profile_tip_local": "To make it last longer: if {who} works in your PC, it lasts {days}.",
        "profile_tip_free": "If {who} works in your PC, it is all free.",
        "profile_packs": "What each balance gives",
        "profile_packs_note": "How many uses each amount gives in each role, and how many days it all lasts together.",
        "profile_col_role": "Role", "profile_col_each": "Per use", "profile_col_day": "A day",
        "profile_col_pack": "With €{euros}", "profile_all_days": "Days with everything",
        "profile_unlimited": "no limit",
        "profile_study": "Supervisor, night of study",
        "profile_who": {"supervisor": "the supervisor", "investigator": "the investigator",
                        "observer": "the observer", "worker": "worker {n}"},
        "profile_demo": "Demo: credits cannot be bought yet and nothing is charged. The figures are estimates from "
                        "what the engine really spent, counted on the high side; the final price of credits may "
                        "differ.",
        "profile_pause": "When the balance runs out, the engine pauses: it never leaves a debt.",
        "profile_advanced": "Advanced settings: other models and limits",
        "profile_advanced_note": "To use another provider or model in a role, fill it in here and choose «Another "
                                 "model» in that role.",
        "profile_baseline_same": "The control uses the same model as the observer",
        "profile_pc": "On your PC", "profile_asked": "What you ask for",
        "profile_no_report": "Your PC has not said what it uses yet. It will on its next pass, or when you open "
                             "«Motor cognitivo» in INFINITO Desktop.",
        "profile_applied": "It uses version {version} of this page, since {at}.",
        "profile_applied_local": "It uses a configuration of the PC's own, not a version of this page.",
        "profile_legacy_used": "It runs on the usual configuration, without a profile.",
        "profile_declined": "Your PC declined version {version}: {reason}",
        "profile_waiting": "Your PC has not confirmed version {version} yet. On the PC, open «Motor cognitivo» in "
                           "INFINITO Desktop and press «Usar esta versión».",
        "profile_authorized": {True: "May spend: yes (you authorized it on the PC).",
                               False: "May spend: no. Permission is given on the PC, in «Motor cognitivo» of "
                                      "INFINITO Desktop."},
        "profile_paused": {True: "Paused.", False: "Not paused."},
        "profile_spent": "Estimated spending: today €{today} of €{cap}; this month €{month}{limit}.",
        "profile_spent_limit": " of €{limit}",
        "profile_reported": "Told on {at} ({by}).",
        "profile_inactive": "Your PC has not been heard from since {at}: it may be off or offline, and meanwhile your "
                            "engine does not work. When it is back, it takes up what is pending without redoing "
                            "what was done.",
        "profile_none_asked": "You have not asked for a profile yet: the engine keeps its usual configuration.",
        "profile_version": "Version {version}, saved on {at}.",
        "profile_legacy_asked": "You ask to go back to the usual configuration, without a profile.",
        "profile_mode": "Where it works", "profile_payment": "How it is paid",
        "profile_modes": {"local": "In your PC (local)", "cloud": "In the cloud", "hybrid": "Mixed (PC and cloud)"},
        "profile_payments": {"free": "Free", "byok": "Spending in the cloud"},
        "profile_monthly": "Monthly spending cap (€)",
        "profile_frequency": "When it works",
        "profile_frequencies": {"daily": "One review a day", "night": "Review and study at night",
                                "continuous": "Every hour, when there are new memories"},
        "profile_night": "Night hours: from", "profile_night_to": "to",
        "profile_route": "Model for the four roles", "profile_provider": "Provider", "profile_model": "Model",
        "profile_price_in": "Input price ($ per million tokens)",
        "profile_price_out": "Output price ($ per million tokens)",
        "profile_more": "Model limits", "profile_context": "Context (characters)",
        "profile_output": "Maximum output (tokens)", "profile_timeout": "Maximum wait (seconds)",
        "profile_effort": "Reasoning effort", "profile_effort_default": "the model's",
        "profile_per_role": "Use another model for some role",
        "profile_same": "(the four roles' one)",
        "profile_roles": {"observer": "Observer", "investigator": "Investigator", "supervisor": "Supervisor",
                          "baseline": "Baseline"},
        "profile_no_fallback": "In this version there are no fallback models: if a provider fails, that call is not "
                               "made, and it never moves silently to another paid one.",
        "profile_save": "Save and send to my PC", "profile_legacy": "Go back to the usual configuration",
        "profile_saved": "Saved as version {version}. Your PC will see it on its next pass; confirm it there.",
        "profile_stale": "While you were editing, another version arrived. Check what is there now and save again.",
        "profile_errors": {
            "mode": "Choose where it works.", "payment": "Choose how it is paid.",
            "monthly": "The monthly cap is a number between 0 and 100,000.",
            "free_limit": "Free or in your PC, the monthly cap is 0.",
            "cloud_limit": "With cloud models, set a monthly cap above 0: at 0 the engine cannot spend anything and "
                           "those roles do not work.",
            "local_free": "In your PC the engine is free: choose «Free».",
            "frequency": "Choose when it works.", "night": "Night hours go from 0 to 24, the first one earlier.",
            "provider": "Choose a provider from the list.", "model": "A model's name only has letters, digits and "
            ". _ : / @ -, without spaces.",
            "price": "Prices are numbers between 0 and 10,000.",
            "local_price": "A model in your PC has no price: leave it at 0.",
            "free_price": "Free, cloud models must have price 0.",
            "limit": "A model's limits are positive whole numbers.",
            "effort": "Choose a reasoning effort from the list.",
            "local_mode": "In your PC, every role uses Ollama.",
            "cloud_mode": "In the cloud, no role uses Ollama.",
            "hybrid_mode": "Mixed needs at least one role in your PC and another in the cloud.",
            "shape": "The request does not have the expected shape.",
        },
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _number(value, low: float, high: float, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Refused(code)
    if not low <= value <= high:
        raise Refused(code)
    return value


def validate(policy) -> Optional[dict]:
    """The policy as the page keeps it, or Refused(code). None is the usual configuration, without a profile."""
    if policy is None:
        return None
    if not isinstance(policy, dict) or set(policy) - {"mode", "payment", "monthly_limit_eur", "frequency",
                                                       "night_hours", "fallback", "routes"}:
        raise Refused("shape")
    mode, payment = policy.get("mode"), policy.get("payment")
    if mode not in MODES:
        raise Refused("mode")
    if payment not in PAYMENTS:
        raise Refused("payment")
    limit = _number(policy.get("monthly_limit_eur"), 0, 100000, "monthly")
    if (payment == "free" or mode == "local") and limit != 0:
        raise Refused("free_limit")
    if mode == "local" and payment != "free":
        raise Refused("local_free")
    if payment == "byok" and limit == 0:
        raise Refused("cloud_limit")  # the engine's ledger lets nothing through a cap of 0 (cognition/ledger.py)
    if policy.get("frequency") not in FREQUENCIES:
        raise Refused("frequency")
    hours = policy.get("night_hours", [4, 8])
    if (not isinstance(hours, list) or len(hours) != 2 or any(type(h) is not int for h in hours)
            or not 0 <= hours[0] < hours[1] <= 24):
        raise Refused("night")
    if policy.get("fallback", False) is not False:
        raise Refused("shape")  # no fallback in this phase
    routes = policy.get("routes")
    if not isinstance(routes, dict) or set(routes) != set(ROLES):
        raise Refused("shape")
    kept, local = {}, set()
    for role in ROLES:
        if not isinstance(routes[role], list) or len(routes[role]) != 1 or not isinstance(routes[role][0], dict):
            raise Refused("shape")
        route = routes[role][0]
        if set(route) - {"provider", "model", "price_in", "price_out", "max_input_chars", "max_output", "timeout",
                         "reasoning_effort"}:
            raise Refused("shape")
        if route.get("provider") not in CATALOG:
            raise Refused("provider")
        if not isinstance(route.get("model"), str) or not MODEL.fullmatch(route["model"]):
            raise Refused("model")
        prices = [_number(route.get(key), 0, 10000, "price") for key in ("price_in", "price_out")]
        here = CATALOG[route["provider"]][1]
        if here and any(prices):
            raise Refused("local_price")
        if payment == "free" and not here and any(prices):
            raise Refused("free_price")
        for key, (low, high) in LIMITS.items():
            if key == "timeout" and key not in route:
                continue
            if type(route.get(key)) is not int or not low <= route[key] <= high:
                raise Refused("limit")
        if route.get("reasoning_effort", "") not in EFFORTS:
            raise Refused("effort")
        local.add(here)
        kept[role] = [{key: route[key] for key in route if not (key == "reasoning_effort" and not route[key])}]
    if mode == "local" and local != {True}:
        raise Refused("local_mode")
    if mode == "cloud" and local != {False}:
        raise Refused("cloud_mode")
    if mode == "hybrid" and local != {True, False}:
        raise Refused("hybrid_mode")
    found = {"mode": mode, "payment": payment, "monthly_limit_eur": limit, "frequency": policy["frequency"],
             "fallback": False, "routes": kept}
    if policy["frequency"] == "night":
        found["night_hours"] = list(hours)
    return found


def state(data: dict) -> dict:
    found = data.get("profile")
    if not isinstance(found, dict):
        found = {"requested": None, "report": None}
        data["profile"] = found
    return found


def current_version(data: dict) -> int:
    asked = state(data)["requested"]
    return int(asked["version"]) if asked else 0


def request(data: dict, policy, made_from: int) -> int:
    """Keeps a new version of the request. made_from is the version the form showed: if another arrived meanwhile,
    nothing is kept (Refused("stale"))."""
    if made_from != current_version(data):
        raise Refused("stale")
    kept = validate(policy)
    version = current_version(data) + 1
    state(data)["requested"] = {"version": version, "policy": kept, "at": _now()}
    return version


def for_engine(data: dict) -> str:
    asked = state(data)["requested"]
    if not asked:
        return json.dumps({"version": 0, "policy": None, "at": None})
    return json.dumps(asked, ensure_ascii=False)


def _flag(value) -> bool:
    if not isinstance(value, bool):
        raise Refused("Not kept: authorized and paused must be true or false.")
    return value


def _money(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return 0.0
    return round(min(float(value), 1_000_000.0), 4)


def report(data: dict, app: Optional[str], given) -> str:
    """What the engine says it applied and how it stands. It cannot ask for anything: it only tells."""
    if not isinstance(given, dict):
        raise Refused("Not kept: state must be a JSON object.")
    asked = current_version(data)
    version = given.get("applied_version")
    if version is not None and (type(version) is not int or not 0 < version <= asked):
        raise Refused("Not kept: applied_version is not a version this page asked for.")
    status = given.get("status", "applied")
    if status not in STATUSES:
        raise Refused("Not kept: status is applied or declined.")
    declined = given.get("declined_version")
    if declined is not None and (type(declined) is not int or not 0 < declined <= asked):
        raise Refused("Not kept: declined_version is not a version this page asked for.")
    mode = given.get("mode")
    if mode not in MODES + ("legacy",):
        raise Refused("Not kept: mode is local, cloud, hybrid or legacy.")
    state(data)["report"] = {
        "applied_version": version, "status": status, "declined_version": declined,
        "reason": _clean(given.get("reason"), 300, "reason"), "mode": mode,
        "payment": given.get("payment") if given.get("payment") in PAYMENTS else None,
        "frequency": given.get("frequency") if given.get("frequency") in FREQUENCIES else None,
        "authorized": _flag(given.get("authorized")), "paused": _flag(given.get("paused")),
        "spent_today_eur": _money(given.get("spent_today_eur")), "cap_today_eur": _money(given.get("cap_today_eur")),
        "spent_month_eur": _money(given.get("spent_month_eur")),
        "monthly_limit_eur": _money(given.get("monthly_limit_eur")),
        "at": _now(), "by": str(app or "")[:120]}
    return json.dumps({"requested_version": asked})


# --- the page --------------------------------------------------------------------------------------------------------

def _date(at: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(str(at)).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return str(at or "")[:16]


def _parse_number(text: str):
    text = str(text or "").strip().replace(",", ".")
    if not text:
        return 0
    try:
        value = float(text)
    except ValueError:
        return float("nan")
    return int(value) if value.is_integer() else value


def _parse_int(text: str):
    value = _parse_number(text)
    return value if type(value) is int else -1


def card_of(route: dict) -> str:
    """Which card of the page a route is (remote_credits.CREDITS["models"]), or "custom"."""
    for name, card in credits.CREDITS["models"].items():
        if route.get("provider") == card["provider"] and route.get("model") == card["model"]:
            return name
    return "custom"


def _limits(get) -> dict:
    found = {"max_input_chars": _parse_int(get("max_input_chars", str(DEFAULT_ROUTE["max_input_chars"]))),
             "max_output": _parse_int(get("max_output", str(DEFAULT_ROUTE["max_output"])))}
    if get("timeout"):
        found["timeout"] = _parse_int(get("timeout"))
    if get("reasoning_effort"):
        found["reasoning_effort"] = get("reasoning_effort")
    return found


def _from_cards(get) -> dict:
    """The form with cards: each role's card, or «custom» with its own fields under «Ajustes avanzados». Where it
    works and how it is paid follow from the routes: all in the PC is local and free; any price, spending."""
    limits, routes = _limits(get), {}
    for role in ROLES:
        choice = get(f"{role}_choice") if role != "baseline" else (
            get("observer_choice") if get("baseline_choice") == "observer" else "custom")
        if choice in credits.CREDITS["models"]:
            card = credits.CREDITS["models"][choice]
            route = {"provider": card["provider"], "model": card["model"], "price_in": card["price_in"],
                     "price_out": card["price_out"]}
        else:
            source = "observer" if role == "baseline" and get("baseline_choice") == "observer" else role
            route = {"provider": get(f"{source}_provider"), "model": get(f"{source}_model"),
                     "price_in": _parse_number(get(f"{source}_price_in")),
                     "price_out": _parse_number(get(f"{source}_price_out"))}
        routes[role] = [{**route, **limits}]
    here = {CATALOG.get(r[0]["provider"], ("", None))[1] for r in routes.values()}
    mode = "local" if here == {True} else "cloud" if here == {False} else "hybrid"
    priced = any(isinstance(r[0][key], (int, float)) and r[0][key] != 0 for r in routes.values()
                 for key in ("price_in", "price_out"))
    payment = "byok" if priced else "free"
    policy = {"mode": mode, "payment": payment,
              "monthly_limit_eur": _parse_number(get("monthly_limit_eur")) if payment == "byok" else 0,
              "frequency": get("frequency"), "fallback": False, "routes": routes}
    if get("frequency") == "night":
        policy["night_hours"] = [_parse_int(get("night_from", "4")), _parse_int(get("night_until", "8"))]
    return policy


def from_form(form) -> Optional[dict]:
    """The policy the page's form describes (validate() still decides), or None to go back to the usual setup. The
    form with cards carries a choice per role; the older form (one model and per-role overrides) is still read."""
    get = lambda name, default="": str(form.get(name, default) or "").strip()  # noqa: E731
    if get("what") == "legacy":
        return None
    if get("supervisor_choice"):
        return _from_cards(get)
    common = {"provider": get("provider"), "model": get("model"), "price_in": _parse_number(get("price_in")),
              "price_out": _parse_number(get("price_out")), "max_input_chars": _parse_int(get("max_input_chars")),
              "max_output": _parse_int(get("max_output"))}
    if get("timeout"):
        common["timeout"] = _parse_int(get("timeout"))
    if get("reasoning_effort"):
        common["reasoning_effort"] = get("reasoning_effort")
    routes = {}
    for role in ROLES:
        route = dict(common)
        if get(f"{role}_provider"):
            route.update(provider=get(f"{role}_provider"), model=get(f"{role}_model"),
                         price_in=_parse_number(get(f"{role}_price_in")),
                         price_out=_parse_number(get(f"{role}_price_out")))
        routes[role] = [route]
    policy = {"mode": get("mode"), "payment": get("payment"), "monthly_limit_eur": _parse_number(
        get("monthly_limit_eur")), "frequency": get("frequency"), "fallback": False, "routes": routes}
    if get("frequency") == "night":
        policy["night_hours"] = [_parse_int(get("night_from", "4")), _parse_int(get("night_until", "8"))]
    return policy


def _options(chosen: str, items) -> str:
    e = html.escape
    return "".join(f'<option value="{e(value)}"{" selected" if value == chosen else ""}>{e(label)}</option>'
                   for value, label in items)


def _quiet_since(told: Optional[dict], now: Optional[datetime] = None) -> Optional[str]:
    """When the PC last told the page how it stands, if that is over INACTIVE_HOURS ago: it reports on every hourly
    tick, paused or not, so a silence that long means the engine is not running (the PC off, asleep or offline)."""
    try:
        at = datetime.fromisoformat(str((told or {}).get("at")))
    except ValueError:
        return None
    at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    if (now or datetime.now(timezone.utc)) - at > timedelta(hours=INACTIVE_HOURS):
        return told["at"]
    return None


def _status(t: dict, data: dict, now: Optional[datetime] = None) -> str:
    e = html.escape
    found = state(data)
    asked, told = found["requested"], found["report"]
    lines = []
    if not told:
        lines.append(t["profile_no_report"])
    else:
        if told["status"] == "declined" and told["declined_version"]:
            lines.append(t["profile_declined"].format(version=told["declined_version"], reason=told["reason"] or "—"))
        if told["applied_version"]:
            lines.append(t["profile_applied"].format(version=told["applied_version"], at=_date(told["at"])))
        else:
            lines.append(t["profile_applied_local"])
        if told["mode"] == "legacy":
            lines.append(t["profile_legacy_used"])
        else:
            lines.append(f'{t["profile_mode"]}: {t["profile_modes"][told["mode"]]}' + (
                f' · {t["profile_payments"][told["payment"]]}' if told["payment"] else ""))
        lines.append(t["profile_authorized"][told["authorized"]])
        lines.append(t["profile_paused"][told["paused"]])
        limit = t["profile_spent_limit"].format(limit=f'{told["monthly_limit_eur"]:.2f}') \
            if told["monthly_limit_eur"] else ""
        lines.append(t["profile_spent"].format(today=f'{told["spent_today_eur"]:.3f}', cap=f'{told["cap_today_eur"]:.2f}',
                                               month=f'{told["spent_month_eur"]:.3f}', limit=limit))
        lines.append(t["profile_reported"].format(at=_date(told["at"]), by=told["by"] or "—"))
    waiting = asked and (not told or (told["applied_version"] or 0) < asked["version"]) and not (
        told and told["status"] == "declined" and told["declined_version"] == asked["version"])
    pc = "".join(f"<p class=\"meta\">{e(line)}</p>" for line in lines)
    quiet = _quiet_since(told, now) if told else None
    if quiet:
        pc = f'<p class="error" role="status">{e(t["profile_inactive"].format(at=_date(quiet)))}</p>' + pc
    if waiting:
        pc += f'<p class="ok" role="status">{e(t["profile_waiting"].format(version=asked["version"]))}</p>'
    if not asked:
        mine = f'<p class="meta">{e(t["profile_none_asked"])}</p>'
    else:
        mine = f'<p class="meta">{e(t["profile_version"].format(version=asked["version"], at=_date(asked["at"])))}</p>'
        if asked["policy"] is None:
            mine += f'<p class="meta">{e(t["profile_legacy_asked"])}</p>'
        else:
            policy = asked["policy"]
            named = lambda route: (t["profile_cards"][card_of(route)][0] if card_of(route) != "custom"  # noqa: E731
                                   else f'{CATALOG[route["provider"]][0]} · {route["model"]}')
            roles = list(credits.ENGINE) + (["baseline"] if policy["routes"]["baseline"] != policy["routes"][
                "observer"] else [])
            models = " · ".join(f'{t["profile_roles"][role]}: {named(policy["routes"][role][0])}' for role in roles)
            mine += (f'<p class="meta">{e(t["profile_modes"][policy["mode"]])} · '
                     f'{e(t["profile_payments"][policy["payment"]])} · '
                     f'{e(t["profile_frequencies"][policy["frequency"]])}</p>'
                     f'<p class="meta">{e(models)}</p>')
    return (f'<div class="memo"><div><h3>{t["profile_pc"]}</h3>{pc}</div></div>'
            f'<div class="memo"><div><h3>{t["profile_asked"]}</h3>{mine}</div></div>')


def _route_fields(t: dict, prefix: str, route: dict) -> str:
    e = html.escape
    providers = [(key, label) for key, (label, _) in CATALOG.items()]
    name = lambda field: f"{prefix}{field}"  # noqa: E731
    chosen = route.get("provider", "") if route else ""
    value = lambda field: e(str(route.get(field, ""))) if route else ""  # noqa: E731
    return (f'<div class="eng-fields"><label for="{name("provider")}">{t["profile_provider"]}</label>'
            f'<select id="{name("provider")}" name="{name("provider")}">{_options(chosen, providers)}</select>'
            f'<label for="{name("model")}">{t["profile_model"]}</label>'
            f'<input id="{name("model")}" name="{name("model")}" value="{value("model")}" maxlength="200">'
            f'<label for="{name("price_in")}">{t["profile_price_in"]}</label>'
            f'<input id="{name("price_in")}" name="{name("price_in")}" inputmode="decimal" value="{value("price_in")}">'
            f'<label for="{name("price_out")}">{t["profile_price_out"]}</label>'
            f'<input id="{name("price_out")}" name="{name("price_out")}" inputmode="decimal" '
            f'value="{value("price_out")}"></div>')


# --- the calculator's words: the page's script (SCRIPT) writes the same ones as the answer changes --------------------

_SCRIPT_TEXT = ("profile_cards", "profile_free", "profile_each", "profile_uses", "profile_days", "profile_lasts",
                "profile_lasts_none", "profile_all_free", "profile_per_day", "profile_top", "profile_tip",
                "profile_tip_local", "profile_tip_free", "profile_study", "profile_roles", "profile_who",
                "profile_worker", "profile_unlimited", "profile_limit_hint", "profile_limit_use")


def _days(t: dict, n: int, lang: str) -> str:
    return f'{credits.count(n, lang)} {t["profile_days"][0 if n == 1 else 1]}'


def _who(t: dict, choice: str, rows: List[int]) -> str:
    if choice.startswith("worker"):
        return t["profile_who"]["worker"].format(n=rows[int(choice[6:])] + 1)
    return t["profile_who"][choice]


def _use(key: str) -> str:
    return "worker" if key.startswith("worker") else key


def _price_each(t: dict, micro: int, use: str, lang: str) -> str:
    return t["profile_free"] if micro == 0 else t["profile_each"].format(price=credits.eur(micro, lang),
                                                                          use=t["profile_uses"][use][0])


def sentences(t: dict, q: dict, rows: List[int], lang: str) -> dict:
    """The calculator's sentences for an answer of remote_credits.quote(). rows says which worker of the page each
    quoted worker is (the page leaves out the ones with no tasks)."""
    balance = credits.eur(q["balance"], lang)
    if q["daily"] == 0:
        lasts, per_day = t["profile_all_free"], ""
    else:
        lasts = (t["profile_lasts"].format(balance=balance, days=_days(t, q["days"], lang)) if q["days"]
                 else t["profile_lasts_none"].format(balance=balance))
        per_day = t["profile_per_day"].format(daily=credits.eur(q["daily"], lang),
                                              monthly=credits.eur(q["monthly"], lang))
    top = tip = ""
    if q["top"]:
        top = t["profile_top"].format(who=_who(t, q["top"]["choice"], rows),
                                      model=t["profile_cards"][q["top"]["model"]][0], share=q["top"]["share"])
    if q["tip"]:
        who = _who(t, q["tip"]["choice"], rows)
        if q["tip"]["days"] is None:
            tip = t["profile_tip_free"].format(who=who)
        elif q["tip"]["model"] == "local":
            tip = t["profile_tip_local"].format(who=who, days=_days(t, q["tip"]["days"], lang))
        else:
            tip = t["profile_tip"].format(who=who, model=t["profile_cards"][q["tip"]["model"]][0],
                                          days=_days(t, q["tip"]["days"], lang))
    return {"lasts": lasts, "per_day": per_day, "top": top, "tip": tip}


def table(t: dict, q: dict, rows: List[int], lang: str) -> tuple:
    """The rows of «what each balance gives», and its last row: the days everything lasts with each amount."""
    e = html.escape
    body_rows = []
    for index, line in enumerate(q["lines"]):
        key = line["key"]
        if key == "study":
            who = t["profile_study"]
        elif key.startswith("worker"):
            who = t["profile_worker"].format(n=rows[int(key[6:])] + 1)
        else:
            who = t["profile_roles"][key]
        each = t["profile_free"] if not line["each"] else (
            f'{credits.eur(line["each"], lang)} / {t["profile_uses"][_use(key)][0]}')
        daily = t["profile_free"] if not line["each"] else credits.eur(line["daily"], lang)
        packs = "".join(f'<td>{credits.count(p["uses"][index], lang) if p["uses"][index] is not None else t["profile_unlimited"]}</td>'
                        for p in q["packs"])
        body_rows.append(f'<tr><th scope="row">{e(who)}<small>{e(t["profile_cards"][line["model"]][0])}</small></th>'
                         f'<td>{e(each)}</td><td>{e(daily)}</td>{packs}</tr>')
    days = "".join(f'<td>{e(_days(t, p["days"], lang)) if p["days"] is not None else t["profile_unlimited"]}</td>'
                   for p in q["packs"])
    return "".join(body_rows), f'<tr><th scope="row">{t["profile_all_days"]}</th><td></td><td></td>{days}</tr>'


# --- the page ----------------------------------------------------------------------------------------------------------

def _headline(t: dict, data: dict, now: Optional[datetime] = None) -> tuple:
    """One word for how the engine stands, before the details."""
    found = state(data)
    asked, told = found["requested"], found["report"]
    if not told:
        return "unknown", t["profile_states"]["unknown"]
    if _quiet_since(told, now):
        return "off", t["profile_states"]["off"]
    if asked and told["status"] == "declined" and told["declined_version"] == asked["version"]:
        return "declined", t["profile_states"]["declined"]
    if asked and (told["applied_version"] or 0) < asked["version"]:
        return "waiting", t["profile_states"]["waiting"]
    if told["paused"]:
        return "paused", t["profile_states"]["paused"]
    return "on", t["profile_states"]["on"]


def _stepper(name: str, value: int, low: int, high: int, label: str, t: dict, field_id: str) -> str:
    return (f'<span class="eng-stepper"><button type="button" class="quiet" data-step="-1" data-for="{field_id}" '
            f'aria-label="{t["profile_less"]}" hidden>−</button><input id="{field_id}" name="{name}" type="number" '
            f'min="{low}" max="{high}" value="{value}" inputmode="numeric" aria-label="{html.escape(label)}">'
            f'<button type="button" class="quiet" data-step="1" data-for="{field_id}" aria-label="{t["profile_plus"]}"'
            f' hidden>+</button></span>')


def _cards(t: dict, role: str, picked: str, custom_each: Optional[int], lang: str) -> str:
    e = html.escape
    cards = []
    for name, card in credits.CREDITS["models"].items():
        price = _price_each(t, credits.per_use(role, card["price_in"], card["price_out"]), role, lang)
        title, about = t["profile_cards"][name]
        cards.append(f'<label class="eng-card"><input type="radio" name="{role}_choice" value="{name}"'
                     f'{" checked" if name == picked else ""}><span class="face"><b>{e(title)}</b>'
                     f'<small>{e(about)}</small><em>{e(price)}</em></span></label>')
    title, about = t["profile_cards"]["custom"]
    price = _price_each(t, custom_each, role, lang) if picked == "custom" and custom_each is not None else ""
    other = (f'<label class="eng-alt"><input type="radio" name="{role}_choice" value="custom"'
             f'{" checked" if picked == "custom" else ""}> <b>{e(title)}</b> <small>{e(about)}</small> '
             f'<em id="eng-alt-{role}">{e(price)}</em></label>')
    return (f'<fieldset class="eng-role"><legend><b>{t["profile_roles"][role]}</b> <span>'
            f'{t["profile_role_about"][role]}</span></legend><div class="eng-cards">{"".join(cards)}</div>{other}'
            f'</fieldset>')


def _worker_rows(t: dict, lang: str) -> str:
    e = html.escape
    rows = []
    for index in range(credits.CREDITS["bounds"]["workers"][1]):
        options = "".join(
            f'<option value="{name}"{" selected" if name == "luna" else ""}>{e(t["profile_cards"][name][0])} · '
            f'{e(_price_each(t, credits.per_use("worker", card["price_in"], card["price_out"]), "worker", lang))}'
            f'</option>' for name, card in credits.CREDITS["models"].items())
        label = t["profile_worker"].format(n=index + 1)
        rows.append(f'<div class="eng-worker" id="eng-w{index}"{" hidden" if index else ""}><b>{label}</b>'
                    f'<select name="worker{index}_model" aria-label="{e(label)}">{options}</select>'
                    f'<span class="eng-tasks">{t["profile_tasks"]} '
                    + _stepper(f"worker{index}_tasks", 0, 0, credits.CREDITS["bounds"]["tasks"][1],
                               f'{label}: {t["profile_tasks"]}', t, f"eng-wt{index}")
                    + f'</span><button type="button" class="quiet" data-remove="{index}" hidden>'
                    f'{t["profile_remove"]}</button></div>')
    return "".join(rows)


def _fair(price) -> float:
    """A price the calculator can count: what was typed may be anything when a save was refused."""
    ok = isinstance(price, (int, float)) and not isinstance(price, bool) and math.isfinite(price)
    return price if ok and 0 <= price <= 10000 else 0


def _config_of(policy: dict, routes: dict, picked: dict) -> dict:
    """What the calculator starts with: the saved roles, 20 € and no workers."""
    custom = {role: [_fair(routes[role].get("price_in")), _fair(routes[role].get("price_out"))]
              for role in credits.ENGINE if picked[role] == "custom"}
    return {"models": {role: picked[role] for role in credits.ENGINE}, "custom": custom,
            "frequency": policy["frequency"], "reviews": 4 if policy["frequency"] == "continuous" else 1,
            "workers": [], "balance": 20}


def _script(t: dict, nonce: str) -> str:
    words = {name: t[name] for name in _SCRIPT_TEXT}
    data = json.dumps({"catalog": credits.CREDITS, "lang": t["profile_lang"], "text": words},
                      ensure_ascii=False).replace("</", "<\\/")
    return (f'<script type="application/json" id="eng-data">{data}</script>'
            f'<script nonce="{html.escape(nonce)}">{SCRIPT}</script>')


def body(t: dict, data: dict, csrf: str, hidden_fields: Callable[..., str], *, message: str = "",
         error: str = "", shown: Optional[dict] = None, nonce: Optional[str] = None) -> str:
    """The page: how the engine stands and what is asked; then the form, with a card per role, when it works, the
    workers to plan, the monthly cap and, beside it, what it costs and how long a balance lasts. shown keeps what the
    person typed when a save was refused, so nothing is lost. With a nonce, the page's script comes too."""
    e = html.escape
    lang = t["profile_lang"]
    asked = state(data)["requested"]
    policy = shown or (asked["policy"] if asked and asked["policy"] else DEFAULT_POLICY)
    routes = {role: policy["routes"][role][0] for role in ROLES}
    picked = {role: card_of(routes[role]) for role in ROLES}
    same = routes["baseline"] == routes["observer"] or (picked["baseline"] == picked["observer"] != "custom")
    common = routes["observer"]
    hours = policy.get("night_hours", [4, 8])
    config = _config_of(policy, routes, picked)
    q = credits.quote(config)
    said = sentences(t, q, [], lang)
    rows, foot = table(t, q, [], lang)

    custom_each = {}
    for role in credits.ENGINE:
        custom_each[role] = credits.per_use(role, _fair(routes[role].get("price_in")),
                                            _fair(routes[role].get("price_out"))) if routes[role].get("model") else None
    state_key, state_text = _headline(t, data)
    now = (f'<section class="eng-now"><h2>{t["profile_now"]}</h2><p class="eng-state eng-{state_key}">'
           f'<span aria-hidden="true"></span>{e(state_text)}</p><div class="eng-status">{_status(t, data)}</div>'
           f'</section>')

    when = "".join(
        f'<label class="eng-card"><input type="radio" name="frequency" value="{key}"'
        f'{" checked" if key == policy["frequency"] else ""}><span class="face"><b>{e(title)}</b>'
        f'<small>{e(about)}</small></span></label>' for key, (title, about) in t["profile_when"].items())
    step_when = (
        f'<section class="eng-step"><h2><span>2</span>{t["profile_step_when"]}</h2>'
        f'<div class="eng-cards eng-when">{when}</div>'
        f'<p class="meta eng-night">{t["profile_night"]} <input name="night_from" size="2" value="{hours[0]}" '
        f'aria-label="{t["profile_night"]}"> {t["profile_night_to"]} <input name="night_until" size="2" '
        f'value="{hours[1]}" aria-label="{t["profile_night_to"]}"></p>'
        f'<p class="note eng-night">{t["profile_study_note"]}</p>'
        f'<div class="eng-reviews"><label for="eng-reviews">{t["profile_reviews"]}</label>'
        + _stepper("reviews", config["reviews"], *credits.CREDITS["bounds"]["reviews"], t["profile_reviews"], t,
                   "eng-reviews")
        + f'<p class="note">{t["profile_reviews_note"]}</p></div></section>')

    step_models = (f'<section class="eng-step"><h2><span>1</span>{t["profile_step_models"]}</h2>'
                   f'<p class="note">{t["profile_models_note"]}</p>'
                   + "".join(_cards(t, role, picked[role], custom_each[role], lang) for role in credits.ENGINE)
                   + '</section>')

    step_workers = (f'<section class="eng-step"><h2><span>3</span>{t["profile_step_workers"]}</h2>'
                    f'<p class="note">{t["profile_workers_note"]}</p><div id="eng-workers">{_worker_rows(t, lang)}'
                    f'</div><button type="button" class="quiet" id="eng-add" hidden>{t["profile_add_worker"]}</button>'
                    f'</section>')

    limit = policy["monthly_limit_eur"]
    step_limit = (
        f'<section class="eng-step"><h2><span>4</span>{t["profile_step_limit"]}</h2>'
        f'<div id="eng-limit"{" hidden" if not q["daily"] else ""}><label for="monthly">{t["profile_monthly"]}</label>'
        f'<input id="monthly" name="monthly_limit_eur" inputmode="decimal" value="{e(str(limit))}">'
        f'<p class="note"><span id="eng-limit-hint">{e(t["profile_limit_hint"].format(monthly=credits.eur(q["monthly"], lang)))}'
        f'</span> <button type="button" class="quiet" id="eng-limit-use" hidden>'
        f'{e(t["profile_limit_use"].format(limit=q["limit"]))}</button></p></div>'
        f'<p class="note" id="eng-limit-free"{" hidden" if q["daily"] else ""}>{t["profile_limit_free"]}</p></section>')

    efforts = [("", t["profile_effort_default"])] + [(x, x) for x in EFFORTS if x]
    per_role = "".join(
        f'<fieldset><legend>{t["profile_roles"][role]}</legend>'
        + (f'<label class="meta"><input type="checkbox" name="baseline_choice" value="observer"'
           f'{" checked" if same else ""}> {t["profile_baseline_same"]}</label>' if role == "baseline" else "")
        + _route_fields(t, f"{role}_", routes[role]) + "</fieldset>" for role in ROLES)
    customised = any(picked[role] == "custom" for role in credits.ENGINE) or not same
    advanced = (
        f'<details class="eng-adv" id="eng-adv"{" open" if customised else ""}><summary>{t["profile_advanced"]}'
        f'</summary><p class="note">{t["profile_advanced_note"]}</p>{per_role}'
        f'<fieldset><legend>{t["profile_more"]}</legend>'
        f'<label for="ctx">{t["profile_context"]}</label><input id="ctx" name="max_input_chars" '
        f'value="{e(str(common.get("max_input_chars", "")))}">'
        f'<label for="out">{t["profile_output"]}</label><input id="out" name="max_output" '
        f'value="{e(str(common.get("max_output", "")))}">'
        f'<label for="wait">{t["profile_timeout"]}</label><input id="wait" name="timeout" '
        f'value="{e(str(common.get("timeout", "")))}">'
        f'<label for="effort">{t["profile_effort"]}</label><select id="effort" name="reasoning_effort">'
        f'{_options(common.get("reasoning_effort", ""), efforts)}</select></fieldset>'
        f'<p class="meta">{t["profile_no_fallback"]}</p></details>')

    packs = "".join(
        f'<label class="eng-pack"><input type="radio" name="balance_pack" value="{euros}"'
        f'{" checked" if euros == config["balance"] else ""}><span>{e(credits.eur(euros * 1_000_000, lang))}</span>'
        f'</label>' for euros in credits.CREDITS["packs"])
    result = (
        f'<aside class="eng-result" aria-labelledby="eng-r"><h2 id="eng-r">{t["profile_result"]}</h2>'
        f'<fieldset class="eng-balance"><legend>{t["profile_balance"]}</legend>{packs}'
        f'<label class="eng-pack"><input type="radio" name="balance_pack" value="other"><span>{t["profile_other"]}'
        f'</span></label><input name="balance_other" type="number" min="0" max="{credits.CREDITS["bounds"]["balance"][1]}"'
        f' inputmode="numeric" aria-label="{t["profile_other_label"]}" placeholder="€"></fieldset>'
        f'<div aria-live="polite"><p class="eng-big" id="eng-lasts">{e(said["lasts"])}</p>'
        f'<p class="eng-day" id="eng-day">{e(said["per_day"])}</p>'
        f'<p class="meta" id="eng-top">{e(said["top"])}</p>'
        f'<p class="eng-tip" id="eng-tip"{" hidden" if not said["tip"] else ""}>{e(said["tip"])}</p></div>'
        f'<p class="note">{t["profile_demo"]}</p><p class="note">{t["profile_pause"]}</p></aside>')

    heads = "".join(f'<th scope="col">{e(t["profile_col_pack"].format(euros=euros))}</th>'
                    for euros in credits.CREDITS["packs"])
    pack_table = (
        f'<section class="eng-packs"><h2>{t["profile_packs"]}</h2><p class="note">{t["profile_packs_note"]}</p>'
        f'<div class="eng-scroll"><table><thead><tr><th scope="col">{t["profile_col_role"]}</th>'
        f'<th scope="col">{t["profile_col_each"]}</th><th scope="col">{t["profile_col_day"]}</th>{heads}</tr></thead>'
        f'<tbody id="eng-rows">{rows}</tbody><tfoot id="eng-foot">{foot}</tfoot></table></div></section>')

    bar = (f'<div class="eng-bar" aria-hidden="true"><b id="eng-bar-lasts">{e(said["lasts"])}</b>'
           f'<span id="eng-bar-day">{e(said["per_day"])}</span></div>')
    form = (
        f'<form method="post" action="/memory" id="eng" class="eng">'
        f'{hidden_fields(csrf=csrf, version=str(current_version(data)))}'
        f'<div class="eng-grid"><div class="eng-main">{step_models}{step_when}{step_workers}{step_limit}{advanced}'
        f'<div class="actions"><button type="submit" name="action" value="cognition_profile_save">'
        f'{t["profile_save"]}</button></div></div>{result}</div>{pack_table}{bar}</form>'
        f'<form method="post" action="/memory">{hidden_fields(csrf=csrf, version=str(current_version(data)), what="legacy")}'
        f'<div class="actions"><button class="quiet" type="submit" name="action" value="cognition_profile_save">'
        f'{t["profile_legacy"]}</button></div></form>')
    return "".join([f'<p class="ok" role="status">{e(message)}</p>' if message else "",
                    f'<p class="error" role="alert">{e(error)}</p>' if error else "",
                    f'<p class="note">{t["profile_note"]}</p>', now, form,
                    _script(t, nonce) if nonce else ""])


def error_text(t: dict, refused: Refused) -> str:
    code = str(refused)
    if code == "stale":
        return t["profile_stale"]
    return t["profile_errors"].get(code, t["profile_errors"]["shape"])


# The page's script: reads the form, asks remote_credits' quote() (its copy in CREDITS_JS) and writes the answer with
# the same words as sentences() and table(). It changes nothing on the server: the form is sent as without it.
_UI_JS = r"""
(function () {
  var D = JSON.parse(document.getElementById("eng-data").textContent), C = D.catalog, T = D.text, L = D.lang;
  var form = document.getElementById("eng");
  if (!form) return;
  var els = form.elements, cap = els.monthly_limit_eur, typed = cap ? parseFloat(cap.value) > 0 : true;
  function $(id) { return document.getElementById(id); }
  function fill(s, v) { return s.replace(/\{(\w+)\}/g, function (all, k) { return k in v ? v[k] : all; }); }
  function value(name) { var x = els[name]; return x ? x.value : ""; }
  function int(name, lo, hi, dflt) {
    var v = parseInt(value(name), 10);
    if (isNaN(v)) v = dflt;
    return Math.min(hi, Math.max(lo, v));
  }
  function price(name) {
    var v = parseFloat(String(value(name)).replace(",", "."));
    return isFinite(v) && v >= 0 && v <= 10000 ? v : 0;
  }
  function days(n) { return count(n, L) + " " + T.profile_days[n === 1 ? 0 : 1]; }
  function each(micro, use) {
    return micro === 0 ? T.profile_free : fill(T.profile_each, {price: eur(micro, L), use: T.profile_uses[use][0]});
  }
  function name(model) { return T.profile_cards[model][0]; }
  function read() {
    var cfg = {models: {}, custom: {}, frequency: value("frequency") || "daily",
               reviews: int("reviews", C.bounds.reviews[0], C.bounds.reviews[1], 1), workers: [], balance: 0};
    var rows = [];
    ENGINE.forEach(function (r) {
      var m = value(r + "_choice") || "local";
      cfg.models[r] = m;
      if (m === "custom") cfg.custom[r] = [price(r + "_price_in"), price(r + "_price_out")];
    });
    for (var i = 0; i < C.bounds.workers[1]; i++) {
      var row = $("eng-w" + i), tasks = int("worker" + i + "_tasks", 0, C.bounds.tasks[1], 0);
      if (row && !row.hidden && tasks > 0) {
        cfg.workers.push({model: value("worker" + i + "_model"), tasks: tasks});
        rows.push(i);
      }
    }
    var pack = value("balance_pack");
    cfg.balance = pack === "other" ? int("balance_other", 0, C.bounds.balance[1], 0) : (parseInt(pack, 10) || 0);
    return [cfg, rows];
  }
  function who(choice, rows) {
    return choice.indexOf("worker") === 0 ? fill(T.profile_who.worker, {n: rows[parseInt(choice.slice(6), 10)] + 1})
      : T.profile_who[choice];
  }
  function say(q, rows) {
    var balance = eur(q.balance, L), out = {lasts: "", per_day: "", top: "", tip: ""};
    if (q.daily === 0) out.lasts = T.profile_all_free;
    else {
      out.lasts = q.days ? fill(T.profile_lasts, {balance: balance, days: days(q.days)})
        : fill(T.profile_lasts_none, {balance: balance});
      out.per_day = fill(T.profile_per_day, {daily: eur(q.daily, L), monthly: eur(q.monthly, L)});
    }
    if (q.top) out.top = fill(T.profile_top, {who: who(q.top.choice, rows), model: name(q.top.model),
                                              share: q.top.share});
    if (q.tip) {
      var w = who(q.tip.choice, rows);
      if (q.tip.days === null) out.tip = fill(T.profile_tip_free, {who: w});
      else if (q.tip.model === "local") out.tip = fill(T.profile_tip_local, {who: w, days: days(q.tip.days)});
      else out.tip = fill(T.profile_tip, {who: w, model: name(q.tip.model), days: days(q.tip.days)});
    }
    return out;
  }
  function text(id, s) { var el = $(id); if (el) el.textContent = s; }
  function td(s) { var c = document.createElement("td"); c.textContent = s; return c; }
  function table(q, rows) {
    var body = $("eng-rows"), cells = $("eng-foot").querySelectorAll("td");
    body.textContent = "";
    q.lines.forEach(function (line, index) {
      var key = line.key, worker = key.indexOf("worker") === 0, tr = document.createElement("tr");
      var th = document.createElement("th"), small = document.createElement("small");
      th.scope = "row";
      th.textContent = key === "study" ? T.profile_study
        : worker ? fill(T.profile_worker, {n: rows[parseInt(key.slice(6), 10)] + 1}) : T.profile_roles[key];
      small.textContent = name(line.model);
      th.appendChild(small);
      tr.appendChild(th);
      tr.appendChild(td(line.each ? eur(line.each, L) + " / " + T.profile_uses[worker ? "worker" : key][0]
        : T.profile_free));
      tr.appendChild(td(line.each ? eur(line.daily, L) : T.profile_free));
      q.packs.forEach(function (p) {
        tr.appendChild(td(p.uses[index] === null ? T.profile_unlimited : count(p.uses[index], L)));
      });
      body.appendChild(tr);
    });
    q.packs.forEach(function (p, i) {
      cells[2 + i].textContent = p.days === null ? T.profile_unlimited : days(p.days);
    });
  }
  function update() {
    var read_ = read(), cfg = read_[0], rows = read_[1], q = quote(C, cfg), s = say(q, rows);
    text("eng-lasts", s.lasts); text("eng-day", s.per_day); text("eng-top", s.top); text("eng-tip", s.tip);
    $("eng-tip").hidden = !s.tip;
    text("eng-bar-lasts", s.lasts); text("eng-bar-day", s.per_day);
    table(q, rows);
    ENGINE.forEach(function (r) {
      var em = $("eng-alt-" + r);
      if (em) em.textContent = cfg.models[r] === "custom" && value(r + "_model")
        ? each(perUse(C, r, price(r + "_price_in"), price(r + "_price_out")), r) : "";
    });
    var f = cfg.frequency;
    Array.prototype.forEach.call(form.querySelectorAll(".eng-night"), function (el) { el.hidden = f !== "night"; });
    form.querySelector(".eng-reviews").hidden = f !== "continuous";
    $("eng-add").hidden = form.querySelectorAll(".eng-worker[hidden]").length === 0;
    // The cap is the engine's: the workers are only planned here.
    var engine = quote(C, {models: cfg.models, custom: cfg.custom, frequency: f, reviews: cfg.reviews, workers: [],
                           balance: cfg.balance});
    $("eng-limit").hidden = !engine.daily;
    $("eng-limit-free").hidden = !!engine.daily;
    text("eng-limit-hint", fill(T.profile_limit_hint, {monthly: eur(engine.monthly, L)}));
    var use = $("eng-limit-use");
    use.textContent = fill(T.profile_limit_use, {limit: engine.limit});
    use.hidden = !engine.daily;
    use.setAttribute("data-limit", engine.limit);
    if (cap && !typed) cap.value = engine.daily ? engine.limit : 0;
  }
  form.addEventListener("input", function (ev) {
    var n = ev.target.name;
    if (n === "monthly_limit_eur") typed = true;
    if (n === "balance_other") { var other = form.querySelector('input[name="balance_pack"][value="other"]');
                                 if (other) other.checked = true; }
    update();
  });
  form.addEventListener("change", function (ev) {
    if (/_choice$/.test(ev.target.name || "") && ev.target.value === "custom") $("eng-adv").open = true;
    update();
  });
  form.addEventListener("click", function (ev) {
    var b = ev.target.closest ? ev.target.closest("button") : null;
    if (!b || b.type !== "button") return;
    if (b.getAttribute("data-step")) {
      var input = $(b.getAttribute("data-for")), v = parseInt(input.value, 10) || 0;
      input.value = Math.min(+input.max, Math.max(+input.min, v + parseInt(b.getAttribute("data-step"), 10)));
    } else if (b.hasAttribute("data-remove")) {
      var at = b.getAttribute("data-remove");
      $("eng-w" + at).hidden = true;
      $("eng-wt" + at).value = 0;
    } else if (b.id === "eng-add") {
      var next = form.querySelector(".eng-worker[hidden]");
      if (next) { next.hidden = false; var tasks = next.querySelector('input[type="number"]');
                  if (tasks && !(+tasks.value)) tasks.value = 1; }
    } else if (b.id === "eng-limit-use") {
      cap.value = b.getAttribute("data-limit");
      typed = true;
    }
    update();
  });
  Array.prototype.forEach.call(form.querySelectorAll("[data-step], [data-remove]"), function (b) { b.hidden = false; });
  update();
})();
"""

SCRIPT = credits.CREDITS_JS + _UI_JS


def csp(base: str, nonce: str) -> str:
    """The portal's policy, plus this page's own script."""
    return f"{base}; script-src 'nonce-{nonce}'"


STYLE = """
.eng [hidden] { display: none !important; }
.eng-now { margin: 1.1rem 0 .4rem; }
.eng-now h2, .eng-step h2, .eng-result h2, .eng-packs h2 { margin: 0 0 .6rem; font-size: 1.15rem; color: #fff; }
.eng-state { display: inline-flex; align-items: center; gap: .6rem; margin: 0 0 .3rem; padding: .4rem .95rem;
  font-weight: 700; color: #fff; background: rgba(8, 20, 48, .6); border: 1px solid var(--line); border-radius: 99rem; }
.eng-state span { width: .7rem; height: .7rem; border-radius: 50%; background: #94a3b8; }
.eng-on span { background: #5ef2c3; box-shadow: 0 0 .6rem #5ef2c3; }
.eng-off span, .eng-declined span { background: var(--bad); box-shadow: 0 0 .6rem var(--bad); }
.eng-waiting span, .eng-paused span { background: #fbbf24; box-shadow: 0 0 .6rem #fbbf24; }
.eng-status { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0 1.5rem; }
.eng-grid { display: grid; grid-template-columns: minmax(0, 1fr) 19.5rem; gap: 1.6rem; align-items: start; }
.eng-step { padding: 1.1rem 0; border-top: 1px solid var(--line); }
.eng-step h2 { display: flex; align-items: center; gap: .6rem; }
.eng-step h2 span { display: inline-grid; place-items: center; flex: none; width: 1.75rem; height: 1.75rem;
  font-size: .9rem; color: #071022; background: linear-gradient(90deg, var(--accent), var(--accent-2));
  border-radius: 50%; }
.eng-role { margin: 1rem 0 0; padding: 0; border: 0; min-width: 0; }
.eng-role legend { padding: 0; margin: 0 0 .45rem; }
.eng-role legend span { color: var(--soft); font-size: .88rem; }
.eng-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(8.4rem, 1fr)); gap: .55rem; }
.eng-when { grid-template-columns: repeat(auto-fill, minmax(11rem, 1fr)); }
.eng-card { position: relative; display: block; margin: 0; font-weight: 400; cursor: pointer; }
.eng-card input { position: absolute; top: .5rem; left: .5rem; opacity: 0; width: 1px; height: 1px; margin: 0; }
.eng-card .face { display: flex; flex-direction: column; gap: .12rem; height: 100%; padding: .65rem .75rem;
  background: rgba(10, 20, 46, .55); border: 1px solid var(--line); border-radius: .8rem;
  transition: border-color .12s, background .12s; }
.eng-card .face b { color: #fff; }
.eng-card .face small { color: var(--soft); font-size: .8rem; line-height: 1.3; }
.eng-card .face em { margin-top: auto; padding-top: .35rem; font-style: normal; font-size: .85rem; font-weight: 600;
  color: var(--accent); }
.eng-card:hover .face { border-color: rgba(103, 232, 249, .6); }
.eng-card input:checked + .face { background: rgba(40, 90, 150, .45); border-color: var(--accent);
  box-shadow: 0 0 0 1px var(--accent), 0 0 1rem rgba(103, 232, 249, .22); }
.eng-card input:focus-visible + .face { outline: 2px solid var(--accent); outline-offset: 2px; }
.eng-alt { display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .45rem; margin: .5rem 0 0;
  font-weight: 400; font-size: .88rem; color: var(--soft); cursor: pointer; }
.eng-alt input { margin: 0; accent-color: var(--accent); }
.eng-alt b { color: var(--ink); font-weight: 600; }
.eng-alt em { font-style: normal; font-weight: 600; color: var(--accent); }
.eng-night, .eng-reviews { margin-top: .8rem; }
.eng-reviews label { display: inline; margin: 0 .6rem 0 0; }
.eng input:not([type]), .eng input[type=number], .eng select { padding: .4rem .55rem; font: inherit; color: inherit;
  background: rgba(10, 20, 46, .55); border: 1px solid var(--line); border-radius: 8px; }
.eng select option { color: var(--ink); background: #101634; }
.eng-night input { width: 3.2rem; text-align: center; }
.eng-stepper { display: inline-flex; align-items: center; gap: .3rem; }
.eng-stepper input { width: 4.2rem; text-align: center; }
.eng-stepper button { width: 2.2rem; height: 2.2rem; padding: 0; font-size: 1.2rem; line-height: 1; }
.eng-worker { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1rem; padding: .55rem 0; }
.eng-worker > b { min-width: 4.8rem; color: #fff; }
.eng-tasks { display: inline-flex; align-items: center; gap: .5rem; color: var(--soft); font-size: .9rem; }
#monthly { width: 10rem; }
.eng-result { position: sticky; top: 1rem; padding: 1.1rem 1.2rem; background: rgba(8, 18, 44, .75);
  border: 1px solid rgba(103, 232, 249, .45); border-radius: 1.1rem; box-shadow: 0 0 1.4rem rgba(103, 232, 249, .12); }
.eng-balance { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; margin: 0 0 .7rem; padding: 0;
  border: 0; }
.eng-balance legend { width: 100%; margin: 0 0 .4rem; padding: 0; color: var(--soft); font-size: .88rem; }
.eng-balance input[type=number] { width: 5.5rem; }
.eng-pack { position: relative; margin: 0; font-weight: 600; cursor: pointer; }
.eng-pack input { position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; }
.eng-pack span { display: inline-block; padding: .32rem .75rem; border: 1px solid var(--line); border-radius: 99rem; }
.eng-pack input:checked + span { color: #071022; background: var(--accent); border-color: var(--accent); }
.eng-pack input:focus-visible + span { outline: 2px solid var(--accent); outline-offset: 2px; }
.eng-big { margin: .5rem 0 .25rem; font-size: 1.4rem; font-weight: 700; line-height: 1.25; color: #fff; }
.eng-day { margin: 0 0 .5rem; font-weight: 600; color: var(--accent); }
.eng-tip { margin: .6rem 0; padding: .55rem .7rem; font-size: .9rem; color: #ece3ff; background: rgba(124, 92, 246, .18);
  border: 1px solid rgba(167, 139, 250, .45); border-radius: .7rem; }
.eng-packs { margin-top: 1.4rem; padding-top: 1.1rem; border-top: 1px solid var(--line); }
.eng-scroll { overflow-x: auto; }
.eng-packs table { width: 100%; margin-top: .6rem; border-collapse: collapse; font-size: .92rem; }
.eng-packs th, .eng-packs td { padding: .5rem .6rem; text-align: right; white-space: nowrap;
  border-bottom: 1px solid var(--line); }
.eng-packs th[scope=row], .eng-packs thead th:first-child { text-align: left; }
.eng-packs thead th { color: var(--soft); font-weight: 600; }
.eng-packs th small { display: block; color: var(--soft); font-size: .8rem; font-weight: 400; }
.eng-packs tfoot th, .eng-packs tfoot td { color: #fff; font-weight: 700; border-bottom: 0; }
.eng-adv fieldset { margin: .8rem 0 0; padding: .6rem .9rem .9rem; border: 1px solid var(--line); border-radius: .8rem; }
.eng-adv input:not([type]), .eng-adv select { width: 100%; }
.eng-adv label.meta { display: flex; gap: .5rem; align-items: center; font-weight: 400; }
.eng-bar { display: none; }
@media (max-width: 62rem) {
  .eng-grid, .eng-status { grid-template-columns: minmax(0, 1fr); }
  .eng-result { position: static; }
  .eng-bar { display: flex; flex-direction: column; position: sticky; bottom: 0; z-index: 5; margin: 1rem -1.5rem -1.5rem;
    padding: .7rem 1.2rem; background: rgba(6, 14, 36, .96); border-top: 1px solid var(--accent); }
  .eng-bar span { color: var(--accent); font-size: .9rem; }
}
@media (prefers-reduced-motion: reduce) { .eng-card .face { transition: none; } }
"""
