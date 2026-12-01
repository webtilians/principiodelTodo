"""Memberships: what each plan brings, what the brain costs, and a configurator to try it before anyone pays.

The page follows the order Enrique asked for on 01/12/2026: the personal plans first (Free, Plus and Pro), then a basic
Teams for small companies, then a configurator and, last, worked examples with their prices. It says plainly that the
price depends on how capable the person wants their brain to be, and that they choose it.

Every price comes from CATALOG, kept here on the server, versioned and in whole cents. quote() is the authority. The
page's one script carries a copy of the same arithmetic (QUOTE_JS) only so the figures change as the person types; a
test runs both on the same configurations and keeps them equal. What a browser computes is never what anyone is
charged: a future checkout must validate its input and call quote() again.

Nothing can be bought here. CATALOG is a demo until billing exists: Free 0 €, Plus 9 € and Pro 30 € a month were
decided; every other price, limit and estimate is a proposal to validate. Each bill keeps three parts apart: the fixed
fee, the managed consumption up to a maximum the person sets, and what they pay outside INFINITO (their PC, their API
provider). No form here asks for a key, and the page runs one script, allowed by its hash."""
import base64
import copy
import hashlib
import html
import json

from . import remote_home
from .remote_portal import _LOGO

REPO = "https://github.com/webtilians/principiodelTodo"

PERSONAL = ("free", "plus", "pro")  # in order: a preset never moves someone to a smaller plan
ROLES = ("observer", "investigator", "supervisor")
WHERE = ("local", "api", "cloud", "hybrid")
PROFILES = ("basic", "balanced", "advanced", "custom")
TIERS = ("basic", "balanced", "advanced")
FREQUENCIES = ("manual", "weekly", "daily", "events")
CONTEXTS = ("small", "medium", "large")

# Prices in cents. "status": "demo" means it is shown as an example and nothing can be contracted with it; a catalog
# becomes "live" only when billing exists and Enrique has approved its prices, limits and margin.
CATALOG = {
    "version": "2026-12-01-demo1",
    "status": "demo",
    "currency": "EUR",
    "effective_at": "2026-12-01",
    # The three prices Enrique decided on 01/12/2026. Everything else here is a proposal still to validate.
    "decided": ["free", "plus", "pro"],
    # Managed inference (the brain and the workers in INFINITO's cloud) is not running yet: "soon" until it is.
    "managed": "soon",
    "roles": list(ROLES),
    "plans": {
        "free": {"segment": "personal", "price": 0, "tax": "included", "members_included": 1, "member_price": 0,
                 "memories_month": 500, "storage_mb": 100, "queries_day": 100, "devices": 2, "departments": 0,
                 "sync": "basic", "brain": "basic", "where": ["local", "api", "hybrid"], "profiles": ["basic"],
                 "tiers": ["basic"], "frequencies": ["manual", "weekly"], "workers": "none", "availability": "now"},
        "plus": {"segment": "personal", "price": 900, "tax": "included", "members_included": 1, "member_price": 0,
                 "memories_month": 10000, "storage_mb": 2000, "queries_day": 500, "devices": 5, "departments": 0,
                 "sync": "auto", "brain": "programmable", "where": list(WHERE),
                 "profiles": ["basic", "balanced", "custom"], "tiers": ["basic", "balanced"],
                 "frequencies": list(FREQUENCIES), "workers": "usage", "availability": "soon"},
        "pro": {"segment": "personal", "price": 3000, "tax": "included", "members_included": 1, "member_price": 0,
                "memories_month": 50000, "storage_mb": 10000, "queries_day": 2000, "devices": 15, "departments": 0,
                "sync": "auto", "brain": "advanced", "where": list(WHERE), "profiles": list(PROFILES),
                "tiers": list(TIERS), "frequencies": list(FREQUENCIES), "workers": "orchestration",
                "availability": "soon"},
        "teams": {"segment": "business", "price": 4900, "tax": "excluded", "members_included": 3, "member_price": 1200,
                  "memories_month": 20000, "storage_mb": 5000, "queries_day": 1500, "devices": 10, "departments": 3,
                  "sync": "auto", "brain": "company", "where": list(WHERE), "profiles": list(PROFILES),
                  "tiers": list(TIERS), "frequencies": list(FREQUENCIES), "workers": "orchestration",
                  "availability": "soon"},
    },
    # The dossier's company example counts 150 € of dedicated infrastructure. Multimedia and other extras have no
    # price yet: they are listed as apart, never added.
    "addons": {"infrastructure": {"segment": "business", "price": 15000}},
    # Estimates, not prices, to validate before anyone sells with them. What one role costs in one cycle of the brain
    # in INFINITO's cloud, with a medium context: "advanced" follows the supervisor of the first review the cognitive
    # engine ran for real (11/11/2026, about 0.44 €), "basic" the other roles of that review, "balanced" sits between.
    "model_rates": {"basic": 2, "balanced": 10, "advanced": 45},
    "context_factor": {"small": 50, "medium": 100, "large": 200},  # percent of the medium context's cost
    "execution_rates": {"basic": 2, "balanced": 5, "advanced": 15},  # cents per minute of a worker: an assumption
    "cycles": {"weekly": 5, "daily": 31},  # the most a calendar month can hold
    "bounds": {"members": [1, 1000], "devices": [1, 100], "max_cycles": [1, 1000], "concurrency": [1, 8],
               "tasks": [0, 10000], "minutes": [1, 480], "workers_concurrency": [1, 20],
               "budget_brain": [0, 100000], "budget_workers": [0, 100000], "budget_daily": [0, 10000]},
}


def _brain(where: str, profile: str, frequency: str, max_cycles: int, concurrency: int = 1) -> dict:
    return {"where": where, "roles": {role: "local" for role in ROLES}, "profile": profile,
            "tiers": {role: "basic" for role in ROLES}, "frequency": frequency, "context": "medium",
            "max_cycles": max_cycles, "concurrency": concurrency}


def _workers(on: bool = False, tier: str = "basic", tasks: int = 0, minutes: int = 15, concurrency: int = 1) -> dict:
    return {"on": on, "tier": tier, "tasks": tasks, "minutes": minutes, "concurrency": concurrency}


def _budget(brain: int = 0, workers: int = 0, daily: int = 0) -> dict:
    return {"brain": brain, "workers": workers, "daily": daily}  # whole euros, as the person types them


def _config(plan: str, brain: dict, workers: dict = None, budget: dict = None, members: int = 1, devices: int = 2,
            infrastructure: bool = False) -> dict:
    return copy.deepcopy({"plan": plan, "members": members, "devices": devices, "infrastructure": infrastructure,
                          "brain": brain, "workers": workers or _workers(), "budget": budget or _budget()})


# The three starting points of the configurator. Each replaces the brain, the workers and the budget, and moves a
# personal plan up to the smallest one that allows it; members, devices and extras stay as they were.
PRESETS = {
    "memory": {"min_plan": "free",
               "personal": {"brain": _brain("local", "basic", "manual", 4), "workers": _workers(), "budget": _budget()},
               "business": {"brain": _brain("local", "basic", "weekly", 5), "workers": _workers(), "budget": _budget()}},
    "active": {"min_plan": "plus",
               "personal": {"brain": _brain("cloud", "balanced", "daily", 31), "workers": _workers(),
                            "budget": _budget(15)},
               "business": {"brain": _brain("cloud", "balanced", "daily", 31), "workers": _workers(),
                            "budget": _budget(150)}},
    "autonomous": {"min_plan": "pro",
                   "personal": {"brain": _brain("cloud", "advanced", "daily", 31, 2),
                                "workers": _workers(True, "balanced", 20, 15), "budget": _budget(45, 60)},
                   "business": {"brain": _brain("cloud", "advanced", "daily", 31, 2),
                                "workers": _workers(True, "balanced", 300, 30, 4), "budget": _budget(300, 900)}},
}

# What the configurator opens with: Plus with an active brain, the dossier's third example.
DEFAULT = _config("plus", **PRESETS["active"]["personal"])

# The seven examples of the dossier, in its order. Their maxima are 0, 9 (plus what is paid outside), 24, 135, 49,
# 259 and 1,603 euros a month; a test checks each.
EXAMPLES = (
    ("free", _config("free", **PRESETS["memory"]["personal"])),
    ("plus_own", _config("plus", _brain("api", "balanced", "daily", 31), devices=3)),
    ("plus_active", _config("plus", **PRESETS["active"]["personal"], devices=3)),
    ("pro_autonomous", _config("pro", **PRESETS["autonomous"]["personal"], devices=5)),
    ("teams_3", _config("teams", **PRESETS["memory"]["business"], members=3, devices=5)),
    ("teams_8", _config("teams", **PRESETS["active"]["business"], members=8, devices=8)),
    ("teams_20", _config("teams", **PRESETS["autonomous"]["business"], members=20, devices=10, infrastructure=True)),
)


def quote(config: dict, catalog: dict = CATALOG) -> dict:
    """What a configuration costs a month, in cents: the fixed fee, the managed consumption up to the limits the person
    sets, and the maximum (their sum). Also whether it fits the plan (problems, which make it invalid), what the person
    should know (notes) and an estimate of the brain's and the workers' use. The configuration must be well formed, as
    the page builds it: values from the lists above and numbers within catalog["bounds"]. QUOTE_JS is this same
    function for the page; keep both in step."""
    plan_id = config["plan"]
    plan = catalog["plans"][plan_id]
    business = plan["segment"] == "business"
    brain, workers, budget = config["brain"], config["workers"], config["budget"]
    roles = catalog["roles"]
    problems, notes = [], []

    members = config["members"] if business else 1
    extra = max(0, members - plan["members_included"])
    infrastructure = catalog["addons"]["infrastructure"]["price"] if business and config["infrastructure"] else 0
    fixed = {"license": plan["price"], "extra_members": extra, "members": extra * plan["member_price"],
             "infrastructure": infrastructure, "extras": 0}
    fixed["total"] = fixed["license"] + fixed["members"] + fixed["infrastructure"] + fixed["extras"]
    if config["devices"] > plan["devices"]:
        problems.append({"code": "devices", "limit": plan["devices"]})

    where = brain["where"]
    if where not in plan["where"]:
        problems.append({"code": "where"})
    places = {role: brain["roles"][role] if where == "hybrid" else where for role in roles}
    if where == "hybrid":
        for role in roles:
            if places[role] not in plan["where"]:
                problems.append({"code": "role_where", "role": role})
    profile = brain["profile"]
    if profile not in plan["profiles"]:
        problems.append({"code": "profile"})
    tiers = {role: brain["tiers"][role] if profile == "custom" else profile for role in roles}
    if profile == "custom":
        for role in roles:
            if tiers[role] not in plan["tiers"]:
                problems.append({"code": "role_tier", "role": role})
    frequency = brain["frequency"]
    if frequency not in plan["frequencies"]:
        problems.append({"code": "frequency"})

    cloud = [role for role in roles if places[role] == "cloud"]
    external = any(places[role] != "cloud" for role in roles)
    if frequency in ("manual", "events"):
        cycles = brain["max_cycles"]
    else:
        cycles = min(catalog["cycles"][frequency], brain["max_cycles"])
    rate = sum(catalog["model_rates"][tiers[role]] for role in cloud)
    cycle = (rate * catalog["context_factor"][brain["context"]] + 99) // 100  # rounded up, never down
    daily = budget["daily"] * 100
    brain_limit = budget["brain"] * 100 if cloud else 0
    if cloud:
        if brain_limit == 0:
            problems.append({"code": "brain_budget"})
        elif cycle > brain_limit:
            problems.append({"code": "cycle_over_budget", "cycle_c": cycle})
        elif daily and cycle > daily:
            problems.append({"code": "cycle_over_daily", "cycle_c": cycle})
        elif cycle * cycles > brain_limit:
            notes.append({"code": "brain_short", "covered": brain_limit // cycle, "cycles": cycles})

    task, tasks, workers_limit = 0, 0, 0
    if workers["on"]:
        if plan["workers"] == "none":
            problems.append({"code": "workers_plan"})
        task = catalog["execution_rates"][workers["tier"]] * workers["minutes"]
        tasks = workers["tasks"]
        workers_limit = budget["workers"] * 100
        if workers_limit == 0:
            problems.append({"code": "workers_budget"})
        elif task > workers_limit:
            problems.append({"code": "task_over_budget", "task_c": task})
        elif daily and task > daily:
            problems.append({"code": "task_over_daily", "task_c": task})
        elif task * tasks > workers_limit:
            notes.append({"code": "workers_short", "covered": workers_limit // task, "tasks": tasks})

    managed = {"brain": brain_limit, "workers": workers_limit, "total": brain_limit + workers_limit}
    if daily > managed["total"]:
        problems.append({"code": "daily_over_monthly"})
    if (cloud or workers["on"]) and catalog["managed"] != "live":
        notes.append({"code": "soon"})
    if business:
        variant = "teams_autonomous" if workers_limit else "teams_cognitive" if brain_limit else "teams_basic"
    else:
        variant = plan_id
    return {"catalog": catalog["version"], "plan": plan_id, "segment": plan["segment"], "variant": variant,
            "tax": plan["tax"], "fixed": fixed, "managed": managed, "maximum": fixed["total"] + managed["total"],
            "external": external,
            "estimate": {"cycles": cycles, "cycle": cycle, "brain": cycle * cycles, "tasks": tasks, "task": task,
                         "workers": task * tasks},
            "problems": problems, "notes": notes, "valid": not problems}


def minimum_net_price(direct_cost: int, margin_percent: int) -> int:
    """The least a price may be, net of tax, to keep a target margin: direct cost / (1 - margin), rounded up to the
    cent. Direct cost counts inference, tools, execution, storage, network, support and the cost of charging. Every
    rate in a live catalog has to clear this with real costs; 100 € at a 60 % margin needs 250 €."""
    if not 0 <= margin_percent < 100 or direct_cost < 0:
        raise ValueError("cost must be positive and margin between 0 and 99")
    return -(-direct_cost * 100 // (100 - margin_percent))


def money(cents: int, lang: str) -> str:
    """Euros as the page writes them: 1.603 € and 12,50 € in Spanish, €1,603 and €12.50 in English."""
    euros, rest = divmod(cents, 100)
    text = _count(euros, lang)
    if rest:
        text += ("," if lang == "es" else ".") + f"{rest:02d}"
    return f"{text} €" if lang == "es" else f"€{text}"


def _count(number: int, lang: str) -> str:
    return f"{number:,}".replace(",", "." if lang == "es" else ",")


def _storage(megabytes: int, lang: str) -> str:
    return f"{_count(megabytes // 1000, lang)} GB" if megabytes >= 1000 else f"{megabytes} MB"


TEXT = {
    "es": {
        "page_title": "Membresías y precios", "nav_plans": "Membresías", "enter": "Entrar a mi memoria",
        "eyebrow": "Membresías",
        "hero_a": "Tu memoria, tu cerebro,", "hero_b": "tus reglas.",
        "lead": "Empieza gratis y elige cuánto quieres que tu cerebro analice, reflexione, investigue, anticipe y actúe. "
                "Tú decides qué modelos utiliza, con qué frecuencia trabaja y cuánto quieres invertir cada mes.",
        "cta_free": "Empieza gratis", "cta_configure": "Configura tu cerebro",
        "launch": "Precios de lanzamiento orientativos. Las membresías de pago abren pronto; desde esta página no se "
                  "cobra nada.",
        "plans_title": "Elige tu membresía",
        "plans_sub": "Todas traen tus asistentes, la exportación de tu memoria y las tareas. El cerebro se configura "
                     "aparte, a tu medida.",
        "month": "/mes", "tax_included": "IVA incluido", "tax_excluded": "+ IVA", "soon": "Próximamente",
        "available": "Disponible",
        "plan_names": {"free": "Free", "plus": "Plus", "pro": "Pro", "teams": "Teams Basic"},
        "plan_lines": {"free": "Tu memoria en todas tus IAs, sin pagar nada.",
                       "plus": "Para usarla cada día, con un cerebro que trabaja cuando tú lo programas.",
                       "pro": "Perfiles avanzados, coordinación entre roles y orquestación de workers."},
        "rows": {"memories_month": "Recuerdos nuevos al mes", "storage_mb": "Texto e índices",
                 "queries_day": "Consultas al día", "devices": "Dispositivos",
                 "included": "Asistentes, exportación y tareas", "sync": "Sincronización", "brain": "Cerebro",
                 "managed": "Inferencia gestionada", "workers": "Workers"},
        "yes": "Incluidos",
        "sync": {"basic": "Básica", "auto": "Automática"},
        "brain": {"basic": "Básico, en tu PC o con tu API", "programmable": "Perfiles programables",
                  "advanced": "Perfiles avanzados y coordinación", "company": "Configurable para la empresa"},
        "managed_none": "No disponible", "managed_usage": "Aparte, por uso, hasta tu máximo",
        "workers": {"none": "No incluidos", "usage": "Opcionales, por uso",
                    "orchestration": "Orquestación incluida; la ejecución, aparte"},
        "subject": "Workers sujetos a disponibilidad.",
        "configure_plan": "Configurar {plan}",
        "brain_title": "El precio depende de lo inteligente que sea tu cerebro",
        "brain_lead": "Tu memoria tiene un cerebro: lee lo que guardas, reflexiona, investiga y se anticipa. Cuanto más "
                      "capaces sean sus modelos y más a menudo trabaje, más cuesta. Por eso es configurable: tú eliges "
                      "dónde piensa, con qué perfil, cada cuánto y cuánto quieres invertir como máximo.",
        "parts": [("Cuota fija", "Tu membresía y, en empresa, los miembros adicionales y los extras. La misma cada mes."),
                  ("Consumo gestionado, hasta tu máximo",
                   "El cerebro y los workers que funcionan en la nube INFINITO. Pagas lo que consumen, nunca más del "
                   "límite que fijas. Si se agota, se pausan hasta el mes siguiente."),
                  ("Gastos externos",
                   "Si el cerebro piensa en tu PC o con tu propia API, eso lo pagas fuera de INFINITO: tu equipo, tu "
                   "electricidad o tu proveedor. No siempre es cero.")],
        "no_managed": "Ninguna membresía incluye inferencia gestionada: se paga por uso, aparte de la cuota.",
        "teams_title": "El cerebro de tu empresa, desde 49 € al mes",
        "teams_lead": "Una memoria compartida para tu equipo, con roles, permisos y proyectos. Pensada para empresas "
                      "pequeñas e independiente de las membresías personales.",
        "teams_features": ["{included} miembros incluidos; cada adicional, {member}/mes",
                           "{departments} departamentos y {devices} dispositivos",
                           "{memories} recuerdos nuevos al mes y {storage} de texto e índices",
                           "{queries} consultas al día por organización",
                           "Memoria compartida, roles, permisos, proyectos, calendario, tareas y administración",
                           "Configuración del cerebro de la empresa"],
        "teams_tiers": [("Teams Basic", "La memoria compartida y la administración."),
                        ("Teams Cognitive", "Basic y un presupuesto para el cerebro de la empresa."),
                        ("Teams Autonomous", "Basic, el cerebro y un presupuesto o capacidad reservada de workers.")],
        "teams_apart": "SLA e infraestructura dedicada, aparte. Precios sin IVA.",
        "teams_cta": "Configura tu equipo",
        "cfg_title": "Configura tu cerebro",
        "cfg_lead": "Elige un punto de partida y ajústalo. El desglose cambia a la vez. Es una simulación: no se cobra "
                    "nada.",
        "noscript": "El configurador necesita JavaScript. Los planes y los ejemplos se ven sin él.",
        "segment": "Para quién", "segments": {"personal": "Personal", "business": "Empresa"},
        "presets": "Punto de partida",
        "preset_names": {"memory": "Memoria", "active": "Cerebro activo", "autonomous": "Cerebro autónomo"},
        "preset_lines": {"memory": "Tu memoria, con el cerebro en tu PC.",
                         "active": "Un cerebro en la nube que revisa tu memoria a diario.",
                         "autonomous": "El cerebro más capaz y workers que actúan."},
        "steps": ["Plan, miembros y dispositivos", "Dónde piensa tu cerebro", "Perfil del cerebro",
                  "Ritmo de trabajo", "Workers", "Presupuesto"],
        "plan": "Plan", "members": "Miembros", "devices": "Dispositivos que conectarás",
        "infrastructure": "Infraestructura dedicada",
        "quota": "{memories} recuerdos nuevos al mes · {storage} de texto e índices · {queries} consultas al día · "
                 "hasta {devices} dispositivos",
        "where": {"local": "En tu PC", "api": "Con tu API", "cloud": "Nube INFINITO", "hybrid": "Híbrido, por rol"},
        "where_hints": {"local": "Usa tu equipo; INFINITO no cobra por ello.",
                        "api": "Tu clave se configura en tu PC, nunca aquí.",
                        "cloud": "Sin instalar nada; se paga por uso.", "hybrid": "Cada rol donde quieras."},
        "roles": {"observer": "Observador", "investigator": "Investigador", "supervisor": "Supervisor"},
        "profiles": {"basic": "Básico", "balanced": "Equilibrado", "advanced": "Avanzado", "custom": "Personalizado"},
        "profile_hints": {"basic": "Modelos ligeros; el menor coste por ciclo.",
                          "balanced": "Más capacidad a un coste medio.",
                          "advanced": "Los modelos más capaces del catálogo.",
                          "custom": "Un perfil distinto para cada rol."},
        "frequency": "Frecuencia",
        "frequencies": {"manual": "Cuando tú lo pidas", "weekly": "Semanal", "daily": "Diaria",
                        "events": "Cuando pase algo"},
        "context": "Contexto por ciclo", "contexts": {"small": "Pequeño", "medium": "Medio", "large": "Grande"},
        "max_cycles": "Ciclos máximos al mes", "concurrency": "Ciclos a la vez",
        "workers_on": "Activar workers",
        "workers_hint": "Los workers empiezan desactivados. Actívalos solo si quieres que tu cerebro actúe.",
        "workers_tier": "Perfil de los workers", "workers_tasks": "Tareas al mes (estimadas)",
        "workers_minutes": "Tiempo máximo por tarea (minutos)", "workers_concurrency": "Tareas a la vez",
        "budget_brain": "Presupuesto mensual del cerebro (€)", "budget_workers": "Presupuesto mensual de los workers (€)",
        "budget_daily": "Límite diario, opcional (€; 0 es sin límite)",
        "budget_none": "Con el cerebro en tu PC o con tu API y sin workers, no hay consumo gestionado que limitar.",
        "result": "Tu configuración",
        "line_license": "Membresía {plan}", "line_members": "{n} miembros adicionales × {price}",
        "line_infrastructure": "Infraestructura dedicada", "fixed": "Cuota fija",
        "line_brain": "Cerebro en la nube INFINITO, hasta", "line_workers": "Workers, hasta",
        "managed_total": "Consumo gestionado máximo", "maximum": "Máximo mensual",
        "external": "Más gastos externos: tu PC o tu proveedor de API, fuera de INFINITO.",
        "estimate": "Estimación: unos {cycles} ciclos al mes a {cycle} cada uno, unos {month}.",
        "estimate_workers": "Workers: unas {tasks} tareas de hasta {task} cada una, unos {month}.",
        "charged": "Se factura el consumo real, hasta el máximo; nunca la bolsa entera sin usar.",
        "confirm": "Acepto un máximo de {max} al mes",
        "save": "Guardar configuración", "saved": "Enlace copiado: con él vuelves a esta configuración.",
        "saved_plain": "Guarda la dirección de esta página para volver a esta configuración.",
        "contract": "Contratar", "ask_quote": "Solicitar presupuesto",
        "simulation": "Simulación con el catálogo {version}. Nada se cobra desde esta página.",
        "variants": {"free": "Free", "plus": "Plus", "pro": "Pro", "teams_basic": "Teams Basic",
                     "teams_cognitive": "Teams Cognitive", "teams_autonomous": "Teams Autonomous"},
        "problems": {
            "devices": "Este plan admite hasta {limit} dispositivos. Elige uno mayor o conecta menos.",
            "where": "Este plan no incluye pensar ahí. Elige otra opción o un plan superior.",
            "role_where": "El {role} no puede pensar ahí con este plan.",
            "profile": "Este plan no incluye ese perfil. Elige otro o un plan superior.",
            "role_tier": "El {role} no puede usar ese perfil con este plan.",
            "frequency": "Este plan no incluye esa frecuencia. Elige otra o un plan superior.",
            "brain_budget": "Para pensar en la nube INFINITO, fija un presupuesto para el cerebro.",
            "cycle_over_budget": "Un solo ciclo de este perfil ({cycle_c}) supera el presupuesto del cerebro. Baja el "
                                 "perfil o sube el presupuesto.",
            "cycle_over_daily": "Un solo ciclo de este perfil ({cycle_c}) supera tu límite diario.",
            "workers_plan": "Este plan no incluye workers. Elige Plus o superior.",
            "workers_budget": "Para usar workers, fija su presupuesto.",
            "task_over_budget": "Una sola tarea ({task_c}) supera el presupuesto de los workers.",
            "task_over_daily": "Una sola tarea ({task_c}) supera tu límite diario.",
            "daily_over_monthly": "El límite diario no puede superar el consumo máximo del mes."},
        "notes": {
            "brain_short": "Con este presupuesto caben unos {covered} de {cycles} ciclos. Al agotarse, el cerebro se "
                           "pausa hasta el mes siguiente y no se cobra más.",
            "workers_short": "Con este presupuesto caben unas {covered} de {tasks} tareas. Al agotarse, los workers se "
                             "detienen y no se cobra más.",
            "soon": "El cerebro y los workers en la nube INFINITO llegan pronto; la simulación ya te dice cuánto "
                    "costarían."},
        "examples_title": "Ejemplos de configuraciones y precios",
        "examples_sub": "Ilustrativos: muestran el máximo mensual, no un rendimiento garantizado.",
        "examples": {"free": ("Free", "Tu memoria y un cerebro básico en tu PC."),
                     "plus_own": ("Plus con tu PC o tu API",
                                  "El cerebro piensa fuera de INFINITO: pagas aparte tu equipo o tu proveedor."),
                     "plus_active": ("Plus con cerebro activo",
                                     "Una revisión diaria en la nube INFINITO con un perfil equilibrado."),
                     "pro_autonomous": ("Pro autónomo", "Perfil avanzado y workers que actúan."),
                     "teams_3": ("Teams, 3 miembros", "La memoria compartida de un equipo pequeño."),
                     "teams_8": ("Pyme, 8 miembros", "Cinco miembros adicionales y un cerebro activo."),
                     "teams_20": ("Empresa, 20 miembros", "Cerebro avanzado, workers e infraestructura dedicada.")},
        "open_example": "Abrir en el configurador",
        "promises_title": "Sin letra pequeña",
        "promises": [("Nunca más del máximo", "Fijas un máximo mensual y no se cobra nada por encima. Para subirlo, "
                                              "siempre te pedimos que lo confirmes."),
                     ("Si te vas, tu memoria se queda", "Al cancelar no borramos tus recuerdos: puedes seguir "
                                                        "leyéndolos y exportarlos."),
                     ("Tus claves, fuera de aquí", "Este configurador nunca te pide una clave de API. Las tuyas se "
                                                   "quedan en tu equipo."),
                     ("Lo que aún no está, se dice", "Fotos, multimedia y otros extras van aparte. Lo que todavía no "
                                                     "puede contratarse lleva la etiqueta Próximamente.")],
        "footer": "Tu memoria, tu cerebro, tus reglas.",
    },
    "en": {
        "page_title": "Memberships and prices", "nav_plans": "Memberships", "enter": "Enter my memory",
        "eyebrow": "Memberships",
        "hero_a": "Your memory, your brain,", "hero_b": "your rules.",
        "lead": "Start free and choose how much you want your brain to analyse, reflect, research, anticipate and act. "
                "You decide which models it uses, how often it works and how much you want to invest each month.",
        "cta_free": "Start free", "cta_configure": "Configure your brain",
        "launch": "Indicative launch prices. Paid memberships open soon; nothing is charged from this page.",
        "plans_title": "Choose your membership",
        "plans_sub": "All of them bring your assistants, exporting your memory and tasks. The brain is configured "
                     "apart, to your measure.",
        "month": "/month", "tax_included": "VAT included", "tax_excluded": "+ VAT", "soon": "Coming soon",
        "available": "Available",
        "plan_names": {"free": "Free", "plus": "Plus", "pro": "Pro", "teams": "Teams Basic"},
        "plan_lines": {"free": "Your memory in all your AIs, paying nothing.",
                       "plus": "For everyday use, with a brain that works when you schedule it.",
                       "pro": "Advanced profiles, coordination between roles and orchestration of workers."},
        "rows": {"memories_month": "New memories a month", "storage_mb": "Text and indexes",
                 "queries_day": "Queries a day", "devices": "Devices",
                 "included": "Assistants, export and tasks", "sync": "Sync", "brain": "Brain",
                 "managed": "Managed inference", "workers": "Workers"},
        "yes": "Included",
        "sync": {"basic": "Basic", "auto": "Automatic"},
        "brain": {"basic": "Basic, on your PC or with your API", "programmable": "Schedulable profiles",
                  "advanced": "Advanced profiles and coordination", "company": "Configurable for the company"},
        "managed_none": "Not available", "managed_usage": "Apart, by use, up to your maximum",
        "workers": {"none": "Not included", "usage": "Optional, by use",
                    "orchestration": "Orchestration included; running them, apart"},
        "subject": "Workers subject to availability.",
        "configure_plan": "Configure {plan}",
        "brain_title": "The price depends on how intelligent your brain is",
        "brain_lead": "Your memory has a brain: it reads what you keep, reflects, researches and anticipates. The more "
                      "capable its models and the more often it works, the more it costs. That is why it is "
                      "configurable: you choose where it thinks, with which profile, how often and the most you want "
                      "to invest.",
        "parts": [("Fixed fee", "Your membership and, for companies, the extra members and add-ons. The same every month."),
                  ("Managed consumption, up to your maximum",
                   "The brain and the workers that run in INFINITO's cloud. You pay what they use, never more than the "
                   "limit you set. When it runs out, they pause until next month."),
                  ("External costs",
                   "If the brain thinks on your PC or with your own API, you pay that outside INFINITO: your computer, "
                   "your electricity or your provider. It is not always zero.")],
        "no_managed": "No membership includes managed inference: it is paid by use, apart from the fee.",
        "teams_title": "Your company's brain, from €49 a month",
        "teams_lead": "A shared memory for your team, with roles, permissions and projects. Made for small companies "
                      "and separate from personal memberships.",
        "teams_features": ["{included} members included; each extra one, {member}/month",
                           "{departments} departments and {devices} devices",
                           "{memories} new memories a month and {storage} of text and indexes",
                           "{queries} queries a day per organisation",
                           "Shared memory, roles, permissions, projects, calendar, tasks and administration",
                           "Configuration of the company's brain"],
        "teams_tiers": [("Teams Basic", "The shared memory and its administration."),
                        ("Teams Cognitive", "Basic plus a budget for the company's brain."),
                        ("Teams Autonomous", "Basic, the brain and a budget or reserved capacity of workers.")],
        "teams_apart": "SLA and dedicated infrastructure, apart. Prices without VAT.",
        "teams_cta": "Configure your team",
        "cfg_title": "Configure your brain",
        "cfg_lead": "Pick a starting point and adjust it. The breakdown changes as you go. It is a simulation: nothing "
                    "is charged.",
        "noscript": "The configurator needs JavaScript. The plans and the examples show without it.",
        "segment": "Who for", "segments": {"personal": "Personal", "business": "Company"},
        "presets": "Starting point",
        "preset_names": {"memory": "Memory", "active": "Active brain", "autonomous": "Autonomous brain"},
        "preset_lines": {"memory": "Your memory, with the brain on your PC.",
                         "active": "A brain in the cloud that reviews your memory every day.",
                         "autonomous": "The most capable brain and workers that act."},
        "steps": ["Plan, members and devices", "Where your brain thinks", "Brain profile", "Work rhythm", "Workers",
                  "Budget"],
        "plan": "Plan", "members": "Members", "devices": "Devices you will connect",
        "infrastructure": "Dedicated infrastructure",
        "quota": "{memories} new memories a month · {storage} of text and indexes · {queries} queries a day · "
                 "up to {devices} devices",
        "where": {"local": "On your PC", "api": "With your API", "cloud": "INFINITO cloud", "hybrid": "Hybrid, by role"},
        "where_hints": {"local": "Uses your computer; INFINITO charges nothing for it.",
                        "api": "Your key is set on your PC, never here.",
                        "cloud": "Nothing to install; paid by use.", "hybrid": "Each role wherever you like."},
        "roles": {"observer": "Observer", "investigator": "Investigator", "supervisor": "Supervisor"},
        "profiles": {"basic": "Basic", "balanced": "Balanced", "advanced": "Advanced", "custom": "Custom"},
        "profile_hints": {"basic": "Light models; the lowest cost per cycle.",
                          "balanced": "More capability at a middle cost.",
                          "advanced": "The most capable models in the catalogue.",
                          "custom": "A different profile for each role."},
        "frequency": "Frequency",
        "frequencies": {"manual": "When you ask", "weekly": "Weekly", "daily": "Daily", "events": "When something happens"},
        "context": "Context per cycle", "contexts": {"small": "Small", "medium": "Medium", "large": "Large"},
        "max_cycles": "Most cycles a month", "concurrency": "Cycles at once",
        "workers_on": "Turn workers on",
        "workers_hint": "Workers start off. Turn them on only if you want your brain to act.",
        "workers_tier": "Workers' profile", "workers_tasks": "Tasks a month (estimated)",
        "workers_minutes": "Most time per task (minutes)", "workers_concurrency": "Tasks at once",
        "budget_brain": "Monthly budget for the brain (€)", "budget_workers": "Monthly budget for the workers (€)",
        "budget_daily": "Daily limit, optional (€; 0 is no limit)",
        "budget_none": "With the brain on your PC or with your API and no workers, there is no managed consumption to limit.",
        "result": "Your configuration",
        "line_license": "{plan} membership", "line_members": "{n} extra members × {price}",
        "line_infrastructure": "Dedicated infrastructure", "fixed": "Fixed fee",
        "line_brain": "Brain in INFINITO's cloud, up to", "line_workers": "Workers, up to",
        "managed_total": "Most managed consumption", "maximum": "Monthly maximum",
        "external": "Plus external costs: your PC or your API provider, outside INFINITO.",
        "estimate": "Estimate: about {cycles} cycles a month at {cycle} each, about {month}.",
        "estimate_workers": "Workers: about {tasks} tasks of up to {task} each, about {month}.",
        "charged": "What is used is billed, up to the maximum; never the whole unused allowance.",
        "confirm": "I accept a maximum of {max} a month",
        "save": "Save configuration", "saved": "Link copied: it brings you back to this configuration.",
        "saved_plain": "Keep this page's address to come back to this configuration.",
        "contract": "Subscribe", "ask_quote": "Ask for a quote",
        "simulation": "Simulation with catalogue {version}. Nothing is charged from this page.",
        "variants": {"free": "Free", "plus": "Plus", "pro": "Pro", "teams_basic": "Teams Basic",
                     "teams_cognitive": "Teams Cognitive", "teams_autonomous": "Teams Autonomous"},
        "problems": {
            "devices": "This plan allows up to {limit} devices. Choose a bigger one or connect fewer.",
            "where": "This plan does not include thinking there. Choose another option or a bigger plan.",
            "role_where": "The {role} cannot think there with this plan.",
            "profile": "This plan does not include that profile. Choose another or a bigger plan.",
            "role_tier": "The {role} cannot use that profile with this plan.",
            "frequency": "This plan does not include that frequency. Choose another or a bigger plan.",
            "brain_budget": "To think in INFINITO's cloud, set a budget for the brain.",
            "cycle_over_budget": "A single cycle of this profile ({cycle_c}) is more than the brain's budget. Lower the "
                                 "profile or raise the budget.",
            "cycle_over_daily": "A single cycle of this profile ({cycle_c}) is more than your daily limit.",
            "workers_plan": "This plan does not include workers. Choose Plus or above.",
            "workers_budget": "To use workers, set their budget.",
            "task_over_budget": "A single task ({task_c}) is more than the workers' budget.",
            "task_over_daily": "A single task ({task_c}) is more than your daily limit.",
            "daily_over_monthly": "The daily limit cannot be more than the month's most managed consumption."},
        "notes": {
            "brain_short": "This budget fits about {covered} of {cycles} cycles. When it runs out, the brain pauses "
                           "until next month and nothing more is charged.",
            "workers_short": "This budget fits about {covered} of {tasks} tasks. When it runs out, the workers stop and "
                             "nothing more is charged.",
            "soon": "The brain and the workers in INFINITO's cloud arrive soon; the simulation already tells you what "
                    "they would cost."},
        "examples_title": "Example configurations and prices",
        "examples_sub": "Illustrative: they show the monthly maximum, not a guaranteed performance.",
        "examples": {"free": ("Free", "Your memory and a basic brain on your PC."),
                     "plus_own": ("Plus with your PC or your API",
                                  "The brain thinks outside INFINITO: you pay your computer or your provider apart."),
                     "plus_active": ("Plus with an active brain",
                                     "A daily review in INFINITO's cloud with a balanced profile."),
                     "pro_autonomous": ("Autonomous Pro", "Advanced profile and workers that act."),
                     "teams_3": ("Teams, 3 members", "The shared memory of a small team."),
                     "teams_8": ("Small business, 8 members", "Five extra members and an active brain."),
                     "teams_20": ("Company, 20 members", "Advanced brain, workers and dedicated infrastructure.")},
        "open_example": "Open in the configurator",
        "promises_title": "No small print",
        "promises": [("Never more than the maximum", "You set a monthly maximum and nothing is charged above it. To "
                                                     "raise it, we always ask you to confirm."),
                     ("If you leave, your memory stays", "Cancelling does not delete your memories: you can still read "
                                                         "and export them."),
                     ("Your keys, out of here", "This configurator never asks for an API key. Yours stay on your "
                                                "computer."),
                     ("What is not there yet, we say", "Photos, multimedia and other add-ons are apart. What cannot be "
                                                       "subscribed to yet is marked Coming soon.")],
        "footer": "Your memory, your brain, your rules.",
    },
}

# What the script needs to write the breakdown in the person's language.
_SCRIPT_TEXT = ("plan_names", "variants", "roles", "line_license", "line_members", "maximum", "tax_included",
                "tax_excluded", "estimate", "estimate_workers", "confirm", "saved", "saved_plain", "problems", "notes",
                "quota")

# The arithmetic of quote(), for the page. Pure functions: a test runs them in Node against quote() and money().
QUOTE_JS = r"""
function money(c, lang) {
  var e = Math.floor(c / 100), r = c % 100, s = count(e, lang);
  if (r) s += (lang === "es" ? "," : ".") + (r < 10 ? "0" : "") + r;
  return lang === "es" ? s + " €" : "€" + s;
}
function count(n, lang) { return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, lang === "es" ? "." : ","); }
function quote(C, c) {
  var plan = C.plans[c.plan], business = plan.segment === "business", roles = C.roles;
  var b = c.brain, w = c.workers, g = c.budget, problems = [], notes = [];
  function has(list, x) { return list.indexOf(x) >= 0; }
  var members = business ? c.members : 1, extra = Math.max(0, members - plan.members_included);
  var infrastructure = business && c.infrastructure ? C.addons.infrastructure.price : 0;
  var fixed = {license: plan.price, extra_members: extra, members: extra * plan.member_price,
               infrastructure: infrastructure, extras: 0};
  fixed.total = fixed.license + fixed.members + fixed.infrastructure + fixed.extras;
  if (c.devices > plan.devices) problems.push({code: "devices", limit: plan.devices});
  var where = b.where, places = {}, tiers = {};
  if (!has(plan.where, where)) problems.push({code: "where"});
  roles.forEach(function (r) { places[r] = where === "hybrid" ? b.roles[r] : where; });
  if (where === "hybrid") roles.forEach(function (r) {
    if (!has(plan.where, places[r])) problems.push({code: "role_where", role: r}); });
  var profile = b.profile;
  if (!has(plan.profiles, profile)) problems.push({code: "profile"});
  roles.forEach(function (r) { tiers[r] = profile === "custom" ? b.tiers[r] : profile; });
  if (profile === "custom") roles.forEach(function (r) {
    if (!has(plan.tiers, tiers[r])) problems.push({code: "role_tier", role: r}); });
  var frequency = b.frequency;
  if (!has(plan.frequencies, frequency)) problems.push({code: "frequency"});
  var cloud = roles.filter(function (r) { return places[r] === "cloud"; });
  var external = roles.some(function (r) { return places[r] !== "cloud"; });
  var cycles = (frequency === "manual" || frequency === "events") ? b.max_cycles
    : Math.min(C.cycles[frequency], b.max_cycles);
  var rate = 0;
  cloud.forEach(function (r) { rate += C.model_rates[tiers[r]]; });
  var cycle = Math.floor((rate * C.context_factor[b.context] + 99) / 100);
  var daily = g.daily * 100, brainLimit = cloud.length ? g.brain * 100 : 0;
  if (cloud.length) {
    if (brainLimit === 0) problems.push({code: "brain_budget"});
    else if (cycle > brainLimit) problems.push({code: "cycle_over_budget", cycle_c: cycle});
    else if (daily && cycle > daily) problems.push({code: "cycle_over_daily", cycle_c: cycle});
    else if (cycle * cycles > brainLimit)
      notes.push({code: "brain_short", covered: Math.floor(brainLimit / cycle), cycles: cycles});
  }
  var task = 0, tasks = 0, workersLimit = 0;
  if (w.on) {
    if (plan.workers === "none") problems.push({code: "workers_plan"});
    task = C.execution_rates[w.tier] * w.minutes;
    tasks = w.tasks;
    workersLimit = g.workers * 100;
    if (workersLimit === 0) problems.push({code: "workers_budget"});
    else if (task > workersLimit) problems.push({code: "task_over_budget", task_c: task});
    else if (daily && task > daily) problems.push({code: "task_over_daily", task_c: task});
    else if (task * tasks > workersLimit)
      notes.push({code: "workers_short", covered: Math.floor(workersLimit / task), tasks: tasks});
  }
  var managed = {brain: brainLimit, workers: workersLimit, total: brainLimit + workersLimit};
  if (daily > managed.total) problems.push({code: "daily_over_monthly"});
  if ((cloud.length || w.on) && C.managed !== "live") notes.push({code: "soon"});
  var variant = business ? (workersLimit ? "teams_autonomous" : brainLimit ? "teams_cognitive" : "teams_basic")
    : c.plan;
  return {catalog: C.version, plan: c.plan, segment: plan.segment, variant: variant, tax: plan.tax, fixed: fixed,
          managed: managed, maximum: fixed.total + managed.total, external: external,
          estimate: {cycles: cycles, cycle: cycle, brain: cycle * cycles, tasks: tasks, task: task,
                     workers: task * tasks},
          problems: problems, notes: notes, valid: problems.length === 0};
}
"""

# The page: reads the form, asks quote() and writes the breakdown; presets, examples and a link to come back.
_UI_JS = r"""
(function () {
  var D = JSON.parse(document.getElementById("m-data").textContent), C = D.catalog, T = D.text, L = D.lang;
  var form = document.getElementById("cfg"), els = form.elements, confirmed = 0, last = null;
  function $(id) { return document.getElementById(id); }
  function fill(template, values) {
    return template.replace(/\{(\w+)\}/g, function (all, key) { return key in values ? values[key] : all; });
  }
  function say(item, group) {
    var values = {};
    Object.keys(item).forEach(function (key) {
      var v = item[key];
      values[key] = key === "role" ? T.roles[v] : /_c$/.test(key) ? money(v, L) : typeof v === "number" ? count(v, L) : v;
    });
    return fill(T[group][item.code], values);
  }
  function clamp(value, key) {
    var b = C.bounds[key], v = typeof value === "number" && isFinite(value) ? Math.round(value) : parseInt(value, 10);
    if (isNaN(v)) v = b[0];
    return Math.min(b[1], Math.max(b[0], v));
  }
  function one(value, list, otherwise) { return list.indexOf(value) >= 0 ? value : otherwise; }
  function segmentOf(plan) { return C.plans[plan].segment; }
  function managedShown(cfg) {
    var cloud = cfg.brain.where === "cloud" || (cfg.brain.where === "hybrid" && D.roles.some(function (r) {
      return cfg.brain.roles[r] === "cloud"; }));
    return {cloud: cloud, workers: cfg.workers.on};
  }
  function read() {
    var cfg = {plan: els.plan.value, members: clamp(els.members.value, "members"),
               devices: clamp(els.devices.value, "devices"), infrastructure: els.infrastructure.checked,
               brain: {where: els.where.value, roles: {}, profile: els.profile.value, tiers: {},
                       frequency: els.frequency.value, context: els.context.value,
                       max_cycles: clamp(els.max_cycles.value, "max_cycles"),
                       concurrency: clamp(els.concurrency.value, "concurrency")},
               workers: {on: els.workers_on.checked, tier: els.workers_tier.value,
                         tasks: clamp(els.workers_tasks.value, "tasks"),
                         minutes: clamp(els.workers_minutes.value, "minutes"),
                         concurrency: clamp(els.workers_concurrency.value, "workers_concurrency")},
               budget: {brain: clamp(els.budget_brain.value, "budget_brain"),
                        workers: clamp(els.budget_workers.value, "budget_workers"),
                        daily: clamp(els.budget_daily.value, "budget_daily")}};
    D.roles.forEach(function (r) {
      cfg.brain.roles[r] = els["role_where_" + r].value;
      cfg.brain.tiers[r] = els["role_tier_" + r].value;
    });
    var shown = managedShown(cfg);
    if (!shown.cloud && !shown.workers) cfg.budget.daily = 0;
    return cfg;
  }
  function write(cfg) {
    var segment = segmentOf(cfg.plan);
    els.segment.value = segment;
    els.plan.value = cfg.plan;
    els.members.value = cfg.members; els.devices.value = cfg.devices; els.infrastructure.checked = cfg.infrastructure;
    els.where.value = cfg.brain.where; els.profile.value = cfg.brain.profile;
    els.frequency.value = cfg.brain.frequency; els.context.value = cfg.brain.context;
    els.max_cycles.value = cfg.brain.max_cycles; els.concurrency.value = cfg.brain.concurrency;
    D.roles.forEach(function (r) {
      els["role_where_" + r].value = cfg.brain.roles[r]; els["role_tier_" + r].value = cfg.brain.tiers[r];
    });
    els.workers_on.checked = cfg.workers.on; els.workers_tier.value = cfg.workers.tier;
    els.workers_tasks.value = cfg.workers.tasks; els.workers_minutes.value = cfg.workers.minutes;
    els.workers_concurrency.value = cfg.workers.concurrency;
    els.budget_brain.value = cfg.budget.brain; els.budget_workers.value = cfg.budget.workers;
    els.budget_daily.value = cfg.budget.daily;
  }
  // A configuration from a saved link: anything unknown falls back to the default, every number to its bounds.
  function sanitize(raw) {
    var c = JSON.parse(JSON.stringify(D.default)), v = D.values;
    if (!raw || typeof raw !== "object") return c;
    var b = raw.brain || {}, w = raw.workers || {}, g = raw.budget || {};
    c.plan = one(raw.plan, Object.keys(C.plans), c.plan);
    if ("members" in raw) c.members = clamp(raw.members, "members");
    if ("devices" in raw) c.devices = clamp(raw.devices, "devices");
    c.infrastructure = raw.infrastructure === true;
    c.brain.where = one(b.where, v.where, c.brain.where);
    c.brain.profile = one(b.profile, v.profiles, c.brain.profile);
    c.brain.frequency = one(b.frequency, v.frequencies, c.brain.frequency);
    c.brain.context = one(b.context, v.contexts, c.brain.context);
    if ("max_cycles" in b) c.brain.max_cycles = clamp(b.max_cycles, "max_cycles");
    if ("concurrency" in b) c.brain.concurrency = clamp(b.concurrency, "concurrency");
    D.roles.forEach(function (r) {
      c.brain.roles[r] = one((b.roles || {})[r], v.places, c.brain.roles[r]);
      c.brain.tiers[r] = one((b.tiers || {})[r], v.tiers, c.brain.tiers[r]);
    });
    c.workers.on = w.on === true;
    c.workers.tier = one(w.tier, v.tiers, c.workers.tier);
    if ("tasks" in w) c.workers.tasks = clamp(w.tasks, "tasks");
    if ("minutes" in w) c.workers.minutes = clamp(w.minutes, "minutes");
    if ("concurrency" in w) c.workers.concurrency = clamp(w.concurrency, "workers_concurrency");
    ["brain", "workers", "daily"].forEach(function (k) { if (k in g) c.budget[k] = clamp(g[k], "budget_" + k); });
    return c;
  }
  function show(selector, visible) {
    Array.prototype.forEach.call(document.querySelectorAll(selector), function (el) { el.hidden = !visible; });
  }
  function row(name, label, value, visible) {
    var el = form.querySelector('[data-row="' + name + '"]');
    el.hidden = !visible;
    if (label !== null) el.querySelector("dt").textContent = label;
    el.querySelector("dd").textContent = value;
  }
  function list(id, items, group) {
    var ul = $(id);
    ul.textContent = "";
    items.forEach(function (item) { var li = document.createElement("li"); li.textContent = say(item, group); ul.appendChild(li); });
    ul.hidden = !items.length;
  }
  function render() {
    var cfg = read(), plan = C.plans[cfg.plan], q = quote(C, cfg), shown = managedShown(cfg);
    var business = plan.segment === "business";
    show('[data-segment="business"]', business);
    show('[data-segment="personal"]', !business);
    show("[data-hybrid]", cfg.brain.where === "hybrid");
    show("[data-custom]", cfg.brain.profile === "custom");
    show("[data-workers]", cfg.workers.on);
    show("[data-budget-brain]", shown.cloud);
    show("[data-budget-workers]", shown.workers);
    show("[data-budget-daily]", shown.cloud || shown.workers);
    show("[data-budget-none]", !shown.cloud && !shown.workers);
    Array.prototype.forEach.call(form.querySelectorAll("[data-allow]"), function (el) {
      var key = el.getAttribute("data-allow"), value = el.getAttribute("data-value");
      var allowed = key === "workers" ? plan.workers !== "none" : plan[key].indexOf(value) >= 0;
      el.classList.toggle("off", !allowed);
    });
    $("q-quota").textContent = fill(T.quota, {memories: count(plan.memories_month, L),
      storage: plan.storage_mb >= 1000 ? count(Math.floor(plan.storage_mb / 1000), L) + " GB" : plan.storage_mb + " MB",
      queries: count(plan.queries_day, L), devices: count(plan.devices, L)});
    $("q-variant").textContent = T.variants[q.variant];
    row("license", fill(T.line_license, {plan: T.plan_names[cfg.plan]}), money(q.fixed.license, L), true);
    row("members", fill(T.line_members, {n: count(q.fixed.extra_members, L), price: money(plan.member_price, L)}),
        money(q.fixed.members, L), q.fixed.members > 0);
    row("infrastructure", null, money(q.fixed.infrastructure, L), q.fixed.infrastructure > 0);
    row("fixed", null, money(q.fixed.total, L), true);
    row("brain", null, money(q.managed.brain, L), q.managed.brain > 0);
    row("workers", null, money(q.managed.workers, L), q.managed.workers > 0);
    row("managed", null, money(q.managed.total, L), true);
    $("q-max").textContent = $("q-max-bar").textContent = money(q.maximum, L);
    $("q-tax").textContent = q.tax === "included" ? T.tax_included : T.tax_excluded;
    $("q-external").hidden = !q.external;
    var e = q.estimate, lines = [];
    if (q.managed.brain) lines.push(fill(T.estimate, {cycles: count(e.cycles, L), cycle: money(e.cycle, L),
                                                         month: money(e.brain, L)}));
    if (q.managed.workers) lines.push(fill(T.estimate_workers, {tasks: count(e.tasks, L), task: money(e.task, L),
                                                                 month: money(e.workers, L)}));
    $("q-estimate").textContent = lines.join(" ");
    $("q-estimate").hidden = !lines.length;
    list("q-problems", q.problems, "problems");
    list("q-notes", q.notes, "notes");
    var box = $("q-confirm-box"), check = $("q-confirm");
    if (q.maximum > confirmed) {
      if (!last || last.maximum !== q.maximum) check.checked = false;
      $("q-confirm-text").textContent = fill(T.confirm, {max: money(q.maximum, L)});
    }
    box.hidden = q.maximum <= confirmed;
    $("q-save").disabled = !q.valid || q.maximum > confirmed;
    show("[data-free-cta]", cfg.plan === "free");
    show("[data-contract]", cfg.plan !== "free" && !business);
    show("[data-ask]", business);
    $("q-saved").hidden = true;
    last = q;
  }
  function presetFor(name) {
    var p = D.presets[name], cfg = read(), segment = segmentOf(cfg.plan), chosen = p[segment];
    cfg.brain = JSON.parse(JSON.stringify(chosen.brain));
    cfg.workers = JSON.parse(JSON.stringify(chosen.workers));
    cfg.budget = JSON.parse(JSON.stringify(chosen.budget));
    if (segment === "personal" && D.personal.indexOf(cfg.plan) < D.personal.indexOf(p.min_plan)) cfg.plan = p.min_plan;
    return cfg;
  }
  form.addEventListener("submit", function (event) { event.preventDefault(); });
  form.addEventListener("input", render);
  form.addEventListener("change", function (event) {
    if (event.target.name === "segment") {
      var cfg = read();
      cfg.plan = event.target.value === "business" ? "teams" : (cfg.plan === "teams" ? "plus" : cfg.plan);
      write(cfg);
    } else if (event.target.id === "q-confirm" && event.target.checked && last) {
      confirmed = last.maximum;
    }
    render();
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-preset]"), function (button) {
    button.addEventListener("click", function () { write(presetFor(button.getAttribute("data-preset"))); render(); });
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-example]"), function (button) {
    button.hidden = false;
    button.addEventListener("click", function () {
      write(sanitize(D.examples[button.getAttribute("data-example")])); render();
      $("configurator").scrollIntoView();
    });
  });
  Array.prototype.forEach.call(document.querySelectorAll("a[data-plan]"), function (link) {
    link.addEventListener("click", function () {
      var cfg = read(), plan = link.getAttribute("data-plan");
      if (segmentOf(plan) !== segmentOf(cfg.plan)) cfg.members = plan === "teams" ? C.plans.teams.members_included : 1;
      cfg.plan = plan;
      write(cfg); render();
    });
  });
  $("q-save").addEventListener("click", function () {
    var cfg = read(), note = $("q-saved");
    history.replaceState(null, "", "#c=" + encodeURIComponent(JSON.stringify(cfg)));
    note.textContent = T.saved_plain;
    note.hidden = false;
    if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(function () {
      note.textContent = T.saved; }, function () {});
  });
  if (location.hash.indexOf("#c=") === 0) {
    try { write(sanitize(JSON.parse(decodeURIComponent(location.hash.slice(3))))); } catch (err) { write(D.default); }
  }
  render();
})();
"""

SCRIPT = QUOTE_JS + _UI_JS
SCRIPT_HASH = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
# Nothing from other sites, no form sent anywhere, and only this page's own script, by its hash.
POLICY = (f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{SCRIPT_HASH}'; base-uri 'none'; "
          "form-action 'none'; frame-ancestors 'none'")

STYLE = """
[hidden] { display: none !important; }
.hero { padding: 1.5rem 0 1rem; text-align: center; }
.hero h1 { margin: 0 0 1.1rem; font-size: clamp(2.4rem, 6vw, 4.6rem); font-weight: 800; line-height: 1.04; letter-spacing: -.02em; color: #fff; }
.hero h1 span { display: block; color: transparent; background: linear-gradient(90deg, #67e8f9, #a78bfa 55%, #f0abfc);
  -webkit-background-clip: text; background-clip: text; }
.launch { display: inline-block; margin: 1.3rem auto 0; padding: .45rem 1rem; font-size: .92rem; color: #d4ddf6;
  border: 1px solid var(--line); border-radius: 99rem; }
.plans-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.1rem; margin-top: 1.8rem; }
.plan-card { display: flex; flex-direction: column; gap: .8rem; padding: 1.5rem; background: linear-gradient(160deg, rgba(29, 45, 88, .78), rgba(14, 22, 54, .78));
  border: 1px solid rgba(110, 150, 240, .3); border-radius: 1.3rem; }
.plan-card.featured { border-color: rgba(103, 232, 249, .6); box-shadow: 0 0 2.4rem rgba(103, 232, 249, .16); }
.plan-card header { display: flex; align-items: center; justify-content: space-between; gap: .6rem; }
.plan-card h3 { margin: 0; font-size: 1.45rem; color: #fff; }
.badge { padding: .08rem .6rem; font-size: .7rem; font-style: normal; font-weight: 800; letter-spacing: .05em; color: #071022;
  text-transform: uppercase; background: #fbbf24; border-radius: 99rem; }
.badge.now { background: #5ef2c3; }
.price { margin: 0; color: var(--soft); }
.price b { font-size: 2.6rem; font-weight: 800; color: #fff; }
.price small { display: block; font-size: .85rem; }
.plan-card .line { margin: 0; color: #cdd8f4; }
.facts { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: .45rem .8rem; margin: 0; font-size: .93rem; }
.facts dt { color: var(--soft); }
.facts dt, .facts dd { padding-bottom: .4rem; border-bottom: 1px solid rgba(110, 150, 240, .14); }
.facts dd { margin: 0; text-align: right; color: #fff; font-weight: 600; }
.plan-card .go, .teams .go { margin-top: auto; text-align: center; }
.fine.left { text-align: left; margin: .8rem 0 0; }
.parts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.05rem; margin-top: 1.6rem; }
.teams { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 1.4rem; align-items: start; margin-top: 1.6rem; }
.teams ul { margin: .6rem 0 1rem; padding-left: 1.2rem; color: #cdd8f4; }
.tiers { display: flex; flex-direction: column; gap: .8rem; }
.configurator { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 1.4rem; align-items: start; margin-top: 1.6rem; }
.configurator fieldset { margin: 0 0 1rem; padding: 1.1rem 1.2rem; border: 1px solid rgba(110, 150, 240, .3); border-radius: 1.1rem;
  background: rgba(14, 22, 54, .6); }
.configurator legend { padding: 0 .4rem; font-weight: 700; color: #fff; }
.choices { display: flex; flex-wrap: wrap; gap: .5rem; margin: .3rem 0 .4rem; }
.choice { position: relative; display: flex; flex-direction: column; gap: .1rem; margin: 0; padding: .55rem .85rem; font-weight: 600;
  border: 1px solid var(--line); border-radius: .8rem; cursor: pointer; }
.choice input { position: absolute; opacity: 0; width: 1px; height: 1px; }
.choice small { font-weight: 400; color: var(--soft); font-size: .8rem; }
.choice:has(input:checked) { border-color: var(--accent); background: rgba(103, 232, 249, .12); }
.choice:has(input:focus-visible) { outline: 2px solid var(--accent); outline-offset: 2px; }
.choice.off { opacity: .5; }
.fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr)); gap: .2rem 1rem; }
.configurator label.field { margin: .6rem 0 .25rem; font-size: .92rem; }
.configurator input[type=number], .configurator select { width: 100%; padding: .55rem .7rem; font: inherit; color: inherit;
  background: rgba(5, 10, 30, .7); border: 1px solid var(--line); border-radius: .6rem; }
.configurator select option { color: #071022; }
.check { display: flex; gap: .55rem; align-items: center; margin: .7rem 0 .3rem; font-weight: 600; }
.check input { width: 1.1rem; height: 1.1rem; accent-color: #67e8f9; }
.presets { display: flex; flex-wrap: wrap; gap: .6rem; margin: 0 0 1.1rem; }
.presets button, .ghost { width: auto; margin: 0; padding: .6rem 1rem; color: var(--ink); background: rgba(103, 232, 249, .08);
  border: 1px solid var(--line); border-radius: .8rem; text-align: left; }
.presets button small { display: block; font-weight: 400; color: var(--soft); font-size: .8rem; }
.quote { position: sticky; top: 1rem; padding: 1.4rem; background: linear-gradient(160deg, rgba(29, 45, 88, .92), rgba(14, 22, 54, .92));
  border: 1px solid rgba(103, 232, 249, .5); border-radius: 1.3rem; box-shadow: 0 0 2.4rem rgba(103, 232, 249, .14); }
.quote h3 { margin: 0 0 .8rem; color: #fff; display: flex; justify-content: space-between; gap: .5rem; flex-wrap: wrap; }
.quote h3 span { color: var(--accent); }
.rows { margin: 0; }
.rows div { display: flex; justify-content: space-between; gap: .8rem; padding: .3rem 0; }
.rows dt { color: #cdd8f4; } .rows dd { margin: 0; font-weight: 600; color: #fff; white-space: nowrap; }
.rows .sum { border-top: 1px solid var(--line); font-weight: 700; }
.rows .sum dt { color: #fff; }
.max { display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .7rem; margin: 1rem 0 .4rem; padding-top: .8rem;
  border-top: 1px solid var(--line); }
.max span { color: #fff; font-weight: 700; } .max b { font-size: 2.2rem; font-weight: 800; color: #fff; }
.max small { color: var(--soft); }
.problems, .notes { margin: .6rem 0; padding-left: 1.2rem; font-size: .92rem; }
.problems { color: var(--bad); } .notes { color: #cdd8f4; }
.ctas { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .8rem; }
.ctas button, .ctas .go { width: auto; margin: 0; }
.ctas button[disabled] { cursor: not-allowed; opacity: .55; }
.examples { display: grid; grid-template-columns: repeat(auto-fill, minmax(17rem, 1fr)); gap: 1.05rem; margin-top: 1.6rem; }
.example { display: flex; flex-direction: column; gap: .6rem; }
.example .rows { font-size: .92rem; }
.example .total { display: flex; justify-content: space-between; align-items: baseline; gap: .5rem; margin: 0; padding-top: .5rem;
  border-top: 1px solid var(--line); color: #fff; font-weight: 700; }
.example .total b { font-size: 1.5rem; }
.example .ghost { margin-top: auto; }
.quote-bar { display: none; }
@media (max-width: 54rem) {
  .plans-grid, .parts, .teams, .configurator { grid-template-columns: minmax(0, 1fr); }
  .quote { position: static; }
  .quote-bar { position: sticky; bottom: .6rem; z-index: 3; display: flex; justify-content: space-between; align-items: baseline;
    padding: .7rem 1.1rem; color: #fff; text-decoration: none; font-weight: 700; background: rgba(14, 22, 54, .96);
    border: 1px solid rgba(103, 232, 249, .6); border-radius: 99rem; box-shadow: 0 .4rem 1.6rem rgba(0, 0, 0, .5); }
  .quote-bar b { font-size: 1.3rem; }
}
"""


def _choice(name: str, value: str, label: str, checked: bool, hint: str = "", allow: str = "") -> str:
    data = f' data-allow="{allow}" data-value="{value}"' if allow else ""
    small = f"<small>{hint}</small>" if hint else ""
    return (f'<label class="choice"{data}><input type="radio" name="{name}" value="{value}"'
            f'{" checked" if checked else ""}>{label}{small}</label>')


def _select(name: str, label: str, options, selected: str, extra: str = "") -> str:
    items = "".join(f'<option value="{value}"{" selected" if value == selected else ""}>{text}</option>'
                    for value, text in options)
    return (f'<div{extra}><label class="field" for="f-{name}">{label}</label>'
            f'<select id="f-{name}" name="{name}">{items}</select></div>')


def _number(name: str, label: str, value: int, key: str, extra: str = "") -> str:
    low, high = CATALOG["bounds"][key]
    return (f'<div{extra}><label class="field" for="f-{name}">{label}</label>'
            f'<input id="f-{name}" name="{name}" type="number" inputmode="numeric" min="{low}" max="{high}" step="1" '
            f'value="{value}"></div>')


def _rows(q: dict, t: dict, lang: str) -> str:
    """The breakdown of a quote, as the page draws it: the fixed fee, then the managed consumption. The same rows,
    with the same data-row names, that the script fills as the person types."""
    plan = CATALOG["plans"][q["plan"]]
    lines = (
        ("license", t["line_license"].format(plan=t["plan_names"][q["plan"]]), q["fixed"]["license"], True, ""),
        ("members", t["line_members"].format(n=_count(q["fixed"]["extra_members"], lang),
                                             price=money(plan["member_price"], lang)),
         q["fixed"]["members"], q["fixed"]["members"] > 0, ""),
        ("infrastructure", t["line_infrastructure"], q["fixed"]["infrastructure"], q["fixed"]["infrastructure"] > 0, ""),
        ("fixed", t["fixed"], q["fixed"]["total"], True, "sum"),
        ("brain", t["line_brain"], q["managed"]["brain"], q["managed"]["brain"] > 0, ""),
        ("workers", t["line_workers"], q["managed"]["workers"], q["managed"]["workers"] > 0, ""),
        ("managed", t["managed_total"], q["managed"]["total"], True, "sum"),
    )
    rows = []
    for name, label, value, shown, cls in lines:
        attributes = (f' class="{cls}"' if cls else "") + ("" if shown else " hidden")
        rows.append(f'<div data-row="{name}"{attributes}><dt>{html.escape(label)}</dt><dd>{money(value, lang)}</dd></div>')
    return '<dl class="rows">' + "".join(rows) + "</dl>"


def _say(item: dict, group: str, t: dict, lang: str) -> str:
    values = {}
    for key, value in item.items():
        if key == "role":
            values[key] = t["roles"][value]
        elif key.endswith("_c"):
            values[key] = money(value, lang)
        elif isinstance(value, int):
            values[key] = _count(value, lang)
        else:
            values[key] = value
    return t[group][item["code"]].format(**values)


def page_html(lang: str, base_style: str = "") -> str:
    """The whole page in one language, with the configurator showing DEFAULT as worked out by quote()."""
    t, e = TEXT[lang], html.escape
    plans = CATALOG["plans"]

    def facts(plan: dict) -> str:
        managed = t["managed_usage"] if "cloud" in plan["where"] else t["managed_none"]
        rows = ((t["rows"]["memories_month"], _count(plan["memories_month"], lang)),
                (t["rows"]["storage_mb"], _storage(plan["storage_mb"], lang)),
                (t["rows"]["queries_day"], _count(plan["queries_day"], lang)),
                (t["rows"]["devices"], _count(plan["devices"], lang)),
                (t["rows"]["included"], t["yes"]), (t["rows"]["sync"], t["sync"][plan["sync"]]),
                (t["rows"]["brain"], t["brain"][plan["brain"]]), (t["rows"]["managed"], managed),
                (t["rows"]["workers"], t["workers"][plan["workers"]]))
        return '<dl class="facts">' + "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in rows) + "</dl>"

    def card(plan_id: str) -> str:
        plan = plans[plan_id]
        now = plan["availability"] == "now"
        badge = f'<i class="badge{" now" if now else ""}">{t["available"] if now else t["soon"]}</i>'
        if plan_id == "free":
            action = f'<a class="go small" href="/#connect">{t["cta_free"]}</a>'
        else:
            action = (f'<a class="go small" href="#configurator" data-plan="{plan_id}">'
                      f'{t["configure_plan"].format(plan=t["plan_names"][plan_id])}</a>')
        return (f'<article class="plan-card rise{" featured" if plan_id == "plus" else ""}" id="plan-{plan_id}">'
                f'<header><h3>{t["plan_names"][plan_id]}</h3>{badge}</header>'
                f'<p class="price"><b>{money(plan["price"], lang)}</b>{t["month"]}<small>{t["tax_included"]}</small></p>'
                f'<p class="line">{t["plan_lines"][plan_id]}</p>{facts(plan)}{action}</article>')

    teams = plans["teams"]
    teams_values = {"included": teams["members_included"], "member": money(teams["member_price"], lang),
                    "departments": teams["departments"], "devices": teams["devices"],
                    "memories": _count(teams["memories_month"], lang), "storage": _storage(teams["storage_mb"], lang),
                    "queries": _count(teams["queries_day"], lang)}
    teams_facts = "".join(f"<li>{line.format(**teams_values)}</li>" for line in t["teams_features"])
    tiers = "".join(f'<article class="card2"><h3>{name}</h3><p>{text}</p></article>' for name, text in t["teams_tiers"])
    parts = "".join(f'<article class="card2 rise"><h3>{name}</h3><p>{text}</p></article>' for name, text in t["parts"])

    # The configurator, drawn with DEFAULT so it reads right before the script runs.
    c = DEFAULT
    q = quote(c, CATALOG)
    business = plans[c["plan"]]["segment"] == "business"

    def only(segment: str) -> str:
        return f' data-segment="{segment}"' + ("" if (segment == "business") == business else " hidden")

    segment = "".join(_choice("segment", value, t["segments"][value], (value == "business") == business)
                      for value in ("personal", "business"))
    presets = "".join(f'<button type="button" data-preset="{name}">{t["preset_names"][name]}'
                      f'<small>{t["preset_lines"][name]}</small></button>' for name in PRESETS)
    plan_choices = "".join(
        f'<span{only(plans[plan_id]["segment"])}>'
        + _choice("plan", plan_id, f'{t["plan_names"][plan_id]} · {money(plans[plan_id]["price"], lang)}',
                  plan_id == c["plan"]) + "</span>" for plan_id in plans)
    plan_now = plans[c["plan"]]
    quota = t["quota"].format(memories=_count(plan_now["memories_month"], lang),
                              storage=_storage(plan_now["storage_mb"], lang),
                              queries=_count(plan_now["queries_day"], lang), devices=_count(plan_now["devices"], lang))
    step1 = (f'<fieldset><legend>1. {t["steps"][0]}</legend><div class="choices" role="radiogroup" '
             f'aria-label="{t["plan"]}">{plan_choices}</div><p class="note" id="q-quota">{quota}</p><div class="fields">'
             + _number("members", t["members"], c["members"], "members", only("business"))
             + _number("devices", t["devices"], c["devices"], "devices")
             + f'</div><label class="check"{only("business")}><input type="checkbox" name="infrastructure" '
               f'id="f-infrastructure"{" checked" if c["infrastructure"] else ""}> {t["infrastructure"]} · '
               f'{money(CATALOG["addons"]["infrastructure"]["price"], lang)}{t["month"]}</label></fieldset>')
    brain = c["brain"]
    hybrid = "" if brain["where"] == "hybrid" else " hidden"
    custom = "" if brain["profile"] == "custom" else " hidden"
    places = [(value, t["where"][value]) for value in ("local", "api", "cloud")]
    tier_names = [(value, t["profiles"][value]) for value in TIERS]
    step2 = (f'<fieldset><legend>2. {t["steps"][1]}</legend><div class="choices">'
             + "".join(_choice("where", value, t["where"][value], value == brain["where"], t["where_hints"][value],
                               "where") for value in WHERE)
             + '</div><div class="fields" data-hybrid' + hybrid + ">"
             + "".join(_select(f"role_where_{role}", t["roles"][role], places, brain["roles"][role]) for role in ROLES)
             + "</div></fieldset>")
    step3 = (f'<fieldset><legend>3. {t["steps"][2]}</legend><div class="choices">'
             + "".join(_choice("profile", value, t["profiles"][value], value == brain["profile"],
                               t["profile_hints"][value], "profiles") for value in PROFILES)
             + '</div><div class="fields" data-custom' + custom + ">"
             + "".join(_select(f"role_tier_{role}", t["roles"][role], tier_names, brain["tiers"][role])
                       for role in ROLES)
             + "</div></fieldset>")
    step4 = (f'<fieldset><legend>4. {t["steps"][3]}</legend><div class="fields">'
             + _select("frequency", t["frequency"], [(v, t["frequencies"][v]) for v in FREQUENCIES], brain["frequency"])
             + _select("context", t["context"], [(v, t["contexts"][v]) for v in CONTEXTS], brain["context"])
             + _number("max_cycles", t["max_cycles"], brain["max_cycles"], "max_cycles")
             + _number("concurrency", t["concurrency"], brain["concurrency"], "concurrency")
             + "</div></fieldset>")
    w = c["workers"]
    step5 = (f'<fieldset><legend>5. {t["steps"][4]}</legend><p class="note">{t["workers_hint"]}</p>'
             f'<label class="check" data-allow="workers" data-value="on"><input type="checkbox" name="workers_on" '
             f'id="f-workers_on"{" checked" if w["on"] else ""}> {t["workers_on"]}</label>'
             f'<div class="fields" data-workers{"" if w["on"] else " hidden"}>'
             + _select("workers_tier", t["workers_tier"], tier_names, w["tier"])
             + _number("workers_tasks", t["workers_tasks"], w["tasks"], "tasks")
             + _number("workers_minutes", t["workers_minutes"], w["minutes"], "minutes")
             + _number("workers_concurrency", t["workers_concurrency"], w["concurrency"], "workers_concurrency")
             + "</div></fieldset>")
    cloud = brain["where"] == "cloud" or (brain["where"] == "hybrid" and "cloud" in brain["roles"].values())
    g = c["budget"]
    step6 = (f'<fieldset><legend>6. {t["steps"][5]}</legend><div class="fields">'
             + _number("budget_brain", t["budget_brain"], g["brain"], "budget_brain",
                       " data-budget-brain" + ("" if cloud else " hidden"))
             + _number("budget_workers", t["budget_workers"], g["workers"], "budget_workers",
                       " data-budget-workers" + ("" if w["on"] else " hidden"))
             + _number("budget_daily", t["budget_daily"], g["daily"], "budget_daily",
                       " data-budget-daily" + ("" if cloud or w["on"] else " hidden"))
             + f'</div><p class="note" data-budget-none{"" if not (cloud or w["on"]) else " hidden"}>{t["budget_none"]}</p>'
             f'<p class="note">{t["charged"]}</p></fieldset>')
    problems = "".join(f"<li>{e(_say(item, 'problems', t, lang))}</li>" for item in q["problems"])
    notes = "".join(f"<li>{e(_say(item, 'notes', t, lang))}</li>" for item in q["notes"])
    estimate = []
    if q["managed"]["brain"]:
        estimate.append(t["estimate"].format(cycles=_count(q["estimate"]["cycles"], lang),
                                             cycle=money(q["estimate"]["cycle"], lang),
                                             month=money(q["estimate"]["brain"], lang)))
    if q["managed"]["workers"]:
        estimate.append(t["estimate_workers"].format(tasks=_count(q["estimate"]["tasks"], lang),
                                                     task=money(q["estimate"]["task"], lang),
                                                     month=money(q["estimate"]["workers"], lang)))
    soon = f' · {t["soon"]}'
    panel = (f'<aside class="quote" aria-labelledby="q-title"><h3 id="q-title">{t["result"]} '
             f'<span id="q-variant">{t["variants"][q["variant"]]}</span></h3>'
             f'<div aria-live="polite">{_rows(q, t, lang)}'
             f'<p class="max"><span>{t["maximum"]}</span><b id="q-max">{money(q["maximum"], lang)}</b>'
             f'<small id="q-tax">{t["tax_" + q["tax"]]}</small></p>'
             f'<p class="note" id="q-external"{"" if q["external"] else " hidden"}>{t["external"]}</p>'
             f'<p class="note" id="q-estimate"{"" if estimate else " hidden"}>{e(" ".join(estimate))}</p>'
             f'<ul class="problems" id="q-problems"{"" if problems else " hidden"}>{problems}</ul>'
             f'<ul class="notes" id="q-notes"{"" if notes else " hidden"}>{notes}</ul></div>'
             f'<label class="check" id="q-confirm-box"{"" if q["maximum"] else " hidden"}><input type="checkbox" '
             f'id="q-confirm"> <span id="q-confirm-text">{e(t["confirm"].format(max=money(q["maximum"], lang)))}'
             f'</span></label>'
             f'<div class="ctas"><button type="button" id="q-save"{"" if not q["maximum"] else " disabled"}>'
             f'{t["save"]}</button>'
             f'<a class="go small" href="/#connect" data-free-cta{"" if c["plan"] == "free" else " hidden"}>'
             f'{t["cta_free"]}</a>'
             f'<button type="button" disabled data-contract{"" if c["plan"] != "free" and not business else " hidden"}>'
             f'{t["contract"]}{soon}</button>'
             f'<button type="button" disabled data-ask{"" if business else " hidden"}>{t["ask_quote"]}{soon}</button>'
             f'</div><p class="note" id="q-saved" role="status" hidden></p>'
             f'<p class="fine left">{e(t["simulation"].format(version=CATALOG["version"]))}</p></aside>')
    configurator = (f'<form id="cfg" class="configurator" novalidate><div>'
                    f'<noscript><p class="note">{t["noscript"]}</p></noscript>'
                    f'<div class="choices" role="radiogroup" aria-label="{t["segment"]}">{segment}</div>'
                    f'<p class="note">{t["presets"]}</p><div class="presets">{presets}</div>'
                    f'{step1}{step2}{step3}{step4}{step5}{step6}'
                    # On a phone the breakdown comes after the form: this bar keeps the maximum in sight.
                    f'<a class="quote-bar" href="#q-title">{t["maximum"]} <b id="q-max-bar">{money(q["maximum"], lang)}'
                    f'</b></a></div>{panel}</form>')

    def example(name: str, config: dict) -> str:
        quoted = quote(config, CATALOG)
        title, text = t["examples"][name]
        external = f'<p class="note">{t["external"]}</p>' if quoted["external"] else ""
        return (f'<article class="card2 example rise" id="example-{name}"><h3>{title}</h3><p>{text}</p>'
                f'{_rows(quoted, t, lang)}<p class="total"><span>{t["maximum"]}</span>'
                f'<span><b>{money(quoted["maximum"], lang)}</b> <small>{t["tax_" + quoted["tax"]]}</small></span></p>'
                f'{external}<button type="button" class="ghost" data-example="{name}" hidden>{t["open_example"]}'
                f'</button></article>')

    examples = "".join(example(name, config) for name, config in EXAMPLES)
    promises = "".join(f'<article class="card2 rise"><h3>{name}</h3><p>{text}</p></article>'
                       for name, text in t["promises"])
    data = {"lang": lang, "catalog": CATALOG, "roles": list(ROLES), "personal": list(PERSONAL), "default": DEFAULT,
            "presets": PRESETS, "examples": dict(EXAMPLES),
            "values": {"where": list(WHERE), "places": ["local", "api", "cloud"], "profiles": list(PROFILES),
                       "tiers": list(TIERS), "frequencies": list(FREQUENCIES), "contexts": list(CONTEXTS)},
            "text": {key: t[key] for key in _SCRIPT_TEXT}}
    # A data block, never run: "<" is escaped so nothing in it can close the element.
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    body = (
        f'<div class="wrap"><div class="bar"><a class="logo" href="/" aria-label="INFINITO">{_LOGO}</a>'
        f'<span class="word">INFINITO</span><a class="plans" href="/memberships" aria-current="page">{t["nav_plans"]}</a>'
        f'<a class="enter" href="/memory">{t["enter"]}</a></div>'
        f'<header class="hero"><p class="eyebrow">{t["eyebrow"]}</p><h1>{t["hero_a"]}<span>{t["hero_b"]}</span></h1>'
        f'<p class="lead">{t["lead"]}</p><div class="actions"><a class="go" href="/#connect">{t["cta_free"]}</a>'
        f'<a class="more" href="#configurator">{t["cta_configure"]} ↓</a></div>'
        f'<p class="launch">{t["launch"]}</p></header></div>'
        f'<section id="plans"><div class="wrap"><h2>{t["plans_title"]}</h2><p class="sub">{t["plans_sub"]}</p>'
        f'<div class="plans-grid">{"".join(card(plan_id) for plan_id in PERSONAL)}</div>'
        f'<p class="fine">{t["subject"]}</p></div></section>'
        f'<section id="brain"><div class="wrap"><h2>{t["brain_title"]}</h2><p class="sub">{t["brain_lead"]}</p>'
        f'<div class="parts">{parts}</div><p class="fine" style="margin-top:1.2rem">{t["no_managed"]}</p></div></section>'
        f'<section id="teams"><div class="wrap"><h2>{t["teams_title"]}</h2><p class="sub">{t["teams_lead"]}</p>'
        f'<div class="teams"><article class="plan-card featured" id="plan-teams"><header><h3>{t["plan_names"]["teams"]}'
        f'</h3><i class="badge">{t["soon"]}</i></header><p class="price"><b>{money(teams["price"], lang)}</b>'
        f'{t["month"]}<small>{t["tax_excluded"]}</small></p><ul>{teams_facts}</ul>'
        f'<a class="go small" href="#configurator" data-plan="teams">{t["teams_cta"]}</a></article>'
        f'<div class="tiers">{tiers}<p class="fine left">{t["teams_apart"]}</p></div></div></div></section>'
        f'<section id="configurator"><div class="wrap"><h2>{t["cfg_title"]}</h2><p class="sub">{t["cfg_lead"]}</p>'
        f'{configurator}</div></section>'
        f'<section id="examples"><div class="wrap"><h2>{t["examples_title"]}</h2><p class="sub">{t["examples_sub"]}</p>'
        f'<div class="examples">{examples}</div></div></section>'
        f'<section id="promises"><div class="wrap"><h2>{t["promises_title"]}</h2><div class="cards">{promises}</div>'
        f'</div></section>'
        f'<footer><div class="wrap">INFINITO · {t["footer"]} · <a href="{REPO}">GitHub</a></div></footer>'
        f'<script type="application/json" id="m-data">{blob}</script><script>{SCRIPT}</script>')
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>INFINITO · {e(t["page_title"])}</title><meta name="description" content="{e(t["lead"])}">'
            f'<style>{base_style}{remote_home.STYLE}{STYLE}</style></head><body class="land"><main>{body}</main>'
            f'</body></html>')


def memberships_page(lang: str, base_style: str, headers: dict):
    from starlette.responses import HTMLResponse

    return HTMLResponse(page_html(lang, base_style),
                        headers=dict(headers, **{"Content-Security-Policy": POLICY, "Cache-Control": "public, max-age=300"}))
