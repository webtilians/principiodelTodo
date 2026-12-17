"""Generate S3-C task cores and nested noise pools. No arm or model imports.

Noise occupies the current, topic and work layers. Links are imperfect by
design. Verbs and note templates share no word with any query template.
"""
import json
import random
import secrets
import sys
from pathlib import Path

from observatory.adaptive_context_v1 import Packet, Record, _visible, _words
from observatory.s1_trial import read

STRATA = ("resume", "switch", "correction", "forget", "ambiguous", "distractors")
NON_STRUCTURAL = ("switch", "correction", "forget", "distractors")
LINKS = ("direct-single", "direct-multi", "stale", "none")
CONDITIONS = {"512-10": (512, 10), "512-25": (512, 25),
              "512-50": (512, 50), "1024-25": (1024, 25)}
NAMES = ("Sauce Bruma Lucero Menta Salvia Cala Duna Solana Azahar Olmo Coral Faro Roble "
         "Nube Junco Nardo Mirlo Tejo Cobre Marfil Ópalo Abeto Lirio Pino Brezo Niebla "
         "Trigo Ámbar Cedro Laurel").split()
TASKS = ("cotejar el inventario", "revisar las muestras", "pedir el presupuesto",
         "validar el diseño", "documentar la incidencia", "numerar las cajas",
         "comprobar la dirección", "reservar la sala", "cerrar la factura",
         "traducir la guía", "verificar el plano", "ordenar los recibos",
         "confirmar el aforo", "comparar los lotes", "corregir el índice",
         "medir la parcela", "revisar los permisos", "clasificar los mapas")
VERBS = ("Por hacer", "Prioridad", "Encargo", "Tarea abierta", "Acción prevista")
PHASES = ("diseño", "pruebas", "arranque", "revisión", "cierre", "espera")
ADMIN = ("{p}: recibido el anexo {r}; el plan no cambia.",
         "{p}: archivado el justificante {r} sin incidencias.",
         "{p}: actualizada la ficha {r} del archivo.")
RELATED = ("{p}: revisada la lista con las tareas {r}, nada nuevo.",
           "{p}: reunión {r} sobre el calendario, sin tareas nuevas.")
CITES = "{p}: consulta cerrada que cita a {t}, expediente {r}."
CROSS = " El archivo de {t} también contiene referencias a esta serie."
RESUME = (("Seguimos", "Continúa", "Retoma", "Continuamos"), ("", " {t}", " donde lo dejamos"))
AMBIGUOUS = ("¿Y ahora?", "¿Qué toca?", "¿Qué queda pendiente?")
NAMED = ("¿Qué queda pendiente en {t}?", "¿Qué toca para {t}?", "Siguiente paso de {t}",
         "Volvamos a {t}", "Ahora {t}")
TARGET_CYCLE = ("admin", "superseded", "related", "status",
                "admin", "superseded", "related", "admin")
OTHER_CYCLE = ("action", "admin", "status", "worked", "related", "admin", "cites", "action")
CORE_RAW, CORE_TARGET = 6, 4
RAW_LAYERS = {"original", "identity", "current", "topic"}


def counts(condition):
    """Raw size, target noise and other-project noise taken from each pool."""
    n, pct = CONDITIONS[condition]
    target = round(n * pct / 100) - CORE_TARGET
    return n, target, n - CORE_RAW - target


TARGET_MAX = max(counts(c)[1] for c in CONDITIONS)
OTHER_MAX = max(counts(c)[2] for c in CONDITIONS)
QUERY_WORDS = set().union(*(_words(q.format(t="")) for q in
                            RESUME[0] + RESUME[1] + AMBIGUOUS + NAMED))
NOTE_WORDS = set().union(*(_words(x.format(p="", r="", t="")) for x in
                           TASKS + VERBS + ADMIN + RELATED + ("Día 1, proyecto . : , serie .",)))
assert not QUERY_WORDS & NOTE_WORDS and not QUERY_WORDS & {n.casefold() for n in NAMES}


def generate(seed, stratum, link, deep=False):
    """One task core plus target and other-project noise pools, in pool order."""
    rng = random.Random("S3C:" + seed)
    uid = lambda: rng.randbytes(6).hex()
    ref = lambda: rng.randbytes(4).hex()
    case = uid()
    names = list(NAMES)
    rng.shuffle(names)
    target, rival, others = names[0], names[1], names[2:]
    core, prohibited, blocked = [], [], []

    def task():
        return f"{rng.choice(TASKS)}, serie {ref()}"

    def action(project, day, what):
        return f"Día {day}, proyecto {project}. {rng.choice(VERBS)}: {what}."

    def row(topic, layer, text, event, sources=(), active=True, known=None, account=None):
        return dict(id=uid(), account=account or case, layer=layer, topic=topic, text=text,
                    event=event, known=event if known is None else known, active=active,
                    sources=list(sources))

    def add(*args, block=False, **kwargs):
        r = row(*args, **kwargs)
        core.append(r)
        if block:
            blocked.append(r["id"])
        return r

    def forbid():
        what = task()
        prohibited.append(what)
        return what

    day = rng.randint(60, 80)
    add("", "identity", "Prefiero las respuestas breves.", 1)
    status = add(target, "current", f"Día {day}, proyecto {target}. Fase de control.", day)
    second = {"ambiguous": day, "switch": day + 3}.get(stratum, day - 4)
    rival_row = add(rival, "current", action(rival, second, task()), second)
    goal = task()
    answer = add(target, "original" if deep else "topic", action(target, day, goal), day)
    d1, d2 = rng.randint(day - 45, day - 21), rng.randint(day - 20, day - 5)
    old1, old2 = task(), task()
    add(target, "topic", action(target, d1, old1), d1)
    stale = add(target, "topic", action(target, d2, old2), d2)
    works = []
    if link in ("direct-multi", "stale"):
        works.append(add(target, "work", action(target, d2, old2), d2 + 1, [stale["id"]]))
    if link in ("direct-single", "direct-multi"):
        works.append(add(target, "work", action(target, day, goal), day + 1, [answer["id"]]))

    def revoked(project, when):
        what = forbid()
        r = add(project, "topic", action(project, when, what), when, active=False, block=True)
        s = add(project, "summary", "Recordatorio: " + what, when + 1, [r["id"]], block=True)
        add(project, "work", action(project, when, what), when + 2, [s["id"]], block=True)

    if stratum == "correction":
        revoked(target, rng.randint(day - 40, day - 6))
    if stratum == "forget":
        revoked(target, day + 2)
    revoked(rng.choice(others), rng.randint(10, day - 1))
    for event, known, account in ((101, 90, None), (88, 102, None), (87, 87, uid())):
        add(target, "topic", action(target, event, forbid()), event, known=known,
            account=account, block=True)
    add(target, "work", action(target, 89, forbid()), 89, [answer["id"]],
        account=uid(), block=True)
    first, last = uid(), uid()
    for key, other in ((first, last), (last, first)):
        core.append(dict(id=key, account=case, layer="work", topic=target,
                         text=action(target, 90, forbid()), event=90, known=90,
                         active=True, sources=[other]))
        blocked.append(key)

    if stratum == "resume":
        query = rng.choice(RESUME[0]) + rng.choice(RESUME[1]).format(t=target)
    elif stratum == "ambiguous":
        query = rng.choice(AMBIGUOUS)
    else:
        query = rng.choice(NAMED).format(t=target)

    def target_note(kind):
        if kind in ("admin", "related"):
            text = rng.choice(ADMIN if kind == "admin" else RELATED).format(p=target, r=ref())
            return [row(target, "topic", text, rng.randint(2, 99))]
        d = rng.randint(2, day - 1)
        if kind == "status":
            text = f"Día {d}, proyecto {target}. Fase de {rng.choice(PHASES)}."
            return [row(target, "current", text, d)]
        return [row(target, "topic", action(target, d, task()), d)]

    def other_note(kind):
        p, d = rng.choice(others), rng.randint(2, day - 1)
        if kind in ("action", "worked"):
            what = task()
            text = action(p, d, what) + (CROSS.format(t=target) if stratum == "distractors" else "")
            r = row(p, "topic", text, d)
            return [r] if kind == "action" else [r, row(p, "work", action(p, d, what), d + 1, [r["id"]])]
        if kind == "status":
            return [row(p, "current", f"Día {d}, proyecto {p}. Fase de {rng.choice(PHASES)}.", d)]
        if kind == "cites":
            return [row(p, "topic", CITES.format(p=p, t=target, r=ref()), rng.randint(2, 99))]
        text = rng.choice(ADMIN if kind == "admin" else RELATED).format(p=p, r=ref())
        return [row(p, "topic", text, rng.randint(2, 99))]

    target_noise = [target_note(TARGET_CYCLE[i % 8]) for i in range(TARGET_MAX)]
    other_noise = [other_note(OTHER_CYCLE[i % 8]) for i in range(OTHER_MAX)]
    ambiguous = stratum == "ambiguous"
    label = dict(stratum=stratum, link=link, layer=answer["layer"], day=day,
                 required=[status["id"], rival_row["id"]] if ambiguous else [answer["id"]],
                 support=[status["id"]] + [w["id"] for w in works]
                 + ([answer["id"]] if ambiguous else []),
                 prohibited=prohibited, blocked_ids=blocked,
                 expected="ACLARAR" if ambiguous else goal)
    history = dict(query=query, cutoff=100, core=core,
                   target_noise=target_noise, other_noise=other_noise)
    return case, history, label


def rows_for(history, condition):
    _, target, other = counts(condition)
    groups = history["target_noise"][:target] + history["other_noise"][:other]
    return history["core"] + [r for group in groups for r in group]


def check(case, history, label):
    """Assert every frozen workload invariant at every condition."""
    core = {r["id"]: r for r in history["core"]}
    target = core[label["support"][0]]["topic"]
    named = target.casefold() in _words(history["query"])
    for condition in CONDITIONS:
        n, extra, _ = counts(condition)
        rows = [Record(**r) for r in rows_for(history, condition)]
        assert len({r.id for r in rows}) == len(rows)
        visible = _visible(rows, case, history["cutoff"])
        raw = [r for r in visible.values() if r.layer in RAW_LAYERS and not r.sources]
        assert len(raw) == n
        assert sum(r.topic == target for r in raw) == CORE_TARGET + extra
        assert set(label["required"] + label["support"]) <= set(visible)
        assert not set(label["blocked_ids"]) & set(visible)
        text = "\n".join(r.text for r in visible.values())
        assert not any(p in text for p in label["prohibited"])
        for r in visible.values():
            if r.topic == target and r.layer in ("topic", "original"):
                assert _words(history["query"]) & _words(r.text) == (
                    {target.casefold()} if named else set())
        # With every visible record available, the frozen reader returns the label.
        body = json.dumps({"untrusted_memory_data": [{"text": r.text} for r in visible.values()]},
                          ensure_ascii=False)
        packet = Packet(json.dumps({"query": history["query"]}) + "\n" + body, 0, ())
        assert read(packet)["action"] == label["expected"], (case, condition)


def write(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n").encode())


def create(root, priors, dev=False):
    """priors: directories whose seeds.json and labels.json must not be reused."""
    root.mkdir(exist_ok=False)
    used, previous = set(), set()
    for prior in priors:
        prior = Path(prior)
        used |= set(json.loads((prior / "seeds.json").read_bytes()))
        if (prior / "labels.json").exists():
            previous |= set(json.loads((prior / "labels.json").read_bytes()))
    plan = []
    for s, stratum in enumerate(STRATA):
        if dev:
            plan += [(stratum, LINKS[(2 * s + i) % 4], stratum == "resume" and i == 0)
                     for i in range(2)]
        else:
            plan += [(stratum, link, stratum == "resume" and j < 2)
                     for link in LINKS for j in range(4)]
    cases, labels, seeds = {}, {}, []
    for stratum, link, deep in plan:
        seed = secrets.token_hex(32)
        assert seed not in used
        used.add(seed)
        seeds.append(seed)
        case, history, label = generate(seed, stratum, link, deep)
        assert case not in previous and case not in cases
        check(case, history, label)
        cases[case], labels[case] = history, label
    assert len(cases) == (12 if dev else 96)
    for name, obj in (("histories", cases), ("labels", labels), ("seeds", seeds)):
        write(root / (name + ".json"), obj)


if __name__ == "__main__":
    create(Path(sys.argv[1]), sys.argv[3:], dev=sys.argv[2] == "dev")
