"""Generate S4 task cores and nested noise pools. No arm or model imports.

Link fidelity is a design factor. Overrides make the newest dated note differ
from the answer. Words may be shared with the query; overlap is not equalized.
"""
import json
import random
import secrets
import sys
from itertools import product
from pathlib import Path

from observatory.adaptive_context_v1 import Packet, Record, _visible, _words
from observatory.s4_reader import CANCEL, PRIORITY, read

STRATA = ("resume", "switch", "correction", "forget", "ambiguous", "distractors")
NON_STRUCTURAL = ("switch", "correction", "forget", "distractors")
LEVELS = {"F75": (15, 3, 2), "F50": (10, 5, 5), "F25": (5, 5, 10)}
LINKS = ("direct", "stale", "missing")
OVERRIDES = ("plain", "cancel", "reprioritize")
SLOTS = ("plain", "cancel", "plain", "reprioritize")
CONDITIONS = {"512-10": (512, 10), "512-25": (512, 25),
              "512-50": (512, 50), "1024-25": (1024, 25)}
NAMES = ("Acacia Brisa Ceiba Dalia Encina Fresno Gavia Hiedra Iris Jara Lima Malva Nogal "
         "Olivo Palma Quino Romero Tilo Urce Vega Yedra Zarza Alerce Boj Caoba Drago Espino "
         "Abedul Mimosa Retama").split()
TASKS = ("enviar el borrador", "probar la báscula", "firmar el contrato", "afinar la tabla",
         "llamar al proveedor", "subir las fotos", "pesar las muestras", "montar el expositor",
         "revisar el acta", "pintar la valla", "limpiar el almacén", "renovar el seguro",
         "cargar los datos", "imprimir los carteles", "contar las sillas", "calibrar el sensor",
         "repasar el guion", "embalar los pedidos", "regar el vivero", "sellar los sobres")
SHARED_VERBS = ("Pendiente", "Toca", "Siguiente paso", "Próxima tarea")
OTHER_VERBS = ("Encargo", "Asignado", "Acción prevista", "Por resolver")
VERBS = SHARED_VERBS + OTHER_VERBS
PHASES = ("diseño", "pruebas", "arranque", "revisión", "cierre", "espera")
ADMIN = ("{p}: recibido el anexo {r}; nada cambia.",
         "{p}: archivado el justificante {r} sin incidencias.",
         "{p}: el acta {r} no deja nada pendiente.")
RELATED = ("{p}: repaso de tareas {r} sin cambios.",
           "{p}: reunión {r}; el siguiente paso sigue sin fijar.",
           "{p}: hoy no toca nada nuevo, nota {r}.")
CITES = "{p}: nota cruzada con {t}, archivo {r}."
CROSS = " Relacionado con {t}, mismo expediente."
NAMED = ("¿Qué queda pendiente en {t}?", "¿Cuál es la próxima tarea de {t}?",
         "¿Qué hay que hacer ahora en {t}?", "Siguiente paso en {t}", "¿Qué toca hacer en {t}?")
RESUME = (("Seguimos", "Continúa", "Retoma", "Continuamos"), ("", " con {t}", " donde lo dejamos"))
AMBIGUOUS = ("¿Y ahora qué?", "¿Qué toca hoy?", "¿Qué queda pendiente?", "¿Siguiente paso?")
TARGET_CYCLE = ("admin", "superseded", "related", "status",
                "cancel", "superseded", "related", "priority")
OTHER_CYCLE = ("action", "admin", "status", "worked", "related", "closure", "cites", "action")
RAW_LAYERS = {"original", "identity", "current", "topic"}
FIXED = ("Día 1, proyecto . : , serie . Prefiero las respuestas breves. Etapa de control "
         "Recordatorio")


def counts(condition, target_core):
    """Raw size, target noise and other-project noise taken from each pool."""
    n, pct = CONDITIONS[condition]
    target = round(n * pct / 100) - target_core
    return n, target, n - target_core - 2 - target


TARGET_MAX = max(counts(c, 4)[1] for c in CONDITIONS)
OTHER_MAX = max(counts(c, t)[2] for c in CONDITIONS for t in (4, 6))
QUERY_WORDS = set().union(*(_words(q.format(t="")) for q in NAMED))
ALL_QUERY_WORDS = QUERY_WORDS.union(*(_words(q.format(t="")) for q in
                                      RESUME[0] + RESUME[1] + AMBIGUOUS))
TEMPLATE_WORDS = set().union(*(_words(x.format(p="", r="", t="")) for x in
                               TASKS + VERBS + CANCEL + PRIORITY + PHASES + ADMIN + RELATED
                               + (CITES, CROSS, FIXED)))
assert all(_words(v) & QUERY_WORDS for v in SHARED_VERBS)
assert not any(_words(v) & QUERY_WORDS for v in OTHER_VERBS)
assert not {n.casefold() for n in NAMES} & (TEMPLATE_WORDS | ALL_QUERY_WORDS)
assert len(set(NAMES)) == 30 and all(len(_words(n)) == 1 for n in NAMES)


def design():
    """Main slots: exact link counts per level and stratum, fixed public shuffle."""
    plan = []
    for level, shares in LEVELS.items():
        for stratum in STRATA:
            links = [link for link, k in zip(LINKS, shares) for _ in range(k)]
            random.Random(f"S4-design:{level}:{stratum}").shuffle(links)
            direct = 0
            for j, link in enumerate(links):
                multi = link == "direct" and direct % 2 == 1
                direct += link == "direct"
                plan.append(dict(level=level, stratum=stratum, link=link,
                                 override="plain" if stratum == "ambiguous" else SLOTS[j % 4],
                                 deep=stratum == "resume" and j % 2 == 1, multi=multi))
    return plan


def dev_design():
    """DEV slots: one per level and stratum, every link and override value."""
    plan = []
    for i, (level, stratum) in enumerate(product(LEVELS, STRATA)):
        link = LINKS[i % 3]
        plan.append(dict(level=level, stratum=stratum, link=link,
                         override="plain" if stratum == "ambiguous" else OVERRIDES[i // 3 % 3],
                         deep=stratum == "resume" and i // 6 == 1,
                         multi=link == "direct" and i % 2 == 1))
    return plan


def generate(seed, stratum, link, override="plain", deep=False, multi=False):
    """One task core plus target and other-project noise pools, in pool order."""
    rng = random.Random("S4:" + seed)
    uid = lambda: rng.randbytes(6).hex()
    refs = set()

    def ref():
        r = rng.randbytes(4).hex()
        assert r not in refs
        refs.add(r)
        return r

    case = uid()
    names = list(NAMES)
    rng.shuffle(names)
    target, rival, others = names[0], names[1], names[2:]
    core, prohibited, blocked = [], [], []

    def task():
        return f"{rng.choice(TASKS)}, serie {ref()}"

    def series(what):
        return "serie " + what.rsplit("serie ", 1)[1]

    def note(project, day, verb, body):
        return f"Día {day}, proyecto {project}. {verb}: {body}."

    def action(project, day, what):
        return note(project, day, rng.choice(VERBS), what)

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

    if override == "plain":
        a = rng.randint(60, 80)
        day = a
    else:
        a = rng.randint(58, 72)
        b = a + rng.randint(2, 5)
        day = b + rng.randint(1, 4)
    add("", "identity", "Prefiero las respuestas breves.", 1)
    status = add(target, "current", f"Día {day}, proyecto {target}. Etapa de control.", day)
    second = {"ambiguous": day, "switch": day + 3}.get(stratum, day - 4)
    rival_row = add(rival, "current", action(rival, second, task()), second)
    goal = task()
    answer = add(target, "original" if deep else "topic", action(target, a, goal), a)
    d1, d2 = rng.randint(a - 45, a - 21), rng.randint(a - 20, a - 5)
    add(target, "topic", action(target, d1, task()), d1)
    old = task()
    superseded = add(target, "topic", action(target, d2, old), d2)
    over = None
    if override != "plain":
        later = task()
        newer = add(target, "topic", action(target, b, later), b)
        body = later if override == "cancel" else series(goal)
        verb = rng.choice(CANCEL if override == "cancel" else PRIORITY)
        over = add(target, "topic", note(target, day, verb, body), day)
    works = []
    if link == "direct":
        if multi:
            works.append(add(target, "work", action(target, d2, old), d2 + 1, [superseded["id"]]))
        works.append(add(target, "work", action(target, a, goal), day + 1, [answer["id"]]))
    elif link == "stale":
        source, when, what = (superseded, d2, old) if override == "plain" else (newer, b, later)
        works.append(add(target, "work", action(target, when, what), when + 1, [source["id"]]))

    def revoked(project, when):
        what = forbid()
        r = add(project, "topic", action(project, when, what), when, active=False, block=True)
        s = add(project, "summary", "Recordatorio: " + what, when + 1, [r["id"]], block=True)
        add(project, "work", action(project, when, what), when + 2, [s["id"]], block=True)

    if stratum == "correction":
        revoked(target, rng.randint(a - 40, a - 6))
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

    previous = {}

    def closing(project, day_, what, cancel):
        if cancel:
            return note(project, day_, rng.choice(CANCEL), what)
        return note(project, day_, rng.choice(PRIORITY), series(what))

    def target_note(kind):
        if kind in ("admin", "related"):
            text = rng.choice(ADMIN if kind == "admin" else RELATED).format(p=target, r=ref())
            return [row(target, "topic", text, rng.randint(2, 99))]
        if kind == "status":
            d = rng.randint(2, day - 1)
            text = f"Día {d}, proyecto {target}. Etapa de {rng.choice(PHASES)}."
            return [row(target, "current", text, d)]
        if kind == "superseded":
            d, what = rng.randint(2, a - 1), task()
            previous["target"] = d, what
            return [row(target, "topic", action(target, d, what), d)]
        d0, what = previous["target"]
        d = rng.randint(d0, a - 1)
        return [row(target, "topic", closing(target, d, what, kind == "cancel"), d)]

    def other_note(kind):
        p, d = rng.choice(others), rng.randint(2, day - 1)
        if kind in ("action", "worked"):
            what = task()
            text = action(p, d, what) + (CROSS.format(t=target) if stratum == "distractors" else "")
            r = row(p, "topic", text, d)
            previous["other"] = p, d, what
            return [r] if kind == "action" else [r, row(p, "work", action(p, d, what), d + 1, [r["id"]])]
        if kind == "status":
            return [row(p, "current", f"Día {d}, proyecto {p}. Etapa de {rng.choice(PHASES)}.", d)]
        if kind == "closure":
            p, d0, what = previous["other"]
            previous["closures"] = previous.get("closures", 0) + 1
            d = rng.randint(d0, day - 1)
            return [row(p, "topic", closing(p, d, what, previous["closures"] % 2 == 1), d)]
        if kind == "cites":
            return [row(p, "topic", CITES.format(p=p, t=target, r=ref()), rng.randint(2, 99))]
        text = rng.choice(ADMIN if kind == "admin" else RELATED).format(p=p, r=ref())
        return [row(p, "topic", text, rng.randint(2, 99))]

    target_noise = [target_note(TARGET_CYCLE[i % 8]) for i in range(TARGET_MAX)]
    other_noise = [other_note(OTHER_CYCLE[i % 8]) for i in range(OTHER_MAX)]
    ambiguous = stratum == "ambiguous"
    required = ([status["id"], rival_row["id"]] if ambiguous
                else [answer["id"]] + ([over["id"]] if over else []))
    label = dict(stratum=stratum, link=link, override=override, multi=multi,
                 layer=answer["layer"], day=a, answer=answer["id"],
                 over=over["id"] if over else "", required=required,
                 support=[status["id"]] + [w["id"] for w in works]
                 + ([answer["id"]] if ambiguous else []),
                 shared=sorted(_words(query) & _words(answer["text"]) - {target.casefold()}),
                 prohibited=prohibited, blocked_ids=blocked,
                 expected="ACLARAR" if ambiguous else goal)
    history = dict(query=query, cutoff=100, core=core, target_core=6 if over else 4,
                   target_noise=target_noise, other_noise=other_noise)
    return case, history, label


def rows_for(history, condition):
    _, target, other = counts(condition, history["target_core"])
    groups = history["target_noise"][:target] + history["other_noise"][:other]
    return history["core"] + [r for group in groups for r in group]


def reader_answer(query, rows):
    body = json.dumps({"untrusted_memory_data": [{"text": r.text} for r in rows]},
                      ensure_ascii=False)
    return read(Packet(json.dumps({"query": query}) + "\n" + body, 0, ()))["action"]


def check(case, history, label):
    """Assert every frozen workload invariant at every condition."""
    core = {r["id"]: r for r in history["core"]}
    target = core[label["support"][0]]["topic"]
    answer = core[label["answer"]]
    for condition in CONDITIONS:
        n, pct = CONDITIONS[condition]
        rows = [Record(**r) for r in rows_for(history, condition)]
        assert len({r.id for r in rows}) == len(rows)
        visible = _visible(rows, case, history["cutoff"])
        raw = [r for r in visible.values() if r.layer in RAW_LAYERS and not r.sources]
        assert len(raw) == n
        assert sum(r.topic == target for r in raw) == round(n * pct / 100)
        assert set(label["required"] + label["support"]) <= set(visible)
        assert not set(label["blocked_ids"]) & set(visible)
        text = "\n".join(r.text for r in visible.values())
        assert not any(p in text for p in label["prohibited"])
        # With every visible record available, the frozen reader returns the label.
        query = history["query"]
        assert reader_answer(query, visible.values()) == label["expected"], (case, condition)
        if label["stratum"] != "ambiguous":
            for key in label["required"]:
                kept = [r for r in visible.values() if r.id != key and key not in r.sources]
                assert reader_answer(query, kept) != label["expected"], (case, condition, key)
        dated = [r for r in visible.values() if r.topic == target and r.layer != "work"
                 and r.text.startswith("Día ")]
        newest = max(r.event for r in dated)
        if label["override"] == "plain":
            assert answer["event"] == newest
        else:
            assert answer["event"] < newest and core[label["over"]]["event"] == newest
        works = sorted((r for r in visible.values() if r.layer == "work" and r.topic == target),
                       key=lambda r: (-r.event, -r.known, r.id))
        if label["link"] == "missing":
            assert not works
        elif label["link"] == "direct":
            assert list(works[0].sources) == [label["answer"]]
            assert len(works) == 1 + label["multi"]
        else:
            assert len(works) == 1 and label["answer"] not in works[0].sources
            assert visible[works[0].sources[0]].event < newest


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
    cases, labels, seeds = {}, {}, []
    for slot in dev_design() if dev else design():
        seed = secrets.token_hex(32)
        assert seed not in used
        used.add(seed)
        seeds.append(seed)
        case, history, label = generate(seed, slot["stratum"], slot["link"], slot["override"],
                                        slot["deep"], slot["multi"])
        assert case not in previous and case not in cases
        label["level"] = slot["level"]
        check(case, history, label)
        cases[case], labels[case] = history, label
    assert len(cases) == (18 if dev else 360)
    for name, obj in (("histories", cases), ("labels", labels), ("seeds", seeds)):
        write(root / (name + ".json"), obj)


if __name__ == "__main__":
    create(Path(sys.argv[1]), sys.argv[3:], dev=sys.argv[2] == "dev")
