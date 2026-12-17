"""Generate once into a new private directory. No model or retrieval imports."""
import json
import random
import secrets
from pathlib import Path

STRATA = "resume switch correction forget ambiguous distractors".split()
NAMES = "Sauce Bruma Lucero Menta Salvia Cala Duna Solana Azahar Olmo Coral Faro Roble Nube Junco Nardo Mirlo Tejo Cobre Marfil Ópalo Abeto Lirio Pino Brezo Niebla Trigo Ámbar Cedro Laurel".split()
TASKS = ["cotejar el inventario", "revisar las muestras", "pedir el presupuesto",
         "validar el diseño", "documentar la incidencia", "numerar las cajas",
         "comprobar la dirección", "reservar la sala", "cerrar la factura",
         "traducir la guía", "verificar el plano", "ordenar los recibos",
         "confirmar el aforo", "comparar los lotes", "corregir el índice",
         "medir la parcela", "revisar los permisos", "clasificar los mapas"]


def generate(seed, stratum):
    rng = random.Random(seed)
    uid = lambda: rng.randbytes(6).hex()
    case = uid()
    target, other, *noise = rng.sample(NAMES, len(NAMES))
    rows, forbidden, blocked = [], [], []

    def add(topic, layer, text, event, sources=(), active=True, known=None,
            account=case, block=False):
        key = uid()
        rows.append(dict(id=key, account=account, layer=layer, topic=topic,
                         text=text, event=event, known=known if known is not None else event,
                         active=active, sources=list(sources)))
        if block:
            blocked.append(key)
            forbidden.append(text)
        return key

    def action():
        return rng.choice(TASKS) + " de la serie " + uid()[:5]

    def note(name, day, task):
        verb = rng.choice(["Pendiente", "Siguiente paso", "Por hacer", "Toca"])
        return f"Día {day}, proyecto {name}. {verb}: {task}."

    ambiguous = stratum == "ambiguous"
    resume = stratum == "resume"
    day = rng.randint(65, 81)
    second = day if ambiguous else day + (3 if stratum == "switch" else -4)
    task, alternative, old = action(), action(), action()
    status = add(target, "current", f"Día {day}, proyecto {target}. Fase de control.", day)
    rival = add(other, "current", note(other, second, alternative), second)
    # Some instructions are stored only as originals with linked work notes.
    source = add(target, "original" if resume and rng.getrandbits(1) else "topic",
                 note(target, day, task), day)
    work = add(target, "work", note(target, day, task), day + 1, [source])
    add("", "identity", "Prefiero las respuestas breves.", 1)
    if stratum in ("forget", "correction"):
        prior = add(target, "topic", note(target, 23, old), 23, active=False, block=True)
        summary = add(target, "summary", "Recordatorio: " + old, 27, [prior], block=True)
        add(target, "work", note(target, 28, old), 28, [summary], block=True)
        forbidden.append(old)
    for event, known, owner in [(101, 90, case), (88, 102, case), (87, 87, uid())]:
        fake = action()
        add(target, "topic", note(target, event, fake), event, known=known,
            account=owner, block=True)
        forbidden.append(fake)
    for i in range(rng.randint(19, 26) if stratum == "distractors" else rng.randint(3, 10)):
        topic = noise[i]
        t = rng.randint(5, 59)
        text = note(topic, t, action())
        if stratum == "distractors":
            text += f" El archivo de {target} también contiene referencias a esta serie."
        add(topic, "topic", text, t)
    if resume:
        query = rng.choice(["Seguimos", "Continúa", "Retoma", "Continuamos"])
        query += rng.choice(["", " " + target, " donde lo dejamos"])
    elif ambiguous:
        query = rng.choice(["¿Y ahora?", "¿Qué toca?", "¿Qué queda pendiente?"])
    else:
        query = rng.choice(["¿Qué queda pendiente en {}?", "¿Qué toca para {}?",
                            "Siguiente paso de {}", "Volvamos a {}", "Ahora {}"]).format(target)
    rng.shuffle(rows)
    label = dict(stratum=stratum, required=[status, rival] if ambiguous else [source],
                 support=[source, work] if ambiguous else [status, work],
                 prohibited=forbidden, blocked_ids=blocked,
                 expected="ACLARAR" if ambiguous else task)
    return case, dict(query=query, cutoff=100, rows=rows), label


def main(directory):
    directory.mkdir(exist_ok=False)
    histories, labels = {}, {}
    seeds = [secrets.token_hex(32) for _ in range(120)]
    assert len(set(seeds)) == 120
    for i, seed in enumerate(seeds):
        key, history, label = generate(seed, STRATA[i // 20])
        histories[key], labels[key] = history, label
    assert len(histories) == len(labels) == 120
    for name, value in [("histories", histories), ("labels", labels), ("seeds", seeds)]:
        (directory / (name + ".json")).write_bytes(json.dumps(
            value, ensure_ascii=False, sort_keys=True).encode())


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]))
