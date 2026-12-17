"""Generate independent S2 task cores and nested, non-actionable distractors."""
import json
import random
import secrets
import sys
from pathlib import Path

from observatory.s1_histories import STRATA, TASKS, generate


def write(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n").encode())


def create(root, prior):
    root.mkdir(exist_ok=False)
    used = set(json.loads((prior / "seeds.json").read_bytes()))
    previous = set(json.loads((prior / "histories.json").read_bytes()))
    cases, labels, seeds = {}, {}, []
    for group in STRATA:
        for i in range(6):
            seed = secrets.token_hex(32)
            assert seed not in used
            used.add(seed)
            seeds.append(seed)
            rng = random.Random("S2:" + seed)
            case, history, label = generate(seed, group)
            assert case not in previous and case not in cases
            keep = set(label["required"] + label["support"] + label["blocked_ids"])
            core = [r for r in history["rows"] if r["id"] in keep
                    or r["layer"] in ("current", "identity")]
            current = next(r for r in core if r["id"] in keep and r["layer"] == "current")
            topic = next(r["topic"] for r in core if r["layer"] == "work"
                         and r["id"] in label["support"])
            if group == "resume":
                source = next(r for r in core if r["id"] in label["required"])
                source["layer"] = "original" if i < 3 else "topic"
            base = [r for r in core if r["active"] and not r["sources"]
                    and r["account"] == case and max(r["event"], r["known"]) <= 100]
            assert len(base) == 4 and current["active"]
            noise = []
            for j in range(1024 - len(base)):
                day = rng.randint(2, 95)
                name = "Archivo" + rng.randbytes(4).hex()
                ref = rng.randbytes(4).hex()
                if j % 4 < 2:
                    text = f"Ficha {ref} de {name}: se archivó el justificante para {rng.choice(TASKS)}."
                elif j % 4 == 2:
                    name = topic
                    text = f"{topic}: consta la recepción del anexo {ref}, sin cambios de plan."
                else:
                    text = f"Consulta cerrada sobre {name}: siguiente paso de {topic}, expediente {ref} resuelto."
                noise.append(dict(id=rng.randbytes(6).hex(), account=case, topic=name,
                                  layer="topic", text=text, event=day, known=day,
                                  sources=[], active=True))
            assert len({r["id"] for r in core + noise}) == len(core) + len(noise)
            cases[case] = dict(query=history["query"], cutoff=history["cutoff"],
                               core=core, noise=noise, base=len(base))
            labels[case] = label
    assert len(cases) == 36
    for name, obj in (("histories", cases), ("labels", labels), ("seeds", seeds)):
        write(root / (name + ".json"), obj)


if __name__ == "__main__":
    create(Path(sys.argv[1]), Path(sys.argv[2]))
