"""M2 CONFIRM: the protocol's gates (docs/INFINITO_M2_LAYERED_MEMORY_PROTOCOL_2026-11-24.md, «Puertas») from what the
harness saved in artifacts/m2/confirm. Written after CONFIRM ran, because the frozen harness has no command for the
gates; it only reads the saved rows, and it uses the harness's own paired bootstrap. Run from the repository's root:

    python observatory/m2_confirm_gates.py

It writes artifacts/m2/confirm/gates.json. Three choices the protocol leaves open, none of which changes a verdict
(docs/INFINITO_M2_LAYERED_MEMORY_RESULTS_2026-11-30.md): the F1 of a type covers its set questions, and number
questions are reported apart (and, for S, also as 1/0); non-inferiority is read on the point difference; H2 compares
different questions at 2 and 20 years, so it resamples personas rather than pairing questions."""
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, ".")
from observatory import m2_generator as gen  # noqa: E402
from observatory import m2_layered_memory as m2  # noqa: E402

OUT = Path("artifacts/m2/confirm")
B = 1024
seeds = [s[:8] for s in gen.personas()["confirm"]]


def rows(name):
    found = []
    for p in seeds:
        text = (OUT / p / name).read_text(encoding="utf-8")
        found += [json.loads(line) for line in text.splitlines() if line.strip()]
    return found


s1, s2, fg = rows("stage1.jsonl"), rows("stage2.jsonl"), rows("forget.jsonl")


def boot(stat_by_persona_items, people, seed=m2.SEED, draws=m2.BOOTSTRAP):
    """Point value and 95 % interval of a statistic computed on a list of personas, resampled with replacement."""
    rng = random.Random(seed)
    found = sorted(stat_by_persona_items([rng.choice(people) for _ in people]) for _ in range(draws))
    return (round(stat_by_persona_items(people), 2), round(found[int(0.025 * draws)], 2),
            round(found[int(0.975 * draws) - 1], 2))


def pairs(data, x_arm, a_arm, value, **where):
    """{persona: [(x, a)]} pairing the two arms on the same question (persona, prefix, qid, budget)."""
    keyed = {}
    for r in data:
        if all(r.get(k) == v for k, v in where.items()) and r["arm"] in (x_arm, a_arm):
            v = value(r)
            if v is None:
                continue
            keyed.setdefault((r["persona"], r["prefix"], r["qid"], r.get("budget")), {})[r["arm"]] = float(v)
    out = {}
    for (p, *_), arms in keyed.items():
        if x_arm in arms and a_arm in arms:
            out.setdefault(p, []).append((arms[x_arm], arms[a_arm]))
    return out


def mean_of(data, arm, value, **where):
    """{persona: [values]} for one arm."""
    out = {}
    for r in data:
        if r["arm"] == arm and all(r.get(k) == v for k, v in where.items()):
            v = value(r)
            if v is not None:
                out.setdefault(r["persona"], []).append(float(v))
    return out


def pooled(by_persona, chosen):
    vals = [v for p in chosen for v in by_persona.get(p, [])]
    return 100 * sum(vals) / len(vals)


full = lambda r: r["full"]  # noqa: E731
evid = lambda r: r["evidence"]  # noqa: E731
f1_sets = lambda r: r.get("f1")  # noqa: E731  (set questions only; number questions have no F1)
f1_all = lambda r: r["f1"] if "f1" in r else (1.0 if r.get("correct") else 0.0)  # noqa: E731
abst = lambda r: r.get("correct") if r["kind"] == "A" else None  # noqa: E731
num = lambda r: (1.0 if r["correct"] else 0.0) if ("correct" in r and r["kind"] != "A") else None  # noqa: E731

g = {}


def diff(name, data, x, a, value, **where):
    g[name] = m2.paired(pairs(data, x, a, value, **where))
    return g[name]


# --- H1 (20 years, B = 1,024) ---
diff("H1.1 cobertura completa S, L−A0", s1, "L", "A0", full, kind="S", prefix=20, budget=B)
diff("H1.2 F1 S, L−A0", s2, "L", "A0", f1_sets, kind="S", prefix=20)
diff("H1.2b F1 S con números como 1/0, L−A0", s2, "L", "A0", f1_all, kind="S", prefix=20)
for k in "DTC":
    diff(f"H1.3 F1 {k}, L−A0", s2, "L", "A0", f1_sets, kind=k, prefix=20)
diff("H1.3 evidencia D, L−A0", s1, "L", "A0", evid, kind="D", prefix=20, budget=B)
diff("H1.4 abstención A, L−A0", s2, "L", "A0", abst, kind="A", prefix=20)

# --- H2 (full coverage of S, B = 1,024): different questions at 2 and 20 years, so resampled by persona ---
cov = {(arm, pre): mean_of(s1, arm, full, kind="S", prefix=pre, budget=B) for arm in ("A0", "L") for pre in (2, 20)}
g["H2.1 A0 2 años − A0 20 años"] = boot(lambda ch: pooled(cov["A0", 2], ch) - pooled(cov["A0", 20], ch), seeds)
g["H2.2 L 20 años − L 2 años"] = boot(lambda ch: pooled(cov["L", 20], ch) - pooled(cov["L", 2], ch), seeds)
g["H2.3 ventaja(20) − ventaja(2)"] = boot(
    lambda ch: (pooled(cov["L", 20], ch) - pooled(cov["A0", 20], ch))
    - (pooled(cov["L", 2], ch) - pooled(cov["A0", 2], ch)),
    seeds)
g["H2 niveles"] = {f"{arm} {pre} años": round(pooled(v, seeds), 1) for (arm, pre), v in cov.items()}

# --- H3 (20 years) ---
for k in "SDTC":
    diff(f"H3 F1 {k}, L−A0+", s2, "L", "A0+", f1_sets, kind=k, prefix=20)
diff("H3 abstención, L−A0+", s2, "L", "A0+", abst, kind="A", prefix=20)
med = {arm: statistics.median(r["scored"] for r in s1 if r["arm"] == arm and r["prefix"] == 20 and r["budget"] == B)
       for arm in m2.ARMS}
g["H3 mediana registros puntuados (20 años, B 1024)"] = med
g["H3 L / A0+"] = round(med["L"] / med["A0+"], 4)

# --- L-barajada (no gate) and numbers (reported) ---
diff("control L−L-barajada, cobertura completa S", s1, "L", "L-barajada", full, kind="S", prefix=20, budget=B)
diff("números, acierto L−A0", s2, "L", "A0", num, prefix=20)

# --- every arm's level, phase 1 at each budget and prefix, and phase 2 ---
levels = {}
for pre in gen.PREFIXES:
    for b in m2.BUDGETS:
        for arm in m2.ARMS:
            for k in "SDTCA":
                chosen = [r for r in s1
                          if r["arm"] == arm and r["prefix"] == pre and r["budget"] == b and r["kind"] == k]
                if chosen:
                    levels[f"f1 cobertura completa {k} {pre}a B{b} {arm}"] = round(
                        100 * sum(r["full"] for r in chosen) / len(chosen), 1)
for pre in m2.STAGE2_PREFIXES:
    for arm in ("A0", "A0+", "L"):
        for k in "SDTC":
            v = [f1_sets(r) for r in s2 if r["arm"] == arm and r["prefix"] == pre and r["kind"] == k and "f1" in r]
            levels[f"f2 F1 {k} {pre}a {arm}"] = round(100 * sum(v) / len(v), 1) if v else None
        v = [r["correct"] for r in s2 if r["arm"] == arm and r["prefix"] == pre and r["kind"] == "A"]
        levels[f"f2 abstención {pre}a {arm}"] = round(100 * sum(v) / len(v), 1)
        v = [num(r) for r in s2 if r["arm"] == arm and r["prefix"] == pre and num(r) is not None]
        levels[f"f2 números {pre}a {arm} (n={len(v)})"] = round(100 * sum(v) / len(v), 1) if v else None
g["niveles"] = levels

# --- per persona, the decisive differences ---
per = {}
for p in seeds:
    one = lambda data, x, a, value, **w: m2.paired({p: pairs(data, x, a, value, **w).get(p, [])})  # noqa: E731
    per[p] = {"cobS L−A0": one(s1, "L", "A0", full, kind="S", prefix=20, budget=B).get("diff"),
              "F1 S L−A0": one(s2, "L", "A0", f1_sets, kind="S", prefix=20).get("diff"),
              "F1 S L−A0+": one(s2, "L", "A0+", f1_sets, kind="S", prefix=20).get("diff")}
g["por persona"] = per

# --- hard gates ---
checks = [r for r in fg if "checks" in r]
g["dura olvido"] = {"comprobaciones": len(checks), "con hallazgos": [r for r in checks if r["checks"]],
                    "respuestas": len([r for r in fg if "reply" in r])}
fid = {}
for line in (OUT / "run.log").read_text(encoding="utf-8").splitlines():
    for p in seeds:
        if p in line and '"citations"' in line:
            fid[p] = json.loads(line[line.index("{"):])
cit = sum(v["citations"] for v in fid.values())
names = sum(v["names"] for v in fid.values())
g["dura fidelidad"] = {"citas": cit, "válidas": round(sum(v["citations"] * v["valid"] for v in fid.values()) / cit, 4),
                       "nombres": names,
                       "inventados": round(sum(v["names"] * v["invented"] for v in fid.values()) / names, 5),
                       "por persona": fid}
trace = [r for r in s1 if not r.get("routes") and r["tokens"] > 0]
over = [r for r in s1 if r["tokens"] > r["budget"]]
in_s1 = {(r["persona"], r["qid"], r["arm"]) for r in s1 if r["budget"] == B}
missing = [r["qid"] for r in s2 if (r["persona"], r["qid"], r["arm"]) not in in_s1]
g["dura integridad"] = {"frozen": m2.frozen(), "filas fase 1": len(s1), "paquetes sin ruta": len(trace),
                        "paquetes sobre B": len(over), "filas fase 2 sin paquete en la traza de fase 1": len(missing)}
try:
    freeze = json.loads(Path("docs/INFINITO_M2_FREEZE.json").read_text(encoding="utf-8"))["models"]
    g["dura integridad"]["digests"] = {role: (m["name"], m2.model_digest(m["name"]) == m["digest"])
                                       for role, m in freeze.items()}
except OSError as error:
    g["dura integridad"]["digests"] = f"Ollama no responde: {type(error).__name__}"
g["filas"] = {"fase 1": len(s1), "fase 2": len(s2), "olvido": len(fg)}

(OUT / "gates.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in g.items() if k != "niveles"}, indent=1))
