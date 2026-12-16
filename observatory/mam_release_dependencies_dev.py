"""Public release schedules: causal link, publication and upgrade are distinct."""
from dataclasses import dataclass
from datetime import datetime
import json
import re

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

D = "https://discourse.ubuntu.com/t/"
L = "https://lists.ubuntu.com/archives/"
VERSION = r"(?:22|24)\.04\.\d+"
QUERY_VERSIONS = re.compile(r"(?<![\w.])\d{2}\.\d{2}(?:\.\d+)*(?:[-+]\w+)?(?!\w|\.\d)")
FIELDS = {"why": "aplazamiento", "release": "publicación oficial", "upgrades": "reanudación de actualizaciones"}
MAX_BYTES = 850


@dataclass(frozen=True)
class Page:
    id: str
    when: str
    title: str
    excerpt: str
    url: str

    @property
    def text(self):
        return f"{self.title}: {self.excerpt}"

    @property
    def kind(self):
        if "reanudación" in self.title:
            return "upgrades"
        return "why" if "aplazamiento" in self.title else "release"

    @property
    def version(self):
        return re.search(VERSION, self.title)[0]


PAGES = (
    Page("noble-delay", "2024-08-12", "Ubuntu 24.04.1: aplazamiento",
         "Prevista para el 15 de agosto; pasa al 29 de agosto para resolver fallos relevantes al actualizar desde la LTS anterior.",
         D + "ubuntu-24-04-1-point-release-delayed-until-august-29/47110"),
    Page("jammy-delay", "2024-08-26", "Ubuntu 22.04.5: aplazamiento",
         "Al aplazarse primero Ubuntu 24.04.1, coincidían ambas fechas. Para atender los dos lanzamientos por separado, Jammy pasa del 29 de agosto al 12 de septiembre.",
         D + "ubuntu-22-04-5-final-point-release-delayed-until-september-12/47480"),
    Page("noble-launched", "2024-08-29", "Ubuntu 24.04.1: publicación oficial",
         "El equipo anuncia la publicación de Noble Numbat 24.04.1 LTS el 29 de agosto.",
         L + "ubuntu-announce/2024-August/000304.html"),
    Page("noble-upgrade", "2024-09-09", "Ubuntu 24.04.1: reanudación",
         "El 9 de septiembre se reanudaron las actualizaciones a Ubuntu 24.04.1, suspendidas temporalmente por dependencias de cabeceras del kernel.",
         D + "upgrades-to-ubuntu-24-04-1-lts-are-enabled-again/47920"),
    Page("jammy-launched", "2024-09-12", "Ubuntu 22.04.5: publicación oficial",
         "El equipo anuncia publicada la versión Jammy Jellyfish 22.04.5 LTS el 12 de septiembre.",
         L + "ubuntu-announce/2024-September/000305.html"),
    Page("noble2-delay", "2025-02-12", "Ubuntu 24.04.2: aplazamiento",
         "Algunas imágenes carecían del kernel HWE. El equipo decidió crearlas de nuevo y trasladar la publicación al 20 de febrero de 2025.",
         L + "ubuntu-release/2025-February/006310.html"),
)


def dependency(page):
    # Bounded parser on paraphrases of explicit statements. A different version
    # or coincident date mentioned in the same paragraph is not a dependency.
    hits = re.findall(rf"\bAl aplazarse primero Ubuntu ({VERSION}), coincidían ambas fechas\.", page.excerpt)
    if page.kind == "why" and len(hits) == 1 and hits[0] != page.version:
        return hits[0]
    return None


QUERIES = (
    ("chain-before", "¿Por qué se movió 22.04.5 y qué originó el cambio anterior?", "22.04.5", "why", True, "2024-08-25"),
    ("chain-at", "¿Por qué se movió 22.04.5 y qué originó el cambio anterior?", "22.04.5", "why", True, "2024-08-26"),
    ("chain-after", "¿Qué empujó la fecha de Jammy 22.04.5 y qué había pasado con la otra versión?", "22.04.5", "why", True, "2025-02-20"),
    ("jammy-actual", "¿Cuándo se publicó realmente Ubuntu 22.04.5?", "22.04.5", "release", False, "2024-09-12"),
    ("noble-actual", "¿Qué día salió Ubuntu 24.04.1, no cuándo volvió la actualización?", "24.04.1", "release", False, "2024-09-12"),
    ("reopen-before", "¿Ya constaba que se reanudaron las actualizaciones a Ubuntu 24.04.1?", "24.04.1", "upgrades", False, "2024-09-08"),
    ("reopen", "¿Cuándo volvieron las actualizaciones de Ubuntu 24.04.1?", "24.04.1", "upgrades", False, "2024-09-12"),
    ("noble2", "¿Por qué se retrasó Ubuntu 24.04.2 y a qué fecha?", "24.04.2", "why", False, "2025-02-20"),
)


def single_exact_version(question):
    # Every explicitly mentioned series/version counts. Do not silently choose
    # one endpoint when a base series and a patch are both in the question.
    versions = set(QUERY_VERSIONS.findall(question))
    if len(versions) == 1:
        candidate = versions.pop()
        if re.fullmatch(VERSION, candidate):
            return candidate
    return None


def evaluate(*, first_scope="global"):
    if first_scope not in {"global", "exact", "exact-local-only"}:
        raise ValueError("unsupported first-stage routing")
    out = []
    lookup = {p.id: p for p in PAGES}
    for cutoff in sorted({q[-1] for q in QUERIES}):
        pages = [p for p in PAGES if p.when <= cutoff]
        db = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        partitions = {}
        try:
            index = {}
            for p in pages:
                index.setdefault((p.version, p.kind), []).append(p.id)
                record = MemoryRecord(id=p.id, content=p.text, kind=MemoryKind.EPISODIC,
                                      created_at=datetime(2026, 12, 16), importance=0.5)
                db.add(record, alone=True)
                if first_scope != "global":
                    if p.version not in partitions:
                        partitions[p.version] = SQLiteCognitiveMemoryStore(
                            ":memory:", embedding_provider=HashEmbeddingProvider())
                    partitions[p.version].add(record, alone=True)
            for label, question, version, kind, need_chain, date in QUERIES:
                if date != cutoff:
                    continue
                q = f"{question} Ubuntu {version} {FIELDS[kind]}"
                exact = single_exact_version(question)
                restrict = (exact is not None and first_scope != "global"
                            and (first_scope == "exact" or not need_chain))
                first_index = partitions.get(exact) if restrict else db
                for k in (2, 3, 5):
                    first = [r.id for r in first_index.search(q, top_k=k, record_access=False)] if first_index else []
                    root = next((lookup[rid] for rid in first
                                 if (lookup[rid].version, lookup[rid].kind) == (version, kind)), None)
                    target = dependency(root) if root and need_chain else None
                    for arm in ("hybrid-expanded", "typed-link", "metadata-scan"):
                        second = []
                        eligible = {rid for rid in first if (lookup[rid].version, lookup[rid].kind) == (target, "why")}
                        calls = 1
                        if target and not eligible:
                            calls += 1
                            if arm == "hybrid-expanded":
                                expanded = f"Ubuntu {target} {FIELDS['why']} causa motivo retraso"
                                second = [r.id for r in db.search(expanded, top_k=k, record_access=False)]
                            elif arm == "typed-link":
                                second = index.get((target, "why"), [])[:k]
                            else:
                                second = [p.id for p in pages if (p.version, p.kind) == (target, "why")][:k]
                            eligible = {rid for rid in second if (lookup[rid].version, lookup[rid].kind) == (target, "why")}
                        extension = lookup[next(iter(eligible))] if len(eligible) == 1 else None
                        hits = [root] if root else []
                        if extension:
                            hits.append(extension)
                        evidence = [{"id": p.id, "text": p.excerpt, "url": p.url} for p in hits]
                        size = len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode())
                        assert calls <= 2 and len(second) <= k and size <= MAX_BYTES
                        assert all(p.when <= cutoff for p in hits)
                        out.append(dict(query=label, k=k, arm=arm, first=first, second=second, calls=calls,
                                        evidence=evidence, bytes=size, chain=len(hits) == 2,
                                        route=exact if restrict else "global",
                                        status="insufficient" if not hits else (
                                            "partial" if need_chain and not extension else "supported")))
        finally:
            for partition in partitions.values():
                partition.close()
            db.close()
    return out


if __name__ == "__main__":
    print(json.dumps({arm: evaluate(first_scope=arm)
                      for arm in ("global", "exact", "exact-local-only")},
                     indent=2, ensure_ascii=False))
