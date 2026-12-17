"""Public calendar DEV control: infer co-reference, never supersession.

Public fields are transcribed/paraphrased into a tiny development fixture. No
publisher supplies a cross-source key here. This does not test field extraction
from arbitrary text, and the snapshot does not establish publication history.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
import re
import unicodedata

from infinito3.persistent_memory import HashEmbeddingProvider, SQLiteCognitiveMemoryStore
from infinito3.types import MemoryKind, MemoryRecord

ADESP = "https://calendario.adesp.es/"
CAP = 760


def fold(value):
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", ascii_value.lower()))


def identity(venue, discipline, season, series):
    discipline = {"dhi": "descenso", "downhill": "descenso"}.get(fold(discipline), fold(discipline))
    return (re.sub(r"^o ", "", fold(venue)), discipline, season, fold(series))


@dataclass(frozen=True)
class Doc:
    key: str
    publisher: str
    url: str
    title: str
    venue: str
    discipline: str
    season: int
    series: str
    day: str
    date_type: str
    master40: bool | None = None

    @property
    def signature(self):
        return identity(self.venue, self.discipline, self.season, self.series)

    @property
    def excerpt(self):
        category = " Incluye Máster 40." if self.master40 is True else ""
        return f"{self.title}. Fecha {self.day} ({self.date_type}).{category}"

    @property
    def text(self):
        return f"{self.excerpt} {signature_query(self.signature)}"


def signature_query(signature):
    venue, discipline, season, series = signature
    return f"{venue} {discipline} {season} {series}"


DOCS = (
    Doc("adesp-875", "adesp", ADESP + "competicion/campeonato-de-espana-btt-dhi-dh-molinos-o-paramo-c27-0875/",
        "Campeonato de España BTT DHI DH Molinos O Páramo", "O Páramo", "DHI", 2027,
        "Campeonato de España", "2027-05-09", "provisional"),
    Doc("adesp-agenda", "adesp", ADESP + "agenda/",
        "Agenda: Campeonato de España BTT DHI DH Molinos O Paramo", "O Paramo", "DHI", 2027,
        "Campeonato de España", "2027-05-09", "provisional"),
    Doc("esmtb-junio", "esmtb", "https://esmtb.com/el-campeonato-de-espana-de-xcm-y-las-copas-de-espana-de-xco-xcm-gravel-y-dh-2027-ya-tienen-fechas-y-sedes/",
        "Campeonato de España de Descenso DH Molinos O Páramo Lugo", "Páramo", "descenso", 2027,
        "Campeonato de España", "2027-05-30", "prensa de junio"),
    Doc("club-2026", "dhgteam", "https://www.dhgteam.es/dh-molinos-copa-de-espana-2026/",
        "DH Molinos Copa de España de BTT Descenso Páramo", "Páramo", "descenso", 2026,
        "Copa de España", "2026-04-26", "programa del club", True),
    Doc("adesp-872", "adesp", ADESP + "competicion/copa-de-espana-btt-xco-g-p-internacional-xco-penas-de-rodas-c27-0872/",
        "Copa de España BTT XCO Penas de Rodas Lugo", "Outeiro de Rei", "XCO", 2027,
        "Copa de España", "2027-05-08/2027-05-09", "provisional"),
    Doc("adesp-871", "adesp", ADESP + "competicion/copa-de-espana-btt-xcm-teruel-bike-festival-btt-c27-0871/",
        "Copa de España BTT XCM Teruel Bike Festival", "Teruel", "XCM", 2027,
        "Copa de España", "2027-05-02", "provisional"),
)


def evidence_key(doc):
    return doc.publisher, doc.signature, doc.day, doc.date_type, doc.master40


def evaluate():
    lookup = {d.key: d for d in DOCS}
    scopes = defaultdict(list)
    corpus = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
    partitions = {}
    try:
        # Relational routing links matching dimensions at index construction,
        # without requiring an exact shared publisher ID or using the date.
        for d in DOCS:
            scopes[d.signature].append(d.key)
        for signature in scopes:
            partitions[signature] = SQLiteCognitiveMemoryStore(":memory:", embedding_provider=HashEmbeddingProvider())
        for d in DOCS:
            for index in (corpus, partitions[d.signature]):
                index.add(MemoryRecord(id=d.key, content=d.text, kind=MemoryKind.EPISODIC,
                                       created_at=datetime(2026, 12, 16), importance=0.5), alone=True)
        national = identity("Páramo", "downhill", 2027, "Campeonato de España")
        cup = identity("Páramo", "descenso", 2026, "Copa de España")
        queries = (
            ("fecha-explicita", "¿Cuándo cae el Nacional DH Molinos O Páramo 2027?", national),
            ("fecha-parafrasis", "¿Qué fin de semana apunto para el Campeonato de España de descenso en Lugo en 2027?", national),
            ("master-2027", "¿Puedo apuntarme en Máster 40 al Nacional de DH Molinos 2027?", national),
            ("master-2026", "¿Admitió Máster 40 la Copa 2026 de DH Molinos en Páramo?", cup),
        )
        rows = []
        for label, question, signature in queries:
            # The known user scope is identical for all arms; first search is shared.
            query = f"{question} {signature_query(signature)}"
            for k in (2, 3, 5):
                initial = [r.id for r in corpus.search(query, top_k=k, record_access=False)]
                anchor = next((lookup[key] for key in initial if lookup[key].signature == signature), None)
                for arm in ("hybrid-expanded", "relations", "hybrid-filtered"):
                    second = []
                    chosen = []
                    if anchor:
                        expanded = f"{query} {anchor.title} {signature_query(anchor.signature)} fecha categoría"
                        if arm == "hybrid-expanded":
                            second_index = corpus
                        elif arm == "relations":
                            second_index = partitions[anchor.signature]
                        else:
                            # Stronger metadata-filtered hybrid: same partition and
                            # score, but route directly from supplied query scope.
                            second_index = partitions[signature]
                        second = [r.id for r in second_index.search(expanded, top_k=k, record_access=False)]
                        # Same evidence selection for all arms, independent of order
                        # of search hits and with publisher replays collapsed.
                        used = set()
                        for key in [anchor.key, *initial, *second]:
                            d = lookup[key]
                            if d.signature != signature or evidence_key(d) in used:
                                continue
                            used.add(evidence_key(d))
                            chosen.append(d)
                            if len(chosen) == 2:
                                break
                    evidence = [{"id": d.key, "url": d.url, "text": d.excerpt} for d in chosen]
                    size = len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode())
                    assert len(chosen) <= 2 and size <= CAP
                    assert len(initial) <= k and len(second) <= k
                    assert all(d.signature == signature for d in chosen)
                    dates = {d.date_type: d.day for d in chosen}
                    master40 = "verified-present" if any(d.master40 is True for d in chosen) else "unverified"
                    rows.append(dict(query=label, arm=arm, k=k, initial=initial, second=second,
                                     evidence=evidence, bytes=size, calls=1+int(anchor is not None),
                                     dates=dates, master40=master40,
                                     verified_supersession=False))
        return rows
    finally:
        corpus.close()
        for index in partitions.values():
            index.close()


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
