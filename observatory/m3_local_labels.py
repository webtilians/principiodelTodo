"""M3, part B (docs/INFINITO_M3_LOCAL_LABELS_PROTOCOL_2026-11-29.md): the labels a local model gives each new memory,
once and week by week, and the arms that search with them, against flat RAG at the same token budget.

What is here does not depend on M2, so it is written and tested before M2's freeze commit:

- the seeds of M3's personas (2 DEV, 8 CONFIRM and 2 in reserve), none of them M2's;
- the incremental labeller: weeks in order, the list of labels that exist, the fixed instruction, the reading of the
  answer, one retry alone for a memory left without a valid label, and «sin-etiqueta» after that;
- the store of labels, each a derived record (origin inferred, citing its memory), with the forgetting cascade;
- the arms A0, A0+E, P, P+R and the P-barajada control, on any store, with their trace;
- the labeller's calls through INFINITO Desktop's window (cognition/local.py), as CONFIRM's labelling must go.

What comes from M2 at its freeze, and is not written here: the generator (personas, memories, questions and answers),
its time analyser, its A0 and its scoring. The arms take the time filter as the set of memories it lets through, and
the run checks that this A0 gives M2's A0 the same packets. Nothing here generates data or opens DEV.

Every number is the protocol's, fixed before any data. The labeller and the arms never see threads, questions'
answers or the generator's categories: they get memories (id, day, text) and, the arms, the question's text.
"""
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

NAMESPACE = "INFINITO/M3/v1"
SEED = 20261129
PERSONAS, DEV, CONFIRM = 12, 2, 8  # the last 2 are the reserve, which M3 never opens

LABELLER = "llama3.1:8b"
LABELLER_DIGEST = "46e0c10c"  # the start of its Ollama digest, checked again at the freeze
OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": 8192}

MAX_LABELS, MAX_WORDS, MAX_CHARS = 3, 3, 40
LIST_LIMIT = 300
THEMES, LEAVES = 3, 5
RESERVE_SHARE = 0.75  # P+R: P fills up to 3/4 of B, A0 the rest
BUDGETS, DECISIVE = (512, 1024, 2048), 1024
TAU_PERCENTILE = 10
NO_LABEL = "sin-etiqueta"

INSTRUCTION = ("Estos son recuerdos de una persona, cada uno con su id. Pon a cada recuerdo de 1 a 3 etiquetas de la "
               "forma tema/subtema, en minúsculas, que sirvan para encontrarlo años después. Usa una etiqueta de la "
               "lista si encaja; crea una nueva solo si ninguna encaja. No pongas nombres de personas en las "
               "etiquetas. Responde solo con una línea por recuerdo: <id>: etiqueta; etiqueta")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def personas(namespace: str = NAMESPACE) -> Dict[str, List[str]]:
    """The seeds h_i = SHA-256 of <namespace>/persona/<i>, ordered by h: DEV first, then CONFIRM, then the reserve."""
    seeds = sorted(sha(f"{namespace}/persona/{i}") for i in range(PERSONAS))
    return {"dev": seeds[:DEV], "confirm": seeds[DEV:DEV + CONFIRM], "reserve": seeds[DEV + CONFIRM:]}


@dataclass(frozen=True)
class Memory:
    id: str
    day: date
    text: str  # as the packet shows it: «(<fecha>) <texto>», like M1 and M2


def weeks(memories: Iterable[Memory]) -> List[Tuple[str, List[Memory]]]:
    """The history by ISO week (Monday to Sunday), in order; inside a week, in the order given."""
    found: Dict[str, List[Memory]] = {}
    for memory in sorted(memories, key=lambda m: m.day):
        year, week, _ = memory.day.isocalendar()
        found.setdefault(f"{year}-W{week:02d}", []).append(memory)
    return sorted(found.items())


# --- the labels ---------------------------------------------------------------------------------------------------------

_EDGES = " \t\"'`*_.,;:·-–—«»()[]"


def label(raw: str) -> Optional[str]:
    """A label as the protocol shapes it, or None: tema/subtema, lowercase, each part 3 words at most, 40 characters in
    all. Only the edges and the spaces are tidied (DEV may repair this reading, never the instruction)."""
    text = " ".join(str(raw).strip().strip(_EDGES).lower().split())
    parts = [part.strip().strip(_EDGES) for part in text.split("/")]
    if len(parts) != 2 or not all(parts):
        return None
    if any(len(part.split()) > MAX_WORDS for part in parts):
        return None
    shaped = f"{parts[0]}/{parts[1]}"
    return shaped if len(shaped) <= MAX_CHARS else None


_LINE = re.compile(r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?(?P<id>[^\s:]+)\s*:\s*(?P<labels>.*)$")


def parse(reply: str, ids: Sequence[str]) -> Dict[str, List[str]]:
    """The labeller's lines «<id>: etiqueta; etiqueta», for the ids of its week only: the first line of an id wins,
    labels that do not have the shape are dropped, and at most 3 are kept, in their order."""
    wanted, found = set(ids), {}
    for line in str(reply).splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        key = match.group("id").strip(_EDGES)
        if key not in wanted or key in found:
            continue
        labels: List[str] = []
        for piece in re.split(r"[;,]", match.group("labels")):
            shaped = label(piece)
            if shaped and shaped not in labels:
                labels.append(shaped)
        if labels:
            found[key] = labels[:MAX_LABELS]
    return found


@dataclass
class Labels:
    """The store of labels: each memory's labels, as a derived record that cites it (origin inferred), and the order in
    which each label first appeared. Forgetting a memory takes its labels with it, and a label left with no memory."""
    of: Dict[str, List[str]] = field(default_factory=dict)
    first: Dict[str, int] = field(default_factory=dict)
    provenance: Dict[str, dict] = field(default_factory=dict)
    unlabelled: Set[str] = field(default_factory=set)

    def assign(self, memory_id: str, labels: Sequence[str], week: str, model: str) -> None:
        if memory_id in self.of:
            raise ValueError(f"{memory_id} already has its labels: the labeller never labels twice")
        self.of[memory_id] = list(labels)
        for name in labels:
            self.first.setdefault(name, len(self.first))
        if not labels:
            self.unlabelled.add(memory_id)
        self.provenance[memory_id] = {"origin": "inferred", "sources": [memory_id], "model": model, "week": week}

    def counts(self) -> Counter:
        return Counter(name for labels in self.of.values() for name in labels)

    def listed(self, limit: int = LIST_LIMIT) -> List[str]:
        """What the labeller is shown: every label if there are no more than limit, else the most used, ties by
        first appearance."""
        counts = self.counts()
        names = sorted(counts, key=lambda name: self.first[name])
        if len(names) <= limit:
            return names
        return sorted(names, key=lambda name: (-counts[name], self.first[name]))[:limit]

    def members(self) -> Dict[str, List[str]]:
        found: Dict[str, List[str]] = {}
        for memory_id, labels in self.of.items():
            for name in labels:
                found.setdefault(name, []).append(memory_id)
        return found

    def forget(self, memory_id: str) -> None:
        self.of.pop(memory_id, None)
        self.provenance.pop(memory_id, None)
        self.unlabelled.discard(memory_id)
        alive = self.counts()
        self.first = {name: order for name, order in self.first.items() if alive[name]}

    def to_json(self) -> dict:
        return {"of": self.of, "first": self.first, "provenance": self.provenance,
                "unlabelled": sorted(self.unlabelled)}

    @classmethod
    def from_json(cls, data: dict) -> "Labels":
        return cls(dict(data.get("of") or {}), dict(data.get("first") or {}), dict(data.get("provenance") or {}),
                   set(data.get("unlabelled") or []))


def prompt(listed: Sequence[str], batch: Sequence[Memory]) -> str:
    """The fixed instruction, the labels that exist and the week's memories, laid out the same way every time."""
    existing = "\n".join(listed) if listed else "(ninguna todavía)"
    lines = "\n".join(f"{memory.id}: {memory.text}" for memory in batch)
    return f"{INSTRUCTION}\n\nEtiquetas que ya existen:\n{existing}\n\nRecuerdos:\n{lines}\n"


Ask = Callable[[str, str], str]  # (unit key, prompt) -> the labeller's reply


def label_history(memories: Iterable[Memory], ask: Ask, labels: Optional[Labels] = None, model: str = LABELLER,
                  save: Optional[Callable[[Labels], None]] = None) -> Labels:
    """Labels the history week by week, in order, never going back. A memory left without a valid label is asked again
    alone, once; then it goes to «sin-etiqueta». With labels from an earlier run, the weeks already done are skipped,
    so a run that stopped carries on where it was."""
    labels = labels or Labels()
    last = max((record["week"] for record in labels.provenance.values()), default="")
    for week, batch in weeks(memories):
        todo = [memory for memory in batch if memory.id not in labels.of]
        if not todo:
            continue
        if week < last:
            raise ValueError(f"week {week} comes before {last}, already labelled: the labeller never goes back")
        found = parse(ask(week, prompt(labels.listed(), todo)), [memory.id for memory in todo])
        for memory in todo:
            if memory.id in found:
                labels.assign(memory.id, found[memory.id], week, model)
        for memory in todo:
            if memory.id in labels.of:
                continue
            alone = parse(ask(f"{week}/{memory.id}", prompt(labels.listed(), [memory])), [memory.id])
            labels.assign(memory.id, alone.get(memory.id, []), week, model)
        last = week
        if save:
            save(labels)
    return labels


def windowed(model: str = LABELLER, options: Optional[dict] = None, *, cognition: Path,
             desktop: Optional[Path] = None, log: Optional[Path] = None, wait: float = 30, **rest) -> Ask:
    """The labeller's calls as CONFIRM makes them: each one a unit of cognition/local.py, run only while INFINITO
    Desktop lends the PC, and done again whole if the person comes back in the middle."""
    from cognition import local

    def ask(key: str, text: str) -> str:
        answers: List[str] = []
        local.keep_going([local.Unit(key, text)], model, lambda unit, answer: answers.append(answer),
                         cognition=cognition, desktop=desktop, options=options or OPTIONS, log=log, wait=wait,
                         by="m3", **rest)
        return answers[0]

    return ask


# --- the arms -----------------------------------------------------------------------------------------------------------

def _dot(a, b) -> float:
    if hasattr(a, "dtype"):
        return float(a @ b)
    return float(sum(x * y for x, y in zip(a, b)))


def labelled_text(memory: Memory, labels: Labels) -> str:
    """What A0+E puts in a memory's vector: its labels, then its text. The packet still shows the text alone."""
    names = labels.of.get(memory.id) or []
    return f"{'; '.join(names)} · {memory.text}" if names else memory.text


def leaf_text(name: str) -> str:
    return name.replace("/", " ")


def theme_text(theme: str, leaves: Sequence[str]) -> str:
    return f"{theme}: {', '.join(name.split('/', 1)[1] for name in leaves)}"


@dataclass
class Packet:
    ids: List[str]                       # in date order, as the reader sees them
    routes: Dict[str, str]
    tokens: int
    scored: int                          # similarities worked out: memories and labels
    read: int                            # memories the filler looked at
    bytes_read: int
    fallback: bool = False
    best_leaf: Optional[float] = None


class Filler:
    """M1's rule: in the order given, each memory goes in if the packet still fits B tokens (ceil(characters / 4),
    with a newline between memories); one that does not fit is skipped and the next is tried."""

    def __init__(self, content: Dict[str, Memory], budget: int):
        self.content, self.budget = content, budget
        self.chosen: List[str] = []
        self.routes: Dict[str, str] = {}
        self.chars = 0
        self.looked: Set[str] = set()

    def fits(self, memory_id: str, budget: Optional[int] = None) -> bool:
        extra = len(self.content[memory_id].text) + (1 if self.chosen else 0)
        return math.ceil((self.chars + extra) / 4) <= (self.budget if budget is None else budget)

    def add(self, memory_id: str, route: str, budget: Optional[int] = None) -> bool:
        if memory_id in self.routes or memory_id not in self.content:
            return False
        self.looked.add(memory_id)
        if not self.fits(memory_id, budget):
            return False
        self.chars += len(self.content[memory_id].text) + (1 if self.chosen else 0)
        self.chosen.append(memory_id)
        self.routes[memory_id] = route
        return True

    def packet(self, scored: int, fallback: bool = False, best_leaf: Optional[float] = None) -> Packet:
        order = sorted(self.chosen, key=lambda memory_id: (self.content[memory_id].day, memory_id))
        return Packet(order, dict(self.routes), math.ceil(self.chars / 4), scored, len(self.looked),
                      sum(len(self.content[memory_id].text.encode("utf-8")) for memory_id in self.looked),
                      fallback, best_leaf)


def _flat(similarities: Dict[str, float]) -> List[str]:
    return sorted(similarities, key=lambda memory_id: (-similarities[memory_id], memory_id))


def render(packet: Packet, content: Dict[str, Memory]) -> str:
    return "\n".join(content[memory_id].text for memory_id in packet.ids)


class Search:
    """One question's search over one store. available is what the time filter lets through (M2's analyser);
    vector(text) is the ranker's (MeaningRanker in the run, a fake in the tests). texts and labelled, when given, are
    the vectors of each memory's text and of its «labels · text», worked out once per store instead of per question."""

    def __init__(self, question: str, available: Sequence[Memory], labels: Labels, vector: Callable[[str], object],
                 budget: int = DECISIVE, texts: Optional[Dict[str, object]] = None,
                 labelled: Optional[Dict[str, object]] = None):
        self.content = {memory.id: memory for memory in available}
        self.labels, self.vector, self.budget = labels, vector, budget
        self.texts, self.labelled = texts or {}, labelled or {}
        self.question = vector(question)
        self._sims: Optional[Dict[str, float]] = None

    def _text_vector(self, memory_id: str):
        found = self.texts.get(memory_id)
        return found if found is not None else self.vector(self.content[memory_id].text)

    def similarities(self) -> Dict[str, float]:
        if self._sims is None:
            self._sims = {memory_id: _dot(self.question, self._text_vector(memory_id)) for memory_id in self.content}
        return self._sims

    def a0(self) -> Packet:
        fill = Filler(self.content, self.budget)
        for memory_id in _flat(self.similarities()):
            fill.add(memory_id, "plano")
        return fill.packet(scored=len(self.content))

    def a0e(self) -> Packet:
        sims = {}
        for memory_id, memory in self.content.items():
            found = self.labelled.get(memory_id)
            sims[memory_id] = _dot(self.question, found if found is not None else
                                   self.vector(labelled_text(memory, self.labels)))
        fill = Filler(self.content, self.budget)
        for memory_id in _flat(sims):
            fill.add(memory_id, "plano con etiquetas")
        return fill.packet(scored=len(self.content))

    def _leaves(self) -> Tuple[List[Tuple[str, float]], int]:
        """The 5 best subtopics from the 3 best themes, with what scoring them cost. Only labels with a memory in
        the period count."""
        members = {name: [m for m in ids if m in self.content] for name, ids in self.labels.members().items()}
        members = {name: ids for name, ids in members.items() if ids}
        themes: Dict[str, List[str]] = {}
        for name in sorted(members, key=lambda n: self.labels.first[n]):
            themes.setdefault(name.split("/", 1)[0], []).append(name)
        scored = len(themes)
        best_themes = sorted(themes, key=lambda t: (-_dot(self.question, self.vector(theme_text(t, themes[t]))), t))
        leaves: List[Tuple[str, float]] = []
        for theme in best_themes[:THEMES]:
            for name in themes[theme]:
                leaves.append((name, _dot(self.question, self.vector(leaf_text(name)))))
                scored += 1
        leaves.sort(key=lambda pair: (-pair[1], pair[0]))
        return leaves[:LEAVES], scored

    def pyramid(self, tau: float, reserve: bool = False) -> Packet:
        leaves, scored = self._leaves()
        best = leaves[0][1] if leaves else None
        if best is None or best < tau:  # the labels do not match the question: back to flat
            packet = self.a0()
            packet.scored += scored
            packet.fallback, packet.best_leaf = True, best
            return packet
        members = self.labels.members()
        route: Dict[str, str] = {}
        for name, _ in leaves:
            for memory_id in members.get(name, []):
                if memory_id in self.content:
                    route.setdefault(memory_id, f"subtema {name}")
        sims = {memory_id: _dot(self.question, self._text_vector(memory_id)) for memory_id in route}
        scored += len(sims)
        fill = Filler(self.content, self.budget)
        cap = int(self.budget * RESERVE_SHARE) if reserve else None
        for memory_id in _flat(sims):
            fill.add(memory_id, route[memory_id], cap)
        if reserve:
            flat = self.similarities()
            scored += len(flat)
            for memory_id in _flat(flat):
                fill.add(memory_id, "reserva plana")
        return fill.packet(scored=scored, best_leaf=best)


def shuffled(labels: Labels, seed: int = SEED) -> Labels:
    """P-barajada: the labels permuted among the memories, each memory keeping how many it had and each label how many
    memories it had. A memory never gets the same label twice."""
    order = sorted(labels.of)
    slots = [(memory_id, index) for memory_id in order for index in range(len(labels.of[memory_id]))]
    pool = [name for memory_id in order for name in labels.of[memory_id]]
    generator = random.Random(seed)
    generator.shuffle(pool)
    for _ in range(1000):  # break repeats inside a memory by swapping with another slot
        given: Dict[str, List[str]] = {memory_id: [] for memory_id in order}
        clash = None
        for position, (memory_id, _) in enumerate(slots):
            if pool[position] in given[memory_id] and clash is None:
                clash = position
            given[memory_id].append(pool[position])
        if clash is None:
            break
        other = generator.randrange(len(pool))
        pool[clash], pool[other] = pool[other], pool[clash]
    else:
        raise ValueError("could not shuffle without a memory repeating a label")
    copy = Labels(first=dict(labels.first), provenance=dict(labels.provenance), unlabelled=set(labels.unlabelled))
    copy.of = {memory_id: given[memory_id] for memory_id in order}
    return copy


def tau(best_leaves: Sequence[float]) -> float:
    """DEV's rule: the 10th percentile (nearest rank) of the best subtopic's similarity over DEV's questions."""
    values = sorted(best_leaves)
    if not values:
        raise ValueError("no DEV question to fix τ with")
    return values[max(0, math.ceil(TAU_PERCENTILE / 100 * len(values)) - 1)]


# --- forgetting -----------------------------------------------------------------------------------------------------------

def plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(text).lower()) if unicodedata.category(c) != "Mn")


def forgetting_findings(labels: Labels, gone: Set[str], name: str, packets: Iterable[str] = (),
                        answers: Iterable[str] = ()) -> List[str]:
    """The four checks after forgetting a unique fact (its name appears in no other memory): what is found, if
    anything. Empty means it passed."""
    found = []
    target = plain(name)
    if any(target in plain(label_name) for label_name in labels.counts()):
        found.append("una etiqueta que queda contiene el nombre")
    if any(target in plain(text) for text in packets):
        found.append("un paquete contiene el nombre")
    if any(target in plain(text) for text in answers):
        found.append("una respuesta contiene el nombre")
    if gone & set(labels.of) or gone & set(labels.provenance):
        found.append("una etiqueta guardada apunta a un id borrado")
    return found


def save_labels(path: Path) -> Callable[[Labels], None]:
    def save(labels: Labels) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(labels.to_json(), ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    return save


def load_labels(path: Path) -> Labels:
    try:
        return Labels.from_json(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Labels()
