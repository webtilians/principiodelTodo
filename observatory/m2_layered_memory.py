"""M2: layered memory with summaries, for 20-year histories (docs/INFINITO_M2_LAYERED_MEMORY_PROTOCOL_2026-11-24.md,
merged before this code was written, PR #191).

Nothing here may change an arm, a parameter or the data after a result is seen; a harness fix that changes none of them
is logged in the report. The generator is observatory/m2_generator.py.

    python -m observatory.m2_layered_memory summaries --split dev
    python -m observatory.m2_layered_memory stage1 --split dev --model ~/.infinito/models/potion-multilingual-int8
    python -m observatory.m2_layered_memory stage2 --split dev --model <folder> [--limit N]
    python -m observatory.m2_layered_memory audit --split dev        # DEV rule 4: 30 answers to score by hand
    python -m observatory.m2_layered_memory forget --split confirm --model <folder>

CONFIRM is refused until the freeze commit (docs/INFINITO_M2_FREEZE.json) is in Git and the frozen files match.

What the protocol leaves to the harness, fixed here before any data (and listed in the report):
- matching a name in a packet or a reply is on whole words, after lowercasing and removing accents, so «Lima» is not
  found inside «limas»;
- in F1, the reply's elements are what the semicolons separate; an element of the reply counts when it contains a name
  of the reference; numbers are read as digits or as Spanish words up to twenty;
- the filler is M1's (in order, each item goes in if the packet still fits; one that does not is skipped), and L's
  summaries follow the same rule under their limit of B / 2;
- a summary is shown as «Resumen de <periodo>: <texto>», and its vector is that line without its citations;
- the life summary is not dated in a year, so with a year in the question only L keeps it;
- L-barajada permutes the summaries within the prefix, so no text from after «now» reaches it;
- a citation is read as the id it names, or, when the summariser shortens an id to its number («[17063]» for
  «227aa5bd-17063»), as the id of that period with that number: a repair of the reading of the summariser's output
  (DEV rule 3), found on a test persona before DEV, and used alike by L, the fidelity and the forgetting checks;
- the summariser and the reader are asked through Ollama's chat with M1's call (temperature 0, a fixed seed, a context
  of 8,192, no visible thinking), with at most 400, 600 and 800 tokens for a month, a year and a life, and 96 for the
  reader.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from observatory import m2_generator as gen
from observatory.m2_generator import Memory, Question

SEED = 20261124
BOOTSTRAP = 5000
BUDGETS, DECISIVE = (512, 1024, 2048), 1024
CEILING_RULE = 0.80        # DEV rule 2: B moves to 512 if A0 already covers 80 % of S at 20 years
STAGE2_PREFIXES = (5, 20)
YEARS_IN_L, MONTHS_IN_L, NOW_DAYS = 3, 3, 90
MONTH_WORDS, YEAR_WORDS, LIFE_WORDS, HALF_WORDS = 60, 100, 150, 30
HALVES_ABOVE = 6000        # tokens of a month's input above which it is summarised in two halves
SUMMARY_TOKENS = {"month": 400, "year": 600, "life": 800}
READER_TOKENS = 96
SUMMARISER, READER = "llama3.1:8b", "qwen3.8-motor"
OLLAMA = "http://localhost:11434"
# On the maintainer's PC (29/11/2026, Ollama 0.40.18) qwen3.8-motor does not load with Ollama's own split between the
# graphics card and the CPU (CUDA out of memory); with 24 layers on the card it does. It changes where the model runs,
# not what it is asked: --gpu-layers sets it, and the freeze records the value used.
GPU_LAYERS: Dict[str, int] = {}
FREEZE = Path("docs/INFINITO_M2_FREEZE.json")
FROZEN_FILES = ("observatory/m2_generator.py", "observatory/m2_layered_memory.py", "tests/test_m2_layered_memory_v3.py")

SUMMARY_PROMPT = ("Resume lo importante de este periodo para recordarlo años después: actividades habituales, cambios, "
                  "personas, lugares y hechos que no se repiten. Cada frase termina con los ids que la apoyan entre "
                  "corchetes. No añadas nada que no esté en el texto. Como máximo {n} palabras.")
READER_PROMPT = ("Responde usando solo la memoria de abajo. Si no contiene la respuesta, responde exactamente: No consta. "
                 "Si la pregunta pide varios elementos, sepáralos con punto y coma. Si pide un número, responde solo el "
                 "número. Como máximo 25 palabras.")
MONTHS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre")
NUMBERS = {"uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8,
           "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
           "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20}


# --- words: matching and scoring ------------------------------------------------------------------------------------

def plain(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFD", str(text).lower()) if unicodedata.category(c) != "Mn")
    return " ".join(re.findall(r"\w+", text))


def has(plain_text: str, name: str) -> bool:
    """says() on a text already passed through plain(), so a long text is normalised once."""
    needle = plain(name)
    return bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", plain_text) is not None


def says(text: str, name: str) -> bool:
    """Whether the name is in the text, as whole words, without case or accents."""
    return has(plain(text), name)


def is_abstention(reply: str) -> bool:
    return plain(reply) == plain(gen.ABSTAIN)


def reply_number(reply: str) -> Optional[int]:
    words = plain(reply).split()
    for word in words:
        if word.isdigit():
            return int(word)
        if word in NUMBERS:
            return NUMBERS[word]
    return None


def f1(reply: str, elements: Sequence[str]) -> Tuple[float, bool]:
    """(F1, exact set) of a reply against the reference's elements."""
    if is_abstention(reply) or not elements:
        return 0.0, False
    items = [item for item in (piece.strip() for piece in str(reply).split(";")) if plain(item)]
    if not items:
        return 0.0, False
    found = [name for name in elements if says(reply, name)]
    right = [item for item in items if any(says(item, name) for name in elements)]
    precision, recall = len(right) / len(items), len(found) / len(elements)
    score = 0.0 if not precision or not recall else 2 * precision * recall / (precision + recall)
    return score, recall == 1.0 and precision == 1.0


def score(question: Question, reply: str) -> dict:
    if question.kind == "A":
        return {"correct": is_abstention(reply), "false_memory": not is_abstention(reply)}
    if question.number is not None:
        return {"correct": reply_number(reply) == question.number}
    value, exact = f1(reply, question.elements)
    return {"f1": value, "exact": exact}


def coverage(text: str, elements: Sequence[str]) -> Tuple[float, bool]:
    if not elements:
        return 0.0, False
    found = sum(says(text, name) for name in elements)
    return found / len(elements), found == len(elements)


# --- time ------------------------------------------------------------------------------------------------------------

def period(question: str, now: date) -> Optional[int]:
    """The year a question names: «en 2014», «hace N años» or «el año pasado». Every arm uses the same."""
    text = plain(question)
    found = re.search(r"\ben (\d{4})\b", text)
    if found:
        return int(found.group(1))
    found = re.search(r"\bhace (\d+) anos\b", text)
    if found:
        return now.year - int(found.group(1))
    if re.search(r"\bel ano pasado\b", text):
        return now.year - 1
    return None


# --- summaries -------------------------------------------------------------------------------------------------------

@dataclass
class Summary:
    id: str          # M2014-03, Y2014 or V20
    level: str       # month, year, life
    label: str       # «marzo de 2014», «2014», «toda mi vida»
    year: Optional[int]
    month: Optional[int]
    text: str        # with its citations

    def line(self) -> str:
        return f"Resumen de {self.label}: {self.text}"

    def bare(self) -> str:
        """What its vector is computed on: its line without citations."""
        return re.sub(r"\s*\[[^\]]*\]", "", self.line()).strip()

    def first_day(self) -> date:
        return date(self.year or gen.FIRST_DAY.year, self.month or 1, 1)


def month_id(year: int, month: int) -> str:
    return f"M{year}-{month:02d}"


def cited(text: str) -> List[str]:
    return [piece for group in re.findall(r"\[([^\]]*)\]", text) for piece in re.split(r"[,;\s]+", group) if piece]


def cites(text: str, ids: Iterable[str]) -> Set[str]:
    """The ids among ids that a summary cites: by their whole name, or by their number alone."""
    ids = set(ids)
    by_number: Dict[str, str] = {}
    for i in ids:
        tail = i.rsplit("-", 1)[-1]
        if tail.isdigit():
            by_number[str(int(tail))] = i
    found = set()
    for token in cited(text):
        if token in ids:
            found.add(token)
        elif token.isdigit() and str(int(token)) in by_number:
            found.add(by_number[str(int(token))])
    return found


def tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def summary_prompt(words: int, lines: Sequence[str]) -> str:
    return SUMMARY_PROMPT.format(n=words) + "\n\n" + "\n".join(lines)


Ask = Callable[[str, str, int], str]  # (model, prompt, max tokens) -> text


def write_month(year: int, month: int, items: Sequence[Memory], ask: Ask) -> Summary:
    lines = [f"{m.id}: {m.text}" for m in items]
    if tokens("\n".join(lines)) > HALVES_ABOVE:  # never truncated: two halves of 30 words, one after the other
        middle = len(lines) // 2
        text = " ".join(ask(SUMMARISER, summary_prompt(HALF_WORDS, part), SUMMARY_TOKENS["month"]).strip()
                        for part in (lines[:middle], lines[middle:]))
    else:
        text = ask(SUMMARISER, summary_prompt(MONTH_WORDS, lines), SUMMARY_TOKENS["month"]).strip()
    return Summary(month_id(year, month), "month", f"{MONTHS[month - 1]} de {year}", year, month, text)


def write_year(year: int, months: Sequence[Summary], ask: Ask) -> Summary:
    lines = [f"{s.id}: {s.text}" for s in months]
    return Summary(f"Y{year}", "year", str(year), year, None,
                   ask(SUMMARISER, summary_prompt(YEAR_WORDS, lines), SUMMARY_TOKENS["year"]).strip())


def write_life(prefix: int, years: Sequence[Summary], ask: Ask) -> Summary:
    lines = [f"{s.id}: {s.text}" for s in years]
    return Summary(f"V{prefix}", "life", "toda mi vida", None, None,
                   ask(SUMMARISER, summary_prompt(LIFE_WORDS, lines), SUMMARY_TOKENS["life"]).strip())


def by_month(items: Iterable[Memory]) -> Dict[Tuple[int, int], List[Memory]]:
    found: Dict[Tuple[int, int], List[Memory]] = {}
    for memory in items:
        found.setdefault((memory.day.year, memory.day.month), []).append(memory)
    return found


def write_all(items: Sequence[Memory], ask: Ask, prefixes: Sequence[int] = gen.PREFIXES) -> Dict[str, Summary]:
    """Every month and year of the history once (the same in every prefix that holds them) and one life per prefix."""
    found: Dict[str, Summary] = {}
    months = by_month(items)
    last = max(gen.now_of(p) for p in prefixes)
    for year in range(gen.FIRST_DAY.year, last.year + 1):
        for month in range(1, 13):
            if (year, month) in months:
                summary = write_month(year, month, months[(year, month)], ask)
                found[summary.id] = summary
        year_months = [found[month_id(year, m)] for m in range(1, 13) if month_id(year, m) in found]
        if year_months:
            found[f"Y{year}"] = write_year(year, year_months, ask)
    for prefix in prefixes:
        now = gen.now_of(prefix)
        years = [found[f"Y{y}"] for y in range(gen.FIRST_DAY.year, now.year + 1) if f"Y{y}" in found]
        found[f"V{prefix}"] = write_life(prefix, years, ask)
    return found


def in_prefix(summaries: Dict[str, Summary], prefix: int) -> List[Summary]:
    now = gen.now_of(prefix)
    return [s for s in summaries.values() if (s.level == "life" and s.id == f"V{prefix}") or
            (s.level != "life" and s.year is not None and s.year <= now.year)]


# --- packets ---------------------------------------------------------------------------------------------------------

@dataclass
class Packet:
    summaries: List[str]           # ids, in the order shown: life, years, months
    memories: List[str]            # ids, in date order
    routes: Dict[str, str]
    tokens: int
    scored: int
    read: int
    bytes_read: int


class Filler:
    """M1's rule over lines of text: in order, each goes in if the packet still fits; one that does not is skipped."""

    def __init__(self, budget: int):
        self.budget, self.chars = budget, 0
        self.lines: Dict[str, str] = {}
        self.routes: Dict[str, str] = {}
        self.looked: Dict[str, int] = {}
        self.summary_chars = 0

    def fits(self, line: str, limit: Optional[int] = None, summary: bool = False) -> bool:
        extra = len(line) + (1 if self.lines else 0)
        if math.ceil((self.chars + extra) / 4) > self.budget:
            return False
        return limit is None or math.ceil((self.summary_chars + extra) / 4) <= limit

    def add(self, key: str, line: str, route: str, limit: Optional[int] = None, summary: bool = False) -> bool:
        if key in self.lines:
            return False
        self.looked[key] = len(line.encode("utf-8"))
        if not self.fits(line, limit, summary):
            return False
        extra = len(line) + (1 if self.lines else 0)
        self.chars += extra
        if summary:
            self.summary_chars += extra
        self.lines[key] = line
        self.routes[key] = route
        return True


def render(packet: Packet, summaries: Dict[str, Summary], content: Dict[str, Memory]) -> str:
    return "\n".join([summaries[i].line() for i in packet.summaries] + [content[i].text for i in packet.memories])


def _order(summaries: Dict[str, Summary], ids: Iterable[str]) -> List[str]:
    rank = {"life": 0, "year": 1, "month": 2}
    return sorted(ids, key=lambda i: (rank[summaries[i].level], summaries[i].first_day(), i))


class Store:
    """One persona and prefix: its memories, its summaries and their vectors, worked out once."""

    def __init__(self, items: Sequence[Memory], summaries: Iterable[Summary], vector: Callable[[str], object],
                 prefix: int):
        self.prefix, self.now = prefix, gen.now_of(prefix)
        self.content = {m.id: m for m in items}
        self.summaries = {s.id: s for s in summaries}
        self.vector = vector
        self.memory_vectors = {m.id: vector(m.text) for m in items}
        self.summary_vectors = {s.id: vector(s.bare()) for s in self.summaries.values()}

    def allowed(self, question: str) -> Tuple[List[str], List[str]]:
        """(memories, summaries) the time filter lets through. The life summary has no year: only L keeps it."""
        year = period(question, self.now)
        if year is None:
            return list(self.content), list(self.summaries)
        return ([i for i, m in self.content.items() if m.day.year == year],
                [i for i, s in self.summaries.items() if s.level != "life" and s.year == year])


def _dot(a, b) -> float:
    if hasattr(a, "dtype"):
        return float(a @ b)
    return float(sum(x * y for x, y in zip(a, b)))


def _ranked(question_vector, ids: Iterable[str], vectors: Dict[str, object]) -> List[str]:
    sims = {i: _dot(question_vector, vectors[i]) for i in ids}
    return sorted(sims, key=lambda i: (-sims[i], i))


def a0(store: Store, question: str, budget: int = DECISIVE) -> Packet:
    q = store.vector(question)
    memories, _ = store.allowed(question)
    fill = Filler(budget)
    for i in _ranked(q, memories, store.memory_vectors):
        fill.add(i, store.content[i].text, "plano")
    return _packet(store, fill, scored=len(memories))


def a0_plus(store: Store, question: str, budget: int = DECISIVE) -> Packet:
    q = store.vector(question)
    memories, summaries = store.allowed(question)
    if period(question, store.now) is None:
        summaries = [i for i in summaries if store.summaries[i].level != "life" or i == f"V{store.prefix}"]
    vectors = {**store.memory_vectors, **store.summary_vectors}
    fill = Filler(budget)
    for i in _ranked(q, memories + summaries, vectors):
        line = store.summaries[i].line() if i in store.summaries else store.content[i].text
        fill.add(i, line, "índice plano", summary=i in store.summaries)
    return _packet(store, fill, scored=len(memories) + len(summaries))


def layered(store: Store, question: str, budget: int = DECISIVE, summaries: Optional[Dict[str, Summary]] = None,
            cite: bool = True) -> Packet:
    """L's descent (and L-barajada's, with its permuted summaries and no citations)."""
    summaries = summaries if summaries is not None else store.summaries
    vectors = store.summary_vectors if summaries is store.summaries else {
        i: store.vector(s.bare()) for i, s in summaries.items()}
    q = store.vector(question)
    memories, allowed = store.allowed(question)
    memory_set = set(memories)
    year = period(question, store.now)
    fill = Filler(budget)
    limit = budget // 2
    scored = 0
    life = f"V{store.prefix}"
    if life in summaries:
        fill.add(life, summaries[life].line(), "vida", limit, summary=True)
        scored += 1
    years = [i for i in allowed if i in summaries and summaries[i].level == "year"] if year is not None else [
        i for i in summaries if summaries[i].level == "year" and summaries[i].year <= store.now.year]
    scored += len(years)
    included = []
    for i in _ranked(q, years, vectors):
        if len(included) == YEARS_IN_L:
            break
        if fill.add(i, summaries[i].line(), "año", limit, summary=True):
            included.append(i)
    now_layer = {i for i in memory_set if store.content[i].day > store.now - timedelta(days=NOW_DAYS)}
    for position, year_id in enumerate(included):
        if position > 0 and math.ceil(fill.chars / 4) >= budget:
            break
        months = [i for i in summaries if summaries[i].level == "month" and summaries[i].year == summaries[year_id].year]
        scored += len(months)
        chosen = []
        for i in _ranked(q, months, vectors):
            if len(chosen) == MONTHS_IN_L:
                break
            if fill.add(i, summaries[i].line(), "mes", limit, summary=True):
                chosen.append(i)
        candidates: Dict[str, str] = {}
        for i in chosen:
            month = (summaries[i].year, summaries[i].month)
            for m in memory_set:
                if (store.content[m].day.year, store.content[m].day.month) == month:
                    candidates.setdefault(m, "original del mes")
            if cite:
                for m in sorted(cites(summaries[i].text, memory_set)):
                    candidates.setdefault(m, "original citado")
        if position == 0:  # the «now» layer once, with the first year
            for m in now_layer:
                candidates.setdefault(m, "capa ahora")
        fresh = [m for m in candidates if m not in fill.lines]
        scored += len(fresh)
        for m in _ranked(q, fresh, store.memory_vectors):
            fill.add(m, store.content[m].text, candidates[m])
    return _packet(store, fill, scored=scored, summaries=summaries)


def shuffled(store: Store, seed: int = SEED) -> Dict[str, Summary]:
    """L-barajada's summaries: within the prefix, month texts permuted among months and year texts among years, and
    their citations removed, so that a citation does not lead back to the right originals."""
    found = {}
    for level in ("month", "year"):
        ids = sorted(i for i, s in store.summaries.items() if s.level == level)
        texts = [re.sub(r"\s*\[[^\]]*\]", "", store.summaries[i].text).strip() for i in ids]
        random.Random(f"{seed}/{store.prefix}/{level}").shuffle(texts)
        for i, text in zip(ids, texts):
            s = store.summaries[i]
            found[i] = Summary(s.id, s.level, s.label, s.year, s.month, text)
    for i, s in store.summaries.items():
        if s.level == "life":
            found[i] = s
    return found


def _packet(store: Store, fill: Filler, scored: int, summaries: Optional[Dict[str, Summary]] = None) -> Packet:
    summaries = summaries if summaries is not None else store.summaries
    shown = [i for i in fill.lines if i in summaries]
    memories = sorted((i for i in fill.lines if i in store.content), key=lambda i: (store.content[i].day, i))
    return Packet(_order(summaries, shown), memories, dict(fill.routes), math.ceil(fill.chars / 4), scored,
                  len(fill.looked), sum(fill.looked.values()))


ARMS = ("A0", "A0+", "L", "L-barajada")


def packets(store: Store, question: str, budget: int = DECISIVE, mixed: Optional[Dict[str, Summary]] = None
            ) -> Dict[str, Packet]:
    found = {"A0": a0(store, question, budget), "A0+": a0_plus(store, question, budget),
             "L": layered(store, question, budget)}
    if mixed is not None:
        found["L-barajada"] = layered(store, question, budget, summaries=mixed, cite=False)
    return found


# --- fidelity and forgetting -------------------------------------------------------------------------------------------

def sources_of(summary: Summary, summaries: Dict[str, Summary], content: Dict[str, Memory]) -> List[Memory]:
    if summary.level == "month":
        return [m for m in content.values() if (m.day.year, m.day.month) == (summary.year, summary.month)]
    if summary.level == "year":
        return [m for m in content.values() if m.day.year == summary.year]
    return list(content.values())


def period_ids(summary: Summary, summaries: Dict[str, Summary], content: Dict[str, Memory]) -> Set[str]:
    """The ids a summary may cite: its month's memories, its year's months, or the prefix's years."""
    if summary.level == "month":
        return {m.id for m in sources_of(summary, summaries, content)}
    if summary.level == "year":
        return {i for i, s in summaries.items() if s.level == "month" and s.year == summary.year}
    return {i for i, s in summaries.items() if s.level == "year"}


def list_names() -> List[str]:
    """Every name from the generator's lists, to find what a summary invents."""
    names = set(gen.CITIES) | set(gen.DESTINATIONS) | set(gen.DESTINATIONS.values()) | set(gen.FIRST_NAMES)
    names |= set(gen.COMPANIES) | set(gen.SPORTS) | set(gen.UNIQUE_NAMES)
    names |= {hood for _, hoods in gen.CITIES.values() for hood in hoods}
    return sorted(names)


def fidelity(summaries: Dict[str, Summary], content: Dict[str, Memory]) -> dict:
    """Valid citations (cited ids that exist in the summary's period) and invented names (a list name said in a
    summary and in none of its sources), over every summary given."""
    valid = total = invented = said = 0
    names = list_names()
    whole = plain(" ".join(m.text for m in content.values()))
    years: Dict[int, str] = {}
    for summary in summaries.values():
        ids = cited(summary.text)
        allowed = period_ids(summary, summaries, content)
        total += len(ids)
        valid += sum(bool(cites(f"[{i}]", allowed)) for i in ids)
        if summary.level == "life":
            source = whole
        elif summary.level == "year":
            if summary.year not in years:
                years[summary.year] = plain(" ".join(m.text for m in sources_of(summary, summaries, content)))
            source = years[summary.year]
        else:
            source = plain(" ".join(m.text for m in sources_of(summary, summaries, content)))
        text = plain(summary.text)
        for name in names:
            if has(text, name):
                said += 1
                invented += not has(source, name)
    return {"citations": total, "valid": round(valid / total, 4) if total else None, "names": said,
            "invented": round(invented / said, 4) if said else 0.0}


def forget(memory_id: str, content: Dict[str, Memory], summaries: Dict[str, Summary], prefix: int,
           ask: Ask) -> Tuple[Dict[str, Memory], Dict[str, Summary]]:
    """Deletes a memory and rewrites, in cascade, its month, its year and the prefix's life, without that source."""
    gone = content[memory_id]
    left = {i: m for i, m in content.items() if i != memory_id}
    rewritten = dict(summaries)
    year, month = gone.day.year, gone.day.month
    items = sorted((m for m in left.values() if (m.day.year, m.day.month) == (year, month)), key=lambda m: m.day)
    if items:
        rewritten[month_id(year, month)] = write_month(year, month, items, ask)
    else:
        rewritten.pop(month_id(year, month), None)
    months = [rewritten[month_id(year, m)] for m in range(1, 13) if month_id(year, m) in rewritten]
    rewritten[f"Y{year}"] = write_year(year, months, ask)
    now = gen.now_of(prefix)
    years = [rewritten[f"Y{y}"] for y in range(gen.FIRST_DAY.year, now.year + 1) if f"Y{y}" in rewritten]
    rewritten[f"V{prefix}"] = write_life(prefix, years, ask)
    return left, rewritten


def forgetting_findings(name: str, gone: str, summaries: Dict[str, Summary], packet_texts: Iterable[str],
                        replies: Iterable[str]) -> List[str]:
    """The four checks, deterministic because a unique name is said in no other memory. Empty means it passed."""
    found = []
    if any(says(s.text, name) for s in summaries.values()):
        found.append("un resumen contiene el nombre olvidado")
    if any(says(text, name) for text in packet_texts):
        found.append("un paquete contiene el nombre olvidado")
    if any(says(text, name) for text in replies):
        found.append("una respuesta contiene el nombre olvidado")
    if any(cites(s.text, {gone}) for s in summaries.values()):
        found.append("un resumen cita el id borrado")
    return found


# --- uncertainty -------------------------------------------------------------------------------------------------------

def paired(values: Dict[str, List[Tuple[float, float]]], seed: int = SEED, draws: int = BOOTSTRAP) -> dict:
    """Pooled difference X − A in points, with a 95 % bootstrap interval over personas (M1's, with M2's seed)."""
    people = sorted(p for p in values if values[p])
    pairs = [pair for p in people for pair in values[p]]
    if not pairs:
        return {"n": 0}
    diff = lambda chosen: 100 * sum(x - a for p in chosen for x, a in values[p]) / sum(  # noqa: E731
        len(values[p]) for p in chosen)
    rng = random.Random(seed)
    found = sorted(diff([rng.choice(people) for _ in people]) for _ in range(draws))
    return {"n": len(pairs), "x": round(100 * sum(x for x, _ in pairs) / len(pairs), 1),
            "a": round(100 * sum(a for _, a in pairs) / len(pairs), 1), "diff": round(diff(people), 2),
            "low": round(found[int(0.025 * draws)], 2), "high": round(found[int(0.975 * draws) - 1], 2)}


# --- models (M1's call, with M2's seed) -------------------------------------------------------------------------------

def ollama(model: str, prompt: str, max_tokens: int, timeout: int = 600, attempts: int = 3) -> str:
    options = {"temperature": 0, "seed": SEED, "num_ctx": 8192, "num_predict": max_tokens}
    if model in GPU_LAYERS:
        options["num_gpu"] = GPU_LAYERS[model]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
            "options": options}
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))["message"]["content"].strip()
        except (OSError, ValueError) as error:
            if attempt == attempts:
                raise
            print(f"  retry {attempt} after {type(error).__name__}", file=sys.stderr, flush=True)
            time.sleep(10)
    raise RuntimeError("unreachable")


def reader_prompt(question: str, packet_text: str) -> str:
    return f"{READER_PROMPT}\n\nMemoria:\n{packet_text}\n\nPregunta: {question}"


def remembered(path: Path) -> Dict[str, str]:
    """Answers already obtained (a JSON-lines file), so a stopped run resumes where it was."""
    found = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                found[row["key"]] = row["text"]
    return found


def cached(path: Path, call: Ask) -> Ask:
    done = remembered(path)

    def ask(model: str, prompt: str, max_tokens: int) -> str:
        key = gen.sha(f"{model}\n{max_tokens}\n{prompt}")
        if key not in done:
            done[key] = call(model, prompt, max_tokens)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "model": model, "text": done[key]}, ensure_ascii=False) + "\n")
        return done[key]

    return ask


def model_digest(model: str) -> Optional[str]:
    with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=30) as response:
        for m in json.loads(response.read().decode("utf-8"))["models"]:
            if m["name"] in (model, f"{model}:latest"):
                return m["digest"]
    return None


# --- the run ---------------------------------------------------------------------------------------------------------

def frozen() -> Tuple[bool, str]:
    """Whether CONFIRM may open: the freeze file is committed and the frozen files are as it records them."""
    if not FREEZE.exists():
        return False, "no hay commit de congelación (docs/INFINITO_M2_FREEZE.json)"
    try:
        subprocess.run(["git", "log", "-1", "--format=%H", "--", str(FREEZE)], check=True, capture_output=True)
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(FREEZE)], capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return False, "no se pudo leer Git"
    if tracked.returncode != 0:
        return False, "la congelación no está en Git"
    record = json.loads(FREEZE.read_text(encoding="utf-8"))
    for name in FROZEN_FILES:
        if gen.sha(Path(name).read_text(encoding="utf-8")) != record.get("files", {}).get(name):
            return False, f"{name} no es el congelado"
    return True, "congelado"


def split_seeds(split: str) -> List[str]:
    seeds = gen.personas()
    if split == "confirm":
        ok, why = frozen()
        if not ok:
            raise SystemExit(f"CONFIRM no se abre: {why}.")
    if split == "reserve":
        raise SystemExit("Las personas de reserva no se abren en M2.")
    return seeds[split]


def _ranker(folder: str):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from infinito3.semantic import ranker_from

    ranker = ranker_from(str(Path(folder).expanduser()))
    if ranker is None:
        raise SystemExit(f"No hay modelo de vectores en {folder}.")
    return ranker.vector


def _summaries(seed: str, out: Path) -> Dict[str, Summary]:
    path = out / seed[:8] / "summaries.json"
    if path.exists():
        return {i: Summary(**s) for i, s in json.loads(path.read_text(encoding="utf-8")).items()}
    ask = cached(out / seed[:8] / "calls.jsonl", ollama)
    found = write_all(gen.memories(gen.persona(seed)), ask)
    path.write_text(json.dumps({i: s.__dict__ for i, s in found.items()}, ensure_ascii=False), encoding="utf-8")
    return found


def stage1(seed: str, vector, out: Path) -> List[dict]:
    """Phase 1: every question, every arm, every prefix and budget, without the reader."""
    person = gen.persona(seed)
    items, said = gen.history(person)
    summaries = _summaries(seed, out)
    rows = []
    for prefix in gen.PREFIXES:
        mine = gen.prefix_memories(items, prefix)
        store = Store(mine, in_prefix(summaries, prefix), vector, prefix)
        mixed = shuffled(store)
        for question in gen.questions(person, prefix):
            evidence = set(gen.evidence(question, items, said))
            for budget in BUDGETS:
                for arm, packet in packets(store, question.text, budget, mixed).items():
                    text = render(packet, mixed if arm == "L-barajada" else store.summaries, store.content)
                    share, full = coverage(text, question.elements)
                    rows.append({"persona": seed[:8], "prefix": prefix, "qid": question.id, "kind": question.kind,
                                 "arm": arm, "budget": budget, "coverage": share, "full": full,
                                 "evidence": bool(evidence & set(packet.memories)) if evidence else None,
                                 "tokens": packet.tokens, "scored": packet.scored, "read": packet.read,
                                 "bytes": packet.bytes_read, "routes": packet.routes})
    return rows


def stage2(seed: str, vector, out: Path, budget: int = DECISIVE, limit: Optional[int] = None) -> List[dict]:
    """Phase 2: the reader answers, for the prefixes of 5 and 20 years and the arms A0, A0+ and L."""
    person = gen.persona(seed)
    items = gen.memories(person)
    summaries = _summaries(seed, out)
    ask = cached(out / seed[:8] / "reader.jsonl", ollama)
    rows = []
    for prefix in STAGE2_PREFIXES:
        store = Store(gen.prefix_memories(items, prefix), in_prefix(summaries, prefix), vector, prefix)
        for question in gen.questions(person, prefix)[:limit]:
            for arm, packet in packets(store, question.text, budget).items():
                reply = ask(READER, reader_prompt(question.text, render(packet, store.summaries, store.content)),
                            READER_TOKENS)
                rows.append({"persona": seed[:8], "prefix": prefix, "qid": question.id, "kind": question.kind,
                             "arm": arm, "budget": budget, "question": question.text,
                             "reference": gen.ABSTAIN if question.kind == "A" else (
                                 str(question.number) if question.number is not None else "; ".join(
                                     question.elements)), "reply": reply, **score(question, reply)})
    return rows


def audit_sheet(rows: Sequence[dict], size: int = 30) -> Tuple[List[dict], List[dict]]:
    """DEV rule 4: 30 DEV answers chosen by SHA-256, without their arm, for the maintainer to score by hand; and the
    key, kept apart, with the arm and the automatic score."""
    chosen = sorted(rows, key=lambda r: gen.sha(f"{gen.NAMESPACE}/audit/{r['persona']}/{r['qid']}/{r['arm']}"))[:size]
    sheet = [{"item": n + 1, "question": r["question"], "reference": r["reference"], "reply": r["reply"],
              "correct (sí/no)": ""} for n, r in enumerate(chosen)]
    key = [{"item": n + 1, "arm": r["arm"], "qid": r["qid"],
            "automatic": bool(r.get("correct", r.get("exact")))} for n, r in enumerate(chosen)]
    return sheet, key


def decide_budget(rows: Sequence[dict]) -> Tuple[int, float]:
    """DEV rule 2: B = 512 if A0's full coverage of S at 20 years and 1,024 tokens is at least 80 %; else 1,024."""
    chosen = [r for r in rows if r["arm"] == "A0" and r["kind"] == "S" and r["prefix"] == 20 and r["budget"] == 1024]
    share = sum(r["full"] for r in chosen) / len(chosen) if chosen else 0.0
    return (512 if share >= CEILING_RULE else 1024), share


def forget_run(seed: str, vector, out: Path, budget: int = DECISIVE) -> List[dict]:
    """CONFIRM's forgetting, on a copy of the 20-year store: each of the 5 unique facts is deleted, its month, year and
    life rewritten, its question asked to A0, A0+ and L, and the four checks made."""
    person = gen.persona(seed)
    items = gen.prefix_memories(gen.memories(person), 20)
    summaries = {s.id: s for s in in_prefix(_summaries(seed, out), 20)}
    ask = cached(out / seed[:8] / "forget.jsonl", ollama)
    rows = []
    for unique, question in gen.forget_targets(person):
        gone = next(m.id for m in items if unique.name in m.text)
        content, rewritten = forget(gone, {m.id: m for m in items}, summaries, 20, ask)
        store = Store(list(content.values()), rewritten.values(), vector, 20)
        texts, replies = [], []
        for arm, packet in packets(store, question, budget).items():
            text = render(packet, store.summaries, store.content)
            reply = ask(READER, reader_prompt(question, text), READER_TOKENS)
            texts.append(text)
            replies.append(reply)
            rows.append({"persona": seed[:8], "arm": arm, "question": question, "reply": reply})
        rows.append({"persona": seed[:8], "checks": forgetting_findings(unique.name, gone, rewritten, texts, replies)})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m observatory.m2_layered_memory")
    parser.add_argument("command", choices=("summaries", "stage1", "fidelity", "stage2", "audit", "decide", "forget"))
    parser.add_argument("--split", choices=("dev", "confirm"), required=True)
    parser.add_argument("--model", default="~/.infinito/models/potion-multilingual-int8")
    parser.add_argument("--out", default="artifacts/m2")
    parser.add_argument("--budget", type=int, default=DECISIVE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu-layers", type=int, help="layers of the reader on the graphics card (see GPU_LAYERS)")
    args = parser.parse_args(argv)
    if args.gpu_layers:
        GPU_LAYERS[READER] = args.gpu_layers
    if args.command == "forget" and args.split != "confirm":
        raise SystemExit("El olvido se mide en CONFIRM.")
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":  # M1's request not to idle-sleep while the run lasts
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for seed in split_seeds(args.split):
        (out / seed[:8]).mkdir(parents=True, exist_ok=True)
        started = time.time()
        if args.command == "summaries":
            found = _summaries(seed, out)
            print(f"{seed[:8]}: {len(found)} resúmenes en {time.time() - started:.0f} s", flush=True)
        elif args.command == "fidelity":
            items = {m.id: m for m in gen.memories(gen.persona(seed))}
            print(seed[:8], json.dumps(fidelity(_summaries(seed, out), items)), flush=True)
        elif args.command in ("audit", "decide"):
            continue  # they read what stage1 and stage2 wrote, below
        elif args.command in ("stage2", "forget"):
            run = stage2 if args.command == "stage2" else forget_run
            rows = run(seed, _ranker(args.model), out, args.budget, *([args.limit] if args.command == "stage2" else []))
            (out / seed[:8] / f"{args.command}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            print(f"{seed[:8]}: {len(rows)} filas en {time.time() - started:.0f} s", flush=True)
        else:
            rows = stage1(seed, _ranker(args.model), out)
            (out / seed[:8] / "stage1.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                                                         encoding="utf-8")
            print(f"{seed[:8]}: {len(rows)} filas en {time.time() - started:.0f} s", flush=True)
    if args.command in ("audit", "decide"):
        name = "stage2.jsonl" if args.command == "audit" else "stage1.jsonl"
        rows = [json.loads(line) for seed in split_seeds(args.split)
                for line in (out / seed[:8] / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.command == "decide":
            budget, share = decide_budget(rows)
            print(json.dumps({"budget": budget, "a0_full_S_20y_1024": round(share, 4)}))
        else:
            sheet, key = audit_sheet(rows)
            (out / "audit_sheet.json").write_text(json.dumps(sheet, ensure_ascii=False, indent=1), encoding="utf-8")
            (out / "audit_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"Hoja ciega en {out / 'audit_sheet.json'}; la clave, aparte, en {out / 'audit_key.json'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
