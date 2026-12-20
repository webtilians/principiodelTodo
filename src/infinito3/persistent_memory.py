import hashlib
import json
import math
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from .interfaces import EmbeddingProvider
from .types import MaintenanceReport, MemoryKind, MemoryRecord, MemoryStatus


_TOKEN_RE = re.compile(r"[\wáéíóúüñ]+", re.I)


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HashEmbeddingProvider:
    """Deterministic local embedding baseline with no external dependency.

    It is intentionally simple and primarily useful for tests/offline operation.
    A semantic provider such as OpenAI can be injected through the same protocol.
    """

    def __init__(self, dimensions: int = 128):
        self.dimensions = dimensions

    def embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dimensions
            sign = 1.0 if ((value >> 8) & 1) else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class OpenAIEmbeddingProvider:
    """Thin adapter around an already-created OpenAI-compatible client."""

    def __init__(self, client, model: str = "text-embedding-3-small"):
        self.client = client
        self.model = model

    def embed(self, text: str) -> List[float]:
        response = self.client.embeddings.create(input=[text], model=self.model)
        return list(response.data[0].embedding)


@dataclass(frozen=True)
class ExtractedFact:
    subject: str
    predicate: str
    value: str
    exclusive: bool = False


class SimpleFactExtractor:
    """Conservative structured-fact extractor for user-model memories.

    Only patterns whose semantics are clear are structured. Unrecognized text
    remains a normal memory instead of being forced into a brittle schema.
    """

    _PATTERNS: Tuple[Tuple[re.Pattern, str, bool], ...] = (
        (re.compile(r"\bme llamo\s+([^,.!?]+)", re.I), "name", True),
        (re.compile(r"\bmi nombre es\s+([^,.!?]+)", re.I), "name", True),
        (re.compile(r"\bvivo en\s+([^,.!?]+)", re.I), "location", True),
        (re.compile(r"\btengo\s+(\d{1,3})\s+años\b", re.I), "age", True),
        (re.compile(r"\bmi color favorito es\s+([^,.!?]+)", re.I), "favorite_color", True),
        (re.compile(r"\bmi bici es\s+([^,.!?]+)", re.I), "bike", True),
        (re.compile(r"\bme gusta\s+([^,.!?]+)", re.I), "likes", False),
        (re.compile(r"\bme encanta\s+([^,.!?]+)", re.I), "likes", False),
        (re.compile(r"\bprefiero\s+([^,.!?]+)", re.I), "prefers", False),
    )
    # A person has one of these at a time, so their values are the history of one fact. "Likes" and "prefers" are
    # not: "me gusta el café" and "me gusta correr" are two facts that happen to share a predicate.
    EXCLUSIVE_PREDICATES = frozenset(predicate for _, predicate, exclusive in _PATTERNS if exclusive)

    # A value ends where the next clause starts: "Ana y vivo en Madrid" gives
    # the name "Ana", while "Castilla y León" stays whole.
    _NEXT_CLAUSE = re.compile(
        r"\s+(?:(?:y|e|pero|and|but)\s+(?=(?:vivo|tengo|soy|estoy|trabajo|me|mi|mis|i|my)\b)"
        r"|(?:desde|hace|since)\b)",
        re.I,
    )

    def extract(self, text: str, kind: MemoryKind) -> Optional[ExtractedFact]:
        if kind != MemoryKind.USER_MODEL:
            return None
        for pattern, predicate, exclusive in self._PATTERNS:
            match = pattern.search(text)
            if match:
                value = _normalize_text(self._NEXT_CLAUSE.split(match.group(1), 1)[0]).strip()
                if value:
                    return ExtractedFact("user", predicate, value, exclusive)
        return None


class RecallRow(NamedTuple):
    """Read-only projection for recall. Never used for scoring or writes to the store."""
    id: str
    content: str
    metadata: dict
    created_at: datetime


class SQLiteCognitiveMemoryStore:
    """Persistent cognitive memory with hybrid retrieval and memory lineage.

    Core properties:
    - SQLite persistence
    - optional semantic embeddings
    - lexical + vector + cognitive ranking
    - reinforcement of repeated facts
    - contradiction/supersession for exclusive facts
    - reversible forgetting
    - consolidation for imported/legacy duplicates
    """

    def __init__(
        self,
        path: str = "data/infinito3_memory.db",
        embedding_provider: Optional[EmbeddingProvider] = None,
        fact_extractor: Optional[SimpleFactExtractor] = None,
    ):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider or HashEmbeddingProvider()
        self.fact_extractor = fact_extractor or SimpleFactExtractor()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._vector_cache: Dict[str, Tuple[Optional[List[float]], float]] = {}
        self._token_cache: Dict[str, Counter] = {}
        # Called as on_insert(connection, record) inside the transaction that inserts a new memory, so that what it
        # writes is kept only with the memory. None unless INFINITO_ADAPTIVE_CONTEXT=on (adaptive_context.py).
        self.on_insert = None
        # Called as on_purge(memory_ids) once purge has deleted them, before it returns, so that what was built from
        # them elsewhere goes too. None unless INFINITO_MAM_BETA1=shadow (mam_beta1.py); a failure there is ignored.
        self.on_purge = None
        self._init_schema()
        latest = self._conn.execute("SELECT MAX(updated_at) AS t FROM memories").fetchone()["t"]
        self._last_write = datetime.fromisoformat(latest) if latest else datetime.min

    def _tick(self) -> datetime:
        """Return a write time later than every earlier write in this store.

        The context lists memories by this time, so two statements written in
        the same clock tick must still say which one came last.
        """
        now = datetime.utcnow()
        if now <= self._last_write:
            now = self._last_write + timedelta(microseconds=1)
        self._last_write = now
        return now

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def to_bytes(self) -> bytes:
        """The whole database as one image (Python 3.11+), for a caller that keeps it encrypted.

        VACUUM first, so pages freed by a forget request are not in the image at all.
        """
        with self._lock:
            self._conn.execute("VACUUM")
            return self._conn.serialize()

    @classmethod
    def from_bytes(cls, image: Optional[bytes], embedding_provider: Optional[EmbeddingProvider] = None,
                   ) -> "SQLiteCognitiveMemoryStore":
        """A store held only in memory, loaded from an image made by to_bytes (empty when there is none)."""
        store = cls(path=":memory:", embedding_provider=embedding_provider)
        if image:
            if image[18:20] == b"\x02\x02":
                # A file kept in WAL mode: an in-memory database cannot open it as such, so mark it
                # as an ordinary rollback-journal database (header bytes 18-19), as SQLite itself does.
                image = image[:18] + b"\x01\x01" + image[20:]
            with store._lock:
                store._conn.deserialize(image)
                store._init_schema()  # tables an older image lacks, and this connection's pragmas
                latest = store._conn.execute("SELECT MAX(updated_at) AS t FROM memories").fetchone()["t"]
                store._last_write = datetime.fromisoformat(latest) if latest else datetime.min
        return store

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # Deleted rows are overwritten, not left in free pages.
            self._conn.execute("PRAGMA secure_delete=ON")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS forget_log (purged_at TEXT NOT NULL, purged_count INTEGER NOT NULL)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    normalized_content TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    importance REAL NOT NULL,
                    confidence REAL NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    embedding_json TEXT,
                    fact_subject TEXT,
                    fact_predicate TEXT,
                    fact_value TEXT,
                    status TEXT NOT NULL,
                    supersedes_id TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_fact ON memories(fact_subject, fact_predicate, fact_value)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_normalized ON memories(normalized_content)"
            )

    def _safe_embed(self, text: str) -> Optional[List[float]]:
        try:
            return list(self.embedding_provider.embed(text))
        except Exception:
            return None

    def add(self, record: MemoryRecord, *, alone: bool = False) -> MemoryRecord:
        """alone: a memory of its own, such as a photo with the same words as another. It is never merged with
        another one, and it replaces none."""
        normalized = _normalize_text(record.content)
        if not normalized:
            return record

        fact = None if alone else self.fact_extractor.extract(record.content, record.kind)
        if fact:
            record.fact_subject = fact.subject
            record.fact_predicate = fact.predicate
            record.fact_value = fact.value

        embedding = self._safe_embed(record.content)

        with self._lock, self._conn:
            now = self._tick()
            record.updated_at = now
            # A device observation remains a separate episode even when an agent repeats its words.
            exact = None
            if not alone:
                matches = self._conn.execute(
                    "SELECT * FROM memories WHERE normalized_content = ? AND status = ? ORDER BY rowid",
                    (normalized, MemoryStatus.ACTIVE.value),
                )
                exact = next((row for row in matches
                              if not json.loads(row["metadata_json"] or "{}").get("device_observation")), None)
            if exact is not None:
                return self._reinforce(exact, record)

            if fact is not None:
                equivalent = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE fact_subject = ? AND fact_predicate = ? AND fact_value = ? AND status = ?
                    ORDER BY updated_at DESC, rowid DESC LIMIT 1
                    """,
                    (fact.subject, fact.predicate, fact.value, MemoryStatus.ACTIVE.value),
                ).fetchone()
                if equivalent is not None:
                    return self._reinforce(equivalent, record)

                if fact.exclusive:
                    previous = self._conn.execute(
                        """
                        SELECT * FROM memories
                        WHERE fact_subject = ? AND fact_predicate = ? AND status = ? AND fact_value != ?
                        ORDER BY updated_at DESC, rowid DESC LIMIT 1
                        """,
                        (fact.subject, fact.predicate, MemoryStatus.ACTIVE.value, fact.value),
                    ).fetchone()
                    if previous is not None:
                        record.supersedes_id = previous["id"]
                        self._conn.execute(
                            "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                            (MemoryStatus.SUPERSEDED.value, now.isoformat(), previous["id"]),
                        )

            self._conn.execute(
                """
                INSERT INTO memories (
                    id, content, normalized_content, kind, importance, confidence,
                    metadata_json, created_at, updated_at, last_accessed_at,
                    access_count, embedding_json, fact_subject, fact_predicate,
                    fact_value, status, supersedes_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.content,
                    normalized,
                    record.kind.value,
                    float(record.importance),
                    float(record.confidence),
                    json.dumps(record.metadata, ensure_ascii=False, default=str),
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.last_accessed_at.isoformat() if record.last_accessed_at else None,
                    int(record.access_count),
                    json.dumps(embedding) if embedding is not None else None,
                    record.fact_subject,
                    record.fact_predicate,
                    record.fact_value,
                    record.status.value,
                    record.supersedes_id,
                ),
            )
            if self.on_insert is not None:
                self.on_insert(self._conn, record)
        return record

    def _reinforce(self, row: sqlite3.Row, incoming: MemoryRecord) -> MemoryRecord:
        """The same memory said again. What it says about itself and the earlier copy did not (what kind it is, where it
        came from, whose project it is) is added; what the earlier copy already said stays."""
        metadata = json.loads(row["metadata_json"] or "{}")
        metadata["reinforcement_count"] = int(metadata.get("reinforcement_count", 0)) + 1
        for key in ("kind", "source", "project"):
            if (incoming.metadata or {}).get(key) and not metadata.get(key):
                metadata[key] = incoming.metadata[key]
        importance = max(float(row["importance"]), float(incoming.importance))
        confidence = min(1.0, float(row["confidence"]) + 0.05)
        now = self._tick().isoformat()
        self._conn.execute(
            """
            UPDATE memories
            SET importance = ?, confidence = ?, metadata_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (importance, confidence, json.dumps(metadata, ensure_ascii=False), now, row["id"]),
        )
        refreshed = self._conn.execute("SELECT * FROM memories WHERE id = ?", (row["id"],)).fetchone()
        return self._row_to_record(refreshed)

    def get(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def recall_rows(self) -> List[RecallRow]:
        """Same active snapshot and tie order as all(), without copying stored vectors or fact fields."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, metadata_json, created_at FROM memories WHERE status = ? ORDER BY created_at, rowid",
                (MemoryStatus.ACTIVE.value,),
            ).fetchall()
        return [RecallRow(mid, text, json.loads(meta or "{}"), datetime.fromisoformat(created))
                for mid, text, meta, created in rows]

    def all(self, include_inactive: bool = False) -> List[MemoryRecord]:
        with self._lock:
            if include_inactive:
                # rowid breaks ties between writes that share a timestamp.
                rows = self._conn.execute("SELECT * FROM memories ORDER BY created_at, rowid").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE status = ? ORDER BY created_at, rowid",
                    (MemoryStatus.ACTIVE.value,),
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def _rank(self, query: str, statuses: Sequence[str]) -> List[Tuple[float, float, float, sqlite3.Row]]:
        """Score every memory with one of ``statuses``: (score, lexical, vector, row), best first."""
        query_tokens = Counter(_TOKEN_RE.findall(query.lower()))
        query_embedding = self._safe_embed(query)
        query_norm = math.sqrt(sum(v * v for v in query_embedding)) if query_embedding else 0.0
        now = datetime.utcnow()

        marks = ",".join("?" for _ in statuses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE status IN ({marks})", tuple(statuses)
            ).fetchall()

        scored: List[Tuple[float, float, float, sqlite3.Row]] = []
        for row in rows:
            record_tokens = self._tokens(row)
            overlap = sum((query_tokens & record_tokens).values())
            union = sum((query_tokens | record_tokens).values()) or 1
            lexical = overlap / union

            vector = 0.0
            embedding, norm = self._vector(row)
            if query_norm and embedding and norm:
                vector = max(0.0, sum(a * b for a, b in zip(query_embedding, embedding)) / (query_norm * norm))

            created_at = datetime.fromisoformat(row["created_at"])
            age_days = max(0.0, (now - created_at).total_seconds() / 86400.0)
            recency = 0.5 ** (age_days / 90.0)
            access = min(1.0, math.log1p(int(row["access_count"])) / 4.0)

            score = (
                0.42 * lexical
                + 0.38 * vector
                + 0.08 * float(row["importance"])
                + 0.05 * float(row["confidence"])
                + 0.04 * recency
                + 0.03 * access
            )
            scored.append((score, lexical, vector, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _tokens(self, row: sqlite3.Row) -> Counter:
        tokens = self._token_cache.get(row["id"])
        if tokens is None:
            tokens = Counter(_TOKEN_RE.findall(row["content"].lower()))
            self._token_cache[row["id"]] = tokens
        return tokens

    def _vector(self, row: sqlite3.Row) -> Tuple[Optional[List[float]], float]:
        """The memory's embedding and its norm, decoded once per process."""
        cached = self._vector_cache.get(row["id"])
        if cached is None:
            embedding = json.loads(row["embedding_json"]) if row["embedding_json"] else None
            norm = math.sqrt(sum(v * v for v in embedding)) if embedding else 0.0
            cached = (embedding, norm)
            self._vector_cache[row["id"]] = cached
        return cached

    def search(self, query: str, top_k: int = 5, *, record_access: bool = True) -> List[MemoryRecord]:
        scored = [item for item in self._rank(query, (MemoryStatus.ACTIVE.value,))
                  if item[1] > 0.0 or item[2] >= 0.10]
        selected = scored[:top_k]

        if selected and record_access:
            accessed_at = datetime.utcnow().isoformat()
            with self._lock, self._conn:
                self._conn.executemany(
                    """
                    UPDATE memories
                    SET access_count = access_count + 1, last_accessed_at = ?
                    WHERE id = ?
                    """,
                    [(accessed_at, row["id"]) for *_, row in selected],
                )

        records = []
        for _, _, vector, row in selected:
            record = self.get(row["id"])
            if record is not None:
                record.similarity = vector
                records.append(record)
        return records

    def forget_candidates(self, query: str, top_k: Optional[int] = None) -> List[MemoryRecord]:
        """Memories that may hold what a forget request names, most similar first, in any status.

        Superseded and soft-forgotten memories are included: they are not
        retrieved in conversation, but they still hold the information.
        ``top_k=None`` returns every memory.
        """
        statuses = [status.value for status in MemoryStatus]
        records = []
        for _, _, vector, row in self._rank(query, statuses)[:top_k]:
            record = self._row_to_record(row)
            record.similarity = vector
            records.append(record)
        return records

    def purge(self, memory_ids: Sequence[str]) -> int:
        """Delete memories for good, with the history of the facts they hold.

        Rows are deleted, not marked: with ``secure_delete`` SQLite overwrites
        their content, and the write-ahead log is checkpointed so no copy of
        the deleted pages stays behind. Only the time and the number of rows
        are logged.
        """
        with self._lock:
            doomed = set()
            pending = list(memory_ids)
            # Social tags contain the person's name: purge them with either referenced record,
            # even if a tag is inactive. Never follow a tag back to the person or photo.
            social_links = defaultdict(list)
            for record in self.all(include_inactive=True):
                m = record.metadata
                if m.get("people_schema") == "people_memory_v1" and m.get("people_type") == "tag":
                    for parent in (m.get("person_id"), m.get("photo_memory_id")):
                        if isinstance(parent, str):
                            social_links[parent].append(record.id)
            while pending:
                memory_id = pending.pop()
                if memory_id in doomed:
                    continue
                row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if row is None:
                    continue
                doomed.add(memory_id)
                pending.extend(social_links.get(memory_id, ()))
                related = self._conn.execute(
                    "SELECT id FROM memories WHERE supersedes_id = ? OR id = ?",
                    (memory_id, row["supersedes_id"] or ""),
                ).fetchall()
                if row["fact_subject"] and row["fact_predicate"] in SimpleFactExtractor.EXCLUSIVE_PREDICATES:
                    related += self._conn.execute(
                        "SELECT id FROM memories WHERE fact_subject = ? AND fact_predicate = ?",
                        (row["fact_subject"], row["fact_predicate"]),
                    ).fetchall()
                pending.extend(r["id"] for r in related if r["id"] not in doomed)

            if not doomed:
                return 0
            with self._conn:
                self._conn.executemany("DELETE FROM memories WHERE id = ?", [(i,) for i in doomed])
                # A memory's meaning vector (adaptive_context.py) goes with it, whether the flag is on now or not.
                if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meaning_cache'"
                                      ).fetchone():
                    self._conn.executemany("DELETE FROM meaning_cache WHERE memory_id = ?", [(i,) for i in doomed])
                self._conn.execute(
                    "INSERT INTO forget_log (purged_at, purged_count) VALUES (?, ?)",
                    (datetime.utcnow().isoformat(), len(doomed)),
                )
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            for memory_id in doomed:
                self._vector_cache.pop(memory_id, None)
                self._token_cache.pop(memory_id, None)
        if self.on_purge is not None:
            try:
                self.on_purge(sorted(doomed))
            except Exception:  # the memories are deleted whatever a listener does
                pass
        return len(doomed)

    def history_for_fact(self, subject: str, predicate: str) -> List[MemoryRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE fact_subject = ? AND fact_predicate = ?
                ORDER BY created_at, rowid
                """,
                (subject, predicate),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def consolidate(self) -> MaintenanceReport:
        """Merge duplicate/equivalent active records without destroying lineage."""
        active = self.all()
        groups: Dict[Tuple[str, ...], List[MemoryRecord]] = defaultdict(list)
        for record in active:
            # Distinct observed intervals must survive maintenance, not just insertion.
            if record.metadata.get("device_observation"):
                continue
            if record.fact_subject and record.fact_predicate and record.fact_value:
                key = ("fact", record.fact_subject, record.fact_predicate, record.fact_value)
            else:
                key = ("text", _normalize_text(record.content))
            groups[key].append(record)

        consolidated = 0
        with self._lock, self._conn:
            for records in groups.values():
                if len(records) < 2:
                    continue
                records.sort(key=lambda r: (r.importance, r.confidence, r.updated_at), reverse=True)
                winner = records[0]
                for duplicate in records[1:]:
                    self._conn.execute(
                        "UPDATE memories SET status = ?, supersedes_id = ?, updated_at = ? WHERE id = ?",
                        (
                            MemoryStatus.SUPERSEDED.value,
                            winner.id,
                            datetime.utcnow().isoformat(),
                            duplicate.id,
                        ),
                    )
                    consolidated += 1
                self._conn.execute(
                    "UPDATE memories SET confidence = ? WHERE id = ?",
                    (min(1.0, winner.confidence + 0.05 * (len(records) - 1)), winner.id),
                )
        return MaintenanceReport(consolidated=consolidated)

    def forget(
        self,
        min_retention: float = 0.22,
        max_active: Optional[int] = None,
        half_life_days: float = 90.0,
        protect_importance: float = 0.85,
    ) -> MaintenanceReport:
        """Soft-forget weak memories using importance, confidence, age and use.

        Forgotten rows stay in SQLite for audit/restore and are excluded from
        normal retrieval. Highly important memories are protected by default.
        """
        now = datetime.utcnow()
        records = self.all()
        ranked: List[Tuple[float, MemoryRecord]] = []

        durability = {
            MemoryKind.WORKING: 0.05,
            MemoryKind.EPISODIC: 0.25,
            MemoryKind.SEMANTIC: 0.70,
            MemoryKind.USER_MODEL: 0.85,
        }

        for record in records:
            age_days = max(0.0, (now - record.updated_at).total_seconds() / 86400.0)
            recency = 0.5 ** (age_days / half_life_days)
            access = min(1.0, math.log1p(record.access_count) / 4.0)
            retention = (
                0.35 * record.importance
                + 0.25 * record.confidence
                + 0.18 * recency
                + 0.10 * access
                + 0.12 * durability[record.kind]
            )
            ranked.append((retention, record))

        to_forget = {
            record.id
            for retention, record in ranked
            if retention < min_retention and record.importance < protect_importance
        }

        if max_active is not None and len(records) - len(to_forget) > max_active:
            candidates = [
                (retention, record)
                for retention, record in ranked
                if record.id not in to_forget and record.importance < protect_importance
            ]
            candidates.sort(key=lambda item: item[0])
            extra = len(records) - len(to_forget) - max_active
            to_forget.update(record.id for _, record in candidates[:extra])

        if to_forget:
            with self._lock, self._conn:
                self._conn.executemany(
                    "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                    [
                        (MemoryStatus.FORGOTTEN.value, now.isoformat(), memory_id)
                        for memory_id in to_forget
                    ],
                )
        return MaintenanceReport(forgotten=len(to_forget))

    def restore(self, memory_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE memories SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                (
                    MemoryStatus.ACTIVE.value,
                    self._tick().isoformat(),
                    memory_id,
                    MemoryStatus.FORGOTTEN.value,
                ),
            )
        return cursor.rowcount > 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM memories GROUP BY status"
            ).fetchall()
        result = {status.value: 0 for status in MemoryStatus}
        for row in rows:
            result[row["status"]] = int(row["n"])
        return result

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            content=row["content"],
            kind=MemoryKind(row["kind"]),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]) if row["last_accessed_at"] else None,
            access_count=int(row["access_count"]),
            status=MemoryStatus(row["status"]),
            supersedes_id=row["supersedes_id"],
            fact_subject=row["fact_subject"],
            fact_predicate=row["fact_predicate"],
            fact_value=row["fact_value"],
        )
