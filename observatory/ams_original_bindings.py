"""Isolated SQLite DEV design. Not an app endpoint or a migration."""
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import sqlite3


@dataclass(frozen=True)
class Scope:
    account: str
    project: str


@dataclass(frozen=True)
class Original:
    # Construct only from source identity verified outside this store.
    scope: Scope
    revision_id: str
    note_id: str  # verified logical occurrence; never inferred from equal bytes


class OriginalBindings:
    def __init__(self, suppression_key: bytes, image: bytes | None = None, *, compact: bool = False,
                 _restored: bool = False):
        self._key = suppression_key
        self._restored = _restored
        self._backup_digest = sha256(image).digest() if _restored and image is not None else None
        self.db = sqlite3.connect(":memory:")
        version = 2 if compact else 1
        if image is not None:
            self.db.deserialize(image)
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, 2):
                self.db.close()
                raise ValueError("unsupported experimental image; no automatic migration")
        self.compact = version == 2
        self.db.executescript(f"""
            PRAGMA foreign_keys=ON;
            PRAGMA secure_delete=ON;
            PRAGMA user_version={version};
        """)
        if self.compact:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS bodies(
                    scope TEXT NOT NULL, content BLOB NOT NULL, fingerprint BLOB NOT NULL,
                    id INTEGER PRIMARY KEY, UNIQUE(scope, id));
                CREATE INDEX IF NOT EXISTS body_lookup ON bodies(scope, fingerprint);
            """)
        else:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS bodies(
                    scope TEXT NOT NULL, content BLOB NOT NULL, id INTEGER PRIMARY KEY,
                    UNIQUE(scope, content), UNIQUE(scope, id));
            """)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS originals(
                scope TEXT NOT NULL, revision TEXT NOT NULL, note TEXT NOT NULL, body INTEGER NOT NULL,
                PRIMARY KEY(scope, revision),
                FOREIGN KEY(scope, body) REFERENCES bodies(scope, id) ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS suppressed(tag BLOB PRIMARY KEY NOT NULL);
        """)

        if self._restored:
            self.db.execute("PRAGMA query_only=ON")

    @classmethod
    def open_backup(cls, suppression_key: bytes, image: bytes):
        """Open a lab backup for guarded historical review, never admission."""
        return cls(suppression_key, image, _restored=True)

    @staticmethod
    def _fingerprint(content: bytes) -> bytes:
        return sha256(content).digest()

    def _bind_body(self, scope: str, content: bytes) -> int:
        if self.compact:
            fingerprint = self._fingerprint(content)
            row = self.db.execute("SELECT id FROM bodies WHERE scope=? AND fingerprint=? AND content=?",
                                  (scope, fingerprint, content)).fetchone()
            if row:
                return row[0]
            return self.db.execute("INSERT INTO bodies(scope,fingerprint,content) VALUES (?,?,?)",
                                   (scope, fingerprint, content)).lastrowid
        self.db.execute("INSERT INTO bodies(scope,content) VALUES (?,?) ON CONFLICT(scope,content) DO NOTHING",
                        (scope, content))
        return self.db.execute("SELECT id FROM bodies WHERE scope=? AND content=?", (scope, content)).fetchone()[0]

    @staticmethod
    def _scope(scope: Scope) -> str:
        return json.dumps((scope.account, scope.project), separators=(",", ":"), ensure_ascii=False)

    def _tag(self, scope: str, revision: str, kind: str = "revision") -> bytes:
        identity = json.dumps((kind, scope, revision), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hmac.digest(self._key, b"ams-dev-revision\0" + identity, "sha256")

    def snapshot(self) -> bytes:
        return self.db.serialize()

    def close(self):
        self.db.close()

    def bind(self, original: Original, content: bytes) -> bool:
        return self.admit(original, content) != "unavailable"

    def admit(self, original: Original, content: bytes, *, pin_event_scope: bool = False) -> str:
        """Classify a verified local write; a duplicate requires a live exact original.

        pin_event_scope is for prospective, qualified device event identities.
        It is not a backfill for old images nor authority to grant access.
        """
        scope, revision = self._scope(original.scope), original.revision_id
        if self._restored or not revision or not original.note_id or not content:
            return "unavailable"
        with self.db:
            if self._suppression_exists(original):
                return "unavailable"
            if pin_event_scope:
                self.db.execute("""CREATE TABLE IF NOT EXISTS device_event_scopes(
                    event_tag BLOB PRIMARY KEY NOT NULL, scope_tag BLOB NOT NULL)""")
                event_tag = self._tag(original.scope.account, revision, "device-event-across-projects")
                scope_tag = self._tag(scope, revision, "device-event-in-project")
                previous_scope = self.db.execute(
                    "SELECT scope_tag FROM device_event_scopes WHERE event_tag=?", (event_tag,)
                ).fetchone()
                if previous_scope is not None and not hmac.compare_digest(previous_scope[0], scope_tag):
                    return "unavailable"
            previous = self._get(scope, revision)
            if previous is not None and previous[1:] != (content, original.note_id):
                return "unavailable"
            if pin_event_scope and previous_scope is None:
                self.db.execute("INSERT INTO device_event_scopes VALUES (?,?)", (event_tag, scope_tag))
            if previous is not None:
                return "duplicate"
            body = self._bind_body(scope, content)
            self.db.execute("INSERT INTO originals(scope,revision,note,body) VALUES (?,?,?,?)",
                            (scope, revision, original.note_id, body))
        return "stored"

    def _get(self, scope: str, revision: str):
        return self.db.execute("""SELECT b.id,b.content,o.note FROM originals o
                           JOIN bodies b ON b.scope=o.scope AND b.id=o.body
                           WHERE o.scope=? AND o.revision=?""", (scope, revision)).fetchone()

    def read(self, scope: Scope, revision_id: str, *, allowed: frozenset[Original]) -> bytes | None:
        if self._restored:
            return None
        return self._read_granted(scope, revision_id, allowed=allowed)

    def _read_granted(self, scope: Scope, revision_id: str, *, allowed: frozenset[Original]) -> bytes | None:
        grants = {item.note_id for item in allowed if item.scope == scope and item.revision_id == revision_id}
        if not grants:
            return None
        row = self._get(self._scope(scope), revision_id)
        return row[1] if row is not None and row[2] in grants else None

    def _suppression_exists(self, original: Original) -> bool:
        scope = self._scope(original.scope)
        tags = (self._tag(scope, original.revision_id), self._tag(scope, original.note_id, "note"))
        return self.db.execute("SELECT 1 FROM suppressed WHERE tag IN (?,?)", tags).fetchone() is not None

    def forget_note(self, original: Original) -> bool:
        """Trusted lab fixture only; remove one verified logical note, not every copy of its text."""
        if self._restored:
            return False
        scope = self._scope(original.scope)
        with self.db:
            current = self._get(scope, original.revision_id)
            if current is None or current[2] != original.note_id:
                return False
            bindings = self.db.execute("SELECT revision FROM originals WHERE scope=? AND note=?",
                                       (scope, original.note_id)).fetchall()
            tags = [self._tag(scope, revision) for (revision,) in bindings]
            tags.append(self._tag(scope, original.note_id, "note"))
            self.db.executemany("INSERT INTO suppressed(tag) VALUES (?)", ((tag,) for tag in tags))
            self.db.execute("DELETE FROM originals WHERE scope=? AND note=?", (scope, original.note_id))
            self.db.execute("""DELETE FROM bodies WHERE scope=? AND NOT EXISTS
                              (SELECT 1 FROM originals WHERE originals.scope=bodies.scope AND body=bodies.id)""",
                            (scope,))
        return True


@dataclass(frozen=True)
class VerifiedLineage:
    # Must be established outside the snapshot. Test input only, not a proof format.
    scope: Scope
    backup_generation: int
    current_generation: int


@dataclass(frozen=True)
class VerifiedImageLineage(VerifiedLineage):
    # Checkpoints attested by the trusted caller, not taken from the backup.
    backup_digest: bytes
    current_digest: bytes


@dataclass(frozen=True)
class RestoredRead:
    status: str
    content: bytes | None = None


def review_restored(restored: OriginalBindings, original: Original, *, allowed: frozenset[Original],
                    current: OriginalBindings | None = None,
                    lineage: VerifiedLineage | None = None) -> RestoredRead:
    """Read-only review of an isolated older image, never a current-source certificate."""
    return review_restored_batch(restored, (original,), allowed=allowed, current=current, lineage=lineage)[0]


def review_restored_batch(restored: OriginalBindings, originals: tuple[Original, ...], *,
                          allowed: frozenset[Original], current: OriginalBindings | None = None,
                          lineage: VerifiedLineage | None = None) -> tuple[RestoredRead, ...]:
    """Reuse one image proof within a single-threaded lab read, never across calls."""
    proven = False
    if (current is not None and not current._restored and lineage is not None
            and lineage.backup_generation >= 0 and lineage.current_generation > lineage.backup_generation
            and any(o in allowed and o.scope == lineage.scope for o in originals)
            and hmac.compare_digest(restored._key, current._key)):
        proven = not restored._restored or (
            isinstance(lineage, VerifiedImageLineage)
            and restored._backup_digest == lineage.backup_digest
            and sha256(current.snapshot()).digest() == lineage.current_digest
        )

    def classify(original):
        if original not in allowed:
            return RestoredRead("unavailable")
        if not proven or lineage.scope != original.scope:
            return RestoredRead("unverified")
        if current._suppression_exists(original):
            return RestoredRead("forgotten")
        content = restored._read_granted(original.scope, original.revision_id, allowed=allowed)
        return RestoredRead("restored_only", content) if content is not None else RestoredRead("unavailable")

    return tuple(map(classify, originals))
