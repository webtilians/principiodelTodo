"""Isolated SQLite DEV design. Not an app endpoint or a migration."""
from dataclasses import dataclass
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
    def __init__(self, suppression_key: bytes, image: bytes | None = None):
        self._key = suppression_key
        self.db = sqlite3.connect(":memory:")
        if image is not None:
            self.db.deserialize(image)
            if self.db.execute("PRAGMA user_version").fetchone()[0] != 1:
                self.db.close()
                raise ValueError("unsupported experimental image; no automatic migration")
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            PRAGMA secure_delete=ON;
            PRAGMA user_version=1;
            CREATE TABLE IF NOT EXISTS bodies(
                scope TEXT NOT NULL, content BLOB NOT NULL,
                id INTEGER PRIMARY KEY,
                UNIQUE(scope, content), UNIQUE(scope, id));
            CREATE TABLE IF NOT EXISTS originals(
                scope TEXT NOT NULL, revision TEXT NOT NULL, note TEXT NOT NULL, body INTEGER NOT NULL,
                PRIMARY KEY(scope, revision),
                FOREIGN KEY(scope, body) REFERENCES bodies(scope, id) ON DELETE CASCADE);
            CREATE TABLE IF NOT EXISTS suppressed(tag BLOB PRIMARY KEY NOT NULL);
        """)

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
        scope, revision = self._scope(original.scope), original.revision_id
        if not revision or not original.note_id or not content:
            return False
        with self.db:
            if self._suppression_exists(original):
                return False
            previous = self._get(scope, revision)
            if previous is not None:
                return previous[1:] == (content, original.note_id)
            self.db.execute("INSERT INTO bodies(scope,content) VALUES (?,?) ON CONFLICT(scope,content) DO NOTHING",
                            (scope, content))
            self.db.execute("""INSERT INTO originals(scope,revision,note,body)
                               SELECT scope, ?, ?, id FROM bodies WHERE scope=? AND content=?""",
                            (revision, original.note_id, scope, content))
        return True

    def _get(self, scope: str, revision: str):
        return self.db.execute("""SELECT b.id,b.content,o.note FROM originals o
                           JOIN bodies b ON b.scope=o.scope AND b.id=o.body
                           WHERE o.scope=? AND o.revision=?""", (scope, revision)).fetchone()

    def read(self, scope: Scope, revision_id: str, *, allowed: frozenset[Original]) -> bytes | None:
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
class RestoredRead:
    status: str
    content: bytes | None = None


def review_restored(restored: OriginalBindings, original: Original, *, allowed: frozenset[Original],
                    current: OriginalBindings | None = None,
                    lineage: VerifiedLineage | None = None) -> RestoredRead:
    """Read-only review of an isolated older image, never a current-source certificate."""
    if original not in allowed:
        return RestoredRead("unavailable")
    if (current is None or lineage is None or lineage.scope != original.scope
            or lineage.backup_generation < 0 or lineage.current_generation <= lineage.backup_generation
            or not hmac.compare_digest(restored._key, current._key)):
        return RestoredRead("unverified")
    if current._suppression_exists(original):
        return RestoredRead("forgotten")
    content = restored.read(original.scope, original.revision_id, allowed=allowed)
    return RestoredRead("restored_only", content) if content is not None else RestoredRead("unavailable")
