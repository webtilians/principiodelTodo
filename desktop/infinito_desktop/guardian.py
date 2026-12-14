"""Manual, local file metadata snapshots. No daemon, content reads, upload, or threat claims."""
import hashlib
import os
import sqlite3
import stat
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import NamedTuple

_APPLICATION_ID = 0x49464731  # IFG1, never initialize an existing unrelated database
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SKIP = {".git", ".svn", ".hg", ".venv", "node_modules", "__pycache__", ".ssh", ".gnupg", ".aws"}
_SECRET_SUFFIX = {".pem", ".key", ".pfx", ".p12", ".kdbx", ".ppk"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS baseline (
    root TEXT PRIMARY KEY, checked_at TEXT NOT NULL, root_identity TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    root TEXT NOT NULL, path TEXT NOT NULL, identity TEXT,
    size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, PRIMARY KEY (root, path)
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY, root TEXT NOT NULL, since TEXT NOT NULL, until TEXT NOT NULL,
    kind TEXT NOT NULL, path TEXT NOT NULL, previous_path TEXT
);
CREATE INDEX IF NOT EXISTS events_root ON events(root, seq);
"""


class Incomplete(RuntimeError):
    """No conclusion can be made from an incomplete snapshot."""


class File(NamedTuple):
    identity: str | None
    size: int
    mtime_ns: int


def _link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & _REPARSE)


def _identity(info: os.stat_result) -> str | None:
    if not info.st_ino:
        return None
    birth = getattr(info, "st_birthtime_ns", info.st_ctime_ns if os.name == "nt" else None)
    return f"{info.st_dev}:{info.st_ino}:{birth if birth is not None else ''}"


def _root(root: Path) -> tuple[Path, str, os.stat_result]:
    root = Path(os.path.abspath(root))
    if os.name == "nt" and root.drive.startswith(chr(92) * 2):
        raise Incomplete("choose_local_project_directory")
    try:
        # Refuse a link anywhere in the requested chain, not just at the leaf.
        if any(_link(p.lstat()) for p in (root, *root.parents)):
            raise Incomplete("root_link")
        current = root.lstat()
        if not stat.S_ISDIR(current.st_mode):
            raise Incomplete("not_directory")
    except OSError:
        raise Incomplete("root_unavailable") from None
    if root == root.parent or root == Path.home():
        raise Incomplete("choose_project_subdirectory")
    return root, hashlib.sha256(os.fsencode(os.path.normcase(root))).hexdigest(), current


def _excluded(name: str, inspector, forbidden) -> bool:
    lower = name.casefold()
    if (lower in _SKIP or lower.startswith(".env") or lower.startswith("credentials")
            or lower.startswith("secrets") or Path(lower).suffix in _SECRET_SUFFIX):
        return True
    try:
        name.encode("utf-8", errors="strict")
    except UnicodeError:
        return True
    return (any(ord(c) < 32 or ord(c) == 127 for c in name)
            or inspector.inspect(name).level == forbidden)


def _inventory(root: Path, root_stat: os.stat_result) -> tuple[dict[str, File], int, set[str]]:
    from infinito3.safety import SafetyLevel, SensitiveInformationFilter

    inspector = SensitiveInformationFilter()
    files: dict[str, File] = {}
    pending = [root]
    opaque: set[str] = set()
    skipped = 0
    try:
        while pending:
            folder = pending.pop()
            before = folder.lstat()
            if _link(before) or not stat.S_ISDIR(before.st_mode) or not folder.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
                raise Incomplete("directory_changed")
            with os.scandir(folder) as entries:
                for entry in entries:
                    if _excluded(entry.name, inspector, SafetyLevel.FORBIDDEN):
                        skipped += 1
                        continue
                    path = Path(entry.path)
                    # Use lstat, not DirEntry.stat: on Windows DirEntry may omit volume and inode fields.
                    info = path.lstat()
                    if _link(info) or info.st_dev != root_stat.st_dev:
                        opaque.add(path.relative_to(root).as_posix())
                        skipped += 1
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(path)
                    elif stat.S_ISREG(info.st_mode):
                        files[path.relative_to(root).as_posix()] = File(_identity(info), info.st_size, info.st_mtime_ns)
                    else:
                        skipped += 1
            after = folder.lstat()
            if _link(after) or not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns:
                raise Incomplete("directory_changed")
        latest = root.lstat()
        if _link(latest) or not os.path.samestat(root_stat, latest):
            raise Incomplete("root_changed")
    except (OSError, RuntimeError) as error:
        if isinstance(error, Incomplete):
            raise
        raise Incomplete("directory_unreadable_or_changed") from None
    return files, skipped, opaque


def _covered_previous(old: dict[str, File], opaque: set[str]) -> bool:
    if not opaque:
        return True
    def key(path: PurePosixPath) -> str:
        value = path.as_posix()
        return value.casefold() if os.name == "nt" else value

    excluded = {key(PurePosixPath(value)) for value in opaque}
    for path in map(PurePosixPath, old):
        if any(key(part) in excluded for part in (path, *path.parents)):
            return False
    return True


def _diff(old: dict[str, File], new: dict[str, File]) -> list[tuple[str, str, str | None]]:
    missing, added = old.keys() - new.keys(), new.keys() - old.keys()
    # Hard links or missing identifiers do not support a unique move inference.
    prior_count = Counter(x.identity for x in old.values() if x.identity)
    current_count = Counter(x.identity for x in new.values() if x.identity)
    removed_by_id = {old[p].identity: p for p in missing if prior_count[old[p].identity] == 1}
    moves = []
    for path in sorted(added):
        identity = new[path].identity
        earlier = removed_by_id.get(identity)
        if earlier is not None and current_count[identity] == 1 and old[earlier] == new[path]:
            moves.append(("possible_move", path, earlier))
            missing.remove(earlier)
    moved_to = {p for _, p, _ in moves}
    modified = [("modified_metadata", p, None) for p in sorted(old.keys() & new.keys()) if old[p] != new[p]]
    return (moves + modified + [("created_observed", p, None) for p in sorted(added - moved_to)]
            + [("removed_observed", p, None) for p in sorted(missing)])


def _state_path(db: Path, root: Path) -> Path:
    db = db.resolve()
    if db.is_relative_to(root):
        raise Incomplete("state_path_inside_project")
    return db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def snapshot(root: Path, db: Path) -> dict:
    try:
        root, key, initial = _root(root)
        db = _state_path(db, root)
        db.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(db, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            app_id = conn.execute("PRAGMA application_id").fetchone()[0]
            if app_id != _APPLICATION_ID:
                if app_id or conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise Incomplete("state_path_is_not_guardian")
                for schema in _SCHEMA.split(";"):
                    if schema.strip():
                        conn.execute(schema)
                conn.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
            observed_from = _now()
            files, skipped, opaque = _inventory(root, initial)
            previous = conn.execute("SELECT checked_at, root_identity FROM baseline WHERE root=?", (key,)).fetchone()
            # If the directory disappeared and a new one took its place, do not report the old files as removed.
            identity = _identity(initial) or ""
            if previous and (not identity or previous[1] != identity):
                raise Incomplete("root_identity_changed")
            checked = _now()
            old = {row[0]: File(*row[1:]) for row in conn.execute(
                "SELECT path,identity,size,mtime_ns FROM files WHERE root=?", (key,))}
            if not _covered_previous(old, opaque):
                # Visibility was lost, not the originals. Do not advance the capture or invent removals.
                raise Incomplete("tracked_path_became_opaque")
            changes = _diff(old, files) if previous else []
            if previous:
                conn.executemany("INSERT INTO events(root,since,until,kind,path,previous_path) VALUES(?,?,?,?,?,?)",
                                 [(key, previous[0], checked, kind, path, prior) for kind, path, prior in changes])
            conn.execute("DELETE FROM files WHERE root=?", (key,))
            conn.executemany("INSERT INTO files(root,path,identity,size,mtime_ns) VALUES(?,?,?,?,?)",
                             [(key, path, *meta) for path, meta in files.items()])
            conn.execute("INSERT OR REPLACE INTO baseline(root,checked_at,root_identity) VALUES(?,?,?)",
                         (key, checked, identity))
            conn.commit()
        return {"status": "compared" if previous else "baseline", "coverage": "metadata_snapshot_not_event_log",
                "files": len(files), "skipped": skipped, "scan_started": observed_from, "checked_at": checked,
                "previous": previous[0] if previous else None, "events": dict(Counter(c[0] for c in changes))}
    except Incomplete as error:
        return {"status": "incomplete", "reason": str(error), "baseline_updated": False}
    except (OSError, sqlite3.Error):
        return {"status": "incomplete", "reason": "local_state_unavailable", "baseline_updated": False}


def history(root: Path, db: Path, limit: int) -> dict:
    try:
        # History remains usable when the watched folder is offline; require the same absolute spelling.
        root = Path(os.path.abspath(root))
        db = _state_path(db, root)
        key = hashlib.sha256(os.fsencode(os.path.normcase(root))).hexdigest()
        if not db.is_file():
            return {"status": "no_baseline", "events": []}
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
            if conn.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
                raise Incomplete("state_path_is_not_guardian")
            if not conn.execute("SELECT 1 FROM baseline WHERE root=?", (key,)).fetchone():
                return {"status": "no_baseline", "events": []}
            rows = conn.execute("SELECT since,until,kind,path,previous_path FROM events "
                                "WHERE root=? ORDER BY seq DESC LIMIT ?", (key, limit)).fetchall()
        return {"status": "history", "coverage": "estimated_intervals_not_exact_event_times",
                "events": [dict(zip(("since", "until", "kind", "path", "previous_path"), row)) for row in rows]}
    except Incomplete as error:
        return {"status": "incomplete", "reason": str(error), "events": []}
    except (OSError, sqlite3.Error):
        return {"status": "incomplete", "reason": "local_state_unavailable", "events": []}
