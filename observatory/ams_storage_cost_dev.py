"""Deterministic storage trade-off with equivalent source identities."""
import json
import sqlite3

from observatory.ams_original_bindings import Original, OriginalBindings, Scope


def measure(*, groups: int, repeats: int, body_bytes: int) -> dict:
    if groups < 1 or repeats < 1 or body_bytes < 16:
        raise ValueError("invalid DEV workload")
    shared = OriginalBindings(b"dev-fixture-key")
    compact = OriginalBindings(b"dev-fixture-key", compact=True)
    flat = sqlite3.connect(":memory:")
    flat.execute("""CREATE TABLE flat(
        scope TEXT NOT NULL, revision TEXT NOT NULL, note TEXT NOT NULL, content BLOB NOT NULL,
        PRIMARY KEY(scope,revision))""")
    scope = Scope("lab", "workspace")
    scope_key = shared._scope(scope)
    expected = []
    try:
        for i in range(groups):
            prefix = f"{i:012x}:".encode()
            body = prefix + b"x" * (body_bytes - len(prefix))
            for j in range(repeats):
                original = Original(scope, f"source-{i:06}-{j:02}", f"episode-{i:06}-{j:02}")
                if not shared.bind(original, body) or not compact.bind(original, body):
                    raise AssertionError("shared writer lost authorized revision")
                flat.execute("INSERT INTO flat VALUES (?,?,?,?)",
                             (scope_key, original.revision_id, original.note_id, body))
                expected.append((original, body))
        flat.commit()
        for original, body in expected:
            plain = flat.execute("SELECT note,content FROM flat WHERE scope=? AND revision=?",
                                 (scope_key, original.revision_id)).fetchone()
            observed = shared.read(scope, original.revision_id, allowed=frozenset({original}))
            if (original.scope != scope or plain != (original.note_id, body) or observed != body
                    or compact.read(scope, original.revision_id, allowed=frozenset({original})) != body):
                raise AssertionError("unmatched exact read")
        return {"groups": groups, "repeats": repeats, "body_bytes": body_bytes,
                "matched_reads_per_arm": len(expected), "flat_image_bytes": len(flat.serialize()),
                "shared_image_bytes": len(shared.snapshot()), "compact_image_bytes": len(compact.snapshot())}
    finally:
        flat.close()
        shared.close()
        compact.close()


if __name__ == "__main__":
    print(json.dumps({"sqlite_version": sqlite3.sqlite_version,
                      "workloads": [measure(groups=256, repeats=n, body_bytes=b)
                                    for b in (64, 1024) for n in (1, 2, 5, 20)]}, indent=2))
