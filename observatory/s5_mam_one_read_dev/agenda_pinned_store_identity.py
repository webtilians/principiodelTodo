"""DEV pinned SQLite capture identity test, no production or personal data.

Input: directory containing persistent_memory.py, interfaces.py, types.py
from ref 55d810da999c119127232fcfc17a66920f764c44.
Writer reproduces only Device API's metadata/event lookup and store.add
boundary. It does not execute the server registry or the memory gate.
"""
import json
from pathlib import Path
import sys
import tempfile
import types


def main(src):
    package = types.ModuleType("pinned")
    package.__path__ = [str(src)]
    sys.modules["pinned"] = package
    from pinned.persistent_memory import SQLiteCognitiveMemoryStore
    from pinned.types import MemoryKind, MemoryRecord

    def execute(folder, policy, punctuation):
        db = SQLiteCognitiveMemoryStore(str(folder / f"{policy}-{punctuation}.db"))
        try:
            def create(text, episode, thread):
                retained = next((r for r in db.all()
                                 if r.metadata.get("event") == episode), None)
                if retained:
                    return retained.id
                metadata = dict(source="chats vistos por OpenClaw",origin="observed",
                                event=episode,author="fixture",kind="fact")
                if policy == "alone_with_thread":
                    metadata["chat_thread"] = thread
                record = MemoryRecord(content=text,kind=MemoryKind.SEMANTIC,importance=.6,
                                      metadata=metadata)
                return db.add(record, alone=(policy == "alone_with_thread")).id

            a = "En el grupo Equipo, Alex dice «Al final no voy»"
            b = a + ("." if punctuation else "")
            one = create(a, "capture-A", "opaque-A")
            two = create(b, "capture-B", "opaque-B")
            before = len(db.all())
            two_retry = create(b, "capture-B", "opaque-B")
            assert two == two_retry and len(db.all()) == before
            one_retry = create(a, "capture-A", "opaque-A")
            assert one_retry == one
            ids = {x.metadata["event"] for x in db.all()}
            threads = {x.metadata.get("chat_thread") for x in db.all()}
            counts = sorted(x.metadata.get("reinforcement_count",0) for x in db.all())
            if policy == "alone_with_thread":
                assert ids == {"capture-A","capture-B"} and one != two
                assert threads == {"opaque-A","opaque-B"} and counts == [0,0]
            else:
                assert ids == {"capture-A"} and one == two and counts == [2]
            return dict(rows=before,events=sorted(ids),reinforcements=counts)
        finally:
            db.close()

    with tempfile.TemporaryDirectory() as d:
        result = {f"{policy}/{punctuation}":execute(Path(d),policy,punctuation)
                  for policy in ("current","alone_with_thread") for punctuation in (False,True)}
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
