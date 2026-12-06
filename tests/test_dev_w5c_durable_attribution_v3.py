"""DEV only: keep speech origin separate from speaker across sealed reopen."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("mcp.server.mcpserver")

from src.infinito3 import memory_access, remote_backup, remote_memory
from src.infinito3.remote import SealedMemories
from src.infinito3.remote_accounts import Accounts
from src.infinito3.types import MemoryKind, MemoryRecord, MemoryStatus

PASS = "una frase pública solo para el fixture"
BODY = "Para mí, el faro es una forma de conservar lo que aprendí."
INTRO = "Pregunté a otro asistente y voy a leer lo que me respondió."
DIRECT = "Esta frase es mía: el faro me ayuda a conservar lo que aprendí."
HOLDER = "Nota de archivo sobre el faro de la conversación."


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def link(record):
    return [record.id, digest(record.content)]


def put(m, text, by, *, binding=None):
    meta = {"author": by, "kind": "fact"}
    if binding:
        meta["dev_speech_evidence"] = binding
    return m.store.add(MemoryRecord(content=text, kind=MemoryKind.SEMANTIC, importance=0.6, metadata=meta))


def opened(m, memory_id):
    ordinary = json.loads(memory_access.get_memory(m.store, memory_id))
    base = {"legacy_has_speech_attribution": bool(ordinary.get("memory")
            and "speaker" in ordinary["memory"] and "origin" in ordinary["memory"])}
    answer = {"speaker": None, "origin": "unknown", "quotes": []}
    target = m.store.get(memory_id)
    if not target or target.status != MemoryStatus.ACTIVE:
        return {**base, **answer}
    binding = target.metadata.get("dev_speech_evidence")
    if not binding:
        return {**base, **answer}

    def open_one(pointer):
        if pointer:
            record = m.store.get(pointer[0])
            if record and record.status == MemoryStatus.ACTIVE and digest(record.content) == pointer[1]:
                return [record.id, " ".join(record.content.split()[:45])]
        return None

    quote = open_one(binding["body"])
    if quote is not None:
        answer.update(speaker=binding["speaker"], quotes=[quote])
        if binding["mode"] == "direct":
            answer["origin"] = "direct-user"
        elif binding["mode"] == "quoted":
            intro = open_one(binding.get("intro"))
            if intro is not None:
                answer.update(origin="reported-other-assistant", quotes=[intro, quote])
    return {**base, **answer}


def read_child(data, who, selector):
    accounts = Accounts(Path(data))
    key = accounts.open(who, PASS)
    assert key is not None
    return SealedMemories(accounts).use(who, key, lambda memory: opened(memory, selector), writes=False)


def fresh(data, who, selector):
    out = subprocess.check_output(
        [sys.executable, "-m", "tests.test_dev_w5c_durable_attribution_v3", str(data), who, selector],
        text=True,
    )
    return json.loads(out)


@pytest.mark.parametrize(("scenario", "origin"), [
    ("reported", "reported-other-assistant"),
    ("direct", "direct-user"),
    ("unknown", "unknown"),
    ("intro-corrected", "unknown"),
    ("missing-source-restored", "unknown"),
    ("quote-corrected", "unknown"),
    ("other-account", "unknown"),
])
def test_attribution_survives_fresh_process_and_full_backup(tmp_path, scenario, origin):
    data = tmp_path / "server"
    accounts = Accounts(data)
    who = "ana"
    key, _ = accounts.create(who, PASS)
    sealed = SealedMemories(accounts)
    sentence = DIRECT if scenario == "direct" else BODY

    def write(m):
        cited = scenario not in {"direct", "unknown"}
        intro = put(m, INTRO, who) if cited else None
        quote = put(m, sentence, who)
        holder = put(m, HOLDER, "Recording app", binding={
            "speaker": who,
            "body": link(quote),
            "mode": "direct" if scenario == "direct" else "quoted",
            "intro": link(intro) if intro else None,
        })
        return holder.id, quote.id, intro.id if intro else None

    mid, qid, iid = sealed.use(who, key, write, writes=True)
    if scenario == "intro-corrected":
        assert sealed.use(who, key, lambda m: remote_memory._correct(m, iid, "No sé de dónde venía la frase."),
                          writes=True) == "corrected"
    elif scenario == "quote-corrected":
        assert sealed.use(who, key, lambda m: remote_memory._correct(m, qid, "La frase se anotó mal."),
                          writes=True) == "corrected"
    elif scenario == "other-account":
        accounts.create("bea", PASS)
        who = "bea"
    elif scenario == "missing-source-restored":
        def restored(label):
            backups = tmp_path / (label + "-copies")
            remote_backup.backup(data, backups)
            [copy] = list(backups.glob("*.tar.gz"))
            target = tmp_path / label
            assert "Restored" in remote_backup.restore(copy, target)
            return target

        complete = fresh(restored("complete"), who, mid)
        assert complete["origin"] == "reported-other-assistant"
        assert complete["quotes"] == [[iid, INTRO], [qid, sentence]]
        sealed.use(who, key, lambda m: m.forget([iid]), writes=True)
        data = restored("missing")

    obtained = fresh(data, who, mid)
    assert obtained["legacy_has_speech_attribution"] is False
    assert obtained["origin"] == origin
    unavailable = scenario in {"other-account", "quote-corrected"}
    assert obtained["speaker"] == (None if unavailable else "ana")
    expected = [] if unavailable else [[qid, sentence]]
    if origin == "reported-other-assistant":
        expected.insert(0, [iid, INTRO])
    assert obtained["quotes"] == expected
    assert len(expected) <= 2 and all(len(q.split()) <= 45 for _, q in expected)


if __name__ == "__main__":
    print(json.dumps(read_child(*sys.argv[1:]), ensure_ascii=False))
