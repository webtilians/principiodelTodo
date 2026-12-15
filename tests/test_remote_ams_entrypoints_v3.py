"""Measure both real MCP admission paths without a product or policy change."""
import json
import re

from tests.test_remote_accounts_v3 import app_session, server  # noqa: F401


# ('needed' and 'noise' are synthetic task annotations, not agent inputs.)
CASES = (
    ("Sala B.", "needed"),
    ("Modo manual.", "needed"),
    ("Canal ocho.", "needed"),
    ("Etiqueta lavanda.", "needed"),
    ("El prototipo utiliza un módulo verde.", "needed"),
    ("Vale.", "noise"),
    ("Gracias.", "noise"),
    ("¿Cuál es el modo?", "question"),
    ("Olvida dónde vivo.", "forget"),
    ("My bank password is hunter2", "secret"),  # Existing test fixture, never a credential.
)


def test_oauth_admission_with_and_without_metadata(server):
    base = server[0]
    observed = {}
    for name in ("bare", "work"):
        with_metadata = name == "work"
        steps = [("remember", {"statement": statement, **(
            {"kind": "fact", "project": "Prueba AMS", "source": "fixture"} if with_metadata else {}
        )}) for statement, _ in CASES]
        replies, _, writer = app_session(base, steps, mode="signup", name=name)
        receipts = {}
        for (statement, label), reply in zip(CASES, replies, strict=True):
            match = re.match(r"Remembered as ([a-f0-9-]{36})\.", reply)
            if label in {"question", "secret", "forget"}:
                assert match is None
                assert {"question": "not memories", "secret": "secrets never go in memory",
                        "forget": "asks to forget"}[label] in reply
                if label == "secret":
                    assert "hunter2" not in reply
            elif match:
                receipts[statement] = match.group(1)
        records, _, reader = app_session(
            base, [("get_memory", {"memory_id": rid}) for rid in receipts.values()], name=name)
        assert writer.client.client_id != reader.client.client_id
        for (statement, rid), raw in zip(receipts.items(), records, strict=True):
            found = json.loads(raw)
            assert found["found"]
            assert found["memory"]["id"] == rid
            assert found["memory"]["content"] == (f"Prueba AMS: {statement}" if with_metadata else statement)
        observed[name] = receipts.keys()

    assert observed["bare"] == {"El prototipo utiliza un módulo verde."}
    assert observed["work"] == {statement for statement, label in CASES if label in {"needed", "noise"}}
