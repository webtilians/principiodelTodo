"""DEV-PROV-01: pin the observed DEV behavior, not a desired product contract."""
import pytest

from infinito3.mcp_server import AgentMemory


STATEMENT = "El módulo Claror calcula la cuota mensual."
VARIANT = "El módulo Claror calcula la cuota mensual desde la tabla de tarifas."
ASSISTANT = ("Fixture Assistant", "evidence:draft-note")
EDITOR = ("Fixture Portal", "evidence:implementation-record")
UNSOURCED = (ASSISTANT[0], None)
HYBRID = (ASSISTANT[0], EDITOR[1])
PROJECT = "DevProvenance"


@pytest.mark.parametrize(
    "first,second,second_text,observed",
    [
        (ASSISTANT, EDITOR, STATEMENT, (ASSISTANT,)),
        (EDITOR, ASSISTANT, STATEMENT, (EDITOR,)),
        (UNSOURCED, EDITOR, STATEMENT, (HYBRID,)),
        (ASSISTANT, EDITOR, VARIANT, (ASSISTANT, EDITOR)),
        (ASSISTANT, ASSISTANT, STATEMENT, (ASSISTANT,)),
    ],
    ids=[
        "draft-first",
        "implementation-source-first",
        "empty-first-source",
        "distinct-text-control",
        "exact-replay-control",
    ],
)
def test_author_source_pairing_across_reopen(tmp_path, first, second, second_text, observed):
    path = str(tmp_path / "provenance.sqlite")
    writer = AgentMemory(path)
    try:
        replies = [
            writer.remember(
                text, kind="fact", project=PROJECT, author=app, source=source,
                date=f"2026-01-0{i}",
            )
            for i, (text, (app, source)) in enumerate(
                ((STATEMENT, first), (second_text, second)), start=1
            )
        ]
    finally:
        writer.close()

    assert all(reply.startswith("Remembered as ") for reply in replies)
    ids = {reply.split()[2].rstrip(".") for reply in replies}
    assert len(ids) == len(observed)

    reader = AgentMemory(path)
    try:
        rows = reader.store.all()
        assert {row.id for row in rows} == ids
        by_pair = {
            (row.metadata.get("author"), row.metadata.get("source")): row.id
            for row in rows
        }
        assert set(by_pair) == set(observed)
        recall = reader.recall("Claror cuota mensual", limit=2, project=PROJECT)
        lines = [line for line in recall.splitlines() if any(f"[{i}]" in line for i in ids)]
        assert len(lines) == len(observed)
        for app, source in observed:
            (line,) = [line for line in lines if f"[{by_pair[(app, source)]}]" in line]
            assert f"by: {app}" in line
            if source:
                assert f"source: {source}" in line
            else:
                assert "source:" not in line
        if observed == (HYBRID,):
            assert HYBRID not in (first, second)
            assert f"by: {EDITOR[0]}" not in recall
        if observed in ((ASSISTANT,), (EDITOR,)) and first != second:
            assert f"by: {second[0]}" not in recall
            assert f"source: {second[1]}" not in recall
    finally:
        reader.close()
