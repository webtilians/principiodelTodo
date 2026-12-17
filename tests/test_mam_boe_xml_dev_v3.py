import json

from observatory.mam_boe_xml_dev import BANK, edges, evaluate, parse


def test_published_xml_edges_and_temporal_control():
    arms = evaluate()["arms"]
    assert arms["published-directional"] == dict(exact=14, n=14, future_edges=0, wrong_edges=0)
    assert arms["signed-date"]["future_edges"] > 0
    assert arms["visible-original-backlinks"]["future_edges"] > 0


def test_xml_ambiguous_or_unavailable_metadata():
    rows = {k: v["xml"] for k, v in json.loads(BANK.read_text())["documents"].items()}
    old, correction, neighbor = ("BOE-A-2026-" + i for i in ("23868", "26069", "23869"))
    valid = rows[correction]
    test = lambda data: edges(data, "20261214", "published-directional")
    assert test({old: rows[old], correction: valid}) == {(old, correction)}
    assert not test({old: rows[old]})
    assert not test({correction: valid})
    for xml in (
        valid.replace("203", "204", 1),
        valid.replace("CORRIGE errores", "MODIFICA"),
        valid.replace("20261211", "20261232"),
        valid.replace("<fecha_publicacion>20261211</fecha_publicacion>", ""),
        valid.replace(f"<identificador>{correction}", f"<identificador>{neighbor}"),
    ):
        assert not test({old: rows[old], correction: xml})
    assert not test({neighbor: rows[neighbor], correction: valid.replace(old, neighbor)})
    assert parse(correction, "<!DOCTYPE documento>" + valid) is None
