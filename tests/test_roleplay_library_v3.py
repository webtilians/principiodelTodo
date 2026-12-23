"""Private catalog, room grants and retrieval through real web/MCP sessions."""
import io
import json
import re
import secrets
from pathlib import Path

import pytest

from src.infinito3.remote_accounts import Accounts, Grants
from src.infinito3.remote_roleplay import Refused, Table
from src.infinito3.remote_roleplay_library import MAX_FILE, Library

pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")
pytest.importorskip("cryptography")


def text_pdf(line="Secret trail to the tower"):
    stream = f"BT /F1 14 Tf 10 60 Td ({line}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 120]/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Length %d>>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    doc = b"%PDF-1.4\n"
    xref = b"xref\n0 6\n0000000000 65535 f \n"
    for i, obj in enumerate(objects, 1):
        xref += b"%010d 00000 n \n" % len(doc)
        doc += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    return doc + xref + b"trailer\n<</Size 6/Root 1 0 R>>\nstartxref\n%d\n" % len(doc) + b"%%EOF\n"


def test_catalog_is_sealed_searchable_and_explicitly_scoped(tmp_path):
    accounts, grants = Accounts(tmp_path), Grants(tmp_path)
    gm = Table(accounts, grants, "a", secrets.token_bytes(32))
    guest = Table(accounts, grants, "b", secrets.token_bytes(32))
    room = gm.create("Game", "Fantasy", {"Character": "sheet"}, "Start")
    other = gm.create("Other", "Fantasy", {"Character": "sheet"}, "Start")
    guest.join(gm.assign(room, "Character", True))
    lib = Library(gm)
    for invalid in (b"not a pdf", b"%PDF-broken", text_pdf("password: secret-example-77")):
        with pytest.raises(Refused):
            lib.add(invalid, "bad.pdf", "Fantasy", "Mapa")
    bid, created = lib.add(text_pdf(), "001LaTorre.pdf", "Fantasy", "Aventura")
    assert created and lib.add(text_pdf(), "alias.pdf", "Fantasy", "Mapa") == (bid, False)
    assert lib.catalog(room, linked_only=True) == []
    with pytest.raises(Refused):
        lib.read(bid, 1, rid=room)
    lib.link(room, bid, True)
    hit = lib.catalog(room, "TRAIL", linked_only=True)[0]
    assert hit["title"] == "La Torre" and hit["hits"][0]["page"] == 1
    assert b"Secret trail" not in lib.path.read_bytes() and b"La Torre" not in lib.path.read_bytes()
    assert Library(guest).catalog() == []
    with pytest.raises(Refused):
        Library(guest).read(bid, 1, rid=room)
    with pytest.raises(Refused):
        lib.read(bid, 1, rid=other)
    with pytest.raises(Refused):
        lib.read(bid, 2, rid=room)
    lib.link(room, bid, False)
    with pytest.raises(Refused):
        lib.read(bid, 1, rid=room)
    lib.link(room, bid, True)
    lib.remove(bid)
    assert not lib.catalog(room)


from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402
from tests.test_remote_roleplay_v3 import live  # noqa: E402,F401


def test_the_vps_takes_a_full_size_pdf():
    """The server alone accepts MAX_FILE, but on the VPS Caddy cuts bodies first and the updater picks the extras."""
    kit = Path(__file__).parent.parent / "remote/deploy/vps"
    site = (kit / "infinito-remote.caddy").read_text(encoding="utf-8")
    size = re.search(r"request_body @pdf \{\s+max_size (\d+)MB", site)
    assert size and int(size[1]) * 1000 * 1000 >= MAX_FILE
    matcher = r"method POST\s+path /memory/roleplay/library\s+header Content-Type application/pdf"
    assert len(re.findall(matcher, site)) == 2  # let through by @pdf, left out of @rest
    assert "roleplay-pdf]" in (kit / "bin/infinito-remote-update").read_text(encoding="utf-8")


def test_scan_web_upload_and_gm_image(live):
    url = live + "/memory/roleplay/library"
    initial = dict(title="Campaign", system="Fantasy", turn=2, sheets={"A": "sheet"}, scene="Gate")
    (answer,), _, _ = app_session(live, [("rp_create_game", initial)], mode="signup")
    rid = json.loads(answer)["untrusted_game_data"]
    buf = io.BytesIO()
    Image.new("RGB", (160, 240), "navy").save(buf, format="PDF")
    with browser() as gm:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(url))
        headers = {"Content-Type": "application/pdf", "X-Name": "Ruins.pdf",
                   "X-System": "Fantasy", "X-Kind": "Mapa"}
        assert gm.post(url, content=buf.getvalue(), headers=headers).status_code == 403
        headers["X-CSRF"] = csrf
        bid = gm.post(url, content=buf.getvalue(), headers=headers).json()["id"]
        assert "Ruins" in gm.get(url).text
        assert "Ruins" in gm.get(url, params={"book": bid}).text
        cover = gm.get(url, params={"image": bid, "cover": 1})
        assert cover.content.startswith(b"\xff\xd8")
        assert gm.get(url, params={"image": bid, "cover": 1}).content == cover.content
        assert gm.get(url, params={"image": bid, "p": 1}).content.startswith(b"\xff\xd8")
        headers["X-Link"] = "1"
        linked = gm.post(url, params={"room": rid}, content=buf.getvalue(), headers=headers)
        assert linked.json() == {"id": bid, "added": False}
        steps = [("rp_library", dict(room_id=rid)), ("rp_page", dict(room_id=rid, book_id=bid, page=1))]
        (listing, page), _, storage = app_session(live, steps)
        assert json.loads(listing)["untrusted_game_data"]["books"][0]["searchable"] == 0
        assert json.loads(page)["untrusted_pdf"]["page"] == 1
        assert storage.results[1].content[1].type == "image"
        shown = dict(room_id=rid, book_id=bid, page=1, caption="The ruins", crop=[0, 0, 50, 50])
        (first, refused), _, _ = app_session(live, [("rp_show_image", shown),
                                                    ("rp_show_image", dict(shown, crop=[60, 0, 10, 50]))])
        assert json.loads(first)["untrusted_game_data"] == {"shown": 1} and "Recorte" in refused
        room = url.replace("/library", "")
        assert "The ruins" in gm.get(room, params={"id": rid}).text
        assert gm.get(room, params={"id": rid, "image": 1}).content.startswith(b"\xff\xd8")
        assert gm.get(url, params={"image": bid, "p": 0}).status_code == 400
        gm.post(url, data=dict(csrf=csrf, book=bid, op="remove")).raise_for_status()
        assert "Ruins" not in gm.get(url).text
        assert gm.get(url, params={"image": bid, "cover": 1}).status_code == 400
