"""The memberships page over the server: in the person's language, with its own policy, and linked from the front."""
import pytest

from src.infinito3.remote_memberships import SCRIPT_HASH

httpx2 = pytest.importorskip("httpx2")
from tests.test_remote_accounts_v3 import server  # noqa: E402,F401


def test_the_memberships_page_is_served_in_both_languages_with_only_its_own_script(server):  # noqa: F811
    base, _, _ = server
    spanish = httpx2.get(f"{base}/memberships", headers={"accept-language": "es-ES,es;q=0.9"})
    assert spanish.status_code == 200 and "Tu memoria, tu cerebro," in spanish.text and "1.603 €" in spanish.text
    policy = spanish.headers["content-security-policy"]
    assert f"script-src 'sha256-{SCRIPT_HASH}'" in policy and "form-action 'none'" in policy
    assert spanish.headers["x-frame-options"] == "DENY" and "public" in spanish.headers["cache-control"]
    english = httpx2.get(f"{base}/memberships", headers={"accept-language": "en-GB"})
    assert "Your memory, your brain," in english.text and "€1,603" in english.text


def test_the_front_page_leads_to_the_memberships(server):  # noqa: F811
    base, _, _ = server
    for lang, word in (("es", "Membresías"), ("en", "Memberships")):
        page = httpx2.get(f"{base}/", headers={"accept-language": lang})
        assert f'<a class="plans" href="/memberships">{word}</a>' in page.text
        assert page.text.count("<script") == 1  # the front page still runs only its copy buttons
